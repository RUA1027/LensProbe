"""Uncertainty calibration, resume-safe throughput logging, and the ridge baseline.

These cover the fixes made after the first full run: the over-confident sigma,
an it/s readout that lies right after a resume, and a ridge baseline that was
fitted on a tenth of the data with an untuned penalty.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lensprobe import calibration as cal  # noqa: E402
from lensprobe.engine import Logger, RunDir  # noqa: E402


# --------------------------------------------------------------------------- #
# calibration
# --------------------------------------------------------------------------- #
def _gaussian_ratios(true_scale: float, n: int = 60_000, seed: int = 0) -> torch.Tensor:
    """|error|/sigma when the real error std is ``true_scale`` times the claimed sigma."""
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(n, generator=g).abs() * true_scale
    return z.reshape(-1, 20, 3)  # [B, F, A]


def _block(ratio: torch.Tensor) -> dict:
    acc = cal.RatioAccumulator()
    acc.update(ratio)
    return acc.summary()


class TestScaleFit:
    @pytest.mark.parametrize("true_scale", [0.5, 1.0, 2.3, 4.0])
    def test_recovers_a_known_overconfidence_factor(self, true_scale):
        block = _block(_gaussian_ratios(true_scale))
        assert cal.fit_scale(block) == pytest.approx(true_scale, rel=0.03)

    def test_calibrated_gaussian_errors_need_no_rescaling(self):
        block = _block(_gaussian_ratios(1.0))
        assert cal.fit_scale(block) == pytest.approx(1.0, rel=0.03)
        assert cal.coverage(block, 1.0, 1.0) == pytest.approx(cal.NOMINAL_1SIGMA, abs=0.01)

    def test_reproduces_the_observed_failure_and_repairs_it(self):
        # first full run: 1-sigma coverage 0.349  ->  errors ~2.2x the claimed sigma
        block = _block(_gaussian_ratios(2.21))
        assert cal.coverage(block, 1.0, 1.0) == pytest.approx(0.349, abs=0.02)
        scale = cal.fit_scale(block)
        assert cal.coverage(block, scale, 1.0) == pytest.approx(cal.NOMINAL_1SIGMA, abs=0.01)
        # 2-sigma was NOT fitted: hitting it means one scalar really was enough
        assert cal.coverage(block, scale, 2.0) == pytest.approx(cal.NOMINAL_2SIGMA, abs=0.01)

    def test_heavy_tails_are_exposed_by_the_unfitted_two_sigma(self):
        """A scalar fixes the 1-sigma level; if the shape is wrong 2-sigma says so."""
        g = torch.Generator().manual_seed(1)
        heavy = (torch.randn(60_000, generator=g) / torch.randn(60_000, generator=g).abs().clamp_min(0.2)).abs()
        block = _block(heavy.reshape(-1, 20, 3))
        scale = cal.fit_scale(block)
        assert cal.coverage(block, scale, 1.0) == pytest.approx(cal.NOMINAL_1SIGMA, abs=0.01)
        assert abs(cal.coverage(block, scale, 2.0) - cal.NOMINAL_2SIGMA) > 0.015

    def test_empty_block_is_a_clear_error(self):
        with pytest.raises(ValueError, match="uncertainty"):
            cal.fit_scale({})


class TestTransfer:
    def test_scale_fitted_on_one_split_is_checked_on_another(self):
        fit = _block(_gaussian_ratios(2.3, seed=1))
        held = _block(_gaussian_ratios(2.3, seed=2))
        rep = cal.calibrate(fit, held)
        assert rep["sigma_scale"] == pytest.approx(2.3, rel=0.03)
        assert rep["apply_split"]["before"]["coverage_1sigma"] < 0.4
        assert rep["apply_split"]["after"]["coverage_1sigma"] == pytest.approx(0.683, abs=0.01)

    def test_a_shifted_split_is_visibly_not_repaired(self):
        """If test lenses are harder, the val-fitted scale must under-cover there."""
        fit = _block(_gaussian_ratios(2.0, seed=1))
        harder = _block(_gaussian_ratios(3.0, seed=2))
        rep = cal.calibrate(fit, harder)
        assert rep["apply_split"]["after"]["coverage_1sigma"] < 0.6

    def test_field_groups_reveal_a_position_dependent_error(self):
        """Centre well calibrated, corner badly: one global scalar cannot fix both."""
        ratio = _gaussian_ratios(1.0, n=60_000).clone()          # [B=1000, F=20, A=3]
        ratio[:, 14:] *= 3.0                                      # last third = corner
        rep = cal.calibrate(_block(ratio))
        after = rep["fit_split"]["after"]["groups"]
        assert after["corner"]["coverage_1sigma"] < after["centre"]["coverage_1sigma"] - 0.1


class TestAssess:
    """The scale must say when it cannot be trusted, not leave it to a human."""

    def test_silent_when_a_uniform_scale_error_is_repaired(self):
        rep = cal.calibrate(_block(_gaussian_ratios(2.3, seed=1)), _block(_gaussian_ratios(2.3, seed=2)))
        assert cal.assess(rep) == []

    def test_flags_a_scale_that_does_not_transfer(self):
        rep = cal.calibrate(_block(_gaussian_ratios(2.0, seed=1)), _block(_gaussian_ratios(3.5, seed=2)))
        assert any("does not transfer" in p for p in cal.assess(rep))

    def test_flags_a_wrong_error_shape(self):
        g = torch.Generator().manual_seed(3)
        heavy = (torch.randn(60_000, generator=g) / torch.randn(60_000, generator=g).abs().clamp_min(0.2)).abs()
        rep = cal.calibrate(_block(heavy.reshape(-1, 20, 3)))
        assert any("wrong error shape" in p for p in cal.assess(rep))

    def test_flags_position_dependent_error(self):
        ratio = _gaussian_ratios(1.0).clone()
        ratio[:, 14:] *= 3.0
        assert any("position-dependent" in p for p in cal.assess(cal.calibrate(_block(ratio))))


class TestIntervalScales:
    """A separately fitted 95 % scale, because one scalar cannot serve both levels."""

    def test_gaussian_errors_give_k95_of_two(self):
        rep = cal.calibrate(_block(_gaussian_ratios(2.3)))
        assert rep["interval_scales"]["k95"] == pytest.approx(2.0, abs=0.06)
        assert rep["interval_scales"]["68.3"] == pytest.approx(rep["sigma_scale"])

    def test_heavy_tails_give_k95_above_two_and_the_95_scale_repairs_coverage(self):
        g = torch.Generator().manual_seed(11)
        heavy = (torch.randn(120_000, generator=g) / torch.randn(120_000, generator=g).abs().clamp_min(0.2)).abs()
        fit = _block(heavy[:60_000].reshape(-1, 20, 3)); held = _block(heavy[60_000:].reshape(-1, 20, 3))
        rep = cal.calibrate(fit, held)
        assert rep["interval_scales"]["k95"] > 2.2
        # the 68 % factor leaves 2-sigma short...
        assert rep["apply_split"]["after"]["coverage_2sigma"] < cal.NOMINAL_2SIGMA - 0.03
        # ...the separately fitted 95 % factor does not, on data it was not fitted on
        assert rep["apply_split"]["interval95"]["coverage"] == pytest.approx(cal.NOMINAL_2SIGMA, abs=0.01)

    def test_assess_hint_names_the_factor_to_use(self):
        g = torch.Generator().manual_seed(12)
        heavy = (torch.randn(60_000, generator=g) / torch.randn(60_000, generator=g).abs().clamp_min(0.2)).abs()
        rep = cal.calibrate(_block(heavy.reshape(-1, 20, 3)))
        msg = next(p for p in cal.assess(rep) if "wrong error shape" in p)
        assert "95% band needs" in msg and "interval_scales" in msg

    def test_assess_flags_a_95_scale_that_does_not_transfer(self):
        rep = cal.calibrate(_block(_gaussian_ratios(2.0, seed=1)), _block(_gaussian_ratios(3.5, seed=2)))
        assert any("95% scale does not transfer" in p for p in cal.assess(rep))

    def test_persistence_carries_both_scales(self, tmp_path):
        rep = cal.calibrate(_block(_gaussian_ratios(2.0)))
        path = cal.save_calibration(tmp_path / "c.json", rep)
        s68, s95 = cal.load_scales(path)
        assert s68 == pytest.approx(rep["sigma_scale"]) and s95 == pytest.approx(rep["interval_scales"]["95.4"])

    def test_files_from_before_the_95_scale_still_load(self, tmp_path):
        old = tmp_path / "old.json"
        old.write_text(json.dumps({"sigma_scale": 2.226, "level": 0.6827}), encoding="utf-8")
        assert cal.load_scales(old) == (2.226, None)
        assert cal.load_scales(tmp_path / "missing.json") == (1.0, None)


class TestPersistence:
    def test_round_trip_through_json(self, tmp_path):
        rep = cal.calibrate(_block(_gaussian_ratios(2.0)))
        path = cal.save_calibration(tmp_path / "sub" / "calibration.json", rep, checkpoint="x.pt")
        assert json.loads(path.read_text())["checkpoint"] == "x.pt"
        assert cal.load_scale(path) == pytest.approx(rep["sigma_scale"])

    def test_missing_file_falls_back_to_identity(self, tmp_path):
        assert cal.load_scale(tmp_path / "nope.json") == 1.0

    def test_quantile_summary_survives_json(self):
        block = _block(_gaussian_ratios(1.7))
        back = json.loads(json.dumps(block))
        assert cal.fit_scale(back) == pytest.approx(cal.fit_scale(block), rel=1e-6)


# --------------------------------------------------------------------------- #
# throughput readout after a resume
# --------------------------------------------------------------------------- #
class TestResumeThroughput:
    def test_rate_counts_only_this_segment(self, tmp_path, capsys):
        from lensprobe.config import load_config

        cfg = load_config(None, [f"experiment.out_dir={tmp_path.as_posix()}", "experiment.name=t"])
        logger = Logger(RunDir.create(cfg), enable_tb=False)
        logger.begin(30_000)                      # resumed at step 30000
        time.sleep(0.2)
        rate = logger.console(30_010, 60_000, {"loss": 1.0})
        # 10 steps in ~0.2 s -> tens of it/s; the old formula said 30010/0.2 = 150k it/s
        assert 5 < rate < 200
        eta_min = float(capsys.readouterr().out.split("eta")[-1].split("min")[0])
        assert eta_min > 1.0                       # 29990 steps still to go, not "0.0 min"

    def test_fresh_run_is_unchanged(self, tmp_path):
        from lensprobe.config import load_config

        cfg = load_config(None, [f"experiment.out_dir={tmp_path.as_posix()}", "experiment.name=t2"])
        logger = Logger(RunDir.create(cfg), enable_tb=False)
        logger.begin(0)
        time.sleep(0.1)
        assert logger.console(10, 100, {"loss": 1.0}) == pytest.approx(100.0, rel=0.8)

    def test_finished_run_reports_zero_eta(self, tmp_path, capsys):
        from lensprobe.config import load_config

        cfg = load_config(None, [f"experiment.out_dir={tmp_path.as_posix()}", "experiment.name=t3"])
        logger = Logger(RunDir.create(cfg), enable_tb=False)
        logger.begin(0)
        logger.console(100, 100, {"loss": 1.0})
        assert "eta    0.0 min" in capsys.readouterr().out         # never "-0.0"


# --------------------------------------------------------------------------- #
# ridge baseline
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def ridge_setup():
    from lensprobe.basis import TableBasis, fit_basis
    from lensprobe.config import BasisConfig, load_config
    from lensprobe.synth import descriptor_table, sample_lens

    n_field, n_angle, n_feat, n_sfr = 16, 12, 19, 16
    cfg = load_config(
        None,
        [
            f"data.n_field={n_field}", f"data.n_angle={n_angle}", f"data.n_feat={n_feat}",
            f"data.n_sfr={n_sfr}", "data.n_fwhm=3", "data.sfr_layout=one_sided",
            "features.n_rho=8", "features.n_theta=4",
        ],
    )
    rng = np.random.default_rng(0)
    tables = [descriptor_table(sample_lens(rng), n_field, n_angle, n_sfr, 3, "one_sided") for _ in range(30)]
    basis = TableBasis(fit_basis(tables, rank_feat=6, rank_table=10, verbose=False), BasisConfig())
    basis.set_semantics(n_sfr)
    return cfg, basis


class TestRidge:
    def _features(self, n=120, d=18, rank=10, seed=0):
        g = torch.Generator().manual_seed(seed)
        # wildly different feature scales, the situation standardisation exists for
        x = torch.randn(n, d, generator=g) * torch.logspace(-3, 3, d)
        w = torch.randn(d, rank, generator=g)
        y = (x / torch.logspace(-3, 3, d)) @ w + 0.05 * torch.randn(n, rank, generator=g)
        return x, y

    def test_fit_path_returns_one_solution_per_penalty(self, ridge_setup):
        from lensprobe.models import RidgeBaseline

        cfg, basis = ridge_setup
        model = RidgeBaseline(cfg, basis, n_bins=3)
        d = model.feature_dim()
        x, y = self._features(d=d, rank=basis.rank)
        weights = model.fit_path(x, y, [1e-3, 1.0, 1e3])
        assert len(weights) == 3 and weights[0].shape == (d + 1, basis.rank)
        # more penalty -> smaller weights (bias row excluded: it is never penalised)
        norms = [float(w[:-1].norm()) for w in weights]
        assert norms[0] > norms[1] > norms[2]

    def test_fit_path_does_not_install_a_solution(self, ridge_setup):
        from lensprobe.models import RidgeBaseline

        cfg, basis = ridge_setup
        model = RidgeBaseline(cfg, basis, n_bins=3)
        x, y = self._features(d=model.feature_dim(), rank=basis.rank)
        model.fit_path(x, y, [1.0])
        assert not model.fitted and float(model.weight.abs().sum()) == 0.0

    def test_standardisation_makes_the_fit_scale_free(self, ridge_setup):
        """Rescaling a feature must not change predictions -- that is the point."""
        from lensprobe.models import RidgeBaseline

        cfg, basis = ridge_setup
        d = RidgeBaseline(cfg, basis, n_bins=3).feature_dim()
        x, y = self._features(d=d, rank=basis.rank)
        a, b = RidgeBaseline(cfg, basis, n_bins=3), RidgeBaseline(cfg, basis, n_bins=3)
        a.fit(x, y, alpha=1.0)
        scale = torch.ones(d)
        scale[::2] = 1e4
        b.fit(x * scale, y, alpha=1.0)
        assert torch.allclose(a.coefs_from_features(x), b.coefs_from_features(x * scale), atol=1e-3)

    def test_recovers_a_linear_map_when_barely_regularised(self, ridge_setup):
        from lensprobe.models import RidgeBaseline

        cfg, basis = ridge_setup
        model = RidgeBaseline(cfg, basis, n_bins=3)
        x, y = self._features(n=400, d=model.feature_dim(), rank=basis.rank)
        model.fit(x, y, alpha=1e-6)
        assert float((model.coefs_from_features(x) - y).abs().mean()) < 0.1

    def test_old_checkpoints_without_standardisation_still_load(self, ridge_setup):
        """Weights saved before feat_mean/feat_std existed must load, as identity."""
        from lensprobe.models import RidgeBaseline

        cfg, basis = ridge_setup
        model = RidgeBaseline(cfg, basis, n_bins=3)
        # drop only the ridge's own buffers -- the shared basis has same-named ones
        legacy = {k: v.clone() for k, v in model.state_dict().items()
                  if k not in ("feat_mean", "feat_std")}
        legacy["weight"] = torch.randn_like(model.weight)
        fresh = RidgeBaseline(cfg, basis, n_bins=3)
        fresh.feat_mean.fill_(5.0)
        fresh.feat_std.fill_(7.0)                      # must be reset, not left stale
        fresh.load_state_dict(legacy)
        assert float(fresh.feat_mean.abs().sum()) == 0.0
        assert torch.equal(fresh.feat_std, torch.ones_like(fresh.feat_std))
        assert torch.equal(fresh.weight, legacy["weight"])

    def test_new_checkpoints_round_trip(self, ridge_setup):
        from lensprobe.models import RidgeBaseline

        cfg, basis = ridge_setup
        a = RidgeBaseline(cfg, basis, n_bins=3)
        x, y = self._features(d=a.feature_dim(), rank=basis.rank)
        a.fit(x, y, alpha=2.0)
        b = RidgeBaseline(cfg, basis, n_bins=3)
        b.load_state_dict(a.state_dict())
        assert torch.equal(a.feat_std, b.feat_std) and torch.equal(a.weight, b.weight)
