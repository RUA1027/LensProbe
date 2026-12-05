"""The lens-level paired bootstrap must be right, not merely run.

An interval that is too narrow is worse than none: it manufactures confidence.
So these tests check the *statistical* properties the design relies on -- that the
intervals really cover the truth about 95 % of the time, that pairing really
helps, and that resampling lenses really is wider than resampling images.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lensprobe import bootstrap as bs  # noqa: E402


def _per_lens(values: dict, key: str = "mtf50_mae") -> bs.PerLens:
    return {name: {key: float(v)} for name, v in values.items()}


def _lenses(n=50, seed=0, ratio=0.6, noise=0.0, spread=0.8):
    """Model A has error ``ratio`` x model B's on every lens (plus optional noise)."""
    rng = np.random.default_rng(seed)
    base = np.exp(rng.normal(np.log(0.03), spread, n))          # lens difficulty varies a lot
    b = base
    a = base * ratio * np.exp(rng.normal(0, noise, n))
    names = [f"lens{i:03d}" for i in range(n)]
    return _per_lens(dict(zip(names, a))), _per_lens(dict(zip(names, b)))


class TestPointEstimates:
    def test_known_ratio_is_recovered_exactly_without_noise(self):
        a, b = _lenses(ratio=0.6, noise=0.0)
        m = bs.compare(a, b, ("mtf50_mae",), n_boot=2000)["metrics"]["mtf50_mae"]
        assert m["rel_improvement"] == pytest.approx(0.4, abs=1e-9)
        assert m["typical_improvement"] == pytest.approx(0.4, abs=1e-9)
        lo, hi = m["rel_improvement_ci"]
        assert hi - lo < 1e-9                                     # nothing to be uncertain about
        assert (m["wins"], m["losses"]) == (50, 0)

    def test_identical_models_have_no_detectable_difference(self):
        a, _ = _lenses()
        m = bs.compare(a, a, ("mtf50_mae",), n_boot=2000)["metrics"]["mtf50_mae"]
        assert m["rel_improvement"] == pytest.approx(0.0)
        assert m["wins"] == 0 and m["ties"] == 50
        assert m["sign_test_p"] == 1.0

    def test_interval_brackets_the_point_estimate(self):
        a, b = _lenses(ratio=0.7, noise=0.3, seed=3)
        m = bs.compare(a, b, ("mtf50_mae",), n_boot=4000)["metrics"]["mtf50_mae"]
        lo, hi = m["rel_improvement_ci"]
        assert lo < m["rel_improvement"] < hi


class TestStatisticalProperties:
    def _coverage(self, key, truth, trials=300, ratio=0.65, noise=0.35):
        hits = 0
        for seed in range(trials):
            a, b = _lenses(n=50, seed=seed, ratio=ratio, noise=noise)
            m = bs.compare(a, b, ("mtf50_mae",), n_boot=400, seed=seed)["metrics"]["mtf50_mae"]
            lo, hi = m[key]
            hits += lo <= truth <= hi
        return hits / trials

    def test_pooled_interval_coverage_is_close_to_nominal(self):
        """Over many fake experiments with a KNOWN effect, the intervals contain it.

        The pooled statistic is a ratio of means, whose target is
        ``1 - ratio * exp(noise^2 / 2)`` (multiplicative noise inflates the mean),
        NOT ``1 - ratio``.  A percentile bootstrap at 50 lenses under-covers a
        little (measured ~0.89), which the module documents; the bounds are tight
        enough to catch a broken resampler and honest about that known shortfall.
        """
        truth = 1.0 - 0.65 * np.exp(0.35**2 / 2)
        cov = self._coverage("rel_improvement_ci", truth)
        assert 0.85 <= cov <= 0.99, cov

    def test_typical_lens_interval_is_better_calibrated_than_pooled(self):
        """The geometric-mean per-lens ratio has an exactly known target: 1 - ratio."""
        cov = self._coverage("typical_improvement_ci", 1.0 - 0.65)
        assert 0.89 <= cov <= 0.99, cov

    def test_pairing_is_much_tighter_than_ignoring_it(self):
        """Lens difficulty swamps the model difference unless the resamples are shared."""
        a, b = _lenses(n=50, seed=1, ratio=0.6, noise=0.1, spread=1.0)
        paired = bs.compare(a, b, ("mtf50_mae",), n_boot=4000)["metrics"]["mtf50_mae"]
        lo, hi = paired["rel_improvement_ci"]
        # an unpaired comparison resamples the two sets independently
        rng = np.random.default_rng(0)
        x = np.array([v["mtf50_mae"] for v in a.values()]); y = np.array([v["mtf50_mae"] for v in b.values()])
        ix = rng.integers(0, 50, (4000, 50)); iy = rng.integers(0, 50, (4000, 50))
        unpaired = 1 - x[ix].mean(1) / y[iy].mean(1)
        ulo, uhi = np.quantile(unpaired, [0.025, 0.975])
        assert (hi - lo) < 0.5 * (uhi - ulo)

    def test_resampling_lenses_is_wider_than_resampling_images(self):
        """40 images of one lens are not 40 independent samples."""
        rng = np.random.default_rng(0)
        n_lens, n_img = 50, 40
        lens_effect = rng.normal(0, 1.0, n_lens)                  # shared by all of a lens's images
        images = lens_effect[:, None] + rng.normal(0, 0.2, (n_lens, n_img))
        # cluster bootstrap of the mean
        idx = rng.integers(0, n_lens, (4000, n_lens))
        cluster_sd = images.mean(1)[idx].mean(1).std()
        # naive: treat all 2000 images as independent
        flat = images.ravel()
        naive_sd = flat[rng.integers(0, flat.size, (4000, flat.size))].mean(1).std()
        assert cluster_sd > 3 * naive_sd

    def test_seed_makes_the_result_reproducible(self):
        a, b = _lenses(ratio=0.6, noise=0.3)
        r1 = bs.compare(a, b, ("mtf50_mae",), n_boot=1000, seed=7)
        r2 = bs.compare(a, b, ("mtf50_mae",), n_boot=1000, seed=7)
        r3 = bs.compare(a, b, ("mtf50_mae",), n_boot=1000, seed=8)
        assert r1["metrics"] == r2["metrics"]
        assert r1["metrics"]["mtf50_mae"]["rel_improvement_ci"] != r3["metrics"]["mtf50_mae"]["rel_improvement_ci"]


class TestSignTest:
    def test_exact_values(self):
        assert bs.sign_test_p(5, 5) == 1.0
        assert bs.sign_test_p(0, 0) == 1.0
        assert bs.sign_test_p(10, 0) == pytest.approx(2 / 2**10)
        assert bs.sign_test_p(44, 6) < 1e-6

    def test_is_symmetric(self):
        assert bs.sign_test_p(38, 12) == bs.sign_test_p(12, 38)


class TestDirection:
    def test_gain_has_the_right_sign_for_higher_is_better(self):
        names = [f"l{i}" for i in range(20)]
        a = {n: {"field_rho": 0.8} for n in names}
        b = {n: {"field_rho": 0.6} for n in names}
        m = bs.compare(a, b, ("field_rho",), n_boot=500)["metrics"]["field_rho"]
        assert m["direction"] == "higher" and m["diff"] == pytest.approx(0.2)
        assert m["wins"] == 20 and m["rel_improvement"] is None

    def test_unknown_metric_is_refused_rather_than_guessed(self):
        with pytest.raises(ValueError):
            bs.direction("mystery_stat")

    def test_chromatic_descriptor_key_counts_as_an_error(self):
        assert bs.direction("fwhm_mae_px") == "lower"


class TestLoading:
    def test_csv_and_json_agree(self, tmp_path):
        rows = {"lensA": {"mtf50_mae": 0.01, "sfr_mae": 0.2}, "lensB": {"mtf50_mae": 0.03, "sfr_mae": 0.4}}
        csv_path = tmp_path / "x.per_lens.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as h:
            w = csv.DictWriter(h, fieldnames=["lens", "mtf50_mae", "sfr_mae"]); w.writeheader()
            for k, v in rows.items():
                w.writerow({"lens": k, **v})
        json_path = tmp_path / "x.json"
        json_path.write_text(json.dumps({"per_lens": rows, "metrics": {}}), encoding="utf-8")
        assert bs.load_per_lens(csv_path) == bs.load_per_lens(json_path) == rows

    def test_no_common_lenses_is_an_error(self):
        with pytest.raises(ValueError, match="share no lenses"):
            bs.compare(_per_lens({"a": 1.0}), _per_lens({"b": 1.0}), ("mtf50_mae",), n_boot=10)

    def test_partial_overlap_uses_the_intersection_and_says_so(self, capsys):
        a = _per_lens({"a": 1.0, "b": 2.0, "c": 3.0}); b = _per_lens({"b": 2.0, "c": 3.0, "d": 4.0})
        res = bs.compare(a, b, ("mtf50_mae",), n_boot=50)
        assert res["n_lenses"] == 2 and "WARNING" in capsys.readouterr().out

    def test_constant_and_ratio_columns_are_skipped(self):
        names = [f"l{i}" for i in range(10)]
        row = {"mtf50_mae": 0.1, "asym_orders": 0.004, "fwhm_rel": 10.0}
        res = bs.compare({n: dict(row) for n in names}, {n: dict(row) for n in names},
                         ("mtf50_mae", "asym_orders", "fwhm_rel"), n_boot=50)
        assert list(res["metrics"]) == ["mtf50_mae"]


class TestReporting:
    def test_report_text_states_the_unit_of_resampling(self):
        a, b = _lenses(ratio=0.6, noise=0.2)
        text = bs.format_report(bs.compare(a, b, ("mtf50_mae",), n_boot=200), "net", "ridge")
        assert "lens-weighted" in text and "50 lenses" in text and "roughly 90 %" in text

    def test_worst_lenses_are_named_when_the_model_loses_somewhere(self):
        names = [f"l{i}" for i in range(10)]
        a = _per_lens({n: 0.01 for n in names}); b = _per_lens({n: 0.02 for n in names})
        a["l3"]["mtf50_mae"] = 0.5                                # one lens where A is far worse
        res = bs.compare(a, b, ("mtf50_mae",), n_boot=100)
        assert res["lenses_where_a_loses_most"]["mtf50_mae"][0][0] == "l3"
        assert "l3" in bs.format_report(res)
