"""The generalisation-gap check has to be right about its own arithmetic.

It exists to settle a question (is the model memorising its training lenses?) that
the training curve can only hint at, so every number it prints is tested against a
case where the answer is known.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lensprobe import gap  # noqa: E402


def _arrays(remaining: float, n=50, seed=0, spread=0.6, noise=0.0):
    """Per-lens (net, mean, ceiling) whose pooled `remaining` fraction is `remaining`."""
    rng = np.random.default_rng(seed)
    mean = np.exp(rng.normal(np.log(0.07), spread, n))          # lens difficulty varies
    ceil = mean * 0.04
    net = ceil + remaining * (mean - ceil) * np.exp(rng.normal(0, noise, n))
    return net, mean, ceil


class TestRemainingFraction:
    def test_perfect_model_leaves_nothing(self):
        net, mean, ceil = _arrays(0.0)
        assert gap.summarise_split(net, mean, ceil, n_boot=200)["remaining"] == pytest.approx(0.0, abs=1e-12)

    def test_model_no_better_than_the_mean_leaves_everything(self):
        _, mean, ceil = _arrays(1.0)
        s = gap.summarise_split(mean, mean, ceil, n_boot=200)
        assert s["remaining"] == pytest.approx(1.0) and s["ratio_to_mean"] == pytest.approx(1.0)

    @pytest.mark.parametrize("target", [0.1, 0.25, 0.5, 0.9])
    def test_recovers_a_known_fraction_and_the_interval_brackets_it(self, target):
        net, mean, ceil = _arrays(target, noise=0.15)
        s = gap.summarise_split(net, mean, ceil, n_boot=2000)
        lo, hi = s["remaining_ci"]
        assert lo <= s["remaining"] <= hi
        assert s["remaining"] == pytest.approx(target, abs=0.06)

    def test_difficulty_of_the_lens_set_cancels_out(self):
        """The same relative skill on an easier or harder lens set gives the same fraction."""
        easy = gap.summarise_split(*[a * 0.3 for a in _arrays(0.3)], n_boot=200)
        hard = gap.summarise_split(*[a * 3.0 for a in _arrays(0.3)], n_boot=200)
        assert easy["remaining"] == pytest.approx(hard["remaining"], rel=1e-9)

    def test_mismatched_inputs_are_refused(self):
        with pytest.raises(ValueError):
            gap.summarise_split([1.0, 2.0], [1.0], [0.1, 0.1])
        with pytest.raises(ValueError):
            gap.summarise_split([], [], [])


class TestComparison:
    def _compare(self, rem_train, rem_test, **kw):
        a, b = _arrays(rem_train, seed=1, noise=0.15), _arrays(rem_test, seed=2, noise=0.15)
        s_tr, s_te = gap.summarise_split(*a, n_boot=2000), gap.summarise_split(*b, n_boot=2000)
        return gap.compare_splits(s_tr, s_te, a, b, n_boot=2000, **kw)

    def test_a_memorising_model_is_called_out(self):
        cmp = self._compare(0.08, 0.30)
        assert cmp["test_over_train_remaining"] == pytest.approx(0.30 / 0.08, rel=0.15)
        assert "LARGE" in gap.verdict(cmp)

    def test_a_model_that_generalises_is_not_accused(self):
        cmp = self._compare(0.25, 0.26)
        lo, hi = cmp["ci"]
        assert lo < 1.0 < hi
        assert "NO DETECTABLE" in gap.verdict(cmp)

    def test_a_middling_gap_is_called_moderate_not_large(self):
        cmp = self._compare(0.20, 0.27)
        assert "MODERATE" in gap.verdict(cmp)

    def test_a_model_that_learned_nothing_is_not_reassured_by_a_flat_ratio(self):
        """remaining ~ 1 on both splits gives a ratio near 1 -- which must NOT read 'no gap'."""
        cmp = self._compare(0.97, 0.99)
        text = gap.verdict(cmp)
        assert "UNDERFIT" in text and "NO DETECTABLE" not in text

    def test_underfit_threshold_is_stated(self):
        assert str(gap.UNDERFIT) in gap.verdict(self._compare(0.95, 0.97))

    def test_a_decent_model_is_not_flagged_underfit(self):
        assert "UNDERFIT" not in gap.verdict(self._compare(0.3, 0.35))

    def test_the_verdict_states_the_threshold_it_used(self):
        assert f"{gap.LARGE_GAP}x" in gap.verdict(self._compare(0.08, 0.30))

    def test_seeded_bootstrap_is_reproducible(self):
        assert self._compare(0.1, 0.3) == self._compare(0.1, 0.3)


class TestSampling:
    def test_train_sample_is_reproducible_and_the_right_size(self):
        pool = [f"lens{i:03d}" for i in range(400)]
        a = gap.sample_train_lenses(pool, 50, seed=3)
        assert a == gap.sample_train_lenses(pool, 50, seed=3)
        assert len(a) == len(set(a)) == 50 and set(a) <= set(pool)
        assert a != gap.sample_train_lenses(pool, 50, seed=4)

    def test_asking_for_more_than_exist_returns_all(self):
        assert len(gap.sample_train_lenses(["a", "b", "c"], 50)) == 3


# --------------------------------------------------------------------------- #
# end to end on the synthetic fixture (skipped where it has not been generated)
# --------------------------------------------------------------------------- #
FIXTURE = ROOT / "data" / "synthetic" / "synthetic.yaml"


@pytest.mark.skipif(not FIXTURE.is_file(), reason="synthetic fixture not generated (lensprobe synth)")
class TestEndToEnd:
    @pytest.fixture(scope="class")
    def run(self, tmp_path_factory):
        from lensprobe.config import load_config
        from lensprobe.train_probe import train_probe

        out = tmp_path_factory.mktemp("gaprun")
        cfg = load_config(str(FIXTURE), [
            f"experiment.out_dir={out.as_posix()}", "experiment.name=g", "data.num_workers=0",
            "train.amp=false", "train.iterations=6", "train.eval_interval=6", "train.eval_images=16",
            "train.save_interval=6", "train.batch_size=4", "train.log_interval=3",
        ])
        train_probe(cfg)
        return cfg, out / "g" / "checkpoints" / "best.pt"

    def test_runs_and_reports_all_three_splits(self, run):
        cfg, ckpt = run
        res = gap.generalisation_gap(cfg, ckpt, n_lenses=3, n_boot=200, verbose=False)
        assert set(res["summary"]) == {"train", "val", "test"}
        assert res["summary"]["train"]["n_lenses"] == 3
        text = gap.format_report(res)
        assert "remaining" in text and res["verdict"].split(" -> ")[-1] in text

    def test_ceiling_is_below_the_mean_baseline_on_every_split(self, run):
        cfg, ckpt = run
        res = gap.generalisation_gap(cfg, ckpt, n_lenses=3, n_boot=100, verbose=False)
        for split, s in res["summary"].items():
            assert s["ceiling"] < s["mean_baseline"], split
            assert 0.0 <= s["ratio_to_mean"]

    def test_train_lens_sample_never_leaks_into_val_or_test(self, run):
        cfg, ckpt = run
        res = gap.generalisation_gap(cfg, ckpt, n_lenses=3, n_boot=50, verbose=False)
        from lensprobe.pipeline import build_context

        ctx = build_context(cfg, verbose=False)
        assert set(res["train_lenses"]) <= set(ctx.lenses("train"))
        assert not set(res["train_lenses"]) & (set(ctx.lenses("val")) | set(ctx.lenses("test")))

    def test_subset_evaluation_matches_the_full_split_when_given_all_lenses(self, run):
        """`lenses=` must change *which* lenses are scored, nothing else."""
        from lensprobe.evaluate import evaluate_split
        from lensprobe.pipeline import build_context

        cfg, ckpt = run
        ctx = build_context(cfg, verbose=False)
        full = evaluate_split(cfg, ckpt, split="test", gallery_split="test")
        sub = evaluate_split(cfg, ckpt, split="test", lenses=ctx.lenses("test"), gallery_split="test")
        assert sub["metrics"]["mtf50_mae"] == pytest.approx(full["metrics"]["mtf50_mae"], rel=1e-6)
        assert sub["n_images"] == full["n_images"]
