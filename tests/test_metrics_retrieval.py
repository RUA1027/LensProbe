"""Streaming blind-identification must give the same answer as the reference, in constant memory.

The reference ``retrieval_metrics`` needs every predicted table at once.  At v3 scale
(4,800 test images, 430 KB a table) that is ~10 GB of live tensors, which killed a
12.7 GB Colab kernel at the end of an otherwise finished evaluation.
``RetrievalAccumulator`` replaces it in the evaluation paths; these tests pin that it
is the *same metric*, not a similar one.
"""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest
import torch

from lensprobe import evaluate, train_probe
from lensprobe.metrics import RetrievalAccumulator, retrieval_metrics

ROOT = Path(__file__).resolve().parents[1]


def _world(n_img=57, n_gal=11, shape=(4, 6, 5), noise=2.4, seed=0, unknown_every=0):
    """Predictions = their lens's table + noise.

    The gallery tables share a large common part (as real lens tables do) and differ
    by a small one, and the noise is tuned so that all four reported numbers sit
    strictly between "chance" and "perfect" -- otherwise "the two implementations
    agree" would be true of any implementation.
    """
    g = torch.Generator().manual_seed(seed)
    base = 2.0 * torch.randn(*shape, generator=g) + 3.0
    gallery = base + 0.25 * torch.randn(n_gal, *shape, generator=g)
    names = [f"lens{i:02d}" for i in range(n_gal)]
    truth = [names[i % n_gal] for i in range(n_img)]
    if unknown_every:
        truth = [("stranger" if i % unknown_every == 0 else t) for i, t in enumerate(truth)]
    pred = torch.stack([gallery[names.index(t)] if t in names else torch.randn(*shape, generator=g) for t in truth])
    pred = pred + noise * torch.randn(pred.shape, generator=g)
    return pred, gallery, names, truth


def _stream(pred, gallery, names, truth, batch):
    acc = RetrievalAccumulator(gallery, names)
    for lo in range(0, len(truth), batch):
        acc.update(pred[lo:lo + batch], truth[lo:lo + batch])
    return acc


class TestSameMetricAsTheReference:
    @pytest.mark.parametrize("noise", [1.6, 2.4, 3.2])
    @pytest.mark.parametrize("batch", [1, 8, 57])
    def test_matches_on_noisy_copies_of_the_gallery(self, noise, batch):
        pred, gallery, names, truth = _world(noise=noise)
        want = retrieval_metrics(pred, gallery, names, truth)
        got = _stream(pred, gallery, names, truth, batch).compute()
        assert got == pytest.approx(want, abs=1e-9)
        assert set(got) == {"recall@1", "recall@5", "recall@10", "median_rank"}

    def test_the_comparison_is_not_vacuous(self):
        out = _stream(*_world(), 8).compute()
        assert 0.2 < out["recall@1"] < 0.7, out        # a metric stuck at 0 or 1 would match anything
        assert out["recall@5"] < 1.0 and out["median_rank"] > 1.0, out

    def test_matches_when_some_lenses_are_not_in_the_gallery(self):
        pred, gallery, names, truth = _world(unknown_every=4)
        assert "stranger" in truth
        want = retrieval_metrics(pred, gallery, names, truth)
        got = _stream(pred, gallery, names, truth, 5).compute()
        assert got == pytest.approx(want, abs=1e-9)

    def test_matches_with_a_large_common_offset_and_scale(self):
        """The global standardisation is the whole trick; a big offset would expose a slip in it."""
        pred, gallery, names, truth = _world()
        pred = 37.0 + 5.0 * pred
        want = retrieval_metrics(pred, gallery, names, truth)
        assert _stream(pred, gallery, names, truth, 7).compute() == pytest.approx(want, abs=1e-9)

    def test_same_answer_however_the_images_are_batched(self):
        pred, gallery, names, truth = _world()
        results = [_stream(pred, gallery, names, truth, b).compute() for b in (1, 4, 9, 57)]
        assert all(r == results[0] for r in results)

    def test_a_real_table_shape(self):
        pred, gallery, names, truth = _world(n_img=24, n_gal=6, shape=(64, 48, 35))
        want = retrieval_metrics(pred, gallery, names, truth)
        assert _stream(pred, gallery, names, truth, 8).compute() == pytest.approx(want, abs=1e-9)


class TestDoesNotKeepThePredictions:
    def test_what_is_kept_is_a_few_numbers_per_image_not_a_table(self):
        n_img, n_gal, shape = 200, 30, (64, 48, 35)
        pred, gallery, names, truth = _world(n_img=n_img, n_gal=n_gal, shape=shape)
        acc = _stream(pred, gallery, names, truth, 8)
        kept = sum(t.numel() for t in acc._s1 + acc._s2 + acc._dots)
        assert kept == n_img * (n_gal + 2)
        table = 64 * 48 * 35
        assert kept < 0.01 * n_img * table, "stored size must not scale with the table size"

    def test_the_evaluation_paths_no_longer_collect_predictions(self):
        for module in (evaluate, train_probe):
            source = inspect.getsource(module)
            assert "torch.cat(all_pred)" not in source and "torch.cat(preds)" not in source, module.__name__
            assert "RetrievalAccumulator" in source, module.__name__

    def test_the_reference_is_documented_as_the_memory_hungry_one(self):
        assert "RetrievalAccumulator" in (retrieval_metrics.__doc__ or "")


class TestEdgeCases:
    def test_nothing_fed_in_gives_nan_recalls(self):
        _, gallery, names, _ = _world()
        out = RetrievalAccumulator(gallery, names).compute()
        assert all(v != v for v in out.values())

    def test_no_known_lens_gives_nan_recalls(self):
        pred, gallery, names, _ = _world(n_img=10)
        acc = RetrievalAccumulator(gallery, names)
        acc.update(pred, ["stranger"] * 10)
        assert all(v != v for k, v in acc.compute().items() if k.startswith("recall"))

    def test_a_single_image_does_not_divide_by_zero(self):
        pred, gallery, names, truth = _world(n_img=1)
        out = RetrievalAccumulator(gallery, names)
        out.update(pred, truth)
        assert "recall@1" in out.compute()

    def test_gallery_and_predictions_may_live_on_different_devices_types(self):
        """CPU predictions with a gallery handed over as a different dtype must not raise."""
        pred, gallery, names, truth = _world()
        acc = RetrievalAccumulator(gallery.double(), names)
        acc.update(pred.half().float(), truth)
        assert 0.0 <= acc.compute()["recall@1"] <= 1.0

    def test_length_counts_images(self):
        pred, gallery, names, truth = _world(n_img=20)
        assert len(_stream(pred, gallery, names, truth, 6)) == 20
