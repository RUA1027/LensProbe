"""The machinery behind the lens-diversity experiments (v3 data).

Each test pins a way a "does adding lenses help?" study could silently measure
something else: a split that ignores the new lenses, a basis fitted on the wrong
ones, a pooled mean that weights lenses by how many renders were kept, sampling
that over-draws the lenses with more renders, or a table cache that eats the RAM.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from lensprobe import lenslib as ll
from lensprobe import pipeline as pl
from lensprobe.basis import BasisArrays
from lensprobe.config import Config, load_config
from lensprobe.data import LensPairSampler


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _records(counts):
    """ImageRecords for ``{lens: n_images}`` with deterministic stems."""
    out = []
    for lens, n in counts.items():
        for i in range(n):
            out.append(ll.ImageRecord(f"{lens}-{i:03d}", f"/ab/{lens}-{i:03d}.jpg", "", lens))
    out.sort(key=lambda r: r.stem)
    return out


class _StubLib:
    """Just enough of LensLib for split_from_manifest."""

    def normalise(self, name):
        text = str(name).strip().replace("\\", "/").rsplit("/", 1)[-1]
        return text[:-4] if text.endswith(".pth") else text


# --------------------------------------------------------------------------- #
# per-lens image cap
# --------------------------------------------------------------------------- #
class TestCapPerLens:
    def test_caps_every_lens_and_leaves_short_lenses_alone(self):
        idx = ll.MixLibIndex(_records({"a": 40, "b": 80, "c": 5}))
        capped = idx.cap_per_lens(16, seed=1)
        assert {k: len(v) for k, v in capped.by_lens.items()} == {"a": 16, "b": 16, "c": 5}

    def test_nonpositive_cap_keeps_everything(self):
        idx = ll.MixLibIndex(_records({"a": 40}))
        assert idx.cap_per_lens(0) is idx and idx.cap_per_lens(-3) is idx

    def test_a_lens_keeps_the_same_images_whatever_other_lenses_are_present(self):
        """The 50-lens legacy evaluation must see the images the full evaluation saw."""
        big = ll.MixLibIndex(_records({"a": 40, "b": 40, "c": 40, "d": 40}))
        small = big.restrict(["b", "c"])
        kept_in_big = {r.stem for r in big.cap_per_lens(10, 7).records if r.lens in ("b", "c")}
        kept_in_small = {r.stem for r in small.cap_per_lens(10, 7).records}
        assert kept_in_big == kept_in_small

    def test_images_kept_at_k_are_a_subset_of_those_kept_at_k_plus_one(self):
        idx = ll.MixLibIndex(_records({"a": 60}))
        small = {r.stem for r in idx.cap_per_lens(8, 3).records}
        large = {r.stem for r in idx.cap_per_lens(16, 3).records}
        assert small < large

    def test_seed_changes_the_choice_and_order_is_preserved(self):
        idx = ll.MixLibIndex(_records({"a": 60, "b": 60}))
        a, b = idx.cap_per_lens(8, 1), idx.cap_per_lens(8, 2)
        assert {r.stem for r in a.records} != {r.stem for r in b.records}
        stems = [r.stem for r in a.records]
        assert stems == sorted(stems)


# --------------------------------------------------------------------------- #
# splits: coverage in both directions
# --------------------------------------------------------------------------- #
def _cfg_with_split(tmp_path, **data):
    cfg = Config()
    cfg.data.split_file = str(tmp_path / "splits" / "split.json")
    for key, value in data.items():
        setattr(cfg.data, key, value)
    return cfg


class TestSplitCoverage:
    SPLIT = {"train": ["a", "b"], "val": ["c"], "test": ["d"]}

    def test_complete_split_passes(self):
        assert ll.check_split_covers(self.SPLIT, ["a", "b", "c", "d"], "x") == []

    def test_lenses_with_images_but_no_split_are_an_error(self):
        with pytest.raises(ll.StaleSplit, match="2 further lenses"):
            ll.check_split_covers(self.SPLIT, ["a", "b", "c", "d", "e", "f"], "split file x")

    def test_can_be_accepted_explicitly_and_says_so(self, capsys):
        out = ll.check_split_covers(self.SPLIT, ["a", "e"], "x", allow_unassigned=True)
        assert out == ["e"] and "WARNING" in capsys.readouterr().out

    def test_a_split_file_written_for_a_smaller_library_is_rejected(self, tmp_path):
        """The v2 split reused against the v3 library: 2,641 lenses would be ignored."""
        cfg = _cfg_with_split(tmp_path)
        path = Path(cfg.data.split_file)
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(self.SPLIT), encoding="utf-8")
        with pytest.raises(ll.StaleSplit):
            ll.get_or_make_split(cfg, ["a", "b", "c", "d", "e"], verbose=False)
        cfg.data.allow_unassigned_lenses = True
        assert ll.get_or_make_split(cfg, ["a", "b", "c", "d", "e"], verbose=False)["train"] == ["a", "b"]

    def test_the_old_direction_still_fails(self, tmp_path):
        cfg = _cfg_with_split(tmp_path)
        path = Path(cfg.data.split_file)
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(self.SPLIT), encoding="utf-8")
        with pytest.raises(ValueError, match="absent from the library"):
            ll.get_or_make_split(cfg, ["a", "b", "c"], verbose=False)

    def test_manifest_that_omits_lenses_fails_before_writing_a_split_file(self, tmp_path):
        manifest = tmp_path / "m.json"
        manifest.write_text(json.dumps(self.SPLIT), encoding="utf-8")
        cfg = _cfg_with_split(tmp_path, manifest=str(manifest))
        with pytest.raises(ll.StaleSplit):
            ll.get_or_make_split(cfg, ["a", "b", "c", "d", "e"], verbose=False, lenslib=_StubLib())
        assert not Path(cfg.data.split_file).exists(), "a rejected split must not be left behind"

    def test_generated_split_covers_everything(self, tmp_path):
        cfg = _cfg_with_split(tmp_path)
        names = [f"l{i:02d}" for i in range(20)]
        split = ll.get_or_make_split(cfg, names, verbose=False)
        assert set(split["train"]) | set(split["val"]) | set(split["test"]) == set(names)


# --------------------------------------------------------------------------- #
# nested training subsets
# --------------------------------------------------------------------------- #
class TestTrainPriority:
    TRAIN = {"train": [f"l{i:03d}" for i in range(60)]}

    def test_legacy_lenses_lead_and_the_rest_are_shuffled(self):
        first = ["l007", "l003", "l050"]
        order = ll.train_priority(self.TRAIN, seed=1, first=first)
        assert order[:3] == ["l003", "l007", "l050"] and sorted(order) == sorted(self.TRAIN["train"])
        assert order[3:] != sorted(order[3:])

    def test_deterministic_and_seed_sensitive(self):
        a = ll.train_priority(self.TRAIN, 1)
        assert a == ll.train_priority(self.TRAIN, 1) and a != ll.train_priority(self.TRAIN, 2)

    def test_leading_names_not_in_train_are_ignored(self):
        order = ll.train_priority(self.TRAIN, 0, first=["nope", "l001"])
        assert order[0] == "l001" and "nope" not in order

    def test_manifest_split_carries_legacy_membership_and_a_priority_order(self, tmp_path):
        names = [f"l{i:02d}" for i in range(30)]
        legacy = {"train": names[:6], "val": names[6:7], "test": names[7:8]}
        manifest = {
            "seed": 42, "train": names[:6] + names[10:26], "val": [names[6]] + names[26:28],
            "test": [names[7]] + names[28:30], "legacy_split": legacy,
        }
        path = tmp_path / "m.json"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        split = ll.split_from_manifest(path, _StubLib(), names, verbose=False)
        assert split["legacy"] == {k: sorted(v) for k, v in legacy.items()}
        assert split["train_priority"][:6] == sorted(legacy["train"])
        assert sorted(split["train_priority"]) == split["train"]

    def test_max_train_lenses_takes_a_nested_prefix(self):
        names = [f"l{i:03d}" for i in range(100)]
        split = {"train": names, "train_priority": ll.train_priority({"train": names}, 5, names[:10])}
        sets = {}
        for n in (10, 25, 60):
            cfg = Config()
            cfg.data.max_train_lenses = n
            sets[n] = set(pl.effective_train_lenses(split, cfg))
            assert len(sets[n]) == n
        assert sets[10] == set(names[:10]) and sets[10] < sets[25] < sets[60]

    def test_zero_or_oversized_cap_means_all(self):
        split = {"train": ["a", "b", "c"]}
        for n in (0, 3, 99):
            cfg = Config()
            cfg.data.max_train_lenses = n
            assert pl.effective_train_lenses(split, cfg) == ["a", "b", "c"]


# --------------------------------------------------------------------------- #
# the basis remembers which lenses it was fitted on
# --------------------------------------------------------------------------- #
@pytest.fixture()
def tiny_world(tmp_path):
    """12 lenses of 4 x 6 x 5 tables, a library, a config and a Context."""
    lib_dir = tmp_path / "psf_sfr"
    lib_dir.mkdir()
    g = torch.Generator().manual_seed(0)
    names = [f"lens{i:02d}" for i in range(12)]
    for n in names:
        torch.save(torch.randn(4, 6, 5, generator=g), lib_dir / f"{n}.pth")
    cfg = Config()
    cfg.data.n_field, cfg.data.n_angle, cfg.data.n_feat = 4, 6, 5
    cfg.data.n_sfr, cfg.data.n_fwhm, cfg.data.sfr_layout = 4, 1, "one_sided"
    cfg.basis.rank_feat, cfg.basis.rank_table = 3, 4
    cfg.basis.path = str(tmp_path / "basis.pt")
    lib = ll.LensLib(lib_dir, (4, 6, 5), cache_size=0)
    split = {"train": names[:8], "val": names[8:10], "test": names[10:]}
    ctx = pl.Context(cfg=cfg, paths=None, lenslib=lib, index=None, split=split, split_full=split)
    return SimpleNamespace(ctx=ctx, cfg=cfg, names=names, tmp=tmp_path)


def _count_fits(monkeypatch):
    calls = []
    real = pl.fit_basis

    def spy(*args, **kwargs):
        calls.append(len(args[0]))
        return real(*args, **kwargs)

    monkeypatch.setattr(pl, "fit_basis", spy)
    return calls


class TestBasisSignature:
    def test_digest_ignores_order_and_duplicates(self):
        assert ll.names_digest(["b", "a", "a"]) == ll.names_digest(["a", "b"])
        assert ll.names_digest(["a"]) != ll.names_digest(["a", "b"])

    def test_signature_survives_a_save_load_round_trip(self, tiny_world):
        pl.build_basis(tiny_world.ctx, verbose=False)
        arrays = BasisArrays.load(tiny_world.cfg.basis.path)
        assert arrays.lens_signature == ll.names_digest(tiny_world.ctx.lenses("train"))

    def test_a_file_without_a_signature_still_loads(self, tiny_world):
        pl.build_basis(tiny_world.ctx, verbose=False)
        payload = torch.load(tiny_world.cfg.basis.path, weights_only=True)
        payload.pop("lens_signature")
        torch.save(payload, tiny_world.cfg.basis.path)
        assert BasisArrays.load(tiny_world.cfg.basis.path).lens_signature == ""

    def test_matching_lenses_reuse_the_file(self, tiny_world, monkeypatch):
        pl.build_basis(tiny_world.ctx, verbose=False)
        calls = _count_fits(monkeypatch)
        pl.build_basis(tiny_world.ctx, verbose=False, on_mismatch="error")
        assert calls == []

    def test_different_training_lenses_refit_when_training(self, tiny_world, monkeypatch):
        pl.build_basis(tiny_world.ctx, verbose=False)
        before = BasisArrays.load(tiny_world.cfg.basis.path).lens_signature
        tiny_world.ctx.split["train"] = tiny_world.names[:5]      # e.g. data.max_train_lenses=5
        calls = _count_fits(monkeypatch)
        pl.build_basis(tiny_world.ctx, verbose=False, on_mismatch="refit")
        assert calls == [5]
        after = BasisArrays.load(tiny_world.cfg.basis.path)
        assert after.lens_signature == ll.names_digest(tiny_world.names[:5]) != before
        assert after.n_lenses == 5

    def test_different_training_lenses_are_an_error_when_evaluating(self, tiny_world, monkeypatch):
        pl.build_basis(tiny_world.ctx, verbose=False)
        stored = Path(tiny_world.cfg.basis.path).read_bytes()
        tiny_world.ctx.split["train"] = tiny_world.names[:5]
        calls = _count_fits(monkeypatch)
        with pytest.raises(pl.StaleBasis, match="fitted on 8 lenses"):
            pl.build_basis(tiny_world.ctx, verbose=False, on_mismatch="error")
        assert calls == [] and Path(tiny_world.cfg.basis.path).read_bytes() == stored

    def test_warn_mode_keeps_the_file_and_says_so(self, tiny_world, capsys):
        pl.build_basis(tiny_world.ctx, verbose=False)
        stored = Path(tiny_world.cfg.basis.path).read_bytes()
        tiny_world.ctx.split["train"] = tiny_world.names[:5]
        pl.build_basis(tiny_world.ctx, verbose=True, on_mismatch="warn")
        assert "WARNING" in capsys.readouterr().out
        assert Path(tiny_world.cfg.basis.path).read_bytes() == stored

    def test_a_legacy_file_is_accepted_with_a_note(self, tiny_world, capsys, monkeypatch):
        pl.build_basis(tiny_world.ctx, verbose=False)
        payload = torch.load(tiny_world.cfg.basis.path, weights_only=True)
        payload.pop("lens_signature")
        torch.save(payload, tiny_world.cfg.basis.path)
        calls = _count_fits(monkeypatch)
        pl.build_basis(tiny_world.ctx, verbose=True, on_mismatch="error")
        assert calls == [] and "predates lens signatures" in capsys.readouterr().out

    def test_bad_mode_is_rejected(self, tiny_world):
        with pytest.raises(ValueError):
            pl.build_basis(tiny_world.ctx, on_mismatch="sometimes")

    def test_fit_lenses_limits_what_is_hashed(self, tiny_world):
        tiny_world.cfg.basis.fit_lenses = 4
        pl.build_basis(tiny_world.ctx, verbose=False)
        assert BasisArrays.load(tiny_world.cfg.basis.path).lens_signature == ll.names_digest(
            tiny_world.names[:4]
        )


class TestCeilingCoversTheWholeSplit:
    def test_default_uses_every_lens(self, tiny_world):
        basis = pl.build_basis(tiny_world.ctx, verbose=False)
        loaded = []
        real = tiny_world.ctx.lenslib.load
        tiny_world.ctx.lenslib.load = lambda n: (loaded.append(n), real(n))[1]
        pl.basis_ceiling(tiny_world.ctx, basis, "train")
        assert sorted(loaded) == sorted(tiny_world.ctx.lenses("train"))

    def test_an_explicit_limit_still_limits(self, tiny_world):
        basis = pl.build_basis(tiny_world.ctx, verbose=False)
        loaded = []
        real = tiny_world.ctx.lenslib.load
        tiny_world.ctx.lenslib.load = lambda n: (loaded.append(n), real(n))[1]
        pl.basis_ceiling(tiny_world.ctx, basis, "train", limit=3)
        assert len(loaded) == 3

    def test_more_than_256_lenses_are_not_silently_truncated(self):
        """The old default dropped the tail of the (name-sorted) list."""
        import inspect

        assert inspect.signature(pl.basis_ceiling).parameters["limit"].default == 0


# --------------------------------------------------------------------------- #
# lens-first sampling
# --------------------------------------------------------------------------- #
class TestLensBalancedSampling:
    def _dataset(self, counts):
        return SimpleNamespace(records=_records(counts))

    def test_lenses_are_drawn_uniformly_however_many_images_each_has(self):
        ds = self._dataset({"few": 10, "many": 80})
        sampler = LensPairSampler(ds, batch_size=1, group=1, iterations=6000, seed=0)
        drawn = Counter(ds.records[i].lens for batch in sampler for i in batch)
        share = drawn["few"] / sum(drawn.values())
        assert 0.47 < share < 0.53, share            # per-image shuffling would give ~0.11

    def test_group_two_puts_two_photographs_of_one_lens_in_each_pair(self):
        ds = self._dataset({"a": 5, "b": 5, "c": 5})
        for batch in LensPairSampler(ds, batch_size=4, group=2, iterations=50, seed=1):
            lenses = [ds.records[i].lens for i in batch]
            assert lenses[0] == lenses[1] and lenses[2] == lenses[3]


# --------------------------------------------------------------------------- #
# the cache that would have eaten the RAM
# --------------------------------------------------------------------------- #
class TestTableCache:
    def test_default_is_small_enough_for_the_grown_library(self):
        # per-worker cost: 64 x 48 x 35 float32 = 430 KB a table
        per_process_mb = Config().data.table_cache * 64 * 48 * 35 * 4 / 2**20
        assert per_process_mb < 300, f"{per_process_mb:.0f} MB per DataLoader worker"

    def test_v3_config_keeps_it_small_too(self):
        cfg = load_config(str(Path(__file__).resolve().parents[1] / "configs" / "blindcac_v3.yaml"))
        assert cfg.data.table_cache <= 512 and cfg.data.eval_images_per_lens == 16


# --------------------------------------------------------------------------- #
# end to end on a small synthetic dataset
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def mini(tmp_path_factory):
    from lensprobe.synth import build_fixture

    root = tmp_path_factory.mktemp("mini")
    summary = build_fixture(
        root, n_lenses=14, images_per_lens=3, height=160, width=224, seed=3,
        n_field=8, n_angle=12, n_sfr=16, n_fwhm=3, verbose=False,
    )
    return SimpleNamespace(root=root, config=summary["config"], lenses=summary["lenses"])


def _mini_cfg(mini, *extra):
    return load_config(mini.config, [
        "data.num_workers=0", "train.amp=false", "basis.rank_feat=4", "basis.rank_table=6",
        f"data.split_file={(mini.root / 'splits' / 'lens_split.json').as_posix()}",
        f"basis.path={(mini.root / 'splits' / 'basis.pt').as_posix()}", *extra,
    ])


@pytest.fixture()
def clean_splits(mini):
    import shutil

    shutil.rmtree(mini.root / "splits", ignore_errors=True)
    yield
    shutil.rmtree(mini.root / "splits", ignore_errors=True)


class TestOnADatasetWithoutGt:
    @pytest.fixture()
    def no_gt(self, tmp_path):
        from lensprobe.synth import build_fixture

        summary = build_fixture(
            tmp_path, n_lenses=6, images_per_lens=2, height=160, width=224, seed=4,
            n_field=8, n_angle=12, n_sfr=16, n_fwhm=3, verbose=False,
        )
        import shutil

        shutil.rmtree(tmp_path / "split_MixLib" / "MixLib_32401l40i" / "hybrid" / "gt")
        return load_config(summary["config"], ["data.num_workers=0", "train.amp=false"])

    def test_paths_resolve_without_gt(self, no_gt):
        paths = ll.resolve_paths(no_gt)
        assert paths.missing() == [] and paths.gt is None and not paths.has_gt

    def test_an_empty_gt_directory_counts_as_absent(self, no_gt):
        (Path(no_gt.data.root) / "split_MixLib" / "MixLib_32401l40i" / "hybrid" / "gt").mkdir()
        assert ll.resolve_paths(no_gt).gt is None

    def test_context_builds_and_records_carry_no_gt(self, no_gt):
        ctx = pl.build_context(no_gt, verbose=False)
        assert len(ctx.index) == 12 and all(r.gt == "" for r in ctx.index.records)

    def test_the_estimator_reads_a_batch(self, no_gt):
        ctx = pl.build_context(no_gt, verbose=False)
        batch = next(iter(pl.probe_loader(ctx, "val", batch_size=2, training=False)))
        assert batch["patches"].shape[0] == 2 and torch.isfinite(batch["table"]).all()

    def test_restoration_refuses_and_says_why(self, no_gt):
        ctx = pl.build_context(no_gt, verbose=False)
        with pytest.raises(RuntimeError, match="needs the sharp .gt. renders"):
            pl.restore_loader(ctx, "val")

    def test_verify_passes_without_gt(self, no_gt):
        from lensprobe.dataprobe import verify_dataset

        report = verify_dataset(no_gt, n_samples=6, verbose=False)
        assert report["ok"], [r for r in report["checks"] if not r[1]]


class TestLoaderCaps:
    def test_eval_cap_applies_to_val_and_to_training_lenses_evaluated_as_such(self, mini, clean_splits):
        cfg = _mini_cfg(mini, "data.eval_images_per_lens=2")
        ctx = pl.build_context(cfg, verbose=False)
        val = pl.probe_loader(ctx, "val", batch_size=1, training=False)
        assert len(val.dataset) == 2 * len(ctx.lenses("val"))
        tr = pl.probe_loader(ctx, "train", batch_size=1, training=False)
        assert len(tr.dataset) == 2 * len(ctx.lenses("train"))

    def test_train_cap_is_separate(self, mini, clean_splits):
        cfg = _mini_cfg(mini, "data.eval_images_per_lens=3", "data.train_images_per_lens=1")
        ctx = pl.build_context(cfg, verbose=False)
        train = pl.probe_loader(ctx, "train", batch_size=2, iterations=2)
        assert len(train.batch_sampler.by_lens) == len(ctx.lenses("train"))
        assert all(len(v) == 1 for v in train.batch_sampler.by_lens.values())

    def test_training_loader_is_lens_first_with_and_without_the_contrastive_loss(self, mini, clean_splits):
        for contrastive, group in ((0.05, 2), (0.0, 1)):
            cfg = _mini_cfg(mini, f"loss.contrastive={contrastive}")
            ctx = pl.build_context(cfg, verbose=False)
            loader = pl.probe_loader(ctx, "train", batch_size=4, iterations=3)
            assert isinstance(loader.batch_sampler, LensPairSampler) and loader.batch_sampler.group == group


class TestMaxTrainLenses:
    def test_effective_split_basis_and_untouched_heldout_lenses(self, mini, clean_splits):
        full = pl.build_context(_mini_cfg(mini), verbose=False)
        cfg = _mini_cfg(mini, "data.max_train_lenses=4")
        ctx = pl.build_context(cfg, verbose=False)
        assert len(ctx.lenses("train")) == 4 and set(ctx.lenses("train")) <= set(full.lenses("train"))
        assert ctx.lenses("val") == full.lenses("val") and ctx.lenses("test") == full.lenses("test")
        assert ctx.split_full["train"] == full.lenses("train")

        pl.build_basis(ctx, verbose=False)
        stored = BasisArrays.load(cfg.basis.path)
        assert stored.n_lenses == 4 and stored.lens_signature == ll.names_digest(ctx.lenses("train"))

        # the loaders only ever see those lenses
        seen = {r.lens for r in pl.probe_loader(ctx, "train", batch_size=1, iterations=1).dataset.records}
        assert seen == set(ctx.lenses("train"))

    def test_subsets_are_nested(self, mini, clean_splits):
        small = pl.build_context(_mini_cfg(mini, "data.max_train_lenses=3"), verbose=False).lenses("train")
        large = pl.build_context(_mini_cfg(mini, "data.max_train_lenses=6"), verbose=False).lenses("train")
        assert set(small) < set(large)

    def test_switching_n_without_changing_the_basis_path_is_caught_when_evaluating(self, mini, clean_splits):
        ctx6 = pl.build_context(_mini_cfg(mini, "data.max_train_lenses=6"), verbose=False)
        pl.build_basis(ctx6, verbose=False)
        ctx3 = pl.build_context(_mini_cfg(mini, "data.max_train_lenses=3"), verbose=False)
        with pytest.raises(pl.StaleBasis):
            pl.build_basis(ctx3, verbose=False, on_mismatch="error")


class TestIndexFingerprint:
    def test_unchanged_dataset_reuses_the_cache(self, mini, clean_splits, monkeypatch):
        cfg = _mini_cfg(mini)
        paths, lib = ll.resolve_paths(cfg), None
        lib = ll.LensLib(paths.psf_sfr, cfg.data.table_shape_out if False else
                         (cfg.data.n_field, cfg.data.n_angle, cfg.data.n_feat),
                         n_sfr=cfg.data.n_sfr, layout=cfg.data.sfr_layout)
        ll.get_or_build_index(cfg, paths, lib, verbose=False)
        calls = []
        real = ll.MixLibIndex.build
        monkeypatch.setattr(ll.MixLibIndex, "build", classmethod(lambda c, *a, **k: (calls.append(1), real.__func__(c, *a, **k))[1]))
        ll.get_or_build_index(cfg, paths, lib, verbose=False)
        assert calls == []

    def test_same_image_count_but_different_images_rebuilds(self, mini, clean_splits, monkeypatch):
        cfg = _mini_cfg(mini)
        paths = ll.resolve_paths(cfg)
        lib = ll.LensLib(paths.psf_sfr, (cfg.data.n_field, cfg.data.n_angle, cfg.data.n_feat),
                         n_sfr=cfg.data.n_sfr, layout=cfg.data.sfr_layout)
        ll.get_or_build_index(cfg, paths, lib, verbose=False)

        ab, label = Path(paths.ab), Path(paths.label)
        a, b = ab / "0000-0000.jpg", ab / "0000-0099.jpg"
        victim = ab / "0001-0001.jpg"
        saved = (victim.read_bytes(), (label / "0001-0001.txt").read_text(encoding="utf-8"))
        try:
            b.write_bytes(a.read_bytes())                                  # a new image ...
            (label / "0000-0099.txt").write_text((label / "0000-0000.txt").read_text(encoding="utf-8"), encoding="utf-8")
            victim.unlink()                                                # ... and one gone: same count
            (label / "0001-0001.txt").unlink()
            calls = []
            real = ll.MixLibIndex.build
            monkeypatch.setattr(ll.MixLibIndex, "build", classmethod(lambda c, *a_, **k: (calls.append(1), real.__func__(c, *a_, **k))[1]))
            ll.get_or_build_index(cfg, paths, lib, verbose=False)
            assert calls == [1], "an index built for different images was reused"
        finally:
            b.unlink(missing_ok=True)
            (label / "0000-0099.txt").unlink(missing_ok=True)
            victim.write_bytes(saved[0])
            (label / "0001-0001.txt").write_text(saved[1], encoding="utf-8")


class TestEmaIsNotSilentlyIgnored:
    def test_nonzero_decay_is_refused(self, mini):
        from lensprobe.train_probe import train_probe

        cfg = _mini_cfg(mini, "train.ema_decay=0.999")
        with pytest.raises(NotImplementedError, match="ema_decay"):
            train_probe(cfg)


class TestConfigDrift:
    def _stored(self, **data):
        cfg = load_config(None)
        for k, v in data.items():
            setattr(cfg.data, k, v)
        return cfg.to_dict()

    def test_identical_configs_have_no_drift(self):
        from lensprobe.evaluate import config_drift

        assert config_drift(load_config(None), self._stored()) == []

    def test_a_forgotten_max_train_lenses_is_reported(self):
        from lensprobe.evaluate import config_drift

        cfg = load_config(None, ["data.max_train_lenses=800"])
        drift = config_drift(cfg, self._stored())
        assert len(drift) == 1 and "max_train_lenses" in drift[0] and "800" in drift[0]

    def test_paths_and_workers_do_not_count(self):
        from lensprobe.evaluate import config_drift

        cfg = load_config(None, ["data.root=/elsewhere", "data.num_workers=3", "basis.path=/x.pt",
                                 "data.split_file=/y.json", "experiment.out_dir=/z", "train.amp_dtype=float16"])
        assert config_drift(cfg, self._stored()) == []

    def test_model_changes_count(self):
        from lensprobe.evaluate import config_drift

        cfg = load_config(None, ["model.dim=64"])
        assert any(line.startswith("model.dim") for line in config_drift(cfg, self._stored()))

    def test_an_old_checkpoint_lacking_new_keys_is_read_as_the_defaults(self):
        from lensprobe.evaluate import config_drift

        stored = self._stored()
        for key in ("max_train_lenses", "train_images_per_lens", "eval_images_per_lens"):
            stored["data"].pop(key)
        assert config_drift(load_config(None), stored) == []
        assert config_drift(load_config(None, ["data.eval_images_per_lens=16"]), stored)

    def test_tuples_and_lists_compare_equal(self):
        from lensprobe.evaluate import config_drift

        stored = json.loads(json.dumps(self._stored()))        # tuples became lists, as in a checkpoint
        assert config_drift(load_config(None), stored) == []


# --------------------------------------------------------------------------- #
# the whole v3 path, small: manifest split -> N lenses -> train (no fingerprint loss) -> evaluate
# --------------------------------------------------------------------------- #
class TestWholePath:
    @pytest.fixture()
    def arm(self, mini, clean_splits):
        """A manifest shaped like the v3 one (legacy membership inside a larger split)."""
        names = sorted(mini.lenses)
        legacy = {"train": names[:4], "val": names[4:5], "test": names[5:6]}
        manifest = {
            "seed": 7,
            "train": names[:4] + names[6:10], "val": [names[4]] + names[10:12],
            "test": [names[5]] + names[12:14], "legacy_split": legacy,
        }
        (mini.root / "subset_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        yield SimpleNamespace(names=names, legacy=legacy, manifest=manifest)
        (mini.root / "subset_manifest.json").unlink(missing_ok=True)

    def _cfg(self, mini, run, *extra):
        return _mini_cfg(
            mini, "data.manifest=subset_manifest.json", "data.eval_images_per_lens=2",
            f"experiment.out_dir={(mini.root / 'runs').as_posix()}", f"experiment.name={run}",
            "train.iterations=4", "train.eval_interval=4", "train.eval_images=12", "train.save_interval=4",
            "train.batch_size=4", "train.log_interval=2", "train.ridge_images=12", *extra,
        )

    def test_legacy_lenses_lead_the_nested_training_subsets(self, mini, arm):
        small = pl.build_context(self._cfg(mini, "t", "data.max_train_lenses=4"), verbose=False)
        assert small.lenses("train") == sorted(arm.legacy["train"])       # N = legacy size reproduces the old set
        assert small.legacy == {k: sorted(v) for k, v in arm.legacy.items()}
        big = pl.build_context(self._cfg(mini, "t", "data.max_train_lenses=6"), verbose=False)
        assert set(small.lenses("train")) < set(big.lenses("train"))
        assert set(big.lenses("train")) <= set(arm.manifest["train"])

    def test_train_without_the_fingerprint_loss_then_evaluate_and_compare(self, mini, arm):
        from lensprobe import gap
        from lensprobe.evaluate import config_drift, evaluate_split
        from lensprobe.train_probe import train_probe

        cfg = self._cfg(mini, "arm", "data.max_train_lenses=4", "loss.contrastive=0")
        train_probe(cfg)
        ckpt = mini.root / "runs" / "arm" / "checkpoints" / "best.pt"
        assert ckpt.is_file()

        # the checkpoint knows what it was trained on, and the evaluation reports it
        stored = torch.load(ckpt, map_location="cpu", weights_only=False)["config"]
        assert stored["data"]["max_train_lenses"] == 4 and stored["loss"]["contrastive"] == 0
        assert config_drift(cfg, stored) == []
        res = evaluate_split(cfg, ckpt, split="test")
        assert res["n_train_lenses"] == 4 and res["n_train_lenses_available"] == 8
        assert res["n_lenses"] == 3 and res["eval_images_per_lens"] == 2
        assert res["n_images"] == 3 * 2                                    # capped: 3 lenses x 2 images

        # blind identification is now scored from running statistics; it must equal the reference
        # computed the old way, from every predicted table collected and concatenated
        from lensprobe.metrics import retrieval_metrics
        from lensprobe.models import build_model

        ctx = pl.build_context(cfg, verbose=False)
        model = build_model(cfg, pl.build_basis(ctx, verbose=False, on_mismatch="error"), "lensprobe")
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["model"])
        model.eval()
        preds, lenses = [], []
        with torch.no_grad():
            for batch in pl.probe_loader(ctx, "test", batch_size=cfg.train.batch_size, training=False):
                preds.append(model(batch["patches"], batch["coords"])["table"].float())
                lenses += batch["lens"]
        gallery_tables, gallery_names = pl.gallery(ctx, "test")
        reference = retrieval_metrics(torch.cat(preds), gallery_tables, gallery_names, lenses)
        for key in ("recall@1", "recall@5", "median_rank"):
            assert res["retrieval"][key] == pytest.approx(reference[key], abs=1e-9), key

        # a notebook whose EXTRA_SETS lost max_train_lenses is caught twice: by the drift check ...
        forgot = self._cfg(mini, "arm", "loss.contrastive=0")
        assert any("max_train_lenses" in line for line in config_drift(forgot, stored))
        # ... and, if that check were skipped, by the basis signature -- not by a wrong number
        with pytest.raises(pl.StaleBasis):
            evaluate_split(forgot, ckpt, split="test")

        # same lenses as the earlier subset: the one-lens "legacy test" set
        summary = gap.lens_set_summary(cfg, ckpt, pl.build_context(cfg, verbose=False).legacy["test"], n_boot=50)
        assert summary["lenses"] == sorted(arm.legacy["test"]) and set(summary["per_lens"]) == set(summary["lenses"])
        assert summary["ceiling"] < summary["mean_baseline"]

    def test_the_basis_is_per_arm(self, mini, arm):
        a = self._cfg(mini, "a", "data.max_train_lenses=4", f"basis.path={(mini.root / 'splits' / 'a.pt').as_posix()}")
        b = self._cfg(mini, "b", "data.max_train_lenses=6", f"basis.path={(mini.root / 'splits' / 'b.pt').as_posix()}")
        for cfg in (a, b):
            pl.build_basis(pl.build_context(cfg, verbose=False), verbose=False)
        assert BasisArrays.load(a.basis.path).n_lenses == 4 and BasisArrays.load(b.basis.path).n_lenses == 6
        assert BasisArrays.load(a.basis.path).lens_signature != BasisArrays.load(b.basis.path).lens_signature

    def test_a_manifest_that_misses_a_lens_stops_the_run_before_any_training(self, mini, arm):
        m = dict(arm.manifest)
        m["train"] = m["train"][:-1]                                       # one lens with images but in no split
        (mini.root / "subset_manifest.json").write_text(json.dumps(m), encoding="utf-8")
        with pytest.raises(ll.StaleSplit):
            pl.build_context(self._cfg(mini, "x"), verbose=False)
