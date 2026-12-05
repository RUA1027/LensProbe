"""The subset builder's extension logic, on synthetic archives' metadata.

`extend_manifest` decides which lenses a model is *tested* on, so a slip here
silently contaminates every later number.  These tests pin the invariants the
data hand-off depends on: earlier splits survive, new lenses are dealt to the
splits at random but reproducibly, and image choice is a pure function of
(seed, lens).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "build_subset.py"


@pytest.fixture(scope="module")
def bs():
    spec = importlib.util.spec_from_file_location("build_subset_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _world(n_lenses=40, renders=6):
    """label_map ``{image: lens file}`` and table index for ``n_lenses`` lenses."""
    label_map, tables = {}, {}
    for i in range(n_lenses):
        lens = f"piece{i % 3}_lens{i:03d}"
        tables[lens] = f"AODLib/psf_sfr/{lens}.pth"
        for r in range(renders):
            label_map[f"{i:04d}-{r:04d}"] = f"{lens}.pth"
    return label_map, tables


def _previous(label_map, tables, n=10):
    lenses = sorted(tables)[:n]
    return {
        "seed": 42,
        "n_lenses": n,
        "selected_lenses": lenses,
        "train": lenses[:6],
        "val": lenses[6:8],
        "test": lenses[8:10],
        "images_per_lens": 4,
    }


class TestExtendManifest:
    def test_keeps_every_earlier_split_member(self, bs):
        lm, tb = _world()
        prev = _previous(lm, tb)
        out = bs.extend_manifest(prev, lm, tb, n_lenses=0, seed=1, val_total=6, test_total=8)
        for key in ("train", "val", "test"):
            assert set(prev[key]) <= set(out[key])
        assert out["legacy_split"] == {k: prev[k] for k in ("train", "val", "test")}

    def test_hits_requested_sizes_and_partitions_the_set(self, bs):
        lm, tb = _world()
        out = bs.extend_manifest(_previous(lm, tb), lm, tb, n_lenses=0, seed=1, val_total=6, test_total=8)
        assert out["n_lenses"] == 40
        assert (len(out["val"]), len(out["test"]), len(out["train"])) == (6, 8, 26)
        sets = [set(out[k]) for k in ("train", "val", "test")]
        assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
        assert set().union(*sets) == set(out["selected_lenses"])

    def test_deterministic_and_seed_sensitive(self, bs):
        lm, tb = _world()
        prev = _previous(lm, tb)
        a = bs.extend_manifest(prev, lm, tb, 0, 1, 6, 8)
        b = bs.extend_manifest(prev, lm, tb, 0, 1, 6, 8)
        c = bs.extend_manifest(prev, lm, tb, 0, 2, 6, 8)
        assert a["test"] == b["test"]
        assert a["test"] != c["test"]

    def test_lens_without_table_is_never_selected(self, bs):
        lm, tb = _world()
        dropped = sorted(tb)[-1]
        tb = {k: v for k, v in tb.items() if k != dropped}
        out = bs.extend_manifest(_previous(lm, tb), lm, tb, 0, 1)
        assert dropped not in out["selected_lenses"]

    def test_partial_extension(self, bs):
        lm, tb = _world()
        out = bs.extend_manifest(_previous(lm, tb), lm, tb, n_lenses=25, seed=1, val_total=4, test_total=4)
        assert out["n_lenses"] == 25
        assert set(out["legacy_lenses"]) <= set(out["selected_lenses"])

    def test_refuses_to_shrink_below_the_kept_lenses(self, bs):
        lm, tb = _world()
        with pytest.raises(SystemExit):
            bs.extend_manifest(_previous(lm, tb), lm, tb, n_lenses=5, seed=1)

    def test_refuses_when_earlier_lens_missing_from_archive(self, bs):
        lm, tb = _world()
        prev = _previous(lm, tb)
        prev["selected_lenses"] = prev["selected_lenses"] + ["piece9_not_in_this_release"]
        with pytest.raises(RuntimeError, match="not in these archives"):
            bs.extend_manifest(prev, lm, tb, 0, 1)

    def test_targets_cannot_starve_train(self, bs):
        lm, tb = _world(n_lenses=14)
        with pytest.raises(SystemExit):
            bs.extend_manifest(_previous(lm, tb), lm, tb, 0, 1, val_total=10, test_total=10)


class TestPickImages:
    STEMS = [f"s{i:03d}" for i in range(30)]

    def test_is_a_pure_function_of_seed_and_lens(self, bs):
        assert bs.pick_images(self.STEMS, "lensA", 8, 42) == bs.pick_images(list(reversed(self.STEMS)), "lensA", 8, 42)

    def test_other_lens_or_seed_gives_other_images(self, bs):
        base = bs.pick_images(self.STEMS, "lensA", 8, 42)
        assert base != bs.pick_images(self.STEMS, "lensB", 8, 42)
        assert base != bs.pick_images(self.STEMS, "lensA", 8, 43)

    def test_asking_for_more_only_adds_images(self, bs):
        small = set(bs.pick_images(self.STEMS, "lensA", 8, 42))
        large = set(bs.pick_images(self.STEMS, "lensA", 16, 42))
        assert small < large and len(large) == 16

    def test_zero_or_oversized_k_returns_everything(self, bs):
        assert bs.pick_images(self.STEMS, "lensA", 0, 42) == sorted(self.STEMS)
        assert bs.pick_images(self.STEMS, "lensA", 99, 42) == sorted(self.STEMS)


class TestVerifyOptionalGt:
    def _build(self, tmp_path, with_gt):
        hybrid = tmp_path / "images" / "MixLib_32401l40i" / "hybrid"
        for sub in ("ab", "label") + (("gt",) if with_gt else ()):
            (hybrid / sub).mkdir(parents=True)
        (tmp_path / "psf_sfr").mkdir()
        (tmp_path / "psf_sfr" / "lensA.pth").write_bytes(b"x")
        for stem in ("0001-0001", "0001-0002"):
            (hybrid / "ab" / f"{stem}.jpg").write_bytes(b"j")
            (hybrid / "label" / f"{stem}.txt").write_text("lensA.pth", encoding="utf-8")
            if with_gt:
                (hybrid / "gt" / f"{stem}.jpg").write_bytes(b"j")
        return tmp_path

    def test_subset_without_gt_verifies(self, bs, tmp_path):
        assert bs.verify_subset(self._build(tmp_path, with_gt=False)) is True

    def test_gt_present_but_incomplete_still_fails(self, bs, tmp_path):
        root = self._build(tmp_path, with_gt=True)
        next((root / "images" / "MixLib_32401l40i" / "hybrid" / "gt").iterdir()).unlink()
        assert bs.verify_subset(root) is False


class TestFamilyBalance:
    def test_new_val_and_test_lenses_mirror_the_library_family_mix(self, bs):
        label_map, tables = {}, {}
        # a 3:1 mix of two families, big enough for the proportions to be tight
        for i in range(400):
            fam = "all" if i % 4 else "piece"
            lens = f"{fam}_lens{i:04d}"
            tables[lens] = f"x/psf_sfr/{lens}.pth"
            label_map[f"{i:04d}-0000"] = f"{lens}.pth"
        legacy = sorted(tables)[:4]
        prev = {"seed": 1, "n_lenses": 4, "selected_lenses": legacy,
                "train": legacy[:2], "val": legacy[2:3], "test": legacy[3:]}
        out = bs.extend_manifest(prev, label_map, tables, 0, seed=3, val_total=60, test_total=120)
        for key, size in (("val", 60), ("test", 120)):
            frac = sum(s.startswith("all") for s in out[key]) / size
            assert abs(frac - 0.75) < 0.05, (key, frac)


class TestPackWithoutGt:
    """pack_for_colab must accept an ab+label-only dataset (the v3 layout)."""

    @pytest.fixture(scope="class")
    def pack(self):
        path = SCRIPT.with_name("pack_for_colab.py")
        spec = importlib.util.spec_from_file_location("pack_for_colab_under_test", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module

    def _dataset(self, root, gt):
        hybrid = root / "images" / "MixLib_32401l40i" / "hybrid"
        for sub in ("ab", "label") + (("gt",) if gt else ()):
            (hybrid / sub).mkdir(parents=True)
        (root / "psf_sfr").mkdir()
        for lens in ("lensA", "lensB"):
            (root / "psf_sfr" / f"{lens}.pth").write_bytes(b"t")
            for r in range(3):
                stem = f"{lens}-{r}"
                (hybrid / "ab" / f"{stem}.jpg").write_bytes(b"a")
                (hybrid / "label" / f"{stem}.txt").write_text(f"{lens}.pth", encoding="utf-8")
                if gt:
                    (hybrid / "gt" / f"{stem}.jpg").write_bytes(b"g")
        return root

    def test_ab_only_dataset_is_packed(self, pack, tmp_path):
        members, kept, n_lenses = pack.collect(self._dataset(tmp_path, gt=False), 0, 1)
        assert (kept, n_lenses) == (6, 2)
        assert not any(p.parent.name == "gt" for p in members)
        assert sum(p.parent.name == "ab" for p in members) == 6

    def test_gt_is_left_out_by_default_even_when_present(self, pack, tmp_path):
        members, kept, _ = pack.collect(self._dataset(tmp_path, gt=True), 0, 1)
        assert kept == 6 and not any(p.parent.name == "gt" for p in members)

    def test_gt_can_be_requested(self, pack, tmp_path):
        members, kept, _ = pack.collect(self._dataset(tmp_path, gt=True), 0, 1, include_gt=True)
        assert kept == 6 and sum(p.parent.name == "gt" for p in members) == 6
