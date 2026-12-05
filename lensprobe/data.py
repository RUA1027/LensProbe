"""Datasets and the polar patch sampler.

Two datasets, both driven by the same lens-level split:

``ProbeDataset``
    One item = one photograph, reduced to a *set* of patches tagged with their
    polar image coordinate, plus the ground-truth descriptor table of the lens
    that took it.  This is the metrology task.

``RestorationDataset``
    One item = an aberrated/sharp crop pair, optionally accompanied by the same
    patch set so a frozen estimator can produce a *strictly blind, per-image*
    conditioning table inside the training loop.  This is the utility check.

Why patches and not the whole frame
-----------------------------------
Aberration evidence is local (it is a property of the field point) but weak
(one patch of an ordinary scene barely constrains an MTF curve).  Feeding a set
of patches, each carrying its own ``(r, phi)``, lets the model average evidence
over many field points instead of resolving a 1920x1280 frame at full
resolution -- which is what makes the estimator small enough to be practical.
"""

from __future__ import annotations

import random
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .config import Config
from .features import gradient_energy
from .lenslib import LensLib, MixLibIndex
from .polar import table_to_map_patch


# --------------------------------------------------------------------------- #
# io
# --------------------------------------------------------------------------- #
def load_image(path: str | Path) -> torch.Tensor:
    """Read an image as a ``[3, H, W]`` float tensor in [0, 1]."""
    with Image.open(path) as handle:
        array = np.array(handle.convert("RGB"), dtype=np.uint8, copy=True)
    return torch.from_numpy(array).permute(2, 0, 1).float().div_(255.0)


# --------------------------------------------------------------------------- #
# polar patch sampling
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=32)
def _candidate_grid(h: int, w: int, patch: int, stride: int):
    """All admissible top-left positions with their polar coordinates.

    Cached per geometry: the grid never changes within a run, so this costs one
    pass at start-up rather than one per sample.
    """
    tops = np.arange(0, max(h - patch, 0) + 1, stride)
    lefts = np.arange(0, max(w - patch, 0) + 1, stride)
    if tops.size == 0:
        tops = np.array([0])
    if lefts.size == 0:
        lefts = np.array([0])
    grid_t, grid_l = np.meshgrid(tops, lefts, indexing="ij")
    grid_t, grid_l = grid_t.reshape(-1), grid_l.reshape(-1)

    cy, cx = h / 2.0, w / 2.0
    yy = grid_t + patch / 2.0 - cy
    xx = grid_l + patch / 2.0 - cx
    radii = np.hypot(yy, xx) / float(np.hypot(h // 2, w // 2))
    angles = np.deg2rad((np.degrees(np.arctan2(xx, yy)) + 360.0) % 360.0)
    return grid_t, grid_l, radii, angles


@lru_cache(maxsize=64)
def _polar_buckets(h: int, w: int, patch: int, stride: int, n_strata: int, n_az: int):
    """Candidate indices bucketed by (radial stratum, azimuth sector)."""
    _, _, radii, angles = _candidate_grid(h, w, patch, stride)
    r_max = float(radii.max()) if radii.size else 1.0
    edges = np.linspace(0.0, r_max + 1e-6, n_strata + 1)
    az_idx = np.clip((angles / (2 * np.pi) * n_az).astype(np.int64), 0, n_az - 1)

    buckets: List[List[np.ndarray]] = []
    for s in range(n_strata):
        in_ring = (radii >= edges[s]) & (radii < edges[s + 1])
        if not in_ring.any():  # thin rings can be empty on small frames
            in_ring = np.abs(radii - 0.5 * (edges[s] + edges[s + 1])) < (r_max / n_strata)
        sectors = []
        for a in range(n_az):
            idx = np.nonzero(in_ring & (az_idx == a))[0]
            if idx.size == 0:
                idx = np.nonzero(in_ring)[0]
            if idx.size == 0:
                idx = np.arange(radii.size)
            sectors.append(idx)
        buckets.append(sectors)
    return buckets


def sample_patches(
    image: torch.Tensor,
    n_patches: int,
    patch: int,
    n_strata: int,
    rng: random.Random,
    oversample: int = 3,
    keep_quantile: float = 0.25,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Draw a patch set that covers the polar field and prefers textured content.

    Coverage is stratified twice -- over radius (aberration grows with field) and
    over azimuth (asymmetry is exactly what a decentred element produces), so a
    single frame yields evidence about the whole field rather than whichever
    corner happened to be busy.  Within each (ring, sector) cell the most
    textured candidate wins, because flat content carries no MTF information.

    Returns ``(patches [N, 3, P, P], coords [N, 2])`` where ``coords`` holds the
    normalised radius and the azimuth in radians of each patch centre.
    """
    _, h, w = image.shape
    stride = max(patch // 2, 1)
    grid_t, grid_l, radii, angles = _candidate_grid(h, w, patch, stride)

    per_stratum = max(1, n_patches // n_strata)
    remainder = n_patches - per_stratum * n_strata
    n_az = max(1, per_stratum)
    buckets = _polar_buckets(h, w, patch, stride, n_strata, n_az)

    picks: List[int] = []
    for s in range(n_strata):
        want = per_stratum + (1 if s < remainder else 0)
        for k in range(want):
            pool = buckets[s][k % n_az]
            n_cand = max(1, int(max(oversample, 1))) if keep_quantile > 0 else 1
            cand = [int(pool[rng.randrange(pool.size)]) for _ in range(n_cand)]
            if n_cand > 1:
                crops = torch.stack(
                    [
                        image[:, grid_t[i] : grid_t[i] + patch, grid_l[i] : grid_l[i] + patch]
                        for i in cand
                    ],
                    dim=0,
                )
                cand = [cand[int(torch.argmax(gradient_energy(crops)))]]
            picks.append(cand[0])

    patches = torch.stack(
        [image[:, grid_t[i] : grid_t[i] + patch, grid_l[i] : grid_l[i] + patch] for i in picks],
        dim=0,
    )
    coords = torch.from_numpy(
        np.stack([radii[picks], angles[picks]], axis=1).astype(np.float32)
    )
    return patches, coords


# --------------------------------------------------------------------------- #
# planted-defect augmentation
# --------------------------------------------------------------------------- #
def plant_defect(
    patches: torch.Tensor,
    coords: torch.Tensor,
    table: torch.Tensor,
    cfg: Config,
    rng: random.Random,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Simulate a decentred / tilted module on an already-aberrated sample.

    Every lens in the released library is rotationally symmetric by design, so a
    model trained on them alone never sees an assembly defect and learns to
    shrink any asymmetry toward the symmetric mean.  Planting defects puts the
    QC application back in distribution.

    The defect is applied *per patch* rather than to the full frame: the extra
    width varies with ``r^2`` and so is nearly constant across a 128-pixel patch,
    which turns an expensive spatially-varying convolution into one small uniform
    blur per patch.  The label is exact regardless -- MTFs multiply and Gaussian
    widths add in quadrature (see ``lensprobe/asymmetry.py``).
    """
    from .asymmetry import defect_sigma, perturb_table
    from .synth import _blur_uniform

    lo, hi = cfg.patch.defect_amplitude
    amplitude = rng.uniform(float(lo), float(hi))
    order = int(rng.choice(list(cfg.patch.defect_orders)))
    phase = rng.uniform(0.0, 2.0 * np.pi)

    sigma = defect_sigma(
        coords[:, 0].numpy().astype(np.float64),
        coords[:, 1].numpy().astype(np.float64),
        amplitude,
        order,
        phase,
    )
    out = patches.clone()
    for i, s in enumerate(sigma):
        if s > 0.05:
            out[i] = _blur_uniform(patches[i : i + 1], float(s))[0]
    return out, perturb_table(table, cfg.data.n_sfr_out, amplitude, order, phase)


# --------------------------------------------------------------------------- #
# metrology dataset
# --------------------------------------------------------------------------- #
class ProbeDataset(Dataset):
    """Photograph -> (patch set, ground-truth descriptor table)."""

    def __init__(
        self,
        cfg: Config,
        index: MixLibIndex,
        lenslib: LensLib,
        lenses: Sequence[str],
        split: str = "train",
        lens_ids: Optional[Dict[str, int]] = None,
    ) -> None:
        self.cfg = cfg
        self.split = split
        self.train = split == "train"
        self.lenslib = lenslib
        self.records = index.restrict(lenses).records
        if not self.records:
            raise RuntimeError(f"no images for split {split!r} -- is the lens split stale?")
        names = sorted({r.lens for r in self.records})
        self.lens_ids = lens_ids if lens_ids is not None else {n: i for i, n in enumerate(names)}
        self.n_patches = cfg.patch.n_train if self.train else cfg.patch.n_eval

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        record = self.records[idx]
        image = load_image(record.ab)
        # Deterministic at eval time so repeated runs are comparable.
        seed = self.cfg.patch.jitter_seed + idx if not self.train else random.getrandbits(31)
        rng = random.Random(seed)
        patches, coords = sample_patches(
            image,
            self.n_patches,
            self.cfg.patch.size,
            self.cfg.patch.n_strata,
            rng,
            oversample=self.cfg.patch.oversample,
            keep_quantile=self.cfg.patch.min_gradient_quantile,
        )
        table = self.lenslib.load(record.lens)
        if self.train and self.cfg.patch.defect_prob > 0 and rng.random() < self.cfg.patch.defect_prob:
            patches, table = plant_defect(patches, coords, table, self.cfg, rng)
        return {
            "patches": patches,
            "coords": coords,
            "table": table,
            "lens_id": self.lens_ids.get(record.lens, -1),
            "lens": record.lens,
            "stem": record.stem,
        }


class LensPairSampler(torch.utils.data.Sampler):
    """Yield batches built from ``batch_size / group`` lenses, ``group`` shots each.

    Random sampling over ~3200 lenses almost never puts two views of the same
    lens in one batch, which would leave the fingerprint loss with no positive
    pairs and silence the strongest consistency signal available: two photographs
    through the same lens must produce the *same* measurement.
    """

    def __init__(
        self,
        dataset: "ProbeDataset",
        batch_size: int,
        group: int = 2,
        iterations: int = 10**9,
        seed: int = 0,
    ) -> None:
        self.by_lens: Dict[str, List[int]] = {}
        for i, record in enumerate(dataset.records):
            self.by_lens.setdefault(record.lens, []).append(i)
        self.lenses = [k for k, v in self.by_lens.items() if len(v) >= 1]
        self.batch_size = int(batch_size)
        self.group = max(1, min(int(group), self.batch_size))
        self.iterations = int(iterations)
        self.rng = random.Random(seed)

    def __iter__(self):
        n_groups = max(1, self.batch_size // self.group)
        for _ in range(self.iterations):
            batch: List[int] = []
            for _ in range(n_groups):
                lens = self.lenses[self.rng.randrange(len(self.lenses))]
                pool = self.by_lens[lens]
                for _ in range(self.group):
                    batch.append(pool[self.rng.randrange(len(pool))])
            yield batch[: self.batch_size]

    def __len__(self) -> int:
        return self.iterations


def probe_collate(batch: List[Dict[str, object]]) -> Dict[str, object]:
    return {
        "patches": torch.stack([b["patches"] for b in batch]),
        "coords": torch.stack([b["coords"] for b in batch]),
        "table": torch.stack([b["table"] for b in batch]),
        "lens_id": torch.tensor([b["lens_id"] for b in batch], dtype=torch.long),
        "lens": [b["lens"] for b in batch],
        "stem": [b["stem"] for b in batch],
    }


# --------------------------------------------------------------------------- #
# restoration dataset
# --------------------------------------------------------------------------- #
class RestorationDataset(Dataset):
    """Aberrated/sharp crop pairs, with the field-aligned conditioning map.

    When ``condition == 'pred'`` the item also carries a patch set drawn from the
    *same* aberrated frame, so the training loop can run a frozen estimator and
    build the conditioning map from a strictly blind, per-image prediction.
    """

    def __init__(
        self,
        cfg: Config,
        index: MixLibIndex,
        lenslib: LensLib,
        lenses: Sequence[str],
        split: str = "train",
    ) -> None:
        self.cfg = cfg
        self.split = split
        self.train = split == "train"
        self.lenslib = lenslib
        records = index.restrict(lenses).records
        if not records:
            raise RuntimeError(f"no images for split {split!r}")
        # Restoration is the one consumer of the sharp renders.  A dataset extracted
        # without gt/ (it is two thirds of the image bytes and the estimator never
        # reads it) must fail here, saying why -- not as an empty-batch error later.
        self.records = [r for r in records if r.gt]
        if not self.records:
            raise RuntimeError(
                f"the restoration experiment needs the sharp (gt) renders, but none of the "
                f"{len(records)} images of split {split!r} has one -- this dataset was "
                "extracted without gt/. Extract it again with `build_subset.py --gt`."
            )
        self.crop = int(cfg.restore.crop)
        self.condition = cfg.restore.condition
        self.needs_patches = self.condition == "pred"

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        record = self.records[idx]
        lq_full = load_image(record.ab)
        gt_full = load_image(record.gt)
        _, h, w = lq_full.shape
        crop = min(self.crop, h, w)

        rng = random.Random(self.cfg.patch.jitter_seed + idx if not self.train else random.getrandbits(31))
        top = rng.randrange(0, max(h - crop, 0) + 1)
        left = rng.randrange(0, max(w - crop, 0) + 1)
        lq = lq_full[:, top : top + crop, left : left + crop].contiguous()
        gt = gt_full[:, top : top + crop, left : left + crop].contiguous()

        table = self.lenslib.load(record.lens)
        item: Dict[str, object] = {
            "lq": lq,
            "gt": gt,
            "table": table,
            "top": top,
            "left": left,
            "crop": crop,
            "img_h": h,
            "img_w": w,
            "lens": record.lens,
            "stem": record.stem,
        }
        if self.needs_patches:
            patches, coords = sample_patches(
                lq_full,
                self.cfg.patch.n_eval if not self.train else self.cfg.patch.n_train,
                self.cfg.patch.size,
                self.cfg.patch.n_strata,
                rng,
                oversample=self.cfg.patch.oversample,
                keep_quantile=self.cfg.patch.min_gradient_quantile,
            )
            item["patches"] = patches
            item["coords"] = coords
        return item


def restore_collate(batch: List[Dict[str, object]]) -> Dict[str, object]:
    out: Dict[str, object] = {
        "lq": torch.stack([b["lq"] for b in batch]),
        "gt": torch.stack([b["gt"] for b in batch]),
        "table": torch.stack([b["table"] for b in batch]),
        "top": torch.tensor([b["top"] for b in batch], dtype=torch.long),
        "left": torch.tensor([b["left"] for b in batch], dtype=torch.long),
        "crop": torch.tensor([b["crop"] for b in batch], dtype=torch.long),
        "img_h": torch.tensor([b["img_h"] for b in batch], dtype=torch.long),
        "img_w": torch.tensor([b["img_w"] for b in batch], dtype=torch.long),
        "lens": [b["lens"] for b in batch],
        "stem": [b["stem"] for b in batch],
    }
    if "patches" in batch[0]:
        out["patches"] = torch.stack([b["patches"] for b in batch])
        out["coords"] = torch.stack([b["coords"] for b in batch])
    return out


__all__ = [
    "load_image",
    "sample_patches",
    "plant_defect",
    "LensPairSampler",
    "ProbeDataset",
    "probe_collate",
    "RestorationDataset",
    "restore_collate",
]
