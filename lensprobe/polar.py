"""Image-plane <-> descriptor-table polar indexing.

The LensLib table is indexed by (radial field, azimuth).  Mapping it onto image
pixels is the single geometric contract shared by the estimator, the restorer
and the visualisation code, so it is implemented once here.

The index arithmetic is a bit-for-bit port of ``restore_psfmap_from_table`` /
``lookup_psfmap_patch`` in the official BlindCAC baseline
(``basicsr/data/paired_imagepsf_dataset.py``), including its slightly unusual
azimuth convention (angle measured from +y towards +x).  Keeping the convention
identical means a table estimated by this project can be dropped into the
official pipeline unchanged.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Tuple

import numpy as np
import torch

from .constants import IMG_H, IMG_W, N_ANGLE, N_FIELD


def _center(h: int, w: int) -> Tuple[int, int]:
    return h // 2, w // 2


def max_radius(h: int = IMG_H, w: int = IMG_W) -> float:
    """Normalising radius: distance from image centre to the frame corner."""
    cy, cx = _center(h, w)
    return float(math.hypot(cy, cx))


def polar_of(
    y: np.ndarray | torch.Tensor,
    x: np.ndarray | torch.Tensor,
    h: int = IMG_H,
    w: int = IMG_W,
):
    """Return ``(r_norm, angle_deg)`` for absolute pixel coordinates.

    ``r_norm`` is in ``[0, 1]`` (1 = corner) and ``angle_deg`` in ``[0, 360)``.
    """
    cy, cx = _center(h, w)
    dy = y - cy
    dx = x - cx
    if isinstance(y, torch.Tensor):
        dist = torch.sqrt(dy.float() ** 2 + dx.float() ** 2)
        ang = torch.rad2deg(torch.atan2(dx.float(), dy.float()))
    else:
        dist = np.sqrt(np.asarray(dy, dtype=np.float64) ** 2 + np.asarray(dx, dtype=np.float64) ** 2)
        ang = np.degrees(np.arctan2(dx, dy))
    ang = (ang + 360.0) % 360.0
    return dist / max_radius(h, w), ang


def polar_indices(
    y: np.ndarray,
    x: np.ndarray,
    h: int = IMG_H,
    w: int = IMG_W,
    n_field: int = N_FIELD,
    n_angle: int = N_ANGLE,
) -> Tuple[np.ndarray, np.ndarray]:
    """Map absolute pixel coordinates to ``(field_idx, angle_idx)`` table indices."""
    r_norm, ang = polar_of(y, x, h, w)
    field_idx = (r_norm * (n_field - 1)).astype(np.int64)
    field_idx = np.clip(field_idx, 0, n_field - 1)
    angle_idx = ((ang / 360.0) * n_angle).astype(np.int64) % n_angle
    return field_idx, angle_idx


@lru_cache(maxsize=8)
def _index_maps(h: int, w: int, n_field: int, n_angle: int):
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    return polar_indices(yy, xx, h, w, n_field, n_angle)


def table_to_map(
    table: np.ndarray | torch.Tensor,
    h: int = IMG_H,
    w: int = IMG_W,
) -> np.ndarray | torch.Tensor:
    """Expand a ``[F, A, C]`` table into a pixel-aligned ``[H, W, C]`` map."""
    n_field, n_angle = table.shape[0], table.shape[1]
    f_idx, a_idx = _index_maps(int(h), int(w), int(n_field), int(n_angle))
    if isinstance(table, torch.Tensor):
        fi = torch.from_numpy(f_idx).to(table.device)
        ai = torch.from_numpy(a_idx).to(table.device)
        return table[fi, ai]
    return table[f_idx, a_idx]


def table_to_map_patch(
    table: np.ndarray | torch.Tensor,
    top: int,
    left: int,
    patch_h: int,
    patch_w: int,
    h: int = IMG_H,
    w: int = IMG_W,
) -> np.ndarray | torch.Tensor:
    """Pixel-aligned map for a crop, without materialising the full-frame map."""
    n_field, n_angle = table.shape[0], table.shape[1]
    yy, xx = np.meshgrid(
        np.arange(top, top + patch_h), np.arange(left, left + patch_w), indexing="ij"
    )
    f_idx, a_idx = polar_indices(yy, xx, h, w, n_field, n_angle)
    if isinstance(table, torch.Tensor):
        fi = torch.from_numpy(f_idx).to(table.device)
        ai = torch.from_numpy(a_idx).to(table.device)
        return table[fi, ai]
    return table[f_idx, a_idx]


def patch_polar(
    top: int,
    left: int,
    patch_h: int,
    patch_w: int,
    h: int = IMG_H,
    w: int = IMG_W,
) -> Tuple[float, float]:
    """Normalised radius and azimuth (radians) of a patch centre."""
    cy = top + patch_h / 2.0
    cx = left + patch_w / 2.0
    r, ang = polar_of(np.array(cy), np.array(cx), h, w)
    return float(r), float(np.deg2rad(ang))


def flat_index_patch(
    top: int,
    left: int,
    patch_h: int,
    patch_w: int,
    h: int = IMG_H,
    w: int = IMG_W,
    n_field: int = N_FIELD,
    n_angle: int = N_ANGLE,
) -> torch.Tensor:
    """Flattened ``field * n_angle + angle`` index for every pixel of a crop.

    Lets a compressed table (``[B, C, F, A]`` with C small) be expanded straight
    to pixels with a single ``gather``, instead of materialising a 67-channel map
    per crop and then compressing it.  The two are identical for the 1x1
    conditioning stem, and this way costs ~8x less memory and no numpy work in
    the dataloader.
    """
    yy, xx = np.meshgrid(
        np.arange(top, top + patch_h), np.arange(left, left + patch_w), indexing="ij"
    )
    f_idx, a_idx = polar_indices(yy, xx, h, w, n_field, n_angle)
    return torch.from_numpy((f_idx * n_angle + a_idx).astype(np.int64))


def expand_compressed(
    compressed: torch.Tensor,
    tops,
    lefts,
    patch: int,
    h: int,
    w: int,
) -> torch.Tensor:
    """``[B, C, F, A]`` -> ``[B, C, patch, patch]`` using each item's own crop."""
    b, c, n_field, n_angle = compressed.shape
    flat = compressed.reshape(b, c, n_field * n_angle)
    index = torch.stack(
        [
            flat_index_patch(int(tops[i]), int(lefts[i]), patch, patch, h, w, n_field, n_angle)
            for i in range(b)
        ]
    ).to(compressed.device)
    index = index.reshape(b, 1, patch * patch).expand(b, c, patch * patch)
    return torch.gather(flat, 2, index).reshape(b, c, patch, patch)


def fold_sfr(table: torch.Tensor, n_sfr: int, layout: str = "two_sided") -> torch.Tensor:
    """Canonicalise a descriptor table to a one-sided MTF curve.

    The released tables store the SFR two-sided, with DC in the middle of the
    axis (see ``constants.py`` for the measurement that establishes this).
    Averaging the two halves gives the one-sided MTF from DC to Nyquist that
    every metric, loss and plot in this project assumes, and halves the output
    dimension for free.  ``layout='one_sided'`` passes the table through
    unchanged.
    """
    if layout == "one_sided":
        return table
    if layout != "two_sided":
        raise ValueError(f"unknown sfr_layout {layout!r}")
    if n_sfr % 2:
        raise ValueError(f"a two-sided SFR axis must have an even length, got {n_sfr}")
    half = n_sfr // 2
    sfr = table[..., :n_sfr]
    # Pairs index 31 with 32 (both DC), 30 with 33, ... 0 with 63 (both Nyquist).
    # torch has no negative-step slicing, hence flip.
    folded = 0.5 * (sfr[..., :half].flip(-1) + sfr[..., half:])
    return torch.cat([folded, table[..., n_sfr:]], dim=-1)


def unfold_sfr(table: torch.Tensor, n_sfr_folded: int) -> torch.Tensor:
    """Inverse of :func:`fold_sfr` (mirrors the curve) for export.

    Needed only to hand a predicted table back to the official BlindCAC
    pipeline, which expects the two-sided on-disk convention.
    """
    sfr = table[..., :n_sfr_folded]
    return torch.cat([sfr.flip(-1), sfr, table[..., n_sfr_folded:]], dim=-1)


def field_edges(n_field: int = N_FIELD) -> np.ndarray:
    """Normalised-radius upper edge of every field bin (for stratified sampling)."""
    return (np.arange(n_field) + 0.5) / (n_field - 1)


def field_bin_of(r_norm: float | np.ndarray, n_field: int = N_FIELD) -> np.ndarray:
    idx = np.asarray(r_norm) * (n_field - 1)
    return np.clip(idx.astype(np.int64), 0, n_field - 1)


__all__ = [
    "max_radius",
    "polar_of",
    "polar_indices",
    "table_to_map",
    "table_to_map_patch",
    "fold_sfr",
    "unfold_sfr",
    "flat_index_patch",
    "expand_compressed",
    "patch_polar",
    "field_edges",
    "field_bin_of",
]
