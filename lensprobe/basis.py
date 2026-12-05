"""Low-rank physical basis for the aberration descriptor table.

Regressing 64 x 48 x 67 = 205,824 free numbers from one photograph is both
statistically hopeless and physically wrong: the tables of a lens library are
not arbitrary tensors.  A rotationally-designed lens has a descriptor field that
varies smoothly with radius, smoothly and near-periodically with azimuth, and
whose per-point descriptor is a monotone MTF curve plus three widths.  The
family therefore lives on a very low-dimensional manifold.

We estimate that manifold directly from the training lenses with a *separable*
two-stage PCA:

    stage 1   over the 67-dim descriptor axis      -> rank_feat  (e.g. 12)
    stage 2   over the (field x angle x rank_feat) -> rank_table (e.g. 96)

Stage 1 is fitted from streaming second moments (never materialising the
9.9M x 67 matrix); stage 2 from a randomised SVD.  The network then predicts
``rank_table`` coefficients, and the decoder is a fixed linear map.  Benefits:

* the output is ~2000x smaller than the raw table, so the regression is
  well-posed from a single image;
* every decoded table is, by construction, inside the span of real lenses;
* the explained-variance curve is itself a measurement -- it tells us the
  intrinsic dimensionality of the LensLib aberration manifold.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn

from .config import BasisConfig


# --------------------------------------------------------------------------- #
# fitting
# --------------------------------------------------------------------------- #
@dataclass
class BasisArrays:
    feat_mean: torch.Tensor  # [C]
    feat_std: torch.Tensor  # [C]
    feat_vecs: torch.Tensor  # [C, rank_feat]
    table_mean: torch.Tensor  # [F*A*rank_feat]
    table_vecs: torch.Tensor  # [F*A*rank_feat, rank_table]
    coef_std: torch.Tensor  # [rank_table] -- for whitening the regression target
    shape: Sequence[int]  # (F, A, C)
    feat_explained: torch.Tensor
    table_explained: torch.Tensor
    n_lenses: int
    #: fingerprint of the lenses the basis was fitted on ("" for files written
    #: before it existed).  A basis is only leak-free relative to a training set,
    #: so a file must be able to say which one it came from.
    lens_signature: str = ""

    def to_payload(self) -> Dict[str, object]:
        return {
            "feat_mean": self.feat_mean,
            "feat_std": self.feat_std,
            "feat_vecs": self.feat_vecs,
            "table_mean": self.table_mean,
            "table_vecs": self.table_vecs,
            "coef_std": self.coef_std,
            "shape": list(self.shape),
            "feat_explained": self.feat_explained,
            "table_explained": self.table_explained,
            "n_lenses": self.n_lenses,
            "lens_signature": self.lens_signature,
        }

    @classmethod
    def from_payload(cls, payload: Dict[str, object]) -> "BasisArrays":
        return cls(
            feat_mean=payload["feat_mean"],
            feat_std=payload["feat_std"],
            feat_vecs=payload["feat_vecs"],
            table_mean=payload["table_mean"],
            table_vecs=payload["table_vecs"],
            coef_std=payload["coef_std"],
            shape=tuple(payload["shape"]),
            feat_explained=payload["feat_explained"],
            table_explained=payload["table_explained"],
            n_lenses=int(payload["n_lenses"]),
            lens_signature=str(payload.get("lens_signature", "")),
        )

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.to_payload(), target)

    @staticmethod
    def load(path: str | Path) -> "BasisArrays":
        return BasisArrays.from_payload(torch.load(path, map_location="cpu", weights_only=True))


def randomise(arrays: BasisArrays, seed: int = 0) -> BasisArrays:
    """Replace the fitted directions by a random orthonormal frame (ablation).

    Same rank, same decoder algebra, no knowledge of what real lenses look like.
    The gap against :func:`fit_basis` is the value of the *learned* subspace as
    opposed to low-rank structure in general.
    """
    generator = torch.Generator().manual_seed(int(seed))
    d2, rank = arrays.table_vecs.shape
    random_mat = torch.randn(d2, rank, generator=generator)
    q, _ = torch.linalg.qr(random_mat)
    out = BasisArrays(**{**arrays.__dict__})
    out.table_vecs = q[:, :rank].contiguous()
    out.coef_std = torch.ones(rank)
    return out


def augment_with_harmonics(
    arrays: BasisArrays,
    orders: Sequence[int],
    radial_powers: Sequence[float] = (2.0, 3.0),
    feat_channels: int = 2,
    verbose: bool = True,
) -> BasisArrays:
    """Add explicit azimuthal-harmonic directions to the fitted table basis.

    Why this exists.  The released labels are *exactly* 180-degree periodic in
    azimuth, so every odd azimuthal order is identically zero in the training
    tables -- and therefore absent from the span of a basis fitted on them.
    A basis-constrained estimator then cannot output an odd-order asymmetry at
    all: measured on this release, **0 %** of a planted order-1 (decentre-like)
    defect survives a round trip through the fitted basis, against 49 % at
    order 4.  That is a structural impossibility, not a training failure, and no
    amount of data or augmentation can fix it.

    Appending analytic ``cos(k phi)`` / ``sin(k phi)`` directions (modulated by a
    few radial profiles) makes those orders representable, at the cost of a
    slightly larger and no-longer-purely-empirical output space.  Off by default:
    the headline metrology numbers should be measured in the basis the data
    actually spans.
    """
    if not orders:
        return arrays
    f, a, _ = (int(v) for v in arrays.shape)
    rank_feat = int(arrays.feat_vecs.shape[1])
    channels = max(1, min(int(feat_channels), rank_feat))

    radius = torch.linspace(0.0, 1.0, f).view(f, 1, 1)
    phi = ((torch.arange(a, dtype=torch.float32) + 0.5) * (2 * math.pi / a)).view(1, a, 1)

    extra = []
    for order in orders:
        for power in radial_powers:
            for phase_fn in (torch.cos, torch.sin):
                field = (radius**float(power)) * phase_fn(float(order) * phi)  # [F, A, 1]
                for channel in range(channels):
                    direction = torch.zeros(f, a, rank_feat)
                    direction[..., channel] = field[..., 0]
                    extra.append(direction.reshape(-1))
    if not extra:
        return arrays

    stacked = torch.stack(extra, dim=1)  # [F*A*rank_feat, n_extra]
    combined = torch.cat([arrays.table_vecs, stacked], dim=1)
    # QR keeps the fitted directions first and orthogonalises the new ones
    # against them, so the original subspace is preserved exactly.
    q, r = torch.linalg.qr(combined)
    keep = torch.diagonal(r).abs() > 1e-6
    q = q[:, keep].contiguous()

    out = BasisArrays(**{**arrays.__dict__})
    out.table_vecs = q
    old_rank = arrays.table_vecs.shape[1]
    std = torch.ones(q.shape[1])
    std[:old_rank] = arrays.coef_std[: min(old_rank, arrays.coef_std.numel())]
    out.coef_std = std
    if verbose:
        print(
            f"[basis] augmented with azimuthal orders {list(orders)}: "
            f"rank {old_rank} -> {q.shape[1]}"
        )
    return out


def fit_basis(
    tables: Sequence[torch.Tensor],
    rank_feat: int,
    rank_table: int,
    verbose: bool = True,
) -> BasisArrays:
    """Fit the two-stage basis from a sequence of ``[F, A, C]`` tables."""
    if len(tables) < 2:
        raise ValueError("need at least two lenses to fit a basis")
    shape = tuple(tables[0].shape)
    f, a, c = shape
    n = len(tables)
    rank_feat = int(min(rank_feat, c))
    rank_table = int(min(rank_table, n - 1, f * a * rank_feat))

    # -- stage 1: streaming moments over the descriptor axis ---------------
    total = torch.zeros(c, dtype=torch.float64)
    total_sq = torch.zeros(c, dtype=torch.float64)
    count = 0
    for table in tables:
        flat = table.reshape(-1, c).double()
        total += flat.sum(0)
        total_sq += (flat**2).sum(0)
        count += flat.shape[0]
    feat_mean = (total / count).float()
    var = (total_sq / count) - (total / count) ** 2
    feat_std = var.clamp_min(1e-10).sqrt().float()

    gram = torch.zeros(c, c, dtype=torch.float64)
    for table in tables:
        z = ((table.reshape(-1, c) - feat_mean) / feat_std).double()
        gram += z.T @ z
    gram /= count
    evals, evecs = torch.linalg.eigh(gram)
    order = torch.argsort(evals, descending=True)
    evals, evecs = evals[order], evecs[:, order]
    feat_vecs = evecs[:, :rank_feat].float().contiguous()
    feat_explained = (evals / evals.clamp_min(0).sum()).float()
    if verbose:
        cumulative = feat_explained[:rank_feat].sum().item()
        print(f"[basis] stage 1: rank {rank_feat}/{c} explains {cumulative * 100:.3f}% of descriptor variance")

    # -- stage 2: randomised PCA over the reduced tables -------------------
    d2 = f * a * rank_feat
    approx_gb = n * d2 * 4 / 1e9
    if verbose:
        print(f"[basis] stage 2: reduced matrix {n} x {d2} ({approx_gb:.2f} GB)")
    if approx_gb > 8.0:
        raise MemoryError(
            f"stage-2 matrix would need {approx_gb:.1f} GB; lower basis.rank_feat or set "
            "basis.fit_lenses to subsample the training lenses"
        )
    reduced = torch.empty(n, d2, dtype=torch.float32)
    for i, table in enumerate(tables):
        z = (table.reshape(-1, c) - feat_mean) / feat_std
        reduced[i] = (z @ feat_vecs).reshape(-1)
    table_mean = reduced.mean(dim=0)
    centred = reduced - table_mean
    q = int(min(rank_table + 8, n - 1, d2))
    _, s, v = torch.pca_lowrank(centred, q=q, center=False, niter=4)
    table_vecs = v[:, :rank_table].contiguous()
    total_var = (centred**2).sum()
    table_explained = (s**2 / total_var.clamp_min(1e-12)).float()
    if verbose:
        cumulative = table_explained[:rank_table].sum().item()
        print(f"[basis] stage 2: rank {rank_table} explains {cumulative * 100:.3f}% of table variance")

    coefs = centred @ table_vecs
    coef_std = coefs.std(dim=0).clamp_min(1e-6)
    return BasisArrays(
        feat_mean=feat_mean,
        feat_std=feat_std,
        feat_vecs=feat_vecs,
        table_mean=table_mean,
        table_vecs=table_vecs,
        coef_std=coef_std,
        shape=shape,
        feat_explained=feat_explained,
        table_explained=table_explained,
        n_lenses=n,
    )


# --------------------------------------------------------------------------- #
# encode / decode module
# --------------------------------------------------------------------------- #
class TableBasis(nn.Module):
    """Fixed (or fine-tunable) linear codec between tables and coefficients.

    ``encode`` turns a ground-truth table into whitened coefficients (the
    regression target); ``decode`` turns predicted coefficients back into a
    table.  Both directions are exact inverses up to the truncation residual,
    which ``residual_table`` exposes so it can be reported as the ceiling on any
    basis-constrained estimator.
    """

    def __init__(self, arrays: BasisArrays, cfg: Optional[BasisConfig] = None) -> None:
        super().__init__()
        cfg = cfg or BasisConfig()
        self.shape = tuple(int(v) for v in arrays.shape)
        self.rank = int(arrays.table_vecs.shape[1])
        self.rank_feat = int(arrays.feat_vecs.shape[1])
        self.monotone_sfr = bool(cfg.monotone_sfr)
        self.clamp_sfr = bool(cfg.clamp_sfr)
        self.n_sfr: int = self.shape[2]  # overwritten by set_semantics()

        def add(name: str, tensor: torch.Tensor) -> None:
            tensor = tensor.detach().clone().float()
            if cfg.trainable and name in {"feat_vecs", "table_vecs"}:
                self.register_parameter(name, nn.Parameter(tensor))
            else:
                self.register_buffer(name, tensor)

        add("feat_mean", arrays.feat_mean)
        add("feat_std", arrays.feat_std)
        add("feat_vecs", arrays.feat_vecs)
        add("table_mean", arrays.table_mean)
        add("table_vecs", arrays.table_vecs)
        add("coef_std", arrays.coef_std)

    def set_semantics(self, n_sfr: int) -> None:
        """Tell the codec how many leading dims are the (monotone) SFR curve."""
        self.n_sfr = int(n_sfr)

    # -- codec -------------------------------------------------------------
    def standardise(self, table: torch.Tensor) -> torch.Tensor:
        """Per-descriptor-dim z-scored table (the space the L1 loss lives in)."""
        return (table - self.feat_mean) / self.feat_std

    def unstandardise(self, z: torch.Tensor) -> torch.Tensor:
        return z * self.feat_std + self.feat_mean

    def encode(self, table: torch.Tensor) -> torch.Tensor:
        """``[B, F, A, C]`` -> whitened coefficients ``[B, rank]``."""
        b = table.shape[0]
        z = self.standardise(table).reshape(b, -1, self.shape[2])
        reduced = (z @ self.feat_vecs).reshape(b, -1)
        return ((reduced - self.table_mean) @ self.table_vecs) / self.coef_std

    def decode(self, coefs: torch.Tensor) -> torch.Tensor:
        """Whitened coefficients ``[B, rank]`` -> table ``[B, F, A, C]``."""
        b = coefs.shape[0]
        reduced = (coefs * self.coef_std) @ self.table_vecs.T + self.table_mean
        z = reduced.reshape(b, -1, self.rank_feat) @ self.feat_vecs.T
        table = self.unstandardise(z).reshape(b, *self.shape)
        return self.project(table)

    def decode_standardised(self, coefs: torch.Tensor) -> torch.Tensor:
        """Same as :meth:`decode` but returns the z-scored table (loss space)."""
        return self.standardise(self.decode(coefs))

    # -- physical projection ----------------------------------------------
    def project(self, table: torch.Tensor) -> torch.Tensor:
        """Optional hard physical constraints on the decoded table."""
        if not (self.monotone_sfr or self.clamp_sfr):
            return table
        sfr = table[..., : self.n_sfr]
        rest = table[..., self.n_sfr :]
        if self.clamp_sfr:
            sfr = sfr.clamp(0.0, 1.0)
        if self.monotone_sfr:
            # An MTF curve never increases with frequency.
            sfr = torch.cummin(sfr, dim=-1).values
        return torch.cat([sfr, rest], dim=-1)

    def residual_table(self, table: torch.Tensor) -> torch.Tensor:
        """Round-trip a ground-truth table -- the best any basis model can do."""
        return self.decode(self.encode(table))

    def extra_repr(self) -> str:
        return f"shape={self.shape}, rank={self.rank}, rank_feat={self.rank_feat}"


def load_basis(
    path: str | Path, cfg: Optional[BasisConfig] = None, n_sfr: Optional[int] = None
) -> TableBasis:
    arrays = BasisArrays.load(path)
    if cfg is not None and cfg.random_basis:
        arrays = randomise(arrays)
    basis = TableBasis(arrays, cfg)
    if n_sfr is not None:
        basis.set_semantics(n_sfr)
    return basis


__all__ = [
    "BasisArrays",
    "fit_basis",
    "randomise",
    "augment_with_harmonics",
    "TableBasis",
    "load_basis",
]
