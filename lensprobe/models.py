"""The estimator: a photograph's patch set -> the lens' descriptor table.

Design in one paragraph
-----------------------
Each sampled patch is turned into a token that carries (a) a scene-cancelling
spectral descriptor, (b) optionally a small learned view of the raw pixels, and
(c) a Fourier encoding of *where in the field* the patch came from.  A short
transformer lets a set of learned field queries pool evidence across the whole
patch set, so weak per-patch evidence is averaged rather than trusted
individually, and evidence from the corner can inform the corner of the table.
The readout emits coefficients of the low-rank lens basis (``basis.py``) plus a
log-variance per coefficient, which propagates to a per-field uncertainty on the
decoded table.

Ablations are configuration, not code paths bolted on afterwards: dropping the
chromatic cue, the coordinates, the set aggregation or the fitted basis are all
switches in the config, so the comparison is apples to apples.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .basis import TableBasis
from .config import Config
from .features import descriptor_dim, spectral_descriptor


# --------------------------------------------------------------------------- #
# building blocks
# --------------------------------------------------------------------------- #
class FourierCoords(nn.Module):
    """Encode ``(r, phi)`` as ``[r, cos/sin(k phi), cos/sin(k pi r)]`` features.

    Azimuth is encoded with *integer* harmonics because it is periodic and
    because the low orders have optical meaning: order 0 is the rotationally
    symmetric part, order 1 is what a decentred element produces, order 2 is
    astigmatism-like.  Radius is encoded with a plain Fourier ladder.
    """

    def __init__(self, n_freqs: int = 6) -> None:
        super().__init__()
        self.n_freqs = int(n_freqs)

    @property
    def out_dim(self) -> int:
        return 1 + 4 * self.n_freqs

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        r = coords[..., 0:1]
        phi = coords[..., 1:2]
        orders = torch.arange(1, self.n_freqs + 1, device=coords.device, dtype=coords.dtype)
        ang = phi * orders
        rad = r * orders * math.pi
        return torch.cat(
            [r, torch.cos(ang), torch.sin(ang), torch.cos(rad), torch.sin(rad)], dim=-1
        )


class PixelStem(nn.Module):
    """Tiny strided conv tower: whatever the spectrum misses (edges, ringing)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        c1, c2, c3 = max(dim // 4, 8), max(dim // 2, 16), dim
        self.net = nn.Sequential(
            nn.Conv2d(3, c1, 5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(c1, c2, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(c2, c2, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(c2, c3, 3, stride=2, padding=1),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).mean(dim=(-2, -1))


class EncoderLayer(nn.Module):
    """Pre-norm transformer block (no masking: the patch set is unordered)."""

    def __init__(self, dim: int, heads: int, mlp_ratio: float, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.norm2(x))


# --------------------------------------------------------------------------- #
# estimator
# --------------------------------------------------------------------------- #
class LensProbeNet(nn.Module):
    def __init__(self, cfg: Config, basis: TableBasis) -> None:
        super().__init__()
        self.cfg = cfg
        self.basis = basis
        mcfg, fcfg = cfg.model, cfg.features
        dim = int(mcfg.dim)
        self.dim = dim
        self.use_coords = bool(mcfg.use_coords)
        self.n_queries = max(1, int(mcfg.n_field_queries))

        self.spec_proj = nn.Sequential(
            nn.LayerNorm(descriptor_dim(fcfg)),
            nn.Linear(descriptor_dim(fcfg), dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.pixel_stem = PixelStem(int(mcfg.patch_stem_dim)) if fcfg.use_pixel_branch else None
        if self.pixel_stem is not None:
            self.pixel_proj = nn.Linear(int(mcfg.patch_stem_dim), dim)
        self.coord_enc = FourierCoords(int(mcfg.coord_freqs))
        self.coord_proj = nn.Linear(self.coord_enc.out_dim, dim)
        self.token_norm = nn.LayerNorm(dim)

        self.queries = nn.Parameter(torch.randn(self.n_queries, dim) * 0.02)
        self.layers = nn.ModuleList(
            EncoderLayer(dim, int(mcfg.n_heads), float(mcfg.mlp_ratio), float(mcfg.dropout))
            for _ in range(int(mcfg.n_layers))
        )
        self.out_norm = nn.LayerNorm(dim * self.n_queries)

        rank = basis.rank
        hidden = max(dim * 2, rank)
        self.coef_head = nn.Sequential(
            nn.Linear(dim * self.n_queries, hidden), nn.GELU(), nn.Linear(hidden, rank)
        )
        self.logvar_head = (
            nn.Sequential(nn.Linear(dim * self.n_queries, hidden), nn.GELU(), nn.Linear(hidden, rank))
            if mcfg.heteroscedastic
            else None
        )
        self.embed_head = (
            nn.Linear(dim * self.n_queries, int(mcfg.embed_dim)) if mcfg.embed_dim > 0 else None
        )

    # -- forward -----------------------------------------------------------
    def tokenize(self, patches: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        b, n = patches.shape[:2]
        flat = patches.reshape(b * n, *patches.shape[2:])
        tokens = self.spec_proj(spectral_descriptor(flat, self.cfg.features))
        if self.pixel_stem is not None:
            tokens = tokens + self.pixel_proj(self.pixel_stem(flat))
        tokens = tokens.reshape(b, n, self.dim)
        if self.use_coords:
            tokens = tokens + self.coord_proj(self.coord_enc(coords))
        return self.token_norm(tokens)

    def pool(self, tokens: torch.Tensor) -> torch.Tensor:
        b = tokens.shape[0]
        queries = self.queries.unsqueeze(0).expand(b, -1, -1)
        if not self.layers:
            # Ablation: no set reasoning, just average the patch tokens.
            pooled = tokens.mean(dim=1, keepdim=True).expand(-1, self.n_queries, -1)
            return self.out_norm(pooled.reshape(b, -1))
        x = torch.cat([queries, tokens], dim=1)
        for layer in self.layers:
            x = layer(x)
        return self.out_norm(x[:, : self.n_queries].reshape(b, -1))

    def forward(self, patches: torch.Tensor, coords: torch.Tensor) -> Dict[str, torch.Tensor]:
        pooled = self.pool(self.tokenize(patches, coords))
        coefs = self.coef_head(pooled)
        out: Dict[str, torch.Tensor] = {"coefs": coefs, "table": self.basis.decode(coefs)}
        if self.logvar_head is not None:
            # Clamped so a confident model cannot drive the NLL to -inf.
            out["logvar"] = self.logvar_head(pooled).clamp(-8.0, 6.0)
        if self.embed_head is not None:
            out["embed"] = F.normalize(self.embed_head(pooled), dim=-1)
        return out

    # -- uncertainty -------------------------------------------------------
    @torch.no_grad()
    def table_sigma(self, coefs: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Per-(field, angle) std of the *decoded table values*.

        The decoder is linear, so for a diagonal coefficient covariance
        ``Var[T] = sum_k Var[c_k] (s_k B_k)^2`` exactly.  Reported in descriptor
        units; :meth:`mtf50_sigma` is the one to use for anything quoted in
        cycles/pixel.
        """
        var = torch.exp(logvar) * self.basis.coef_std**2  # [B, rank]
        f, a, c = self.basis.shape
        # Fold the descriptor axis: reduced -> table is z @ feat_vecs.T, then
        # scaled by feat_std, so the per-(field, angle) energy of basis vector k
        # is || (V_k feat_vecs.T) * feat_std ||^2 summed over the descriptor dims.
        vecs = self.basis.table_vecs.reshape(f * a, self.basis.rank_feat, self.basis.rank)
        lifted = torch.einsum("pkr,ck->pcr", vecs, self.basis.feat_vecs)  # [F*A, C, rank]
        energy = ((lifted * self.basis.feat_std.view(1, c, 1)) ** 2).sum(dim=1)  # [F*A, rank]
        table_var = var @ energy.T
        return table_var.clamp_min(0).sqrt().reshape(-1, f, a)

    @torch.no_grad()
    def mtf50_sigma(
        self, coefs: torch.Tensor, logvar: torch.Tensor, n_samples: int = 8
    ) -> torch.Tensor:
        """Uncertainty of MTF50 itself, in cycles/pixel.

        MTF50 is a non-linear functional of the table (the level crossing of a
        curve), so linear error propagation does not apply.  Sampling
        coefficients from the predicted Gaussian and decoding each draw gives the
        right answer, costs a handful of matmuls, and is what makes
        ``coverage_1sigma`` a statement about cycles/pixel rather than about
        arbitrary PCA units.
        """
        from .metrics import mtf50 as _mtf50

        n_sfr = getattr(self.basis, "n_sfr", self.basis.shape[2])
        std = torch.exp(0.5 * logvar)
        draws = []
        for _ in range(max(2, int(n_samples))):
            sample = coefs + std * torch.randn_like(std)
            draws.append(_mtf50(self.basis.decode(sample)[..., :n_sfr]))
        return torch.stack(draws).std(dim=0)


# --------------------------------------------------------------------------- #
# baselines
# --------------------------------------------------------------------------- #
class MeanTableBaseline(nn.Module):
    """Always predicts the training-set mean table. The floor every model beats."""

    def __init__(self, basis: TableBasis) -> None:
        super().__init__()
        self.basis = basis
        self.register_buffer("_zero", torch.zeros(1))

    def forward(self, patches: torch.Tensor, coords: torch.Tensor) -> Dict[str, torch.Tensor]:
        b = patches.shape[0]
        coefs = torch.zeros(b, self.basis.rank, device=patches.device, dtype=patches.dtype)
        return {"coefs": coefs, "table": self.basis.decode(coefs)}


class RidgeBaseline(nn.Module):
    """Classical, non-learned baseline: radial spectral statistics + ridge fit.

    This is roughly what an optical engineer would do without a network -- bin
    the patches by field, summarise each bin with its mean log-spectrum slope,
    and least-squares that onto the lens basis.  Having it in the comparison is
    what makes any deep-learning gain meaningful rather than assumed.
    """

    def __init__(self, cfg: Config, basis: TableBasis, n_bins: int = 6) -> None:
        super().__init__()
        self.cfg = cfg
        self.basis = basis
        self.n_bins = int(n_bins)
        dim = self.feature_dim()
        self.register_buffer("weight", torch.zeros(dim + 1, basis.rank))
        # Per-feature standardisation.  The raw descriptor mixes quantities whose
        # scales differ by orders of magnitude, so one ridge penalty would
        # regularise them wildly unevenly.  Identity until ``fit`` sets them.
        self.register_buffer("feat_mean", torch.zeros(dim))
        self.register_buffer("feat_std", torch.ones(dim))
        self.fitted = False

    def feature_dim(self) -> int:
        return self.n_bins * descriptor_dim(self.cfg.features)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Checkpoints written before standardisation existed lack these buffers.
        # The identity transform reproduces their behaviour exactly, so they stay
        # loadable instead of raising on a missing key.
        for name, default in (("feat_mean", 0.0), ("feat_std", 1.0)):
            key = prefix + name
            if key not in state_dict:
                state_dict[key] = torch.full_like(getattr(self, name), default)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    @torch.no_grad()
    def features(self, patches: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        """Field-binned mean spectral descriptor -> ``[B, n_bins * D]``."""
        b, n = patches.shape[:2]
        flat = patches.reshape(b * n, *patches.shape[2:])
        desc = spectral_descriptor(flat, self.cfg.features).reshape(b, n, -1)
        r = coords[..., 0].clamp(0, 0.999)
        bin_idx = (r * self.n_bins).long().clamp(0, self.n_bins - 1)
        out = desc.new_zeros(b, self.n_bins, desc.shape[-1])
        counts = desc.new_zeros(b, self.n_bins, 1)
        out.scatter_add_(1, bin_idx[..., None].expand(-1, -1, desc.shape[-1]), desc)
        counts.scatter_add_(1, bin_idx[..., None], torch.ones_like(counts[:, :1]).expand(-1, n, -1))
        return (out / counts.clamp_min(1.0)).reshape(b, -1)

    @torch.no_grad()
    def fit_path(
        self, features: torch.Tensor, targets: torch.Tensor, alphas: Sequence[float]
    ) -> List[torch.Tensor]:
        """Closed-form ridge solutions for several penalties, off one Gram matrix.

        Sets the standardisation from ``features`` (``[N, D]``) and returns one
        weight matrix per entry of ``alphas`` *without* installing any of them --
        choosing among them is the caller's job.  ``targets`` is ``[N, rank]``.
        """
        features = features.double().cpu()
        self.feat_mean.copy_(features.mean(dim=0).float())
        self.feat_std.copy_(features.std(dim=0).clamp_min(1e-6).float())
        x = self._design(features.float().cpu(), self.feat_mean.cpu(), self.feat_std.cpu()).double()
        xty = x.T @ targets.double().cpu()
        gram = x.T @ x
        out = []
        for alpha in alphas:
            reg = float(alpha) * torch.eye(gram.shape[0], dtype=gram.dtype)
            reg[-1, -1] = 0.0  # never penalise the bias
            out.append(torch.linalg.solve(gram + reg, xty).float())
        return out

    @torch.no_grad()
    def fit(self, features: torch.Tensor, targets: torch.Tensor, alpha: float = 1.0) -> None:
        """Closed-form ridge solve. ``features [N, D]``, ``targets [N, rank]``."""
        self.weight.copy_(self.fit_path(features, targets, [alpha])[0])
        self.fitted = True

    @staticmethod
    def _design(feats: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        z = (feats - mean) / std
        return torch.cat([z, torch.ones_like(z[:, :1])], dim=1)

    def coefs_from_features(self, feats: torch.Tensor) -> torch.Tensor:
        """Basis coefficients for already-extracted features (``[N, D]``)."""
        return self._design(feats, self.feat_mean, self.feat_std) @ self.weight

    def forward(self, patches: torch.Tensor, coords: torch.Tensor) -> Dict[str, torch.Tensor]:
        coefs = self.coefs_from_features(self.features(patches, coords))
        return {"coefs": coefs, "table": self.basis.decode(coefs)}


def build_model(cfg: Config, basis: TableBasis, kind: str = "lensprobe") -> nn.Module:
    kind = kind.lower()
    if kind in {"lensprobe", "net", "main"}:
        return LensProbeNet(cfg, basis)
    if kind == "mean":
        return MeanTableBaseline(basis)
    if kind == "ridge":
        return RidgeBaseline(cfg, basis)
    raise ValueError(f"unknown model kind {kind!r}")


__all__ = [
    "FourierCoords",
    "PixelStem",
    "LensProbeNet",
    "MeanTableBaseline",
    "RidgeBaseline",
    "build_model",
]
