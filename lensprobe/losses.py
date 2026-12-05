"""Training objectives for the estimator and the restoration arm.

Four terms, each earning its place:

``table_l1``
    L1 in the *standardised* descriptor space.  Standardising matters: raw MTF
    values live in [0, 1] while FWHM is measured in pixels and reaches ~10, so an
    unstandardised L1 would optimise the widths and ignore the curves.

``nll``
    Gaussian negative log-likelihood on the basis coefficients.  This is the only
    term that trains the uncertainty head, and it is what turns "a number" into
    "a number with an error bar" -- the difference between a guess and a
    measurement.

``mtf50``
    L1 on the differentiable 50 %-contrast frequency.  The table loss spreads
    effort uniformly over 64 frequency samples; this term puts weight back on the
    one summary that gets read off a datasheet.

``asymmetry``
    L1 on the order-1/2 azimuthal Fourier amplitudes of the MTF50 field.  These
    amplitudes are a few percent of the azimuthal energy, so the table L1 is
    almost indifferent to collapsing them onto the rotationally symmetric mean --
    and that collapse would destroy exactly the signal a decentre/tilt verdict
    rests on.  This term states the requirement instead of hoping for it.

``contrastive``
    Supervised contrastive loss over lens identity.  Two photographs taken
    through the same lens must land on the same estimate; this states that
    directly instead of hoping the regression discovers it.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from .basis import TableBasis
from .config import Config
from .metrics import azimuthal_orders, mtf50, soft_mtf50


class ProbeLoss(nn.Module):
    def __init__(self, cfg: Config, basis: TableBasis) -> None:
        super().__init__()
        self.cfg = cfg
        self.basis = basis
        self.n_sfr = int(cfg.data.n_sfr_out)
        self.w = cfg.loss

    def forward(
        self,
        out: Dict[str, torch.Tensor],
        table_gt: torch.Tensor,
        lens_id: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        logs: Dict[str, float] = {}
        pred = out["table"]

        # -- reconstruction in standardised space --------------------------
        z_pred = self.basis.standardise(pred)
        z_gt = self.basis.standardise(table_gt)
        err = (z_pred - z_gt).abs()
        sfr_term = err[..., : self.n_sfr].mean()
        fwhm_term = err[..., self.n_sfr :].mean() if err.shape[-1] > self.n_sfr else err.new_zeros(())
        table_loss = sfr_term + float(self.w.fwhm_weight) * fwhm_term
        total = float(self.w.table_l1) * table_loss
        logs["loss/table_l1"] = float(table_loss.detach())

        # -- calibrated uncertainty ---------------------------------------
        if self.w.nll > 0 and "logvar" in out:
            coefs_gt = self.basis.encode(table_gt)
            diff = out["coefs"] - coefs_gt
            logvar = out["logvar"]
            nll = 0.5 * (torch.exp(-logvar) * diff**2 + logvar).mean()
            total = total + float(self.w.nll) * nll
            logs["loss/nll"] = float(nll.detach())

        # -- the number on the datasheet ----------------------------------
        if self.w.mtf50 > 0:
            m_pred = soft_mtf50(pred[..., : self.n_sfr], tau=float(self.w.mtf50_tau))
            m_gt = mtf50(table_gt[..., : self.n_sfr])
            # Scaled by 1/0.5 so the term is O(1) alongside the standardised L1.
            m_loss = (m_pred - m_gt).abs().mean() / 0.5
            total = total + float(self.w.mtf50) * m_loss
            logs["loss/mtf50"] = float(m_loss.detach())

        # -- rotational-symmetry breaking ---------------------------------
        if self.w.asymmetry > 0:
            orders = tuple(self.w.asymmetry_orders)
            m_pred = soft_mtf50(pred[..., : self.n_sfr], tau=float(self.w.mtf50_tau))
            m_gt = mtf50(table_gt[..., : self.n_sfr])
            a_pred = azimuthal_orders(m_pred, orders)
            a_gt = azimuthal_orders(m_gt, orders)
            # Normalised by the batch's own asymmetry scale: these amplitudes are
            # ~1e-3 cyc/px, so an unnormalised term would never be heard over the
            # table L1.
            scale = a_gt.abs().mean().detach().clamp_min(1e-4)
            a_loss = (a_pred - a_gt).abs().mean() / scale
            total = total + float(self.w.asymmetry) * a_loss
            logs["loss/asymmetry"] = float(a_loss.detach())

        # -- lens fingerprint ---------------------------------------------
        if self.w.contrastive > 0 and "embed" in out and lens_id is not None:
            c_loss = supervised_contrastive(out["embed"], lens_id, float(self.w.contrastive_tau))
            if c_loss is not None:
                total = total + float(self.w.contrastive) * c_loss
                logs["loss/contrastive"] = float(c_loss.detach())

        logs["loss/total"] = float(total.detach())
        return total, logs


def supervised_contrastive(
    embed: torch.Tensor, labels: torch.Tensor, temperature: float = 0.1
) -> Optional[torch.Tensor]:
    """SupCon over lens identity; ``None`` when a batch has no positive pair."""
    labels = labels.reshape(-1)
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(labels.shape[0], dtype=torch.bool, device=labels.device)
    positives = same & ~eye
    if not positives.any():
        return None
    if bool(same.all()):
        # Every sample shares a lens, so there is nothing to contrast against:
        # the softmax runs over a single entry and the loss is identically 0 with
        # no gradient.  Returning None keeps it out of the log instead of
        # reporting a "perfect" 0.0000 that means nothing.  Happens when
        # batch_size == group (e.g. a batch of 2 with paired sampling).
        return None
    logits = (embed @ embed.T) / max(temperature, 1e-6)
    logits = logits.masked_fill(eye, -1e4)
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    counts = positives.sum(dim=1)
    keep = counts > 0
    per_sample = (log_prob * positives).sum(dim=1)[keep] / counts[keep]
    return -per_sample.mean()


class CharbonnierLoss(nn.Module):
    """Smooth L1 used by the restoration arm (standard in the CAC literature)."""

    def __init__(self, eps: float = 1e-3) -> None:
        super().__init__()
        self.eps2 = float(eps) ** 2

    def forward(self, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        return torch.sqrt((pred - gt) ** 2 + self.eps2).mean()


__all__ = ["ProbeLoss", "supervised_contrastive", "CharbonnierLoss"]
