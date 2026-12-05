"""Optical health report -- what a user actually receives.

Input: one photograph.  Output: a JSON record and a one-page figure describing
the lens that took it, in the vocabulary of an optical bench:

* MTF50 from centre to corner, with an uncertainty band;
* the MTF50 field map over (field, azimuth) -- the picture a bench prints;
* azimuthal asymmetry at the orders the data can actually carry, with an
  explicit verdict and the threshold it was compared against (the orders are
  recorded in the JSON -- on the released tables orders 1/2 are identically zero,
  so a verdict based on them would read "nominal" for every lens);
* the per-channel chromatic signature (an opaque descriptor in arbitrary units,
  not a PSF width -- see docs/DATA.md);
* the estimated MTF curves at centre, mid-field and corner.

Ground truth is overlaid whenever the lens is known, which turns the same code
path into the qualitative figure for the paper.
"""

from __future__ import annotations

import json
import random
import textwrap
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from .config import Config
from .data import load_image, sample_patches
from .metrics import azimuthal_orders, mtf50
from .models import LensProbeNet


# --------------------------------------------------------------------------- #
# interpretation
# --------------------------------------------------------------------------- #
def optical_summary(
    table: torch.Tensor,
    n_sfr: int,
    sigma: Optional[torch.Tensor] = None,
    asym_threshold: float = 0.15,
    asym_orders: Sequence[int] = (1, 2),
) -> Dict[str, object]:
    """Turn one ``[F, A, C]`` table into engineer-readable indicators.

    ``asym_threshold`` is the fraction of the mean corner MTF50 above which an
    azimuthal amplitude is called out as a likely assembly defect.  It is
    reported alongside the verdict so the decision is auditable rather than a
    black-box label.

    ``asym_orders`` must name orders the data can carry.  The released tables are
    exactly 180-degree periodic, so orders 1 and 2 are identically zero there and
    a verdict based on them would read "nominal" for every lens, however bad --
    pass ``cfg.loss.asymmetry_orders`` (``[4, 8]`` for this release).  The chosen
    orders are recorded in the summary so a report can never be read out of
    context.
    """
    sfr = table[..., :n_sfr]
    m = mtf50(sfr)  # [F, A]
    profile = m.mean(dim=-1)  # [F]
    orders_used = tuple(asym_orders)[:2] or (1, 2)
    if len(orders_used) == 1:
        orders_used = (orders_used[0], orders_used[0])
    orders = azimuthal_orders(m, orders=orders_used)  # [F, 2]

    corner = float(profile[-1])
    centre = float(profile[0])
    outer = slice(int(0.6 * m.shape[0]), m.shape[0])
    o1 = float(orders[outer, 0].mean())
    o2 = float(orders[outer, 1].mean())
    scale = max(corner, 1e-4)

    verdict = "nominal"
    reasons: List[str] = []
    if o1 / scale > asym_threshold:
        verdict = "asymmetric"
        reasons.append(
            f"order-{orders_used[0]} azimuthal amplitude {o1 / scale:.2f} of corner MTF50"
        )
    if orders_used[1] != orders_used[0] and o2 / scale > asym_threshold:
        verdict = "asymmetric"
        reasons.append(
            f"order-{orders_used[1]} azimuthal amplitude {o2 / scale:.2f} of corner MTF50"
        )

    # worst azimuth in the outer field: where to look on the physical part
    outer_mean = m[outer].mean(dim=0)
    worst_idx = int(torch.argmin(outer_mean))
    worst_deg = 360.0 * worst_idx / m.shape[1]

    out: Dict[str, object] = {
        "mtf50_center_cyc_per_px": centre,
        "mtf50_corner_cyc_per_px": corner,
        "corner_to_center_ratio": corner / max(centre, 1e-6),
        "mtf50_profile": profile.tolist(),
        "asymmetry_orders": list(orders_used),
        "asymmetry_order1": o1,
        "asymmetry_order2": o2,
        "asymmetry_order1_relative": o1 / scale,
        "asymmetry_order2_relative": o2 / scale,
        "asymmetry_threshold": asym_threshold,
        "worst_azimuth_deg": worst_deg,
        "verdict": verdict,
        "verdict_reasons": reasons,
    }
    if table.shape[-1] > n_sfr:
        # The trailing dims are an opaque per-channel chromatic descriptor, not a
        # width in pixels (it even goes negative; see docs/DATA.md), so it is
        # reported in arbitrary units and never labelled "FWHM".
        chroma = table[..., n_sfr:]
        out["chroma_center_au"] = chroma[0].mean(dim=0).tolist()
        out["chroma_corner_au"] = chroma[-1].mean(dim=0).tolist()
        # Chromatic spread: how differently R, G, B are affected.
        out["chromatic_spread_au"] = float(
            (chroma.amax(dim=-1) - chroma.amin(dim=-1)).mean()
        )
    if sigma is not None:
        out["mtf50_profile_sigma"] = sigma.mean(dim=-1).tolist()
        out["mean_sigma"] = float(sigma.mean())
    return out


# --------------------------------------------------------------------------- #
# inference on a single photograph
# --------------------------------------------------------------------------- #
@torch.no_grad()
def estimate_from_image(
    model: LensProbeNet,
    cfg: Config,
    image_path: str | Path,
    device: torch.device,
    n_repeats: int = 4,
    sigma_scale: float = 1.0,
    sigma_scale_95: Optional[float] = None,
) -> Dict[str, torch.Tensor]:
    """Estimate the descriptor table of the lens that took ``image_path``.

    The patch set is redrawn ``n_repeats`` times and the tables are averaged:
    patch sampling is the dominant source of variance at inference, and
    averaging a few draws costs milliseconds while measurably tightening the
    estimate.  The spread across draws is returned as an empirical error bar
    next to the model's own.

    ``sigma_scale`` is the factor fitted by :mod:`lensprobe.calibration`; the
    raw sigma is known to be over-confident, so the band drawn in the report
    should use the calibrated one whenever a calibration exists.
    ``sigma_scale_95`` is the separately fitted 95 % half-width (in multiples of
    the *raw* sigma); when given, ``result["sigma95"]`` carries that band.
    """
    model.eval()
    image = load_image(image_path)
    tables, sigmas = [], []
    for k in range(max(1, n_repeats)):
        rng = random.Random(cfg.patch.jitter_seed + k)
        patches, coords = sample_patches(
            image,
            cfg.patch.n_eval,
            cfg.patch.size,
            cfg.patch.n_strata,
            rng,
            oversample=cfg.patch.oversample,
            keep_quantile=cfg.patch.min_gradient_quantile,
        )
        out = model(patches.unsqueeze(0).to(device), coords.unsqueeze(0).to(device))
        tables.append(out["table"].float()[0].cpu())
        if "logvar" in out and hasattr(model, "mtf50_sigma"):
            sigmas.append(
                model.mtf50_sigma(out["coefs"].float(), out["logvar"].float())[0].cpu()
            )

    stacked = torch.stack(tables)
    result = {
        "table": stacked.mean(dim=0),
        "table_spread": stacked.std(dim=0) if len(tables) > 1 else torch.zeros_like(stacked[0]),
        "image_size": torch.tensor(image.shape[-2:]),
    }
    if sigmas:
        raw = torch.stack(sigmas).mean(dim=0)
        result["sigma"] = raw * float(sigma_scale)
        if sigma_scale_95 is not None:
            result["sigma95"] = raw * float(sigma_scale_95)
    return result


# --------------------------------------------------------------------------- #
# figure
# --------------------------------------------------------------------------- #
def render_report(
    summary: Dict[str, object],
    table: torch.Tensor,
    n_sfr: int,
    out_path: str | Path,
    gt_table: Optional[torch.Tensor] = None,
    sigma: Optional[torch.Tensor] = None,
    title: str = "",
    sigma95: Optional[torch.Tensor] = None,
) -> Path:
    """Write the one-page report figure. Returns the path written.

    Built with ``matplotlib.figure.Figure`` rather than ``pyplot``: this function only
    ever writes a file, and ``matplotlib.use("Agg")`` (what ``pyplot`` needed to stay
    headless) is *global* -- called in a notebook it switches the kernel's backend for
    good, and every later ``plt.show()`` silently displays nothing.
    """
    from matplotlib.figure import Figure

    m = mtf50(table[..., :n_sfr]).numpy()
    profile = m.mean(axis=-1)
    radii = np.linspace(0.0, 1.0, m.shape[0])
    freqs = np.linspace(0.0, 0.5, n_sfr)

    fig = Figure(figsize=(15, 8.5))
    axes = fig.subplots(2, 3)
    fig.suptitle(title or "LensProbe optical health report", fontsize=14)

    # (1) MTF50 field profile
    ax = axes[0, 0]
    ax.plot(radii, profile, label="estimated", color="C0", lw=2)
    if sigma95 is not None:      # drawn first so the 68 % band sits on top of it
        wide = sigma95.mean(dim=-1).numpy()
        ax.fill_between(radii, profile - wide, profile + wide, alpha=0.12, color="C0",
                        label="95% band")
    if sigma is not None:
        band = sigma.mean(dim=-1).numpy()
        ax.fill_between(radii, profile - band, profile + band, alpha=0.25, color="C0",
                        label="68% band" if sigma95 is not None else "+/- 1 sigma")
    if gt_table is not None:
        gt_profile = mtf50(gt_table[..., :n_sfr]).numpy().mean(axis=-1)
        ax.plot(radii, gt_profile, "--", color="k", lw=1.5, label="ground truth")
    ax.set_xlabel("normalised field (0 = centre, 1 = corner)")
    ax.set_ylabel("MTF50 (cycles/pixel)")
    ax.set_title("Sharpness across the field")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # (2) polar MTF50 map
    ax = axes[0, 1]
    angles = np.linspace(0, 2 * np.pi, m.shape[1] + 1)
    rr, aa = np.meshgrid(radii, angles, indexing="ij")
    ax = fig.add_subplot(2, 3, 2, projection="polar")
    axes[0, 1].remove()
    mesh = ax.pcolormesh(aa, rr, np.concatenate([m, m[:, :1]], axis=1), shading="auto", cmap="viridis")
    ax.set_title("MTF50 field map", pad=18)
    ax.set_yticklabels([])
    ax.tick_params(labelsize=8)
    # `pad` keeps the bar clear of the 0 deg tick label.
    fig.colorbar(mesh, ax=ax, shrink=0.7, pad=0.14, label="cyc/px")

    # (3) azimuthal asymmetry
    ax = axes[0, 2]
    used = tuple(summary.get("asymmetry_orders", (1, 2)))
    orders = azimuthal_orders(torch.from_numpy(m), orders=used).numpy()
    ax.plot(radii, orders[:, 0], label=f"order {used[0]}", color="C3")
    if used[1] != used[0]:
        ax.plot(radii, orders[:, 1], label=f"order {used[1]}", color="C1")
    thresh = float(summary["asymmetry_threshold"]) * float(summary["mtf50_corner_cyc_per_px"])
    ax.axhline(thresh, ls=":", color="k", lw=1, label="alert threshold")
    ax.set_xlabel("normalised field")
    ax.set_ylabel("amplitude (cyc/px)")
    ax.set_title(f"Rotational symmetry -- verdict: {summary['verdict']}")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # (4) MTF curves at three fields
    ax = axes[1, 0]
    picks = [0, table.shape[0] // 2, table.shape[0] - 1]
    for k, idx in enumerate(picks):
        curve = table[idx, :, :n_sfr].mean(dim=0).numpy()
        ax.plot(freqs, curve, color=f"C{k}", label=f"field {radii[idx]:.2f}")
        if gt_table is not None:
            ax.plot(freqs, gt_table[idx, :, :n_sfr].mean(dim=0).numpy(), "--", color=f"C{k}", alpha=0.6)
    ax.axhline(0.5, ls=":", color="k", lw=1)
    ax.set_xlabel("spatial frequency (cycles/pixel)")
    ax.set_ylabel("MTF")
    ax.set_ylim(0, 1.05)
    ax.set_title("Estimated MTF curves (dashed = truth)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # (5) chromatic signature
    ax = axes[1, 1]
    if table.shape[-1] > n_sfr:
        chroma = table[..., n_sfr:].mean(dim=1).numpy()
        for k, name in enumerate(["R", "G", "B"][: chroma.shape[1]]):
            ax.plot(radii, chroma[:, k], color=["C3", "C2", "C0"][k], label=f"{name} channel")
        ax.set_xlabel("normalised field")
        ax.set_ylabel("chromatic descriptor (a.u.)")
        ax.set_title("Chromatic signature")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    else:
        ax.axis("off")

    # (6) verdict text
    ax = axes[1, 2]
    ax.axis("off")
    used_txt = [str(v) for v in summary.get("asymmetry_orders", (1, 2))]
    lines = [
        f"MTF50 centre    : {summary['mtf50_center_cyc_per_px']:.4f} cyc/px",
        f"MTF50 corner    : {summary['mtf50_corner_cyc_per_px']:.4f} cyc/px",
        f"corner / centre : {summary['corner_to_center_ratio']:.3f}",
        f"asym order {used_txt[0]:<4}: {summary['asymmetry_order1_relative']:.3f} (rel.)",
        f"asym order {used_txt[1]:<4}: {summary['asymmetry_order2_relative']:.3f} (rel.)",
        f"worst azimuth   : {summary['worst_azimuth_deg']:.0f} deg",
    ]
    if "chromatic_spread_au" in summary:
        lines.append(f"chromatic spread: {summary['chromatic_spread_au']:.3f} a.u.")
    if "mean_sigma" in summary:
        lines.append(f"mean uncertainty: {summary['mean_sigma']:.4f} cyc/px")
    lines.append("")
    lines.append(f"VERDICT: {str(summary['verdict']).upper()}")
    for reason in summary["verdict_reasons"]:
        # Wrapped, because a clipped verdict is a broken deliverable.
        chunks = textwrap.wrap(str(reason), width=46) or [str(reason)]
        lines.append(f"  - {chunks[0]}")
        lines.extend(f"    {chunk}" for chunk in chunks[1:])
    ax.text(0.0, 0.97, "\n".join(lines), va="top", family="monospace", fontsize=9.5)

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=130)
    return target


def write_report(
    model: LensProbeNet,
    cfg: Config,
    image_path: str | Path,
    out_dir: str | Path,
    device: torch.device,
    gt_table: Optional[torch.Tensor] = None,
    n_repeats: int = 4,
    sigma_scale: float = 1.0,
    sigma_scale_95: Optional[float] = None,
) -> Dict[str, object]:
    """End-to-end: photograph -> JSON summary + figure on disk."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(image_path).stem

    result = estimate_from_image(model, cfg, image_path, device, n_repeats, sigma_scale, sigma_scale_95)
    summary = optical_summary(
        result["table"],
        cfg.data.n_sfr_out,
        result.get("sigma"),
        asym_orders=tuple(cfg.loss.asymmetry_orders),
    )
    summary["image"] = str(image_path)
    summary["sigma_scale"] = float(sigma_scale)
    summary["sigma_scale_95"] = None if sigma_scale_95 is None else float(sigma_scale_95)
    summary["patch_draw_spread_mtf50"] = float(
        (mtf50((result["table"] + result["table_spread"])[..., : cfg.data.n_sfr_out])
         - mtf50(result["table"][..., : cfg.data.n_sfr_out])).abs().mean()
    )
    if gt_table is not None:
        gt_summary = optical_summary(
            gt_table, cfg.data.n_sfr_out, asym_orders=tuple(cfg.loss.asymmetry_orders)
        )
        summary["ground_truth"] = {
            k: gt_summary[k]
            for k in (
                "mtf50_center_cyc_per_px",
                "mtf50_corner_cyc_per_px",
                "asymmetry_order1_relative",
                "asymmetry_order2_relative",
                "verdict",
            )
        }

    (out_dir / f"{stem}_report.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    figure = render_report(
        summary,
        result["table"],
        cfg.data.n_sfr_out,
        out_dir / f"{stem}_report.png",
        gt_table=gt_table,
        sigma=result.get("sigma"),
        sigma95=result.get("sigma95"),
        title=f"LensProbe report -- {stem}",
    )
    summary["figure"] = str(figure)
    torch.save(result["table"], out_dir / f"{stem}_table.pth")
    return summary


__all__ = ["optical_summary", "estimate_from_image", "render_report", "write_report"]
