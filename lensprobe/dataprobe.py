"""Dataset verification and empirical characterisation of the LensLib tables.

Two jobs, both run before any training:

``verify_dataset``
    Interface check.  Are all the directories where we think they are, do the
    tables have the declared shape, does every image resolve to a lens, are the
    frames the size the polar mapping assumes?  Answers with an explicit
    pass/fail list rather than a stack trace three hours into a run.

``characterise_lenslib``
    Measurement.  The released tables are documented as "SFR curve + per-channel
    FWHM" with shape (64, 48, 67); this reads the actual numbers and reports what
    they really are -- value ranges, whether the leading dims are monotone and
    start at 1 (as an MTF must), whether the trailing dims behave like widths,
    how much azimuthal structure exists, how many principal components the whole
    library spans, and how distinguishable two lenses are.  Assumptions the
    project relies on are stated as checks so they are confirmed rather than
    believed.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from .config import Config
from .constants import IMAGE_SUFFIXES
from .data import load_image
from .lenslib import LensLib, read_label, resolve_paths
from .polar import fold_sfr
from .metrics import azimuthal_orders, mtf50


# --------------------------------------------------------------------------- #
# interface verification
# --------------------------------------------------------------------------- #
class Check:
    def __init__(self) -> None:
        self.rows: List[Tuple[str, bool, str]] = []

    def add(self, name: str, ok: bool, detail: str = "") -> bool:
        self.rows.append((name, bool(ok), detail))
        return bool(ok)

    @property
    def failed(self) -> List[Tuple[str, bool, str]]:
        return [r for r in self.rows if not r[1]]

    def report(self) -> str:
        lines = []
        for name, ok, detail in self.rows:
            mark = "PASS" if ok else "FAIL"
            lines.append(f"  [{mark}] {name}" + (f"  --  {detail}" if detail else ""))
        lines.append("")
        lines.append(
            f"  {len(self.rows) - len(self.failed)}/{len(self.rows)} checks passed"
            + ("" if not self.failed else "  <-- fix the failures before training")
        )
        return "\n".join(lines)


def verify_dataset(cfg: Config, n_samples: int = 64, verbose: bool = True) -> Dict[str, object]:
    """Confirm the dataset on disk matches what the pipeline expects."""
    check = Check()
    paths = resolve_paths(cfg)
    if verbose:
        print("[lensprobe] resolved dataset directories:")
        print(paths.describe())
        print()

    for name in ("psf_sfr", "ab", "label"):
        value = getattr(paths, name)
        detail = str(value or "")
        if name == "label" and value is None:
            detail = (
                "REQUIRED -- a MixLib filename encodes scene+render, not the lens "
                "(one prefix spans ~48 different lenses), so the image/lens pairing "
                "cannot be recovered without it"
            )
        check.add(f"directory '{name}' located", value is not None, detail)
    # gt is optional: the estimator never reads it (only restoration does).
    check.add(
        "directory 'gt' (optional -- used only by the restoration experiment)",
        True,
        str(paths.gt) if paths.gt is not None else "absent; fine for metrology, restoration will refuse",
    )
    if check.failed:
        if verbose:
            print(check.report())
        return {"ok": False, "checks": check.rows, "paths": paths.describe()}

    declared = (cfg.data.n_field, cfg.data.n_angle, cfg.data.n_feat)
    pth_files = sorted(Path(paths.psf_sfr).glob("*.pth"))
    check.add("descriptor tables present", len(pth_files) > 0, f"{len(pth_files)} .pth files")

    shapes, finite, ranges = set(), True, []
    for path in pth_files[: min(n_samples, len(pth_files))]:
        tensor = torch.load(path, map_location="cpu", weights_only=True)
        shapes.add(tuple(tensor.shape))
        finite = finite and bool(torch.isfinite(tensor).all())
        ranges.append((float(tensor.min()), float(tensor.max())))
    check.add("all sampled tables share one shape", len(shapes) == 1, str(sorted(shapes)))
    actual = next(iter(shapes)) if len(shapes) == 1 else None
    check.add(
        f"table shape matches config {declared}",
        actual == declared,
        f"found {actual}"
        + ("" if actual == declared else "  -> set data.n_field/n_angle/n_feat accordingly"),
    )
    check.add("tables are finite", finite)

    ab_files = [p for p in Path(paths.ab).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES]
    gt_stems = (
        {p.stem for p in Path(paths.gt).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES}
        if paths.gt is not None
        else None
    )
    check.add("aberrated images present", len(ab_files) > 0, f"{len(ab_files)} files")

    lenslib = LensLib(paths.psf_sfr, actual or declared, cache_size=8, strict_shape=False)
    sample = random.Random(0).sample(ab_files, min(n_samples, len(ab_files)))
    paired = resolved = 0
    sizes = set()
    for path in sample:
        if gt_stems is not None and path.stem in gt_stems:
            paired += 1
        label = Path(paths.label) / f"{path.stem}.txt"
        if label.is_file():
            try:
                if read_label(label) in lenslib:
                    resolved += 1
            except (OSError, ValueError):
                pass
    if gt_stems is not None:
        check.add(
            "every sampled ab image has a gt partner", paired == len(sample), f"{paired}/{len(sample)}"
        )
    check.add(
        "every sampled image resolves to a lens in psf_sfr",
        resolved == len(sample),
        f"{resolved}/{len(sample)}",
    )

    for path in sample[: min(8, len(sample))]:
        image = load_image(path)
        sizes.add(tuple(image.shape[-2:]))
    check.add("sampled frames share one resolution", len(sizes) == 1, str(sorted(sizes)))
    found_size = next(iter(sizes)) if len(sizes) == 1 else None
    check.add(
        f"frame size matches config ({cfg.data.img_h}, {cfg.data.img_w})",
        found_size == (cfg.data.img_h, cfg.data.img_w),
        f"found {found_size}"
        + ("" if found_size == (cfg.data.img_h, cfg.data.img_w)
           else "  -> set data.img_h / data.img_w (the polar mapping depends on it)"),
    )

    if actual == declared and pth_files:
        probe_table = torch.load(pth_files[0], map_location="cpu", weights_only=True).float()
        profile = probe_table[..., : cfg.data.n_sfr].mean(dim=(0, 1))
        peak = int(torch.argmax(profile))
        n = cfg.data.n_sfr
        detected = "two_sided" if abs(peak - n / 2) <= 1.5 else "one_sided"
        check.add(
            f"SFR layout matches config ({cfg.data.sfr_layout})",
            detected == cfg.data.sfr_layout,
            f"mean profile peaks at index {peak}/{n} -> looks {detected}"
            + ("" if detected == cfg.data.sfr_layout
               else f"  -> set data.sfr_layout={detected} (every MTF metric depends on it)"),
        )

    if verbose:
        print(check.report())
    return {
        "ok": not check.failed,
        "checks": [{"name": n, "ok": o, "detail": d} for n, o, d in check.rows],
        "table_shape": list(actual) if actual else None,
        "frame_size": list(found_size) if found_size else None,
        "n_lenses": len(pth_files),
        "n_images": len(ab_files),
        "value_range": [min(r[0] for r in ranges), max(r[1] for r in ranges)] if ranges else None,
    }


# --------------------------------------------------------------------------- #
# empirical characterisation
# --------------------------------------------------------------------------- #
def characterise_lenslib(
    cfg: Config,
    n_lenses: int = 256,
    out_path: Optional[str | Path] = None,
    figure_path: Optional[str | Path] = None,
    verbose: bool = True,
) -> Dict[str, object]:
    """Measure what the descriptor tables actually contain."""
    paths = resolve_paths(cfg)
    if paths.psf_sfr is None:
        raise FileNotFoundError("psf_sfr directory not found; run `verify` first")
    shape = (cfg.data.n_field, cfg.data.n_angle, cfg.data.n_feat)
    lenslib = LensLib(paths.psf_sfr, shape, cache_size=0, strict_shape=False)

    names = lenslib.names
    rng = random.Random(0)
    if len(names) > n_lenses:
        names = rng.sample(names, n_lenses)
    tables = torch.stack([lenslib.load(n) for n in names])  # [N, F, A, C]
    n, f, a, c = tables.shape
    n_sfr = int(cfg.data.n_sfr)
    sfr = tables[..., :n_sfr]
    tail = tables[..., n_sfr:]

    report: Dict[str, object] = {
        "n_lenses_sampled": n,
        "shape": [f, a, c],
        "assumed_split": {"n_sfr": n_sfr, "n_tail": c - n_sfr},
    }

    # --- is the SFR axis one-sided (DC first) or two-sided (DC centred)? ---
    profile = sfr.mean(dim=(0, 1, 2)) if sfr.dim() == 4 else sfr.mean(dim=(0, 1))
    mirror_err = float((profile - profile.flip(-1)).abs().max())
    peak = int(torch.argmax(profile))
    centred = abs(peak - (n_sfr / 2 - 1)) <= 1 or abs(peak - n_sfr / 2) <= 1
    detected = "two_sided" if (centred and mirror_err < 0.05 * float(profile.max())) else "one_sided"
    report["sfr_layout"] = {
        "configured": cfg.data.sfr_layout,
        "detected": detected,
        "agrees": detected == cfg.data.sfr_layout,
        "mean_profile_peak_index": peak,
        "mirror_symmetry_error": mirror_err,
        "note": (
            "a two-sided axis puts DC in the middle and mirrors about it; the "
            "pipeline folds it to a one-sided MTF at load time"
        ),
    }
    canonical = fold_sfr(tables, n_sfr, detected)[..., : (n_sfr // 2 if detected == "two_sided" else n_sfr)]

    # --- does the canonical curve behave like an MTF? ---------------------
    first = canonical[..., 0]
    diffs = canonical[..., 1:] - canonical[..., :-1]
    report["sfr_dims"] = {
        "min": float(sfr.min()),
        "max": float(sfr.max()),
        "mean": float(sfr.mean()),
        "canonical_length": int(canonical.shape[-1]),
        "first_bin_mean": float(first.mean()),
        "first_bin_is_one": bool(abs(float(first.mean()) - 1.0) < 0.02),
        "last_bin_mean": float(canonical[..., -1].mean()),
        "fraction_in_unit_interval": float(((sfr >= -1e-4) & (sfr <= 1.0 + 1e-4)).float().mean()),
        "fraction_non_increasing": float((diffs <= 1e-6).float().mean()),
        "monotone_curve_fraction": float((diffs <= 1e-6).all(dim=-1).float().mean()),
    }

    # --- do the trailing dims behave like widths in pixels? ---------------
    if c > n_sfr:
        m = mtf50(canonical)
        corr = float(
            np.corrcoef(
                tail.mean(dim=-1).flatten().numpy(), m.flatten().numpy()
            )[0, 1]
        )
        report["tail_dims"] = {
            "min": float(tail.min()),
            "max": float(tail.max()),
            "mean": float(tail.mean()),
            "all_positive": bool(float(tail.min()) > 0),
            "corr_with_mtf50": corr,
            "reads_as_width": bool(float(tail.min()) > 0 and corr < -0.5),
            "channel_means": tail.mean(dim=(0, 1, 2)).tolist(),
        }

    # --- field behaviour --------------------------------------------------
    m = mtf50(canonical)  # [N, F, A]
    profile = m.mean(dim=-1)  # [N, F]
    report["field"] = {
        "mtf50_center_mean": float(profile[:, 0].mean()),
        "mtf50_corner_mean": float(profile[:, -1].mean()),
        "fraction_degrading_outward": float((profile[:, -1] < profile[:, 0]).float().mean()),
        "corner_to_center_ratio_mean": float(
            (profile[:, -1] / profile[:, 0].clamp_min(1e-6)).mean()
        ),
        "profile_mean": profile.mean(dim=0).tolist(),
    }

    # --- azimuthal structure ---------------------------------------------
    # Exact azimuthal periodicity is a hard structural fact about the release:
    # a 180-degree-periodic table cannot represent ANY odd order, so a decentre
    # (order 1) is not merely hard to detect -- it is unrepresentable.
    periods = {}
    for div in (2, 3, 4):
        if a % div:
            continue
        step = a // div
        periods[f"{360 // div}deg"] = float(
            (tables[:, :, :step] - tables[:, :, step : 2 * step]).abs().max()
        )
    report["azimuthal_periodicity"] = {
        "max_abs_difference_by_period": periods,
        "exactly_180deg_periodic": bool(periods.get("180deg", 1.0) < 1e-5),
        "note": (
            "180-degree periodicity forces every odd azimuthal order to zero, so "
            "order-1 (decentre-like) structure cannot exist in these labels"
        ),
    }

    spectrum = torch.fft.rfft(m, dim=-1).abs().mean(dim=(0, 1))  # [A//2+1]
    total = spectrum.sum().clamp_min(1e-9)
    report["azimuth"] = {
        "order_energy_fraction": (spectrum / total).tolist()[:8],
        "order0_fraction": float(spectrum[0] / total),
        "nonzero_order_fraction": float(spectrum[1:].sum() / total),
        "orders_1_2_mean_amplitude": azimuthal_orders(m).mean(dim=(0, 1)).tolist(),
        "note": (
            "order0 dominates for a rotationally symmetric design; the residual "
            "orders are the anisotropy the estimator is asked to recover"
        ),
    }

    # --- intrinsic dimensionality ----------------------------------------
    flat = tables.reshape(n, -1)
    flat = (flat - flat.mean(dim=0)) / flat.std(dim=0).clamp_min(1e-8)
    q = min(64, n - 1)
    _, s, _ = torch.pca_lowrank(flat, q=q, center=False, niter=4)
    ev = (s**2 / (s**2).sum()).cumsum(dim=0)
    report["intrinsic_dimension"] = {
        "cumulative_explained_variance": ev.tolist(),
        "rank_for_95pct": int((ev < 0.95).sum()) + 1,
        "rank_for_99pct": int((ev < 0.99).sum()) + 1,
    }

    # --- how distinguishable are two lenses? ------------------------------
    dist = torch.cdist(flat, flat)
    off = dist[~torch.eye(n, dtype=torch.bool)]
    report["separability"] = {
        "mean_pairwise_distance": float(off.mean()),
        "min_pairwise_distance": float(off.min()),
        "nearest_neighbour_ratio": float(
            (dist + torch.eye(n) * 1e9).min(dim=1).values.mean() / off.mean()
        ),
    }

    if out_path:
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2), encoding="utf-8")
        if verbose:
            print(f"[lensprobe] lenslib characterisation -> {target}")
    if figure_path:
        _plot_characterisation(report, tables, n_sfr, figure_path)
    if verbose:
        _print_characterisation(report)
    return report


def _print_characterisation(report: Dict[str, object]) -> None:
    print("\n=== LensLib characterisation ===")
    print(f"  sampled {report['n_lenses_sampled']} lenses, table shape {report['shape']}")
    s = report["sfr_dims"]
    lay = report["sfr_layout"]
    mark = "OK" if lay["agrees"] else "MISMATCH -> set data.sfr_layout"
    print(f"  SFR axis: detected {lay['detected']} (configured {lay['configured']}) [{mark}]")
    print(f"    mean-profile peak at index {lay['mean_profile_peak_index']}, "
          f"mirror error {lay['mirror_symmetry_error']:.4f}")
    print(f"  canonical curve ({report['sfr_dims']['canonical_length']} samples, DC -> Nyquist):")
    print(f"    DC {s['first_bin_mean']:.4f} -> Nyquist {s['last_bin_mean']:.4f}"
          f"  (raw range [{s['min']:.4f}, {s['max']:.4f}])")
    print(f"    inside [0,1]: {s['fraction_in_unit_interval'] * 100:.1f}%   "
          f"fully monotone curves: {s['monotone_curve_fraction'] * 100:.1f}%")
    if "tail_dims" in report:
        t = report["tail_dims"]
        print(f"  trailing {report['assumed_split']['n_tail']} dims (per-channel chromatic descriptor):")
        print(f"    range [{t['min']:.3f}, {t['max']:.3f}], corr with MTF50 = {t['corr_with_mtf50']:+.3f}"
              f"  -> behaves like a width: {t['reads_as_width']}")
    fld = report["field"]
    print(f"  MTF50 centre {fld['mtf50_center_mean']:.4f} -> corner {fld['mtf50_corner_mean']:.4f} cyc/px "
          f"({fld['fraction_degrading_outward'] * 100:.0f}% of lenses degrade outward)")
    az = report["azimuth"]
    print(f"  azimuthal energy: order0 {az['order0_fraction'] * 100:.1f}%, "
          f"higher orders {az['nonzero_order_fraction'] * 100:.1f}%")
    per = report.get("azimuthal_periodicity", {})
    if per:
        diffs = ", ".join(f"{k} {v:.2e}" for k, v in per["max_abs_difference_by_period"].items())
        print(f"  azimuthal periodicity (max |diff|): {diffs}")
        if per["exactly_180deg_periodic"]:
            print("    -> EXACTLY 180-degree periodic: every odd azimuthal order is")
            print("       structurally zero, so order-1 (decentre-like) asymmetry")
            print("       cannot be represented in these labels at all")
    fractions = az.get("order_energy_fraction", [])
    if fractions:
        strong = [f"order {k} {100 * v:.2f}%" for k, v in enumerate(fractions) if k and v > 1e-4]
        print(f"    non-DC orders present: {', '.join(strong) if strong else 'none'}")
    dim = report["intrinsic_dimension"]
    print(f"  intrinsic dimension: {dim['rank_for_95pct']} PCs for 95% variance, "
          f"{dim['rank_for_99pct']} for 99%")


def _plot_characterisation(report, tables, n_sfr: int, path: str | Path) -> None:
    # Figure, not pyplot: this only writes a file, and matplotlib.use("Agg") is global
    # (in a notebook it silently disables every later plt.show()).
    from matplotlib.figure import Figure

    fig = Figure(figsize=(11, 8))
    axes = fig.subplots(2, 2)
    freqs = np.linspace(0, 0.5, n_sfr)

    ax = axes[0, 0]
    for i in range(min(24, tables.shape[0])):
        ax.plot(freqs, tables[i, 0, 0, :n_sfr].numpy(), color="C0", alpha=0.35, lw=1)
        ax.plot(freqs, tables[i, -1, 0, :n_sfr].numpy(), color="C3", alpha=0.35, lw=1)
    ax.plot([], [], color="C0", label="centre field")
    ax.plot([], [], color="C3", label="corner field")
    ax.axhline(0.5, ls=":", color="k", lw=1)
    ax.set_xlabel("cycles/pixel")
    ax.set_ylabel("descriptor value")
    ax.set_title("Leading dims across lenses")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    prof = np.array(report["field"]["profile_mean"])
    ax.plot(np.linspace(0, 1, prof.size), prof, color="C2", lw=2)
    ax.set_xlabel("normalised field")
    ax.set_ylabel("MTF50 (cyc/px)")
    ax.set_title("Mean centre-to-corner sharpness")
    ax.grid(alpha=0.3)

    ax = axes[1, 0]
    frac = np.array(report["azimuth"]["order_energy_fraction"])
    ax.bar(np.arange(frac.size), frac, color="C1")
    ax.set_yscale("log")
    ax.set_xlabel("azimuthal Fourier order")
    ax.set_ylabel("energy fraction")
    ax.set_title("Rotational-symmetry breakdown")
    ax.grid(alpha=0.3, axis="y")

    ax = axes[1, 1]
    ev = np.array(report["intrinsic_dimension"]["cumulative_explained_variance"])
    ax.plot(np.arange(1, ev.size + 1), ev, color="C4", lw=2)
    ax.axhline(0.99, ls=":", color="k", lw=1)
    ax.set_xlabel("principal components")
    ax.set_ylabel("cumulative explained variance")
    ax.set_title("Intrinsic dimension of the lens manifold")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=130)
    print(f"[lensprobe] characterisation figure -> {target}")


__all__ = ["verify_dataset", "characterise_lenslib"]
