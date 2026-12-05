"""Planted-defect detection curve: can one photograph flag a decentred module?

For each held-out lens and a sweep of defect amplitudes, this script

1. plants a known azimuthal defect in the image (cascaded blur) and, in closed
   form, in the ground-truth table;
2. runs the estimator on the perturbed image;
3. records the report's asymmetry statistic, and how well the *estimated*
   asymmetry tracks the *true* planted one.

It then reports, per amplitude, the detection AUC and the true-positive rate at
5 % false positives against unperturbed controls -- i.e. the operating curve a
QC line would actually be specified against.

    python scripts/asymmetry_experiment.py --config configs/default.yaml \
        --ckpt runs/lensprobe/checkpoints/best.pt --set data.root=$D

Because MTFs multiply exactly under cascaded blur, this runs on the *released*
renders; it does not need the optical simulator or a redesigned lens.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lensprobe.asymmetry import (  # noqa: E402
    asymmetry_score,
    detection_rate,
    perturb_image,
    perturb_table,
    roc_auc,
)
from lensprobe.config import load_config  # noqa: E402
from lensprobe.data import load_image, sample_patches  # noqa: E402
from lensprobe.engine import pick_device, seed_everything  # noqa: E402
from lensprobe.models import LensProbeNet  # noqa: E402
from lensprobe.pipeline import build_basis, build_context  # noqa: E402


@torch.no_grad()
def estimate(model, cfg, image: torch.Tensor, device) -> torch.Tensor:
    rng = random.Random(cfg.patch.jitter_seed)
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
    return out["table"].float()[0].cpu()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--split", default="test")
    parser.add_argument("--images", type=int, default=64, help="control images per amplitude")
    parser.add_argument(
        "--order",
        type=int,
        default=4,
        help=(
            "azimuthal order of the planted defect. 1 = decentre-like, "
            "2 = tilt/astigmatism-like, 4 = the only non-DC order the released "
            "tables actually carry. Orders 1/2 are structurally zero in this "
            "release, so a basis fitted on it represents 0%% of them unless "
            "basis.augment_orders is set -- see docs/RESULTS.md 0.4."
        ),
    )
    parser.add_argument("--amplitudes", default="0.25,0.5,1.0,2.0,4.0",
                        help="extra PSF width at the corner, in pixels")
    parser.add_argument("--out", default="reports/asymmetry_detection.json")
    parser.add_argument("--figure", default="reports/asymmetry_detection.png")
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    seed_everything(cfg.train.seed)
    device = pick_device(cfg.train.device)
    ctx = build_context(cfg, verbose=False)
    basis = build_basis(ctx, verbose=False, on_mismatch="error")
    model = LensProbeNet(cfg, basis).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device, weights_only=False)["model"])
    model.eval()

    records = ctx.index.restrict(ctx.lenses(args.split)).records
    rng = random.Random(0)
    rng.shuffle(records)
    records = records[: args.images]
    amplitudes = [float(a) for a in args.amplitudes.split(",")]
    n_sfr = cfg.data.n_sfr_out
    # score the orders this dataset can actually carry, plus the planted one
    score_orders = tuple(dict.fromkeys((args.order, *cfg.loss.asymmetry_orders)))
    print(f"[asym] {len(records)} images, order={args.order}, amplitudes={amplitudes}, "
          f"scoring orders {list(score_orders)}")
    if args.order % 2 == 1 and not cfg.basis.augment_orders:
        print(
            f"[asym] WARNING: order {args.order} is odd. The released tables are exactly "
            "180-degree periodic,"
        )
        print(
            "       so odd orders are identically zero in them and a fitted basis cannot "
            "represent one"
        )
        print(
            "       (measured: 0% of a planted order-1 signal survives a basis round trip). "
            "Expect"
        )
        print(
            "       AUC ~0.5 for reasons unrelated to the model. Set basis.augment_orders "
            "(see"
        )
        print("       configs/ablations/qc_defect.yaml) or use --order 4.", flush=True)

    controls: List[float] = []
    planted: Dict[float, List[float]] = {a: [] for a in amplitudes}
    truth: Dict[float, List[float]] = {a: [] for a in amplitudes}
    est_vs_true: Dict[float, List[float]] = {a: [] for a in amplitudes}

    for i, record in enumerate(records):
        image = load_image(record.ab)
        gt = ctx.lenslib.load(record.lens)
        controls.append(asymmetry_score(estimate(model, cfg, image, device), n_sfr, orders=score_orders))
        for amp in amplitudes:
            phase = rng.uniform(0, 2 * np.pi)
            perturbed = perturb_image(image, amp, args.order, phase)
            pred = estimate(model, cfg, perturbed, device)
            gt_pert = perturb_table(gt, n_sfr, amp, args.order, phase)
            planted[amp].append(asymmetry_score(pred, n_sfr, orders=score_orders))
            truth[amp].append(asymmetry_score(gt_pert, n_sfr, orders=score_orders))
            est_vs_true[amp].append(
                float((pred[..., :n_sfr] - gt_pert[..., :n_sfr]).abs().mean())
            )
        if (i + 1) % 8 == 0:
            print(f"  {i + 1}/{len(records)} images", flush=True)

    control = np.array(controls)
    rows = []
    for amp in amplitudes:
        pos = np.array(planted[amp])
        rows.append(
            {
                "amplitude_px": amp,
                "auc": roc_auc(pos, control),
                "tpr_at_5pct_fpr": detection_rate(pos, control, 0.05),
                "mean_estimated_asymmetry": float(pos.mean()),
                "mean_true_asymmetry": float(np.mean(truth[amp])),
                "mean_control_asymmetry": float(control.mean()),
                "sfr_mae_vs_perturbed_truth": float(np.mean(est_vs_true[amp])),
            }
        )
        print(
            f"  amp={amp:>5.2f}px  AUC={rows[-1]['auc']:.3f}  "
            f"TPR@5%FPR={rows[-1]['tpr_at_5pct_fpr']:.3f}  "
            f"asym est={rows[-1]['mean_estimated_asymmetry']:.4f} "
            f"true={rows[-1]['mean_true_asymmetry']:.4f}"
        )

    payload = {
        "split": args.split,
        "order": args.order,
        "n_images": len(records),
        "checkpoint": args.ckpt,
        "score_orders": list(score_orders),
        "control_asymmetry_mean": float(control.mean()),
        "rows": rows,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"-> {args.out}")

    if args.figure:
        _plot(payload, args.figure)
    return 0


def _plot(payload, path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    amps = [r["amplitude_px"] for r in payload["rows"]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(amps, [r["auc"] for r in payload["rows"]], "o-", label="AUC")
    axes[0].plot(amps, [r["tpr_at_5pct_fpr"] for r in payload["rows"]], "s--",
                 label="TPR @ 5% FPR")
    axes[0].axhline(0.5, ls=":", color="k", lw=1)
    axes[0].set_xlabel("planted defect amplitude (extra PSF width at corner, px)")
    axes[0].set_ylabel("detection performance")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title(f"Order-{payload['order']} defect detection")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].plot(amps, [r["mean_true_asymmetry"] for r in payload["rows"]], "k--",
                 label="planted (truth)")
    axes[1].plot(amps, [r["mean_estimated_asymmetry"] for r in payload["rows"]], "o-",
                 label="estimated")
    axes[1].axhline(payload["control_asymmetry_mean"], ls=":", color="C3", lw=1,
                    label="unperturbed control")
    axes[1].set_xlabel("planted defect amplitude (px)")
    axes[1].set_ylabel("relative asymmetry statistic")
    axes[1].set_title("Does the estimate track the planted defect?")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"-> {path}")


if __name__ == "__main__":
    raise SystemExit(main())
