"""Command-line entry points.

    python -m lensprobe.cli <command> [--config FILE] [--set a.b=value ...]

Commands, in the order you would run them:

    synth      build a synthetic fixture so the pipeline runs before the download
    verify     check the real dataset against what the pipeline expects
    probe      measure what the descriptor tables actually contain
    basis      fit the low-rank lens basis on the training lenses
    train      train the MTF-field estimator (or a baseline)
    eval       evaluate a checkpoint on a held-out split
    calibrate  fit the uncertainty scale on one split, check it on another
    bootstrap  confidence intervals for model-vs-model comparisons (lens-level)
    gap        same checkpoint on training lenses vs held-out lenses (overfitting check)
    restore    train one arm of the restoration utility experiment
    report     produce an optical health report for a single photograph
    selftest   run the whole chain on the synthetic fixture
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

import torch

from .config import Config, load_config


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default=None, help="YAML config file")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="a.b=value",
        help="override a config entry (repeatable)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lensprobe", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("synth", help="build the synthetic fixture")
    p.add_argument("--root", default="data/synthetic")
    p.add_argument("--lenses", type=int, default=40)
    p.add_argument("--images", type=int, default=8)
    p.add_argument("--height", type=int, default=384)
    p.add_argument("--width", type=int, default=576)
    p.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("verify", help="check the dataset interfaces")
    _common(p)
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--json", default="", help="also write the result here")

    p = sub.add_parser("probe", help="characterise the descriptor tables")
    _common(p)
    p.add_argument("--lenses", type=int, default=256)
    p.add_argument("--json", default="reports/lenslib_stats.json")
    p.add_argument("--figure", default="reports/lenslib_stats.png")

    p = sub.add_parser("basis", help="fit the low-rank lens basis")
    _common(p)
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("train", help="train the estimator")
    _common(p)
    p.add_argument("--model", default="lensprobe", choices=["lensprobe", "mean", "ridge"])
    p.add_argument("--resume", default="")

    p = sub.add_parser("eval", help="evaluate a checkpoint")
    _common(p)
    p.add_argument("--ckpt", default="")
    p.add_argument("--split", default="test")
    p.add_argument("--model", default="lensprobe", choices=["lensprobe", "mean", "ridge"])
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out", default="")
    p.add_argument("--gallery-split", default=None)
    p.add_argument(
        "--sigma-scale", default="1.0",
        help="uncertainty multiplier: a number, or the path of a calibration .json",
    )

    p = sub.add_parser(
        "calibrate",
        help="fit the uncertainty scale on one split and check it on another",
    )
    _common(p)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--fit-split", default="val")
    p.add_argument("--apply-split", default="test")
    p.add_argument("--fit-json", default="", help="reuse a saved eval JSON instead of re-evaluating")
    p.add_argument("--apply-json", default="", help="reuse a saved eval JSON instead of re-evaluating")
    p.add_argument("--out", default="", help="where to write calibration.json")

    p = sub.add_parser(
        "bootstrap",
        help="paired lens-level bootstrap: is model A really better than model B?",
    )
    p.add_argument("--a", required=True, help="per-lens .csv/.json of the model under test")
    p.add_argument("--b", required=True, action="append", help="baseline(s); repeatable")
    p.add_argument("--keys", default="", help="comma-separated metrics (default: the headline set)")
    p.add_argument("--n-boot", type=int, default=20000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--out", default="", help="write the full result as JSON")

    p = sub.add_parser(
        "gap",
        help="generalisation gap: the checkpoint on lenses it trained on vs lenses it never saw",
    )
    _common(p)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--n-lenses", type=int, default=0, help="train lenses to sample (0 = as many as test)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=0, help="cap images per split (0 = all; for a quick look)")
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--out", default="", help="write the full result as JSON")

    p = sub.add_parser("restore", help="train one arm of the utility experiment")
    _common(p)
    p.add_argument("--arm", default=None, choices=["none", "pred", "oracle"])
    p.add_argument("--probe-ckpt", default=None)
    p.add_argument("--resume", default="")

    p = sub.add_parser("report", help="optical health report for one photograph")
    _common(p)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--out", default="reports")
    p.add_argument("--lens", default="", help="lens name, to overlay ground truth")
    p.add_argument("--repeats", type=int, default=4)
    p.add_argument(
        "--sigma-scale", default="1.0",
        help="uncertainty multiplier: a number, or the path of a calibration .json",
    )

    p = sub.add_parser("selftest", help="run the whole chain on the synthetic fixture")
    p.add_argument("--root", default="data/synthetic")
    p.add_argument("--skip-restore", action="store_true")

    return parser


# --------------------------------------------------------------------------- #
# commands
# --------------------------------------------------------------------------- #
def _config(args) -> Config:
    return load_config(getattr(args, "config", None), getattr(args, "overrides", []))


def cmd_synth(args) -> int:
    from .synth import build_fixture

    summary = build_fixture(
        args.root,
        n_lenses=args.lenses,
        images_per_lens=args.images,
        height=args.height,
        width=args.width,
        seed=args.seed,
    )
    print(f"[lensprobe] now run:  python -m lensprobe.cli selftest --root {args.root}")
    print(f"[lensprobe] or point any command at:  --config {summary['config']}")
    return 0


def cmd_verify(args) -> int:
    from .dataprobe import verify_dataset

    cfg = _config(args)
    result = verify_dataset(cfg, n_samples=args.samples)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0 if result["ok"] else 1


def cmd_probe(args) -> int:
    from .dataprobe import characterise_lenslib

    cfg = _config(args)
    characterise_lenslib(cfg, n_lenses=args.lenses, out_path=args.json, figure_path=args.figure)
    return 0


def cmd_basis(args) -> int:
    from .pipeline import basis_ceiling, build_basis, build_context

    cfg = _config(args)
    ctx = build_context(cfg)
    basis = build_basis(ctx, force=args.force)
    ceiling = basis_ceiling(ctx, basis, "test")
    if ceiling:
        print("[lensprobe] round-trip ceiling on held-out lenses:")
        for key in ("mtf50_mae", "sfr_mae", "fwhm_mae_px", "field_rho"):
            if key in ceiling:
                print(f"    {key:<14s} {ceiling[key]:.6f}")
    return 0


def cmd_train(args) -> int:
    from .train_probe import train_probe

    train_probe(_config(args), model_kind=args.model, resume=args.resume)
    return 0


def _sigma_scale(value) -> float:
    """``--sigma-scale`` accepts a number or the path of a calibration file."""
    from .calibration import load_scale

    try:
        return float(value)
    except (TypeError, ValueError):
        if not Path(str(value)).is_file():
            raise SystemExit(f"--sigma-scale: {value!r} is neither a number nor an existing file")
        return load_scale(str(value))


def _sigma_scales(value):
    """``(68 % scale, 95 % scale or None)``; a calibration file supplies both."""
    from .calibration import load_scales

    try:
        return float(value), None
    except (TypeError, ValueError):
        if not Path(str(value)).is_file():
            raise SystemExit(f"--sigma-scale: {value!r} is neither a number nor an existing file")
        return load_scales(str(value))


def cmd_eval(args) -> int:
    from .evaluate import evaluate_split, print_summary

    cfg = _config(args)
    out = args.out or f"{cfg.experiment.out_dir}/{cfg.experiment.name}/eval_{args.split}.json"
    results = evaluate_split(
        cfg,
        args.ckpt,
        split=args.split,
        model_kind=args.model,
        limit=args.limit,
        out_path=out,
        gallery_split=args.gallery_split,
        sigma_scale=_sigma_scale(args.sigma_scale),
    )
    print_summary(results)
    return 0


def cmd_calibrate(args) -> int:
    from .calibration import assess, calibrate, save_calibration
    from .evaluate import evaluate_split

    cfg = _config(args)
    run_dir = Path(cfg.experiment.out_dir) / cfg.experiment.name

    def block(json_path: str, split: str) -> dict:
        if json_path:
            data = json.loads(Path(json_path).read_text(encoding="utf-8"))
        else:
            data = evaluate_split(cfg, args.ckpt, split=split, limit=0)
        if "uncertainty" not in data:
            raise SystemExit(f"{json_path or split}: no uncertainty block (model has no sigma head?)")
        return data["uncertainty"]

    fit = block(args.fit_json, args.fit_split)
    apply = block(args.apply_json, args.apply_split) if (args.apply_json or args.apply_split) else None
    report = calibrate(fit, apply)
    problems = assess(report)
    report["problems"] = problems
    out = args.out or str(run_dir / "calibration.json")
    save_calibration(
        out, report, checkpoint=str(args.ckpt), fit_split=args.fit_split, apply_split=args.apply_split
    )

    nominal = report["nominal"]
    print(f"\nsigma scale T = {report['sigma_scale']:.3f}   (fitted on {args.fit_split})")
    print(f"{'':<22}{'cov@1s':>9}{'cov@2s':>9}      nominal {nominal['coverage_1sigma']:.3f} / {nominal['coverage_2sigma']:.3f}")
    for name in ("fit_split", "apply_split"):
        if name not in report:
            continue
        label = args.fit_split if name == "fit_split" else args.apply_split
        for when in ("before", "after"):
            row = report[name][when]
            print(f"  {label:<6}{when:<8}{'':<6}{row['coverage_1sigma']:>9.3f}{row['coverage_2sigma']:>9.3f}")
            if when == "after":
                for gname, g in row["groups"].items():
                    print(f"      {gname:<14}{'':<4}{g['coverage_1sigma']:>9.3f}{g['coverage_2sigma']:>9.3f}")
    sc = report["interval_scales"]
    print(f"\nband half-widths, in multiples of the RAW sigma:")
    print(f"  68.3 % band : {sc['68.3']:.3f}")
    print(f"  95.4 % band : {sc['95.4']:.3f}   = {sc['k95']:.2f} calibrated sigma "
          f"(Gaussian tails would give 2.00)")
    for name in ("fit_split", "apply_split"):
        if name in report:
            label = args.fit_split if name == "fit_split" else args.apply_split
            print(f"  coverage of the 95.4 % band on {label:<5}: {report[name]['interval95']['coverage']:.3f}"
                  f"   by field third "
                  + "  ".join(f"{g} {v['coverage']:.2f}" for g, v in report[name]['interval95']['groups'].items()))
    if problems:
        print("\nWARNING -- the scale should not be trusted as is:")
        for line in problems:
            print(f"  - {line}")
    else:
        print("\nthe scale transfers to the held-out split and the error shape fits.")
    print(f"\n[lensprobe] calibration -> {out}")
    return 0


def cmd_bootstrap(args) -> int:
    from . import bootstrap as bs

    a = bs.load_per_lens(args.a)
    keys = tuple(k for k in args.keys.split(",") if k) or bs.DEFAULT_KEYS
    results = {}
    for path in args.b:
        b = bs.load_per_lens(path)
        res = bs.compare(a, b, keys, n_boot=args.n_boot, seed=args.seed, alpha=args.alpha)
        results[path] = res
        label = lambda p: Path(p).name.split(".")[0].replace("eval_test_", "")
        print("\n" + bs.format_report(res, label(args.a), label(path)))
    if args.out:
        bs.save(args.out, {"a": args.a, "comparisons": results})
        print(f"\n[lensprobe] bootstrap -> {args.out}")
    return 0


def cmd_gap(args) -> int:
    from . import gap

    cfg = _config(args)
    out = args.out or f"{cfg.experiment.out_dir}/{cfg.experiment.name}/gap.json"
    result = gap.generalisation_gap(
        cfg, args.ckpt, n_lenses=args.n_lenses, seed=args.seed, limit=args.limit,
        n_boot=args.n_boot, out_path=out,
    )
    print("\n" + gap.format_report(result))
    return 0


def cmd_restore(args) -> int:
    from .train_restore import train_restore

    cfg = _config(args)
    if args.arm:
        cfg.restore.condition = args.arm
    if args.probe_ckpt:
        cfg.restore.probe_ckpt = args.probe_ckpt
    train_restore(cfg, resume=args.resume)
    return 0


def cmd_report(args) -> int:
    from .engine import pick_device
    from .models import LensProbeNet
    from .pipeline import build_basis, build_context
    from .report import write_report

    cfg = _config(args)
    device = pick_device(cfg.train.device)
    ctx = build_context(cfg, verbose=False)
    basis = build_basis(ctx, verbose=False, on_mismatch="error")
    model = LensProbeNet(cfg, basis).to(device)
    payload = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(payload["model"])

    gt = ctx.lenslib.load(args.lens) if args.lens else None
    s68, s95 = _sigma_scales(args.sigma_scale)
    summary = write_report(
        model, cfg, args.image, args.out, device, gt_table=gt, n_repeats=args.repeats,
        sigma_scale=s68, sigma_scale_95=s95,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "mtf50_profile"}, indent=2)[:1600])
    print(f"\n[lensprobe] figure -> {summary['figure']}")
    return 0


def cmd_selftest(args) -> int:
    from .selftest import run_selftest

    return run_selftest(args.root, skip_restore=args.skip_restore)


COMMANDS = {
    "synth": cmd_synth,
    "verify": cmd_verify,
    "probe": cmd_probe,
    "basis": cmd_basis,
    "train": cmd_train,
    "eval": cmd_eval,
    "calibrate": cmd_calibrate,
    "bootstrap": cmd_bootstrap,
    "gap": cmd_gap,
    "restore": cmd_restore,
    "report": cmd_report,
    "selftest": cmd_selftest,
}


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return COMMANDS[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
