"""End-to-end self test on the synthetic fixture.

Runs the entire chain -- verify, characterise, fit basis, train the estimator,
train the ridge baseline, evaluate both, run the restoration arms, write a
report -- at toy scale on CPU in a couple of minutes.  It is the answer to
"is the pipeline actually wired together", and it doubles as a regression test
after the real data lands: point ``--root`` at the real dataset config and the
same script exercises the same code paths.

The test asserts *behaviour*, not just absence of exceptions: the estimator must
beat the predict-the-mean baseline on the held-out lenses, because on the
fixture the aberration really is recoverable from the images.
"""

from __future__ import annotations

import json
import traceback
from pathlib import Path
from typing import Dict, List, Tuple

import torch

from .config import load_config


def _step(name: str, results: List[Tuple[str, bool, str]], fn):
    print(f"\n----- {name} -----", flush=True)
    try:
        detail = fn() or ""
        results.append((name, True, str(detail)))
        return True
    except Exception as exc:  # noqa: BLE001 - the point is to report every failure
        traceback.print_exc()
        results.append((name, False, f"{type(exc).__name__}: {exc}"))
        return False


def run_selftest(root: str = "data/synthetic", skip_restore: bool = False) -> int:
    from .dataprobe import characterise_lenslib, verify_dataset
    from .evaluate import evaluate_split, print_summary
    from .pipeline import basis_ceiling, build_basis, build_context
    from .report import write_report
    from .train_probe import train_probe
    from .train_restore import train_restore

    config_path = Path(root) / "synthetic.yaml"
    if not config_path.is_file():
        from .synth import build_fixture

        print(f"[selftest] no fixture at {root}; building one")
        build_fixture(root, n_lenses=40, images_per_lens=8, height=384, width=576, seed=0)

    results: List[Tuple[str, bool, str]] = []
    state: Dict[str, object] = {}

    def load_cfg():
        return load_config(config_path)

    def _verify():
        report = verify_dataset(load_cfg())
        if not report["ok"]:
            raise AssertionError("dataset verification failed")
        return f"{report['n_lenses']} lenses, {report['n_images']} images"

    def _characterise():
        report = characterise_lenslib(
            load_cfg(),
            n_lenses=40,
            out_path=Path(root) / "reports/lenslib_stats.json",
            figure_path=Path(root) / "reports/lenslib_stats.png",
        )
        return f"intrinsic rank@99% = {report['intrinsic_dimension']['rank_for_99pct']}"

    def _basis():
        cfg = load_cfg()
        ctx = build_context(cfg, verbose=False)
        basis = build_basis(ctx, force=True, verbose=True)
        ceiling = basis_ceiling(ctx, basis, "test")
        state["ceiling"] = ceiling
        return f"ceiling mtf50_mae = {ceiling['mtf50_mae']:.5f} cyc/px"

    def _run_dir(kind: str) -> Path:
        cfg = load_cfg()
        name = cfg.experiment.name + (f"_{kind}" if kind != "lensprobe" else "")
        return Path(cfg.experiment.out_dir) / name / "checkpoints/best.pt"

    def _train(kind: str):
        def inner():
            out = train_probe(load_cfg(), model_kind=kind)
            key = "best_mtf50_mae" if "best_mtf50_mae" in out else "mtf50_mae"
            return f"{kind}: val {key} = {out.get(key, float('nan')):.5f}"

        return inner

    def _eval(kind: str):
        def inner():
            cfg = load_cfg()
            results_json = evaluate_split(
                cfg,
                _run_dir(kind),
                split="test",
                model_kind=kind,
                out_path=Path(root) / f"reports/eval_test_{kind}.json",
            )
            print_summary(results_json)
            state.setdefault("test", {})[kind] = results_json["metrics"]
            return f"{kind}: test mtf50_mae = {results_json['metrics']['mtf50_mae']:.5f}"

        return inner

    def _beats_baseline():
        test = state.get("test", {})
        net = test.get("lensprobe", {}).get("mtf50_mae")
        mean = test.get("mean", {}).get("mtf50_mae")
        if net is None or mean is None:
            raise AssertionError("missing metrics to compare")
        if not net < mean:
            raise AssertionError(
                f"estimator ({net:.5f}) did not beat the predict-the-mean baseline ({mean:.5f}) "
                "-- on the fixture the aberration is recoverable, so this is a real failure"
            )
        return f"{net:.5f} < {mean:.5f} (mean baseline), improvement {100 * (1 - net / mean):.1f}%"

    def _report():
        cfg = load_cfg()
        from .engine import pick_device
        from .models import LensProbeNet

        device = pick_device(cfg.train.device)
        ctx = build_context(cfg, verbose=False)
        basis = build_basis(ctx, verbose=False)
        model = LensProbeNet(cfg, basis).to(device)
        ckpt = Path(cfg.experiment.out_dir) / cfg.experiment.name / "checkpoints/best.pt"
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False)["model"])
        record = ctx.index.restrict(ctx.lenses("test")).records[0]
        summary = write_report(
            model,
            cfg,
            record.ab,
            Path(root) / "reports",
            device,
            gt_table=ctx.lenslib.load(record.lens),
            n_repeats=2,
        )
        return f"verdict={summary['verdict']}, figure={summary['figure']}"

    def _restore_arm(arm: str):
        def inner():
            cfg = load_cfg()
            cfg.restore.condition = arm
            if arm == "pred":
                cfg.restore.probe_ckpt = str(
                    Path(cfg.experiment.out_dir) / cfg.experiment.name / "checkpoints/best.pt"
                )
            out = train_restore(cfg)
            state.setdefault("restore", {})[arm] = out["best_psnr"]
            return f"arm={arm} best val PSNR = {out['best_psnr']:.3f} dB"

        return inner

    _step("verify dataset", results, _verify)
    _step("characterise lenslib", results, _characterise)
    _step("fit basis", results, _basis)
    _step("baseline: predict the mean", results, _train("mean"))
    _step("baseline: classical ridge", results, _train("ridge"))
    _step("train estimator", results, _train("lensprobe"))
    for kind in ("mean", "ridge", "lensprobe"):
        _step(f"evaluate on held-out lenses: {kind}", results, _eval(kind))
    _step("estimator beats the mean baseline", results, _beats_baseline)
    _step("single-image optical report", results, _report)
    if not skip_restore:
        for arm in ("none", "oracle", "pred"):
            _step(f"restoration arm: {arm}", results, _restore_arm(arm))

    print("\n================ SELFTEST SUMMARY ================")
    for name, ok, detail in results:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:<38s} {detail}")
    failures = [r for r in results if not r[1]]
    arms = state.get("restore", {})
    if len(arms) == 3:
        gain = arms["pred"] - arms["none"]
        headroom = arms["oracle"] - arms["none"]
        share = 100 * gain / headroom if abs(headroom) > 1e-6 else float("nan")
        print(
            f"\n  utility check (FIXTURE SCALE -- NOT A RESULT): "
            f"none={arms['none']:.3f} dB, pred={arms['pred']:.3f} dB, "
            f"oracle={arms['oracle']:.3f} dB  ->  {share:.0f}% of the oracle headroom."
        )
        print(
            "  At a few hundred iterations these arms are noise; the self-test only "
            "proves they run.\n  The real comparison needs the full budget in "
            "configs/default.yaml on the released data."
        )
    out_path = Path(root) / "reports/selftest.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {"results": [{"step": n, "ok": o, "detail": d} for n, o, d in results], "state": _jsonable(state)},
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n  {len(results) - len(failures)}/{len(results)} steps passed  ->  {out_path}")
    return 1 if failures else 0


def _jsonable(obj):
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, torch.Tensor):
        return obj.tolist()
    return obj


__all__ = ["run_selftest"]
