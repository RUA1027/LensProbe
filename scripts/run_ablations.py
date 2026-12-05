"""Run the baselines, the main model and every ablation, then tabulate.

Each variant is a config file, so this script is only orchestration: train,
evaluate on the held-out lenses, collect the same metrics for every row, and
write a Markdown table plus a CSV.

    python scripts/run_ablations.py --set data.root=/path/to/omnilens2
    python scripts/run_ablations.py --only no_chroma,no_coords --skip-train

Rows are ordered so the comparison reads top to bottom: what a trivial predictor
gets, what a classical method gets, what the full model gets, and then what each
removed component costs.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lensprobe.config import load_config  # noqa: E402
from lensprobe.evaluate import evaluate_split  # noqa: E402
from lensprobe.train_probe import train_probe  # noqa: E402

REPORT_KEYS = [
    "mtf50_mae",
    "center_mtf50_mae",
    "corner_mtf50_mae",
    "field_rho",
    "asym_mae",
    "sfr_mae",
    "fwhm_mae_px",
    "coverage_1sigma",
]

HEADERS = {
    "mtf50_mae": "MTF50 MAE",
    "center_mtf50_mae": "centre",
    "corner_mtf50_mae": "corner",
    "field_rho": "field rho",
    "asym_mae": "asym MAE",
    "sfr_mae": "SFR MAE",
    "fwhm_mae_px": "FWHM px",
    "coverage_1sigma": "cov@1s",
    "recall@1": "R@1",
}


def variants(config_dir: Path, default_config: Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = [
        {"name": "baseline: predict the mean", "config": default_config, "model": "mean"},
        {"name": "baseline: classical ridge", "config": default_config, "model": "ridge"},
        {"name": "LensProbe (full)", "config": default_config, "model": "lensprobe"},
    ]
    for path in sorted(config_dir.glob("*.yaml")):
        rows.append({"name": f"ablation: {path.stem}", "config": path, "model": "lensprobe"})
    return rows


def run_one(row: Dict[str, object], overrides: List[str], split: str, skip_train: bool,
            limit: int) -> Optional[Dict[str, object]]:
    cfg = load_config(row["config"], overrides)
    suffix = "" if row["model"] == "lensprobe" else f"_{row['model']}"
    ckpt = Path(cfg.experiment.out_dir) / (cfg.experiment.name + suffix) / "checkpoints/best.pt"

    if not skip_train:
        started = time.time()
        train_probe(load_config(row["config"], overrides), model_kind=str(row["model"]))
        row["train_minutes"] = (time.time() - started) / 60.0
    if not ckpt.is_file():
        print(f"  !! no checkpoint at {ckpt}; skipping {row['name']}")
        return None

    results = evaluate_split(
        load_config(row["config"], overrides),
        ckpt,
        split=split,
        model_kind=str(row["model"]),
        limit=limit,
        out_path=ckpt.parent.parent / f"eval_{split}.json",
    )
    out = {"name": row["name"], "config": str(row["config"]), "model": row["model"]}
    out.update({k: results["metrics"].get(k) for k in REPORT_KEYS})
    out["recall@1"] = results.get("retrieval", {}).get("recall@1")
    out["ceiling_mtf50_mae"] = (results.get("basis_ceiling") or {}).get("mtf50_mae")
    if "train_minutes" in row:
        out["train_minutes"] = row["train_minutes"]
    return out


def to_markdown(rows: List[Dict[str, object]]) -> str:
    columns = REPORT_KEYS + ["recall@1"]
    header = "| variant | " + " | ".join(HEADERS[c] for c in columns) + " |"
    sep = "|---" * (len(columns) + 1) + "|"
    lines = [header, sep]
    for row in rows:
        cells = []
        for column in columns:
            value = row.get(column)
            cells.append("--" if value is None else f"{value:.4f}")
        lines.append(f"| {row['name']} | " + " | ".join(cells) + " |")
    ceiling = next((r.get("ceiling_mtf50_mae") for r in rows if r.get("ceiling_mtf50_mae")), None)
    if ceiling:
        lines.append("")
        lines.append(f"Basis round-trip ceiling on held-out lenses: MTF50 MAE = {ceiling:.5f} cyc/px.")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--ablation-dir", default="configs/ablations")
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--only", default="", help="comma-separated ablation stems")
    parser.add_argument("--skip-train", action="store_true", help="evaluate existing checkpoints")
    parser.add_argument("--out", default="docs/ablation_results")
    args = parser.parse_args()

    rows = variants(Path(args.ablation_dir), Path(args.config))
    if args.only:
        wanted = {s.strip() for s in args.only.split(",")}
        rows = [
            r for r in rows
            if Path(str(r["config"])).stem in wanted or str(r["model"]) in wanted
        ]

    collected: List[Dict[str, object]] = []
    for row in rows:
        print(f"\n########## {row['name']} ##########", flush=True)
        try:
            result = run_one(row, args.overrides, args.split, args.skip_train, args.limit)
        except Exception:  # noqa: BLE001 - one broken variant must not lose the rest
            traceback.print_exc()
            continue
        if result:
            collected.append(result)

    if not collected:
        print("no variants produced results")
        return 1

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text(to_markdown(collected), encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(collected, indent=2), encoding="utf-8")
    fields = sorted({k for r in collected for k in r})
    with out.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(collected)

    print("\n" + to_markdown(collected))
    print(f"\n-> {out.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
