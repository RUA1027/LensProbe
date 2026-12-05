"""Line up finished runs on a learning curve over the number of training lenses.

Every run writes its test result (``eval_test_lensprobe.json``) and its
generalisation-gap summary (``gap.json``) into ``reports/<run name>/``.  This reads
them back as one row per run, so "does adding lenses help, and by how much?" is a
table rather than a pile of notebooks.

A curve is only a curve if every point was measured on the same held-out lenses;
otherwise the differences are partly differences between test sets.  ``collect``
therefore records the identity of each run's test lenses, and ``comparable`` says
whether they agree.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

RESULT = "eval_test_lensprobe.json"
GAP = "gap.json"


def _read(path: Path) -> Optional[Dict[str, object]]:
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    except (OSError, json.JSONDecodeError):
        return None


def collect(report_root: str | Path, result: str = RESULT, gap: str = GAP) -> List[Dict[str, object]]:
    """One row per ``<report_root>/<run>/`` that holds a test result, by training-lens count."""
    root = Path(report_root)
    rows: List[Dict[str, object]] = []
    for run_dir in sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []:
        res = _read(run_dir / result)
        if not res:
            continue
        metrics = res.get("metrics", {})
        ceiling = res.get("basis_ceiling") or {}
        row: Dict[str, object] = {
            "run": run_dir.name,
            "n_train_lenses": res.get("n_train_lenses"),
            "n_test_lenses": res.get("n_lenses"),
            "eval_images_per_lens": res.get("eval_images_per_lens"),
            "mtf50_mae": metrics.get("mtf50_mae"),
            "corner_mtf50_mae": metrics.get("corner_mtf50_mae"),
            "ceiling": ceiling.get("mtf50_mae"),
            "recall@1": (res.get("retrieval") or {}).get("recall@1"),
            "test_lenses": sorted((res.get("per_lens") or {}).keys()),
            "result_path": str(run_dir / result),
        }
        g = _read(run_dir / gap)
        if g:
            s = g.get("summary", {})
            row["test_remaining"] = s.get("test", {}).get("remaining")
            row["test_remaining_ci"] = s.get("test", {}).get("remaining_ci")
            row["train_remaining"] = s.get("train", {}).get("remaining")
            row["mean_baseline"] = s.get("test", {}).get("mean_baseline")
            row["gap_ratio"] = (g.get("comparison") or {}).get("test_over_train_remaining")
        rows.append(row)
    rows.sort(key=lambda r: (r["n_train_lenses"] is None, r["n_train_lenses"] or 0, r["run"]))
    return rows


def comparable(rows: List[Dict[str, object]]) -> Dict[str, object]:
    """Do all runs share the same held-out lenses?  ``{"ok": bool, "detail": str}``."""
    sets = {r["run"]: frozenset(r.get("test_lenses") or ()) for r in rows}
    if len(set(sets.values())) <= 1:
        return {"ok": True, "detail": f"all {len(sets)} runs were scored on the same {len(next(iter(sets.values()), ()))} test lenses"}
    sizes = {k: len(v) for k, v in sets.items()}
    common = frozenset.intersection(*sets.values()) if sets else frozenset()
    return {
        "ok": False,
        "detail": (
            f"the runs were scored on DIFFERENT test lenses ({sizes}); only {len(common)} lenses are "
            "common to all. Differences between rows then mix model and test-set effects -- "
            "compare on the common lenses (per-lens files) or re-evaluate on one split."
        ),
        "common": sorted(common),
    }


def format_table(rows: List[Dict[str, object]]) -> str:
    def f(v, fmt):
        return "-" if v is None else format(v, fmt)

    head = (
        f"{'run':<28}{'train lenses':>13}{'test mtf50':>12}{'ceiling':>10}"
        f"{'test remain.':>13}{'train remain.':>14}{'gap x':>7}{'R@1':>7}"
    )
    lines = [head, "-" * len(head)]
    for r in rows:
        lines.append(
            f"{str(r['run'])[:27]:<28}{f(r['n_train_lenses'], 'd'):>13}{f(r['mtf50_mae'], '.5f'):>12}"
            f"{f(r['ceiling'], '.5f'):>10}{f(r.get('test_remaining'), '.3f'):>13}"
            f"{f(r.get('train_remaining'), '.3f'):>14}{f(r.get('gap_ratio'), '.2f'):>7}"
            f"{f(r['recall@1'], '.3f'):>7}"
        )
    verdict = comparable(rows)
    lines += ["", ("OK: " if verdict["ok"] else "WARNING: ") + verdict["detail"]]
    return "\n".join(lines)


__all__ = ["collect", "comparable", "format_table"]
