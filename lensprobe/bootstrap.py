"""Confidence intervals for model comparisons on a small set of held-out lenses.

The test split is 50 lenses.  A headline like "34 % better than ridge" is one draw
from that sample; without an interval it cannot be told apart from luck of the
draw, and the sample is small enough for that to matter.

Design choices, each of which matters:

* **The lens is the unit of resampling.**  The ~40 images of one lens share a
  single target table, so they are not independent; treating the 2,040 images as
  independent would shrink the interval by roughly the square root of 40 and make
  every result look decisive.  Generalisation is *to new lenses*, so lenses are
  resampled (a cluster bootstrap).
* **Paired.**  Both models are scored on the same lenses, and a resample draws the
  same lenses for both.  Lens difficulty varies a lot (the mean baseline alone
  ranges over an order of magnitude); an unpaired comparison would spend its
  whole interval on that and learn nothing about the models.
* **The statistic is the lens-weighted mean** -- each lens counts once.  It differs
  slightly from the image-weighted aggregate in the evaluation table (lenses have
  different image counts), which is stated in the output rather than hidden.

An interval says whether the average gap is distinguishable from zero.  It does
not say whether the model wins *consistently*, so the win count (with an exact sign
test) and the spread of per-lens gains are reported alongside: an average can be
carried by a handful of lenses.

**Two summaries of "how much better", because they answer different questions**
(and because one of them is easier to get an honest interval for):

* *pooled* -- ``1 - mean(A) / mean(B)``.  Matches the aggregate in the evaluation
  table, but a ratio of means is dominated by the lenses with the largest errors
  (here: the sharpest ones), and its sampling distribution is skewed.
* *typical lens* -- ``1 - exp(mean(log(A_i / B_i)))``, the geometric-mean per-lens
  ratio.  Every lens counts equally, and the log ratio of a pair is far better
  behaved than either error alone.

**How far to trust the "95 %" intervals** -- measured, not assumed.  Simulating
300-400 experiments with 50 lenses, a known effect and lens difficulty spread over
roughly a factor of 10, the percentile intervals contained the truth: *pooled*
~89 %, *typical lens* ~92 % of the time (BCa did not improve on the pooled one).
So both slightly under-cover at this sample size; read them as roughly 90 %
intervals.  They are still informative -- the point is not to claim 95 % to the
decimal, but to say that a gap of 34 % with an interval of 18-47 % is not luck.
"""

from __future__ import annotations

import csv
import json
from math import comb
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

#: per-lens columns that are ratios of near-zero quantities or constants, not
#: measurements: a single outlier lens would dominate any mean of them.
SKIP_KEYS = frozenset({"asym_orders", "fwhm_rel", "asym_rho"})

#: the metrics worth an interval, in reading order.
DEFAULT_KEYS = (
    "mtf50_mae",
    "mtf50_rel",       # scale-free: absolute error grows with a lens's sharpness
    "center_mtf50_mae",
    "corner_mtf50_mae",
    "sfr_mae",
    "fwhm_mae_px",
    "asym_mae",
    "field_rho",
)


def direction(key: str) -> str:
    """'lower' / 'higher' is better, from the metric's name."""
    if key.endswith("rho"):
        return "higher"
    if key.endswith(("mae", "rmse", "rel", "mae_px")):
        return "lower"
    raise ValueError(f"don't know whether lower or higher is better for {key!r}")


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
PerLens = Dict[str, Dict[str, float]]


def load_per_lens(path: str | Path) -> PerLens:
    """Per-lens metrics from an eval ``.per_lens.csv`` or the eval ``.json``."""
    target = Path(path)
    if target.suffix.lower() == ".json":
        data = json.loads(target.read_text(encoding="utf-8"))
        rows = data.get("per_lens", data)
        return {str(k): {m: float(v) for m, v in r.items()} for k, r in rows.items()}
    with target.open(newline="", encoding="utf-8") as handle:
        return {
            row["lens"]: {k: float(v) for k, v in row.items() if k != "lens" and v != ""}
            for row in csv.DictReader(handle)
        }


def align(a: PerLens, b: PerLens) -> List[str]:
    """Lens names present in both, sorted; refuses a comparison with no overlap."""
    common = sorted(set(a) & set(b))
    if not common:
        raise ValueError("the two evaluations share no lenses -- were they run on the same split?")
    if len(common) != len(a) or len(common) != len(b):
        print(f"[bootstrap] WARNING: using {len(common)} common lenses "
              f"(a has {len(a)}, b has {len(b)})")
    return common


# --------------------------------------------------------------------------- #
# statistics
# --------------------------------------------------------------------------- #
def _interval(samples: np.ndarray, alpha: float) -> Tuple[float, float]:
    lo, hi = np.quantile(samples, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(lo), float(hi)


def sign_test_p(wins: int, losses: int) -> float:
    """Exact two-sided binomial sign test (ties already removed)."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = max(wins, losses)
    tail = sum(comb(n, i) for i in range(k, n + 1)) / 2.0**n
    return float(min(1.0, 2.0 * tail))


def compare_metric(
    x: np.ndarray, y: np.ndarray, key: str, idx: np.ndarray, alpha: float = 0.05
) -> Dict[str, object]:
    """Paired comparison of model A (``x``) against B (``y``) on one metric.

    ``idx`` is the ``[n_boot, n_lenses]`` matrix of resampled lens indices, shared
    across metrics so every number in one report comes from the same resamples.
    """
    better = direction(key)
    xb, yb = x[idx].mean(axis=1), y[idx].mean(axis=1)
    out: Dict[str, object] = {
        "direction": better,
        "a_mean": float(x.mean()),
        "a_ci": _interval(xb, alpha),
        "b_mean": float(y.mean()),
        "b_ci": _interval(yb, alpha),
        "diff": float((x - y).mean()),
        "diff_ci": _interval(xb - yb, alpha),
    }
    if better == "lower":
        # relative error reduction: positive means A is better
        out["rel_improvement"] = float(1.0 - x.mean() / y.mean())
        out["rel_improvement_ci"] = _interval(1.0 - xb / yb, alpha)
        log_ratio = np.log(np.maximum(x, 1e-12) / np.maximum(y, 1e-12))
        out["typical_improvement"] = float(1.0 - np.exp(log_ratio.mean()))
        out["typical_improvement_ci"] = _interval(1.0 - np.exp(log_ratio[idx].mean(axis=1)), alpha)
        a_wins = int((x < y).sum())
        b_wins = int((x > y).sum())
        per_lens_gain = 1.0 - x / np.maximum(y, 1e-12)
    else:
        out["rel_improvement"] = None
        out["rel_improvement_ci"] = None
        out["typical_improvement"] = None
        out["typical_improvement_ci"] = None
        a_wins = int((x > y).sum())
        b_wins = int((x < y).sum())
        per_lens_gain = x - y
    out["wins"] = a_wins
    out["losses"] = b_wins
    out["ties"] = int(len(x) - a_wins - b_wins)
    out["sign_test_p"] = sign_test_p(a_wins, b_wins)
    q10, q50, q90 = np.quantile(per_lens_gain, [0.1, 0.5, 0.9])
    out["per_lens_gain_quantiles"] = {"p10": float(q10), "median": float(q50), "p90": float(q90)}
    return out


def compare(
    a: PerLens,
    b: PerLens,
    keys: Sequence[str] = DEFAULT_KEYS,
    n_boot: int = 20000,
    seed: int = 0,
    alpha: float = 0.05,
) -> Dict[str, object]:
    """Cluster-bootstrap comparison of two evaluations over their common lenses."""
    names = align(a, b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(names), size=(int(n_boot), len(names)))
    metrics: Dict[str, object] = {}
    worst: Dict[str, List[Tuple[str, float]]] = {}
    for key in keys:
        if key in SKIP_KEYS:
            continue
        if not all(key in a[n] and key in b[n] for n in names):
            continue
        x = np.array([a[n][key] for n in names], dtype=np.float64)
        y = np.array([b[n][key] for n in names], dtype=np.float64)
        metrics[key] = compare_metric(x, y, key, idx, alpha)
        if direction(key) == "lower":
            gap = x - y                                    # positive = A worse
            order = np.argsort(-gap)[:3]
            worst[key] = [(names[i], float(gap[i])) for i in order if gap[i] > 0]
    return {
        "n_lenses": len(names),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "alpha": alpha,
        "unit": "lens (cluster bootstrap, paired); statistic = lens-weighted mean",
        "metrics": metrics,
        "lenses_where_a_loses_most": worst,
    }


# --------------------------------------------------------------------------- #
# presentation
# --------------------------------------------------------------------------- #
def format_report(result: Dict[str, object], a_name: str = "A", b_name: str = "B") -> str:
    ci = int(round(100 * (1 - result["alpha"])))
    lines = [
        f"{a_name}  vs  {b_name}   -- {result['n_lenses']} lenses, nominal {ci}% intervals, "
        f"{result['n_boot']:,} paired lens-bootstrap resamples",
        "(means are lens-weighted: each lens counts once.  pooled = 1 - mean(A)/mean(B);"
        " typical lens = geometric-mean per-lens ratio)",
        "",
        f"{'metric':<18}{a_name[:9]:>10}{b_name[:9]:>10}   {'pooled gain':>12}  {'interval':<17}"
        f"{'typical lens':>13}  {'interval':<17}{'wins/losses':>12}{'sign p':>9}",
    ]
    for key, m in result["metrics"].items():
        if m["rel_improvement"] is not None:
            lo, hi = m["rel_improvement_ci"]
            tlo, thi = m["typical_improvement_ci"]
            gain = (
                f"{100 * m['rel_improvement']:>+10.1f} %  [{100 * lo:>+6.1f},{100 * hi:>+6.1f}] "
                f"{100 * m['typical_improvement']:>+11.1f} %  [{100 * tlo:>+6.1f},{100 * thi:>+6.1f}] "
            )
        else:
            lo, hi = m["diff_ci"]
            gain = f"{m['diff']:>+10.3f}    [{lo:>+6.3f},{hi:>+6.3f}]   (absolute difference)" + " " * 14
        lines.append(
            f"{key:<18}{m['a_mean']:>10.5f}{m['b_mean']:>10.5f}   {gain}"
            f"{m['wins']:>6}/{m['losses']:<5}{m['sign_test_p']:>9.1e}"
        )
    lines += [
        "",
        "Simulated coverage of these intervals at 50 lenses: pooled ~89 %, typical lens ~92 % "
        "(nominal 95 %) -- read them as roughly 90 % intervals.",
    ]
    q = result["metrics"].get("mtf50_mae", {}).get("per_lens_gain_quantiles")
    if q:
        lines += [
            "",
            f"per-lens MTF50 error reduction of A over B: median {100 * q['median']:+.0f} %, "
            f"10th-90th percentile {100 * q['p10']:+.0f} % .. {100 * q['p90']:+.0f} %",
        ]
    worst = result["lenses_where_a_loses_most"].get("mtf50_mae") or []
    if worst:
        lines.append("lenses where A loses most (MTF50, cyc/px worse): "
                     + ", ".join(f"{n} ({g:+.4f})" for n, g in worst))
    else:
        lines.append("no lens on which A is worse on MTF50")
    return "\n".join(lines)


def save(path: str | Path, results: Dict[str, object]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return target


__all__ = [
    "DEFAULT_KEYS",
    "load_per_lens",
    "compare",
    "compare_metric",
    "sign_test_p",
    "format_report",
    "save",
    "direction",
]
