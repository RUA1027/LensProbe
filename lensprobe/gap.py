"""Generalisation gap: one checkpoint, lenses it trained on vs lenses it never saw.

The training curve shows validation flat while the training loss keeps falling, and
"the model is memorising its training lenses" is the natural reading.  It is also
only an *inference* -- a loss and a metric on different scales.  The direct test is
to run the same checkpoint, same protocol, on training lenses and on held-out ones.

What makes that comparison honest is the normalisation.  Training lenses are not the
same difficulty as test lenses (the first full run's val and test already differed
by 26 % on the predict-the-mean baseline), so raw errors cannot be compared.  Instead
every split gets its own two reference points, computed on exactly its own lenses:

* the **ceiling** -- the error of passing the true table through the basis; the best
  any basis-constrained model could do on those lenses;
* the **mean baseline** -- predict the average table; what knowing nothing achieves.

and the headline is the **remaining fraction**

    remaining = (model - ceiling) / (mean - ceiling)

the share of the *reducible* error (between knowing nothing and the ceiling) that
the model has not removed.  0 is perfect, 1 is no better than predicting the mean.
If the model has genuinely learned the optics, ``remaining`` on lenses it trained on
and on lenses it did not should be close.  If it has memorised, train is far lower.

The training lenses are a random sample the size of the test split (so the
intervals are comparable), the same 48 deterministic patches per image are used
everywhere, and the blind-ID gallery is each split's own lens list.

Limits worth stating: the model trained on every image of its training lenses, so a
train-vs-test gap mixes *lens* memorisation with *image* memorisation; they cannot be
separated without holding images of the training lenses out.  And the basis was fitted
on the training lenses, which is why each split's ceiling is computed separately.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from .config import Config
from .metrics import table_metrics

KEY = "mtf50_mae"
EXTRA_KEYS = ("center_mtf50_mae", "corner_mtf50_mae", "sfr_mae")

#: ratio of the test to the train ``remaining`` fraction above which the gap is
#: called large / moderate (lower end of the interval must clear it)
LARGE_GAP = 1.5

#: if the model leaves at least this share of the reducible error even on the
#: lenses it trained on, it has not learned the task and the gap is moot
UNDERFIT = 0.8


# --------------------------------------------------------------------------- #
# image-independent references
# --------------------------------------------------------------------------- #
@torch.no_grad()
def reference_metrics(ctx, basis, names: Sequence[str], cfg: Config) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Per-lens metrics of the two predictors that never look at an image.

    ``mean`` is the average table; ``ceiling`` passes the true table through the
    basis.  Neither needs a photograph, so this is table arithmetic only.
    """
    device = basis.feat_mean.device
    n_sfr = cfg.data.n_sfr_out
    orders = tuple(cfg.loss.asymmetry_orders)
    mean_table = basis.decode(torch.zeros(1, basis.rank, device=device))
    out: Dict[str, Dict[str, Dict[str, float]]] = {"mean": {}, "ceiling": {}}
    for name in names:
        gt = ctx.lenslib.load(name).to(device)[None]
        out["mean"][name] = table_metrics(mean_table.float().cpu(), gt.float().cpu(), n_sfr, asym_orders=orders)
        out["ceiling"][name] = table_metrics(
            basis.residual_table(gt).float().cpu(), gt.float().cpu(), n_sfr, asym_orders=orders
        )
    return out


# --------------------------------------------------------------------------- #
# statistics (no model needed -- tested on their own)
# --------------------------------------------------------------------------- #
def _stats(net: np.ndarray, mean: np.ndarray, ceil: np.ndarray, idx: np.ndarray):
    n_, m_, c_ = net[idx].mean(1), mean[idx].mean(1), ceil[idx].mean(1)
    remaining = (n_ - c_) / np.maximum(m_ - c_, 1e-12)
    return remaining, n_ / np.maximum(m_, 1e-12)


def _ci(x: np.ndarray, alpha: float = 0.05):
    lo, hi = np.quantile(x, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def summarise_split(
    net: Sequence[float], mean: Sequence[float], ceiling: Sequence[float],
    n_boot: int = 10000, seed: int = 0, alpha: float = 0.05,
) -> Dict[str, object]:
    """Point estimates and lens-level bootstrap intervals for one split.

    The three sequences are per-lens values for the *same* lenses.
    """
    net, mean, ceiling = (np.asarray(v, dtype=np.float64) for v in (net, mean, ceiling))
    n = len(net)
    if not (len(mean) == len(ceiling) == n) or n == 0:
        raise ValueError("net, mean and ceiling must be the same non-zero length")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(n_boot), n))
    rem_b, ratio_b = _stats(net, mean, ceiling, idx)
    rem0, ratio0 = _stats(net, mean, ceiling, np.arange(n)[None])
    typical = np.exp(np.mean(np.log(np.maximum(net, 1e-12) / np.maximum(mean, 1e-12))))
    return {
        "n_lenses": n,
        "net": float(net.mean()),
        "mean_baseline": float(mean.mean()),
        "ceiling": float(ceiling.mean()),
        "remaining": float(rem0[0]),
        "remaining_ci": _ci(rem_b, alpha),
        "ratio_to_mean": float(ratio0[0]),
        "ratio_to_mean_ci": _ci(ratio_b, alpha),
        "typical_ratio_to_mean": float(typical),
        "_remaining_boot": rem_b,
    }


def compare_splits(
    train: Dict[str, object], test: Dict[str, object],
    train_arrays, test_arrays, n_boot: int = 10000, seed: int = 1, alpha: float = 0.05,
) -> Dict[str, object]:
    """Test-over-train ratio of the remaining fraction, with an interval.

    The two splits hold different lenses, so the bootstrap resamples each
    independently (an unpaired comparison).
    """
    rng = np.random.default_rng(seed)
    rem = {}
    for name, arrays in (("train", train_arrays), ("test", test_arrays)):
        net, mean, ceil = (np.asarray(a, dtype=np.float64) for a in arrays)
        idx = rng.integers(0, len(net), size=(int(n_boot), len(net)))
        rem[name] = _stats(net, mean, ceil, idx)[0]
    ratio = rem["test"] / np.maximum(rem["train"], 1e-12)
    point = test["remaining"] / max(train["remaining"], 1e-12)
    lo, hi = _ci(ratio, alpha)
    return {"test_over_train_remaining": float(point), "ci": (lo, hi),
            "p_test_not_worse": float((ratio <= 1.0).mean()),
            "train_remaining": float(train["remaining"]), "test_remaining": float(test["remaining"])}


def verdict(cmp: Dict[str, object]) -> str:
    """Plain-language reading, stated with the thresholds it used."""
    r, (lo, hi) = cmp["test_over_train_remaining"], cmp["ci"]
    tr = cmp.get("train_remaining")
    if tr is not None and tr >= UNDERFIT:
        # Not a "no gap" result: a model that has not learned the training lenses has
        # no generalisation to speak of, and reading the ratio would reassure falsely.
        return (f"UNDERFIT: on lenses it trained on the model still leaves {tr:.2f} of the reducible "
                f"error (threshold {UNDERFIT}) -- it has barely learned even the training set, so "
                "the train/test comparison says nothing about generalisation. Train longer or "
                "check the run before drawing conclusions.")
    head = f"test leaves {r:.2f}x as much reducible error as train (95% interval {lo:.2f} .. {hi:.2f})"
    if lo > LARGE_GAP:
        return (head + f" -> LARGE generalisation gap (interval entirely above {LARGE_GAP}x). "
                "The model fits lenses it trained on much better than new ones: more lenses "
                "or stronger regularisation are the right levers.")
    if lo > 1.0:
        return (head + " -> a real but MODERATE gap (interval above 1x, not above "
                f"{LARGE_GAP}x). Some of the error is lens-specific fitting; a learning curve "
                "over the number of training lenses would say how much more data buys.")
    return (head + " -> NO DETECTABLE gap. The model is about as good on lenses it trained on "
            "as on new ones, so the remaining error is not memorisation: it comes from what a "
            "single photograph can tell, or from the model's capacity/features -- more training "
            "lenses are unlikely to help much.")


# --------------------------------------------------------------------------- #
# the experiment
# --------------------------------------------------------------------------- #
def sample_train_lenses(train: Sequence[str], k: int, seed: int = 0) -> List[str]:
    return sorted(random.Random(seed).sample(list(train), min(int(k), len(train))))


def _per_lens_array(per_lens: Dict[str, Dict[str, float]], names: Sequence[str], key: str) -> np.ndarray:
    return np.array([per_lens[n][key] for n in names], dtype=np.float64)


def lens_set_summary(
    cfg: Config,
    ckpt: str | Path,
    names: Sequence[str],
    n_boot: int = 10000,
    seed: int = 0,
    limit: int = 0,
    out_path: Optional[str | Path] = None,
) -> Dict[str, object]:
    """One row of the gap table for an arbitrary list of lenses.

    ``remaining`` normalises by the ceiling and the mean baseline of *those same
    lenses*, so it can be set beside a number measured on the same lenses by a model
    trained on different data -- the way a result on the grown v3 library is read
    against the v2 result on its 50 original test lenses.
    """
    from .evaluate import evaluate_split
    from .pipeline import build_basis, build_context

    ctx = build_context(cfg, verbose=False)
    basis = build_basis(ctx, verbose=False, on_mismatch="error")
    res = evaluate_split(cfg, ckpt, split="test", lenses=list(names), limit=limit, out_path=out_path)
    ref = reference_metrics(ctx, basis, names, cfg)
    kept = [n for n in names if n in res["per_lens"]]
    net = _per_lens_array(res["per_lens"], kept, KEY)
    mean = _per_lens_array(ref["mean"], kept, KEY)
    ceil = _per_lens_array(ref["ceiling"], kept, KEY)
    out = summarise_split(net, mean, ceil, n_boot=n_boot, seed=seed)
    out.pop("_remaining_boot")
    out["recall@1"] = res.get("retrieval", {}).get("recall@1")
    for k in EXTRA_KEYS:
        out[k] = float(_per_lens_array(res["per_lens"], kept, k).mean())
    out["lenses"] = kept
    out["per_lens"] = {n: res["per_lens"][n] for n in kept}      # for a paired comparison against another run
    return out


def generalisation_gap(
    cfg: Config,
    ckpt: str | Path,
    n_lenses: int = 0,
    seed: int = 0,
    limit: int = 0,
    n_boot: int = 10000,
    out_path: Optional[str | Path] = None,
    verbose: bool = True,
) -> Dict[str, object]:
    """Evaluate ``ckpt`` on a train-lens sample, on val and on test, then compare."""
    from .evaluate import evaluate_split
    from .pipeline import build_basis, build_context

    ctx = build_context(cfg, verbose=False)
    basis = build_basis(ctx, verbose=False, on_mismatch="error")
    test, val = ctx.lenses("test"), ctx.lenses("val")
    train = sample_train_lenses(ctx.lenses("train"), n_lenses or len(test), seed)
    sets = {"train": train, "val": val, "test": test}

    per: Dict[str, Dict[str, object]] = {}
    for split, names in sets.items():
        if verbose:
            print(f"\n[gap] evaluating {split}: {len(names)} lenses ...", flush=True)
        res = evaluate_split(cfg, ckpt, split=split, lenses=names, limit=limit)
        ref = reference_metrics(ctx, basis, names, cfg)
        per[split] = {"names": list(names), "eval": res, "ref": ref}

    summary, arrays = {}, {}
    for split, d in per.items():
        names = d["names"]
        names = [n for n in names if n in d["eval"]["per_lens"]]
        net = _per_lens_array(d["eval"]["per_lens"], names, KEY)
        mean = _per_lens_array(d["ref"]["mean"], names, KEY)
        ceil = _per_lens_array(d["ref"]["ceiling"], names, KEY)
        arrays[split] = (net, mean, ceil)
        s = summarise_split(net, mean, ceil, n_boot=n_boot, seed=seed)
        s.pop("_remaining_boot")
        s["recall@1"] = d["eval"].get("retrieval", {}).get("recall@1")
        for k in EXTRA_KEYS:
            s[k] = float(_per_lens_array(d["eval"]["per_lens"], names, k).mean())
        summary[split] = s

    cmp = compare_splits(summary["train"], summary["test"], arrays["train"], arrays["test"], n_boot=n_boot)
    result = {
        "checkpoint": str(ckpt),
        "n_train_lenses_sampled": len(train),
        "train_lens_sample_seed": seed,
        "images_per_lens_limit": limit,
        "metric": KEY,
        "summary": summary,
        "comparison": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cmp.items()},
        "verdict": verdict(cmp),
        "train_lenses": train,
    }
    if out_path:
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(result, indent=2), encoding="utf-8")
        if verbose:
            print(f"[gap] -> {target}")
    return result


def format_report(result: Dict[str, object]) -> str:
    s = result["summary"]
    lines = [
        f"Generalisation gap -- {result['metric']} (cyc/px), lens-weighted, "
        f"{result['n_train_lenses_sampled']} sampled train lenses",
        "",
        f"{'split':<7}{'lenses':>7}{'ceiling':>10}{'mean':>10}{'model':>10}{'model/mean':>12}"
        f"{'remaining':>11}  {'95% interval':<16}{'centre':>9}{'corner':>9}{'R@1':>7}",
    ]
    for split in ("train", "val", "test"):
        d = s[split]
        lo, hi = d["remaining_ci"]
        r1 = d.get("recall@1")
        lines.append(
            f"{split:<7}{d['n_lenses']:>7}{d['ceiling']:>10.5f}{d['mean_baseline']:>10.5f}{d['net']:>10.5f}"
            f"{d['ratio_to_mean']:>12.3f}{d['remaining']:>11.3f}  [{lo:5.3f}, {hi:5.3f}]  "
            f"{d['center_mtf50_mae']:>9.5f}{d['corner_mtf50_mae']:>9.5f}"
            f"{(f'{r1:.3f}' if r1 is not None else '   -'):>7}"
        )
    lines += [
        "",
        "remaining = (model - ceiling) / (mean - ceiling): the share of the reducible error not yet removed.",
        "'train' lenses were seen in training (and so were all their images); val chose the checkpoint; "
        "test was never used.",
        "",
        result["verdict"],
    ]
    return "\n".join(lines)


__all__ = [
    "generalisation_gap", "format_report", "summarise_split", "compare_splits",
    "verdict", "reference_metrics", "sample_train_lenses", "lens_set_summary",
]
