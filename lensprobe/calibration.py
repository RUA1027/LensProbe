"""Post-hoc calibration of the predicted MTF50 uncertainty.

The estimator reports a per-entry sigma in cycles/pixel.  A trustworthy sigma
means "the error falls inside +/- 1 sigma 68.3 % of the time"; on the first full
run it fell inside 34.9 % -- the confidence was too tight by a factor of ~2.3.

That kind of failure is mostly a *scale* error, and a scale error can be fixed
without retraining: find the single factor ``T`` such that ``T * sigma`` covers
68.3 % of the errors on a split the model was not tuned on, then apply it.

What this module deliberately does **not** claim: rescaling repairs *coverage*,
not *discrimination*.  If sigma does not rank which estimates are worse (the
``unc_rho`` metric), multiplying it by a constant changes nothing about that.
Both numbers are reported side by side for that reason.

The fit works from the distribution of ``|error| / sigma`` over every
(field, azimuth) entry.  That distribution is all that is needed, it is tiny
(a quantile grid), and storing it in the evaluation JSON means a calibration can
be fitted -- or audited -- later, offline, from the saved reports alone.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

#: P(|Z| < 1) and P(|Z| < 2) for a standard normal.
NOMINAL_1SIGMA = 0.6826894921370859
NOMINAL_2SIGMA = 0.9544997361036416

#: |error|/sigma is clipped here before being stored; it only matters for the
#: handful of entries whose sigma is numerically zero.
_RATIO_CAP = 1.0e4

GROUP_NAMES = ("centre", "mid", "corner")


class RatioAccumulator:
    """Collects ``|error| / sigma`` over batches, overall and by field third."""

    def __init__(self, groups: int = len(GROUP_NAMES)) -> None:
        self.groups = int(groups)
        self._all: List[np.ndarray] = []
        self._by_group: List[List[np.ndarray]] = [[] for _ in range(self.groups)]

    @torch.no_grad()
    def update(self, ratio: torch.Tensor) -> None:
        """``ratio`` is ``[B, F, A]``: absolute MTF50 error over (unscaled) sigma."""
        r = ratio.detach().float().clamp(max=_RATIO_CAP).cpu()
        self._all.append(r.flatten().numpy())
        edges = np.linspace(0, r.shape[1], self.groups + 1).round().astype(int)
        for g in range(self.groups):
            self._by_group[g].append(r[:, edges[g] : edges[g + 1]].flatten().numpy())

    def summary(self, n_quantiles: int = 1001) -> Dict[str, object]:
        if not self._all:
            return {}
        out = _quantile_block(np.concatenate(self._all), n_quantiles)
        out["groups"] = {
            GROUP_NAMES[g] if g < len(GROUP_NAMES) else f"g{g}": _quantile_block(
                np.concatenate(parts), n_quantiles
            )
            for g, parts in enumerate(self._by_group)
            if parts
        }
        return out


def _quantile_block(values: np.ndarray, n_quantiles: int) -> Dict[str, object]:
    p = np.linspace(0.0, 1.0, int(n_quantiles))
    q = np.quantile(values, p)
    return {"n": int(values.size), "quantiles": [round(float(v), 6) for v in q]}


# --------------------------------------------------------------------------- #
# fitting / applying
# --------------------------------------------------------------------------- #
def _grid(block: Dict[str, object]):
    q = np.asarray(block["quantiles"], dtype=np.float64)
    return np.linspace(0.0, 1.0, q.size), q


def fit_scale(block: Dict[str, object], level: float = NOMINAL_1SIGMA) -> float:
    """The factor ``T`` for which ``T * sigma`` covers ``level`` of the errors."""
    if not block or not block.get("quantiles"):
        raise ValueError(
            "no uncertainty distribution to calibrate from -- was this model evaluated "
            "with a heteroscedastic head (does it output a sigma)?"
        )
    p, q = _grid(block)
    return float(np.interp(level, p, q))


def coverage(block: Dict[str, object], scale: float = 1.0, k: float = 1.0) -> float:
    """Fraction of errors inside ``k * scale * sigma``."""
    p, q = _grid(block)
    return float(np.interp(k * scale, q, p, left=0.0, right=1.0))


def coverage_table(block: Dict[str, object], scale: float = 1.0) -> Dict[str, object]:
    """Coverage at 1 and 2 sigma overall and per field third, for a given scale."""
    out: Dict[str, object] = {
        "coverage_1sigma": coverage(block, scale, 1.0),
        "coverage_2sigma": coverage(block, scale, 2.0),
    }
    out["groups"] = {
        name: {
            "coverage_1sigma": coverage(sub, scale, 1.0),
            "coverage_2sigma": coverage(sub, scale, 2.0),
        }
        for name, sub in (block.get("groups") or {}).items()
    }
    return out


def interval_table(block: Dict[str, object], half_width: float) -> Dict[str, object]:
    """Coverage of the band ``half_width * sigma`` (overall and per field third)."""
    return {
        "coverage": coverage(block, half_width, 1.0),
        "groups": {
            name: {"coverage": coverage(sub, half_width, 1.0)}
            for name, sub in (block.get("groups") or {}).items()
        },
    }


def calibrate(
    fit_block: Dict[str, object],
    apply_block: Optional[Dict[str, object]] = None,
    level: float = NOMINAL_1SIGMA,
) -> Dict[str, object]:
    """Fit ``T`` on ``fit_block`` (validation) and report it on ``apply_block`` (test).

    Coverage at 1 sigma on the fit split equals ``level`` by construction, so it
    says nothing.  Coverage at **2 sigma** on the fit split, and **both** on the
    held-out split, are the honest checks: they test whether one scalar is
    enough, i.e. whether the error/sigma *shape* is right and whether the factor
    transfers to lenses it was not fitted on.

    **Two scales, because one cannot serve both levels when the tails are heavy.**
    ``sigma_scale`` (``T``) makes ``T * sigma`` a 68.3 % half-width.  A Gaussian
    would then make ``2 * T * sigma`` a 95.4 % half-width; real errors with fatter
    tails fall short of that.  ``interval_scales`` therefore also fits the 95.4 %
    half-width *directly* (``"95.4"``, in multiples of the raw sigma) and reports
    ``k95`` -- the same thing in calibrated-sigma units.  ``k95 == 2`` means
    Gaussian tails; the excess over 2 measures how heavy they are.  The 95 %
    scale is a separate fit with its own held-out check, not an extrapolation.
    """
    scale = fit_scale(fit_block, level)
    scale95 = fit_scale(fit_block, NOMINAL_2SIGMA)
    report: Dict[str, object] = {
        "sigma_scale": scale,
        "level": level,
        "nominal": {"coverage_1sigma": NOMINAL_1SIGMA, "coverage_2sigma": NOMINAL_2SIGMA},
        "interval_scales": {"68.3": scale, "95.4": scale95, "k95": scale95 / max(scale, 1e-12)},
        "fit_split": {
            "before": coverage_table(fit_block, 1.0),
            "after": coverage_table(fit_block, scale),
            "interval95": interval_table(fit_block, scale95),
        },
    }
    if apply_block:
        report["apply_split"] = {
            "before": coverage_table(apply_block, 1.0),
            "after": coverage_table(apply_block, scale),
            "interval95": interval_table(apply_block, scale95),
        }
    return report


def assess(
    report: Dict[str, object], tol_1sigma: float = 0.05, tol_2sigma: float = 0.03,
    tol_group: float = 0.15,
) -> List[str]:
    """Reasons *not* to trust the fitted scale; empty means it checks out.

    A scalar can only fix a uniform scale error.  Three independent ways it
    fails, each of which this reports rather than leaving to a human to notice:

    * it does not transfer -- held-out 1-sigma coverage is far from nominal
      (few validation lenses, or a held-out split that is simply harder);
    * the error/sigma *shape* is wrong -- 2-sigma coverage misses although
      1-sigma was fitted (heavy tails);
    * the error depends on field position -- centre and corner thirds disagree,
      so no single factor suits both.
    """
    nominal = report["nominal"]
    problems: List[str] = []
    for name in ("apply_split", "fit_split"):
        if name not in report:
            continue
        after = report[name]["after"]
        label = "held-out" if name == "apply_split" else "fit"
        if name == "apply_split":
            d1 = after["coverage_1sigma"] - nominal["coverage_1sigma"]
            if abs(d1) > tol_1sigma:
                problems.append(
                    f"does not transfer: {label} 1-sigma coverage {after['coverage_1sigma']:.3f} "
                    f"vs nominal {nominal['coverage_1sigma']:.3f}"
                )
        d2 = after["coverage_2sigma"] - nominal["coverage_2sigma"]
        if abs(d2) > tol_2sigma:
            k95 = (report.get("interval_scales") or {}).get("k95")
            hint = (
                f" -- tails differ from Gaussian: a 95% band needs +/-{k95:.2f} calibrated sigma, "
                "not +/-2 (use interval_scales['95.4'])"
                if k95 is not None else ""
            )
            problems.append(
                f"wrong error shape: {label} 2-sigma coverage {after['coverage_2sigma']:.3f} "
                f"vs nominal {nominal['coverage_2sigma']:.3f}{hint}"
            )
        if name == "apply_split" and "interval95" in report[name]:
            c95 = report[name]["interval95"]["coverage"]
            if abs(c95 - nominal["coverage_2sigma"]) > tol_2sigma:
                problems.append(
                    f"the separately fitted 95% scale does not transfer: held-out coverage "
                    f"{c95:.3f} vs nominal {nominal['coverage_2sigma']:.3f}"
                )
    last = report.get("apply_split") or report["fit_split"]
    groups = last["after"].get("groups") or {}
    if len(groups) >= 2:
        cov = {g: v["coverage_1sigma"] for g, v in groups.items()}
        spread = max(cov.values()) - min(cov.values())
        if spread > tol_group:
            problems.append(
                "position-dependent error: 1-sigma coverage by field third is "
                + ", ".join(f"{g} {c:.2f}" for g, c in cov.items())
                + " -- one global factor cannot fit all of them"
            )
    return problems


def save_calibration(path: str | Path, report: Dict[str, object], **meta: object) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({**meta, **report}, indent=2), encoding="utf-8")
    return target


def load_scale(path: str | Path, default: float = 1.0) -> float:
    """``sigma_scale`` from a saved calibration file, or ``default`` if absent."""
    target = Path(path)
    if not target.is_file():
        return default
    return float(json.loads(target.read_text(encoding="utf-8")).get("sigma_scale", default))


def load_scales(path: str | Path):
    """``(68.3 % scale, 95.4 % scale or None)`` from a saved calibration file.

    Files written before the 95 % scale existed yield ``(sigma_scale, None)``.
    """
    target = Path(path)
    if not target.is_file():
        return 1.0, None
    data = json.loads(target.read_text(encoding="utf-8"))
    s68 = float(data.get("sigma_scale", 1.0))
    s95 = (data.get("interval_scales") or {}).get("95.4")
    return s68, (None if s95 is None else float(s95))


__all__ = [
    "NOMINAL_1SIGMA",
    "NOMINAL_2SIGMA",
    "RatioAccumulator",
    "fit_scale",
    "coverage",
    "coverage_table",
    "interval_table",
    "calibrate",
    "assess",
    "save_calibration",
    "load_scale",
    "load_scales",
]
