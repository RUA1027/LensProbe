"""Held-out evaluation: the numbers that go in the table.

Produces, for a chosen split:

* the headline metrology metrics (``metrics.py``);
* a *per-field* breakdown -- MTF50 error from centre to corner -- because a
  single average hides the fact that all the difficulty lives in the corner;
* a per-lens CSV so outliers can be inspected instead of averaged away;
* blind lens identification against a gallery of held-out lenses;
* the basis round-trip ceiling, so every number can be read against the best
  a basis-constrained estimator could possibly achieve.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch

from .calibration import RatioAccumulator
from .config import Config, load_config
from .engine import amp_context, pick_device
from .metrics import MetricAccumulator, RetrievalAccumulator, mtf50, table_metrics
from .models import build_model
from .pipeline import basis_ceiling, build_basis, build_context, gallery, probe_loader


def load_probe_checkpoint(ckpt: str | Path, cfg: Optional[Config] = None, device=None):
    """Rebuild the estimator from a checkpoint, using its stored config if needed."""
    device = device or pick_device("auto")
    payload = torch.load(ckpt, map_location=device, weights_only=False)
    if cfg is None:
        cfg = load_config(None)
        for section, value in payload["config"].items():
            if hasattr(cfg, section):
                current = getattr(cfg, section)
                for key, item in value.items():
                    if hasattr(current, key):
                        setattr(current, key, item)
    return payload, cfg


#: Config entries that decide WHICH lenses/images a result is about, or what the
#: network is.  Paths, worker counts and the like are deliberately absent: they
#: differ between the training and the testing machine and change nothing.
_DRIFT_SECTIONS = {
    "data": (
        "max_train_lenses", "train_images_per_lens", "eval_images_per_lens", "images_per_lens",
        "split_seed", "train_ratio", "val_ratio", "test_ratio", "sfr_layout",
        "n_field", "n_angle", "n_feat", "n_sfr", "n_fwhm", "img_h", "img_w",
    ),
    "basis": ("rank_feat", "rank_table", "fit_lenses", "monotone_sfr", "clamp_sfr",
              "augment_orders", "random_basis", "trainable"),
    "model": None,       # every field
    "features": None,
    "patch": ("size", "n_strata", "min_gradient_quantile", "oversample"),
}


def config_drift(cfg: Config, stored: Dict[str, object]) -> List[str]:
    """How ``cfg`` differs from the config a checkpoint was trained with.

    Only the entries that change what is being evaluated count (see
    ``_DRIFT_SECTIONS``).  The Colab test notebook is a separate session from the
    training one and its overrides are typed twice; a forgotten
    ``data.max_train_lenses=800`` there would evaluate the model against a basis and
    a "training set" it never had, and nothing would look wrong.  An entry absent
    from an old checkpoint is read as that field's default.
    """
    import dataclasses

    now = cfg.to_dict()
    defaults = Config().to_dict()
    norm = lambda v: json.loads(json.dumps(v))        # tuple -> list, like the stored copy
    out: List[str] = []
    for section, keys in _DRIFT_SECTIONS.items():
        mine = now.get(section, {})
        theirs = (stored or {}).get(section, {})
        for key in (keys if keys is not None else sorted(mine)):
            was = theirs.get(key, defaults.get(section, {}).get(key))
            if norm(mine.get(key)) != norm(was):
                out.append(f"{section}.{key}: trained with {norm(was)!r}, now {norm(mine.get(key))!r}")
    return out


@torch.no_grad()
def evaluate_split(
    cfg: Config,
    ckpt: str | Path,
    split: str = "test",
    model_kind: str = "lensprobe",
    limit: int = 0,
    out_path: Optional[str | Path] = None,
    gallery_split: Optional[str] = None,
    sigma_scale: float = 1.0,
    mtf50_samples: int = 32,
    lenses: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    """Evaluate ``ckpt`` on ``split`` (or on an explicit ``lenses`` list).

    With ``lenses`` the blind-ID gallery is those same lenses unless
    ``gallery_split`` says otherwise, so recall is comparable across subsets of the
    same size.

    ``sigma_scale`` multiplies the predicted uncertainty before coverage is
    computed (see :mod:`lensprobe.calibration`); the saved ``uncertainty``
    block always holds the distribution of |error| / *unscaled* sigma, so a
    calibration can be fitted from any evaluation regardless of what scale it
    was run with.  ``mtf50_samples`` is the Monte-Carlo draw count behind sigma:
    the sample standard deviation of 8 draws is itself ~26 % noisy, which blurs
    both coverage and the error/sigma rank correlation.
    """
    device = pick_device(cfg.train.device)
    ctx = build_context(cfg, verbose=True)
    # "error": the checkpoint's coefficients only mean something in the basis it was
    # trained with; evaluating against a refitted one would produce numbers.
    basis = build_basis(ctx, verbose=False, on_mismatch="error")
    # 天花板只依赖基底和 GT 表，在 model.to(device) 之前算，避免共享
    # 的 basis 被搬到 GPU 后和 CPU 表打架。
    ceiling = basis_ceiling(ctx, basis, split, names=lenses)

    model = build_model(cfg, basis, model_kind).to(device)
    if ckpt:
        payload = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(payload["model"])
    model.eval()

    # training=False even for split="train": an evaluation must terminate, and a
    # training loader draws lens-paired batches endlessly.
    loader = probe_loader(
        ctx, split, batch_size=max(1, cfg.train.batch_size), limit=limit, training=False,
        lenses=lenses,
    )
    if lenses is not None and gallery_split is None:
        gal_split = "custom"
        gal_names = list(lenses)
        gal_tables = torch.stack([ctx.lenslib.load(n) for n in gal_names])
    else:
        gal_split = gallery_split or split
        gal_tables, gal_names = gallery(ctx, gal_split)
    gal_tables = gal_tables.to(device)

    acc = MetricAccumulator()
    per_lens: Dict[str, MetricAccumulator] = {}
    field_err_sum = None
    field_count = 0
    # Blind identification is scored from running statistics, NOT from the predicted
    # tables: keeping 4,800 of them (and concatenating and standardising them) needed
    # ~10 GB and killed a 12.7 GB Colab kernel at the very end of the evaluation.
    retrieval = RetrievalAccumulator(gal_tables, gal_names)
    n_sfr = cfg.data.n_sfr_out
    asym_orders = tuple(cfg.loss.asymmetry_orders)
    ratios = RatioAccumulator()

    # Sigma is a Monte-Carlo estimate; seed it so the same checkpoint on the same
    # split gives the same coverage, and put the global RNG state back afterwards.
    cuda_ids = [device.index or 0] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=cuda_ids):
        torch.manual_seed(int(cfg.train.seed))
        for batch in loader:
            patches = batch["patches"].to(device, non_blocking=True)
            coords = batch["coords"].to(device, non_blocking=True)
            table = batch["table"].to(device, non_blocking=True)
            with amp_context(device, cfg.train.amp, cfg.train.amp_dtype):
                out = model(patches, coords)
            pred = out["table"].float()
            sigma_raw = (
                model.mtf50_sigma(
                    out["coefs"].float(), out["logvar"].float(), n_samples=mtf50_samples
                )
                if ("logvar" in out and hasattr(model, "mtf50_sigma"))
                else None
            )
            sigma = None if sigma_raw is None else sigma_raw * float(sigma_scale)
            acc.update(
                table_metrics(pred, table, n_sfr, sigma, asym_orders),
                weight=pred.shape[0],
            )

            # per-entry MTF50 error [B, F, A]; the per-field profile averages azimuth
            e_entry = (mtf50(pred[..., :n_sfr]) - mtf50(table[..., :n_sfr])).abs()
            if sigma_raw is not None:
                ratios.update(e_entry / sigma_raw.clamp_min(1e-8))
            m_p = mtf50(pred[..., :n_sfr]).mean(dim=-1)  # [B, F]
            m_g = mtf50(table[..., :n_sfr]).mean(dim=-1)
            err = (m_p - m_g).abs().sum(dim=0)
            field_err_sum = err if field_err_sum is None else field_err_sum + err
            field_count += pred.shape[0]

            for i, lens in enumerate(batch["lens"]):
                per_lens.setdefault(lens, MetricAccumulator()).update(
                    table_metrics(pred[i : i + 1], table[i : i + 1], n_sfr, asym_orders=asym_orders)
                )
            retrieval.update(pred, batch["lens"])

    results: Dict[str, object] = {
        "split": split,
        "n_images": field_count,
        "n_lenses": len(per_lens),
        "checkpoint": str(ckpt),
        "model": model_kind,
        # What the model was trained on, so runs can be lined up on a learning curve
        # from their result files alone.
        "n_train_lenses": len(ctx.lenses("train")),
        "n_train_lenses_available": len((ctx.split_full or ctx.split)["train"]),
        "eval_images_per_lens": int(cfg.data.eval_images_per_lens),
        "metrics": acc.mean(),
    }
    if field_err_sum is not None:
        results["field_profile_mae"] = (field_err_sum / max(field_count, 1)).cpu().tolist()
    if len(retrieval):
        results["retrieval"] = retrieval.compute()
        results["retrieval"]["gallery_size"] = len(gal_names)
        results["retrieval"]["gallery_split"] = gal_split
    results["basis_ceiling"] = ceiling
    unc = ratios.summary()
    if unc:
        unc["sigma_scale_applied"] = float(sigma_scale)
        unc["mtf50_samples"] = int(mtf50_samples)
        results["uncertainty"] = unc
    results["per_lens"] = {name: a.mean() for name, a in per_lens.items()}

    if out_path:
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(results, indent=2), encoding="utf-8")
        csv_path = target.with_suffix(".per_lens.csv")
        rows = results["per_lens"]
        if rows:
            fields = ["lens"] + sorted(next(iter(rows.values())).keys())
            with csv_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                for name, values in sorted(rows.items()):
                    writer.writerow({"lens": name, **values})
        print(f"[lensprobe] evaluation -> {target}")
    return results


def print_summary(results: Dict[str, object]) -> None:
    metrics = results["metrics"]
    ceiling = results.get("basis_ceiling") or {}
    print(f"\n=== {results['model']} on {results['split']} "
          f"({results['n_images']} images, {results['n_lenses']} lenses) ===")
    order = [
        ("mtf50_mae", "MTF50 MAE (cyc/px)"),
        ("mtf50_rel", "MTF50 rel. error"),
        ("center_mtf50_mae", "  centre field"),
        ("corner_mtf50_mae", "  corner field"),
        ("field_rho", "field-profile Spearman"),
        ("asym_mae", "azimuthal asymmetry MAE"),
        ("sfr_mae", "SFR MAE"),
        # the three trailing table dims are an opaque chromatic descriptor on the
        # released data, not a width in pixels (docs/DATA.md); the key keeps its
        # historical name so saved reports stay readable.
        ("fwhm_mae_px", "chromatic descr. MAE"),
        ("coverage_1sigma", "coverage @1 sigma"),
        ("unc_rho", "uncertainty-error rho"),
    ]
    for key, label in order:
        if key in metrics:
            suffix = f"   (basis ceiling {ceiling[key]:.5f})" if key in ceiling else ""
            print(f"  {label:<28s} {metrics[key]: .5f}{suffix}")
    if "retrieval" in results:
        r = results["retrieval"]
        print(
            f"  blind lens ID (gallery {r['gallery_size']}):"
            f" R@1={r.get('recall@1', float('nan')):.3f}"
            f" R@5={r.get('recall@5', float('nan')):.3f}"
            f" median rank={r.get('median_rank', float('nan')):.0f}"
        )


__all__ = ["evaluate_split", "print_summary", "load_probe_checkpoint"]
