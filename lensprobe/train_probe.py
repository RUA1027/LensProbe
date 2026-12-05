"""Training loop for the MTF-field estimator."""

from __future__ import annotations

import time

from typing import Dict, Optional, Sequence

import torch

from .basis import TableBasis
from .config import Config
from .engine import (
    Logger,
    RunDir,
    amp_context,
    count_parameters,
    infinite,
    lr_at,
    needs_grad_scaler,
    pick_device,
    save_checkpoint,
    seed_everything,
    set_lr,
)
from .losses import ProbeLoss
from .metrics import MetricAccumulator, RetrievalAccumulator, mtf50, table_metrics
from .models import RidgeBaseline, build_model
from .pipeline import (
    basis_ceiling,
    build_basis,
    build_context,
    gallery,
    lens_id_map,
    probe_loader,
)


# --------------------------------------------------------------------------- #
# evaluation
# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate_probe(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    n_sfr: int,
    gallery_tables: Optional[torch.Tensor] = None,
    gallery_names=None,
    amp: bool = False,
    amp_dtype: str = "bfloat16",
    max_batches: int = 0,
    asym_orders: Sequence[int] = (1, 2),
) -> Dict[str, float]:
    model.eval()
    acc = MetricAccumulator()
    # Running statistics instead of a list of predicted tables (see RetrievalAccumulator).
    retrieval = RetrievalAccumulator(gallery_tables, gallery_names) if gallery_tables is not None else None
    for i, batch in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        patches = batch["patches"].to(device, non_blocking=True)
        coords = batch["coords"].to(device, non_blocking=True)
        table = batch["table"].to(device, non_blocking=True)
        with amp_context(device, amp, amp_dtype):
            out = model(patches, coords)
        pred = out["table"].float()
        sigma = None
        if "logvar" in out and hasattr(model, "mtf50_sigma"):
            sigma = model.mtf50_sigma(out["coefs"].float(), out["logvar"].float())
        acc.update(
            table_metrics(pred, table, n_sfr, sigma, asym_orders), weight=pred.shape[0]
        )
        if retrieval is not None:
            retrieval.update(pred, batch["lens"])

    metrics = acc.mean()
    if retrieval is not None and len(retrieval):
        metrics.update(retrieval.compute())
    model.train()
    return metrics


# --------------------------------------------------------------------------- #
# ridge baseline (closed form, no SGD)
# --------------------------------------------------------------------------- #
#: ridge strengths tried, as a fraction of the sample count (alpha = lambda * n).
#: Wide on purpose: 3480 features against a few thousand images can sit
#: anywhere from badly over- to badly under-regularised.
RIDGE_LAMBDAS = (1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0)


@torch.no_grad()
def _ridge_features(model: RidgeBaseline, loader, device: torch.device, basis: TableBasis,
                    n_sfr: int, label: str):
    """Walk ``loader`` once; return (features, basis coefficients, true MTF50 maps)."""
    feats, coefs, maps = [], [], []
    seen = 0
    for i, batch in enumerate(loader):
        patches = batch["patches"].to(device)
        coords = batch["coords"].to(device)
        table = batch["table"].to(device)
        feats.append(model.features(patches, coords).cpu())
        coefs.append(basis.encode(table).cpu())
        maps.append(mtf50(table[..., :n_sfr]).cpu())
        seen += patches.shape[0]
        if (i + 1) % 100 == 0:
            print(f"  ridge {label}: {seen} images", flush=True)
    if not feats:
        raise RuntimeError(f"ridge baseline saw no {label} data")
    return torch.cat(feats), torch.cat(coefs), torch.cat(maps)


@torch.no_grad()
def fit_ridge(
    model: RidgeBaseline,
    fit_loader,
    val_loader,
    device: torch.device,
    basis: TableBasis,
    lambdas: Sequence[float] = RIDGE_LAMBDAS,
) -> Dict[str, float]:
    """Fit the classical baseline as well as it can be fitted, then say how.

    The baseline is the yardstick for "does the network earn its keep", so a
    weak one flatters the result.  Two things used to weaken it: it saw ~10 % of
    the training images, and its single penalty was a fixed guess.  Now it sees
    whatever ``fit_loader`` provides, the features are standardised, and the
    penalty is chosen on the validation split -- the same split that selects the
    network's ``best.pt`` -- so both contenders are tuned on equal footing.
    """
    n_sfr = model.cfg.data.n_sfr_out
    x, y, _ = _ridge_features(model, fit_loader, device, basis, n_sfr, "fit")
    vx, _, vmap = _ridge_features(model, val_loader, device, basis, n_sfr, "val")

    alphas = [float(lam) * x.shape[0] for lam in lambdas]
    weights = model.fit_path(x, y, alphas)

    scores = []
    vx_dev = vx.to(device)
    for w in weights:
        model.weight.copy_(w)
        coefs = model.coefs_from_features(vx_dev)
        err, count = 0.0, 0
        for lo in range(0, coefs.shape[0], 64):
            pred = mtf50(basis.decode(coefs[lo : lo + 64])[..., :n_sfr]).cpu()
            err += (pred - vmap[lo : lo + 64]).abs().sum().item()
            count += pred.numel()
        scores.append(err / max(count, 1))

    pick = min(range(len(scores)), key=scores.__getitem__)
    model.weight.copy_(weights[pick])
    model.fitted = True

    print(f"[lensprobe] ridge baseline: {x.shape[0]} fit images, {x.shape[1]} features, "
          f"{vx.shape[0]} val images")
    for lam, score in zip(lambdas, scores):
        mark = "  <- chosen" if lam == lambdas[pick] else ""
        print(f"    lambda={lam:<8g} val mtf50_mae={score:.5f}{mark}")
    return {
        "lambda": float(lambdas[pick]),
        "alpha": float(alphas[pick]),
        "n_fit": int(x.shape[0]),
        "n_features": int(x.shape[1]),
        "val_mtf50_mae": float(scores[pick]),
        "path": {f"{lam:g}": float(s) for lam, s in zip(lambdas, scores)},
    }


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #
def train_probe(cfg: Config, model_kind: str = "lensprobe", resume: str = "") -> Dict[str, float]:
    if cfg.train.ema_decay:
        # Accepting it and doing nothing is worse than refusing: a run labelled "with
        # EMA" would be silently identical to one without.
        raise NotImplementedError(
            f"train.ema_decay={cfg.train.ema_decay} but weight averaging is not implemented; "
            "leave it at 0"
        )
    seed_everything(cfg.train.seed)
    device = pick_device(cfg.train.device)
    ctx = build_context(cfg)
    # A resumed run must continue in the basis its weights were trained in: the
    # network outputs coefficients, which mean nothing in another basis.  A fresh
    # run, by contrast, is allowed to (re)fit the basis for its own training lenses.
    basis = build_basis(ctx, on_mismatch="error" if resume else "refit")
    n_img = len(ctx.index.restrict(ctx.lenses("train")).cap_per_lens(
        cfg.data.train_images_per_lens, seed=cfg.data.split_seed))
    print(
        f"[lensprobe] training set: {len(ctx.lenses('train'))} lenses, {n_img} images "
        f"({n_img / max(len(ctx.lenses('train')), 1):.1f}/lens); batches draw a lens first, "
        f"then {2 if cfg.loss.contrastive > 0 else 1} photograph(s) of it"
    )

    ceiling = basis_ceiling(ctx, basis, "test")
    if ceiling:
        print(
            f"[lensprobe] basis ceiling on held-out lenses: "
            f"mtf50_mae={ceiling['mtf50_mae']:.5f} cyc/px, sfr_mae={ceiling['sfr_mae']:.5f}"
        )

    ids = lens_id_map(ctx)
    train_loader = probe_loader(ctx, "train", iterations=cfg.train.iterations, lens_ids=ids)
    val_loader = probe_loader(
        ctx, "val", batch_size=max(1, cfg.train.batch_size), limit=cfg.train.eval_images, lens_ids=ids
    )
    # The gallery must be the split being evaluated: val images come from val
    # lenses, so a train-split gallery can never contain the right answer and
    # recall@k would be nan at every step.
    gallery_tables, gallery_names = gallery(ctx, "val", limit=2048)
    # Kept on CPU: the predictions are accumulated on CPU across batches and
    # retrieval runs there, so moving the gallery to the training device would
    # only cost a round trip (and used to cause a device-mismatch crash).

    model = build_model(cfg, basis, model_kind).to(device)
    run = RunDir.create(cfg, suffix=model_kind if model_kind != "lensprobe" else "")
    logger = Logger(run, cfg.experiment.tensorboard)
    print(f"[lensprobe] model={model_kind} params={count_parameters(model) / 1e6:.2f}M device={device}")

    # -- non-gradient baselines take the closed-form path ------------------
    if isinstance(model, RidgeBaseline):
        # A finite, deterministic walk over the training lenses -- not the
        # endless lens-paired stream the network trains on.
        ridge_loader = probe_loader(
            ctx,
            "train",
            batch_size=max(cfg.train.batch_size, 16),
            limit=cfg.train.ridge_images,
            training=False,
        )
        info = fit_ridge(model, ridge_loader, val_loader, device, basis)
        metrics = evaluate_probe(
            model,
            val_loader,
            device,
            cfg.data.n_sfr_out,
            gallery_tables,
            gallery_names,
            asym_orders=tuple(cfg.loss.asymmetry_orders),
        )
        save_checkpoint(
            run.checkpoints / "best.pt", model, None, 0, cfg, {"metrics": metrics, "ridge": info}
        )
        run.log_metrics({"step": 0, "split": "val", **metrics, **{f"ridge_{k}": v for k, v in info.items()}})
        _print_metrics("val", metrics)
        logger.close()
        return metrics
    if not any(p.requires_grad for p in model.parameters()):
        metrics = evaluate_probe(
            model,
            val_loader,
            device,
            cfg.data.n_sfr_out,
            gallery_tables,
            gallery_names,
            asym_orders=tuple(cfg.loss.asymmetry_orders),
        )
        save_checkpoint(run.checkpoints / "best.pt", model, None, 0, cfg, {"metrics": metrics})
        run.log_metrics({"step": 0, "split": "val", **metrics})
        _print_metrics("val", metrics)
        logger.close()
        return metrics

    criterion = ProbeLoss(cfg, basis).to(device)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.optim.lr,
        betas=tuple(cfg.optim.betas),
        weight_decay=cfg.optim.weight_decay,
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=needs_grad_scaler(device, cfg.train.amp, cfg.train.amp_dtype)
    )

    start_step = 0
    best = float("inf")
    if resume:
        payload = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(payload["model"])
        if "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        start_step = int(payload.get("step", 0))
        print(f"[lensprobe] resumed from {resume} at step {start_step}")
        # Carry the best score across the interruption.  Without this the first
        # evaluation after every resume overwrites best.pt unconditionally, so a
        # run interrupted three times keeps the third segment's best rather than
        # the best overall -- which is exactly the wrong behaviour on a runtime
        # that gets killed on a timer.
        best_path = run.checkpoints / "best.pt"
        if best_path.is_file():
            try:
                stored = torch.load(best_path, map_location="cpu", weights_only=False)
                previous = stored.get("extra", {}).get("metrics", {}).get("mtf50_mae")
                if previous is not None:
                    best = float(previous)
                    print(f"[lensprobe] carried over best mtf50_mae = {best:.5f}")
            except Exception as exc:  # noqa: BLE001 - a stale best must not stop training
                print(f"[lensprobe] could not read {best_path} ({exc}); best starts fresh")

    logger.begin(start_step)
    stream = infinite(train_loader)
    last_save = time.time()
    running = MetricAccumulator()
    accum = max(1, int(cfg.optim.accumulation))

    for step in range(start_step, cfg.train.iterations):
        set_lr(
            optimizer,
            lr_at(step, cfg.optim.lr, cfg.train.iterations, cfg.optim.warmup_iters, cfg.optim.min_lr),
        )
        optimizer.zero_grad(set_to_none=True)
        for _ in range(accum):
            batch = next(stream)
            patches = batch["patches"].to(device, non_blocking=True)
            coords = batch["coords"].to(device, non_blocking=True)
            table = batch["table"].to(device, non_blocking=True)
            lens_id = batch["lens_id"].to(device, non_blocking=True)
            with amp_context(device, cfg.train.amp, cfg.train.amp_dtype):
                out = model(patches, coords)
                loss, logs = criterion(out, table, lens_id)
            scaler.scale(loss / accum).backward()
            running.update(logs, weight=1.0)

        if cfg.optim.grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.optim.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        if (step + 1) % cfg.train.log_interval == 0:
            values = running.mean()
            values["lr"] = optimizer.param_groups[0]["lr"]
            rate = logger.console(step + 1, cfg.train.iterations, values)
            logger.scalars(values, step + 1)
            # Persist the training curve next to the validation one.  Reading
            # train-vs-val from the same file is how a memorising run shows
            # itself (train keeps falling while val is flat); TensorBoard alone
            # is not on Drive for a Colab user.  ``t``/``it_s`` let the budget
            # cell measure steady-state throughput without the startup cost.
            run.log_metrics(
                {"step": step + 1, "split": "train", "t": time.time(), "it_s": rate, **values}
            )
            running = MetricAccumulator()

        if (step + 1) % cfg.train.eval_interval == 0 or (step + 1) == cfg.train.iterations:
            metrics = evaluate_probe(
                model,
                val_loader,
                device,
                cfg.data.n_sfr_out,
                gallery_tables,
                gallery_names,
                amp=cfg.train.amp,
                amp_dtype=cfg.train.amp_dtype,
                asym_orders=tuple(cfg.loss.asymmetry_orders),
            )
            logger.scalars({f"val/{k}": v for k, v in metrics.items()}, step + 1)
            run.log_metrics({"step": step + 1, "split": "val", **metrics})
            _print_metrics("val", metrics, step + 1)
            if metrics.get("mtf50_mae", float("inf")) < best:
                best = metrics["mtf50_mae"]
                save_checkpoint(
                    run.checkpoints / "best.pt", model, optimizer, step + 1, cfg,
                    {"metrics": metrics, "basis_ceiling": ceiling},
                )

        due_by_step = (step + 1) % cfg.train.save_interval == 0
        due_by_time = (
            cfg.train.save_minutes > 0
            and (time.time() - last_save) >= cfg.train.save_minutes * 60.0
        )
        if due_by_step or due_by_time:
            save_checkpoint(run.checkpoints / "latest.pt", model, optimizer, step + 1, cfg)
            last_save = time.time()
            if due_by_time and not due_by_step:
                print(f"  [checkpoint] latest.pt @ step {step + 1} (wall-clock interval)", flush=True)

    save_checkpoint(run.checkpoints / "latest.pt", model, optimizer, cfg.train.iterations, cfg)
    logger.close()
    print(f"[lensprobe] done. best val mtf50_mae = {best:.5f} cyc/px -> {run.checkpoints / 'best.pt'}")
    return {"best_mtf50_mae": best}


def _print_metrics(split: str, metrics: Dict[str, float], step: int = 0) -> None:
    keys = [
        "mtf50_mae",
        "field_rho",
        "corner_mtf50_mae",
        "asym_mae",
        "sfr_mae",
        "fwhm_mae_px",
        "recall@1",
        "coverage_1sigma",
    ]
    body = "  ".join(f"{k}={metrics[k]:.4f}" for k in keys if k in metrics)
    print(f"  [{split} @ {step}] {body}", flush=True)


__all__ = ["train_probe", "evaluate_probe", "fit_ridge"]
