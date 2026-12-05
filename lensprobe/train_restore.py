"""The utility experiment: does the estimated MTF field actually help?

Trains one small restoration network under one of three conditioning arms
(``none`` / ``pred`` / ``oracle``) and reports PSNR / SSIM on held-out lenses.
The arms differ *only* in what the FiLM layers receive, so the gap between them
measures the information content of the conditioning signal and nothing else.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch

from .basis import TableBasis
from .config import Config
from .polar import expand_compressed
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
from .losses import CharbonnierLoss
from .metrics import MetricAccumulator, psnr, ssim
from .models import LensProbeNet
from .pipeline import build_basis, build_context, restore_loader
from .restorer import build_restorer


def _load_probe(cfg: Config, basis: TableBasis, device: torch.device) -> LensProbeNet:
    """Load and freeze the estimator used by the ``pred`` arm."""
    if not cfg.restore.probe_ckpt:
        raise ValueError("restore.condition='pred' requires restore.probe_ckpt")
    payload = torch.load(cfg.restore.probe_ckpt, map_location=device, weights_only=False)
    model = LensProbeNet(cfg, basis).to(device)
    model.load_state_dict(payload["model"])
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    print(f"[lensprobe] frozen estimator loaded from {cfg.restore.probe_ckpt}")
    return model


def _condition(
    cfg: Config,
    batch: Dict[str, object],
    device: torch.device,
    probe: Optional[LensProbeNet],
    basis: TableBasis,
    model,
) -> Optional[torch.Tensor]:
    """Compressed, pixel-aligned conditioning map for one batch.

    The descriptor is standardised, compressed in *table* space (64 x 48) by the
    restorer's 1x1 stem, and only then expanded to the crop.  Identical to
    expanding first and compressing after, but it never materialises a
    67-channel map per crop.
    """
    mode = cfg.restore.condition
    if mode == "none":
        return None
    if mode == "oracle":
        table = batch["table"].to(device, non_blocking=True)
    elif mode == "pred":
        with torch.no_grad():
            table = probe(
                batch["patches"].to(device, non_blocking=True),
                batch["coords"].to(device, non_blocking=True),
            )["table"].float()
    else:
        raise ValueError(f"unknown restore.condition {mode!r}")

    compressed = model.compress_table(basis.standardise(table))
    return expand_compressed(
        compressed,
        batch["top"],
        batch["left"],
        int(batch["crop"][0]),
        int(batch["img_h"][0]),
        int(batch["img_w"][0]),
    )


_LPIPS_CACHE: Dict[str, object] = {}


def _lpips(device: torch.device):
    """LPIPS if the optional package is installed, otherwise ``None``.

    Perceptual distance is the metric the CAC literature reports alongside PSNR,
    but it pulls a pretrained network, so it stays optional and the run simply
    omits the column when it is unavailable.
    """
    if "model" not in _LPIPS_CACHE:
        try:
            import lpips as lpips_pkg

            _LPIPS_CACHE["model"] = lpips_pkg.LPIPS(net="alex").to(device).eval()
        except Exception:  # noqa: BLE001 - optional dependency, any failure means "off"
            _LPIPS_CACHE["model"] = None
    return _LPIPS_CACHE["model"]


@torch.no_grad()
def evaluate_restore(
    model, loader, device, cfg: Config, probe, basis: TableBasis, max_batches: int = 0
) -> Dict[str, float]:
    model.eval()
    acc = MetricAccumulator()
    perceptual = _lpips(device)
    for i, batch in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        lq = batch["lq"].to(device, non_blocking=True)
        gt = batch["gt"].to(device, non_blocking=True)
        cond = _condition(cfg, batch, device, probe, basis, model)
        with amp_context(device, cfg.train.amp, cfg.train.amp_dtype):
            pred = model(lq, cond, cond_is_compressed=True)
        pred = pred.float().clamp(0, 1)
        values = {
            "psnr": psnr(pred, gt).mean().item(),
            "ssim": ssim(pred, gt).mean().item(),
            "psnr_input": psnr(lq, gt).mean().item(),
        }
        if perceptual is not None:
            values["lpips"] = float(perceptual(pred * 2 - 1, gt * 2 - 1).mean())
        acc.update(values, weight=lq.shape[0])
    model.train()
    return acc.mean()


def train_restore(cfg: Config, resume: str = "") -> Dict[str, float]:
    seed_everything(cfg.train.seed)
    device = pick_device(cfg.train.device)
    ctx = build_context(cfg)
    basis = build_basis(ctx, on_mismatch="error")
    basis = basis.to(device)

    probe = _load_probe(cfg, basis, device) if cfg.restore.condition == "pred" else None
    model = build_restorer(cfg).to(device)
    run = RunDir.create(cfg, suffix=f"restore_{cfg.restore.condition}")
    logger = Logger(run, cfg.experiment.tensorboard)
    print(
        f"[lensprobe] restorer arm={cfg.restore.condition} "
        f"params={count_parameters(model) / 1e6:.2f}M device={device}"
    )

    train_loader = restore_loader(ctx, "train")
    val_loader = restore_loader(ctx, "val", limit=cfg.restore.eval_images)

    criterion = CharbonnierLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.restore.lr,
        betas=tuple(cfg.optim.betas),
        weight_decay=cfg.restore.weight_decay,
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=needs_grad_scaler(device, cfg.train.amp, cfg.train.amp_dtype)
    )

    start_step = 0
    if resume:
        payload = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(payload["model"])
        if "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        start_step = int(payload.get("step", 0))
    logger.begin(start_step)

    stream = infinite(train_loader)
    running = MetricAccumulator()
    best = -float("inf")
    total = int(cfg.restore.iterations)

    for step in range(start_step, total):
        set_lr(
            optimizer,
            lr_at(step, cfg.restore.lr, total, cfg.restore.warmup_iters, cfg.restore.min_lr),
        )
        batch = next(stream)
        lq = batch["lq"].to(device, non_blocking=True)
        gt = batch["gt"].to(device, non_blocking=True)
        cond = _condition(cfg, batch, device, probe, basis, model)

        optimizer.zero_grad(set_to_none=True)
        with amp_context(device, cfg.train.amp, cfg.train.amp_dtype):
            pred = model(lq, cond, cond_is_compressed=True)
            loss = criterion(pred, gt)
        scaler.scale(loss).backward()
        if cfg.restore.grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.restore.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        running.update({"loss/charbonnier": float(loss.detach())})

        if (step + 1) % cfg.restore.log_interval == 0:
            values = running.mean()
            values["lr"] = optimizer.param_groups[0]["lr"]
            logger.console(step + 1, total, values)
            logger.scalars(values, step + 1)
            running = MetricAccumulator()

        if (step + 1) % cfg.restore.eval_interval == 0 or (step + 1) == total:
            metrics = evaluate_restore(model, val_loader, device, cfg, probe, basis)
            logger.scalars({f"val/{k}": v for k, v in metrics.items()}, step + 1)
            run.log_metrics({"step": step + 1, "split": "val", "arm": cfg.restore.condition, **metrics})
            print(
                f"  [val @ {step + 1}] psnr={metrics['psnr']:.3f} ssim={metrics['ssim']:.4f} "
                f"(input {metrics['psnr_input']:.3f})",
                flush=True,
            )
            if metrics["psnr"] > best:
                best = metrics["psnr"]
                save_checkpoint(run.checkpoints / "best.pt", model, optimizer, step + 1, cfg, {"metrics": metrics})

        if (step + 1) % cfg.restore.save_interval == 0:
            save_checkpoint(run.checkpoints / "latest.pt", model, optimizer, step + 1, cfg)

    save_checkpoint(run.checkpoints / "latest.pt", model, optimizer, total, cfg)
    logger.close()
    print(f"[lensprobe] arm={cfg.restore.condition} best val PSNR = {best:.3f} dB")
    return {"best_psnr": best, "arm": cfg.restore.condition}


__all__ = ["train_restore", "evaluate_restore"]
