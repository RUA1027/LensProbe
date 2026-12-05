"""Shared training machinery.

Deliberately small: device/AMP selection, a warmup+cosine schedule, checkpoint
save/load, a run directory and a logger.  Both trainers are plain loops that use
these; there is no stage machine, no callback registry, and no framework to
learn before you can read the training code.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import torch
import torch.nn as nn

from .config import Config


# --------------------------------------------------------------------------- #
# device / precision
# --------------------------------------------------------------------------- #
def pick_device(preference: str = "auto") -> torch.device:
    if preference and preference != "auto":
        return torch.device(preference)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def amp_context(device: torch.device, enabled: bool, dtype: str = "bfloat16"):
    """Autocast context that silently no-ops on CPU-only machines."""
    if not enabled or device.type != "cuda":
        return torch.autocast(device_type="cpu", enabled=False)
    torch_dtype = torch.bfloat16 if dtype == "bfloat16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=torch_dtype)


def needs_grad_scaler(device: torch.device, enabled: bool, dtype: str) -> bool:
    return bool(enabled and device.type == "cuda" and dtype != "bfloat16")


# --------------------------------------------------------------------------- #
# schedule
# --------------------------------------------------------------------------- #
def lr_at(step: int, base_lr: float, total: int, warmup: int, min_lr: float) -> float:
    """Linear warmup then cosine decay -- the schedule used throughout."""
    if warmup > 0 and step < warmup:
        return base_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    progress = min(max(progress, 0.0), 1.0)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def set_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr


# --------------------------------------------------------------------------- #
# run directory & logging
# --------------------------------------------------------------------------- #
@dataclass
class RunDir:
    root: Path
    checkpoints: Path
    metrics_path: Path

    @classmethod
    def create(cls, cfg: Config, suffix: str = "") -> "RunDir":
        name = cfg.experiment.name + (f"_{suffix}" if suffix else "")
        root = Path(cfg.experiment.out_dir) / name
        checkpoints = root / "checkpoints"
        checkpoints.mkdir(parents=True, exist_ok=True)
        cfg.save(root / "config.yaml")
        return cls(root=root, checkpoints=checkpoints, metrics_path=root / "metrics.jsonl")

    def log_metrics(self, payload: Dict[str, Any]) -> None:
        with self.metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload) + "\n")


class Logger:
    """Console logging plus optional TensorBoard, with a moving-average window."""

    def __init__(self, run: RunDir, enable_tb: bool = True) -> None:
        self.run = run
        self.writer = None
        if enable_tb:
            try:
                from torch.utils.tensorboard import SummaryWriter

                self.writer = SummaryWriter(str(run.root / "tensorboard"))
            except Exception as exc:  # pragma: no cover - optional dependency
                print(f"[lensprobe] tensorboard disabled ({exc})")
        self.start = time.time()
        self.start_step = 0

    def begin(self, start_step: int) -> None:
        """Mark where *this* segment of the run starts.

        A resumed run begins at step N > 0.  Dividing the absolute step by the
        wall-clock of the new segment would report an it/s (and an ETA) that is
        wrong by orders of magnitude right after every resume -- the one moment
        the user is watching the log to see whether the run recovered.
        """
        self.start_step = int(start_step)
        self.start = time.time()

    def scalars(self, values: Dict[str, float], step: int) -> None:
        if self.writer is not None:
            for key, value in values.items():
                self.writer.add_scalar(key, value, step)

    def console(
        self, step: int, total: int, values: Dict[str, float], prefix: str = ""
    ) -> float:
        """Print one progress line; ``step`` is the number of steps completed.

        Returns the throughput (steps/s since :meth:`begin`).
        """
        elapsed = time.time() - self.start
        done = max(step - self.start_step, 1)
        rate = done / max(elapsed, 1e-6)
        eta = max(total - step, 0) / max(rate, 1e-9)
        body = "  ".join(f"{k.split('/')[-1]}={v:.4f}" for k, v in values.items())
        print(
            f"{prefix}[{step:>7d}/{total}] {body}  {rate:5.2f} it/s  eta {eta / 60:6.1f} min",
            flush=True,
        )
        return rate

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()


# --------------------------------------------------------------------------- #
# checkpoints
# --------------------------------------------------------------------------- #
def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    step: int,
    cfg: Config,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "step": int(step),
        "config": cfg.to_dict(),
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if extra:
        payload["extra"] = extra
    torch.save(payload, target)


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> Dict[str, Any]:
    return torch.load(path, map_location=map_location, weights_only=False)


def infinite(loader: Iterable):
    """Cycle a DataLoader forever (training is measured in steps, not epochs)."""
    while True:
        for batch in loader:
            yield batch


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def seed_everything(seed: int) -> None:
    import random as _random

    import numpy as _np

    _random.seed(seed)
    _np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


__all__ = [
    "pick_device",
    "amp_context",
    "needs_grad_scaler",
    "lr_at",
    "set_lr",
    "RunDir",
    "Logger",
    "save_checkpoint",
    "load_checkpoint",
    "infinite",
    "count_parameters",
    "seed_everything",
]
