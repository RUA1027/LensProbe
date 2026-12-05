"""Capacity diagnostic: can the estimator fit the lenses it was trained on?

The decisive question when a regression underperforms is whether the model
*cannot express* the mapping or merely *cannot generalise* to new lenses.  This
script trains on the training lenses and reports the error on both the training
lenses and held-out lenses at every checkpoint, next to the basis round-trip
ceiling.

Reading it:

* train error stalls far above the ceiling -> optimisation / architecture problem
* train error approaches the ceiling, held-out error does not -> too few lenses,
  which is a data-scale statement rather than a model defect

Usage:
    python scripts/diagnose_capacity.py --config data/synthetic/synthetic.yaml --iters 2500
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lensprobe.config import load_config  # noqa: E402
from lensprobe.engine import count_parameters, infinite, lr_at, pick_device, seed_everything, set_lr  # noqa: E402
from lensprobe.losses import ProbeLoss  # noqa: E402
from lensprobe.models import LensProbeNet  # noqa: E402
from lensprobe.pipeline import (  # noqa: E402
    basis_ceiling,
    build_basis,
    build_context,
    lens_id_map,
    probe_loader,
)
from lensprobe.train_probe import evaluate_probe  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--iters", type=int, default=2500)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--eval-images", type=int, default=64)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    seed_everything(cfg.train.seed)
    device = pick_device(cfg.train.device)
    ctx = build_context(cfg, verbose=False)
    basis = build_basis(ctx, verbose=False)
    ceiling = basis_ceiling(ctx, basis, "train", limit=256)   # a sample: the train split is large

    ids = lens_id_map(ctx)
    train_loader = probe_loader(ctx, "train", iterations=args.iters + 8, lens_ids=ids)
    # training=False is essential: a *training* loader on the train split never
    # ends (paired sampling), so evaluating on it would hang forever.
    seen_loader = probe_loader(ctx, "train", batch_size=cfg.train.batch_size,
                               limit=args.eval_images, lens_ids=ids, shuffle=False,
                               training=False)
    unseen_loader = probe_loader(ctx, "test", batch_size=cfg.train.batch_size,
                                 limit=args.eval_images, lens_ids=ids)

    model = LensProbeNet(cfg, basis).to(device)
    criterion = ProbeLoss(cfg, basis).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.optim.lr,
                                  weight_decay=cfg.optim.weight_decay)
    print(f"params={count_parameters(model) / 1e6:.2f}M  device={device}  "
          f"basis ceiling mtf50_mae={ceiling['mtf50_mae']:.5f}")
    print(f"{'step':>6} {'train_loss':>11} {'seen_mtf50':>11} {'unseen_mtf50':>13} {'seen_rho':>9}")

    stream = infinite(train_loader)
    history = []
    running, n_run = 0.0, 0
    for step in range(args.iters):
        set_lr(optimizer, lr_at(step, cfg.optim.lr, args.iters, cfg.optim.warmup_iters, cfg.optim.min_lr))
        batch = next(stream)
        out = model(batch["patches"].to(device), batch["coords"].to(device))
        loss, _ = criterion(out, batch["table"].to(device), batch["lens_id"].to(device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.optim.grad_clip)
        optimizer.step()
        running += float(loss.detach())
        n_run += 1

        if (step + 1) % args.eval_every == 0 or step == 0:
            seen = evaluate_probe(model, seen_loader, device, cfg.data.n_sfr_out)
            unseen = evaluate_probe(model, unseen_loader, device, cfg.data.n_sfr_out)
            row = {
                "step": step + 1,
                "train_loss": running / max(n_run, 1),
                "seen_mtf50_mae": seen["mtf50_mae"],
                "unseen_mtf50_mae": unseen["mtf50_mae"],
                "seen_field_rho": seen["field_rho"],
                "unseen_field_rho": unseen["field_rho"],
            }
            history.append(row)
            print(f"{row['step']:>6} {row['train_loss']:>11.4f} {row['seen_mtf50_mae']:>11.5f} "
                  f"{row['unseen_mtf50_mae']:>13.5f} {row['seen_field_rho']:>9.4f}", flush=True)
            running, n_run = 0.0, 0

    verdict = "unknown"
    if history:
        last = history[-1]
        if last["seen_mtf50_mae"] < 3 * ceiling["mtf50_mae"]:
            verdict = "capacity OK -- fits training lenses near the basis ceiling"
        elif last["seen_mtf50_mae"] < 0.5 * history[0]["seen_mtf50_mae"]:
            verdict = "learning but not saturated -- train longer or raise capacity"
        else:
            verdict = "NOT learning -- optimisation or architecture problem"
    print(f"\nverdict: {verdict}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(
            json.dumps({"ceiling": ceiling, "history": history, "verdict": verdict}, indent=2),
            encoding="utf-8",
        )
        print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
