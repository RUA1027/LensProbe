"""Assembly: config -> resolved paths, lens library, split, basis, dataloaders.

Every entry point (train, eval, report, verify) starts from :func:`build_context`
so there is exactly one place where the dataset is opened and exactly one place
where the split is enforced.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch
from torch.utils.data import DataLoader

from .basis import BasisArrays, TableBasis, augment_with_harmonics, fit_basis, randomise
from .config import Config
from .data import (
    LensPairSampler,
    ProbeDataset,
    RestorationDataset,
    probe_collate,
    restore_collate,
)
from .lenslib import (
    DatasetPaths,
    LensLib,
    MixLibIndex,
    get_or_build_index,
    get_or_make_split,
    names_digest,
    resolve_paths,
    train_priority,
)


class StaleBasis(ValueError):
    """The basis file was fitted on different training lenses than the ones in use."""


@dataclass
class Context:
    cfg: Config
    paths: DatasetPaths
    lenslib: LensLib
    index: MixLibIndex
    #: the EFFECTIVE split: ``train`` already reflects ``data.max_train_lenses``.
    split: Dict[str, List[str]]
    #: the split as stored on disk (all training lenses), for reporting.
    split_full: Optional[Dict[str, List[str]]] = None

    @property
    def table_shape(self):
        """Shape of the *canonical* table -- after folding the two-sided SFR axis."""
        return self.cfg.data.table_shape_out

    def lenses(self, name: str) -> List[str]:
        if name not in self.split:
            raise KeyError(f"unknown split {name!r}")
        return list(self.split[name])

    @property
    def legacy(self) -> Dict[str, List[str]]:
        """Train/val/test lenses of the subset this one grew from ({} if none).

        The held-out ones are what lets a result on a larger library be read
        against an earlier result on the very same lenses.
        """
        return dict((self.split_full or self.split).get("legacy") or {})


def effective_train_lenses(split: Dict[str, object], cfg: Config) -> List[str]:
    """The training lenses after ``data.max_train_lenses``, in a stable order."""
    full = sorted(split["train"])
    n = int(cfg.data.max_train_lenses)
    if n <= 0 or n >= len(full):
        return full
    order = split.get("train_priority") or train_priority(split, seed=cfg.data.split_seed)
    return sorted(list(order)[:n])


def build_context(cfg: Config, verbose: bool = True) -> Context:
    paths = resolve_paths(cfg)
    missing = paths.missing()
    if missing:
        raise FileNotFoundError(
            "dataset is incomplete -- could not locate: "
            + ", ".join(missing)
            + f"\nresolved so far:\n{paths.describe()}\n"
            f"(searched under data.root={cfg.data.root!r}; "
            "run `python -m lensprobe.cli verify` for a full diagnosis)"
        )
    lenslib = LensLib(
        paths.psf_sfr,
        (cfg.data.n_field, cfg.data.n_angle, cfg.data.n_feat),
        cache_size=cfg.data.table_cache,
        n_sfr=cfg.data.n_sfr,
        layout=cfg.data.sfr_layout,
    )
    index = get_or_build_index(cfg, paths, lenslib, verbose=verbose)
    split_full = get_or_make_split(cfg, index.lenses, verbose=verbose, lenslib=lenslib)
    train = effective_train_lenses(split_full, cfg)
    split = {**split_full, "train": train}
    if verbose:
        print(
            f"[lensprobe] {len(lenslib)} lenses in library, {len(index)} paired images, "
            f"split train/val/test = "
            f"{len(split['train'])}/{len(split['val'])}/{len(split['test'])} lenses"
        )
        if len(train) < len(split_full["train"]):
            print(
                f"[lensprobe] data.max_train_lenses={cfg.data.max_train_lenses}: training on "
                f"{len(train)} of {len(split_full['train'])} training lenses "
                "(nested prefix of a fixed order); the basis is fitted on these only"
            )
    return Context(
        cfg=cfg, paths=paths, lenslib=lenslib, index=index, split=split, split_full=split_full
    )


# --------------------------------------------------------------------------- #
# basis
# --------------------------------------------------------------------------- #
def basis_fit_lenses(ctx: Context) -> List[str]:
    """The lenses the basis is (or must have been) fitted on."""
    names = ctx.lenses("train")
    if ctx.cfg.basis.fit_lenses > 0:
        names = names[: ctx.cfg.basis.fit_lenses]
    return names


def build_basis(
    ctx: Context,
    force: bool = False,
    verbose: bool = True,
    on_mismatch: str = "refit",
) -> TableBasis:
    """Fit (or load) the low-rank lens basis from the *training* lenses only.

    A basis file records which lenses it was fitted on.  If the lenses now in use
    differ (a larger library, a different ``data.max_train_lenses``), reusing it
    would mean either leaking lenses the run is not supposed to have seen or
    quietly fitting on fewer than the run uses -- and either way the result no
    longer measures what its configuration says.  ``on_mismatch`` decides what to
    do: ``"refit"`` (training: overwrite with a basis for the right lenses),
    ``"error"`` (evaluation, resume: the checkpoint's coefficients are only
    meaningful in the basis it was trained with, so refusing is the only safe
    answer) or ``"warn"``.  A file written before signatures existed is accepted
    with a note, since it cannot be checked.
    """
    if on_mismatch not in ("refit", "error", "warn"):
        raise ValueError(f"on_mismatch must be refit/error/warn, got {on_mismatch!r}")
    cfg = ctx.cfg
    path = Path(cfg.basis.path)
    names = basis_fit_lenses(ctx)
    signature = names_digest(names)
    refit = bool(force) or not path.is_file()
    if not refit:
        arrays = BasisArrays.load(path)
        if tuple(arrays.shape) != ctx.table_shape:
            raise ValueError(
                f"basis at {path} was fitted for shape {tuple(arrays.shape)} but the data "
                f"is {ctx.table_shape}; delete it or point basis.path elsewhere"
            )
        if not arrays.lens_signature:
            if verbose:
                print(
                    f"[lensprobe] note: {path} predates lens signatures, so it cannot be checked "
                    f"against the {len(names)} lenses now in use"
                )
        elif arrays.lens_signature != signature:
            message = (
                f"basis at {path} was fitted on {arrays.n_lenses} lenses ({arrays.lens_signature}) "
                f"but this run's training lenses are {len(names)} ({signature}) -- a different "
                "library, data.max_train_lenses or data.split_file"
            )
            if on_mismatch == "error":
                raise StaleBasis(message + ". Point basis.path at the file this run was trained with.")
            if on_mismatch == "refit":
                if verbose:
                    print(f"[lensprobe] {message}; refitting")
                refit = True
            elif verbose:
                print(f"[lensprobe] WARNING: {message}")
    if refit:
        if verbose:
            print(f"[lensprobe] fitting table basis on {len(names)} training lenses...")
        tables = [ctx.lenslib.load(n) for n in names]
        arrays = fit_basis(tables, cfg.basis.rank_feat, cfg.basis.rank_table, verbose=verbose)
        arrays.lens_signature = signature
        arrays.save(path)
        if verbose:
            print(f"[lensprobe] basis -> {path}")
    if cfg.basis.augment_orders:
        arrays = augment_with_harmonics(arrays, tuple(cfg.basis.augment_orders), verbose=verbose)
    if cfg.basis.random_basis:
        arrays = randomise(arrays)
        if verbose:
            print("[lensprobe] ABLATION: using a random orthonormal basis")
    basis = TableBasis(arrays, cfg.basis)
    basis.set_semantics(cfg.data.n_sfr_out)
    return basis


def basis_ceiling(
    ctx: Context,
    basis: TableBasis,
    split: str = "test",
    limit: int = 0,
    names: Optional[Sequence[str]] = None,
) -> Dict[str, float]:
    """Round-trip error of held-out tables: the floor no basis model can beat.

    ``names`` overrides the split with an explicit lens list.  ``limit`` > 0 keeps
    only the first ``limit`` lenses; the default keeps all of them.  It used to
    default to 256, which is harmless when the split has fewer lenses than that
    and wrong when it has more: the lenses are sorted by name, so the first 256 of
    300 leave out the tail of the alphabet -- i.e. whole lens families -- and the
    ceiling then belongs to different lenses than the model error it is compared
    with, which is exactly the comparison ``remaining`` is built from.
    """
    from .metrics import table_metrics

    names = list(names) if names is not None else ctx.lenses(split)
    if limit > 0:
        names = names[:limit]
    if not names:
        return {}
    tables = torch.stack([ctx.lenslib.load(n) for n in names])
    # LensProbeNet / 基线把 basis 注册成 submodule，model.to(cuda) 会带走
    # 缓冲区；从磁盘 load 的表仍在 CPU。不对齐就会在 standardise 里
    # `table - feat_mean` 跨设备报错。
    tables = tables.to(device=basis.feat_mean.device, dtype=basis.feat_mean.dtype)
    return table_metrics(
        basis.residual_table(tables),
        tables,
        ctx.cfg.data.n_sfr_out,
        asym_orders=tuple(ctx.cfg.loss.asymmetry_orders),
    )


# --------------------------------------------------------------------------- #
# loaders
# --------------------------------------------------------------------------- #
def probe_loader(
    ctx: Context,
    split: str,
    batch_size: Optional[int] = None,
    iterations: Optional[int] = None,
    shuffle: Optional[bool] = None,
    limit: int = 0,
    lens_ids: Optional[Dict[str, int]] = None,
    training: Optional[bool] = None,
    lenses: Optional[Sequence[str]] = None,
) -> DataLoader:
    """Build a loader for ``split``.

    ``training`` decides *behaviour*, not which lenses are used: a training
    loader draws lens-paired batches and never ends, an evaluation loader walks
    the split once in a fixed order.  It defaults to ``split == "train"``, but
    must be passed explicitly to evaluate *on* the training lenses -- otherwise
    the pair sampler's endless stream would make the evaluation never return.

    ``lenses`` replaces the split's lens list with an explicit one (a random sample
    of the training lenses, for the generalisation-gap check, say).
    """
    cfg = ctx.cfg
    train = (split == "train") if training is None else bool(training)
    names = list(lenses) if lenses is not None else ctx.lenses(split)
    # Per-lens image caps.  Training and evaluation have separate caps: training
    # draws lens-first, so its cap only controls how many photographs of a lens it
    # can see; evaluation, ridge fitting and the gap check are pooled means, where
    # a lens kept with 80 renders would otherwise count five times a lens kept with
    # 16.
    cap = cfg.data.train_images_per_lens if train else cfg.data.eval_images_per_lens
    index = ctx.index.restrict(names).cap_per_lens(cap, seed=cfg.data.split_seed)
    dataset = ProbeDataset(cfg, index, ctx.lenslib, names, split, lens_ids)
    if not train:
        dataset.train = False  # deterministic patch draws
        dataset.n_patches = cfg.patch.n_eval
    if limit > 0 and len(dataset) > limit:
        # Deterministic stride keeps the subset spread across lenses.
        stride = max(1, len(dataset) // limit)
        dataset = torch.utils.data.Subset(dataset, list(range(0, len(dataset), stride))[:limit])

    batch = int(batch_size or cfg.train.batch_size)
    kwargs = dict(
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
        collate_fn=probe_collate,
        persistent_workers=cfg.data.num_workers > 0,
    )
    if cfg.data.num_workers > 0:
        kwargs["prefetch_factor"] = cfg.data.prefetch_factor
    if train and shuffle is not False:
        # Lens-first sampling, always: pick a lens uniformly, then one of its
        # photographs.  An extraction rarely keeps the same number of renders for
        # every lens (the grown v3 subset has 16, 40 and 80), and shuffling over
        # images would then weight each lens by how many it happens to have.  With
        # the fingerprint loss on, two photographs per lens go in each batch (the
        # positive pair); with it off, one -- the *only* difference between the two
        # arms of that ablation is then the loss, not the sampling.
        base = dataset.dataset if isinstance(dataset, torch.utils.data.Subset) else dataset
        sampler = LensPairSampler(
            base,
            batch,
            group=2 if cfg.loss.contrastive > 0 else 1,
            iterations=iterations or 10**9,
            seed=cfg.train.seed,
        )
        return DataLoader(base, batch_sampler=sampler, **kwargs)
    return DataLoader(
        dataset,
        batch_size=batch,
        shuffle=train if shuffle is None else shuffle,
        drop_last=train,
        **kwargs,
    )


def restore_loader(
    ctx: Context, split: str, batch_size: Optional[int] = None, limit: int = 0
) -> DataLoader:
    cfg = ctx.cfg
    train = split == "train"
    dataset = RestorationDataset(cfg, ctx.index, ctx.lenslib, ctx.lenses(split), split)
    if limit > 0 and len(dataset) > limit:
        stride = max(1, len(dataset) // limit)
        dataset = torch.utils.data.Subset(dataset, list(range(0, len(dataset), stride))[:limit])
    kwargs = dict(
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
        collate_fn=restore_collate,
        persistent_workers=cfg.data.num_workers > 0,
    )
    if cfg.data.num_workers > 0:
        kwargs["prefetch_factor"] = cfg.data.prefetch_factor
    return DataLoader(
        dataset,
        batch_size=int(batch_size or cfg.restore.batch_size),
        shuffle=train,
        drop_last=train,
        **kwargs,
    )


def lens_id_map(ctx: Context) -> Dict[str, int]:
    return {name: i for i, name in enumerate(sorted(ctx.index.lenses))}


def gallery(ctx: Context, split: str = "train", limit: int = 0) -> tuple:
    """Reference tables used for the retrieval metric."""
    names = ctx.lenses(split)
    if limit > 0:
        names = names[:limit]
    return torch.stack([ctx.lenslib.load(n) for n in names]), names


__all__ = [
    "Context",
    "StaleBasis",
    "build_context",
    "effective_train_lenses",
    "build_basis",
    "basis_fit_lenses",
    "basis_ceiling",
    "probe_loader",
    "restore_loader",
    "lens_id_map",
    "gallery",
]
