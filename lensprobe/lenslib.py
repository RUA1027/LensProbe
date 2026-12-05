"""Dataset discovery, the lens-descriptor library, and lens-level splits.

Two objects live here:

``LensLib``
    Index over ``psf_sfr/*.pth`` -- the ground-truth aberration descriptor table
    of every lens, plus an LRU cache and standardisation statistics.

``MixLibIndex``
    Index over the paired MixLib renders, resolving every image to the lens that
    produced it via ``label/<stem>.txt``.

Both are tolerant about where the archives were unpacked: the released zips nest
their contents differently depending on the extraction tool, so directories are
located by *name* under the configured root rather than by a hard-coded path.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import warnings
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from .config import Config
from .constants import IMAGE_SUFFIXES
from .polar import fold_sfr


# --------------------------------------------------------------------------- #
# path discovery
# --------------------------------------------------------------------------- #
def find_dir(root: str | Path, name: str, max_depth: int = 8) -> Optional[Path]:
    """Breadth-first search for a directory called ``name`` under ``root``.

    Returns the shallowest match so that, when an archive was unpacked with its
    full absolute path preserved, the outer decoy directories are skipped.
    """
    root = Path(root)
    if not root.exists():
        return None
    if root.name == name and root.is_dir():
        return root
    frontier: List[Tuple[Path, int]] = [(root, 0)]
    while frontier:
        current, depth = frontier.pop(0)
        if depth > max_depth:
            continue
        try:
            children = sorted(p for p in current.iterdir() if p.is_dir())
        except (PermissionError, OSError):
            continue
        for child in children:
            if child.name == name:
                return child
        frontier.extend((child, depth + 1) for child in children)
    return None


@dataclass
class DatasetPaths:
    """Concrete directories resolved from the config, with a human-readable report."""

    psf_sfr: Optional[Path] = None
    psf: Optional[Path] = None
    ab: Optional[Path] = None
    gt: Optional[Path] = None
    label: Optional[Path] = None
    demotest_ab: Optional[Path] = None
    demotest_gt: Optional[Path] = None

    def missing(self) -> List[str]:
        """Directories without which nothing can run.

        ``label`` is **required**.  MixLib names renders ``<scene>-<render>``:
        measurement on the real archive shows a single prefix maps to ~48
        *different* lenses, and suffixes never repeat across prefixes.  Neither
        half of the filename identifies the lens, so ``label/<stem>.txt`` is the
        only link between an image and its optics.  Guessing from the filename
        produces a plausible-looking but meaningless pairing, which is worse than
        failing.

        ``gt`` is **not** required: the estimator never opens it (it reads the
        aberrated frame and the lens's descriptor table), and it is about two
        thirds of the image bytes.  Only the restoration experiment needs it, and
        that checks for itself.
        """
        return [name for name in ("psf_sfr", "ab", "label") if getattr(self, name) is None]

    @property
    def has_gt(self) -> bool:
        return self.gt is not None

    def describe(self) -> str:
        lines = []
        for name in ("psf_sfr", "psf", "ab", "gt", "label", "demotest_ab", "demotest_gt"):
            value = getattr(self, name)
            lines.append(f"  {name:<12} {value if value is not None else '<missing>'}")
        return "\n".join(lines)


def resolve_paths(cfg: Config) -> DatasetPaths:
    """Locate every directory the pipeline needs, tolerating extraction quirks."""
    root = Path(cfg.data.root)
    lens_root = root / cfg.data.lens_dir
    mix_root = root / cfg.data.mixlib_dir
    demo_root = root / cfg.data.demotest_dir

    # Fall back to the dataset root when the configured sub-path does not exist:
    # this makes `--set data.root=<wherever>` sufficient in the common case.
    lens_search = lens_root if lens_root.exists() else root
    mix_search = mix_root if mix_root.exists() else root

    paths = DatasetPaths(
        psf_sfr=find_dir(lens_search, "psf_sfr"),
        psf=find_dir(lens_search, "psf"),
    )
    if mix_root.exists():
        paths.ab = find_dir(mix_search, "ab")
        paths.gt = find_dir(mix_search, "gt")
        paths.label = find_dir(mix_search, "label")
    else:
        # Search the whole root but prefer the MixLib branch over the demo set.
        split_root = find_dir(root, "hybrid") or root
        paths.ab = find_dir(split_root, "ab")
        paths.gt = find_dir(split_root, "gt")
        paths.label = find_dir(split_root, "label")

    # An empty gt/ left behind by an extraction that skipped the renders is the
    # same thing as no gt/ at all.
    if paths.gt is not None and not any(
        p.suffix.lower() in IMAGE_SUFFIXES for p in paths.gt.iterdir()
    ):
        paths.gt = None

    if demo_root.exists():
        paths.demotest_ab = find_dir(demo_root, "ab")
        paths.demotest_gt = find_dir(demo_root, "gt")
    return paths


# --------------------------------------------------------------------------- #
# lens descriptor library
# --------------------------------------------------------------------------- #
class LensLib:
    """Read-only index over ``psf_sfr/<lens>.pth`` descriptor tables."""

    def __init__(
        self,
        psf_sfr_dir: str | Path,
        shape: Tuple[int, int, int],
        cache_size: int = 4096,
        strict_shape: bool = True,
        n_sfr: Optional[int] = None,
        layout: str = "one_sided",
    ) -> None:
        self.dir = Path(psf_sfr_dir)
        if not self.dir.is_dir():
            raise FileNotFoundError(f"psf_sfr directory not found: {self.dir}")
        self.shape = tuple(int(v) for v in shape)
        self.strict_shape = bool(strict_shape)
        self.n_sfr = int(n_sfr) if n_sfr is not None else 0
        self.layout = str(layout)
        self._paths: Dict[str, Path] = {}
        #: integer lens id -> stem, for releases that name images by id only
        self._by_id: Dict[int, str] = {}
        for path in sorted(self.dir.glob("*.pth")):
            self._paths[path.stem] = path
            found = re.findall(r"\d+", path.stem)
            if found:
                # `lens_00000123_psf_sfr` -> 123; the id is the first number.
                self._by_id.setdefault(int(found[0]), path.stem)
        if not self._paths:
            raise FileNotFoundError(f"no .pth descriptor tables under {self.dir}")
        self._cache: "OrderedDict[str, torch.Tensor]" = OrderedDict()
        self._cache_size = int(cache_size)

    # -- basics ------------------------------------------------------------
    @property
    def names(self) -> List[str]:
        return list(self._paths.keys())

    def __len__(self) -> int:
        return len(self._paths)

    def __contains__(self, name: str) -> bool:
        return self.normalise(name) in self._paths

    def normalise(self, name: str | int) -> str:
        """Resolve a lens reference to its canonical stem.

        Accepts ``foo``, ``foo.pth`` and ``/any/dir/foo.pth`` -- which covers the
        label files, whose contents are bare ``.pth`` filenames.  A bare integer
        is also accepted, for libraries that number their lenses; note that a
        MixLib image filename is *not* such an id (see ``DatasetPaths.missing``).
        """
        text = str(name).strip().replace("\\", "/").rsplit("/", 1)[-1]
        if text.isdigit():
            by_id = self._by_id.get(int(text))
            if by_id is not None:
                return by_id
        # Strip ONLY a real ".pth" extension.  `Path.stem` cannot be used here:
        # lens names carry dots inside them ("all_rms0.008_idx0"), and stem would
        # read ".008_idx0" as the extension and return "all_rms0" -- silently
        # collapsing many different lenses onto one key.
        if text.lower().endswith(".pth"):
            text = text[:-4]
        return text

    def path_of(self, name: str) -> Path:
        key = self.normalise(name)
        if key not in self._paths:
            raise KeyError(f"unknown lens {name!r} (normalised {key!r})")
        return self._paths[key]

    # -- loading -----------------------------------------------------------
    def load(self, name: str) -> torch.Tensor:
        key = self.normalise(name)
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached
        table = torch.load(self.path_of(key), map_location="cpu", weights_only=True)
        if not isinstance(table, torch.Tensor):
            raise TypeError(f"{self.path_of(key)} holds {type(table)!r}, expected a tensor")
        table = table.float()
        if tuple(table.shape) != self.shape:
            message = (
                f"{self.path_of(key)} has shape {tuple(table.shape)}, expected {self.shape}. "
                "Run `python -m lensprobe.cli verify` and set data.n_field/n_angle/n_feat."
            )
            if self.strict_shape:
                raise ValueError(message)
            # Permissive mode exists so `verify` and `probe` can *report* a shape
            # mismatch instead of dying on it.
            warnings.warn(message, RuntimeWarning, stacklevel=2)
        elif self.n_sfr:
            # Canonicalise the two-sided SFR axis once, here, so nothing
            # downstream has to know the on-disk convention.
            table = fold_sfr(table, self.n_sfr, self.layout)
        if self._cache_size > 0:
            self._cache[key] = table
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        return table

    def stack(self, names: Sequence[str], show_progress: bool = False) -> torch.Tensor:
        """Load many tables into one ``[N, F, A, C]`` tensor (used to fit the basis)."""
        out = torch.empty((len(names),) + self.shape, dtype=torch.float32)
        for i, name in enumerate(names):
            out[i] = self.load(name)
            if show_progress and (i + 1) % 200 == 0:
                print(f"    loaded {i + 1}/{len(names)} tables", flush=True)
        return out


# --------------------------------------------------------------------------- #
# paired-image index
# --------------------------------------------------------------------------- #
def read_label(path: Path) -> str:
    """First non-empty line of a MixLib label file: the lens that rendered it."""
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            text = line.strip()
            if text:
                return text
    raise ValueError(f"empty label file: {path}")


@dataclass
class ImageRecord:
    stem: str
    ab: str
    #: path of the sharp render, or "" when the dataset was extracted without gt/
    gt: str
    lens: str


class MixLibIndex:
    """Image -> lens mapping for the MixLib paired renders.

    Scanning ~130k label files takes a while, so the resolved index is cached as
    JSON next to the split file and reused until the source directories change.
    """

    def __init__(self, records: List[ImageRecord]) -> None:
        self.records = records
        self.by_lens: Dict[str, List[int]] = {}
        for i, record in enumerate(records):
            self.by_lens.setdefault(record.lens, []).append(i)

    # -- construction ------------------------------------------------------
    @classmethod
    def build(
        cls,
        ab_dir: Path,
        gt_dir: Optional[Path],
        label_dir: Optional[Path],
        lenslib: LensLib,
        limit_per_lens: int = 0,
        verbose: bool = True,
    ) -> "MixLibIndex":
        ab_files = sorted(
            p for p in Path(ab_dir).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES
        )
        if not ab_files:
            raise FileNotFoundError(f"no images under {ab_dir}")
        # gt is optional: the estimator never reads it.  An image whose sharp
        # partner is absent is kept (with gt=""), not dropped -- dropping it would
        # shrink the training set for a file nothing opens; the restoration
        # dataset, which does need the partner, filters for itself.
        gt_by_stem = (
            {p.stem: p for p in Path(gt_dir).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES}
            if gt_dir is not None
            else {}
        )
        records: List[ImageRecord] = []
        missing_gt = missing_label = unknown_lens = 0
        if label_dir is None or not Path(label_dir).is_dir():
            raise FileNotFoundError(
                "MixLib needs its label/ directory: the image filename encodes the "
                "scene and the render index, not the lens (one prefix spans ~48 "
                "different lenses), so the lens cannot be recovered without it."
            )
        for i, ab_path in enumerate(ab_files):
            stem = ab_path.stem
            gt_path = gt_by_stem.get(stem)
            if gt_dir is not None and gt_path is None:
                missing_gt += 1
            label_path = Path(label_dir) / f"{stem}.txt"
            if not label_path.is_file():
                missing_label += 1
                continue
            lens = lenslib.normalise(read_label(label_path))
            if lens not in lenslib:
                unknown_lens += 1
                continue
            records.append(ImageRecord(stem, str(ab_path), str(gt_path) if gt_path else "", lens))
            if verbose and (i + 1) % 20000 == 0:
                print(f"    indexed {i + 1}/{len(ab_files)} images", flush=True)

        if not records:
            raise RuntimeError(
                "no usable image/lens pairs were resolved -- the label files name "
                "lenses that are not present in psf_sfr/"
            )
        if verbose and (missing_gt or missing_label or unknown_lens):
            print(
                f"    skipped: missing label={missing_label}, unknown lens={unknown_lens}"
                + (f"; {missing_gt} images have no gt partner (kept)" if missing_gt else "")
            )
        index = cls(records)
        if limit_per_lens > 0:
            index = index.subsample(limit_per_lens, seed=0)
        return index

    def subsample(self, per_lens: int, seed: int = 0) -> "MixLibIndex":
        rng = random.Random(seed)
        keep: List[ImageRecord] = []
        for lens in sorted(self.by_lens):
            idxs = list(self.by_lens[lens])
            rng.shuffle(idxs)
            keep.extend(self.records[i] for i in sorted(idxs[:per_lens]))
        return MixLibIndex(keep)

    def cap_per_lens(self, k: int, seed: int = 0) -> "MixLibIndex":
        """At most ``k`` images of every lens; ``k <= 0`` keeps everything.

        Each lens draws from a stream private to ``(seed, lens)``.  Two properties
        follow, and both matter for experiments built on top of this:

        * a lens keeps the *same* images whatever other lenses are in the index
          (a shared stream would make the choice depend on the lens list), so the
          capped evaluation of a 50-lens subset sees the images the full
          evaluation saw;
        * the shuffled order does not depend on ``k``, so the images kept at ``k``
          are always a subset of those kept at ``k + 1``.
        """
        if k <= 0:
            return self
        keep: List[int] = []
        for lens in sorted(self.by_lens):
            idxs = sorted(self.by_lens[lens], key=lambda i: self.records[i].stem)
            if len(idxs) > k:
                random.Random(f"{seed}:{lens}").shuffle(idxs)
                idxs = idxs[:k]
            keep.extend(idxs)
        keep.sort()
        return MixLibIndex([self.records[i] for i in keep])

    def restrict(self, lenses: Iterable[str]) -> "MixLibIndex":
        wanted = set(lenses)
        return MixLibIndex([r for r in self.records if r.lens in wanted])

    # -- persistence -------------------------------------------------------
    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "records": [
                {"stem": r.stem, "ab": r.ab, "gt": r.gt, "lens": r.lens} for r in self.records
            ]
        }
        target.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "MixLibIndex":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls([ImageRecord(**r) for r in payload["records"]])

    def __len__(self) -> int:
        return len(self.records)

    @property
    def lenses(self) -> List[str]:
        return sorted(self.by_lens)


def names_digest(names: Iterable[str]) -> str:
    """Short, order-independent fingerprint of a set of names."""
    return hashlib.sha1("\n".join(sorted(set(names))).encode("utf-8")).hexdigest()[:16]


def get_or_build_index(
    cfg: Config,
    paths: DatasetPaths,
    lenslib: LensLib,
    cache_path: Optional[str | Path] = None,
    verbose: bool = True,
) -> MixLibIndex:
    """Load the cached image index, rebuilding it if absent or stale."""
    cache = Path(cache_path or Path(cfg.data.split_file).parent / "mixlib_index.json")
    signature_path = cache.with_suffix(".sig.json")
    ab_names = sorted(p.stem for p in Path(paths.ab).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    signature = {
        "ab": str(paths.ab),
        "gt": str(paths.gt),
        "label": str(paths.label),
        "layout": f"{cfg.data.sfr_layout}",
        "n_ab": len(ab_names),
        # The count alone cannot tell two different extractions of the same size
        # apart (same number of images, different lenses or different renders),
        # and a stale index silently pairs images with the wrong optics.  Hash the
        # names of the images and of the lens tables the index resolves against.
        "ab_names": names_digest(ab_names),
        "lens_names": names_digest(lenslib.names),
        "limit": int(cfg.data.images_per_lens),
    }
    if cache.is_file() and signature_path.is_file():
        try:
            if json.loads(signature_path.read_text(encoding="utf-8")) == signature:
                return MixLibIndex.load(cache)
        except (json.JSONDecodeError, OSError):
            pass
    if verbose:
        print(f"[lensprobe] building MixLib index ({signature['n_ab']} images)...", flush=True)
    index = MixLibIndex.build(
        Path(paths.ab),
        Path(paths.gt) if paths.gt else None,
        Path(paths.label) if paths.label else None,
        lenslib,
        limit_per_lens=cfg.data.images_per_lens,
        verbose=verbose,
    )
    index.save(cache)
    signature_path.write_text(json.dumps(signature), encoding="utf-8")
    return index


# --------------------------------------------------------------------------- #
# lens-level split
# --------------------------------------------------------------------------- #
def make_split(
    lenses: Sequence[str],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int = 42,
) -> Dict[str, List[str]]:
    """Partition *lenses* (never images) into train/val/test.

    Splitting by image would let the model memorise a lens from its training
    images and read the answer off at test time; every number in this project is
    therefore reported on lenses that were never seen during training.
    """
    total_ratio = train_ratio + val_ratio + test_ratio
    if total_ratio <= 0:
        raise ValueError("split ratios must sum to a positive number")
    names = sorted(set(lenses))
    rng = random.Random(int(seed))
    shuffled = list(names)
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_train = int(round(n * train_ratio / total_ratio))
    n_val = int(round(n * val_ratio / total_ratio))
    n_train = min(n_train, n)
    n_val = min(n_val, n - n_train)
    n_test = n - n_train - n_val
    # Guarantee non-empty eval splits whenever there is anything to spare.
    if n >= 3:
        if n_val == 0:
            n_val, n_train = 1, n_train - 1
        if n_test == 0:
            n_test, n_train = 1, n_train - 1
    return {
        "seed": int(seed),
        "n_lenses": n,
        "train": sorted(shuffled[:n_train]),
        "val": sorted(shuffled[n_train : n_train + n_val]),
        "test": sorted(shuffled[n_train + n_val : n_train + n_val + n_test]),
    }


def load_split(path: str | Path) -> Dict[str, List[str]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("train", "val", "test"):
        if key not in payload:
            raise KeyError(f"split file {path} is missing the {key!r} list")
    overlap = (
        set(payload["train"]) & set(payload["val"])
        | set(payload["train"]) & set(payload["test"])
        | set(payload["val"]) & set(payload["test"])
    )
    if overlap:
        raise ValueError(f"split file {path} leaks {len(overlap)} lenses across splits")
    return payload


class ManifestUnusable(RuntimeError):
    """Raised when a shipped split cannot be honoured with the images present."""


class StaleSplit(ValueError):
    """Raised when lenses with images belong to no split (a split for a smaller library)."""


def train_priority(split: Dict[str, object], seed: int = 0, first: Iterable[str] = ()) -> List[str]:
    """The training lenses in the order ``data.max_train_lenses`` takes them.

    ``first`` leads (the lenses of an earlier subset, so that ``N`` equal to their
    count reproduces the earlier training set exactly); the rest follow in a
    seeded random order.  Any prefix is therefore a nested subset of every longer
    one -- the property a learning curve over the number of lenses needs, since
    otherwise each point would differ from its neighbours in *which* lenses it
    saw as well as in how many.
    """
    train = sorted(split["train"])
    lead = [name for name in sorted(set(first)) if name in set(train)]
    taken = set(lead)
    rest = [name for name in train if name not in taken]
    random.Random(f"{int(seed)}:train_order").shuffle(rest)
    return lead + rest


def check_split_covers(
    split: Dict[str, object],
    available: Iterable[str],
    where: str,
    allow_unassigned: bool = False,
    verbose: bool = True,
) -> List[str]:
    """Every lens that has images must belong to a split.

    The split file is written once and then reused.  If the image library later
    grows (a bigger extraction, a second batch), a split written for the smaller
    library still passes the old check -- every lens *it* names is present -- and
    the new lenses silently take part in nothing: not trained on, not evaluated.
    A study of "does adding lenses help" run that way reports "no" for a reason
    that has nothing to do with lenses.  So the check runs in both directions.
    """
    assigned = set(split["train"]) | set(split["val"]) | set(split["test"])
    unassigned = sorted(set(available) - assigned)
    if not unassigned:
        return []
    message = (
        f"{where} assigns {len(assigned)} lenses to train/val/test, but {len(unassigned)} further "
        f"lenses have images (e.g. {unassigned[:3]}) and would take part in neither training nor "
        "evaluation. This is what a split written for a smaller library looks like. Delete it to "
        "regenerate (or point data.split_file at a new path); set "
        "data.allow_unassigned_lenses=true only if leaving them out is intended."
    )
    if not allow_unassigned:
        raise StaleSplit(message)
    if verbose:
        print(f"[lensprobe] WARNING: {message}")
    return unassigned


def split_from_manifest(
    path: str | Path, lenslib: "LensLib", available: Sequence[str], verbose: bool = True
) -> Dict[str, List[str]]:
    """Adopt an authoritative split shipped with the data.

    The released subset carries ``selected_lenses_manifest.json`` with
    ``train_lenses`` / ``val_lenses`` / ``test_lenses`` as integer ids.  Using it
    keeps our results comparable with anything else built on the same subset.
    Ids are intersected with the lenses that actually have images, so a partial
    image extraction still yields a valid split rather than an empty one.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    present = set(available)
    split: Dict[str, List[str]] = {"manifest": str(path)}
    for key in ("train", "val", "test"):
        # Accept both spellings: the release manifest uses `<key>_lenses`, the
        # one written by scripts/build_subset.py uses `<key>`.
        ids = payload.get(f"{key}_lenses", payload.get(key))
        if ids is None:
            raise KeyError(f"manifest {path} has neither '{key}_lenses' nor '{key}'")
        names = []
        for value in ids:
            name = lenslib.normalise(value)
            if name in present:
                names.append(name)
        split[key] = sorted(set(names))

    # A manifest that grew an earlier subset records which lenses were already
    # there and what split they had.  Keep that: it is what lets a new result be
    # read against an old one on exactly the same held-out lenses.
    legacy = payload.get("legacy_split")
    if isinstance(legacy, dict):
        split["legacy"] = {
            key: sorted({lenslib.normalise(v) for v in legacy.get(key, [])} & present)
            for key in ("train", "val", "test")
        }
    split["train_priority"] = train_priority(
        split, seed=int(payload.get("seed", 0)), first=(split.get("legacy") or {}).get("train", ())
    )
    if verbose:
        print(
            f"[lensprobe] manifest split -> train {len(split['train'])} / "
            f"val {len(split['val'])} / test {len(split['test'])} lenses "
            f"(of {len(present)} with images)"
        )
    empty = [k for k in ("train", "val", "test") if not split[k]]
    if empty:
        # Happens when the image subset covers only part of the manifest -- e.g.
        # every extracted lens lands in `train_lenses`, leaving nothing held out.
        # Silently training with no test set would be far worse than falling back.
        raise ManifestUnusable(
            f"manifest {path} leaves {', '.join(empty)} empty after intersecting with the "
            f"{len(present)} lenses that have images"
        )
    return split


def get_or_make_split(
    cfg: Config,
    lenses: Sequence[str],
    verbose: bool = True,
    lenslib: Optional["LensLib"] = None,
) -> Dict[str, List[str]]:
    path = Path(cfg.data.split_file)
    if cfg.data.manifest and lenslib is not None and not path.is_file():
        manifest_path = Path(cfg.data.manifest)
        if not manifest_path.is_absolute():
            manifest_path = Path(cfg.data.root) / manifest_path
        if manifest_path.is_file():
            try:
                split = split_from_manifest(manifest_path, lenslib, lenses, verbose)
                # Before writing: a manifest that omits lenses which have images must
                # not leave behind a split file that the next run would reject.
                check_split_covers(
                    split, lenses, f"manifest {manifest_path}",
                    cfg.data.allow_unassigned_lenses, verbose,
                )
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(split, indent=2), encoding="utf-8")
                return split
            except ManifestUnusable as exc:
                if verbose:
                    print(f"[lensprobe] {exc}")
                    print(
                        "[lensprobe] falling back to a generated lens-level split "
                        f"(seed {cfg.data.split_seed}) over those lenses"
                    )
        elif verbose:
            print(f"[lensprobe] manifest {manifest_path} not found -- generating a split instead")
    if path.is_file():
        split = load_split(path)
        known = set(lenses)
        for key in ("train", "val", "test"):
            unknown = [name for name in split[key] if name not in known]
            if unknown:
                raise ValueError(
                    f"split file {path} lists {len(unknown)} lenses absent from the "
                    f"library (e.g. {unknown[:3]}); delete it to regenerate"
                )
        check_split_covers(
            split, lenses, f"split file {path}", cfg.data.allow_unassigned_lenses, verbose
        )
        return split
    split = make_split(
        lenses, cfg.data.train_ratio, cfg.data.val_ratio, cfg.data.test_ratio, cfg.data.split_seed
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split, indent=2), encoding="utf-8")
    if verbose:
        print(
            f"[lensprobe] wrote lens split -> {path} "
            f"(train {len(split['train'])} / val {len(split['val'])} / test {len(split['test'])})"
        )
    return split


__all__ = [
    "find_dir",
    "DatasetPaths",
    "resolve_paths",
    "LensLib",
    "ImageRecord",
    "MixLibIndex",
    "get_or_build_index",
    "make_split",
    "load_split",
    "get_or_make_split",
    "split_from_manifest",
    "ManifestUnusable",
    "StaleSplit",
    "train_priority",
    "check_split_covers",
    "names_digest",
    "read_label",
]
