"""Build a *correct* lens-level subset of the OmniLens2 / BlindCAC release.

Why this script exists
----------------------
A MixLib filename ``<scene>-<render>.jpg`` identifies neither the lens nor
anything derivable from it: measurement on the real archive shows one prefix
spans ~48 *different* lenses, and suffixes never repeat across prefixes.  The
lens is recorded **only** in ``label/<stem>.txt``.  A subset built without that
directory -- or one that renames lens files to invented ids -- pairs images with
the wrong optics, silently, and every trained model learns noise.

So this script does three things in the right order:

1. read every ``label`` member to build the true ``image -> lens`` map;
2. keep only lenses that have *both* renders and a descriptor table, and sample
   from that intersection;
3. extract each component under its **original filename**, so the pairing is
   preserved by construction rather than by a naming convention.

It reads directly from the released archives -- including the four-volume
``split_MixLib``, which ``unzip`` cannot handle correctly (see
``lensprobe/spanzip.py``) -- so nothing has to be unpacked first.

    python scripts/build_subset.py --source H:/LensMind --out D:/BlindCAC_v2 \
        --lenses 500 --images-per-lens 40

Growing an existing subset
--------------------------
Measured result (docs/RESULTS.md 3.4.3): the model fits its training lenses far
better than unseen ones, so the lever is *how many lenses* it sees, not how
many images per lens.  ``--extend-from`` adds every remaining lens while keeping
the earlier subset **exactly** -- same lenses, same images, same train/val/test
membership -- so old and new numbers stay comparable:

    robocopy D:/BlindCAC_v2 D:/BlindCAC_v3 /E /XD gt optical_priors /XF subset_manifest.json
    python scripts/build_subset.py --source I:/BlindCAC --out D:/BlindCAC_v3 \
        --extend-from D:/BlindCAC_v2/subset_manifest.json --lenses 0 --images-per-lens 16

Only the ``ab`` renders and the ``psf_sfr`` descriptor tables are extracted by
default: training never opens ``gt`` (about two thirds of the image bytes) nor
the other optical priors.  ``--gt`` / ``--priors`` bring them back.

Stages are resumable; re-running skips work that is already on disk.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lensprobe.spanzip import SpannedZip  # noqa: E402

MIX_ROOT = "MixLib_32401l40i/hybrid"
LENS_COMPONENTS = ("psf_sfr", "psf", "ill", "distort")


# --------------------------------------------------------------------------- #
# stage 1 -- the true image -> lens map
# --------------------------------------------------------------------------- #
def build_label_map(mix_zip: Path, cache: Path, labels_dir: Optional[Path] = None) -> Dict[str, str]:
    """``{image stem: lens filename}`` for every render in the archive."""
    if cache.is_file():
        payload = json.loads(cache.read_text(encoding="utf-8"))
        print(f"[1/4] label map: reusing {cache} ({len(payload)} images)")
        return payload

    mapping: Dict[str, str] = {}
    if labels_dir and Path(labels_dir).is_dir():
        files = list(Path(labels_dir).glob("*.txt"))
        print(f"[1/4] label map: reading {len(files)} pre-extracted labels from {labels_dir}")
        for f in files:
            mapping[f.stem] = f.read_text(encoding="utf-8", errors="replace").strip()
    else:
        print(f"[1/4] label map: reading labels straight from {mix_zip.name}")
        with SpannedZip.open(mix_zip) as z:
            names = [n for n in z.names if n.startswith(f"{MIX_ROOT}/label/") and n.endswith(".txt")]
            # Sorting by physical position turns 129k random seeks into a
            # near-sequential pass over the volumes.
            names.sort(key=lambda n: (z.entries[n].disk, z.entries[n].header_offset))
            started = time.time()
            for i, name in enumerate(names, 1):
                mapping[Path(name).stem] = z.read(name).decode("utf-8", "replace").strip()
                if i % 20000 == 0:
                    rate = i / max(time.time() - started, 1e-6)
                    print(f"      {i}/{len(names)} labels ({rate:.0f}/s)", flush=True)

    if not mapping:
        raise RuntimeError("no label files found -- cannot recover the image/lens pairing")
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(mapping), encoding="utf-8")
    print(f"[1/4] label map: {len(mapping)} images -> {len(set(mapping.values()))} lenses  ({cache})")
    return mapping


# --------------------------------------------------------------------------- #
# stage 2 -- choose lenses
# --------------------------------------------------------------------------- #
def lens_table_names(lens_zip: Path) -> Dict[str, str]:
    """``{lens stem: full member path}`` for the psf_sfr tables."""
    with zipfile.ZipFile(lens_zip) as z:
        return {
            Path(n).stem: n
            for n in z.namelist()
            if "/psf_sfr/" in n and n.endswith(".pth")
        }


def family_of(stem: str) -> str:
    """Coarse design family (``all``, ``piece``, ``piece1`` ...), for stratifying."""
    return stem.split("_")[0]


def select_lenses(
    label_map: Dict[str, str],
    table_stems: Dict[str, str],
    n_lenses: int,
    seed: int,
    ratios=(0.8, 0.1, 0.1),
) -> Dict[str, object]:
    per_lens = collections.defaultdict(list)
    for stem, lens in label_map.items():
        per_lens[Path(lens).stem].append(stem)

    usable = sorted(set(per_lens) & set(table_stems))
    missing_table = len(set(per_lens) - set(table_stems))
    print(
        f"[2/4] lenses with renders: {len(per_lens)}; with a descriptor table: "
        f"{len(table_stems)}; usable intersection: {len(usable)}"
        + (f"  ({missing_table} rendered lenses have no table)" if missing_table else "")
    )
    if not usable:
        raise RuntimeError("no lens has both renders and a descriptor table")

    # Stratify by design family so a subset keeps the library's diversity
    # instead of over-sampling whichever family happens to dominate.
    by_family = collections.defaultdict(list)
    for stem in usable:
        by_family[family_of(stem)].append(stem)
    rng = random.Random(seed)
    chosen: List[str] = []
    n_lenses = min(n_lenses, len(usable))
    for family, members in sorted(by_family.items()):
        share = round(n_lenses * len(members) / len(usable))
        rng.shuffle(members)
        chosen.extend(members[:share])
    pool = [s for s in usable if s not in set(chosen)]
    rng.shuffle(pool)
    chosen.extend(pool[: max(0, n_lenses - len(chosen))])
    chosen = sorted(chosen[:n_lenses])

    rng.shuffle(chosen)
    n_train = int(round(len(chosen) * ratios[0]))
    n_val = int(round(len(chosen) * ratios[1]))
    split = {
        "train": sorted(chosen[:n_train]),
        "val": sorted(chosen[n_train : n_train + n_val]),
        "test": sorted(chosen[n_train + n_val :]),
    }
    families = collections.Counter(family_of(s) for s in chosen)
    print(
        f"[2/4] selected {len(chosen)} lenses  "
        f"(train {len(split['train'])} / val {len(split['val'])} / test {len(split['test'])})"
        f"  families: {dict(sorted(families.items()))}"
    )
    return {
        "seed": seed,
        "n_lenses": len(chosen),
        "selected_lenses": sorted(chosen),
        "images_per_lens_available": {s: len(per_lens[s]) for s in sorted(chosen)},
        **split,
    }


def extend_manifest(
    previous: Dict[str, object],
    label_map: Dict[str, str],
    table_stems: Dict[str, str],
    n_lenses: int,
    seed: int,
    val_total: int = 0,
    test_total: int = 0,
) -> Dict[str, object]:
    """Add lenses to an earlier manifest without disturbing any earlier decision.

    Every lens of ``previous`` keeps its split.  The new lenses are shuffled with
    a seeded stream and dealt to val, then test, until each reaches its target
    size; the rest train.  Held-out lenses are therefore a random draw, made
    before any model has seen them.

    ``n_lenses`` is the size of the final lens set (0 = every usable lens).
    ``val_total`` / ``test_total`` are final split sizes (0 = 10 % of the set).
    """
    per_lens = collections.defaultdict(list)
    for stem, lens in label_map.items():
        per_lens[Path(lens).stem].append(stem)
    usable = sorted(set(per_lens) & set(table_stems))

    legacy = set(previous["selected_lenses"])
    lost = legacy - set(usable)
    if lost:
        raise RuntimeError(
            f"{len(lost)} lenses of the earlier subset are not in these archives "
            f"(e.g. {sorted(lost)[:3]}) -- is --source the same release?"
        )
    target = len(usable) if n_lenses <= 0 else min(n_lenses, len(usable))
    if target < len(legacy):
        raise SystemExit(
            f"--lenses {n_lenses} is smaller than the {len(legacy)} lenses being kept; "
            "use --lenses 0 for every usable lens"
        )

    # Random but family-balanced order: every prefix of ``pool`` has (nearly) the
    # library's design-family mix, so the val/test lenses sliced off the front are
    # not skewed towards whichever family a plain shuffle happened to favour.
    rng = random.Random(f"{seed}:extend")
    by_family = collections.defaultdict(list)
    for stem in (s for s in usable if s not in legacy):
        by_family[family_of(stem)].append(stem)
    keyed = []
    for family in sorted(by_family):
        members = by_family[family]
        rng.shuffle(members)
        keyed.extend(((j + rng.random()) / len(members), s) for j, s in enumerate(members))
    pool = [s for _, s in sorted(keyed)]
    new = pool[: target - len(legacy)]

    prev_split = {k: list(previous[k]) for k in ("train", "val", "test")}
    n_val = val_total or int(round(0.1 * target))
    n_test = test_total or int(round(0.1 * target))
    n_val, n_test = max(n_val, len(prev_split["val"])), max(n_test, len(prev_split["test"]))
    add_val = n_val - len(prev_split["val"])
    add_test = n_test - len(prev_split["test"])
    if add_val + add_test > len(new):
        raise SystemExit(f"val+test targets ({n_val}+{n_test}) leave no new lens for train")

    split = {
        "train": sorted(prev_split["train"] + new[add_val + add_test :]),
        "val": sorted(prev_split["val"] + new[:add_val]),
        "test": sorted(prev_split["test"] + new[add_val : add_val + add_test]),
    }
    chosen = sorted(legacy | set(new))
    union = set(split["train"]) | set(split["val"]) | set(split["test"])
    assert union == set(chosen) and sum(len(v) for v in split.values()) == len(chosen), \
        "extended split does not partition the lens set"
    print(
        f"[2/4] extended {len(legacy)} -> {len(chosen)} lenses  "
        f"(train {len(split['train'])} / val {len(split['val'])} / test {len(split['test'])})  "
        f"[{len(new)} new; usable {len(usable)}, rendered-without-table "
        f"{len(set(per_lens) - set(table_stems))}]"
    )
    return {
        "seed": seed,
        "n_lenses": len(chosen),
        "selected_lenses": chosen,
        "images_per_lens_available": {s: len(per_lens[s]) for s in chosen},
        **split,
        "legacy_lenses": sorted(legacy),
        "legacy_split": prev_split,
        "legacy_images_per_lens": previous.get("images_per_lens"),
    }


def pick_images(stems: List[str], lens: str, k: int, seed: int) -> List[str]:
    """``k`` renders of one lens, from a stream private to that lens.

    A shared stream would make a lens's images depend on how many lenses were
    processed before it.  A private one makes the choice a pure function of
    ``(seed, lens)``, and the shuffled order is fixed, so the ``k`` renders are
    always a subset of the ``k+1`` -- asking for more images later only adds files.
    """
    stems = sorted(stems)
    if k <= 0 or len(stems) <= k:
        return stems
    random.Random(f"{seed}:{lens}").shuffle(stems)
    return sorted(stems[:k])


# --------------------------------------------------------------------------- #
# stage 3 -- extract
# --------------------------------------------------------------------------- #
def extract_subset(
    mix_zip: Path,
    lens_zip: Path,
    out: Path,
    manifest: Dict[str, object],
    label_map: Dict[str, str],
    images_per_lens: int,
    seed: int,
    with_gt: bool = False,
    with_priors: bool = False,
) -> Dict[str, int]:
    chosen = set(manifest["selected_lenses"])
    legacy = set(manifest.get("legacy_lenses", []))
    per_lens = collections.defaultdict(list)
    for stem, lens in label_map.items():
        key = Path(lens).stem
        if key in chosen:
            per_lens[key].append(stem)

    hybrid = out / "images" / "MixLib_32401l40i" / "hybrid"
    subdirs = ("ab", "gt", "label") if with_gt else ("ab", "label")
    for sub in subdirs:
        (hybrid / sub).mkdir(parents=True, exist_ok=True)

    wanted: List[str] = []
    kept_legacy = 0
    for lens in sorted(per_lens):
        if lens in legacy:
            # The earlier subset is authoritative: keep exactly the renders it put
            # on disk (copied into --out beforehand), never re-draw them.
            on_disk = [s for s in sorted(per_lens[lens]) if (hybrid / "ab" / f"{s}.jpg").is_file()]
            if on_disk:
                wanted.extend(on_disk)
                kept_legacy += 1
                continue
        wanted.extend(pick_images(per_lens[lens], lens, images_per_lens, seed))
    n_legacy_lenses = len(legacy & set(per_lens))
    print(
        f"[3/4] extracting {len(wanted)} images for {len(per_lens)} lenses"
        + (f"  ({kept_legacy}/{n_legacy_lenses} earlier lenses kept as found on disk)" if legacy else "")
        + ("" if with_gt else "  [ab + label only]")
    )

    counts = collections.Counter()
    with SpannedZip.open(mix_zip) as z:
        jobs = []
        for stem in wanted:
            jobs.append((f"{MIX_ROOT}/ab/{stem}.jpg", hybrid / "ab" / f"{stem}.jpg"))
            if with_gt:
                jobs.append((f"{MIX_ROOT}/gt/{stem}.jpg", hybrid / "gt" / f"{stem}.jpg"))
            jobs.append((f"{MIX_ROOT}/label/{stem}.txt", hybrid / "label" / f"{stem}.txt"))
        jobs = [(m, d) for m, d in jobs if m in z]
        jobs.sort(key=lambda j: (z.entries[j[0]].disk, z.entries[j[0]].header_offset))
        started = time.time()
        for i, (member, dest) in enumerate(jobs, 1):
            if dest.exists() and dest.stat().st_size > 0:
                counts["skipped"] += 1
                continue
            dest.write_bytes(z.read(member))
            counts["written"] += 1
            if i % 2000 == 0:
                rate = i / max(time.time() - started, 1e-6)
                eta = (len(jobs) - i) / max(rate, 1e-9) / 60
                print(f"      {i}/{len(jobs)} members ({rate:.0f}/s, eta {eta:.1f} min)", flush=True)

    priors = out / "optical_priors"
    components = LENS_COMPONENTS if with_priors else LENS_COMPONENTS[:1]   # psf_sfr is the target
    with zipfile.ZipFile(lens_zip) as z:
        index = collections.defaultdict(dict)
        for name in z.namelist():
            for comp in components:
                if f"/{comp}/" in name and name.endswith(".pth"):
                    index[comp][Path(name).stem] = name
        for comp in components:
            target = (out / "psf_sfr") if comp == "psf_sfr" else (priors / comp)
            target.mkdir(parents=True, exist_ok=True)
            for lens in sorted(chosen):
                member = index[comp].get(lens)
                if member is None:
                    counts[f"missing_{comp}"] += 1
                    continue
                dest = target / f"{lens}.pth"      # ORIGINAL name -- never renumber
                if dest.exists() and dest.stat().st_size > 0:
                    continue
                dest.write_bytes(z.read(member))
                counts[comp] += 1
            print(f"[3/4] {comp}: {counts[comp]} tables -> {target}")
    return dict(counts)


# --------------------------------------------------------------------------- #
# stage 4 -- verify
# --------------------------------------------------------------------------- #
def verify_subset(out: Path) -> bool:
    hybrid = out / "images" / "MixLib_32401l40i" / "hybrid"
    ab = {p.stem for p in (hybrid / "ab").iterdir()} if (hybrid / "ab").is_dir() else set()
    gt = {p.stem for p in (hybrid / "gt").iterdir()} if (hybrid / "gt").is_dir() else set()
    lb = {p.stem for p in (hybrid / "label").iterdir()} if (hybrid / "label").is_dir() else set()
    tables = {p.stem for p in (out / "psf_sfr").iterdir()} if (out / "psf_sfr").is_dir() else set()

    rows = []
    rows.append(("ab images present", len(ab) > 0, f"{len(ab)}"))
    if gt:   # optional: training never reads gt, so a subset may legitimately omit it
        rows.append(("every ab has a gt", ab <= gt, f"{len(ab - gt)} missing"))
    rows.append(("every ab has a label", ab <= lb, f"{len(ab - lb)} missing"))

    unresolved, lenses_used = 0, set()
    per_lens = collections.Counter()
    for stem in sorted(ab):
        lens = Path((hybrid / "label" / f"{stem}.txt").read_text(encoding="utf-8").strip()).stem
        lenses_used.add(lens)
        per_lens[lens] += 1
        if lens not in tables:
            unresolved += 1
    rows.append(("every image resolves to an extracted table", unresolved == 0,
                 f"{unresolved} unresolved"))
    rows.append(("no orphan tables", lenses_used <= tables,
                 f"{len(tables - lenses_used)} tables without images"))

    manifest_path = out / "subset_manifest.json"
    if manifest_path.is_file():
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        sets = {k: set(m[k]) for k in ("train", "val", "test")}
        disjoint = not (sets["train"] & sets["val"] or sets["train"] & sets["test"]
                        or sets["val"] & sets["test"])
        union = sets["train"] | sets["val"] | sets["test"]
        rows.append(("train/val/test are disjoint", disjoint, ""))
        rows.append(("splits cover the selected lenses exactly", union == set(m["selected_lenses"]),
                     f"{len(union ^ set(m['selected_lenses']))} differ"))
        rows.append(("every selected lens has images", set(m["selected_lenses"]) <= lenses_used,
                     f"{len(set(m['selected_lenses']) - lenses_used)} without"))
        legacy_split = m.get("legacy_split")
        if legacy_split:
            kept = all(set(legacy_split[k]) <= sets[k] for k in ("train", "val", "test"))
            rows.append(("earlier train/val/test membership preserved", kept, ""))

    print("\n[4/4] verification")
    for name, ok, detail in rows:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:<46} {detail}")
    counts = sorted(per_lens.values())
    spread = (f"; images/lens min {counts[0]} median {counts[len(counts) // 2]} max {counts[-1]}"
              if counts else "")
    print(f"  {len(ab)} images across {len(lenses_used)} lenses; {len(tables)} tables{spread}")
    return all(ok for _, ok, _ in rows)


def crosscheck_subset(out: Path, mix_zip: Path, lens_zip: Path, n: int = 40, seed: int = 7) -> bool:
    """Verify the subset against the SOURCE archives, not against this script.

    `verify_subset` is self-referential: the same code wrote the files and checks
    them.  This stage instead re-reads ground truth out of the released archives
    and compares -- labels, descriptor tables and image bytes -- so a bug in the
    builder cannot hide behind its own bookkeeping.
    """
    hybrid = out / "images" / "MixLib_32401l40i" / "hybrid"
    stems = sorted(p.stem for p in (hybrid / "ab").iterdir())
    sample = random.Random(seed).sample(stems, min(n, len(stems)))

    lz = zipfile.ZipFile(lens_zip)
    src_sfr = {Path(m).stem: m for m in lz.namelist() if "/psf_sfr/" in m and m.endswith(".pth")}
    label_ok = table_ok = ab_ok = gt_ok = 0
    has_gt = (hybrid / "gt").is_dir() and any((hybrid / "gt").iterdir())
    with SpannedZip.open(mix_zip) as z:
        for stem in sample:
            ours = (hybrid / "label" / f"{stem}.txt").read_text(encoding="utf-8").strip()
            theirs = z.read(f"{MIX_ROOT}/label/{stem}.txt").decode("utf-8", "replace").strip()
            label_ok += ours == theirs
            lens = Path(ours).stem
            if lens in src_sfr and (out / "psf_sfr" / f"{lens}.pth").is_file():
                table_ok += (out / "psf_sfr" / f"{lens}.pth").read_bytes() == lz.read(src_sfr[lens])
            ab_ok += (hybrid / "ab" / f"{stem}.jpg").read_bytes() == z.read(f"{MIX_ROOT}/ab/{stem}.jpg")
            if has_gt:
                gt_ok += (hybrid / "gt" / f"{stem}.jpg").read_bytes() == z.read(f"{MIX_ROOT}/gt/{stem}.jpg")
    lz.close()

    rows = [
        ("label matches the source archive", label_ok == len(sample), f"{label_ok}/{len(sample)}"),
        ("descriptor table matches the source", table_ok == len(sample), f"{table_ok}/{len(sample)}"),
        ("ab bytes match the source", ab_ok == len(sample), f"{ab_ok}/{len(sample)}"),
    ]
    if has_gt:
        rows.append(("gt bytes match the source", gt_ok == len(sample), f"{gt_ok}/{len(sample)}"))
    print()
    print(f"[x/4] cross-check against the source archives ({len(sample)} random images)")
    for name, ok, detail in rows:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:<42} {detail}")
    return all(ok for _, ok, _ in rows)


# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, help="directory holding the released .zip volumes")
    parser.add_argument("--out", required=True, help="where to write the subset")
    parser.add_argument("--lenses", type=int, default=500,
                        help="final lens count; with --extend-from, 0 = every usable lens")
    parser.add_argument("--images-per-lens", type=int, default=40,
                        help="0 = every render; applies to lenses not already on disk")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--labels-dir", default="", help="reuse already-extracted label files")
    parser.add_argument("--extend-from", default="",
                        help="manifest of an earlier subset to keep and grow (see module docstring)")
    parser.add_argument("--val-total", type=int, default=0,
                        help="final val size when extending (0 = 10%% of the lens set)")
    parser.add_argument("--test-total", type=int, default=0,
                        help="final test size when extending (0 = 10%% of the lens set)")
    parser.add_argument("--gt", action="store_true", help="also extract the gt renders (unused by training)")
    parser.add_argument("--priors", action="store_true",
                        help="also extract psf/ill/distort tables (unused by training)")
    parser.add_argument("--stage", default="all",
                        choices=["all", "labels", "select", "extract", "verify", "crosscheck"])
    args = parser.parse_args()

    source, out = Path(args.source), Path(args.out)
    mix_zip, lens_zip = source / "split_MixLib.zip", source / "AODLibpro_lens.zip"
    for p in (mix_zip, lens_zip):
        if not p.is_file():
            raise SystemExit(f"missing archive: {p}")
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "_work" / "image_to_lens.json"
    manifest_path = out / "subset_manifest.json"

    if args.stage == "verify":
        return 0 if verify_subset(out) else 1
    if args.stage == "crosscheck":
        return 0 if crosscheck_subset(out, mix_zip, lens_zip) else 1

    label_map = build_label_map(mix_zip, cache, Path(args.labels_dir) if args.labels_dir else None)
    if args.stage == "labels":
        return 0

    existing = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else None
    # A manifest copied over from the subset being extended has no "legacy_lenses";
    # it is the *input*, not a finished extension, so it must not short-circuit.
    if existing is not None and (not args.extend_from or "legacy_lenses" in existing):
        manifest = existing
        print(f"[2/4] reusing {manifest_path} ({manifest['n_lenses']} lenses)")
    else:
        if args.extend_from:
            previous = json.loads(Path(args.extend_from).read_text(encoding="utf-8"))
            (out / "_work").mkdir(parents=True, exist_ok=True)
            (out / "_work" / "legacy_manifest.json").write_text(json.dumps(previous, indent=2), encoding="utf-8")
            manifest = extend_manifest(previous, label_map, lens_table_names(lens_zip), args.lenses,
                                       args.seed, args.val_total, args.test_total)
        else:
            manifest = select_lenses(label_map, lens_table_names(lens_zip), args.lenses, args.seed)
        manifest["images_per_lens"] = args.images_per_lens
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"[2/4] manifest -> {manifest_path}")
    if args.stage == "select":
        return 0

    counts = extract_subset(mix_zip, lens_zip, out, manifest, label_map,
                            args.images_per_lens, args.seed,
                            with_gt=args.gt, with_priors=args.priors)
    print(f"[3/4] {counts}")
    if args.stage == "extract":
        return 0

    ok = verify_subset(out)
    print(f"\n{'subset is consistent' if ok else 'SUBSET HAS PROBLEMS'} -> {out}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
