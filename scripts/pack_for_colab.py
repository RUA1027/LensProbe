"""Pack the dataset into ONE tar for upload to Google Drive.

Why a tar rather than copying the folder
----------------------------------------
The subset is ~13.5 GB spread over ~63,000 files.  Google Drive mounted inside
Colab (``drive.mount``) is a network filesystem where **every file open is an
API round trip**: reading 20,000 JPEGs per epoch from a mounted Drive is often
10-50x slower than reading them from the runtime's local disk, and it is the
single most common reason a Colab training job crawls.

The fix is boring and effective: keep *one* large file on Drive, copy that one
file to the runtime's local disk (a sequential read Drive is good at), and
extract it there.  Uploading one 13 GB file is also far more reliable than
syncing 63,000 small ones.

Subsetting
----------
``--images-per-lens`` trims the image count while keeping **every** lens, which
is what matters: the task is estimating a lens descriptor, so lens *diversity*
is the currency and images per lens only reduce per-lens averaging.  All 500
descriptor tables are always included (they are only 0.38 GB and the split needs
them).

    python scripts/pack_for_colab.py --root D:/BlindCAC_v2 --out D:/blindcac_colab.tar
    python scripts/pack_for_colab.py --root D:/BlindCAC_v2 --out D:/small.tar --images-per-lens 10

``--dry-run`` reports the resulting size without writing anything.
"""

from __future__ import annotations

import argparse
import collections
import random
import sys
import tarfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lensprobe.constants import IMAGE_SUFFIXES  # noqa: E402
from lensprobe.lenslib import read_label  # noqa: E402


def human(n: int) -> str:
    return f"{n / 2**30:.2f} GB" if n >= 2**30 else f"{n / 2**20:.1f} MB"


def collect(root: Path, images_per_lens: int, seed: int, include_gt: bool = False):
    """Choose the members to pack, grouped so every lens keeps some images."""
    hybrid = root / "images" / "MixLib_32401l40i" / "hybrid"
    ab_dir, gt_dir, label_dir = hybrid / "ab", hybrid / "gt", hybrid / "label"
    for d in (ab_dir, label_dir):
        if not d.is_dir():
            raise FileNotFoundError(f"missing {d} -- is --root the dataset root?")
    # gt is optional: training never opens it, and leaving it out removes about
    # two thirds of the image bytes.  Pack it only if it was extracted *and* wanted.
    with_gt = bool(include_gt and gt_dir.is_dir() and any(gt_dir.iterdir()))

    by_lens = collections.defaultdict(list)
    ab_files = [p for p in ab_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES]
    for ab in ab_files:
        label = label_dir / f"{ab.stem}.txt"
        if not label.is_file():
            continue
        by_lens[read_label(label)].append(ab)

    rng = random.Random(seed)
    members: list[Path] = []
    kept_images = 0
    for lens in sorted(by_lens):
        shots = sorted(by_lens[lens])
        if images_per_lens > 0 and len(shots) > images_per_lens:
            rng.shuffle(shots)
            shots = sorted(shots[:images_per_lens])
        for ab in shots:
            if with_gt:
                gt = gt_dir / ab.name
                if not gt.is_file():
                    candidates = [p for p in gt_dir.glob(ab.stem + ".*")]
                    if not candidates:
                        continue
                    gt = candidates[0]
                members += [ab, gt, label_dir / f"{ab.stem}.txt"]
            else:
                members += [ab, label_dir / f"{ab.stem}.txt"]
            kept_images += 1

    # Descriptor tables for every lens: small, and the split needs all of them.
    for extra in ("psf_sfr",):
        d = root / extra
        if d.is_dir():
            members += sorted(p for p in d.iterdir() if p.is_file())
    for name in ("subset_manifest.json",):
        f = root / name
        if f.is_file():
            members.append(f)
    return members, kept_images, len(by_lens)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="dataset root, e.g. D:/BlindCAC_v2")
    ap.add_argument("--out", required=True, help="output .tar path")
    ap.add_argument("--images-per-lens", type=int, default=0,
                    help="0 = keep every image; e.g. 10 for a lighter first run")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--extras", action="store_true",
                    help="also pack optical_priors/ and lens_design/ (not needed for training)")
    ap.add_argument("--gt", action="store_true",
                    help="also pack the gt renders if present (training never reads them)")
    ap.add_argument("--dry-run", action="store_true", help="report the size, write nothing")
    args = ap.parse_args()

    root = Path(args.root)
    members, kept_images, n_lenses = collect(root, args.images_per_lens, args.seed, args.gt)
    if args.extras:
        for extra in ("optical_priors", "lens_design"):
            d = root / extra
            if d.is_dir():
                members += sorted(p for p in d.rglob("*") if p.is_file())

    total = sum(p.stat().st_size for p in members)
    print(f"lenses          : {n_lenses}")
    print(f"images kept     : {kept_images}"
          + (f"  ({args.images_per_lens}/lens)" if args.images_per_lens else "  (all)"))
    print(f"members         : {len(members)}")
    print(f"uncompressed    : {human(total)}")
    if args.dry_run:
        print("\n(dry run -- nothing written)")
        return 0

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"\nwriting {out} ...")
    started = time.time()
    # No compression: JPEG and float32 .pth are already incompressible, and
    # gzip would triple the packing time for ~1 % saved.
    with tarfile.open(out, "w") as tar:
        for i, path in enumerate(members, 1):
            tar.add(path, arcname=str(path.relative_to(root)).replace("\\", "/"))
            if i % 5000 == 0:
                print(f"  {i}/{len(members)} members", flush=True)
    size = out.stat().st_size
    print(f"\ndone: {human(size)} in {(time.time() - started) / 60:.1f} min -> {out}")
    print("\nNext: upload this ONE file to Google Drive, then run the training notebook.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
