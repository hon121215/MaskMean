"""Compare a cached generator run with per-image proposal statistics."""

import argparse
from pathlib import Path

import numpy as np

from maskmean.core import partition
from maskmean.generate import SAM
from maskmean.io import PRIMARY, samples, write

from .tables import ROOT, index


def compare(args):
    ref = index("generator_masks", "config", "dataset", "image")
    result = []
    for item in samples(args.root, ROOT / "protocol", args.dataset):
        if args.image and item.key.name != args.image:
            continue
        r = ref[args.masks, args.dataset, item.key.name]
        masks, _ = item.load_masks(args.masks)
        ids = partition(masks)
        if ids.shape != (int(item.row["height"]), int(item.row["width"])):
            raise ValueError(f"Bad mask dimensions at {item.key}")
        n = len(np.unique(ids[ids > 0]))
        delta = np.count_nonzero(ids) - round(float(r["coverage"]) * ids.size)
        result.append(
            dict(
                dataset=args.dataset,
                image=item.key.name,
                config=args.masks,
                raw_masks=len(masks),
                regions=n,
                coverage=float((ids != 0).mean()),
                delta_masks=len(masks) - int(r["raw_masks"]),
                delta_regions=n - int(r["regions"]),
                delta_covered_pixels=delta,
            )
        )
    write(args.out, result)
    n = sum(
        any(r[k] for k in ("delta_masks", "delta_regions", "delta_covered_pixels"))
        for r in result
    )
    print(f"{n} of {len(result)} images differ on at least one mask statistic.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--dataset", choices=PRIMARY, required=True)
    p.add_argument("--masks", choices=SAM, default="h32")
    p.add_argument("--image", help="Single image stem (default: full split)")
    p.add_argument("--out", type=Path, default=Path("runs/mask_comparison.csv"))
    compare(p.parse_args())
