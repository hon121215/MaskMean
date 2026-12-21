"""Verify the exact files used by the first GPU run or the full experiment."""

import argparse
from pathlib import Path

from maskmean.inference import checkpoint_layout, verify_layout
from maskmean.io import PRIMARY, samples

from .tables import ROOT


def required_files(full):
    return checkpoint_layout(ROOT / "protocol", full=full)


def preflight(root, vendor, full=False):
    verify_layout(vendor / "weights", required_files(full))
    for dataset in (*PRIMARY, "SOS") if full else ("SMIYC_AT",):
        items = samples(root, ROOT / "protocol", dataset)
        for item in items:
            try:
                if not item.rgb_path.is_file():
                    raise FileNotFoundError(item.rgb_path)
                item.verify()
            except (ValueError, OSError) as exc:
                raise ValueError(f"{item.key}: {exc}. See docs/inputs.md") from exc
        print(f"Validated {len(items)} input pairs for {dataset}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", choices=("first", "full"))
    parser.add_argument("--root", default=Path("data"), type=Path)
    parser.add_argument("--vendor", default=Path("vendor"), type=Path)
    args = parser.parse_args()
    try:
        preflight(args.root, args.vendor, args.scope == "full")
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Input check failed: {exc}\n")
