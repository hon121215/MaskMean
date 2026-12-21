"""Extract only the selected 200 annotated frames from the official local SOS ZIP."""

import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile

from maskmean.io import read

from .tables import ROOT


def extract(archive, root):
    records = read(ROOT / "protocol/sos.csv")
    with ZipFile(archive) as f:
        all_labels = sorted(
            k for k in f.namelist() if "/semantic_ood/" in k and k.endswith(".png")
        )
        selected = []
        for seq in sorted({p.split("/")[-2] for p in all_labels}):
            labels = [p for p in all_labels if "/" + seq + "/" in p]
            selected.extend(labels[(j * (len(labels) - 1)) // 9] for j in range(10))
        if selected != [r["gt_member"] for r in records]:
            raise ValueError("Annotated frame order or split differs from the paper")
        for row in records:
            gt = row["gt_member"]
            sources = {"image": row["rgb_member"]}
            for kind in ("semantic_ood", "instance_ood", "depth_ood"):
                sources[kind] = gt.replace("semantic_ood", kind)
            for kind, name in sources.items():
                content = f.read(name)  # Also checks ZIP CRC.
                if hashlib.sha256(content).hexdigest() != row[kind + "_sha256"]:
                    raise ValueError(f"Checksum mismatch for {name}")
                dest = root / name
                if dest.exists():
                    if dest.read_bytes() != content:
                        raise FileExistsError(f"Conflicting file {dest}")
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(content)
    print(
        f"Verified {len(records)} selected frames with semantic, instance and depth annotations."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--root", type=Path, required=True)
    a = p.parse_args()
    extract(a.archive, a.root)
