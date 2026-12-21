"""Extract the exact primary validation pairs, ignoring unused datasets and metadata."""

import argparse
import hashlib
import io
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from maskmean.io import PRIMARY, normalize, samples

from .tables import ROOT


def extract(archive, root, scope="full"):
    import numpy as np
    from PIL import Image

    root = Path(root).resolve()
    records = [
        sample
        for dataset in (PRIMARY if scope == "full" else ("SMIYC_AT",))
        for sample in samples(root, ROOT / "protocol", dataset)
    ]
    with ZipFile(archive) as z:
        names = set(z.namelist())
        for sample in records:
            rgb = sample.rgb_path
            label = rgb.parents[1] / "labels_masks" / (sample.key.name + ".png")
            for dest in (rgb, label):
                name = "Validation_Dataset/" + dest.relative_to(root).as_posix()
                if name not in names:
                    raise ValueError(f"Missing {name}. Use the original validation ZIP.")
                content = z.read(name)
                if dest == rgb:
                    payload, key = content, "image_sha256"
                else:
                    with Image.open(io.BytesIO(content)) as image:
                        payload = normalize(np.asarray(image), sample.dataset).tobytes()
                    key = "gt_array_sha256"
                if hashlib.sha256(payload).hexdigest() != sample.row[key]:
                    raise ValueError(f"Checksum mismatch for {name}")
                if dest.exists():
                    if dest.read_bytes() != content:
                        raise FileExistsError(
                            f"Conflicting file {dest}. Use a clean input directory."
                        )
                else:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with dest.open("xb") as f:
                        f.write(content)
            sample.verify()
    print(f"Verified {len(records)} primary image and label pairs under {root}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--scope", choices=("first", "full"), default="full")
    args = parser.parse_args()
    try:
        extract(args.archive, args.root, args.scope)
    except (BadZipFile, OSError, ValueError) as exc:
        parser.exit(2, f"Validation extraction failed: {exc}\n")
