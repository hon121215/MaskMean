"""Prepare a private Torch Hub directory for UEM without changing FlowCLAS's checkout."""

import argparse
import hashlib
import io
import subprocess
import tarfile
from pathlib import Path

from maskmean.io import digest

# The 157 Python files at this revision match the cache used for the evaluation.
REVISION = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
WEIGHT = "dinov2_vitb14_reg4_pretrain.pth"
DIRECTORY = "torchcache-ue"


def prepare(vendor):
    source = vendor / "src/dinov2"
    hub = vendor / DIRECTORY / "hub"
    tree = hub / "facebookresearch_dinov2_main"
    data = subprocess.check_output(
        ["git", "-C", str(source), "archive", REVISION, "--", "*.py"]
    )
    count = 0
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        for member in archive:
            if not member.isfile():
                continue
            path = tree / member.name
            if not path.resolve().is_relative_to(tree.resolve()):
                raise ValueError(f"Invalid DINOv2 path {member.name}")
            content = archive.extractfile(member).read()
            if path.exists():
                if digest(path) != hashlib.sha256(content).hexdigest():
                    raise ValueError(f"Conflicting UEM source at {path}")
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
            count += 1
    if count != 157 or not (tree / "hubconf.py").is_file():
        raise RuntimeError("Incomplete UEM DINOv2 source")
    target = hub / "checkpoints" / WEIGHT
    weight = vendor / "weights" / WEIGHT
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink() or target.exists():
        if target.resolve() != weight.resolve():
            raise FileExistsError(f"Refusing to replace {target}")
    else:
        # The checkpoint may be supplied later. Preflight verifies its contents.
        target.symlink_to(weight.absolute())
    print(f"Prepared {count} Python files for UEM at {hub}.")
    print(f"Use TORCH_HOME={hub.parent} when running manually.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vendor", type=Path, default=Path("vendor"))
    prepare(parser.parse_args().vendor.resolve())
