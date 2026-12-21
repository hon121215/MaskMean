"""Convert the official PanOoS OpenCLIP initialization and check both fingerprints."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from maskmean.io import digest, read

from .tables import ROOT

SOURCE = "open_clip_model.safetensors"
SOURCE_SHA256 = "1a8e47bdefd6d36202ec66a8975edda9e3c89560bcd1ecefe6f676311637a671"
TARGET = "open_clip_init.pt"


def convert(source, folder):
    target = folder / TARGET
    expected = next(
        row["sha256"] for row in read(ROOT / "protocol/weights.csv") if row["file"] == TARGET
    )
    if target.exists() or target.is_symlink():
        if not target.is_file() or digest(target) != expected:
            raise FileExistsError(
                f"Refusing to overwrite {target}. Check the POS instructions."
            )
        print(f"Verified existing {target}")
        return
    if not source.is_file():
        raise FileNotFoundError(f"Download {SOURCE} from the README to {source}")
    if digest(source) != SOURCE_SHA256:
        raise ValueError(
            f"Unexpected OpenCLIP input at {source}. Check the README download link."
        )

    import torch
    from safetensors.torch import load_file

    state = load_file(str(source), device="cpu")
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as work:
        # torch.save includes the basename without its last extension in the ZIP.
        # The study used this exact name and a CPU state dictionary.
        temporary = Path(work) / (TARGET + ".tmp")
        torch.save(state, temporary)
        if digest(temporary) != expected:
            raise ValueError("Unexpected conversion output. Use the pinned pos environment.")
        # Link only after verification. Never replace a file created by a second process.
        target.hardlink_to(temporary)
    print(f"Verified {len(state)} tensors and wrote {target} (SHA-256 {expected}).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("vendor/weights"))
    parser.add_argument("--source", type=Path, help="Path to the original safetensors file")
    args = parser.parse_args()
    try:
        convert(args.source or args.weights / SOURCE, args.weights)
    except (OSError, ValueError, ImportError) as exc:
        parser.exit(2, f"OpenCLIP preparation failed: {exc}\n")
