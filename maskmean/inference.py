"""Isolated one-provider GPU processes for trusted local releases."""

import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from .generate import run_timing
from .io import PROVIDERS, align_guided, digest, read, samples

SOURCES = {
    "m2a": "Mask2Anomaly",
    "rba": "RbA",
    "uno": "UNO",
    "uem_dd": "UEM",
    "pos": "PanOoS",
    "flowclas": "FlowCLAS",
    "ugains_rba": "UGainS",
    "ugains_nls": "UGainS",
}

RBA = Path("rba/swin_l_1dl_rba_ood_map_coco")
CONFIG_SHA256 = "674bb17c9e2c79cff5eb7b002ad03e9f835e3b224ea20be8aea43e99e7fbc8f7"
SUBDIR = {
    "model_final.pth": RBA,
    "d_d.ckpt": Path("uem"),
    "linear-segmentor.ckpt": Path("uem"),
}
FIRST = ("model_final.pth", "sam_vit_h_4b8939.pth")


def verify_source(vendor, protocol, name):
    source = SOURCES[name]
    key = "POS" if source == "PanOoS" else source
    commit = next(
        r["commit"] for r in read(protocol / "upstream.csv") if r["repository"] == key
    )
    checkout = vendor / "src" / source
    actual = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    if actual != commit:
        raise ValueError(f"Expected {key} revision {commit}, found {actual}")


def checkpoint_layout(protocol, full=True):
    records = read(Path(protocol) / "weights.csv")
    for record in records:
        name = record["file"]
        if full or name in FIRST:
            yield SUBDIR.get(name, Path()) / name, int(record["size"]), record["sha256"]
    if any(record["file"] == "model_final.pth" for record in records):
        yield RBA / "config.yaml", 10812, CONFIG_SHA256


def verify_layout(weights, files):
    issues = []
    for path, size, expected in files:
        local = weights / path
        if not local.is_file():
            hint = ""
            if path.name == "open_clip_init.pt":
                hint = " (run vendor/env/pos/bin/python -m paper.prepare_pos)"
            issues.append(f"missing {local}{hint}")
        elif local.stat().st_size != size:
            issues.append(f"wrong size for {local} (expected {size} bytes)")
        elif digest(local) != expected:
            issues.append(f"SHA-256 mismatch for {local}")
        else:
            print(f"OK {path}", flush=True)
    if issues:
        raise ValueError("\n".join(issues) + "\nSee the download table in README.md.")


def verify_weights(folder, protocol, *, require_all=False):
    """Check canonical adapter paths, including the matching RbA configuration."""
    files = list(checkpoint_layout(protocol))
    if not require_all:
        names = {p.name for p in folder.rglob("*") if p.is_file()}
        if "model_final.pth" in names:
            names.add("config.yaml")
        else:
            names.discard("config.yaml")
        files = [item for item in files if item[0].name in names]
    if not files:
        raise ValueError("No matching checkpoints found")
    verify_layout(folder, files)
    print(f"Verified {len(files)} files at the paths used for inference.")


def align(x, shape):
    import cv2

    x = np.asarray(x).squeeze()
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Expected a two-dimensional score field")
    if x.shape != shape:
        x = cv2.resize(x, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(x, dtype=np.float32)


def guide(records, root, name):
    from .guided import build

    nls = name == "ugains_nls"
    infer = build(root, "released_nls" if nls else "rba")
    for s in records:
        rgb = s.rgb()
        out, masks, native = infer(rgb, None if nls else s.load_score("rba"))
        h, w = rgb.shape[:2]
        s.save_score(name, align(out, (h, w)))
        if nls:
            s.save_score("nls", align(native, (h, w)))
        else:
            s.save_masks("guided", align_guided(masks, (h, w)))
        print(s.key, flush=True)


def infer_all(args):
    import cv2
    import torch

    for key in ("vendor", "protocol", "root", "out"):
        setattr(args, key, Path(getattr(args, key)).resolve())
    name = args.provider
    root = args.vendor
    args.weights = root / "weights"
    verify_source(root, args.protocol, name)
    if args.command == "time" and args.masks == "ugains":
        verify_source(root, args.protocol, "ugains_rba")
    if not torch.cuda.is_available():
        raise RuntimeError("Upstream score adapters require a CUDA GPU")
    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    work = root / "work" / name
    work.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(root / "deps"))
    records = samples(args.root, args.protocol, args.dataset)
    if name in ("pos", "flowclas"):
        if args.dataset != "RA":
            raise ValueError("The transfer comparison uses RA only")
        records.sort(key=lambda s: int(s.key.name))
    local_hub = nullcontext()
    if name == "uem_dd":
        # Use only the prepared UEM Hub source when present. FlowCLAS has a different pin.
        hub = root / "torchcache-ue/hub"
        if hub.exists():
            for filename in (
                "facebookresearch_dinov2_main/hubconf.py",
                "checkpoints/dinov2_vitb14_reg4_pretrain.pth",
            ):
                if not (hub / filename).is_file():
                    raise FileNotFoundError(f"Incomplete UEM cache: {hub / filename}")
            from unittest.mock import patch

            torch.hub.set_dir(str(hub))
            load = torch.hub.load

            def load_local(repo_or_dir, *args, **kwargs):
                # Avoid the remote default-branch request made even on a cache hit.
                if repo_or_dir == "facebookresearch/dinov2":
                    repo_or_dir = str(hub / "facebookresearch_dinov2_main")
                    kwargs["source"] = "local"
                return load(repo_or_dir, *args, **kwargs)

            local_hub = patch.object(torch.hub, "load", load_local)
    if name in PROVIDERS:
        from .providers import build

        with local_hub:
            fn = build(name, root, work)

        def infer(s, rgb):
            return align(fn(s, rgb), rgb.shape[:2])

        if args.command == "time":
            with torch.inference_mode():
                run_timing(args, infer)
            return
    elif name == "pos":
        from .pos import build

        fn = build(root)

        def infer(s, rgb):
            return align(fn(rgb), rgb.shape[:2])

    elif name == "flowclas":
        from .flowclas import build

        fn = build(root)
        with torch.inference_mode():
            for start in range(0, len(records), 2):
                batch = records[start : start + 2]
                images = [s.rgb() for s in batch]
                for s, x, rgb in zip(batch, fn(images), images, strict=True):
                    s.save_score(name, align(x, rgb.shape[:2]))
                    print(s.key, flush=True)
        return
    else:
        with torch.inference_mode():
            guide(records, root, name)
        return
    with torch.inference_mode():
        for s in records:
            s.save_score(name, infer(s, s.rgb()))
            print(s.key, flush=True)
