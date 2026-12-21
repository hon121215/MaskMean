"""Optional GPU gateway. The postprocessor and archived analysis do not import torch."""

import json
import time
from pathlib import Path

import numpy as np

from .core import aggregate, partition
from .io import PRIMARY, samples, write

SETTINGS = json.loads(Path(__file__).with_name("sam_settings.json").read_text(encoding="utf8"))
SAM = {
    tag: (
        params["model_type"],
        params["points_per_side"],
        params["pred_iou_thresh"],
        params["stability_score_thresh"],
    )
    for tag, params in SETTINGS["settings"].items()
}
WEIGHTS = {
    "vit_h": "sam_vit_h_4b8939.pth",
    "vit_b": "sam_vit_b_01ec64.pth",
    "vit_t": "mobile_sam.pt",
}


def generator(tag, weights, device="cuda"):
    if tag == "mobile":
        from mobile_sam import SamAutomaticMaskGenerator, sam_model_registry
    else:
        from segment_anything import SamAutomaticMaskGenerator, sam_model_registry
    name, pps, iou, stability = SAM[tag]
    model = sam_model_registry[name](checkpoint=str(weights / WEIGHTS[name])).to(device).eval()
    return SamAutomaticMaskGenerator(
        model,
        points_per_side=pps,
        points_per_batch=SETTINGS["points_per_batch"],
        pred_iou_thresh=iou,
        stability_score_thresh=stability,
    )


def propose(gen, rgb):
    records = gen.generate(rgb)
    shape = rgb.shape[:2]
    masks = np.array([r["segmentation"] for r in records], dtype=bool).reshape(-1, *shape)
    quality = np.array([r["predicted_iou"] for r in records])
    return masks, quality


def generate(args):
    import torch

    if args.device == "cpu":
        torch.set_num_threads(min(7, torch.get_num_threads()))
    torch.manual_seed(SETTINGS["seed"])
    np.random.seed(SETTINGS["seed"])
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    records = samples(args.root, args.protocol, args.dataset)
    if args.image and not any(
        item.key.as_posix() == f"{args.dataset}/{args.image}" for item in records
    ):
        raise ValueError(f"Image {args.image} not in split")
    gen = generator(args.masks, args.weights, args.device)
    with torch.inference_mode():
        for item in records:
            if args.image and item.key.as_posix() != f"{args.dataset}/{args.image}":
                continue
            if not args.overwrite and item.path("masks", args.masks).is_file():
                continue
            m, q = propose(gen, item.rgb())
            item.save_masks(args.masks, m, q)
            print(item.key, len(m), flush=True)


def run_timing(args, infer):
    """Two warmups, then three passes over twelve fixed inputs without caching."""
    import cv2
    import torch

    selected = []
    for d in PRIMARY:
        items = samples(args.root, args.protocol, d)
        selected.extend(items[i] for i in np.linspace(0, len(items) - 1, 3, dtype=int))
    tag = args.masks
    gen = None if tag in ("base", "ugains") else generator(tag, args.weights)
    if tag == "ugains":
        if args.provider != "rba":
            raise ValueError("Time UGainS with RbA")
        from .guided import build

        guided = build(args.vendor, "rba")
    runs = [(-2, selected[0]), (-1, selected[0])] + [(j, s) for j in range(3) for s in selected]
    rows = []
    for repeat, s in runs:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        rgb = cv2.cvtColor(cv2.imread(str(s.rgb_path)), cv2.COLOR_BGR2RGB)
        score = infer(s, rgb)
        torch.cuda.synchronize()
        if tag == "ugains":
            score = guided(rgb, score)[0]
        if gen is not None:
            masks, _ = propose(gen, rgb)
            torch.cuda.synchronize()
            score = aggregate(score, partition(masks))
            del masks
        torch.cuda.synchronize()
        duration = time.perf_counter() - start
        if repeat >= 0:
            rows.append(
                dict(
                    provider=args.provider,
                    method=tag,
                    dataset=s.dataset,
                    image=s.key.name,
                    repeat=repeat,
                    total_s=duration,
                    max_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                    max_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                )
            )
        del score
    write(args.out / "timings.csv", rows)
