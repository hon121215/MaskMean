"""MaskMean: postprocess one image, run a split, or reproduce diagnostic controls."""

import argparse
import json
from pathlib import Path

import numpy as np

from .core import OPERATORS, aggregate, partition
from .evaluation import attribution, evaluate
from .experiment import benchmark, contrast, distances, geometry
from .generate import SAM, generate
from .inference import SOURCES, infer_all, verify_weights
from .io import PRIMARY, PROVIDERS, samples
from .risk import analyze


def demo(args):
    x = [
        np.array([[0.1, 0.9, 0.6], [0.5, 0.4, 0.8]], np.float32),
        np.array([[0.8, 0.2, 0.3], [0.4, 0.5, 0.2]], np.float32),
    ]
    gt = [np.array([[0, 1, 1], [0, 255, 0]]), np.zeros((2, 3), int)]
    masks = np.array([[[1, 1, 1], [1, 0, 0]], [[0, 1, 1], [0, 0, 0]]], bool)
    ids = partition(masks)
    print("Synthetic example, including an image with no anomalies")
    print("Region IDs", ids.tolist())
    for name, s in [("Base", x), ("MaskMean", [aggregate(a, ids) for a in x])]:
        scores = evaluate(np.stack(s), np.stack(gt))
        attr = attribution(s, gt)
        np.testing.assert_allclose(scores["AP"], attr["AP"], atol=1e-9)
        print(
            name,
            json.dumps(
                {
                    k: round(v, 5)
                    for k, v in dict(
                        AP=scores["AP"],
                        FPR95=scores["FPR95"],
                        W=attr["W"],
                        C_A=attr["C_A"],
                        C_N=attr["C_N"],
                    ).items()
                }
            ),
        )


def single(args):
    with np.load(args.input, allow_pickle=False) as z:
        score = z["score"]
        ids = partition(z["masks"], args.order, z.get("quality"), shape=score.shape)
        mm = aggregate(score, ids, args.operator)
        if "gt" in z:
            for k, s in (("base", score), (args.operator, mm)):
                print(k, json.dumps(evaluate(s, z["gt"])))
    if args.input.resolve() == args.out.resolve():
        raise ValueError("Choose a separate output path")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("wb") as stream:
        np.savez_compressed(stream, score=mm, ids=ids)


def verify(args):
    records = samples(args.root, args.protocol, args.dataset)
    for item in records:
        item.verify()
    print(f"Validated {len(records)} input pairs for {args.dataset}")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)

    def cmd(name, fn, help):
        item = commands.add_parser(name, help=help, description=help)
        item.set_defaults(run=fn)
        return item

    def out(q):
        q.add_argument("--out", type=Path, required=True)

    def data(q, ds=True):
        q.add_argument(
            "--root", type=Path, required=True, help="Local dataset and prediction root"
        )
        q.add_argument("--protocol", type=Path, default=Path("protocol"))
        if ds:
            q.add_argument("--dataset", choices=(*PRIMARY, "SOS"), required=True)

    def priority(q):
        q.add_argument("--order", choices=("small", "large", "quality"), default="small")

    cmd("demo", demo, "Run a two-image example without model weights")
    q = cmd(
        "apply",
        single,
        "Postprocess an NPZ containing score and masks, optionally quality and gt",
    )
    q.add_argument("input", type=Path)
    q.add_argument("--operator", choices=OPERATORS, default="mean")
    priority(q)
    out(q)
    q = cmd("verify", verify, "Check split files, label encodings and available hashes")
    data(q)
    q = cmd(
        "weights",
        lambda a: verify_weights(a.weights, a.protocol, require_all=a.require_all),
        "Check local files with known checkpoint hashes",
    )
    q.add_argument("--weights", type=Path, required=True)
    q.add_argument("--protocol", type=Path, default=Path("protocol"))
    q.add_argument("--require-all", action="store_true", help="Require every listed weight")
    q = cmd(
        "masks", generate, "Generate image-only SAM proposals, cached once per configuration"
    )
    data(q)
    q.add_argument("--masks", default="h32", choices=SAM)
    q.add_argument("--weights", type=Path, required=True)
    q.add_argument("--device", default="cuda")
    q.add_argument("--overwrite", action="store_true")
    q.add_argument("--image", help="One image stem, e.g. 0 or sequence_004/000456 for SOS")
    q = cmd("infer", infer_all, "Export native scores from a pinned upstream checkout on CUDA")
    data(q)
    q.add_argument("--vendor", type=Path, required=True)
    q.add_argument("--provider", choices=SOURCES, required=True)
    q.set_defaults(out=Path("runs"))
    q = cmd("time", infer_all, "Time a fresh CUDA detector pipeline on twelve images")
    data(q, False)
    q.set_defaults(dataset=PRIMARY[0])
    out(q)
    q.add_argument("--vendor", type=Path, required=True)
    q.add_argument("--provider", choices=PROVIDERS, required=True)
    q.add_argument("--masks", choices=("base", "mobile", "h32", "ugains"), required=True)
    q = cmd("evaluate", benchmark, "Run pooled evaluation from score maps and proposals")
    data(q)
    out(q)
    priority(q)
    q.add_argument("--provider", required=True)
    q.add_argument("--masks", default="h32")
    q.add_argument(
        "--operators",
        nargs="+",
        default=["base", "mean"],
        choices=(
            *OPERATORS,
            "mean64",
            "add64",
            "gaussian",
            "slic",
            "slic_matched",
            "slic_covered",
            "dense",
            "fused",
            "ties",
        ),
    )
    q.add_argument(
        "--shift",
        action="store_true",
        help="Subtract the global native minimum before aggregation",
    )
    q.add_argument("--attribution", action="store_true")
    q.add_argument("--bootstrap", choices=("exact", "histogram"))
    q.add_argument("--leave-one-out", action="store_true")
    q = cmd(
        "contrast",
        lambda a: contrast(a.left, a.right, a.out),
        "Paired percentile CI of left minus right, optionally across splits",
    )
    q.add_argument("--left", type=Path, nargs="+", required=True)
    q.add_argument("--right", type=Path, nargs="+", required=True)
    out(q)
    q = cmd("geometry", geometry, "Mask coverage, GT components and region composition")
    data(q)
    out(q)
    q.add_argument("--masks", default="h32")
    q = cmd(
        "mixed", analyze, "Mixed-region dispersion, score shifts and SOS sequence bootstrap"
    )
    data(q)
    out(q)
    q.add_argument("--provider", required=True)
    q.add_argument("--masks", default="h32")
    q = cmd("distance", distances, "SOS recall by object and distance at 1% pooled road FPR")
    data(q, False)
    out(q)
    q.add_argument("--provider", required=True)
    q.add_argument("--masks", default="h32")
    return p


def main():
    args = parser().parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
