"""Recompute metrics from user-supplied native score fields, proposals and annotations."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .bootstrap import exact, histogram, interval, load_draws
from .core import aggregate, dense, partition, spatial, weighted_mean
from .diagnostics import BANDS, components, distance_summary, region_counts, sos_counts
from .evaluation import attribution, evaluate, valid
from .io import samples, write


def compute(sample, score, tag, op, order):
    if op == "base":
        return score
    if op == "gaussian":
        return spatial(score, op)
    if op in ("dense", "fused"):
        masks, _ = sample.load_masks(tag)
        return dense(score, masks)[op == "fused"]
    if op == "slic":
        return spatial(score, op, sample.rgb())
    ids = sample.region_ids(tag, order, shape=score.shape)
    if op.startswith("slic"):
        return spatial(score, op, sample.rgb(), ids)
    if op in ("mean64", "add64"):
        result = weighted_mean(score, ids)
        if op == "add64":
            result[ids > 0] += score[ids > 0]
        return result
    return aggregate(score, ids, op)


def pool(items):
    return np.concatenate([x.ravel() for x in items])


def vectors(records, provider, masks, op, order, shift=False):
    offset = 0
    if shift:
        offset = min(s.load_score(provider).min() for s in records)
    scores, truth = [], []
    for sample in records:
        score = sample.load_score(provider) - offset
        result = compute(sample, score, masks, op, order)
        # GT only enters evaluation, after the entire output is constructed.
        x, y = valid(result, sample.gt())
        scores.append(x)
        truth.append(y)
    return scores, truth


def units(records, x, y):
    """A sequence has one bootstrap weight for all its frames."""
    ids = defaultdict(list)
    for i, r in enumerate(records):
        ids[r.unit].append(i)
    if len(ids) == len(records):
        return list(ids), x, y
    return (
        list(ids),
        *[[pool([arr[i] for i in group]) for group in ids.values()] for arr in (x, y)],
    )


def benchmark(args):
    """Evaluate one configuration at a time to limit resident memory."""
    records = samples(args.root, args.protocol, args.dataset)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for op in args.operators:
        print(args.provider, args.dataset, args.masks, args.order, op, flush=True)
        actual = "mean" if op == "ties" else op
        scores, labels = vectors(
            records, args.provider, args.masks, actual, args.order, args.shift
        )
        if op == "ties":
            if args.bootstrap or args.attribution:
                raise ValueError("Use ties separately for pooled metrics only")
            base, _ = vectors(
                records, args.provider, args.masks, "base", args.order, args.shift
            )
            metrics = evaluate(pool(base), pool(labels), matched_to=pool(scores))
            del base
        else:
            metrics = evaluate(pool(scores), pool(labels), curve=True)
            write(out / f"{op}_curve.csv", metrics.pop("curve"))
        if args.attribution:

            def capture(i, counts, total_pos):
                if args.dataset == "FS_Static" and records[i].key.name == "7":
                    np.savez_compressed(out / f"{op}_image7.npz", **counts, total_pos=total_pos)

            stats = attribution(scores, labels, capture=capture)
            np.testing.assert_allclose(stats["AP"], metrics["AP"], atol=1e-8)
            images = stats.pop("images")
            for row in images:
                row["image"] = records[row.pop("index")].key.as_posix()
            write(out / f"{op}_attribution.csv", images)
            metrics.update(stats)
        if args.bootstrap or args.leave_one_out:
            keys, x, y = units(records, scores, labels)
            del scores, labels
            if args.bootstrap:
                w = load_draws(Path(args.protocol) / f"{args.dataset}_draws.csv", keys)
                if args.bootstrap == "exact":
                    draws = exact(x, y, w)
                else:
                    draws, nbins = histogram(x, y, w)
                    metrics["bins"] = nbins
                np.save(out / f"{op}_draws.npy", draws, allow_pickle=False)
            if args.leave_one_out:
                loo = exact(x, y, 1 - np.eye(len(keys), dtype=int))
                write(
                    out / f"{op}_loo.csv",
                    [dict(held_out=key, AP=a, FPR95=b) for key, (a, b) in zip(keys, loo)],
                )
            del x, y
        else:
            del scores, labels
        all_rows.append(
            dict(
                provider=args.provider,
                dataset=args.dataset,
                masks=args.masks,
                order=args.order,
                operator=op,
                shift=args.shift,
                **metrics,
            )
        )
        print(
            f"AP {metrics['AP']:.5f}  FPR95 {metrics['FPR95']:.5f}  R {metrics['recall']:.5f}"
        )
    write(out / "metrics.csv", all_rows)
    if args.bootstrap:
        base = args.operators[0]
        for op in args.operators[1:]:
            contrast(
                [out / f"{op}_draws.npy"],
                [out / f"{base}_draws.npy"],
                out / f"{op}_minus_{base}.json",
            )


def contrast(left, right, path):
    """Pair the same row of the same dataset, then average across datasets before quantiles."""
    if not left or len(left) != len(right):
        raise ValueError("Provide paired draws in matching dataset order")

    def load(p):
        a = np.load(p, allow_pickle=False)
        if a.ndim != 2 or a.shape[1] != 2:
            raise ValueError(f"Expected draw x 2 file: {p}")
        return a

    paired = []
    for lpath, rpath in zip(left, right):
        a, b = load(lpath), load(rpath)
        if a.shape != b.shape:
            raise ValueError("Unmatched draws")
        paired.append(a - b)
    delta = np.mean(np.stack(paired), axis=0)
    ci = interval(delta).T
    obj = dict(
        datasets=len(left), replicates=len(delta), AP=ci[0].tolist(), FPR95=ci[1].tolist()
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf8")
    print("Paired 95% intervals (pp)", obj)


def geometry(args):
    regions, objects = [], []
    for s in samples(args.root, args.protocol, args.dataset):
        m, q = s.load_masks(args.masks)
        g = s.gt()
        ids = partition(m, shape=g.shape)
        regions.extend(
            dict(dataset=s.dataset, image=s.key.as_posix(), **r) for r in region_counts(ids, g)
        )
        objects.extend(
            dict(dataset=s.dataset, image=s.key.as_posix(), **r) for r in components(m, g, q)
        )
    if regions:
        write(args.out / "regions.csv", regions)
    if objects:
        write(args.out / "components.csv", objects)


def distances(args):
    records = samples(args.root, args.protocol, "SOS")
    keys = sorted({r.unit for r in records})
    weights = load_draws(Path(args.protocol) / "SOS_draws.csv", keys)
    summary = {}
    for op in ("base", "mean"):

        def stream():
            for sample in records:
                s = compute(sample, sample.load_score(args.provider), args.masks, op, "small")
                yield (
                    sample.unit,
                    sample.key.name,
                    s,
                    sample.gt(),
                    sample.gt("instance_ood"),
                    sample.gt("depth_ood"),
                )

        rows, th, share = sos_counts(stream())
        for row in rows:
            row.update(variant=op, threshold=th, boundary_share=share)
        write(args.out / f"{op}_objects.csv", rows)
        summary[op] = distance_summary(rows, {op: share}, weights, keys)
    data = []
    for band in BANDS:
        a, b = summary["base"][band], summary["mean"][band]
        lo, hi = interval(b["draws"] - a["draws"])
        data.append(
            dict(
                band=band,
                base=a["recall"],
                mean=b["recall"],
                delta=b["recall"] - a["recall"],
                low=lo,
                high=hi,
                objects=a["objects"],
                views=a["observations"],
            )
        )
    write(args.out / "distance.csv", data)
