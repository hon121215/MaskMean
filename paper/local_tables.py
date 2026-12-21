"""Assemble Tables 1–7 from a full local run. Only S2M uses external values."""

import argparse
import json
from pathlib import Path

import numpy as np

from maskmean.diagnostics import BANDS
from maskmean.io import PRIMARY, PROVIDERS, read, write

from .check_run import keyed
from .tables import METRICS, ROOT, column_names, nums, pooled, timing


def comparison(values):
    return [x for row in values for x in nums(row)] + pooled(values)


def collect(base):
    """Missing inputs must fail rather than silently using paper values."""
    main = keyed(read(base / "primary/pooled.csv"), ("provider", "dataset", "operator"))
    held = keyed(read(base / "sos/pooled.csv"), ("provider", "operator"))
    for row in [*main.values(), *held.values()]:
        if (row["masks"], row["order"], row["shift"]) != ("h32", "small", "False"):
            raise ValueError("Expected the fixed small-first configuration")
    results = {i: [] for i in range(1, 8)}
    for m in PROVIDERS:
        for op in ("base", "mean"):
            group = [main[m, ds, op] for ds in PRIMARY]
            vals = [x for r in group for x in nums(r, (*METRICS, "recall"))]
            results[1].append((f"{m}/{op}", vals + pooled(group)))
    for ds in PRIMARY:
        for op in ("base", "mean"):
            results[7].append(
                (f"{ds}/{op}", [int(main[m, ds, op]["unique"]) for m in PROVIDERS])
            )
    fields = ("base", "mean", "delta_W", "delta_C_A", "delta_C_N", "delta_AP")
    dec = keyed(read(base / "primary/decomposition.csv"), ("dataset", "provider"))
    for ds in PRIMARY:
        for m in PROVIDERS:
            results[3].append((f"{ds}/{m}", nums(dec[ds, m], fields)))

    suites = {}
    for name in ("spatial", "operators", "overlap", "matched", "transfer", "sensitivity"):
        suites[name] = keyed(
            read(base / name / "scores.csv"), ("provider", "case", "operator", "dataset")
        )

    def splits(suite, m, case, op):
        return [suites[suite][m, case, op, d] for d in PRIMARY]

    controls = [
        ("mean", "operators", "operators", "mean"),
        ("gaussian", "spatial", "filters", "gaussian"),
        ("slic", "spatial", "filters", "slic"),
        ("slic_covered", "spatial", "filters", "slic_covered"),
        ("add", "spatial", "addition", "add64"),
        *(
            (op, "operators", "operators", op)
            for op in (
                "median",
                "maximum",
                "q75",
                "q90",
                "blend_0.25",
                "blend_0.5",
                "blend_0.75",
            )
        ),
        ("flowclas_mode20_fixed_regions", "operators", "operators", "mode20"),
        ("h_large", "overlap", "large", "mean"),
        ("h_quality", "overlap", "quality", "mean"),
    ]
    for label, suite, case, op in controls:
        values = [x for m in PROVIDERS for x in pooled(splits(suite, m, case, op))]
        results[2].append((label, values))

    for name, m, case, op in [
        ("auto_small_mean", "rba", "h32", "mean"),
        ("auto_small_add", "rba", "h32", "add"),
        ("guided_small_mean", "rba", "guided", "mean"),
        ("guided_small_add", "rba", "guided", "add"),
        ("guided_official", "ugains_rba", "ugains_rba", "base"),
        ("dense_native_instance_only", "rba", "reconstructions", "dense"),
        ("dense_native_guided_fusion", "rba", "reconstructions", "fused"),
        ("nls_mean", "nls", "nls", "mean64"),
        ("nls_ugains", "ugains_nls", "ugains_nls", "base"),
    ]:
        results[4].append((name, comparison(splits("matched", m, case, op))))
    external = keyed(read(ROOT / "results/reported_only.csv"), ("dataset",))
    results[4].append(("s2m", [v for ds in PRIMARY[:2] for v in nums(external[ds,])]))
    for m in ("pos", "flowclas"):
        values = [
            float(suites["transfer"][m, "transfer", op, "RA"][k])
            for k in METRICS
            for op in ("base", "mean")
        ]
        results[4].append(("pos" if m == "pos" else "flowclas_release", values))

    expected_timings = set()
    split = read(ROOT / "protocol/primary.csv")
    for ds in PRIMARY:
        keys = [r["image"] for r in split if r["dataset"] == ds]
        for i in np.linspace(0, len(keys) - 1, 3, dtype=int):
            expected_timings.update((ds, keys[i], str(j)) for j in range(3))
    pairs = [(m, t) for m in PROVIDERS for t in ("base", "h32", "mobile")] + [("rba", "ugains")]
    for m, tag in pairs:
        records = read(base / "timing" / m / tag / "timings.csv")
        runs = keyed(records, ("dataset", "image", "repeat"))
        if runs.keys() != expected_timings or any(
            (r["provider"], r["method"]) != (m, tag) for r in records
        ):
            raise ValueError(f"Expected 36 measurements for {m}/{tag}")
        if tag == "ugains":
            scores = splits("matched", "ugains_rba", "ugains_rba", "base")
        elif tag == "base":
            scores = [main[m, ds, "base"] for ds in PRIMARY]
        else:
            scores = splits("sensitivity", m, tag, "mean")
        results[5].append((f"{m}/{tag}", pooled(scores) + timing(records)))

    ci = keyed(read(base / "sos/intervals.csv"), ("provider", "dataset", "metric"))
    for m in PROVIDERS:
        for metric in METRICS:
            a, b = (float(held[m, op][metric]) for op in ("base", "mean"))
            lo, hi = nums(ci[m, "SOS", metric], ("low", "high"))
            results[6].append((f"{m}/{metric}", [a, b, b - a, lo, hi]))
    for m in PROVIDERS:
        records = keyed(read(base / "distance" / m / "distance.csv"), ("band",))
        vals = [float(held[m, op]["recall"]) for op in ("base", "mean")]
        results[6].append((f"{m}/recall", vals + [float(records[b,]["delta"]) for b in BANDS]))
    return results


def report(tables, out):
    """Use the manuscript only as comparison targets and display precision."""
    ref = json.loads((ROOT / "tests/paper.json").read_text())
    cells = []
    for n in range(1, 8):
        wide = []
        for i, ((label, values), target) in enumerate(zip(tables[n], ref[str(n)], strict=True)):
            item = dict(row=label)
            for col, val, original in zip(column_names(n, i), values, target, strict=True):
                if not np.isfinite(val):
                    raise ValueError(f"Non-finite result for {n}, {label}, {col}")
                text = f"{val:.{len(original.partition('.')[2])}f}"
                kind = "experiment"
                if n == 4 and label == "s2m":
                    kind = "published"
                if n == 5 and col not in METRICS:
                    kind = "hardware"
                cells.append(
                    dict(
                        table=n,
                        row=label,
                        metric=col,
                        source=kind,
                        local=val,
                        printed=text,
                        paper=original,
                        difference=val - float(original),
                        match=text == original,
                    )
                )
                item[col] = text
            wide.append(item)
        keys = dict.fromkeys(k for row in wide for k in row)
        write(out / f"table{n}.csv", [{k: r.get(k, "") for k in keys} for r in wide])
    write(out / "comparison.csv", cells)
    for source in ("experiment", "hardware", "published"):
        chosen = [r for r in cells if r["source"] == source]
        print(
            f"{source}: {sum(r['match'] for r in chosen)}/{len(chosen)} match at printed precision"
        )
    return cells


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("runs/local_tables"))
    args = parser.parse_args()
    report(collect(args.runs), args.out)
