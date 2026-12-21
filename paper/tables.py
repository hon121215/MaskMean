"""Tabulate archived observations at full precision before comparing with printed cells."""

from pathlib import Path

import numpy as np

from maskmean.bootstrap import interval, load_draws
from maskmean.diagnostics import BANDS, distance_summary
from maskmean.evaluation import summarize
from maskmean.io import PRIMARY, PROVIDERS, read

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results"
METRICS = ("AP", "FPR95")
SETS = (*PRIMARY, "Average")
MATCHED = (
    "auto_small_mean",
    "auto_small_add",
    "guided_small_mean",
    "guided_small_add",
    "guided_official",
    "dense_native_instance_only",
    "dense_native_guided_fusion",
)


def rows(name):
    return read(DATA / (name + ".csv"))


def index(name, *keys):
    values = rows(name)
    mapping = {tuple(r[k] for k in keys): r for r in values}
    if len(mapping) != len(values):
        raise ValueError(f"Duplicate keys in {name}")
    return mapping


def nums(row, keys=METRICS):
    return [float(row[k]) for k in keys]


def pooled(records):
    return np.mean([nums(r) for r in records], axis=0).tolist()


def identifiers(names, metrics):
    return [f"{d}_{m}" for d in names for m in metrics]


def table1and7():
    data = index("FPR95_tie_diagnostics", "provider", "dataset", "method")
    t1, t7 = [], []
    for m in PROVIDERS:
        for op in ("base", "mean"):
            values = [data[m, d, op] for d in PRIMARY]
            line = [x for row in values for x in nums(row, (*METRICS, "recall"))]
            t1.append((f"{m}/{op}", "pooled scores", line + pooled(values)))
    for d in PRIMARY:
        for op in ("base", "mean"):
            t7.append(
                (
                    f"{d}/{op}",
                    "pooled scores",
                    [int(data[m, d, op]["unique"]) for m in PROVIDERS],
                )
            )
    return t1, t7


def table2():
    slic = index("slic1000_metrics", "model", "dataset")
    if set(slic) != {(m, d) for m in PROVIDERS for d in PRIMARY}:
        raise ValueError("SLIC-1000 needs every provider and primary dataset")
    for (_, d), row in slic.items():
        if (
            row["method"] != "slic_1000"
            or int(row["n_images"]) != (10, 30, 30, 60)[PRIMARY.index(d)]
        ):
            raise ValueError("Invalid SLIC-1000 control or sample count")
    region = index("regional_operators", "provider", "dataset", "method")
    overlap = index("assignment_detection_exact_archived", "provider", "dataset", "method")
    spatial = index("spatial", "provider", "dataset", "method")
    for op in (
        "mean",
        "gaussian",
        "slic",
        "slic_covered",
        "add",
        "median",
        "maximum",
        "q75",
        "q90",
        "blend_0.25",
        "blend_0.5",
        "blend_0.75",
        "flowclas_mode20_fixed_regions",
        "h_large",
        "h_quality",
    ):
        line = []
        sources = []
        for m in PROVIDERS:
            if op == "slic":
                pair = pooled([slic[m, d] for d in PRIMARY])
                source = "slic1000_metrics.csv"
            elif op in ("gaussian", "add", "slic_covered"):
                pair = pooled([spatial[m, d, op] for d in PRIMARY])
                source = "dataset scores"
            else:
                data = overlap if op.startswith("h_") else region
                pair = pooled([data[m, d, op] for d in PRIMARY])
                source = "dataset scores"
            line.extend(pair)
            sources.append(source)
        yield op, "/".join(sources), line


def table3():
    stats = rows("cross_image_AP_per_image")
    for d in PRIMARY:
        for m in PROVIDERS:
            base, mm = [
                summarize(
                    [
                        r
                        for r in stats
                        if (r["dataset"], r["provider"], r["method"]) == (d, m, k)
                    ]
                )
                for k in ("base", "mean")
            ]
            yield (
                f"{d}/{m}",
                "per-image contributions",
                [
                    base["image_AP"],
                    mm["image_AP"],
                    *(mm[k] - base[k] for k in ("W", "C_A", "C_N", "AP")),
                ],
            )


def table4():
    matches = index("matched_ugains_dense", "method", "dataset")
    printed = index("reported_only", "configuration", "provider", "dataset")
    for name in MATCHED:
        values = [matches[name, d] for d in PRIMARY]
        yield name, "dataset scores", [v for row in values for v in nums(row)] + pooled(values)
    nls = index("nls", "method", "dataset")
    for name, key in (("nls_mean", "ugains_maskmean"), ("nls_ugains", "ugains_released")):
        values = [nls[key, d] for d in PRIMARY]
        yield name, "dataset scores", [v for row in values for v in nums(row)] + pooled(values)
    yield (
        "s2m",
        "published AuPRC/FPR95",
        [v for d in PRIMARY[:2] for v in nums(printed["s2m", "rpl_corocl", d])],
    )
    for r in rows("transfer"):
        yield (
            r["model"],
            "RA paired comparison",
            nums(r, ("AP_reference", "AP_method", "FPR95_reference", "FPR95_method")),
        )


def timing(records):
    times = [float(r["total_s"]) for r in records]
    return [
        *np.percentile(times, [50, 95]),
        *(
            max(float(r[k]) for r in records) / 1024
            for k in ("max_allocated_mib", "max_reserved_mib")
        ),
    ]


def table5():
    fresh = rows("timing_all_fresh")
    base = index("FPR95_tie_diagnostics", "provider", "dataset", "method")
    gen = index("generator_performance", "provider", "dataset", "config")
    for m in PROVIDERS:
        for tag in ("base", "h32", "mobile"):
            acc = pooled([(base if tag == "base" else gen)[m, d, tag] for d in PRIMARY])
            runs = [r for r in fresh if (r["provider"], r["method"]) == (m, tag)]
            if (
                len(runs) != 36
                or len({(r["dataset"], r["image"], r["repeat"]) for r in runs}) != 36
            ):
                raise ValueError("Expected 36 timing measurements")
            yield f"{m}/{tag}", "dataset scores and 36 runs", acc + timing(runs)
    ref = index("matched_ugains_dense", "method", "dataset")
    reference = nums(
        rows("separate_timing")[0],
        ("median_total_s", "p95_total_s", "peak_allocated_GiB", "peak_reserved_GiB"),
    )
    measured = rows("ugains_separate_runs")
    if (
        len(measured) != 36
        or len({(r["dataset"], r["image"], r["repeat"]) for r in measured}) != 36
    ):
        raise ValueError("Expected 36 separate UGainS measurements")
    latency = timing(measured)
    np.testing.assert_allclose(latency, reference, atol=1e-8, rtol=0)
    yield (
        "rba/ugains",
        "dataset scores and separate timing runs",
        pooled([ref["guided_official", d] for d in PRIMARY]) + latency,
    )


def distance():
    views = rows("sos_objects")
    info = index("sos_thresholds", "model", "variant")
    keys = sorted({r["sequence"] for r in views})
    weights = load_draws(ROOT / "protocol/SOS_draws.csv", keys)
    for m in PROVIDERS:
        variants = {}
        for op in ("base", "MaskMean"):
            group = [r for r in views if (r["model"], r["variant"]) == (m, op)]
            if len(group) != 259:
                raise ValueError("Expected 259 views in the SOS split")
            share = float(info[m, op]["tie_fraction_at_exact_1pct"])
            variants[op] = distance_summary(group, {op: share}, weights, keys)
        for b in BANDS:
            a = variants["base"][b]
            z = variants["MaskMean"][b]
            lo, hi = interval(z["draws"] - a["draws"])
            yield dict(
                provider=m,
                band=b,
                objects=a["objects"],
                views=a["observations"],
                median_area=a["median_area"],
                base=a["recall"],
                mean=z["recall"],
                delta=z["recall"] - a["recall"],
                low=lo,
                high=hi,
            )


def table6(summary, sos_ci=None):
    if sos_ci is None:
        from .intervals import rebuild

        _, sos_ci = rebuild()
    limits = {(r["provider"], r["metric"]): (r["low"], r["high"]) for r in sos_ci}
    stats = index("sos_external_clustered", "provider", "variant", "metric")
    sos = index("sos_point_and_threshold_check", "provider", "method")
    for m in PROVIDERS:
        for k in METRICS:
            a, z = [float(sos[m, op][k]) for op in ("base", "MaskMean")]
            diff = float(stats[m, "MaskMean_minus_base", k]["score"])
            lo, hi = limits[m, k]
            np.testing.assert_allclose(diff, z - a, atol=1e-8)
            yield f"{m}/{k}", "pooled scores and paired sequence draws", [a, z, z - a, lo, hi]
    for m in PROVIDERS:
        attained = [float(sos[m, op]["recall"]) for op in ("base", "MaskMean")]
        yield (
            f"{m}/recall",
            "thresholds and object counts",
            attained + [r["delta"] for r in summary if r["provider"] == m],
        )


def tables(summary, sos_ci=None):
    first, last = table1and7()
    return [
        first,
        list(table2()),
        list(table3()),
        list(table4()),
        list(table5()),
        list(table6(summary, sos_ci)),
        last,
    ]


def column_names(n, i):
    if n == 1:
        return identifiers(PRIMARY, (*METRICS, "recall")) + identifiers(["Average"], METRICS)
    if n == 2:
        return identifiers(PROVIDERS, METRICS)
    if n == 3:
        return ["image_AP_base", "image_AP_mean", "delta_W", "delta_CA", "delta_CN", "delta_AP"]
    if n == 4:
        if i < 9:
            return identifiers(SETS, METRICS)
        if i == 9:
            return identifiers(PRIMARY[:2], ("AuPRC", "FPR95"))
        return ["RA_base_AP", "RA_mean_AP", "RA_base_FPR95", "RA_mean_FPR95"]
    if n == 5:
        return ["AP", "FPR95", "median_s", "p95_s", "peak_alloc_GiB", "peak_reserved_GiB"]
    if n == 6:
        return (
            ["base", "mean", "delta", "low", "high"]
            if i < 8
            else ["base_recall", "mean_recall", "delta_far", "delta_middle", "delta_near"]
        )
    return PROVIDERS
