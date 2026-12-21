"""Audit primary/SOS reruns and draw analytical figures from the local experiment."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from maskmean.diagnostics import fraction_histogram, region_counts
from maskmean.io import PRIMARY, PROVIDERS, read, samples, write

from .analysis import figure4, figure5, figure6, image_curves
from .reproduce import verify_files
from .secondary import dispersion
from .tables import ROOT, distance, rows, table3


def keyed(records, fields):
    result = {}
    for r in records:
        key = tuple(r[k] for k in fields)
        if key in result:
            raise ValueError(f"Duplicate record: {key}")
        result[key] = r
    return result


def pooled(folder, sos=False):
    """Use the actual output, never a previously generated differences file."""
    fields = ("provider", "dataset", "operator")
    measured = keyed(read(folder / "pooled.csv"), fields)
    source = "sos_point_and_threshold_check" if sos else "FPR95_tie_diagnostics"
    expected = {
        (r["provider"], r.get("dataset", "SOS"), r["method"].replace("MaskMean", "mean")): r
        for r in rows(source)
        if r["method"] in ("base", "mean", "MaskMean")
    }
    if measured.keys() != expected.keys():
        raise ValueError(f"Incomplete or unexpected model/dataset pairs under {folder}")
    for key, r in measured.items():
        if (r["masks"], r["order"], r["shift"]) != ("h32", "small", "False"):
            raise ValueError(f"Wrong configuration for {key}")
        actual = [float(r[k]) for k in ("AP", "FPR95", "recall", "unique")]
        target = [float(expected[key][k]) for k in ("AP", "FPR95", "recall", "unique")]
        yield "/".join(key), actual, target


def decomposed(folder):
    current = keyed(read(folder / "decomposition.csv"), ("dataset", "provider"))
    fields = ("base", "mean", "delta_W", "delta_C_A", "delta_C_N", "delta_AP")
    for label, _, expected in table3():
        row = current.pop(tuple(label.split("/")))
        actual = [float(row[k]) for k in fields]
        if abs(sum(actual[2:5]) - actual[5]) > 1e-7:
            raise ArithmeticError(f"AP decomposition does not close for {label}")
        yield "decomposition/" + label, actual, expected
    if current:
        raise ValueError("Unexpected decomposition records")


def per_image(folder):
    """Verify every positive image rather than relying only on pooled cancellations."""
    ref = keyed(rows("cross_image_AP_per_image"), ("provider", "dataset", "method", "image"))
    fields = (
        "AP_within_image",
        "positive_pixel_weight",
        "weighted_within_contribution",
        "other_anomaly_contribution",
        "other_normal_contribution",
        "pooled_AP_contribution",
    )
    for model in PROVIDERS:
        for ds in PRIMARY:
            for op in ("base", "mean"):
                obs = read(folder / model / ds / (op + "_attribution.csv"))
                target = []
                for row in obs:
                    key = (model, ds, op, Path(row["image"]).name)
                    if key not in ref:
                        raise ValueError(f"Unexpected or repeated image attribution {key}")
                    target.append(ref.pop(key))
                yield (
                    f"image attribution/{model}/{ds}/{op}",
                    [[float(r[k]) for k in fields] for r in obs],
                    [[float(r[k]) for k in fields] for r in target],
                )
    if ref:
        raise ValueError(f"Missing image attribution {next(iter(ref))}")


def by_distance(folder):
    observed = {}
    for model in PROVIDERS:
        for key, r in keyed(read(folder / model / "distance.csv"), ("band",)).items():
            observed[model, key[0]] = r
    fields = ("base", "mean", "delta", "low", "high", "objects", "views")
    for r in distance():
        key = r["provider"], r["band"]
        row = observed.pop(key)
        yield (
            "distance/" + "/".join(key),
            [float(row[k]) for k in fields],
            [r[k] for k in fields],
        )
    if observed:
        raise ValueError("Unexpected distance bands")


def fresh_panels(root, primary):
    fs = {}
    for op, key in (("base", "Base"), ("mean", "MaskMean")):
        path = primary / "rba" / "FS_Static" / f"{op}_image7.npz"
        with np.load(path, allow_pickle=False) as z:
            fs[key] = image_curves(
                {k: z[k] for k in ("counts", "a", "b", "c", "d")}, int(z["total_pos"].item())
            )
    histograms = []
    curves = {}
    for ds in PRIMARY:
        regions = []
        for sample in samples(root, ROOT / "protocol", ds):
            g = sample.gt()
            ids = sample.region_ids("h32", shape=g.shape)
            regions.extend(region_counts(ids, g))
        histograms.append(fraction_histogram(regions))
        for model in PROVIDERS:
            for op in ("base", "mean"):
                path = primary / model / ds / (op + "_curve.csv")
                raw = read(path)
                grid = [float(row["target_recall"]) for row in raw]
                np.testing.assert_allclose(
                    grid, np.arange(1800, 2001) / 2000, atol=1e-10, rtol=0
                )
                fields = ("achieved_recall", "precision", "FPR", "threshold")
                arr = np.array([[float(r[k]) for k in fields] for r in raw])
                if np.any(np.diff(arr[:, 0]) < 0) or np.any(arr[:, 0] + 1e-12 < grid):
                    raise ValueError(f"Invalid recall in {path}")
                curves[model, ds, op] = arr
    mat = np.array(histograms)[:, :, :2]
    if np.any(mat.sum(axis=1) == 0):
        raise ValueError("No evaluable regions or positive pixels in a dataset")
    return fs, 100 * mat / mat.sum(axis=1, keepdims=True), curves


def metric_rows(pairs, tolerance):
    """Distinguish printed AP/FPR/recall from raw score cardinality."""
    for label, current, original in pairs:
        provider, dataset, operator = label.split("/")
        for name, places, observed, target in zip(
            ("AP", "FPR95", "recall", "unique"), (2, 2, 3, 0), current, original, strict=True
        ):
            if not (np.isfinite(observed) and np.isfinite(target)):
                raise ValueError(f"Invalid {name} for {label}")
            yield dict(
                provider=provider,
                dataset=dataset,
                operator=operator,
                metric=name,
                local=observed,
                reference=target,
                delta=observed - target,
                unit="scores" if name == "unique" else "pp",
                decimals=places,
                display_match=f"{observed:.{places}f}" == f"{target:.{places}f}",
                outside_tolerance=abs(observed - target) > tolerance,
            )


def check(args):
    verify_files()
    primary = list(pooled(args.primary))
    sos = list(pooled(args.sos, sos=True)) if args.sos else []
    checks = primary + list(decomposed(args.primary))
    checks.extend(per_image(args.primary))
    checks.extend(sos)
    if args.distance:
        checks.extend(by_distance(args.distance))
    if args.risk:
        for row in dispersion():
            model = row["provider"]
            path = args.risk / model / "dispersion.json"
            data = json.loads(path.read_text())
            checks.append(
                (
                    "SOS dispersion/" + model,
                    [data[k] for k in row if k != "provider"],
                    [float(row[k]) for k in row if k != "provider"],
                )
            )
    if args.root:
        fs, fractions, curves = fresh_panels(args.root, args.primary)
        for key, ref in figure4().items():
            checks.append(("FS7/" + key, list(fs[key][-1].values()), list(ref[-1].values())))
            for i, label in enumerate(("recall", "image_precision", "pooled_precision")):
                checks.append((f"FS7/{key}/{label}", fs[key][i], ref[i]))
        checks.append(("region fractions", fractions, figure5()))
        for key, expected in figure6().items():
            checks.append(("curve/" + "/".join(key), curves[key], expected))
        if args.plots:
            from .figures import plot

            args.out.mkdir(parents=True, exist_ok=True)
            plot(args.out, panels=(fs, fractions, curves))

    report = []
    for label, measured, expected in checks:
        a, b = np.asarray(measured, float), np.asarray(expected, float)
        if not a.size or not b.size or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(f"Missing or invalid numeric data for {label}")
        if a.shape != b.shape and label.startswith("FS7/"):
            # A different number of score levels changes the staircase length.
            # Report the mismatch and still save every other comparison.
            report.append(
                dict(
                    comparison=label,
                    values=a.size,
                    max_abs_difference="different curve lengths",
                    outside_tolerance=max(a.size, b.size),
                )
            )
            continue
        if a.shape != b.shape:
            raise ValueError(f"Wrong dimensions for {label}: {a.shape} vs {b.shape}")
        diff = np.abs(a - b)
        report.append(
            dict(
                comparison=label,
                values=a.size,
                max_abs_difference=float(diff.max()),
                outside_tolerance=int((diff > args.atol).sum()),
            )
        )
    write(args.out / "run_check.csv", report)
    n = sum(r["outside_tolerance"] for r in report)
    metrics = list(metric_rows(primary + sos, args.atol))
    write(args.out / "metric_differences.csv", metrics)
    display = [r for r in metrics if r["metric"] in ("AP", "FPR95")]
    matched = sum(r["display_match"] for r in display)
    coords = sum(r["outside_tolerance"] for r in report if r["comparison"].startswith("curve/"))
    status = dict(
        status="different" if n else "match",
        atol=args.atol,
        comparisons=len(report),
        outside_tolerance=n,
        high_recall_coordinates_outside_tolerance=coords,
        ap_fpr95_matched_2dp=matched,
        ap_fpr95_total=len(display),
    )
    (args.out / "summary.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf8")
    print(f"Audit completed. {len(report)} comparisons, {n} values outside atol={args.atol:g}.")
    print(f"AP and FPR95 at two decimals: {matched}/{len(display)} match.")
    if n:
        print(
            f"Numerical differences include {coords} high-recall coordinates. "
            "Review metric_differences.csv and run_check.csv. "
            "Exit 1 indicates a completed comparison with differences."
        )
    print(f"Output: {args.out}")
    return n


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--primary", type=Path, required=True)
    p.add_argument("--sos", type=Path)
    p.add_argument("--distance", type=Path)
    p.add_argument("--risk", type=Path)
    p.add_argument(
        "--root", type=Path, help="Check Figures 4–6 using local SAM masks and labels"
    )
    p.add_argument("--out", type=Path, default=Path("runs/audit"))
    p.add_argument("--plots", action="store_true")
    p.add_argument("--atol", type=float, default=1e-7)
    args = p.parse_args()
    if args.plots and not args.root:
        p.error("--plots requires --root")
    if not np.isfinite(args.atol) or args.atol < 0:
        p.error("--atol must be finite and nonnegative")
    # Never leave a successful status behind when rechecking a directory.
    try:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "summary.json").unlink(missing_ok=True)
        return int(check(args) > 0)
    except (
        OSError,
        ValueError,
        LookupError,
        ArithmeticError,
        AssertionError,
        RuntimeError,
    ) as exc:
        print(f"Audit incomplete: {exc}. Check the inputs and stage outputs.", file=sys.stderr)
        return 2
    except Exception:
        # Keep diagnostic tracebacks, but reserve exit 1 for a completed audit.
        import traceback

        traceback.print_exc()
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
