"""Rebuild paired differences from anonymized, metric-only bootstrap draws."""

from pathlib import Path

import numpy as np

from maskmean.bootstrap import interval
from maskmean.io import PRIMARY, PROVIDERS, read

DATA = Path(__file__).resolve().parents[1] / "results"
METRICS = ("AP", "FPR95")


def rebuild(data=DATA):
    """Return primary (exact and binned) and SOS (sequence) intervals in pp."""
    primary = []
    sos = []
    expected = set()
    with np.load(data / "paired_draws.npz", allow_pickle=False) as bank:

        def draws(model, dataset, comparator, mode):
            key = "__".join([model, dataset, comparator, mode])
            expected.add(key)
            arr = bank[key]
            if arr.shape != (2000, 2) or arr.dtype.kind != "f":
                raise ValueError(f"Invalid paired differences in {key}")
            return arr

        for m in PROVIDERS:
            for comp in ("base", "gaussian_sigma1") if m == "uem_dd" else ("base",):
                by_dataset = {}
                for mode in ("exact", "approx"):
                    parts = [draws(m, ds, comp, mode) for ds in PRIMARY]
                    # Average corresponding draws, never the four CI endpoints.
                    for ds, arr in zip((*PRIMARY, "Average"), [*parts, np.mean(parts, axis=0)]):
                        for metric, (lo, hi) in zip(METRICS, interval(arr).T):
                            entry = by_dataset.setdefault(
                                (ds, metric),
                                dict(provider=m, dataset=ds, comparator=comp, metric=metric),
                            )
                            entry[mode + "_low"] = lo
                            entry[mode + "_high"] = hi
                primary.extend(by_dataset.values())
            bounds = interval(draws(m, "SOS", "base", "exact"))
            for metric, (lo, hi) in zip(METRICS, bounds.T):
                sos.append(dict(provider=m, metric=metric, low=lo, high=hi))
        if expected != set(bank.files):
            raise ValueError("Unexpected comparisons in the paired archive")

    def validate(rows, reference, keys, fields):
        ref = {tuple(r[k] for k in keys): r for r in reference}
        if len(rows) != len(ref) or len(ref) != len(reference):
            raise ValueError("Incomplete or duplicated interval records")
        for r in rows:
            key = tuple(r[k] for k in keys)
            row = ref.pop(key)
            for k in fields:
                if abs(r[k] - float(row[k])) > 1e-8:
                    raise ArithmeticError(f"Interval mismatch for {key}, {k}")

    validate(
        primary,
        read(data / "exact_paired_bootstrap.csv"),
        ("provider", "dataset", "comparator", "metric"),
        ("exact_low", "exact_high", "approx_low", "approx_high"),
    )
    validate(
        sos,
        [
            r
            for r in read(data / "sos_external_clustered.csv")
            if r["variant"] == "MaskMean_minus_base"
        ],
        ("provider", "metric"),
        ("low", "high"),
    )
    return primary, sos


def comparison_intervals(data=DATA):
    """Matched RbA contrasts and RoadAnomaly transfer, point followed by draws."""
    from .matched import paired

    matched, transfer = [], []
    with np.load(data / "comparison_draws.npz", allow_pickle=False) as archive:
        expected = {f"rba__{d}" for d in PRIMARY} | {"pos__RA", "flowclas_release__RA"}
        if set(archive.files) != expected:
            raise ValueError("Incomplete comparison archive")
        for ds in PRIMARY:
            # Order follows paper.matched.changes: automatic/mean, automatic/add,
            # guided/mean, guided/add, then the full guided predictor.
            matrix = archive["rba__" + ds]
            if matrix.shape != (5, 2001, 2) or not np.isfinite(matrix).all():
                raise ValueError(f"Invalid matched scores for {ds}")
            matched.append(matrix)
        for record in read(data / "transfer.csv"):
            model = record["model"]
            matrix = archive[model + "__RA"]
            if matrix.shape != (2001, 2) or not np.isfinite(matrix).all():
                raise ValueError(f"Invalid transfer scores for {model}")
            for i, k in enumerate(METRICS):
                lo, hi = interval(matrix[1:, i])
                delta = matrix[0, i]
                ref = [float(record["d" + k + suffix]) for suffix in ("", "_95_lo", "_95_hi")]
                np.testing.assert_allclose([delta, lo, hi], ref, atol=1e-8, rtol=0)
                transfer.append(dict(model=model, metric=k, delta=delta, low=lo, high=hi))
    output = paired(matched)
    fields = ("dataset", "contrast", "metric")
    ref = {tuple(r[k] for k in fields): r for r in read(data / "matched_2x2_exact_CI.csv")}
    if len(output) != 70 or len(transfer) != 4:
        raise ValueError("Missing matched or transfer contrast")
    for row in output:
        check = ref.pop(tuple(row[k] for k in fields))
        for k in ("delta", "low", "high", "draws"):
            np.testing.assert_allclose(row[k], float(check[k]), atol=1e-8, rtol=0)
    if ref:
        raise ValueError("Unexpected matched contrasts")
    return output, transfer
