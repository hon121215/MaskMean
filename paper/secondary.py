"""Secondary diagnostics reported in the results text."""

import numpy as np

from maskmean.bootstrap import load_draws
from maskmean.io import PRIMARY, PROVIDERS, write
from maskmean.risk import risk_auc

from .tables import ROOT, index, pooled, rows


def dispersion():
    mixed = rows("sos_mixed")
    keys = sorted({r["sequence"] for r in mixed})
    draws = load_draws(ROOT / "protocol/SOS_draws.csv", keys)
    risk = []
    for m in PROVIDERS:
        r = risk_auc([r for r in mixed if r["provider"] == m], keys, draws)
        np.testing.assert_equal(r["regions"], 398)
        risk.append(dict(provider=m, **r))
    return risk


def secondary(out):
    write(out / "sos_dispersion.csv", dispersion())
    shifts = []
    fs = rows("fs_mixed")
    for m in PROVIDERS:
        big = [r for r in fs if r["provider"] == m and float(r["relative_area"]) > 0.01]
        for lo, hi in ((0, 0.1), (0.9, 1)):
            group = [r for r in big if lo < int(r["nA"]) / (int(r["nA"]) + int(r["nN"])) <= hi]
            values = np.array([float(r["anomaly_shift_z"]) for r in group])
            shifts.append(
                dict(
                    provider=m,
                    min_exclusive=lo,
                    max_inclusive=hi,
                    n=len(group),
                    lower=int((values < 0).sum()),
                    median=np.median(values),
                    with_void=sum(int(r["n_void"]) > 0 for r in group),
                )
            )
    write(out / "fs_shifts.csv", shifts)
    methods = []
    for name, field in [
        ("generator_performance", "config"),
        ("spatial", "method"),
        ("FPR95_tie_diagnostics", "method"),
    ]:
        records = rows(name)
        for m in PROVIDERS:
            for tag in sorted({r[field] for r in records}):
                selected = [r for r in records if (r["provider"], r[field]) == (m, tag)]
                if len(selected) != 4:
                    raise ValueError("Expected four datasets per generator or control")
                ap, fpr = pooled(selected)
                methods.append(dict(provider=m, method=tag, AP=ap, FPR95=fpr))
    write(out / "sensitivity.csv", methods)
    per_image = index("cross_image_AP_per_image", "provider", "dataset", "method", "image")
    loo = rows("leave_one_image_out")
    variability = []
    for m in PROVIDERS:
        for d in PRIMARY:
            delta = [
                float(per_image[m, d, "mean", im]["AP_within_image"])
                - float(r["AP_within_image"])
                for (provider, dataset, op, im), r in per_image.items()
                if (provider, dataset, op) == (m, d, "base")
            ]
            leave = [
                float(r["AP_delta"]) for r in loo if r["provider"] == m and r["dataset"] == d
            ]
            variability.append(
                dict(
                    provider=m,
                    dataset=d,
                    n=len(delta),
                    improved=sum(x > 0 for x in delta),
                    mean=np.mean(delta),
                    sd=np.std(delta, ddof=1),
                    median=np.median(delta),
                    loo_min=min(leave),
                    loo_max=max(leave),
                )
            )
    write(out / "image_variability.csv", variability)
    components = rows("assignment_geometry_components")
    groups = []
    for d in PRIMARY:
        for rule in ("raw", "small", "large", "quality"):
            data = [r for r in components if (r["dataset"], r["rule"]) == (d, rule)]
            for lo, hi in [(0, 1), (0, 0.001), (0.001, 0.01), (0.01, 1)]:
                group = [r for r in data if lo < float(r["relative_area"]) <= hi]
                if not group:
                    continue
                f = [
                    float(r["boundary_f1_valid"])
                    for r in group
                    if r["boundary_f1_valid"] and np.isfinite(float(r["boundary_f1_valid"]))
                ]
                groups.append(
                    dict(
                        dataset=d,
                        rule=rule,
                        min_exclusive=lo,
                        max_inclusive=hi,
                        n=len(group),
                        covered=np.mean([float(r["coverage"]) for r in group]),
                        overlapping=np.mean([float(r["overlap_fraction"]) for r in group]),
                        eligible=len(f),
                        boundary_F1=np.mean(f) if f else "",
                    )
                )
    write(out / "component_summary.csv", groups)
