"""Cross-check archived observations and rebuild the plotted quantities."""

from collections import defaultdict

import numpy as np

from maskmean.bootstrap import load_draws
from maskmean.diagnostics import fraction_histogram
from maskmean.evaluation import contributions
from maskmean.io import PRIMARY, read

from .matched import audit
from .tables import DATA, ROOT, index, nums, rows


def check_protocol():
    primary = read(ROOT / "protocol/primary.csv")
    sos = read(ROOT / "protocol/sos.csv")
    for d, n in zip(PRIMARY, (10, 30, 30, 60)):
        keys = [r["image"] for r in primary if r["dataset"] == d]
        if len(keys) != n or len(set(keys)) != n:
            raise ValueError(f"Unexpected sample count for {d}")
        draws = load_draws(ROOT / ("protocol/" + d + "_draws.csv"), keys)
        np.testing.assert_equal(draws.shape, (2000, n))
    keys = sorted({r["sequence"] for r in sos})
    np.testing.assert_equal(len(keys), 20)
    for seq in keys:
        np.testing.assert_equal(len({r["image"] for r in sos if r["sequence"] == seq}), 10)
    np.testing.assert_equal(load_draws(ROOT / "protocol/SOS_draws.csv", keys).shape, (2000, 20))


def image_curves(v, total):
    """Recall uses image 7 in both panels. Precision uses either the image or the split."""
    a, b, c, d = (v[k] for k in "abcd")
    np.testing.assert_array_equal(a, v["counts"].cumsum())
    return (
        np.r_[0, 100 * a / a[-1]],
        100 * a / (a + b),
        100 * (a + c) / (a + b + c + d),
        contributions(**v, total_pos=total),
    )


def figure4():
    raw = index("cross_image_AP_per_image", "provider", "dataset", "image", "method")
    answer = {}
    with np.load(DATA / "fs7_counts.npz", allow_pickle=False) as z:
        im, total = map(int, z["anomaly_count"])
        for key, method in (("Base", "base"), ("MaskMean", "mean")):
            v = {k: z[key + "_" + k] for k in ("counts", "a", "b", "c", "d")}
            answer[key] = image_curves(v, total)
            np.testing.assert_equal(int(v["a"][-1]), im)
            stats = answer[key][-1]
            ref = raw["rba", "FS_Static", "7", method]
            np.testing.assert_allclose(list(stats.values()), nums(ref, stats.keys()), atol=1e-8)
    return answer


def figure5():
    data = rows("regions")
    blocks = []
    for d in PRIMARY:
        matrix = fraction_histogram([r for r in data if r["dataset"] == d])
        ref = [
            nums(r, ("regions", "abnormal_pixels", "normal_pixels"))
            for r in rows("region_anomaly_fraction")
            if r["dataset"] == d
        ]
        np.testing.assert_array_equal(matrix, ref)
        blocks.append(matrix)
    mat = np.array(blocks)
    np.testing.assert_equal(mat[:, :, 0].sum(), 9014)
    return 100 * mat[:, :, :2] / mat[:, :, :2].sum(axis=1, keepdims=True)


def figure6():
    raw = defaultdict(dict)
    metrics = index("FPR95_tie_diagnostics", "provider", "dataset", "method")
    for r in rows("high_recall_curves"):
        key = r["provider"], r["dataset"], r["method"]
        target = float(r["target_recall"])
        step = int(round(target * 2000))
        # The archived floating grid contains a near-duplicate and an exact 0.95.
        if step not in raw[key] or target == 0.95:
            raw[key][step] = nums(r, ("achieved_recall", "precision", "FPR", "threshold"))
    curves = {}
    for key, grid in raw.items():
        arr = np.array([grid[i] for i in range(1800, 2001)])
        np.testing.assert_allclose(
            100 * arr[100, [0, 2]], nums(metrics[key], ["recall", "FPR95"]), atol=1e-8
        )
        if (np.diff(arr[:, 0]) < 0).any():
            raise ArithmeticError("Non-monotone recall")
        curves[key] = arr
    np.testing.assert_equal(len(curves), 32)
    return curves


def checks(summary):
    check_protocol()
    met = index("FPR95_tie_diagnostics", "provider", "dataset", "method")
    changes = []
    reductions = []
    for name, _, values in summary[2]:
        d, m = name.split("/")
        b, z = (met[m, d, k] for k in ("base", "mean"))
        ap, fpr = np.subtract(nums(z), nums(b))
        np.testing.assert_allclose(values[-1], ap, atol=1e-8)
        reductions.append(100 * (1 - int(z["unique"]) / int(b["unique"])))
        changes.append((ap > 0, fpr < 0, ap * (values[1] - values[0]) < 0))
    gains, fewer, opposite = map(int, np.sum(changes, axis=0))
    np.testing.assert_array_equal([gains, fewer, opposite], [12, 16, 4])
    intervals = rows("exact_paired_bootstrap")
    np.testing.assert_equal(len(intervals), 50)
    for r in intervals:

        def spans(prefix):
            return float(r[prefix + "_low"]) <= 0 <= float(r[prefix + "_high"])

        if spans("exact") != spans("approx"):
            raise ArithmeticError("CI disagreement")
    comps = rows("assignment_geometry_components")
    iou = {
        op: float(
            np.mean(
                [
                    float(r["best_iou"])
                    for r in comps
                    if r["largest"] == "1" and r["dataset"] == "FS_Static" and r["rule"] == op
                ]
            )
        )
        for op in ("raw", "small", "large")
    }
    np.testing.assert_allclose(list(iou.values()), [0.953, 0.757, 0.876], atol=0.0005)
    info = figure4()
    figure5()
    figure6()
    return dict(
        AP_increases=gains,
        FPR95_decreases=fewer,
        opposite_AP_signs=opposite,
        distinct_score_reduction_pct=[min(reductions), max(reductions)],
        FS_best_IoU=iou,
        FS_image7={k: v[-1] for k, v in info.items()},
        bootstrap_agreement=len(intervals),
        matched_contrasts=audit(),
        worst_CI_endpoint_change_pp={
            k: max(float(r["max_endpoint_change_pp"]) for r in intervals if r["metric"] == k)
            for k in ("AP", "FPR95")
        },
    )
