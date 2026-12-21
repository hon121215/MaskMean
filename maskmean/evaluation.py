"""Pooled metrics. A threshold admits an entire equal-score block at once."""

import numpy as np


def valid(score, gt):
    s, g = np.asarray(score), np.asarray(gt)
    if s.shape != g.shape or not np.isin(g, [0, 1, 255]).all():
        raise ValueError("Align scores with GT encoded as 0/1/255")
    keep = g != 255
    if not np.isfinite(s[keep]).all():
        raise ValueError("Nonfinite score")
    return s[keep], g[keep] == 1


def evaluate(score, gt, *, curve=False, matched_to=None):
    """AP, FPR95 and attained recall in percent. Curve coordinates are fractions.

    Pass pooled arrays or a single image. The matched-tie control preserves
    native order and ties. Its reported threshold is the native lower cutoff.
    """
    s, y = valid(score, gt)
    pos = int(y.sum())
    neg = len(y) - pos
    if not pos or not neg:
        raise ValueError("Pooled AP and FPR95 require both classes")
    idx = np.argsort(s, kind="stable")[::-1]
    v, truth = s[idx], y[idx]
    del idx
    cuts = np.r_[np.flatnonzero(v[1:] != v[:-1]) + 1, len(v)]
    if matched_to is not None:
        target = np.sort(valid(matched_to, gt)[0])[::-1]
        desired = np.r_[np.flatnonzero(target[1:] != target[:-1]) + 1, len(target)]
        native = np.r_[0, cuts]
        j = np.searchsorted(native, desired)
        low, high = native[j - 1], native[j]
        cuts = np.unique(np.where(desired - low <= high - desired, low, high))
        cuts = cuts[cuts > 0]
    tp = np.cumsum(truth, dtype=np.int64)[cuts - 1]
    fp = cuts - tp
    delta = np.diff(tp, prepend=0)
    # Integer ceiling avoids a rounding error at exactly 95 percent.
    k = int(np.searchsorted(tp, (19 * pos + 19) // 20))
    result = dict(
        AP=float(100 * np.sum(delta * (tp / cuts)) / pos),
        FPR95=float(100 * fp[k] / neg),
        threshold=float(v[cuts[k] - 1]),
        recall=float(100 * tp[k] / pos),
        prev_recall=float(100 * tp[k - 1] / pos if k else 0),
        prev_FPR=float(100 * fp[k - 1] / neg if k else 0),
        block_pos=int(delta[k]),
        block_neg=int(fp[k] - (fp[k - 1] if k else 0)),
        unique=len(cuts),
        n_valid=len(v),
    )
    if curve:
        targets = np.arange(1800, 2001, dtype=np.int64)
        ids = np.searchsorted(tp, (targets * pos + 1999) // 2000)
        result["curve"] = [
            dict(
                target_recall=float(t / 2000),
                achieved_recall=float(tp[j] / pos),
                precision=float(tp[j] / cuts[j]),
                FPR=float(fp[j] / neg),
                threshold=float(v[cuts[j] - 1]),
            )
            for t, j in zip(targets, ids)
        ]
    return result


def sorted_pairs(scores, labels):
    if len(scores) != len(labels) or not len(scores):
        raise ValueError("One GT per score map required")
    for s, g in zip(scores, labels):
        x, y = valid(s, g)
        yield np.sort(x[y]), np.sort(x)


def threshold_counts(pair, pooled):
    """For each own anomaly level, count own positives/normals and other positives/normals."""
    pos, all_scores = pair
    p, total = pooled
    levels, counts = np.unique(pos, return_counts=True)
    levels = levels[::-1]
    a = len(pos) - pos.searchsorted(levels)
    b = len(all_scores) - all_scores.searchsorted(levels) - a
    c = len(p) - p.searchsorted(levels) - a
    d = len(total) - total.searchsorted(levels) - a - b - c
    return dict(counts=counts[::-1], a=a, b=b, c=c, d=d)


def contributions(counts, a, b, c, d, total_pos):
    """Average the two possible orders for introducing other images' classes."""
    own = a / (a + b)
    with_pos = (a + c) / (a + b + c)
    with_neg = a / (a + b + d)
    pooled = (a + c) / (a + b + c + d)
    weights = 100 * counts / total_pos
    ca = ((with_pos - own) + (pooled - with_neg)) / 2
    cn = ((with_neg - own) + (pooled - with_pos)) / 2
    return dict(
        AP_within_image=float(100 * np.average(own, weights=counts)),
        positive_pixel_weight=float(counts.sum() / total_pos),
        weighted_within_contribution=float(weights @ own),
        other_anomaly_contribution=float(weights @ ca),
        other_normal_contribution=float(weights @ cn),
        pooled_AP_contribution=float(weights @ pooled),
    )


def summarize(rows):
    """Sum positive-weighted contributions. Only the first column is an image mean."""
    if not rows:
        raise ValueError("At least one positive image required")

    def total(key):
        return sum(float(row[key]) for row in rows)

    if not np.isclose(total("positive_pixel_weight"), 1, atol=1e-9, rtol=0):
        raise ValueError("Image weights do not sum to one")
    w = total("weighted_within_contribution")
    ca = total("other_anomaly_contribution")
    cn = total("other_normal_contribution")
    ap = total("pooled_AP_contribution")
    if not np.isclose(w + ca + cn, ap, rtol=0, atol=1e-8):
        raise ArithmeticError("Pooled AP identity failed")
    return dict(image_AP=total("AP_within_image") / len(rows), W=w, C_A=ca, C_N=cn, AP=ap)


def attribution(scores, labels, *, capture=None):
    """Return AP attribution and optionally the counts for one zero-based image index."""
    records = list(sorted_pairs(scores, labels))
    pooled = tuple(np.sort(np.concatenate(t)) for t in zip(*records))
    rows = []
    for index, pair in enumerate(records):
        if not len(pair[0]):
            continue  # Its normal pixels still participate in pooled ranks.
        counts = threshold_counts(pair, pooled)
        row = contributions(**counts, total_pos=len(pooled[0]))
        if capture is not None:
            capture(index, counts, len(pooled[0]))
        rows.append(dict(index=index, **row))
    return dict(**summarize(rows), images=rows)
