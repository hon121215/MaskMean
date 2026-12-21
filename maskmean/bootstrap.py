"""Reuse image or sequence multiplicities. No independent pixel sampling."""

import numpy as np

from .evaluation import sorted_pairs, valid


def load_draws(path, keys):
    with open(path, encoding="utf8") as stream:
        order = stream.readline().strip().split(",")
        w = np.loadtxt(stream, delimiter=",", dtype=np.int64, ndmin=2)
    if list(keys) != order or w.shape[1] != len(order):
        raise ValueError("Draw columns must match sample IDs in exactly the same order")
    if w.min() < 0 or not (w.sum(1) == len(keys)).all():
        raise ValueError("Invalid bootstrap multiplicity")
    return w


def exact(scores, labels, weights, chunk=512):
    """One row of [AP, FPR95] percentages per draw.

    Only anomaly scores contribute AP increments or first recall crossings.
    Collapse frames within each sequence before calling this for SOS.
    """
    pairs = list(sorted_pairs(scores, labels))
    w = np.asarray(weights, dtype=float)
    if w.ndim != 2 or w.shape[1] != len(pairs) or (w < 0).any() or not (w == np.floor(w)).all():
        raise ValueError("Weights must be a draw x unit multiplicity matrix")
    npos = w @ np.array([len(p) for p, _ in pairs])
    nneg = w @ np.array([len(s) - len(p) for p, s in pairs])
    levels = np.unique(np.concatenate([p for p, _ in pairs]))[::-1]
    previous = np.zeros(len(pairs), np.int64)
    running = np.zeros(len(w))
    integral = np.zeros(len(w))
    fpr = np.full(len(w), np.nan)
    for start in range(0, len(levels), chunk):
        th = levels[start : start + chunk]
        cp = np.stack([len(p) - p.searchsorted(th) for p, _ in pairs])
        ct = np.stack([len(s) - s.searchsorted(th) for _, s in pairs])
        inc = w @ np.diff(cp, axis=1, prepend=previous[:, None])
        previous = cp[:, -1]
        total = w @ ct
        tp = np.cumsum(inc, axis=1) + running[:, None]
        running = tp[:, -1]
        prec = np.divide(tp, total, out=np.zeros_like(tp), where=total != 0)
        integral += (inc * prec).sum(1)
        ids = np.flatnonzero(
            np.isnan(fpr) & (npos > 0) & (nneg > 0) & (20 * running >= 19 * npos)
        )
        if len(ids):
            ix = (20 * tp[ids] >= 19 * npos[ids, None]).argmax(1)
            fpr[ids] = 100 * (total[ids, ix] - tp[ids, ix]) / nneg[ids]
    ap = np.divide(100 * integral, npos, out=np.full(len(w), np.nan), where=npos > 0)
    return np.column_stack((ap, fpr))


def histogram(scores, labels, weights, bins=262144, batch=8):
    """Rank-binned approximation used for primary bootstrap validation."""
    if not len(scores) or len(scores) != len(labels):
        raise ValueError("Missing score or label arrays")
    pairs = [valid(s, g) for s, g in zip(scores, labels)]
    pool = np.sort(np.concatenate([x for x, _ in pairs]))[::-1]
    ranks = np.linspace(0, len(pool) - 1, min(bins + 1, len(pool)), dtype=np.int64)
    edges = np.unique(pool[ranks])[1:-1]
    del pool
    hist = np.zeros((2, len(pairs), len(edges) + 1))
    for i, (s, y) in enumerate(pairs):
        ids = np.searchsorted(edges, s, side="right")
        for j, mask in enumerate((y, ~y)):
            hist[j, i] = np.bincount(ids[mask], minlength=len(edges) + 1)[::-1]
    out = []
    for start in range(0, len(weights), batch):
        w = weights[start : start + batch]
        pos, neg = w @ hist[0], w @ hist[1]
        tp, fp = np.cumsum(pos, 1), np.cumsum(neg, 1)
        prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
        ix = (20 * tp >= 19 * tp[:, -1, None]).argmax(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            ap = 100 * (pos * prec).sum(1) / tp[:, -1]
            fpr = 100 * fp[np.arange(len(ix)), ix] / fp[:, -1]
        fpr[tp[:, -1] == 0] = np.nan
        out.append(np.column_stack((ap, fpr)))
    return np.vstack(out), len(edges) + 1


def interval(delta):
    if not np.isfinite(delta).all():
        raise ValueError("Undefined metric in resample, inspect class support")
    return np.percentile(delta, [2.5, 97.5], axis=0)
