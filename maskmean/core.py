"""Resolve proposal overlaps independently of the detector, then aggregate native scores."""

import numpy as np


def check_score(score):
    x = np.asarray(score, dtype=np.float32)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected a finite, nonempty H x W score map")
    return x


def check_masks(masks, shape=None):
    m = np.asarray(masks)
    if m.shape == (0,) and shape is not None:
        return np.empty((0, *shape), bool)
    if m.ndim != 3 or (shape is not None and tuple(shape) != m.shape[1:]):
        raise ValueError("Expected N x H x W masks at input resolution")
    if m.dtype != bool and not ((m == 0) | (m == 1)).all():
        raise ValueError("Masks must be binary")
    return m.astype(bool, copy=False)


def partition(masks, order="small", quality=None, *, shape=None):
    """First eligible proposal wins. Zero is uncovered, i+1 is proposal i.

    Sort on *original* areas. IDs can have gaps if an entire mask was claimed.
    Exact priority ties keep the SAM generation order.
    """
    masks = check_masks(masks, shape)
    areas = masks.sum(axis=(1, 2), dtype=np.int64)
    if order == "quality":
        q = np.asarray(quality, dtype=float)
        if q.shape != areas.shape or not np.isfinite(q).all():
            raise ValueError("Supply one predicted IoU per proposal for quality-first")
        priority = np.lexsort((-areas, -q))
    elif order in ("small", "large"):
        priority = np.argsort(areas if order == "small" else -areas, kind="stable")
    else:
        raise ValueError(f"Unknown priority {order}")
    ids = np.zeros(masks.shape[1:], np.int32)
    for i in priority[::-1]:
        ids[masks[i]] = i + 1
    return ids


def groups(ids):
    # Stable row-major summation matches NumPy float32 means in the study.
    idx = np.argsort(ids.ravel(), kind="stable")
    labels = ids.ravel()[idx]
    edges = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1, len(idx)]
    for start, end in zip(edges[:-1], edges[1:]):
        if labels[start]:
            yield idx[start:end]


OPERATORS = (
    "base",
    "mean",
    "add",
    "median",
    "maximum",
    "q75",
    "q90",
    "blend_0.25",
    "blend_0.5",
    "blend_0.75",
    "mode20",
)


def aggregate(score, ids, operator="mean"):
    """Apply an operator on disjoint regions, always preserving uncovered pixels."""
    s = check_score(score)
    ids = np.asarray(ids)
    if ids.shape != s.shape or ids.dtype.kind not in "biu" or (ids < 0).any():
        raise ValueError("Expected aligned nonnegative integer region IDs")
    if operator not in OPERATORS:
        raise ValueError(f"Unknown operator {operator}")
    if operator == "base":
        return s.copy()
    raw = s.ravel()
    out = raw.copy()
    for ii in groups(ids):
        x = raw[ii]
        if operator == "mean":
            out[ii] = x.mean()
        elif operator == "add":
            out[ii] = x + x.mean()
        elif operator.startswith("blend_"):
            weight = float(operator.split("_")[1])
            out[ii] = (1 - weight) * x + weight * x.mean()
        elif operator == "maximum":
            out[ii] = x.max()
        elif operator == "mode20":
            if x.min() == x.max():
                continue
            edges = np.linspace(x.min(), x.max(), 21)
            j = np.histogram(x, bins=edges)[0].argmax()
            lo, hi = edges[j : j + 2]
            # Match the archived implementation, including the upper-edge convention.
            inside = (x >= lo) & (x < hi)
            if inside.any():
                out[ii[(x < lo) | (x > hi)]] = x[inside].mean()
        else:
            out[ii] = np.quantile(x, {"median": 0.5, "q75": 0.75, "q90": 0.90}[operator])
    return out.reshape(s.shape)


def maskmean(score, masks):
    """Default small-first replacement. No GT, detector prompt or normalization."""
    score = check_score(score)
    return aggregate(score, partition(masks, shape=score.shape))


def weighted_mean(score, ids):
    """Original SLIC, NLS and offset control used a float64 bincount accumulator."""
    s = check_score(score)
    labels = ids.ravel().astype(np.intp, copy=False)
    counts = np.bincount(labels)
    sums = np.bincount(labels, weights=s.ravel())
    means = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    out = means[labels].reshape(s.shape).astype(np.float32)
    out[ids == 0] = s[ids == 0]
    return out


def spatial(score, method, rgb=None, ids=None):
    """Spatial controls. SLIC is computed before intersecting with the covered union."""
    s = check_score(score)
    if method == "gaussian":
        import cv2

        return cv2.GaussianBlur(s, (7, 7), 1, borderType=cv2.BORDER_REFLECT_101)
    if method not in ("slic", "slic_covered", "slic_matched"):
        raise ValueError(method)
    from skimage.segmentation import slic

    if rgb is None or rgb.shape != (*s.shape, 3):
        raise ValueError("SLIC requires aligned RGB")
    if method != "slic" and (ids is None or ids.shape != s.shape):
        raise ValueError("Supply SAM region IDs")
    count = len(np.unique(ids[ids > 0])) if method == "slic_matched" else 1000
    if not count:
        return s.copy()
    labels = slic(
        rgb,
        n_segments=count,
        compactness=10,
        max_num_iter=10,
        enforce_connectivity=True,
        sigma=0,
        start_label=1,
        channel_axis=-1,
    )
    if method == "slic_covered":
        labels[ids == 0] = 0
    return weighted_mean(s, labels)


def dense(score, masks):
    """Two dense SAM reconstructions from raw proposals, before overlap assignment."""
    s = check_score(score)
    m = check_masks(masks, s.shape)
    nonempty = m.any(axis=(1, 2))
    if not np.all(nonempty):
        m = m[nonempty]
    values = np.array([s[x].mean(dtype=np.float64) for x in m], np.float32)
    areas = m.sum(axis=(1, 2))
    if len(np.unique(values)) != len(values):
        try:
            import torch  # CPU sort tie order from the original dense control
        except ImportError:
            import warnings

            warnings.warn(
                "Dense tie order uses proposal order. Install the reference PyTorch for exact NMS parity.",
                RuntimeWarning,
            )
            order = np.argsort(-values, kind="stable")
        else:
            order = torch.sort(torch.as_tensor(values), descending=True).indices.tolist()
    else:
        order = np.argsort(-values)
    keep = np.ones(len(m), bool)
    for i in order:
        if not keep[i]:
            continue
        candidates = np.flatnonzero(
            keep & (np.minimum(areas, areas[i]) > 0.7 * np.maximum(areas, areas[i]))
        )
        for j in candidates:
            if i == j:
                continue
            inter = np.count_nonzero(m[i] & m[j])
            if inter / (areas[i] + areas[j] - inter) > 0.7:
                keep[j] = False
    instance = np.zeros_like(s)
    for i in np.flatnonzero(keep):
        instance[m[i]] += values[i]
    return instance, s + np.where(instance == 0, np.float32(-1), instance)
