"""Analysis only. None of these functions participates in mask generation."""

from collections import defaultdict

import numpy as np

from .core import check_masks, partition

BANDS = ("far", "middle", "near")
BINS = ("0", "(0,.1]", "(.1,.5]", "(.5,.9]", "(.9,1)", "1")


def region_counts(ids, gt):
    flat = ids.ravel()
    n = int(flat.max()) + 1
    counts = [np.bincount(flat[gt.ravel() == v], minlength=n) for v in (1, 0, 255)]
    for i in np.unique(flat):
        if i and counts[0][i] + counts[1][i]:
            yield dict(
                region=int(i),
                nA=int(counts[0][i]),
                nN=int(counts[1][i]),
                n_void=int(counts[2][i]),
            )


def fraction_histogram(rows):
    """Weight by region or by covered anomaly pixels. Void pixels enter neither count."""
    counts = np.zeros((len(BINS), 3), dtype=np.int64)
    for row in rows:
        a, n = int(row["nA"]), int(row["nN"])
        if a + n == 0:
            continue
        i = 5 if n == 0 else np.searchsorted([0, 0.1, 0.5, 0.9], a / (a + n))
        counts[i] += (1, a, n)
    return counts


def _erode(m):
    import cv2

    return cv2.erode(
        m.astype(np.uint8),
        np.ones((3, 3), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)


def boundary_f1(obj, mask, valid):
    import cv2

    support = _erode(valid)
    a = obj & ~_erode(obj) & support
    b = mask & ~_erode(mask) & support
    if not a.any():
        return None
    if not b.any():
        return 0.0

    def distance(edge):
        return cv2.distanceTransform(
            (~edge).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
        )

    p, r = np.mean(distance(a)[b] <= 2), np.mean(distance(b)[a] <= 2)
    return float(2 * p * r / (p + r)) if p + r else 0.0


def components(masks, gt, quality=None, capture=None):
    """Valid-pixel IoU of the best proposal per 8-connected component, as in Fig. 3."""
    import cv2

    masks = check_masks(masks, gt.shape)
    valid = gt != 255
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        (gt == 1).astype(np.uint8), connectivity=8
    )
    if n < 2:
        return
    largest = 1 + int(stats[1:, -1].argmax())
    membership = masks.sum(0)
    rules = ["raw", "small", "large"] + (["quality"] if quality is not None else [])
    for rule in rules:
        ids = None if rule == "raw" else partition(masks, rule, quality)
        if ids is None:
            areas = np.array([(m & valid).sum() for m in masks])
            inter = np.array([np.bincount(labels[m], minlength=n) for m in masks]).reshape(
                -1, n
            )
        else:
            k = len(masks) + 1
            areas = np.bincount(ids[valid], minlength=k)[1:]
            pairs = labels.astype(np.int64) * k + ids
            inter = np.bincount(pairs.ravel(), minlength=n * k).reshape(n, k)[:, 1:].T
        for j in range(1, n):
            obj = labels == j
            iou = inter[:, j] / np.maximum(1, areas + stats[j, -1] - inter[:, j])
            best = float(iou.max(initial=0))
            mask = np.zeros_like(valid)
            if best:
                i = int(iou.argmax())
                mask = masks[i] if ids is None else ids == i + 1
            if capture is not None and j == largest:
                capture(rule, obj, mask, best)
            # Four pixels of margin suffice for erosion and a two-pixel boundary match.
            yy, xx = np.where(obj | mask)
            rect = np.s_[
                max(0, yy.min() - 4) : yy.max() + 5, max(0, xx.min() - 4) : xx.max() + 5
            ]
            yield dict(
                rule=rule,
                component=j,
                area=int(stats[j, -1]),
                largest=int(j == largest),
                best_iou=best,
                coverage=float((membership[obj] > 0).mean()),
                overlap_fraction=float((membership[obj] >= 2).mean()),
                boundary_f1_valid=boundary_f1(obj[rect], mask[rect], valid[rect]),
            )


def distance_summary(rows, shares, weights=None, sequences=None):
    """Object-balanced recall at 1% pooled road FPR, optionally with sequence resampling."""
    tracks = defaultdict(list)
    for r in rows:
        key = (r["sequence"], r["object"])
        tracks[key].append(r)
    if not tracks:
        raise ValueError("Empty SOS object table")
    bands = defaultdict(list)
    observations = defaultdict(list)
    for key, track in tracks.items():
        depths = np.array([int(r["depth_code"]) for r in track])
        by_band = defaultdict(list)
        for z, row in zip(depths, track):
            rank = ((depths > z).sum() + 0.5 * (depths == z).sum()) / len(track)
            band = BANDS[min(2, int(3 * rank))]
            share = shares[row["variant"]]
            area = int(row["area"])
            recall = 100 * (int(row["TP"]) + share * int(row["boundary_positive"])) / area
            by_band[band].append(recall)
            observations[band].append(area)
        for band, vals in by_band.items():
            bands[band].append((key[0], np.mean(vals)))
    result = {}
    for b, vals in bands.items():
        x = np.array([v for _, v in vals])
        out = dict(
            objects=len(x),
            observations=len(observations[b]),
            median_area=float(np.median(observations[b])),
            recall=float(x.mean()),
        )
        if weights is not None:
            cols = [sequences.index(seq) for seq, _ in vals]
            w = weights[:, cols].astype(float)
            out["draws"] = (w @ x) / w.sum(1)
        result[b] = out
    return result


def sos_counts(samples):
    """Input iterator of (sequence, image, score, normalized GT, instance IDs, depth codes)."""
    negatives, views = [], []
    for seq, image, s, g, ids, depth in samples:
        if not (s.shape == g.shape == ids.shape == depth.shape):
            raise ValueError("Unaligned SOS data")
        if not np.array_equal(ids != 255, g == 1):
            raise ValueError("SOS semantic and instance annotations disagree")
        negatives.append(s[g == 0])
        for j in np.unique(ids[g == 1]):
            m = ids == j
            codes = np.unique(depth[m])
            if len(codes) != 1 or not codes[0] or not j:
                raise ValueError("Invalid depth or object ID")
            views.append((seq, image, int(j), int(codes[0]), s[m]))
    n = np.concatenate(negatives)
    k = len(n) - len(n) // 100 - 1
    n.partition(k)
    threshold = n[k]
    above = int((n > threshold).sum())
    share = (0.01 * len(n) - above) / int((n == threshold).sum())
    rows = [
        dict(
            sequence=seq,
            image=image,
            object=j,
            depth_code=code,
            area=len(x),
            TP=int((x > threshold).sum()),
            boundary_positive=int((x == threshold).sum()),
        )
        for seq, image, j, code, x in views
    ]
    return rows, float(threshold), float(share)
