"""Label-dependent diagnostics for mixed regions. No parameters are fit."""

import numpy as np

from .core import groups


def mixed(score, ids, gt):
    scale = max(float(score[gt != 255].std(dtype=np.float64)), 1e-12)
    for idx in groups(ids):
        x = score.ravel()[idx]
        g = gt.ravel()[idx]
        a, n = (g == 1), (g == 0)
        if not (a.any() and n.any()):
            continue
        yield dict(
            region=int(ids.ravel()[idx[0]]),
            nA=int(a.sum()),
            nN=int(n.sum()),
            n_void=int((g == 255).sum()),
            relative_area=len(idx) / gt.size,
            dispersion=float(x.std(dtype=np.float64) / scale),
            anomaly_shift_z=float((x.mean() - x[a].mean(dtype=np.float64)) / scale),
        )


def risk_auc(rows, keys, draws):
    """Sequence-weighted Mann–Whitney estimate with half credit for ties."""
    x = np.array([float(r["dispersion"]) for r in rows])
    y = np.array([float(r["anomaly_shift_z"]) < 0 for r in rows])
    seq = np.array([keys.index(r["sequence"]) for r in rows])
    levels, idx = np.unique(x, return_inverse=True)
    k = len(levels)

    def hist(mask):
        return np.bincount(seq[mask] * k + idx[mask], minlength=len(keys) * k).reshape(
            len(keys), k
        )

    weights = np.vstack([np.ones(len(keys)), draws])
    p, q = weights @ hist(y), weights @ hist(~y)
    den = p.sum(1) * q.sum(1)
    numer = (p * (q.cumsum(1) - 0.5 * q)).sum(1)
    auc = np.divide(numer, den, out=np.full(len(den), np.nan), where=den > 0)
    lo, hi = np.nanpercentile(auc[1:], [2.5, 97.5])
    return dict(
        auc=float(auc[0]),
        low=float(lo),
        high=float(hi),
        regions=len(x),
        lower=int(y.sum()),
        defined=int(np.isfinite(auc[1:]).sum()),
    )


def analyze(args):
    import json

    from .bootstrap import load_draws
    from .io import samples, write

    records = samples(args.root, args.protocol, args.dataset)
    rows = []
    for s in records:
        gt = s.gt()
        ids = s.region_ids(args.masks, shape=gt.shape)
        for row in mixed(s.load_score(args.provider), ids, gt):
            rows.append(dict(sequence=s.unit, image=s.key.name, **row))
    write(args.out / "mixed.csv", rows)
    if args.dataset == "SOS":
        keys = sorted({r.unit for r in records})
        draws = load_draws(args.protocol / "SOS_draws.csv", keys)
        stats = risk_auc(rows, keys, draws)
        (args.out / "dispersion.json").write_text(
            json.dumps(stats, indent=2) + "\n", encoding="utf8"
        )
