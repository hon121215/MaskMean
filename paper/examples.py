"""Regenerate example panels from locally licensed images, maps and proposals."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from maskmean.core import aggregate
from maskmean.diagnostics import components
from maskmean.io import PRIMARY, PROVIDERS, samples

from .tables import ROOT

PICKS = ("4", "16", "4", "43", "000456")
LABELS = ("M2A", "RbA", "UNO", "UEM D-D")


def qualitative(root, out):
    fig, axes = plt.subplots(
        10, 6, figsize=(12, 10), gridspec_kw={"width_ratios": [2, 1, 1, 1, 1, 2]}
    )
    for i, (d, key) in enumerate(zip((*PRIMARY, "SOS"), PICKS)):
        records = samples(root, ROOT / "protocol", d)
        s = next(
            r for r in records if r.key.name == key and (d != "SOS" or r.unit == "sequence_004")
        )
        rgb, g = s.rgb(), s.gt()
        ids = s.region_ids("h32", shape=g.shape)
        rect = np.s_[579:939, 639:1279] if d == "SOS" else np.s_[:, :]
        for j, tile in [(0, rgb[rect]), (5, np.where(g == 255, 0.5, g)[rect])]:
            spec = axes[2 * i, j].get_subplotspec().get_gridspec()
            axes[2 * i, j].remove()
            axes[2 * i + 1, j].remove()
            ax = fig.add_subplot(spec[2 * i : 2 * i + 2, j])
            ax.imshow(tile, cmap="gray", vmin=0, vmax=1)
            ax.set_axis_off()
            if j == 0:
                ax.set_title(d.replace("_", " "), fontsize=9, loc="left")
            elif i == 0:
                ax.set_title("GT", fontsize=9)
        for j, m in enumerate(PROVIDERS, 1):
            native = s.load_score(m)
            mm = aggregate(native, ids)
            lo, hi = np.quantile(native[g != 255], [0.01, 0.99])
            for k, field in enumerate((native, mm)):
                ax = axes[2 * i + k, j]
                arr = field[rect]
                if d == "SOS":
                    arr = np.ma.masked_where(g[rect] == 255, arr)
                ax.imshow(
                    arr, cmap=plt.get_cmap("viridis").with_extremes(bad=".5"), vmin=lo, vmax=hi
                )
                ax.set_axis_off()
                if not k and not i:
                    ax.set_title(LABELS[j - 1], fontsize=9)
                if j == 1:
                    ax.text(
                        -0.01,
                        0.5,
                        ["Base", "MM"][k],
                        ha="right",
                        va="center",
                        fontsize=7,
                        transform=ax.transAxes,
                        rotation=90,
                    )
    fig.subplots_adjust(wspace=0.12, hspace=0.05)
    fig.savefig(out / "figure2.png", dpi=210, bbox_inches="tight")
    plt.close(fig)


def diagnostic(root, out):
    fig, axes = plt.subplots(2, 4, figsize=(7.4, 4), layout="constrained")
    for i, key in enumerate(("23", "26")):
        s = next(s for s in samples(root, ROOT / "protocol", "FS_Static") if s.key.name == key)
        rgb, g = s.rgb(), s.gt()
        masks, _ = s.load_masks("h32")
        panels = {}

        def capture(rule, gt, mask, iou):
            panels[rule] = gt, mask, iou

        list(components(masks, g, capture=capture))
        obj = panels["raw"][0]
        yy, xx = np.where(obj)
        side = int(1.32 * max(np.ptp(yy), np.ptp(xx)))
        y = max(0, int((yy.min() + yy.max() - side) // 2))
        x = max(0, int((xx.min() + xx.max() - side) // 2))
        rect = np.s_[y : y + side, x : x + side]
        for j, rule in enumerate(("input", "raw", "small", "large")):
            ax = axes[i, j]
            img = rgb[rect].copy()
            name = f"FS {key} + GT"
            if j:
                _, mask, score = panels[rule]
                region = mask[rect]
                img[region] = 0.52 * img[region] + 0.48 * np.array([255, 113, 14])
                name = ["", "Raw", "Small-first", "Large-first"][j] + f" ({score:.3f})"
            ax.imshow(img)
            ax.contour(obj[rect], levels=[0.5], colors=["#63ff8d"], linewidths=0.65)
            ax.set_title(name, fontsize=9)
            ax.set_axis_off()
    fig.savefig(out / "figure3.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("runs/examples"))
    p.add_argument("--figure", type=int, choices=(2, 3), required=True)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    (qualitative if a.figure == 2 else diagnostic)(a.root, a.out)
