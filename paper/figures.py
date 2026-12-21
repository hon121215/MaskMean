"""Redraw the analytical panels. Axis coordinates and tie conventions match the study."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from maskmean.diagnostics import BINS
from maskmean.io import PRIMARY, PROVIDERS

from .analysis import figure4, figure5, figure6

COLORS = ("#09658c", "#c64715")
MODELS = ("M2A", "RbA", "UNO", "UEM D-D")
SETS = ("AT", "OT", "FS Static", "RA")


def save(fig, out, n):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"figure{n}.{ext}", dpi=220, bbox_inches="tight", pad_inches=0.09)
    plt.close(fig)


def plot(out, *, panels=None):
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.edgecolor": "#75828a",
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "axes.axisbelow": True,
            "xtick.color": "#263c48",
            "ytick.color": "#263c48",
            "text.color": "#162e39",
        }
    )
    fig, axes = plt.subplots(2, 1, figsize=(5.3, 3.45))
    fig.subplots_adjust(left=0.14, right=0.97, bottom=0.25, top=0.96, hspace=0.38)
    curves, mat, data = panels if panels is not None else (figure4(), figure5(), figure6())
    for i, ax in enumerate(axes):
        for (key, arr), color, ls in zip(curves.items(), COLORS, ("--", "-")):
            ax.stairs(arr[1 + i], arr[0], baseline=None, lw=1.35, color=color, ls=ls, label=key)
        metric = ("AP_within_image", "pooled_AP_contribution")[i]
        values = " → ".join(f"{arr[-1][metric]:.2f}" for arr in curves.values())
        title = ("Image AP (%)", "AP contribution (pp)")[i]
        ax.text(
            0.03, 0.24, ("(a)", "(b)")[i], color="black", va="center", transform=ax.transAxes
        )
        ax.text(
            0.12,
            0.24,
            title + "\n" + values,
            color="black",
            va="center",
            transform=ax.transAxes,
            linespacing=1.2,
        )
        ax.set(xlim=(0, 100), ylim=(0, 103), xticks=[0, 50, 100], yticks=[0, 50, 100])
        ax.grid(axis="y", color="#e0e8eb")
    fig.supylabel("Precision (%)", fontsize=10, x=0.01, y=0.6)
    axes[1].set_xlabel("Recall (%)", fontsize=10)
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=2, frameon=False, loc="lower center")
    save(fig, out, 4)

    fig, axes = plt.subplots(1, 2, figsize=(8.15, 2.12), layout="constrained")
    cmap = LinearSegmentedColormap.from_list("fraction", ["#f1f6f6", "#9dcfd0", "#15586e"])
    for k, ax in enumerate(axes):
        ax.imshow(mat[:, :, k], vmin=0, vmax=100, cmap=cmap, aspect="auto")
        ax.set_xticks(range(6), BINS, fontsize=8)
        ax.set_yticks(range(4), SETS)
        ax.set_title(["(a) Regions (%)", "(b) Covered anomaly pixels (%)"][k], fontsize=10)
        for (i, j), v in np.ndenumerate(mat[:, :, k]):
            label = "0" if v == 0 else ("<0.1" if v < 0.1 else f"{v:.1f}")
            ax.text(
                j, i, label, ha="center", va="center", color="white" if v > 75 else "#142731"
            )
        ax.set_xticks(np.arange(-0.5, 6), minor=True)
        ax.set_yticks(np.arange(-0.5, 4), minor=True)
        ax.set_axisbelow(False)
        ax.grid(which="minor", lw=0.85, color="white")
        ax.tick_params(which="both", length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.supxlabel("Anomaly fraction within a region", fontsize=9)
    save(fig, out, 5)

    fig, axes = plt.subplots(4, 4, figsize=(9, 4.65), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.095, right=0.98, bottom=0.16, top=0.92, wspace=0.15, hspace=0.19)
    for i, d in enumerate(PRIMARY):
        for j, m in enumerate(PROVIDERS):
            ax = axes[i, j]
            if not i:
                ax.set_title(MODELS[j], fontsize=10, weight="bold")
            if not j:
                ax.set_ylabel(SETS[i], fontsize=9, weight="bold")
            ax.set(xlim=(90, 100), ylim=(0, 103), xticks=[90, 95, 100], yticks=[0, 50, 100])
            ax.tick_params(labelsize=8, length=2)
            ax.axvline(95, ls=":", color="#84909b", lw=1)
            ax.axhline(50, color="#d9e5e9", lw=0.7)
            for op, color in zip(("base", "mean"), COLORS):
                x, y = data[m, d, op][:, :2].T * 100
                # Avoid inventing points in recall intervals skipped by ties.
                for seg in np.split(np.arange(len(x)), np.where(np.diff(x) > 0.050001)[0] + 1):
                    ax.plot(x[seg], y[seg], color=color, lw=1.15, marker=".", ms=1.3)
                ax.scatter(x[100], y[100], s=23, c=color, ec="white", lw=0.8, zorder=4)
    fig.supxlabel("Attained recall (%)", x=0.51, y=0.06, fontsize=9)
    fig.supylabel("Precision (%)", x=0.004, fontsize=9)
    handles = [
        Line2D([], [], color=c, marker="o", ms=5, label=k)
        for c, k in zip(COLORS, ("Base", "MaskMean"))
    ]
    fig.legend(
        handles=handles, ncol=2, loc="lower center", frameon=False, bbox_to_anchor=(0.5, -0.02)
    )
    save(fig, out, 6)
