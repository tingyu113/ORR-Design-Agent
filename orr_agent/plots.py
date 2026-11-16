"""Publication-style distribution figure, written as both PNG and SVG."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde

matplotlib.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})

COLORS = ("#e76f51", "#f2a65a", "#577590", "#90be6d", "#b5838d", "#4d908e")
MAX_WIDTH = 0.34
BANDWIDTH = 0.20


def distribution_figure(groups: dict[str, np.ndarray], ylabel: str, title: str,
                        stem: Path, ylim: tuple[float, float] | None = None) -> dict:
    """Violin with 5-95% whisker, IQR bar and median marker for each group."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9.6, 7.1))
    pooled = np.concatenate([np.asarray(values, dtype=float) for values in groups.values()])
    low, high = ylim if ylim else (pooled.min(), pooled.max())
    grid = np.linspace(low, high, 600)

    colors = COLORS[:len(groups) - 1] + (COLORS[-1],)
    for position, (values, color) in enumerate(zip(groups.values(), colors), start=1):
        values = np.asarray(values, dtype=float)
        if values.size >= 3 and np.ptp(values) > 0:
            density = gaussian_kde(values, bw_method=BANDWIDTH)(grid)
            density = density / density.max() * MAX_WIDTH
            ax.fill_betweenx(grid, position - density, position + density, facecolor=color,
                             edgecolor=color, linewidth=1.8, alpha=0.68, zorder=2)
        q05, q25, median, q75, q95 = np.percentile(values, [5, 25, 50, 75, 95])
        ax.plot([position, position], [q05, q95], color="#353535", linewidth=1.4, zorder=4)
        ax.plot([position, position], [q25, q75], color="#242424", linewidth=6.0, solid_capstyle="round", zorder=5)
        ax.scatter([position], [median], s=62, color="white", edgecolors="#202020", linewidths=1.3, zorder=6)

    labels = list(groups)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, fontsize=16, fontweight="bold", linespacing=1.35)
    ax.set_ylabel(ylabel, fontsize=17, fontweight="bold", labelpad=12)
    ax.set_title(title, fontsize=20, fontweight="bold", pad=16)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_xlim(0.45, len(labels) + 0.55)
    ax.tick_params(axis="x", width=0, length=0, pad=12)
    ax.tick_params(axis="y", labelsize=15.5, width=1.2, length=5, color="#333333")
    ax.grid(axis="y", linewidth=0.7, alpha=0.16, color="#555555")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(1.25)
        ax.spines[side].set_color("#333333")

    plt.tight_layout(pad=1.1)
    png, svg = stem.with_suffix(".png"), stem.with_suffix(".svg")
    fig.savefig(png, dpi=320, bbox_inches="tight", facecolor="white")
    fig.savefig(svg, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return {"png": str(png), "svg": str(svg)}
