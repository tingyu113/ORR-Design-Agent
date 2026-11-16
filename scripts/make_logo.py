"""Draw the logo set into public/: a single-atom M-N4 site in a hexagon, with O2 arriving."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, PathPatch, Polygon
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D


PUBLIC = Path(__file__).resolve().parent.parent / "public"
INK = "#17494d"
TEAL = "#4d908e"
CORAL = "#e76f51"
PAPER = "#ffffff"
NIGHT = "#212121"

BOLD = FontProperties(family=["Liberation Sans", "DejaVu Sans"], weight="bold")
REGULAR = FontProperties(family=["Liberation Sans", "DejaVu Sans"], weight="regular")


def draw_mark(ax, unit_points: float, ox: float = 0.0, oy: float = 0.0, size: float = 1.0,
              ring: str = TEAL, core: str = INK, halo: str = PAPER) -> None:
    """Hexagon, metal centre with four nitrogens, and an O2 molecule at the upper right."""
    def at(x: float, y: float) -> tuple[float, float]:
        return ox + size * x, oy + size * y

    def width(units: float) -> float:
        return units * size * unit_points

    corners = [at(0.86 * math.cos(math.radians(90 + 60 * k)), 0.86 * math.sin(math.radians(90 + 60 * k))) for k in range(6)]
    ax.add_patch(Polygon(corners, closed=True, fill=False, edgecolor=ring, linewidth=width(0.095), joinstyle="round"))

    for angle in (0, 90, 180, 270):
        x, y = 0.43 * math.cos(math.radians(angle)), 0.43 * math.sin(math.radians(angle))
        ax.plot(*zip(at(0, 0), at(x, y)), color=ring, linewidth=width(0.075), solid_capstyle="round", zorder=2)
        ax.add_patch(Circle(at(x, y), 0.115 * size, facecolor=ring, edgecolor="none", zorder=3))
    ax.add_patch(Circle(at(0, 0), 0.205 * size, facecolor=core, edgecolor="none", zorder=4))

    first, second = at(0.53, 0.62), at(0.76, 0.85)
    for centre in (first, second):
        ax.add_patch(Circle(centre, 0.245 * size, facecolor=halo, edgecolor="none", zorder=5))
    for centre in (first, second):
        ax.add_patch(Circle(centre, 0.185 * size, facecolor=CORAL, edgecolor="none", zorder=6))


def new_canvas(width_in: float, height_in: float, xlim: tuple[float, float], ylim: tuple[float, float]):
    fig = plt.figure(figsize=(width_in, height_in))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax, width_in * 72 / (xlim[1] - xlim[0])


def draw_text(ax, text: str, x: float, y: float, size: float, font, color: str) -> float:
    """Place outlined text and return the x where it ends."""
    path = TextPath((0, 0), text, size=size, prop=font)
    ax.add_patch(PathPatch(path, transform=Affine2D().translate(x, y) + ax.transData, facecolor=color, edgecolor="none"))
    return x + path.get_extents().x1


def square_mark(path: Path, pixels: int, background: str | None) -> None:
    fig, ax, unit = new_canvas(4, 4, (-1.08, 1.08), (-1.04, 1.12))
    draw_mark(ax, unit, halo=background or PAPER)
    fig.savefig(path, dpi=pixels / 4, transparent=background is None, facecolor=background or "none")
    plt.close(fig)


def wordmark(path: Path, text_primary: str, text_secondary: str, halo: str, ring: str, core: str) -> None:
    size, start, gap = 0.96, 1.28, 0.26
    primary = TextPath((0, 0), "ORR", size=size, prop=BOLD).get_extents().x1
    secondary = TextPath((0, 0), "Design Agent", size=size, prop=REGULAR).get_extents().x1
    right = start + primary + gap + secondary + 0.12

    fig, ax, unit = new_canvas(right + 1.15, 2.4, (-1.15, right), (-1.08, 1.32))
    draw_mark(ax, unit, ring=ring, core=core, halo=halo)
    end = draw_text(ax, "ORR", start, -0.34, size, BOLD, text_primary)
    draw_text(ax, "Design Agent", end + gap, -0.34, size, REGULAR, text_secondary)
    fig.savefig(path, dpi=250, transparent=True)
    plt.close(fig)


def main() -> None:
    PUBLIC.mkdir(exist_ok=True)
    wordmark(PUBLIC / "logo_light.png", INK, TEAL, PAPER, TEAL, INK)
    wordmark(PUBLIC / "logo_dark.png", PAPER, "#a8d5d0", NIGHT, "#6fb3ad", PAPER)
    square_mark(PUBLIC / "avatar.png", 512, PAPER)
    square_mark(PUBLIC / "favicon.png", 128, None)

    fig, ax, unit = new_canvas(4, 4, (-1.08, 1.08), (-1.04, 1.12))
    draw_mark(ax, unit)
    fig.savefig(PUBLIC / "logo_mark.svg", transparent=True)
    plt.close(fig)


if __name__ == "__main__":
    main()
