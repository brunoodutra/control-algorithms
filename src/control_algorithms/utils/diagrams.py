"""Minimal Matplotlib primitives for didactic block diagrams and flowcharts.

The diagrams are drawn as ordinary figures so that they are saved as notebook
outputs and render on GitHub like any other plot (no external image files).
Coordinates are in abstract canvas units; ``(0, 0)`` is the bottom-left corner.

Example
-------
>>> fig, ax = new_canvas(10, 3)
>>> a = node(ax, (2, 1.5), "Plant\\n$G(s)$")
>>> b = node(ax, (6, 1.5), "Estimator", kind="process")
>>> connect(ax, a, b, label="$y(t)$")
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

__all__ = ["Node", "new_canvas", "node", "connect", "PALETTE"]

PALETTE: dict[str, str] = {
    "block": "#dbe9f6",      # plant / dynamic system
    "process": "#e8f3e0",    # computation step
    "decision": "#fdf0d5",   # yes/no question
    "terminal": "#eeeeee",   # start / end
    "io": "#f6e0e6",         # data in / out
    "edge": "#333333",
}


@dataclass(frozen=True)
class Node:
    """A drawn shape: centre ``(x, y)``, width ``w`` and height ``h`` (canvas units)."""

    x: float
    y: float
    w: float
    h: float

    def anchor(self, side: str) -> tuple[float, float]:
        """Return the midpoint of side ``"left" | "right" | "top" | "bottom"``."""
        offsets = {
            "left": (-self.w / 2, 0.0),
            "right": (self.w / 2, 0.0),
            "top": (0.0, self.h / 2),
            "bottom": (0.0, -self.h / 2),
        }
        dx, dy = offsets[side]
        return self.x + dx, self.y + dy


def new_canvas(width: float, height: float, scale: float = 0.9) -> tuple[Figure, Axes]:
    """Create a blank canvas of ``width x height`` units (figure size ``scale`` inch per unit)."""
    fig, ax = plt.subplots(figsize=(width * scale, height * scale))
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def node(
    ax: Axes,
    xy: tuple[float, float],
    text: str,
    kind: str = "block",
    w: float = 2.2,
    h: float = 1.0,
    fontsize: float = 10,
    color: str | None = None,
) -> Node:
    """Draw a shape centred at ``xy`` and return its :class:`Node`.

    ``kind`` selects the shape and default colour: ``"block"``/``"process"``
    (rectangle), ``"terminal"`` (rounded), ``"io"`` (parallelogram) or
    ``"decision"`` (diamond).
    """
    x, y = xy
    face = color or PALETTE.get(kind, PALETTE["process"])
    edge = PALETTE["edge"]
    if kind == "decision":
        pts = [(x, y + h / 2), (x + w / 2, y), (x, y - h / 2), (x - w / 2, y)]
        ax.add_patch(Polygon(pts, closed=True, fc=face, ec=edge, lw=1.2))
    elif kind == "io":
        s = 0.18 * h
        pts = [(x - w / 2 + s, y + h / 2), (x + w / 2 + s, y + h / 2),
               (x + w / 2 - s, y - h / 2), (x - w / 2 - s, y - h / 2)]
        ax.add_patch(Polygon(pts, closed=True, fc=face, ec=edge, lw=1.2))
    else:
        pad = 0.25 * h if kind == "terminal" else 0.04
        ax.add_patch(FancyBboxPatch((x - w / 2 + pad, y - h / 2 + pad), w - 2 * pad, h - 2 * pad,
                                    boxstyle=f"round,pad={pad}", fc=face, ec=edge, lw=1.2))
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize)
    return Node(x, y, w, h)


def _point(p: Node | tuple[float, float], side: str) -> tuple[float, float]:
    return p.anchor(side) if isinstance(p, Node) else (float(p[0]), float(p[1]))


def connect(
    ax: Axes,
    start: Node | tuple[float, float],
    end: Node | tuple[float, float],
    label: str | None = None,
    start_side: str = "right",
    end_side: str = "left",
    via: Sequence[tuple[float, float]] = (),
    label_offset: tuple[float, float] = (0.0, 0.22),
    fontsize: float = 9.5,
) -> None:
    """Draw an arrow from ``start`` to ``end`` through the optional corner points ``via``.

    The label is written above the midpoint of the first segment (shifted by ``label_offset``).
    """
    pts = [_point(start, start_side), *via, _point(end, end_side)]
    for p, q in zip(pts[:-2], pts[1:-1]):
        ax.plot([p[0], q[0]], [p[1], q[1]], color=PALETTE["edge"], lw=1.2)
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=13,
                                 color=PALETTE["edge"], lw=1.2, shrinkA=0, shrinkB=0))
    if label:
        (x0, y0), (x1, y1) = pts[0], pts[1]
        ax.text((x0 + x1) / 2 + label_offset[0], (y0 + y1) / 2 + label_offset[1], label,
                ha="center", va="bottom", fontsize=fontsize)
