"""One figure style for every stage: colours, axes and saving.

Colours come from a colour-blind-safe categorical palette. Blue and orange
always mean benign and attack. Grey is for quantities that belong to neither
class. Violet and aqua are the first and second series of anything else.
"""

from pathlib import Path

import matplotlib.pyplot as plt

INK = "#191919"  # titles and labels
INK_2 = "#666666"  # tick labels, subtitles, captions
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
BENIGN = "#257de0"
ATTACK = "#f47230"
NEUTRAL = "#7a7a7a"
ACCENT = "#6a4ce2"
ACCENT_2 = "#00b894"


def style_axes(ax):
    """No box, a light horizontal grid behind the data, grey tick labels."""
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK_2, length=0, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, path: Path):
    """Save at 200 dpi on a white background and close the figure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
