"""Shared colors and matplotlib styling so every figure looks like one family."""

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
OFF_PIXEL = "#eceae4"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
SERIES = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA]

# Neuron states: -1 -> pale background, +1 -> dark ink.
PIXELS = ListedColormap([OFF_PIXEL, INK])
# Weights: negative (orange) <- gray -> positive (blue).
DIVERGING = LinearSegmentedColormap.from_list("div", [ORANGE, "#f1f0ec", BLUE])


def apply():
    mpl.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "axes.titleweight": "bold",
        "axes.titlesize": 12,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "text.color": INK,
        "lines.linewidth": 2,
        "font.family": "DejaVu Sans",
        "legend.frameon": False,
    })


def show_pixels(ax, state, title=None, side=12):
    ax.imshow(state.reshape(side, side), cmap=PIXELS, vmin=-1, vmax=1)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=10)
