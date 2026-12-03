"""Shared plot styling: colors, region legend, and a UPGMA tree drawer."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy.cluster.hierarchy import dendrogram  # noqa: E402

from varieties import LABELS, REGION, VARIETIES  # noqa: E402

# Single-hue sequential ramp (light -> dark blue).
SEQ = ["#f4f8fd", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
TEXT, MUTED, GRID = "#1f1f1f", "#5c5c5c", "#d9d9d9"
# Region colors: categorical slots in fixed order; MSA is a neutral gray.
REGION_COLOR = {
    "Standard": "#5c5c5c", "Gulf": "#257de0", "Yemen": "#f47230", "Iraq": "#00b894",
    "Levant": "#f2a600", "Nile": "#ee7fac", "Maghreb": "#008a17",
}
LABEL_REGION = {LABELS[v]: REGION[v] for v in VARIETIES}


def region_legend(ax, regions=None, **kw):
    regions = regions or list(dict.fromkeys(LABEL_REGION.values()))
    handles = [Line2D([], [], marker="o", linestyle="", markersize=8,
                      markerfacecolor=REGION_COLOR[r], markeredgecolor="white", label=r)
               for r in regions]
    return ax.legend(handles=handles, frameon=False, fontsize=9, labelcolor=TEXT, **kw)


def draw_tree(ax, Z, labels, support=None, title=None, xlabel=None, weak=70):
    """Draw a UPGMA tree (rightward) on `ax`.

    `support` maps a frozenset of leaf labels -> bootstrap proportion; when given,
    the % is printed at each internal node (values below `weak` in muted ink).
    """
    d = dendrogram(Z, labels=list(labels), orientation="right", ax=ax, no_plot=False,
                   color_threshold=0, above_threshold_color=SEQ[6], leaf_font_size=9.5)
    for line in ax.collections:
        line.set_linewidth(2)
    xmax = Z[:, 2].max()
    for lab in ax.get_yticklabels():
        lab.set_color(TEXT)
        ax.plot([-0.012 * xmax], [lab.get_position()[1]], marker="o", markersize=6.5,
                clip_on=False, markeredgecolor="white",
                color=REGION_COLOR[LABEL_REGION[lab.get_text()]])

    if support is not None:
        n = len(labels)
        # leaf y positions as scipy draws them: 5, 15, 25, ... in leaf order
        ypos = {leaf: 5 + 10 * k for k, leaf in enumerate(d["leaves"])}
        members = {i: frozenset([labels[i]]) for i in range(n)}
        for k, (a, b, h, _) in enumerate(Z):
            a, b = int(a), int(b)
            ypos[n + k] = (ypos[a] + ypos[b]) / 2
            members[n + k] = members[a] | members[b]
            if len(members[n + k]) == n:
                continue  # root: support is trivially 100%
            p = support.get(members[n + k], 0.0) * 100
            # just right of the junction, above the parent branch (clear of leaf labels)
            ax.text(h + 0.008 * xmax, ypos[n + k] + 1.0, f"{p:.0f}", fontsize=7.5,
                    ha="left", va="bottom",
                    color=TEXT if p >= weak else MUTED,
                    fontweight="bold" if p >= weak else "normal")

    ax.tick_params(axis="y", length=0, pad=9)
    ax.tick_params(axis="x", colors=MUTED, labelsize=8)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    if xlabel:
        ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    if title:
        ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    return d


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)
