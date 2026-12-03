"""Levenshtein distances between Arabic varieties over the Swadesh-100 lists.

For each pair of varieties and each concept, compute the Levenshtein distance
between the `latin` forms, normalized by the length of the longer word
(0 = identical, 1 = nothing in common). The pair's distance is the mean over
the 100 concepts.

Usage: .venv/bin/python scripts/compute_distance.py
Outputs (in results/):
  per_concept.csv         long table: concept, pair, both forms, raw and normalized distance
  distance_matrix.csv     mean normalized distance (variety x variety)
  raw_distance_matrix.csv mean raw edit count (variety x variety)
  heatmap.png             the normalized distance matrix
  dendrogram.png          UPGMA (average-linkage) tree from the normalized matrix
  network.png             distance network; edge length ~ distance,
                          nearest-neighbour edges labeled
"""
import itertools
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from rapidfuzz.distance import Levenshtein
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform

sys.path.insert(0, str(Path(__file__).parent))
from distances import load  # noqa: E402
from plotting import GRID, LABEL_REGION, MUTED, REGION_COLOR, SEQ, TEXT, plt, region_legend  # noqa: E402
from varieties import LABELS, VARIETIES  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
N_NEIGHBOURS = 2  # labeled edges per node in the network plot


def compute(words: pd.DataFrame):
    rows = []
    n = len(VARIETIES)
    norm = np.zeros((n, n))
    raw = np.zeros((n, n))
    for (i, a), (j, b) in itertools.combinations(enumerate(VARIETIES), 2):
        d_raw = [Levenshtein.distance(x, y) for x, y in zip(words[a], words[b])]
        d_norm = [Levenshtein.normalized_distance(x, y) for x, y in zip(words[a], words[b])]
        norm[i, j] = norm[j, i] = np.mean(d_norm)
        raw[i, j] = raw[j, i] = np.mean(d_raw)
        for cid, concept, x, y, r, nd in zip(words.index, words["concept"], words[a], words[b], d_raw, d_norm):
            rows.append({"id": int(cid), "concept": concept, "variety_a": a, "variety_b": b,
                         "form_a": x, "form_b": y, "levenshtein": r, "normalized": round(nd, 4)})
    labels = [LABELS[v] for v in VARIETIES]
    return (pd.DataFrame(rows),
            pd.DataFrame(norm, index=labels, columns=labels),
            pd.DataFrame(raw, index=labels, columns=labels))


def plot_heatmap(m: pd.DataFrame, path: Path) -> None:
    n = len(m)
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ)
    fig, ax = plt.subplots(figsize=(3 + 0.62 * n, 2.2 + 0.55 * n), dpi=160)
    im = ax.imshow(m.values, cmap=cmap, vmin=0, vmax=max(0.6, m.values.max()))
    ax.set_xticks(range(n), m.columns, rotation=40, ha="right", fontsize=9)
    ax.set_yticks(range(n), m.index, fontsize=9)
    # region color marks the tick labels' identity alongside the text
    for lab in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
        lab.set_color(TEXT)
    for k, name in enumerate(m.index):
        c = REGION_COLOR[LABEL_REGION[name]]
        ax.add_patch(plt.Rectangle((-0.5, k - 0.5), -0.25, 1, color=c, clip_on=False, lw=0))
        ax.add_patch(plt.Rectangle((k - 0.5, n - 0.5), 1, 0.25, color=c, clip_on=False, lw=0))
    ax.set_xticks(np.arange(-.5, n), minor=True)
    ax.set_yticks(np.arange(-.5, n), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0, pad=14)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            v = m.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if im.norm(v) > 0.55 else TEXT)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=MUTED, labelsize=8, length=0)
    cb.set_label("mean normalized Levenshtein distance", color=MUTED, fontsize=9)
    ax.set_title("Lexical-phonetic distance between Arabic varieties (Swadesh 100)",
                 color=TEXT, fontsize=12, loc="left", pad=12)
    region_legend(ax, loc="upper left", bbox_to_anchor=(1.12, 1.0), title=None)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def plot_dendrogram(m: pd.DataFrame, path: Path) -> None:
    Z = linkage(squareform(m.values, checks=False), method="average")
    fig, ax = plt.subplots(figsize=(8, 0.38 * len(m) + 1.6), dpi=160)
    dendrogram(Z, labels=list(m.index), orientation="right", ax=ax,
               color_threshold=0, above_threshold_color=SEQ[6], leaf_font_size=10)
    for line in ax.collections:
        line.set_linewidth(2)
    for lab in ax.get_yticklabels():
        lab.set_color(TEXT)
        x0 = -0.004
        ax.plot([x0], [lab.get_position()[1]], marker="o", markersize=7, clip_on=False,
                color=REGION_COLOR[LABEL_REGION[lab.get_text()]], markeredgecolor="white")
    ax.tick_params(axis="y", length=0, pad=10)
    ax.tick_params(axis="x", colors=MUTED, labelsize=8)
    ax.set_xlabel("mean normalized Levenshtein distance (UPGMA)", color=MUTED, fontsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.set_title("Clustering of Arabic varieties", color=TEXT, fontsize=12, loc="left")
    region_legend(ax, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def plot_network(m: pd.DataFrame, path: Path) -> float:
    """One node per variety, one edge per pair.

    Nodes are placed with Kamada-Kawai using the distances as target edge
    lengths, so on-page distance approximates linguistic distance. Every edge is
    drawn faintly; each variety's N_NEIGHBOURS closest links are drawn bold and
    labeled with the exact value. Returns the correlation between drawn and true lengths.
    """
    names = list(m.index)
    G = nx.Graph()
    for a, b in itertools.combinations(names, 2):
        G.add_edge(a, b, distance=float(m.loc[a, b]))
    dist = {a: {b: m.loc[a, b] for b in names} for a in names}
    pos = nx.kamada_kawai_layout(G, dist=dist)

    drawn = [np.linalg.norm(pos[a] - pos[b]) for a, b in G.edges]
    true = [d for *_, d in G.edges(data="distance")]
    fit = float(np.corrcoef(drawn, true)[0, 1])

    key = []
    for a in names:
        near = sorted((b for b in names if b != a), key=lambda b: m.loc[a, b])[:N_NEIGHBOURS]
        key += [tuple(sorted((a, b))) for b in near]
    key = sorted(set(key), key=lambda e: m.loc[e[0], e[1]])
    dmin, dmax = min(true), max(true)
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ[2:])

    fig, ax = plt.subplots(figsize=(12, 10), dpi=160)
    for a, b in G.edges:  # background: all pairs
        ax.plot(*zip(pos[a], pos[b]), color=GRID, linewidth=0.6, alpha=0.6, zorder=1)

    span = np.ptp(np.array(list(pos.values())), axis=0).max()
    min_gap = 0.05 * span
    taken = list(pos.values())
    centroid = np.mean(list(pos.values()), axis=0)
    for a, b in key:
        d = m.loc[a, b]
        c = 1 - (d - dmin) / (dmax - dmin)
        p, q = pos[a], pos[b]
        ax.plot(*zip(p, q), color=cmap(0.2 + 0.8 * c), linewidth=1.2 + 4 * c,
                solid_capstyle="round", zorder=2 + c)
        if np.linalg.norm(q - p) < 2.2 * min_gap:
            normal = np.array([-(q - p)[1], (q - p)[0]])
            normal /= np.linalg.norm(normal)
            mid = (p + q) / 2
            spot = mid + np.sign(normal @ (mid - centroid) or 1) * normal * 0.6 * min_gap
        else:
            cands = [p + t * (q - p) for t in (0.5, 0.4, 0.6, 0.32, 0.68)]
            spot = max(cands, key=lambda s: min(np.linalg.norm(s - o) for o in taken))
        taken.append(spot)
        ax.text(*spot, f"{d:.2f}", fontsize=7.5, color=TEXT, ha="center", va="center", zorder=4,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=GRID, lw=0.6))

    for name, xy in pos.items():
        ax.scatter(*xy, s=200, color=REGION_COLOR[LABEL_REGION[name]],
                   edgecolors="white", linewidths=2, zorder=5)
        nearest = min((pos[o] for o in pos if o != name), key=lambda o: np.linalg.norm(o - xy))
        out = xy - centroid
        out = out / (np.linalg.norm(out) or 1)
        apart = (xy - nearest) / (np.linalg.norm(xy - nearest) or 1)
        v = out + apart
        v /= np.linalg.norm(v) or 1
        ax.annotate(name, xy, xytext=tuple(v * 16), textcoords="offset points",
                    ha="left" if v[0] > 0.3 else "right" if v[0] < -0.3 else "center",
                    va="bottom" if v[1] > 0.3 else "top" if v[1] < -0.3 else "center",
                    fontsize=10, color=TEXT, zorder=6, fontweight="bold")
    ax.set_aspect("equal")
    ax.margins(0.1)
    ax.axis("off")
    ax.set_title("Arabic varieties as a distance network", color=TEXT, fontsize=13, loc="left")
    region_legend(ax, loc="upper right")
    ax.text(0, -0.01,
            "Position: laid out so on-page distance approximates the mean normalized Levenshtein "
            f"distance (drawn vs. true r = {fit:.3f}).\nGray lines: all {G.number_of_edges()} pairs. "
            f"Bold, labeled lines: each variety's {N_NEIGHBOURS} nearest neighbours; thicker/darker = closer. "
            "Full values: results/distance_matrix.csv.",
            transform=ax.transAxes, fontsize=8, color=MUTED, va="top")
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return fit


def main() -> None:
    OUT.mkdir(exist_ok=True)
    words = load()
    per_concept, norm, raw = compute(words)
    per_concept.to_csv(OUT / "per_concept.csv", index=False)
    norm.round(4).to_csv(OUT / "distance_matrix.csv")
    raw.round(3).to_csv(OUT / "raw_distance_matrix.csv")
    plot_heatmap(norm, OUT / "heatmap.png")
    plot_dendrogram(norm, OUT / "dendrogram.png")
    fit = plot_network(norm, OUT / "network.png")

    pd.set_option("display.width", 250)
    print("Mean normalized Levenshtein distance:\n")
    print(norm.round(2).to_string(), "\n")
    print("Nearest neighbour of each variety:")
    for a in norm.index:
        row = norm.loc[a].drop(a)
        print(f"  {a:14} -> {row.idxmin():14} {row.min():.3f}")
    print("\nDistance from MSA, closest first:")
    print(norm["MSA"].drop("MSA").sort_values().round(3).to_string())
    print("\nConcepts that differ most across all pairs (mean normalized distance):")
    top = per_concept.groupby("concept")["normalized"].mean().sort_values(ascending=False)
    print(top.head(10).round(3).to_string())
    print(f"\nNetwork layout: drawn vs. true edge length r = {fit:.3f}")
    print(f"Wrote results to {OUT}")


if __name__ == "__main__":
    main()
