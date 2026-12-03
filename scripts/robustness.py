"""Robustness analyses for the dialect classification.

All trees and networks here use the dialects only; MSA is treated as a
reference point (its distance to each dialect is reported separately).

  1. Bootstrap: resample the 100 concepts with replacement (B times), rebuild
     the UPGMA tree, and count how often each clade of the reference tree recurs.
  2. MSA as reference: each dialect's distance to MSA with a bootstrap 95% interval.
  3. NeighborNet (Bryant & Moulton 2004) via SplitsPy, drawn as a splits outline.
  4. Metric comparison: ldn / aligned / raw / ldnd (see distances.py).

Usage: .venv/bin/python scripts/robustness.py [--boot 1000]
Outputs (results/):
  dendrogram_bootstrap.png, bootstrap_support.csv
  msa_distance.png, msa_distance.csv
  neighbornet.png, neighbornet.nex (open in SplitsTree)
  dendrograms_by_metric.png, metric_comparison.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cophenet, linkage
from scipy.spatial.distance import squareform

sys.path.insert(0, str(Path(__file__).parent))
from distances import METRIC_LABEL, METRICS, load, per_concept  # noqa: E402
from plotting import (GRID, LABEL_REGION, MUTED, REGION_COLOR, SEQ, TEXT,  # noqa: E402
                      draw_tree, plt, region_legend, save)
from varieties import LABELS, VARIETIES  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results"
REF = "msa"
DIALECTS = [v for v in VARIETIES if v != REF]
DLABELS = [LABELS[v] for v in DIALECTS]
SEED = 0


def upgma(M: np.ndarray):
    return linkage(squareform(M, checks=False), method="average")


def clades(Z, labels) -> list[frozenset]:
    """Non-trivial clades (2..n-1 leaves) of a linkage, in merge order."""
    n = len(labels)
    members = {i: frozenset([labels[i]]) for i in range(n)}
    out = []
    for k, (a, b, *_) in enumerate(Z):
        members[n + k] = members[int(a)] | members[int(b)]
        if 1 < len(members[n + k]) < n:
            out.append(members[n + k])
    return out


def clade_heights(Z, labels) -> dict:
    n = len(labels)
    members = {i: frozenset([labels[i]]) for i in range(n)}
    out = {}
    for k, (a, b, h, _) in enumerate(Z):
        members[n + k] = members[int(a)] | members[int(b)]
        out[members[n + k]] = h
    return out


def bootstrap(arr: np.ndarray, labels, ref_clades, idx) -> dict:
    counts = dict.fromkeys(ref_clades, 0)
    for s in idx:
        for c in set(clades(upgma(arr[s].mean(0)), labels)) & counts.keys():
            counts[c] += 1
    return {c: k / len(idx) for c, k in counts.items()}


# ---------------------------------------------------------------- NeighborNet
class _ZeroedNumpy:
    """numpy proxy whose `empty` returns zeros.

    SplitsPy 0.0.10 builds its working matrices with np.empty and reads cells it
    never wrote, so NeighborNet's circular ordering varies between runs depending
    on leftover memory. Zero-initializing makes it deterministic."""
    empty = staticmethod(np.zeros)

    def __getattr__(self, name):
        return getattr(np, name)


def neighbornet(M: pd.DataFrame, png: Path, nex: Path) -> float:
    import splitspy.nnet.nnet_cycle as nnet_cycle
    import splitspy.nnet.nnet_splits as nnet_splits
    from splitspy.nnet import nnet_algo
    nnet_cycle.np = nnet_splits.np = _ZeroedNumpy()
    from splitspy.outlines import outline_algo
    from splitspy.splits import splits_io
    from splitspy.splits.basic_split import split_dist

    labels = list(M.index)
    mat = M.values.tolist()
    cycle, splits = nnet_algo.neighbor_net(labels, mat)
    # Least-squares fit, computed here: splitspy's distances.ls_fit uses `*=`
    # where it should use `+=`, so it always reports 100%.
    sd = np.array(split_dist(len(labels), splits))[1:, 1:]
    d = M.values
    fit = 1 - ((d - sd) ** 2).sum() / (d ** 2).sum()
    splits_io.print_splits_nexus(labels, splits, cycle, fit * 100, filename=str(nex))

    graph, _ = outline_algo.compute(labels, cycle, splits)
    fig, ax = plt.subplots(figsize=(11, 10), dpi=160)
    for e in graph.edges():
        (x1, y1), (x2, y2) = e.src().pos, e.tar().pos
        ax.plot([x1, x2], [y1, y2], color=SEQ[6], linewidth=1.3, solid_capstyle="round", zorder=1)
    pts = {v.label: np.array(v.pos) for v in graph.nodes() if v.label}
    centre = np.mean([v.pos for v in graph.nodes()], axis=0)
    span = np.ptp(np.array([v.pos for v in graph.nodes()]), axis=0).max()
    for name, xy in pts.items():
        ax.scatter(*xy, s=110, color=REGION_COLOR[LABEL_REGION[name]],
                   edgecolors="white", linewidths=1.5, zorder=3)
    # scale bar
    x0, y0 = np.min([p for p in pts.values()], axis=0) - [0, 0.06 * span]
    ax.plot([x0, x0 + 0.05], [y0, y0], color=TEXT, linewidth=1.5)
    ax.text(x0 + 0.025, y0 - 0.01 * span, "0.05", ha="center", va="top", fontsize=8, color=MUTED)
    ax.set_aspect("equal")
    ax.margins(0.14)
    ax.axis("off")
    _place_labels(fig, ax, pts, centre, span)
    ax.set_title("NeighborNet of Arabic dialects (MSA excluded)", color=TEXT, fontsize=13, loc="left")
    region_legend(ax, regions=[r for r in REGION_COLOR if r != "Standard"], loc="upper right")
    ax.text(0, -0.01,
            "Mean normalized Levenshtein distance (LDN), Swadesh 100. Parallel edges = one split; "
            "edge length = split weight.\nBoxes show conflicting signal (contact / dialect "
            f"continuum) that a tree cannot. Least-squares fit = {fit:.1%}. Bryant & Moulton (2004), via SplitsPy.",
            transform=ax.transAxes, fontsize=8, color=MUTED, va="top")
    save(fig, png)
    return fit


def _place_labels(fig, ax, pts: dict, centre, span) -> None:
    """Greedy label placement: try outward-first directions at growing radii
    until the label's box clears every node and every label already placed.
    Labels pushed far from their node get a thin leader line."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    node_px = [ax.transData.transform(p) for p in pts.values()]
    # nodes drawn on (almost) the same spot share one label, e.g. "Emirati / Qatari"
    merged = {}
    for name, xy in pts.items():
        for key in merged:
            if np.linalg.norm(merged[key][1] - xy) < 0.012 * span:
                merged[key][0].append(name)
                break
        else:
            merged[name] = ([name], xy)
    pts = {" / ".join(names): xy for names, xy in merged.values()}
    placed = []
    # place crowded nodes first (most neighbours within 6% of span)
    crowd = {n: sum(np.linalg.norm(p - q) < 0.06 * span for q in pts.values()) for n, p in pts.items()}
    for name in sorted(pts, key=lambda n: -crowd[n]):
        xy = pts[name]
        out = xy - centre
        base = np.arctan2(out[1], out[0])
        angles = base + np.radians([0, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180])
        done = False
        for r in (0.025, 0.045, 0.07, 0.1):
            for a in angles:
                d = np.array([np.cos(a), np.sin(a)])
                t = ax.text(*(xy + d * r * span), name, fontsize=10, fontweight="bold", color=TEXT,
                            zorder=4, ha="left" if d[0] > 0.3 else "right" if d[0] < -0.3 else "center",
                            va="bottom" if d[1] > 0.3 else "top" if d[1] < -0.3 else "center")
                bb = t.get_window_extent(rend).expanded(1.08, 1.15)
                clash = any(bb.overlaps(o) for o in placed) or any(
                    bb.contains(*p) for p in node_px)
                if not clash:
                    placed.append(bb)
                    if r > 0.03:
                        ax.plot(*zip(xy, xy + d * (r - 0.008) * span), color=MUTED,
                                linewidth=0.6, zorder=2)
                    done = True
                    break
                t.remove()
            if done:
                break
        if not done:  # fall back to the outward position
            ax.text(*(xy + out / (np.linalg.norm(out) or 1) * 0.025 * span), name,
                    fontsize=10, fontweight="bold", color=TEXT, zorder=4)


# ---------------------------------------------------------------- MSA chart
def plot_msa(df: pd.DataFrame, path: Path) -> None:
    df = df.sort_values("distance")
    fig, ax = plt.subplots(figsize=(8, 0.36 * len(df) + 1.4), dpi=160)
    y = np.arange(len(df))
    colors = [REGION_COLOR[LABEL_REGION[n]] for n in df.index]
    ax.barh(y, df["distance"], color=colors, height=0.62, zorder=2)
    ax.errorbar(df["distance"], y, xerr=[df["distance"] - df["lo95"], df["hi95"] - df["distance"]],
                fmt="none", ecolor=TEXT, elinewidth=1, capsize=2.5, zorder=3)
    for k, (name, r) in enumerate(df.iterrows()):
        ax.text(r["hi95"] + 0.006, k, f"{r['distance']:.2f}", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(y, df.index, fontsize=9.5, color=TEXT)
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", colors=MUTED, labelsize=8)
    ax.set_xlim(0, df["hi95"].max() * 1.12)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.set_xlabel("mean normalized Levenshtein distance to MSA (whiskers: bootstrap 95% interval)",
                  color=MUTED, fontsize=9)
    ax.set_title("How far each dialect is from MSA", color=TEXT, fontsize=12, loc="left")
    region_legend(ax, regions=[r for r in REGION_COLOR if r != "Standard"],
                  loc="upper left", bbox_to_anchor=(1.01, 1.0))
    save(fig, path)


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000, help="bootstrap replicates")
    B = ap.parse_args().boot
    OUT.mkdir(exist_ok=True)

    words = load()
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(words), size=(B, len(words)))
    di = [VARIETIES.index(v) for v in DIALECTS]
    ri = VARIETIES.index(REF)

    results = {}
    for metric in METRICS:
        arr = per_concept(words, metric, VARIETIES)
        dial = arr[:, di][:, :, di]
        M = dial.mean(0)
        Z = upgma(M)
        cl = clades(Z, DLABELS)
        results[metric] = dict(arr=arr, dial=dial, M=M, Z=Z, clades=cl,
                               support=bootstrap(dial, DLABELS, cl, idx),
                               coph=cophenet(Z, squareform(M, checks=False))[0])
        print(f"{metric:8} cophenetic r = {results[metric]['coph']:.3f}")

    # 1. bootstrap on the main (ldn) tree
    main_ = results["ldn"]
    fig, ax = plt.subplots(figsize=(8.5, 0.4 * len(DLABELS) + 1.8), dpi=160)
    draw_tree(ax, main_["Z"], DLABELS, support=main_["support"],
              title=f"Arabic dialects: UPGMA tree with bootstrap support ({B} replicates)",
              xlabel="mean normalized Levenshtein distance (LDN)")
    region_legend(ax, regions=[r for r in REGION_COLOR if r != "Standard"],
                  loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax.text(0, -0.09, "Numbers: % of bootstrap trees (concepts resampled with replacement) that contain "
            "the clade.\nBold ≥ 70%; lighter values are weakly supported.",
            transform=ax.transAxes, fontsize=8, color=MUTED, va="top")
    save(fig, OUT / "dendrogram_bootstrap.png")
    heights = clade_heights(main_["Z"], DLABELS)
    pd.DataFrame(
        [{"clade": " + ".join(sorted(c)), "size": len(c), "height": round(heights[c], 4),
          **{f"support_{m}": round(_support_any(results[m], c, idx, B), 3) for m in METRICS}}
         for c in main_["clades"]]
    ).to_csv(OUT / "bootstrap_support.csv", index=False)

    # 2. MSA as reference
    arr = main_["arr"]
    to_msa = arr[:, ri, di]  # concept x dialect
    boot = np.array([to_msa[s].mean(0) for s in idx])
    msa = pd.DataFrame({"distance": to_msa.mean(0),
                        "lo95": np.percentile(boot, 2.5, axis=0),
                        "hi95": np.percentile(boot, 97.5, axis=0),
                        "region": [LABEL_REGION[x] for x in DLABELS]}, index=DLABELS)
    msa.index.name = "dialect"
    msa.round(4).to_csv(OUT / "msa_distance.csv")
    plot_msa(msa, OUT / "msa_distance.png")

    # 3. NeighborNet
    fit = neighbornet(pd.DataFrame(main_["M"], index=DLABELS, columns=DLABELS),
                      OUT / "neighbornet.png", OUT / "neighbornet.nex")

    # 4. metric comparison
    ref_cl = set(main_["clades"])
    rows = []
    for m in METRICS:
        r = results[m]
        iu = np.triu_indices(len(DLABELS), 1)
        rows.append({
            "metric": m, "description": METRIC_LABEL[m],
            "cophenetic_r": round(r["coph"], 4),
            "pearson_r_vs_ldn": round(np.corrcoef(r["M"][iu], main_["M"][iu])[0, 1], 4),
            "ldn_clades_recovered": f"{len(ref_cl & set(r['clades']))}/{len(ref_cl)}",
            "mean_bootstrap_support": round(np.mean(list(r["support"].values())), 3),
        })
    comp = pd.DataFrame(rows)
    comp.to_csv(OUT / "metric_comparison.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(15, 13), dpi=150)
    for ax, m in zip(axes.flat, METRICS):
        r = results[m]
        draw_tree(ax, r["Z"], DLABELS, support=r["support"],
                  title=f"{METRIC_LABEL[m]}   (cophenetic r = {r['coph']:.2f})")
    fig.suptitle("UPGMA trees under four string-distance metrics (bootstrap % at nodes; MSA excluded)",
                 x=0.01, ha="left", color=TEXT, fontsize=13)
    region_legend(axes.flat[1], regions=[r for r in REGION_COLOR if r != "Standard"],
                  loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(fig, OUT / "dendrograms_by_metric.png")

    # console summary
    pd.set_option("display.width", 200)
    print(f"\nBootstrap support, LDN tree ({B} replicates):")
    for c in sorted(main_["clades"], key=len):
        print(f"  {main_['support'][c]:5.0%}  {', '.join(sorted(c))}")
    print("\nDistance to MSA (95% bootstrap interval):")
    for n, r in msa.sort_values("distance").iterrows():
        print(f"  {n:14} {r['distance']:.3f}  [{r['lo95']:.3f}, {r['hi95']:.3f}]")
    print(f"\nNeighborNet least-squares fit: {fit:.1%}")
    print("\nMetric comparison:")
    print(comp.to_string(index=False))
    print(f"\nWrote results to {OUT}")


def _support_any(r: dict, clade: frozenset, idx, B: int) -> float:
    """Support for `clade` under metric r, even if r's own tree lacks it."""
    if clade in r["support"]:
        return r["support"][clade]
    hits = sum(clade in set(clades(upgma(r["dial"][s].mean(0)), DLABELS)) for s in idx)
    return hits / B


if __name__ == "__main__":
    main()
