"""Validation checks: how much should we trust the dialect tree?

Each check asks whether the clades of the reference tree (UPGMA on mean LDN,
dialects only, as in robustness.py) survive a different perturbation:

  1. Uncertain entries: entries flagged "uncertain" in `notes` are dropped
     (treated as missing) and the tree and bootstrap are recomputed.
  2. Geography: Mantel test of linguistic distance against log great-circle
     distance between reference cities (an independent sanity check).
  3. Clustering method: Neighbor-Joining, Ward, complete and single linkage,
     plus noisy clustering (Nerbonne et al. 2008): UPGMA on the matrix with
     uniform noise in [0, c*sigma] added to each cell, 1000 times (c = NOISE_C).
  4. Semantic fields: leave one field out (pronouns, body parts, verbs, ...)
     and rebuild the tree.

Usage: .venv/bin/python scripts/validation.py [--boot 1000]
Outputs (results/):
  sensitivity_uncertain.csv, sensitivity_pairs.csv, dendrogram_no_uncertain.png
  geography.csv, geography.png
  method_comparison.csv, jackknife_fields.csv
  clade_robustness.png (summary of all checks)
"""
import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

sys.path.insert(0, str(Path(__file__).parent))
from distances import load, per_concept  # noqa: E402
from plotting import (GRID, LABEL_REGION, MUTED, REGION_COLOR, SEQ, TEXT,  # noqa: E402
                      draw_tree, plt, region_legend, save)
from robustness import DIALECTS, DLABELS, OUT, SEED, clades, upgma  # noqa: E402
from varieties import COORDS, VARIETIES  # noqa: E402

NOISE_C = 0.2  # noisy-clustering noise, as a fraction of the std of the distances (Gabmap default)
DIALECT_REGIONS = [r for r in REGION_COLOR if r != "Standard"]

# Swadesh-100 ids -> semantic field, for the leave-one-field-out jackknife.
FIELD_RANGES = {
    "pronouns & function words": [range(1, 10)],
    "quantity & size": [range(10, 16)],
    "people & animals": [range(16, 23)],
    "plants": [range(23, 28)],
    "body": [range(28, 54)],
    "verbs": [range(54, 72), [84]],
    "nature": [range(72, 84), [85, 86, 92]],
    "properties & other": [range(87, 92), range(93, 101)],
}
FIELD = {i: f for f, rs in FIELD_RANGES.items() for r in rs for i in r}
assert sorted(FIELD) == list(range(1, 101))


# ---------------------------------------------------------------- helpers
def boot_support(arr: np.ndarray, ref_clades, idx) -> dict:
    """Bootstrap support like robustness.bootstrap, but NaN-aware."""
    counts = dict.fromkeys(ref_clades, 0)
    for s in idx:
        for c in set(clades(upgma(np.nanmean(arr[s], 0)), DLABELS)) & counts.keys():
            counts[c] += 1
    return {c: k / len(idx) for c, k in counts.items()}


def nj_splits(M: np.ndarray, labels) -> set:
    """Neighbor-Joining (Saitou & Nei 1987). Returns the non-trivial splits of
    the unrooted tree, each given as both of its sides (frozensets)."""
    D = M.astype(float).copy()
    active = [frozenset([x]) for x in labels]
    n_all = len(labels)
    found = []
    while len(active) > 3:
        n = len(active)
        r = D.sum(1)
        Q = (n - 2) * D - r[:, None] - r[None, :]
        np.fill_diagonal(Q, np.inf)
        i, j = np.unravel_index(np.argmin(Q), Q.shape)
        new = (D[i] + D[j] - D[i, j]) / 2
        keep = [k for k in range(n) if k not in (i, j)]
        D = np.block([[D[np.ix_(keep, keep)], new[keep][:, None]],
                      [new[keep][None, :], np.zeros((1, 1))]])
        active = [active[k] for k in keep] + [active[i] | active[j]]
        found.append(active[-1])
    found += active  # the three edges at the final centre node
    full = frozenset(labels)
    out = set()
    for c in found:
        if 2 <= len(c) <= n_all - 2:
            out |= {c, full - c}
    return out


def mantel(A: np.ndarray, B: np.ndarray, perms: int, rng) -> tuple[float, float]:
    iu = np.triu_indices(len(A), 1)
    r = np.corrcoef(A[iu], B[iu])[0, 1]
    hits = 0
    for _ in range(perms):
        p = rng.permutation(len(A))
        hits += np.corrcoef(A[np.ix_(p, p)][iu], B[iu])[0, 1] >= r
    return r, (hits + 1) / (perms + 1)


def haversine_km(a, b) -> float:
    (la1, lo1), (la2, lo2) = np.radians(a), np.radians(b)
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(h))


def clade_name(c: frozenset) -> str:
    """Readable name: whole regions by name, otherwise the member dialects."""
    parts = []
    for reg in DIALECT_REGIONS:
        members = [x for x in DLABELS if LABEL_REGION[x] == reg]
        inside = [x for x in members if x in c]
        if inside and len(inside) == len(members) and len(members) > 1:
            parts.append(reg)
        else:
            parts += inside
    return " + ".join(parts)


# ---------------------------------------------------------------- plots
def plot_geography(df: pd.DataFrame, r: float, p: float, slope, icept, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 6.2), dpi=160)
    cross = df[df["region"] == "between regions"]
    ax.scatter(cross["km"], cross["ldn"], s=26, color="#b3b3b3", edgecolors="white",
               linewidths=0.6, zorder=2, label="between regions")
    for reg in DIALECT_REGIONS:
        sub = df[df["region"] == reg]
        if len(sub):
            ax.scatter(sub["km"], sub["ldn"], s=44, color=REGION_COLOR[reg], edgecolors="white",
                       linewidths=1.2, zorder=3, label=f"within {reg}")
    xs = np.geomspace(max(df["km"].min() * 0.9, 10 ** (-icept / slope)), df["km"].max() * 1.1, 50)
    ax.plot(xs, icept + slope * np.log10(xs), color=TEXT, linewidth=1.5, zorder=1)
    top = df.reindex(df["residual"].abs().sort_values(ascending=False).index).head(6)
    # pairs far above the line: label next to the dot; pairs below: a stacked
    # list in the empty lower-right corner, ordered by LDN so leaders don't cross
    lab = dict(fontsize=8, color=TEXT,
               arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.6, shrinkA=2, shrinkB=4))
    for _, row in top[top["residual"] > 0].iterrows():
        ax.annotate(f"{row['a']}–{row['b']}", (row["km"], row["ldn"]), xytext=(12, 22),
                    textcoords="offset points", ha="left", va="bottom", **lab)
    below = top[top["residual"] <= 0].sort_values("ldn", ascending=False)
    x_list = df["km"].max() * 0.42
    for k, (_, row) in enumerate(below.iterrows()):
        ax.annotate(f"{row['a']}–{row['b']}", (row["km"], row["ldn"]),
                    xytext=(x_list, 0.16 - 0.032 * k), textcoords="data",
                    ha="left", va="center", **lab)
    ax.set_ylim(bottom=min(-0.03, df["ldn"].min() - 0.08))
    ax.set_xscale("log")
    ax.set_xlabel("great-circle distance between reference cities (km, log scale)", color=MUTED, fontsize=9)
    ax.set_ylabel("mean normalized Levenshtein distance (LDN)", color=MUTED, fontsize=9)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.set_title("Linguistic vs geographic distance, all dialect pairs", color=TEXT, fontsize=12, loc="left")
    ax.legend(frameon=False, fontsize=8.5, labelcolor=TEXT, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.text(0, -0.13, f"Line: least-squares fit LDN = a + b·log10(km). Mantel r = {r:.2f} "
            f"(p = {p:.4f}, 9,999 permutations). Labeled: the six pairs farthest from the line.",
            transform=ax.transAxes, fontsize=8, color=MUTED, va="top")
    save(fig, path)


def plot_summary(tab: pd.DataFrame, path: Path) -> None:
    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    fig, ax = plt.subplots(figsize=(10.5, 0.42 * len(tab) + 2.2), dpi=160)
    vals = tab.to_numpy(float)
    ax.imshow(vals, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for (i, j), v in np.ndenumerate(vals):
        ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=8.5,
                color="white" if v > 0.55 else TEXT)
    ax.set_xticks(range(tab.shape[1]), tab.columns, fontsize=8.5, color=TEXT)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(tab)), tab.index, fontsize=9, color=TEXT)
    ax.tick_params(length=0)
    ax.set_xticks(np.arange(tab.shape[1] + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(tab) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("How robust is each clade of the dialect tree?", color=TEXT, fontsize=12,
                 loc="left", pad=36)
    fig.text(0.01, 0.01,
             "Rows: clades of the reference UPGMA tree (LDN, MSA excluded), smallest first; "
             "(n) = number of dialects.\n"
             "Columns: bootstrap support with all entries, and with 'uncertain' entries dropped; "
             f"share of noisy-clustering runs (noise c = {NOISE_C}σ);\n"
             "share of 4 other methods (NJ, Ward, complete, single) recovering the clade; "
             "share of 8 semantic fields whose removal keeps it.",
             fontsize=7.8, color=MUTED, va="bottom")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000, help="bootstrap / noise replicates")
    B = ap.parse_args().boot
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)

    words, unc = load(VARIETIES, with_uncertain=True)
    idx = rng.integers(0, len(words), size=(B, len(words)))  # same draw as robustness.py
    arr = per_concept(words, "ldn", DIALECTS)
    M = arr.mean(0)
    ref = clades(upgma(M), DLABELS)
    names = {c: clade_name(c) for c in ref}
    order = sorted(ref, key=lambda c: (len(c), names[c]))
    support = boot_support(arr, ref, idx)

    # 1. uncertain entries dropped
    arr_m = per_concept(words, "ldn", DIALECTS, mask=unc)
    M_m = np.nanmean(arr_m, 0)
    Z_m = upgma(M_m)
    cl_m = clades(Z_m, DLABELS)
    support_m = boot_support(arr_m, ref, idx)
    iu = np.triu_indices(len(DLABELS), 1)
    r_mask = np.corrcoef(M[iu], M_m[iu])[0, 1]
    pd.DataFrame([{"clade": names[c], "members": " + ".join(sorted(c)),
                   "support_all": support[c], "support_no_uncertain": support_m[c],
                   "in_tree_no_uncertain": c in cl_m} for c in order]
                 ).round(3).to_csv(OUT / "sensitivity_uncertain.csv", index=False)
    n_unc = unc[DIALECTS].sum()
    pairs = pd.DataFrame([{"a": DLABELS[i], "b": DLABELS[j], "ldn_all": M[i, j],
                           "ldn_no_uncertain": M_m[i, j], "change": M_m[i, j] - M[i, j],
                           "concepts_used": int((~np.isnan(arr_m[:, i, j])).sum())}
                          for i, j in zip(*iu)])
    pairs.reindex(pairs["change"].abs().sort_values(ascending=False).index).round(4).to_csv(
        OUT / "sensitivity_pairs.csv", index=False)
    full_support_m = boot_support(arr_m, cl_m, idx)
    fig, ax = plt.subplots(figsize=(8.5, 0.4 * len(DLABELS) + 1.8), dpi=160)
    draw_tree(ax, Z_m, DLABELS, support=full_support_m,
              title=f"Dialect tree with 'uncertain' entries dropped ({int(n_unc.sum())} entries)",
              xlabel="mean normalized Levenshtein distance (LDN), over the concepts each pair has")
    region_legend(ax, regions=DIALECT_REGIONS, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax.text(0, -0.09, f"Numbers: bootstrap % ({B} replicates). Matrix correlation with the full "
            f"data: r = {r_mask:.3f}.\nClades absent from the full-data tree: "
            f"{', '.join(clade_name(c) for c in cl_m if c not in ref) or 'none'}.",
            transform=ax.transAxes, fontsize=8, color=MUTED, va="top")
    save(fig, OUT / "dendrogram_no_uncertain.png")

    # 2. geography
    G = np.array([[haversine_km(COORDS[a], COORDS[b]) if a != b else 0.0 for b in DIALECTS]
                  for a in DIALECTS])
    logG = np.log10(np.where(G > 0, G, 1))
    r_geo, p_geo = mantel(M, logG, 9999, np.random.default_rng(SEED))
    slope, icept = np.polyfit(logG[iu], M[iu], 1)
    geo = pd.DataFrame({"a": [DLABELS[i] for i in iu[0]], "b": [DLABELS[j] for j in iu[1]],
                        "km": G[iu].round(0), "ldn": M[iu]})
    geo["predicted"] = icept + slope * np.log10(geo["km"])
    geo["residual"] = geo["ldn"] - geo["predicted"]
    geo["region"] = [LABEL_REGION[a] if LABEL_REGION[a] == LABEL_REGION[b] else "between regions"
                     for a, b in zip(geo["a"], geo["b"])]
    geo.round(4).to_csv(OUT / "geography.csv", index=False)
    plot_geography(geo, r_geo, p_geo, slope, icept, OUT / "geography.png")

    # 3. clustering methods + noisy clustering
    cond = squareform(M, checks=False)
    method_clades = {m: set(clades(linkage(cond, method=m), DLABELS))
                     for m in ("ward", "complete", "single")}
    method_clades["nj"] = nj_splits(M, DLABELS)
    sigma = M[iu].std()
    noisy = dict.fromkeys(ref, 0)
    nrng = np.random.default_rng(SEED)
    for _ in range(B):
        E = np.zeros_like(M)
        E[iu] = nrng.uniform(0, NOISE_C * sigma, len(iu[0]))
        for c in set(clades(upgma(M + E + E.T), DLABELS)) & noisy.keys():
            noisy[c] += 1
    methods = pd.DataFrame([{"clade": names[c], "members": " + ".join(sorted(c)),
                             "upgma": True, **{m: c in s for m, s in method_clades.items()},
                             "noisy_upgma": noisy[c] / B} for c in order])
    methods.round(3).to_csv(OUT / "method_comparison.csv", index=False)

    # 4. leave one semantic field out
    ids = words.index.astype(int).to_numpy()
    jack = {}
    for f in FIELD_RANGES:
        keep = np.array([FIELD[i] != f for i in ids])
        jack[f] = set(clades(upgma(arr[keep].mean(0)), DLABELS))
    jk = pd.DataFrame([{"clade": names[c], **{f: c in s for f, s in jack.items()}} for c in order],
                      dtype=object)
    jk.loc[len(jk)] = {"clade": "(concepts in field)",
                       **{f: sum(FIELD[i] == f for i in ids) for f in FIELD_RANGES}}
    jk.to_csv(OUT / "jackknife_fields.csv", index=False)

    # 5. summary
    alt = ["nj", "ward", "complete", "single"]
    tab = pd.DataFrame({
        "bootstrap": [support[c] for c in order],
        "bootstrap,\nno uncertain": [support_m[c] for c in order],
        "noisy\nclustering": [noisy[c] / B for c in order],
        "other\nmethods": [np.mean([c in method_clades[m] for m in alt]) for c in order],
        "field\njackknife": [np.mean([c in jack[f] for f in jack]) for c in order],
    }, index=[f"{names[c]}  ({len(c)})" for c in order])
    plot_summary(tab, OUT / "clade_robustness.png")

    # console
    print(f"Uncertain entries dropped: {int(n_unc.sum())} "
          f"({', '.join(f'{k} {v}' for k, v in n_unc[n_unc > 0].sort_values(ascending=False).items())})")
    print(f"  matrix r (all vs no-uncertain) = {r_mask:.3f}; "
          f"reference clades kept: {sum(c in cl_m for c in ref)}/{len(ref)}")
    print(f"Geography: Mantel r = {r_geo:.3f}, p = {p_geo:.4f}; "
          f"LDN = {icept:.3f} + {slope:.3f}·log10(km)")
    print("Methods recovering reference clades: " + ", ".join(
        f"{m} {sum(c in method_clades[m] for c in ref)}/{len(ref)}" for m in alt))
    print("\nClade robustness (min over checks):")
    strong = tab.min(axis=1)
    for name, row in tab.iterrows():
        flag = "robust" if strong[name] >= 0.7 else "fragile"
        print(f"  {flag:8} {' '.join(f'{v:4.0%}' for v in row)}  {name}")
    print(f"\nWrote results to {OUT}")


if __name__ == "__main__":
    main()
