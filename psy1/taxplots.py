"""Experiment C figure: split RSM for PGC 2025 (qwen both, main subreddit mapping), at the map layer (20) and at the
layer with the highest Mantel r in genetics_results.csv.
Lower triangle = genetic rg, upper = text cosine, genomic-factor blocks outlined.
Output: Experiments/genetics_taxonomy/Results/rsm_split_pgc2025_L<layer>.png. Usage: python -m psy1.taxplots
"""
import csv, os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import pearsonr

from psy1.taxonomy import FACTORS, FACTOR_OF, OUT, SUB, load, read_rg, text_block

FCOL = dict(zip(FACTORS, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]))  # categorical slots 1-5, fixed
INK, INK2 = "#1f1f1f", "#6b6b6b"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.savefig(os.path.join(OUT, f"{name}.png"), dpi=160, bbox_inches="tight"); plt.close(fig); print("wrote", name)


def setup(layer=20):
    subs, S = load(layer=layer); rg = read_rg("pgc2025"); dis, T, _ = text_block(subs, S, rg, SUB)
    n = len(dis); G = np.eye(n)
    for (a, b), v in rg.items():
        i, j = dis.index(a), dis.index(b); G[i, j] = G[j, i] = v
    T = T.copy(); np.fill_diagonal(T, 1)
    return dis, G, T, rg


def blocks(a, dis):
    n = len(dis); s = 0
    for f in FACTORS:
        k = sum(FACTOR_OF[d] == f for d in dis)
        a.add_patch(plt.Rectangle((s - .5, s - .5), k, k, fill=False, ec=INK, lw=1.6)); s += k


def ticklabels(a, dis, rows=True):
    n = len(dis); a.set_xticks(range(n)); a.set_xticklabels(dis, rotation=90)
    if rows: a.set_yticks(range(n)); a.set_yticklabels(dis)
    for lab in a.get_xticklabels() + (a.get_yticklabels() if rows else []):
        lab.set_color(FCOL[FACTOR_OF[lab.get_text()]]); lab.set_fontweight("bold")
    a.tick_params(length=0)


def rsm_split(dis, G, T, layer=20):
    n = len(dis); M = np.where(np.tril(np.ones((n, n)), -1).astype(bool), G, T); np.fill_diagonal(M, np.nan)
    r = pearsonr(G[np.triu_indices(n, 1)], T[np.triu_indices(n, 1)])[0]
    fig, a = plt.subplots(figsize=(9.5, 8.5))
    im = a.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1)
    for i in range(n):
        for j in range(n):
            if i != j: a.text(j, i, f"{M[i, j]:.2f}".replace("0.", "."), ha="center", va="center", fontsize=7.5,
                              color="white" if abs(M[i, j]) > .6 else INK)
    a.plot([-.5, n - .5], [-.5, n - .5], c=INK, lw=1); blocks(a, dis); ticklabels(a, dis)
    a.set_title(f"Representational similarity, 14 disorders  (Mantel r = {r:.2f})\n"
                f"upper triangle: text cosine (Qwen2.5-7B, layer {layer})   ·   lower triangle: genetic rg (PGC 2025)",
                color=INK, fontsize=12)
    cb = plt.colorbar(im, ax=a, fraction=.04, pad=.02); cb.outline.set_visible(False)
    fig.legend(handles=[Line2D([], [], ls="", marker="s", ms=10, c=c, label=f) for f, c in FCOL.items()],
               loc="lower center", ncol=5, frameon=False, fontsize=10, bbox_to_anchor=(.5, -.07),
               title="PGC 2025 genomic factor (outlined blocks; label colour)")
    save(fig, f"rsm_split_pgc2025_L{layer}")


def main():
    rows = [r for r in csv.DictReader(open(os.path.join(OUT, "genetics_results.csv")))
            if (r["source"], r["model"], r["kind"], r["map"]) == ("pgc2025", "qwen", "both", "main")]
    best = int(max(rows, key=lambda r: float(r["r"]))["layer"])
    for layer in sorted({20, best}):                      # map layer + the layer with the highest Mantel r
        dis, G, T, rg = setup(layer); rsm_split(dis, G, T, layer)


if __name__ == "__main__":
    main()
