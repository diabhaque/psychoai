"""Reordered versions of the subreddit cosine matrix and the subreddit x defence heatmap (CPU, from saved results).

Groups stay contiguous. The group blocks are ordered so similar groups sit next to each other (average-linkage clustering
with optimal leaf ordering on the group means), and the subreddits inside each block are ordered the same way.
DMRS levels stay contiguous in their natural order (7 -> 1, then styles); defences are reordered only within a level.
  cosine:   ordering from the concept vectors (cosine distance)
  defences: rows from the subreddits' defence profiles, columns from the defences' subreddit profiles (correlation)
Outputs: Experiments/subreddit_maps/Results/qwen/<kind>/cosine_clustered_L<l>.png,
Experiments/defenses/Results/<VERSION>/subreddits_x_defenses_clustered_L<l>.png
Usage: python -m psy1.ordered [layer]
"""
import os, sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import pdist

from psy1 import config as C
from psy1.defenses import LEVEL, VERSION
from psy1.maps import COLOR, GROUPS

LEVEL_NAME = {7: "7 high-adaptive", 6: "6 obsessional", 5: "5 neurotic", 4: "4 minor image-distorting", 3: "3 disavowal",
              2: "2 major image-distorting", 1: "1 action", "style": "style"}
LEVEL_COLOR = {7: "#1a9850", 6: "#91cf60", 5: "#d9ef8b", 4: "#fee08b", 3: "#fc8d59", 2: "#d73027", 1: "#7f0000", "style": "#878787"}


def order(X, metric):
    if len(X) < 3: return np.arange(len(X))
    return leaves_list(linkage(pdist(X, metric), "average", optimal_ordering=True))


def block_order(X, labels, metric, block_seq=None):
    """Indices with each label's items contiguous; blocks ordered by clustering their means unless block_seq is given."""
    labs = list(dict.fromkeys(labels)); L = np.array(labels)
    if block_seq is None:
        M = np.stack([X[L == b].mean(0) for b in labs]); block_seq = [labs[i] for i in order(M, metric)]
    out = []
    for b in block_seq:
        w = np.flatnonzero(L == b); out += list(w[order(X[w], metric)])
    return np.array(out)


def block_lines(ax, labels, axis, lw=1.2):
    b = [i for i in range(1, len(labels)) if labels[i] != labels[i - 1]]
    for x in b: (ax.axhline if axis == "y" else ax.axvline)(x - 0.5, color="k", lw=lw)
    return [0] + b + [len(labels)]


def group_names(ax, labels, side="right", fontsize=13):
    b = [0] + [i for i in range(1, len(labels)) if labels[i] != labels[i - 1]] + [len(labels)]
    ax2 = ax.twinx(); ax2.set_ylim(ax.get_ylim())
    ax2.set_yticks([(a + e - 1) / 2 for a, e in zip(b[:-1], b[1:])])
    ax2.set_yticklabels([str(labels[a]).replace("_", " ") for a in b[:-1]], fontsize=fontsize, fontweight="bold"); ax2.tick_params(length=0)


def strip(ax, colors, horizontal):
    cols = list(dict.fromkeys(colors)); idx = np.array([cols.index(c) for c in colors])
    ax.imshow(idx[None, :] if horizontal else idx[:, None], cmap=ListedColormap(cols), vmin=-0.5, vmax=len(cols) - 0.5,
              aspect="auto", interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])


def group_legend(fig, groups, x, y):
    hs = [Patch(color=COLOR[g], label=g.replace("_", " ")) for g in GROUPS if g in groups]
    fig.legend(handles=hs, loc="upper left", bbox_to_anchor=(x, y), fontsize=12, frameon=False, title="group", title_fontsize=13)


def cosine(kind="both", layer=C.MAP_LAYER):
    Z = np.load(os.path.join(C.VECTORS, "qwen", kind, f"vectors_L{layer}.npz"))
    subs = [str(s) for s in Z["subs"]]; grp = [str(g) for g in Z["group"]]; U = Z["unit"].astype(np.float64)
    o = block_order(U, grp, "cosine"); S = (U @ U.T)[np.ix_(o, o)]; s = [subs[i] for i in o]; g = [grp[i] for i in o]; n = len(s)
    fig = plt.figure(figsize=(25, 23))
    gs = fig.add_gridspec(2, 2, width_ratios=[0.7, 30], height_ratios=[0.7, 30], wspace=0.01, hspace=0.01,
                          left=0.12, right=0.82, top=0.95, bottom=0.12)
    axt, axl, ax = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    strip(axt, [COLOR[x] for x in g], True); strip(axl, [COLOR[x] for x in g], False)
    axl.set_yticks(range(n)); axl.set_yticklabels(s, fontsize=12)
    im = ax.imshow(S, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(n)); ax.set_xticklabels(s, rotation=90, fontsize=12); ax.set_yticks([])
    for a_ in (ax, axl): block_lines(a_, g, "y")
    for a_ in (ax, axt): block_lines(a_, g, "x")
    group_names(ax, g)
    cax = fig.add_axes([0.93, 0.4, 0.012, 0.2]); fig.colorbar(im, cax=cax, label="cosine"); cax.yaxis.label.set_size(14)
    fig.suptitle(f"Cosine between subreddit concept vectors, groups ordered by similarity | Qwen2.5-7B-Instruct | {kind} | hidden state {layer}", fontsize=17)
    out = os.path.join(C.results("subreddit_maps", "qwen", kind), f"cosine_clustered_L{layer}.png"); fig.savefig(out, dpi=110); plt.close(fig)
    print("wrote", out)


def defences(layer=C.MAP_LAYER):
    path = os.path.join(C.results("defenses", VERSION), f"subreddits_x_defenses_L{layer}.csv")
    rows = [l.split(",") for l in open(path).read().splitlines()]
    names = rows[0][2:]; subs = [r[0] for r in rows[1:]]; grp = [r[1] for r in rows[1:]]
    P = np.array([[float(x) for x in r[2:]] for r in rows[1:]])
    ro = block_order(P, grp, "correlation")
    co = block_order(P.T, [str(LEVEL[x]) for x in names], "correlation", block_seq=["7", "6", "5", "4", "3", "2", "1", "style"])
    M = P[np.ix_(ro, co)]; s = [subs[i] for i in ro]; g = [grp[i] for i in ro]; d = [names[j] for j in co]
    lv = [LEVEL[x] for x in d]
    fig = plt.figure(figsize=(23, 26))
    gs = fig.add_gridspec(2, 2, width_ratios=[0.7, 30], height_ratios=[0.7, 30], wspace=0.01, hspace=0.005,
                          left=0.13, right=0.72, top=0.95, bottom=0.13)
    axt, axl, ax = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    strip(axt, [LEVEL_COLOR[x] for x in lv], True); strip(axl, [COLOR[x] for x in g], False)
    axl.set_yticks(range(len(s))); axl.set_yticklabels(s, fontsize=12)
    v = np.abs(M).max(); im = ax.imshow(M, cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(len(d))); ax.set_xticklabels(d, rotation=90, fontsize=13); ax.set_yticks([])
    for a_ in (ax, axl): block_lines(a_, g, "y")
    for a_ in (ax, axt): block_lines(a_, [str(x) for x in lv], "x")
    group_names(ax, g)
    hs = [Patch(color=LEVEL_COLOR[k], label=LEVEL_NAME[k]) for k in (7, 6, 5, 4, 3, 2, 1, "style")]
    fig.legend(handles=hs, loc="upper left", bbox_to_anchor=(0.845, 0.95), fontsize=12, frameon=False,
               title="DMRS level (top strip)", title_fontsize=13)
    cax = fig.add_axes([0.86, 0.25, 0.012, 0.15]); fig.colorbar(im, cax=cax, label="cosine"); cax.yaxis.label.set_size(14)
    fig.suptitle(f"Subreddit concept vectors x defence / style vectors, groups ordered by similarity | Qwen2.5-7B-Instruct | hidden state {layer}", fontsize=17)
    out = os.path.join(C.results("defenses", VERSION), f"subreddits_x_defenses_clustered_L{layer}.png"); fig.savefig(out, dpi=110); plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    L = int(sys.argv[1]) if len(sys.argv) > 1 else C.MAP_LAYER
    cosine("both", L); defences(L)
