"""Step 3: concept vectors and t-SNE maps.

Concept vector of a subreddit = mean state of its texts - mean of all subreddit means (each subreddit counts once),
at one hidden-state index, from posts, comments, or both (all texts pooled). Outputs:
  Datasets/Preprocessed/concept_vectors_v1/<model>/<kind>/vectors_L<l>.npz   concept vectors (raw and unit) + group / role / n
and in Experiments/subreddit_maps/Results/<model>/<kind>/:
  tsne_subreddits_L<l>.png   t-SNE of the concept vectors (cosine), colour = group, marker = role
  pca_subreddits_L<l>.png    PCA of the concept vectors (unit norm): PC1 x PC2 and PC3 x PC4, % variance on the axes
  tsne_texts_L<l>.png        t-SNE of single texts (150 per subreddit, PCA 50), colour = group
  cosine_L<l>.png            cosine matrix of the concept vectors, ordered by group
Labels are moved apart with adjustText (thin grey line to the point when moved).
Usage: python -m psy1.maps qwen|qwen_abl posts|comments|both [layer] [--from-vectors]
  --from-vectors: redraw the subreddit-level figures from an existing vectors_L<l>.npz (no states needed)
"""
import os, sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from adjustText import adjust_text
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from psy1 import config as C

GROUPS = list(C.SUBREDDITS)
CMAP = plt.get_cmap("tab20")
COLOR = {g: CMAP(i % 20) for i, g in enumerate(GROUPS)}
MARK = {"state": "o", "recovery": "^", "about": "s", "control": "X"}


def legend(ax):
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], ls="", marker="o", color=COLOR[g], label=g) for g in GROUPS]
    hs += [Line2D([], [], ls="", marker=m, color="grey", label=r) for r, m in MARK.items()]
    ax.legend(handles=hs, fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)


HALO = [pe.withStroke(linewidth=2.5, foreground="white")]


def labeled_scatter(ax, Y, subs, grp, role, fontsize=8):
    """One marker per subreddit; labels pushed apart so they do not overlap each other or the markers."""
    [ax.scatter(*Y[i], color=COLOR[grp[i]], marker=MARK[role[i]], s=80, edgecolor="k", lw=0.5, zorder=3)
           for i in range(len(subs))]
    texts = [ax.text(Y[i, 0], Y[i, 1], s, fontsize=fontsize, color="0.1", path_effects=HALO, zorder=4)
             for i, s in enumerate(subs)]
    adjust_text(texts, x=Y[:, 0], y=Y[:, 1], ax=ax, expand=(1.08, 1.25), force_text=(0.15, 0.3),
                force_static=(0.15, 0.3), max_move=(8, 8), iter_lim=2000, ensure_inside_axes=True,
                arrowprops=dict(arrowstyle="-", color="0.55", lw=0.6, shrinkA=0, shrinkB=4))


def plot_subreddits(U, subs, grp, role, out, layer, tag):
    # 1) t-SNE of subreddit concept vectors
    Y = TSNE(2, perplexity=min(10, (len(subs) - 1) / 3), metric="cosine", init="pca", random_state=C.SEED,
             max_iter=5000).fit_transform(U)
    fig, ax = plt.subplots(figsize=(15, 11))
    labeled_scatter(ax, Y, subs, grp, role)
    ax.set_xticks([]); ax.set_yticks([]); legend(ax)
    ax.set_title(f"Subreddit concept vectors, t-SNE (cosine) | {tag}")
    fig.tight_layout(); fig.savefig(os.path.join(out, f"tsne_subreddits_L{layer}.png"), dpi=160); plt.close(fig)

    # 2) PCA of subreddit concept vectors
    pca = PCA(min(10, len(subs)), random_state=C.SEED).fit(U); P = pca.transform(U); ev = 100 * pca.explained_variance_ratio_
    fig, axs = plt.subplots(2, 1, figsize=(17, 26))
    for ax, (a, b) in zip(axs, [(0, 1), (2, 3)]):
        labeled_scatter(ax, P[:, [a, b]], subs, grp, role)
        ax.axhline(0, color="0.85", lw=0.8, zorder=0); ax.axvline(0, color="0.85", lw=0.8, zorder=0)
        ax.set_xlabel(f"PC{a + 1} ({ev[a]:.1f}% variance)"); ax.set_ylabel(f"PC{b + 1} ({ev[b]:.1f}% variance)")
    legend(axs[0])
    fig.suptitle(f"Subreddit concept vectors, PCA | {tag} | PC1-10 explain {ev.sum():.0f}%", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.99)); fig.savefig(os.path.join(out, f"pca_subreddits_L{layer}.png"), dpi=140); plt.close(fig)

    # 3) cosine matrix
    # black labels, a group colour strip along both axes, group names on the right
    from matplotlib.colors import ListedColormap
    S = U @ U.T; n = len(subs); gi = np.array([GROUPS.index(g) for g in grp])
    gcm = ListedColormap([COLOR[g] for g in GROUPS])
    fig = plt.figure(figsize=(24, 23))
    gs = fig.add_gridspec(2, 2, width_ratios=[0.7, 30], height_ratios=[0.7, 30], wspace=0.01, hspace=0.01,
                          left=0.12, right=0.86, top=0.95, bottom=0.12)
    axt, axl, ax = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    axt.imshow(gi[None, :], cmap=gcm, vmin=-0.5, vmax=len(GROUPS) - 0.5, aspect="auto", interpolation="nearest")
    axl.imshow(gi[:, None], cmap=gcm, vmin=-0.5, vmax=len(GROUPS) - 0.5, aspect="auto", interpolation="nearest")
    axt.set_xticks([]); axt.set_yticks([]); axl.set_xticks([])
    axl.set_yticks(range(n)); axl.set_yticklabels(subs, fontsize=12)
    im = ax.imshow(S, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(n)); ax.set_xticklabels(subs, rotation=90, fontsize=12); ax.set_yticks([])
    bounds = [0] + [i for i in range(1, n) if grp[i] != grp[i - 1]] + [n]
    for x in bounds[1:-1]:
        ax.axhline(x - 0.5, color="k", lw=1.2); ax.axvline(x - 0.5, color="k", lw=1.2)
        axl.axhline(x - 0.5, color="k", lw=1.2); axt.axvline(x - 0.5, color="k", lw=1.2)
    ax2 = ax.twinx(); ax2.set_ylim(ax.get_ylim())
    ax2.set_yticks([(a + b - 1) / 2 for a, b in zip(bounds[:-1], bounds[1:])])
    ax2.set_yticklabels([grp[a].replace("_", " ") for a in bounds[:-1]], fontsize=14, fontweight="bold"); ax2.tick_params(length=0)
    cax = fig.add_axes([0.94, 0.4, 0.012, 0.25]); fig.colorbar(im, cax=cax, label="cosine"); cax.yaxis.label.set_size(14)
    fig.suptitle(f"Cosine between subreddit concept vectors | {tag}", fontsize=17)
    fig.savefig(os.path.join(out, f"cosine_L{layer}.png"), dpi=110); plt.close(fig)


def replot(key, kind, layer):
    out = C.results("subreddit_maps", key, kind)
    Z = np.load(os.path.join(C.VECTORS, key, kind, f"vectors_L{layer}.npz"))
    subs = [str(x) for x in Z["subs"]]
    plot_subreddits(Z["unit"].astype(np.float64), subs, [str(x) for x in Z["group"]], [str(x) for x in Z["role"]],
                    out, layer, f"{Z['model']} | {kind} | hidden state {layer}")
    print("DONE replot", key, kind, layer)


def main(key, kind, layer=C.MAP_LAYER):
    Z = np.load(os.path.join(C.STATES, f"states_{key}.npz"))
    Hall = np.load(os.path.join(C.STATES, f"states_{key}_h.npy"), mmap_mode="r")
    li = list(Z["layers"]).index(layer)
    out = C.results("subreddit_maps", key, kind)
    vout = os.path.join(C.VECTORS, key, kind); os.makedirs(vout, exist_ok=True)
    sel = np.ones(len(Z["ids"]), bool) if kind == "both" else Z["kind"] == kind
    sr = Z["subreddit"]
    allsubs = sorted(set(sr[sel]), key=lambda s: (GROUPS.index(C.SUB2GROUP[s]), s))
    n_all = {s: int((sel & (sr == s)).sum()) for s in allsubs}
    subs = [s for s in allsubs if n_all[s] >= C.MIN_POSTS_MAP]
    M = np.stack([Hall[np.flatnonzero(sel & (sr == s)), li].astype(np.float64).mean(0) for s in subs])
    V = M - M.mean(0); U = V / np.linalg.norm(V, axis=1, keepdims=True)
    grp = [C.SUB2GROUP[s] for s in subs]; role = [C.SUB2ROLE[s] for s in subs]
    np.savez(os.path.join(vout, f"vectors_L{layer}.npz"), subs=np.array(subs), group=np.array(grp), role=np.array(role),
             vectors=V.astype(np.float32), unit=U.astype(np.float32), n=np.array([n_all[s] for s in subs]), layer=layer,
             kind=kind, model=str(Z["model"]))
    dropped = [f"{s} ({n_all[s]})" for s in allsubs if s not in subs]
    print(f"{key} {kind} L{layer}: {len(subs)} subreddits in the map; left out (< {C.MIN_POSTS_MAP} texts): {dropped}")
    tag = f"{Z['model']} | {kind} | hidden state {layer}"

    plot_subreddits(U, subs, grp, role, out, layer, tag)

    # 4) t-SNE of single texts
    rng = np.random.default_rng(C.SEED); ix = []
    for s in subs:
        w = np.flatnonzero(sel & (sr == s)); ix += list(rng.choice(w, min(150, len(w)), replace=False))
    ix = np.sort(np.array(ix)); X = Hall[ix, li].astype(np.float32); X -= X.mean(0)
    Yp = TSNE(2, perplexity=30, init="pca", random_state=C.SEED).fit_transform(PCA(50, random_state=C.SEED).fit_transform(X))
    ps = sr[ix]; pg = [C.SUB2GROUP[s] for s in ps]
    fig, ax = plt.subplots(figsize=(15, 11))
    for g in GROUPS:
        w = [i for i, x in enumerate(pg) if x == g]
        if w: ax.scatter(Yp[w, 0], Yp[w, 1], s=3, color=COLOR[g], alpha=0.45, zorder=1)
    med = np.stack([np.median(Yp[ps == s], 0) for s in subs])   # label each subreddit at its median position
    ax.scatter(med[:, 0], med[:, 1], s=12, c="k", marker="+", lw=0.8, zorder=3)
    texts = [ax.text(*med[i], s, fontsize=7, color="0.1", path_effects=HALO, zorder=4) for i, s in enumerate(subs)]
    adjust_text(texts, x=med[:, 0], y=med[:, 1], ax=ax, expand=(1.1, 1.3), ensure_inside_axes=True,
                arrowprops=dict(arrowstyle="-", color="0.4", lw=0.5, shrinkA=0, shrinkB=2))
    ax.set_xticks([]); ax.set_yticks([]); legend(ax)
    ax.set_title(f"Single texts (150 per subreddit), t-SNE | {tag}")
    fig.tight_layout(); fig.savefig(os.path.join(out, f"tsne_texts_L{layer}.png"), dpi=160); plt.close(fig)
    print("DONE maps", key, kind, layer)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    layer = int(args[2]) if len(args) > 2 else C.MAP_LAYER
    (replot if "--from-vectors" in sys.argv else main)(args[0], args[1], layer)
