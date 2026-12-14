"""Project the subreddit concept vectors onto the 171 emotion vectors (CPU).

Both live in Qwen2.5-VL-7B-Instruct's residual stream at hidden state LAYER: the emotion vectors from job 058
(config.EMO171, `den_start` = story mean from token 50 minus the grand mean, neutral PCs removed), the subreddit vectors
from concept_vectors_v1/qwen_vl/<kind>/vectors_L<LAYER>.npz (subreddit mean minus mean of subreddit means). Score = cosine.
Null: cosines of the 171 emotion vectors with 10,000 random unit directions (Gaussian, seed 0); |cos| above its 99.9th
percentile is marked. Outputs in Experiments/emotions171/Results/<kind>/:
  cos_L<l>.csv               subreddits x 171 cosines
  top_L<l>.txt               per subreddit and per group (mean over its "state" subreddits): top 10 and bottom 5 emotions
  heatmap_L<l>.png           subreddits (ordered by group) x the 50 emotions that vary most across subreddits
Usage: python -m psy1.emotions [posts|comments|both] [layer] [--from-csv]   (--from-csv: redraw the heatmap only)
"""
import os, sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from psy1 import config as C
from psy1.maps import COLOR, GROUPS

unit = lambda A: A / np.linalg.norm(A, axis=-1, keepdims=True)


def plot_heatmap(Cs, emos, subs, grp, out, layer, kind):
    """Subreddits (ordered by group) x the 50 emotions that vary most across subreddits, emotions clustered.
    Subreddit names in black on the left, a colour strip for the group, group names on the right."""
    from matplotlib.colors import ListedColormap
    from scipy.cluster.hierarchy import leaves_list, linkage
    top = np.argsort(-Cs.std(0))[:50]; top = top[leaves_list(linkage(Cs[:, top].T, "average", metric="correlation"))]
    fig = plt.figure(figsize=(22, 21))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.6, 30, 0.8], wspace=0.02, left=0.13, right=0.86, top=0.95, bottom=0.12)
    axs, ax, axc = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
    gi = [GROUPS.index(g) for g in grp]
    axs.imshow(np.array(gi)[:, None], cmap=ListedColormap([COLOR[g] for g in GROUPS]), vmin=-0.5, vmax=len(GROUPS) - 0.5,
               aspect="auto", interpolation="nearest")
    axs.set_xticks([]); axs.set_yticks(range(len(subs))); axs.set_yticklabels(subs, fontsize=12)
    v = np.abs(Cs[:, top]).max()
    im = ax.imshow(Cs[:, top], cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(len(top))); ax.set_xticklabels([emos[i] for i in top], rotation=90, fontsize=12)
    ax.set_yticks([])
    bounds = [0] + [i for i in range(1, len(grp)) if grp[i] != grp[i - 1]] + [len(grp)]
    for y in bounds[1:-1]:
        ax.axhline(y - 0.5, color="k", lw=1.2); axs.axhline(y - 0.5, color="k", lw=1.2)
    ax2 = ax.twinx(); ax2.set_ylim(ax.get_ylim())
    ax2.set_yticks([(a + b - 1) / 2 for a, b in zip(bounds[:-1], bounds[1:])])
    ax2.set_yticklabels([grp[a].replace("_", " ") for a in bounds[:-1]], fontsize=13, fontweight="bold")
    ax2.tick_params(length=0)
    fig.colorbar(im, cax=axc, label="cosine"); axc.yaxis.label.set_size(13)
    axc.set_position([0.94, 0.35, 0.012, 0.3])
    fig.suptitle(f"Subreddit concept vectors x 171 emotion vectors (50 most variable) | Qwen2.5-VL-7B | {kind} | hidden state {layer}",
                 fontsize=15)
    fig.savefig(os.path.join(out, f"heatmap_L{layer}.png"), dpi=130); plt.close(fig)


def replot(kind="both", layer=C.MAP_LAYER):
    """Redraw the heatmap from Experiments/emotions171/Results/<kind>/cos_L<l>.csv (no emotion vectors or states needed)."""
    out = C.results("emotions171", kind)
    rows = [l.rstrip("\n").split(",") for l in open(os.path.join(out, f"cos_L{layer}.csv"))]
    emos = rows[0][2:]; subs = [r[0] for r in rows[1:]]; grp = [r[1] for r in rows[1:]]
    plot_heatmap(np.array([[float(x) for x in r[2:]] for r in rows[1:]]), emos, subs, grp, out, layer, kind)
    print("DONE replot heatmap", kind, layer)


def main(kind="both", layer=C.MAP_LAYER):
    E = np.load(os.path.expanduser(C.EMO171))
    emos = [str(e) for e in E["emotions"]]; Ev = unit(E["den_start"][:, list(E["layers"]).index(layer)].astype(np.float64))
    Z = np.load(os.path.join(C.VECTORS, "qwen_vl", kind, f"vectors_L{layer}.npz"))
    subs = [str(s) for s in Z["subs"]]; grp = [str(g) for g in Z["group"]]; role = [str(r) for r in Z["role"]]
    U = unit(Z["vectors"].astype(np.float64)); Cs = U @ Ev.T                                   # [S, 171]
    Rn = unit(np.random.default_rng(C.SEED).standard_normal((10_000, Ev.shape[1]))); thr = np.quantile(np.abs(Rn @ Ev.T), 0.999)
    out = C.results("emotions171", kind)
    with open(os.path.join(out, f"cos_L{layer}.csv"), "w") as f:
        f.write("subreddit,group," + ",".join(emos) + "\n")
        for s, g, row in zip(subs, grp, Cs): f.write(f"{s},{g}," + ",".join(f"{x:.4f}" for x in row) + "\n")

    fmt = lambda row, ix: ", ".join(f"{emos[i]} {row[i]:+.2f}{'' if abs(row[i]) > thr else '?'}" for i in ix)
    L = [f"Cosine of subreddit concept vectors ({kind}, Qwen2.5-VL-7B, hidden state {layer}) with the 171 emotion vectors.",
         f"Random-direction null: 99.9th percentile |cos| = {thr:.3f} ('?' marks values below it). "
         f"Mean |cos| over all pairs = {np.abs(Cs).mean():.3f}.", "", "== Groups (mean over the group's 'state' subreddits)"]
    for g in GROUPS:
        w = [i for i in range(len(subs)) if grp[i] == g and role[i] == "state"]
        if not w: continue
        row = Cs[w].mean(0); o = np.argsort(-row)
        L += [f"{g} ({', '.join(subs[i] for i in w)})", f"   top:    {fmt(row, o[:10])}", f"   bottom: {fmt(row, o[::-1][:5])}"]
    L += ["", "== Subreddits"]
    for i, s in enumerate(subs):
        o = np.argsort(-Cs[i])
        L += [f"{s} [{grp[i]}, {role[i]}]", f"   top:    {fmt(Cs[i], o[:10])}", f"   bottom: {fmt(Cs[i], o[::-1][:5])}"]
    open(os.path.join(out, f"top_L{layer}.txt"), "w").write("\n".join(L) + "\n")

    plot_heatmap(Cs, emos, subs, grp, out, layer, kind)
    print("\n".join(L[:40])); print("DONE emotions", kind, layer)


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    (replot if "--from-csv" in sys.argv else main)(a[0] if a else "both", int(a[1]) if len(a) > 1 else C.MAP_LAYER)
