"""Defence / style vectors from the synthetic stories, their checks, subreddit projections and PsyDefConv validation.

Vectors (as emo3): construct mean - mean over constructs, at one hidden state; the neutral PCs (fewest PCs of the neutral
texts reaching 50% variance) are projected out. Checks: split halves by topic parity (own cosine, own rank); the
construct x construct cosine matrix against the DMRS hierarchy (|level difference| vs cosine, Spearman, permutation).
Subreddits: cosine of every subreddit concept vector (concept_vectors_v1/qwen/both/vectors_L<l>.npz) with every construct vector.
PsyDefConv (real help-seeker utterances, DMRS level 1-7 coded by humans): utterance states centred on their mean,
projected onto the defence vectors; maturity index = mean projection on level-7 defences - mean on levels 1-3;
Spearman with the coded level; nulls = shuffled utterance labels and shuffled defence-to-level assignment;
also with utterance length partialled out.

  python -m psy1.defvec prep      -> Datasets/Preprocessed/psydef/texts.jsonl (from Datasets/Raw/psydefconv/PsyDefConv.json)
  python -m psy1.defvec analyze [layer]  -> Experiments/defenses/Results/<VERSION>/
"""
import json, os, sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import rankdata, spearmanr

from psy1 import config as C
from psy1.defenses import LEVEL, NAMES, TOPICS, VERSION
from psy1.maps import COLOR, GROUPS

OUT = C.results("defenses", VERSION)
PSY = os.path.join(C.PRE, "psydef")
PSY_RAW = os.path.join(C.RAW, "psydefconv")
unit = lambda A: A / np.linalg.norm(A, axis=-1, keepdims=True)
LEVEL_NAME = {7: "high-adaptive", 6: "obsessional", 5: "neurotic", 4: "minor image-distorting", 3: "disavowal",
              2: "major image-distorting", 1: "action", "style": "style"}


def prep():
    D = json.load(open(os.path.join(PSY_RAW, "PsyDefConv.json"))); os.makedirs(PSY, exist_ok=True)
    with open(os.path.join(PSY, "texts.jsonl"), "w") as f:
        for d in D:
            f.write(json.dumps(dict(id=d["id"], kind="psydef", text=d["current_text"], label=int(d["label"]),
                                    dialogue_id=d["dialogue_id"])) + "\n")
    lab = np.bincount([int(d["label"]) for d in D], minlength=9)
    print("PsyDefConv utterances:", len(D), "label counts 0-8:", lab.tolist())


def load_states(tag, key="qwen"):
    Z = np.load(os.path.join(C.STATES, f"states_{tag}_{key}.npz"))
    return Z, np.load(os.path.join(C.STATES, f"states_{tag}_{key}_h.npy"), mmap_mode="r")


def build(H, rows, li, mask=None):
    """Construct vectors (neutral PCs removed) from states H[:, li]; mask selects the rows used (split halves)."""
    names = np.array([r["name"] for r in rows]); use = np.ones(len(rows), bool) if mask is None else mask
    X = H[:, li].astype(np.float64)
    M = np.stack([X[use & (names == n)].mean(0) for n in NAMES]); raw = M - M.mean(0)
    N = X[names == "neutral"]; N = N - N.mean(0)
    _, s, Vt = np.linalg.svd(N, full_matrices=False); ev = s ** 2 / (s ** 2).sum()
    k = int(np.searchsorted(np.cumsum(ev), 0.5) + 1); P = Vt[:k]
    return raw - (raw @ P.T) @ P, raw, k


def heatmap(M, rows, cols, row_grp, fname, title, col_lab=None):
    from matplotlib.colors import ListedColormap
    fig = plt.figure(figsize=(max(14, 0.42 * len(cols) + 6), max(10, 0.3 * len(rows) + 4)))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.6, 30, 0.8], wspace=0.02, left=0.16, right=0.84, top=0.93, bottom=0.2)
    axs, ax, axc = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
    if row_grp is not None:
        axs.imshow(np.array([GROUPS.index(g) for g in row_grp])[:, None], cmap=ListedColormap([COLOR[g] for g in GROUPS]),
                   vmin=-0.5, vmax=len(GROUPS) - 0.5, aspect="auto", interpolation="nearest")
    else:
        axs.imshow(np.zeros((len(rows), 1)), cmap="Greys", vmin=0, vmax=1, aspect="auto")
    axs.set_xticks([]); axs.set_yticks(range(len(rows))); axs.set_yticklabels(rows, fontsize=11)
    v = np.abs(M).max(); im = ax.imshow(M, cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=90, fontsize=11); ax.set_yticks([])
    if col_lab is not None:  # vertical lines between column blocks (DMRS levels), block names on top
        b = [0] + [i for i in range(1, len(cols)) if col_lab[i] != col_lab[i - 1]] + [len(cols)]
        for x in b[1:-1]: ax.axvline(x - 0.5, color="k", lw=1.2)
        for a, e in zip(b[:-1], b[1:]):
            ax.text((a + e - 1) / 2, -0.8, str(col_lab[a]), ha="left", va="bottom", fontsize=10, fontweight="bold", rotation=30)
    if row_grp is not None:
        bounds = [0] + [i for i in range(1, len(rows)) if row_grp[i] != row_grp[i - 1]] + [len(rows)]
        for y in bounds[1:-1]: ax.axhline(y - 0.5, color="k", lw=1.2); axs.axhline(y - 0.5, color="k", lw=1.2)
        ax2 = ax.twinx(); ax2.set_ylim(ax.get_ylim())
        ax2.set_yticks([(a + b - 1) / 2 for a, b in zip(bounds[:-1], bounds[1:])])
        ax2.set_yticklabels([row_grp[a].replace("_", " ") for a in bounds[:-1]], fontsize=12, fontweight="bold"); ax2.tick_params(length=0)
    fig.colorbar(im, cax=axc, label="cosine"); axc.set_position([0.92, 0.35, 0.012, 0.3])
    fig.suptitle(title, fontsize=14); fig.savefig(os.path.join(OUT, fname), dpi=130); plt.close(fig)


def analyze(layer=C.MAP_LAYER):
    os.makedirs(OUT, exist_ok=True); L = []
    rows = [json.loads(l) for l in open(os.path.join(C.PRE, VERSION, "texts.jsonl"))]
    Z, H = load_states(VERSION); assert list(Z["ids"]) == [r["id"] for r in rows]
    li = list(Z["layers"]).index(layer)
    V, raw, k = build(H, rows, li); U = unit(V)
    np.savez(os.path.join(OUT, f"vectors_L{layer}.npz"), names=np.array(NAMES), level=np.array([str(LEVEL[n]) for n in NAMES]),
             vectors=V.astype(np.float32), vectors_nopc=raw.astype(np.float32), unit=U.astype(np.float32), neutral_pcs=k, layer=layer)
    n_per = {n: sum(r["name"] == n for r in rows) for n in NAMES}
    L += [f"[{VERSION}] Defence / style vectors, Qwen2.5-7B-Instruct, hidden state {layer}. Stories per construct: min {min(n_per.values())}, "
          f"max {max(n_per.values())}; neutral texts {sum(r['name'] == 'neutral' for r in rows)}; neutral PCs removed: {k}."]

    # split halves by topic parity
    par = np.array([TOPICS.index(r["topic"]) % 2 if r["name"] != "neutral" else -1 for r in rows])
    neu = np.array([r["name"] == "neutral" for r in rows])
    A, _, _ = build(H, rows, li, (par == 0) | neu); B, _, _ = build(H, rows, li, (par == 1) | neu)
    S = unit(A) @ unit(B).T; own = np.diag(S); rk = (S > own[:, None]).sum(1) + 1
    L += [f"Split halves (even vs odd topics): own cosine median {np.median(own):.2f} (min {own.min():.2f}, "
          f"{NAMES[int(own.argmin())]}); own construct nearest for {int((rk == 1).sum())}/{len(NAMES)}."]
    for n, o, r in zip(NAMES, own, rk):
        if r > 1 or o < 0.5: L.append(f"   weak: {n} own cos {o:.2f}, own rank {r}")

    # construct x construct similarity vs DMRS hierarchy
    order = sorted(range(len(NAMES)), key=lambda i: (-(LEVEL[NAMES[i]] if LEVEL[NAMES[i]] != "style" else 0), i))
    CC = U @ U.T
    heatmap(CC[np.ix_(order, order)], [NAMES[i] for i in order], [NAMES[i] for i in order], None, f"construct_cosine_L{layer}.png",
            f"Defence / style vectors: cosine | Qwen2.5-7B-Instruct | hidden state {layer}", [LEVEL_NAME[LEVEL[NAMES[i]]] for i in order])
    num = [i for i in range(len(NAMES)) if LEVEL[NAMES[i]] != "style"]; lv = np.array([LEVEL[NAMES[i]] for i in num], float)
    iu = np.triu_indices(len(num), 1); sim = CC[np.ix_(num, num)][iu]; dist = np.abs(lv[:, None] - lv[None])[iu]
    r0 = spearmanr(dist, sim)[0]; rng = np.random.default_rng(C.SEED)
    null = [spearmanr(np.abs(p[:, None] - p[None])[iu], sim)[0] for p in (rng.permutation(lv) for _ in range(5000))]
    L += [f"DMRS hierarchy in the vectors: Spearman(|level difference|, cosine) = {r0:+.3f} over {len(sim)} pairs "
          f"(negative = closer levels are more similar); permutation p = {np.mean(np.array(null) <= r0):.4f}."]

    # subreddit projections
    SV = np.load(os.path.join(C.VECTORS, "qwen", "both", f"vectors_L{layer}.npz"))
    subs = [str(s) for s in SV["subs"]]; grp = [str(g) for g in SV["group"]]; role = [str(r) for r in SV["role"]]
    P = unit(SV["vectors"].astype(np.float64)) @ U.T
    heatmap(P[:, order], subs, [NAMES[i] for i in order], grp, f"subreddits_x_defenses_L{layer}.png",
            f"Subreddit concept vectors x defence / style vectors | Qwen2.5-7B-Instruct | posts+comments | hidden state {layer}",
            [LEVEL_NAME[LEVEL[NAMES[i]]] for i in order])
    with open(os.path.join(OUT, f"subreddits_x_defenses_L{layer}.csv"), "w") as f:
        f.write("subreddit,group," + ",".join(NAMES) + "\n")
        for s, g, p in zip(subs, grp, P): f.write(f"{s},{g}," + ",".join(f"{x:.4f}" for x in p) + "\n")
    hi = [i for i in range(len(NAMES)) if LEVEL[NAMES[i]] == 7]; lo = [i for i in range(len(NAMES)) if LEVEL[NAMES[i]] in (1, 2, 3)]
    mat = P[:, hi].mean(1) - P[:, lo].mean(1)
    L += ["", "== Groups (mean over the group's 'state' subreddits): top 6 constructs | maturity index (mean level-7 - mean levels 1-3)"]
    for g in GROUPS:
        w = [i for i in range(len(subs)) if grp[i] == g and role[i] == "state"]
        if not w: continue
        row = P[w].mean(0); o = np.argsort(-row)[:6]
        L.append(f"{g:16s} {mat[w].mean():+.2f} | " + ", ".join(f"{NAMES[i]} {row[i]:+.2f}" for i in o))
    L += ["", "== Subreddits by maturity index"]
    for i in np.argsort(-mat): L.append(f"  {subs[i]:22s} {grp[i]:16s} {mat[i]:+.2f}")

    # PsyDefConv validation: cosine of the centred utterance state with each vector (removes the norm / length scale)
    from sklearn.metrics import roc_auc_score
    pr = [json.loads(l) for l in open(os.path.join(PSY, "texts.jsonl"))]
    ZP, HP = load_states("psydef"); assert list(ZP["ids"]) == [r["id"] for r in pr]
    lab = np.array([r["label"] for r in pr]); nw = np.array([len(r["text"].split()) for r in pr])
    X = HP[:, list(ZP["layers"]).index(layer)].astype(np.float64)
    idx = lambda lv: [i for i in range(len(NAMES)) if LEVEL[NAMES[i]] in lv]
    numi = idx(tuple(range(1, 8))); lvs = np.array([LEVEL[NAMES[i]] for i in numi])
    L += ["", f"== PsyDefConv (human DMRS levels 1-7; scores = cosine of the centred utterance state with each vector)"]
    for minw in (0, 20):
        d = (lab >= 1) & (lab <= 7) & (nw >= minw); y = lab[d]
        Xc = X[d] - X[d].mean(0); Pp = unit(Xc) @ U.T; lw = np.log(nw[d])
        mat_of = lambda hi_, lo_: Pp[:, hi_].mean(1) - Pp[:, lo_].mean(1)
        m = mat_of(idx((7,)), idx((1, 2, 3))); res = m - np.polyval(np.polyfit(lw, m, 1), lw)
        rho = spearmanr(m, y)[0]; nl = np.array([spearmanr(m, rng.permutation(y))[0] for _ in range(2000)])
        nd = []
        for _ in range(2000):
            pl = rng.permutation(lvs); mp = dict(zip(numi, pl))
            nd.append(spearmanr(mat_of([i for i in numi if mp[i] == 7], [i for i in numi if mp[i] in (1, 2, 3)]), y)[0])
        q = np.quantile(lw, [1 / 3, 2 / 3]); bins = np.digitize(lw, q)
        s7 = (y == 7) | (y <= 3)
        L += [f"utterances >= {minw} words: n = {int(d.sum())}, level counts {np.bincount(y, minlength=8)[1:].tolist()}",
              f"   Spearman(maturity, level) = {rho:+.3f} (label-shuffle p = {np.mean(nl >= rho):.4f}; defence-to-level shuffle p = "
              f"{np.mean(np.array(nd) >= rho):.4f}); length-partialled {spearmanr(res, y)[0]:+.3f}; within length tertiles "
              + ", ".join(f"{spearmanr(m[bins == k], y[bins == k])[0]:+.3f}" for k in range(3)),
              f"   AUC level 7 vs levels 1-3: maturity {roc_auc_score(y[s7] == 7, m[s7]):.2f}, length-partialled {roc_auc_score(y[s7] == 7, res[s7]):.2f}, "
              f"length alone {roc_auc_score(y[s7] == 7, lw[s7]):.2f}",
              "   one-vs-rest AUC per level (mean cosine with that level's defences): " + ", ".join(
                  f"L{v} {roc_auc_score(y == v, Pp[:, idx((v,))].mean(1)):.2f}" for v in range(1, 8) if (y == v).sum() >= 10)]
    old = os.path.join(C.results("defenses", "defenses"), f"subreddits_x_defenses_L{layer}.csv")
    if VERSION != "defenses" and os.path.exists(old):
        O = np.array([[float(x) for x in l.split(",")[2:]] for l in open(old).read().splitlines()[1:]])
        if O.shape == P.shape:
            L += ["", "Agreement with v1 (same subreddits x constructs): r = %.2f; per construct median r = %.2f" % (
                np.corrcoef(O.ravel(), P.ravel())[0, 1], np.median([np.corrcoef(O[:, j], P[:, j])[0, 1] for j in range(P.shape[1])]))]
    txt = "\n".join(L); open(os.path.join(OUT, f"report_L{layer}.txt"), "w").write(txt + "\n"); print(txt)


if __name__ == "__main__":
    if sys.argv[1] == "prep": prep()
    else: analyze(int(sys.argv[2]) if len(sys.argv) > 2 else C.MAP_LAYER)
