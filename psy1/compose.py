"""compositionality: do concept vectors add up like "pathology + X = Y"? Plan and predictions:
Experiments/compositionality/README.md (fixed before the first run).

Vectors are the (centred) subreddit vectors; every test uses differences between communities or from the general
controls, so the centring does not matter.
H1 magnitude: New Age vs the persecutory direction psy = mean(PSY) - mean(CTRL). Cosine and length along psy;
   group mean cosine vs random groups of the same size (10,000x). Also with r/schizophrenia, and the conspiracy group.
H2 common pathology vector p = mean(P_SUBS) - mean(CTRL). PAIRS (clinical, same-topic control):
   a) mean pairwise cosine of the 5 differences, b) mean cosine of the differences with p, both vs 10,000 random
   sets of 5 pairs; c) rank of the clinical community among the 74 others nearest to matched + p, and to
   matched + mean(other differences) (leave one out); baseline = matched alone.
H3 named compositions (ranks of the targets); psychosis + denial: gain in cosine with the persecutory group when
   adding the unit denial vector to unit schizophrenia, vs the same gain for the other 30 defence/style vectors.
H4 genetics: PC1 loading of the 14 PGC 2025 disorder vectors vs mean rg with the other 13 (Spearman, 10,000 perms).
Primary: qwen / both / layer 20; qwen_abl and layers 12, 24 also reported (H3 denial: qwen only).
Inputs: Datasets/Preprocessed/concept_vectors_v1, genetic_rg; Experiments/defenses/Results/defenses_v2/vectors_L<l>.npz
Outputs: Experiments/compositionality/Results/{summary.txt, compose_results.csv, h1_magnitude_L20.png}
Usage: python -m psy1.compose
"""
import csv, os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

from psy1 import config as C
from psy1.taxonomy import ORDER, SUB, read_rg

OUT = C.results("compositionality")
DEF = os.path.join(C.EXPERIMENTS, "defenses", "Results", "defenses_v2")
CTRL = ["CasualConversation", "offmychest"]
PSY = ["Gangstalking", "TargetedIndividuals", "OTIR", "targetedenergyweapons"]
NEWAGE = ["astrology", "Crystals", "energy_work", "Reiki", "herbalism", "spirituality", "homeopathy"]
CONSP = ["conspiracy", "conspiracytheories", "greatawakening"]
P_SUBS = ["depression", "Anxiety", "SuicideWatch", "BPD", "selfharm"]
PAIRS = [("EDAnonymous", "loseit"), ("leaves", "trees"), ("Fibromyalgia", "rheumatoid"), ("Morgellons", "eczema"),
         ("OpiatesRecovery", "opiates")]
ED = ["EDAnonymous", "AnorexiaNervosa", "EatingDisorders", "BingeEatingDisorder", "proED"]
SETTINGS = [("qwen", 20), ("qwen", 12), ("qwen", 24), ("qwen_abl", 20), ("qwen_abl", 12), ("qwen_abl", 24)]
N_PERM = 10000


def load(model, layer, kind="both"):
    z = np.load(os.path.join(C.VECTORS, model, kind, f"vectors_ext_L{layer}.npz"), allow_pickle=True)
    return [str(s) for s in z["subs"]], z["vectors"].astype(np.float64)


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def rank_of(target, pred, V, subs, exclude):
    """1 = the target is the nearest community to pred (cosine), among all communities except `exclude`."""
    cand = [i for i, s in enumerate(subs) if s not in exclude]
    U = V[cand] / np.linalg.norm(V[cand], axis=1, keepdims=True)
    order = [subs[cand[i]] for i in np.argsort(-(U @ (pred / np.linalg.norm(pred))))]
    return order.index(target) + 1, len(cand)


def h1(V, subs, rng):
    ix = {s: i for i, s in enumerate(subs)}; c = V[[ix[s] for s in CTRL]].mean(0)
    out = {}
    for name, direction in [("persecutory", V[[ix[s] for s in PSY]].mean(0) - c), ("schizophrenia", V[ix["schizophrenia"]] - c)]:
        src = PSY + ["schizophrenia"]
        others = [s for s in subs if s not in src + CTRL]
        cs = {s: cos(V[ix[s]] - c, direction) for s in others}
        ln = {s: (V[ix[s]] - c) @ direction / (direction @ direction) for s in others}   # 1 = as long as the direction
        allc = np.array([cs[s] for s in others])
        for gname, G in [("newage", NEWAGE), ("conspiracy", CONSP)]:
            obs = np.mean([cs[s] for s in G])
            null = np.array([allc[rng.choice(len(others), len(G), replace=False)].mean() for _ in range(N_PERM)])
            out[f"H1_{name}_{gname}_cos"] = obs
            out[f"H1_{name}_{gname}_p"] = (np.sum(null >= obs - 1e-12) + 1) / (N_PERM + 1)
            out[f"H1_{name}_{gname}_length"] = np.mean([ln[s] for s in G])
        out[f"_h1_{name}"] = (cs, ln)
    return out


def h2(V, subs, rng):
    ix = {s: i for i, s in enumerate(subs)}; c = V[[ix[s] for s in CTRL]].mean(0)
    p = V[[ix[s] for s in P_SUBS]].mean(0) - c
    D = np.array([V[ix[a]] - V[ix[b]] for a, b in PAIRS])
    Du = D / np.linalg.norm(D, axis=1, keepdims=True); pu = p / np.linalg.norm(p)
    iu = np.triu_indices(len(PAIRS), 1)
    stat = lambda Du: ((Du @ Du.T)[iu].mean(), (Du @ pu).mean())
    obs = stat(Du)
    pool = [i for i, s in enumerate(subs) if s not in P_SUBS + CTRL]          # p's own sources cannot be drawn
    null = []
    for _ in range(N_PERM):
        k = rng.choice(pool, 2 * len(PAIRS), replace=False)
        R = V[k[::2]] - V[k[1::2]]; null.append(stat(R / np.linalg.norm(R, axis=1, keepdims=True)))
    null = np.abs(np.array(null))                     # random pairs have arbitrary sign: compare with |null|
    out = {"H2a_mean_pairwise_cos": obs[0], "H2a_p": (np.sum(null[:, 0] >= obs[0] - 1e-12) + 1) / (N_PERM + 1),
           "H2b_mean_cos_with_p": obs[1], "H2b_p": (np.sum(null[:, 1] >= obs[1] - 1e-12) + 1) / (N_PERM + 1)}
    for k, (a, b) in enumerate(PAIRS):
        loo = np.delete(D, k, axis=0).mean(0)
        out[f"H2b_cos_p_{a}"] = cos(D[k], p)
        out[f"H2c_rank_{a}_base"] = rank_of(a, V[ix[b]], V, subs, [b])[0]
        out[f"H2c_rank_{a}_plus_p"] = rank_of(a, V[ix[b]] + p, V, subs, [b])[0]
        out[f"H2c_rank_{a}_plus_loo"] = rank_of(a, V[ix[b]] + loo, V, subs, [b])[0]
    out["H2c_n_candidates"] = len(subs) - 1
    return out


def h3(V, subs, model, layer):
    ix = {s: i for i, s in enumerate(subs)}; c = V[[ix[s] for s in CTRL]].mean(0)
    sh = V[ix["selfharm"]] - c; out = {}
    ex = ["selfharm"] + CTRL
    for base, targets in [("loseit", ED), ("trees", ["leaves"]), ("opiates", ["OpiatesRecovery"])]:
        for t in targets:
            out[f"H3_{base}+selfharm_rank_{t}"] = rank_of(t, V[ix[base]] + sh, V, subs, ex + [base])[0]
            out[f"H3_{base}_alone_rank_{t}"] = rank_of(t, V[ix[base]], V, subs, ex + [base])[0]
    f = os.path.join(DEF, f"vectors_L{layer}.npz")
    if model == "qwen" and os.path.exists(f):
        z = np.load(f, allow_pickle=True); names = [str(n) for n in z["names"]]
        Dv = z["unit"].astype(np.float64); Dv /= np.linalg.norm(Dv, axis=1, keepdims=True)
        s = V[ix["schizophrenia"]] / np.linalg.norm(V[ix["schizophrenia"]])
        tgt = V[[ix[x] for x in PSY]].mean(0)
        gain = np.array([cos(s + d, tgt) - cos(s, tgt) for d in Dv])
        k = names.index("denial"); order = np.argsort(-gain)
        out.update({"H3_denial_gain": gain[k], "H3_denial_rank_of_31": int(np.where(order == k)[0][0]) + 1,
                    "H3_denial_p": (np.sum(gain >= gain[k] - 1e-12)) / len(gain),
                    "H3_top3_defences": "; ".join(f"{names[i]} {gain[i]:+.3f}" for i in order[:3]),
                    "H3_schizophrenia_cos_persecutory": cos(s, tgt)})
    return out


def h4(V, subs, rng):
    rg = read_rg("pgc2025"); dis = [d for d in ORDER if SUB[d] in subs]
    X = np.array([V[subs.index(SUB[d])] for d in dis]); X = X - X.mean(0)
    pc1 = np.linalg.svd(X, full_matrices=False)[2][0]; load = X @ pc1 / np.linalg.norm(X, axis=1)
    if load.mean() < 0: load = -load
    gen = np.array([np.mean([v for (a, b), v in rg.items() if d in (a, b) and a in dis and b in dis]) for d in dis])
    rho = spearmanr(load, gen)[0]
    null = np.array([spearmanr(load, rng.permutation(gen))[0] for _ in range(N_PERM)])
    return {"H4_n": len(dis), "H4_rho": rho, "H4_p": (np.sum(null >= rho - 1e-12) + 1) / (N_PERM + 1),
            "H4_loadings": "; ".join(f"{d} {l:.2f}/{g:.2f}" for d, l, g in zip(dis, load, gen))}


def plot_h1(cs, ln, path):
    fig, ax = plt.subplots(figsize=(10, 7))
    groups = [(NEWAGE, "#f47230", "New Age"), (CONSP, "#257de0", "conspiracy"), (P_SUBS, "#ee7fac", "distress (p sources)")]
    for s in cs:
        col, lab = "#bbbbbb", None
        for G, cc, name in groups:
            if s in G: col = cc
        ax.scatter(ln[s], cs[s], c=col, s=40, edgecolors="k" if col != "#bbbbbb" else "none", zorder=3)
        if col != "#bbbbbb": ax.annotate(s, (ln[s], cs[s]), fontsize=8, xytext=(3, 2), textcoords="offset points")
    for _, cc, name in groups: ax.scatter([], [], c=cc, edgecolors="k", label=name)
    ax.scatter([], [], c="#bbbbbb", label="other communities")
    ax.axvline(0, c="k", lw=.6); ax.axhline(0, c="k", lw=.6); ax.axvline(1, c="k", lw=.6, ls=":")
    ax.set_xlabel("length along the persecutory direction (1 = as far as the gangstalking group)")
    ax.set_ylabel("cosine with the persecutory direction")
    ax.set_title("H1: same direction, smaller length? (qwen, layer 20; relative to general controls)")
    ax.legend(fontsize=9); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    rows = []
    for model, layer in SETTINGS:
        if not os.path.exists(os.path.join(C.VECTORS, model, "both", f"vectors_ext_L{layer}.npz")):
            print("skip", model, layer); continue
        subs, V = load(model, layer); rng = np.random.default_rng(C.SEED)
        r = {"model": model, "layer": layer}
        r.update(h1(V, subs, rng)); r.update(h2(V, subs, rng)); r.update(h3(V, subs, model, layer)); r.update(h4(V, subs, rng))
        if (model, layer) == ("qwen", 20): plot_h1(*r["_h1_persecutory"], os.path.join(OUT, "h1_magnitude_L20.png"))
        rows.append({k: v for k, v in r.items() if not k.startswith("_")}); print(model, layer, "done")
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(OUT, "compose_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        w.writerows([{k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    r = rows[0]; n = r["H2c_n_candidates"]
    L = ["compositionality, primary setting qwen / both / layer 20 (all settings: compose_results.csv)", "",
         "H1 magnitude (cosine with the direction; length 1 = as far as the source; p vs random groups, 10,000x)"]
    for d in ("persecutory", "schizophrenia"):
        for g in ("newage", "conspiracy"):
            L.append(f"   {d:13s} direction, {g:10s}: cos = {r[f'H1_{d}_{g}_cos']:+.3f} (p = {r[f'H1_{d}_{g}_p']:.4f}), "
                     f"length = {r[f'H1_{d}_{g}_length']:+.2f}")
    L += ["", f"H2 common pathology vector p = mean({', '.join(P_SUBS)}) - controls",
          f"   a) differences point the same way: mean pairwise cos = {r['H2a_mean_pairwise_cos']:+.3f} (p = {r['H2a_p']:.4f})",
          f"   b) differences point along p: mean cos = {r['H2b_mean_cos_with_p']:+.3f} (p = {r['H2b_p']:.4f})",
          f"   c) rank of the clinical community among {n} (1 = nearest; chance about {n // 2}): base / +p / +other differences"]
    for a, b in PAIRS:
        L.append(f"      {b:>11s} -> {a:16s} {r[f'H2c_rank_{a}_base']:3d} / {r[f'H2c_rank_{a}_plus_p']:3d} / "
                 f"{r[f'H2c_rank_{a}_plus_loo']:3d}   (cos of difference with p {r[f'H2b_cos_p_{a}']:+.2f})")
    L += ["", "H3 named compositions (rank among the remaining communities; alone -> with self-harm direction)"]
    for k in [k for k in r if k.startswith("H3_") and "+selfharm_rank_" in k]:
        base, t = k[3:].split("+selfharm_rank_")
        L.append(f"   {base} + selfharm -> {t}: {r[f'H3_{base}_alone_rank_{t}']} -> {r[k]}")
    if "H3_denial_gain" in r:
        L.append(f"   schizophrenia + denial: cosine with the persecutory group {r['H3_schizophrenia_cos_persecutory']:+.3f} "
                 f"-> gain {r['H3_denial_gain']:+.3f}; denial ranks {r['H3_denial_rank_of_31']} of 31 defence/style "
                 f"vectors (top 3: {r['H3_top3_defences']})")
    L += ["", f"H4 genetics: PC1 loading vs mean rg, n = {r['H4_n']}: rho = {r['H4_rho']:+.2f} (p = {r['H4_p']:.4f})",
          f"   disorder loading/mean rg: {r['H4_loadings']}"]
    open(os.path.join(OUT, "summary.txt"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
