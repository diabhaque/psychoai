"""Experiment C: does the text taxonomy (subreddit concept-vector similarity) match genetics, DSM-5-TR and HiTOP?

1) Genetics. Text cosine between disorder subreddits vs SNP genetic correlations (rg, LDSC) of the PGC Cross-Disorder
   Group. Primary: PGC 2025 (Grotzinger et al., Nature, doi 10.1038/s41586-025-09820-3), 14 disorders, Suppl. Table 1.
   Replications: Grotzinger et al. 2022 (Nat Genet, doi 10.1038/s41588-022-01057-4), 11 disorders, Suppl. Table 2;
   Lee et al. 2019 (Cell 179:1469), 8 disorders, values printed in Fig 1B (Bonferroni-significant pairs only).
   Matrices: Datasets/Preprocessed/genetic_rg/*.csv. Test: Mantel (Pearson, Spearman over pairs); null = random relabelling of the
   disorders (exact when <= 8 disorders, else 10,000 permutations). Also: are disorders on the same genomic factor
   (PGC 2025 five-factor model) more similar in text than disorders on different factors?
2) Labels. Clinical subreddits only, each mapped to a DSM-5-TR chapter and a HiTOP spectrum (mapping below).
   QAP regression of pairwise cosine on "same DSM chapter" and "same HiTOP spectrum" (node permutation, 5000x).
   Key contrast: among pairs from DIFFERENT DSM chapters, are same-HiTOP-spectrum pairs more similar?
Text vectors: Datasets/Preprocessed/concept_vectors_v1/<model>/<kind>/vectors_ext_L<l>.npz (original + config.EXTRA, original centring) when present,
else vectors_L<l>.npz (disorders without a subreddit are then dropped and reported).
Outputs: Experiments/genetics_taxonomy/Results/*.png, genetics_results.csv, genetic_pairs_*.csv, summary.txt
Usage: python -m psy1.taxonomy
"""
import csv, itertools, os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, rankdata, spearmanr

from psy1 import config as C

OUT = C.results("genetics_taxonomy")
GEN = C.GENETICS

# ---------------------------------------------------------------- genetics
ALIAS = {"AUT": "ASD", "MDD": "MD", "ALCH": "AUD"}                 # 2022 names -> 2025 names
# PGC 2025 five-factor model (primary loadings; TS loads weakly on Compulsive and Neurodevelopmental, ANX weakly on
# Compulsive; ADHD weakly on SUD). Order used for all plots.
FACTORS = {"Compulsive": ["AN", "OCD"], "Psychotic (SB)": ["SCZ", "BIP"], "Neurodevelopmental": ["ASD", "ADHD", "TS"],
           "Internalizing": ["PTSD", "MD", "ANX"], "Substance use": ["CUD", "AUD", "NIC", "OUD"]}
ORDER = [d for L in FACTORS.values() for d in L]
FACTOR_OF = {d: f for f, L in FACTORS.items() for d in L}
# disorder -> subreddit. Main: the community of people with the disorder (for SUDs: quitting/recovery communities).
SUB = {"AN": "AnorexiaNervosa", "OCD": "OCD", "TS": "Tourettes", "SCZ": "schizophrenia", "BIP": "bipolar",
       "ASD": "autism", "ADHD": "ADHD", "PTSD": "ptsd", "MD": "depression", "ANX": "Anxiety",
       "CUD": "leaves", "AUD": "stopdrinking", "NIC": "stopsmoking", "OUD": "OpiatesRecovery"}
SUB_ALT = dict(SUB, AN="EDAnonymous", PTSD="CPTSD", CUD="trees", AUD="alcoholism", OUD="opiates")
LEE2019 = {("SCZ", "BIP"): .70, ("SCZ", "MD"): .34, ("SCZ", "OCD"): .35, ("SCZ", "ASD"): .22, ("SCZ", "AN"): .22,
           ("BIP", "MD"): .36, ("BIP", "OCD"): .31, ("BIP", "AN"): .21, ("BIP", "ASD"): .14, ("BIP", "ADHD"): .14,
           ("MD", "ASD"): .45, ("MD", "ADHD"): .44, ("MD", "OCD"): .21, ("MD", "AN"): .17, ("ASD", "ADHD"): .37,
           ("ADHD", "AN"): -.26, ("AN", "OCD"): .50, ("OCD", "TS"): .41, ("ADHD", "TS"): .27, ("MD", "TS"): .22}


def read_rg(name):
    if name == "lee2019":
        return dict(LEE2019)
    out = {}
    for r in csv.DictReader(open(os.path.join(GEN, f"{name}_rg.csv"))):
        out[(ALIAS.get(r["d1"], r["d1"]), ALIAS.get(r["d2"], r["d2"]))] = float(r["rg"])
    return out


SOURCES = {"pgc2025": "PGC 2025 (14 disorders)", "grotzinger2022": "Grotzinger 2022 (11)", "lee2019": "Lee 2019 (8)"}

# ---------------------------------------------------------------- labels (clinical subreddits only)
# DSM-5-TR chapter, HiTOP spectrum (Kotov et al. 2017/2021). Left out: controls, "about" communities, conspiracy,
# new age, cannabis hobby subs, selfharm (NSSI is not a DSM disorder), gender (not psychopathology in HiTOP), Lyme.
LAB = {
    "schizophrenia": ("psychotic", "thought"), "Gangstalking": ("psychotic", "thought"),
    "TargetedIndividuals": ("psychotic", "thought"), "OTIR": ("psychotic", "thought"),
    "targetedenergyweapons": ("psychotic", "thought"), "Morgellons": ("psychotic", "thought"),
    "bipolar": ("bipolar", "thought"),
    "depression": ("depressive", "internalizing"), "SuicideWatch": ("depressive", "internalizing"),
    "Anxiety": ("anxiety", "internalizing"), "OCD": ("ocd", "internalizing"),
    "ptsd": ("trauma", "internalizing"), "CPTSD": ("trauma", "internalizing"), "CPTSDNextSteps": ("trauma", "internalizing"),
    "veterans": ("trauma", "internalizing"), "sexualassault": ("trauma", "internalizing"),
    "rapecounseling": ("trauma", "internalizing"),
    "AnorexiaNervosa": ("eating", "internalizing"), "EDAnonymous": ("eating", "internalizing"),
    "EatingDisorders": ("eating", "internalizing"), "BingeEatingDisorder": ("eating", "internalizing"),
    "proED": ("eating", "internalizing"), "fuckeatingdisorders": ("eating", "internalizing"),
    "BPD": ("personality", "internalizing"),
    "ADHD": ("neurodev", "disinhibited"), "adhdwomen": ("neurodev", "disinhibited"),
    "adhd_college": ("neurodev", "disinhibited"), "ADHD_Programmers": ("neurodev", "disinhibited"),
    "autism": ("neurodev", "neurodev_proposed"), "Tourettes": ("neurodev", "neurodev_proposed"),
    "meth": ("substance", "disinhibited"), "REDDITORSINRECOVERY": ("substance", "disinhibited"),
    "leaves": ("substance", "disinhibited"), "stopdrinking": ("substance", "disinhibited"),
    "alcoholism": ("substance", "disinhibited"), "alcoholicsanonymous": ("substance", "disinhibited"),
    "stopsmoking": ("substance", "disinhibited"), "opiates": ("substance", "disinhibited"),
    "OpiatesRecovery": ("substance", "disinhibited"),
    "Fibromyalgia": ("somatic", "somatoform"), "cfs": ("somatic", "somatoform"),
}
# sensitivity variants: mania also loads on internalizing in HiTOP; fibromyalgia/CFS are contested as psychiatric
VARIANTS = {"main": {}, "bipolar->internalizing": {"bipolar": ("bipolar", "internalizing")},
            "drop somatic": {"Fibromyalgia": None, "cfs": None}}


def load(model="qwen", kind="both", layer=C.MAP_LAYER):
    d = os.path.join(C.VECTORS, model, kind)
    p = os.path.join(d, f"vectors_ext_L{layer}.npz")
    p = p if os.path.exists(p) else os.path.join(d, f"vectors_L{layer}.npz")
    z = np.load(p, allow_pickle=True)
    subs = [str(s) for s in z["subs"]]; U = z["unit"].astype(np.float64)
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    return subs, U @ U.T


def text_block(subs, S, rg, submap):
    dis = [d for d in ORDER if submap.get(d) in subs and any(d in k for k in rg)]
    missing = [d for d in ORDER if any(d in k for k in rg) and d not in dis]
    ix = [subs.index(submap[d]) for d in dis]
    return dis, S[np.ix_(ix, ix)], missing


def mantel(T, dis, rg, n_perm=10000, seed=C.SEED):
    pairs = [(dis.index(a), dis.index(b), v) for (a, b), v in rg.items() if a in dis and b in dis]
    I, J, g = map(np.array, zip(*pairs)); t = T[I, J]
    obs = np.array([pearsonr(t, g)[0], spearmanr(t, g)[0]])
    n = len(dis); rng = np.random.default_rng(seed)
    P = np.array(list(itertools.permutations(range(n)))) if n <= 8 else np.array([rng.permutation(n) for _ in range(n_perm)])
    X = T[P[:, I], P[:, J]]                                               # (perms, pairs)

    def rowcorr(A, b):
        A = A - A.mean(1, keepdims=True); b = b - b.mean()
        return (A @ b) / (np.linalg.norm(A, axis=1) * np.linalg.norm(b))
    null = np.column_stack([rowcorr(X, g), rowcorr(rankdata(X, axis=1), rankdata(g))])
    mc = int(n > 8)                                                       # +1 correction for Monte Carlo nulls
    p = (np.sum(null >= obs - 1e-12, axis=0) + mc) / (len(null) + mc)
    return dict(n_dis=n, n_pairs=len(g), r=obs[0], p_r=p[0], rho=obs[1], p_rho=p[1],
                pairs=[(dis[i], dis[j], v, T[i, j]) for i, j, v in pairs])


def factor_gap(T, dis, n_perm=10000, seed=C.SEED):
    """Mean text cosine within PGC-2025 genomic factors minus between; null = disorder relabelling."""
    f = np.array([FACTOR_OF[d] for d in dis]); iu = np.triu_indices(len(dis), 1)
    same = (f[:, None] == f[None, :])[iu]
    gap = lambda M: M[iu][same].mean() - M[iu][~same].mean()
    obs = gap(T); rng = np.random.default_rng(seed)
    null = np.array([gap(T[np.ix_(p, p)]) for p in (rng.permutation(len(dis)) for _ in range(n_perm))])
    return obs, (np.sum(null >= obs - 1e-12) + 1) / (n_perm + 1)


def qap(subs, S, labels, n_perm=5000, seed=C.SEED):
    keep = [s for s in labels if labels[s] is not None and s in subs]
    idx = [subs.index(s) for s in keep]; Y = S[np.ix_(idx, idx)]
    dsm = np.array([labels[s][0] for s in keep]); hit = np.array([labels[s][1] for s in keep])
    iu = np.triu_indices(len(keep), 1)
    sd = (dsm[:, None] == dsm[None, :])[iu].astype(float); sh = (hit[:, None] == hit[None, :])[iu].astype(float)

    def stats(Yp):
        y = Yp[iu]; X = np.column_stack([np.ones_like(y), sd, sh])
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        r2 = lambda cols: 1 - np.var(y - X[:, cols] @ np.linalg.lstsq(X[:, cols], y, rcond=None)[0]) / np.var(y)
        diff = sd == 0                                          # pairs from different DSM chapters
        hit_gap = y[diff & (sh == 1)].mean() - y[diff & (sh == 0)].mean()
        return np.array([b[1], b[2], r2([0, 1]), r2([0, 2]), r2([0, 1, 2]), hit_gap])

    obs = stats(Y); rng = np.random.default_rng(seed); null = []
    for _ in range(n_perm):
        p = rng.permutation(len(keep)); null.append(stats(Y[np.ix_(p, p)]))
    null = np.array(null); p = (np.sum(null >= obs - 1e-12, 0) + 1) / (n_perm + 1)
    names = ["beta_sameDSM", "beta_sameHiTOP", "R2_DSM", "R2_HiTOP", "R2_both", "HiTOP_gap_acrossDSM"]
    n_cross = int(((sd == 0) & (sh == 1)).sum())
    return dict(zip(names, obs)), dict(zip(names, p)), len(keep), n_cross


def plot_genetic(dis, T, rg, res, title, path, submap, layer=20):
    n = len(dis); G = np.full((n, n), np.nan)  # diagonal left blank in both panels
    for (a, b), v in rg.items():
        if a in dis and b in dis: i, j = dis.index(a), dis.index(b); G[i, j] = G[j, i] = v
    T = T.copy(); np.fill_diagonal(T, np.nan)
    fig, ax = plt.subplots(1, 3, figsize=(24, 7.6), gridspec_kw=dict(width_ratios=[1, 1, 1.05]))
    labels = [f"{d}" for d in dis]
    bounds = [i for i in range(1, n) if FACTOR_OF[dis[i]] != FACTOR_OF[dis[i - 1]]]
    for a, M, ttl, vm in [(ax[0], G, f"Genetic correlation rg ({title})", 1.0),
                          (ax[1], T, f"Text cosine (concept vectors, layer {layer})", 1.0)]:  # same scale
        im = a.imshow(M, cmap="RdBu_r", vmin=-vm, vmax=vm)
        a.set_xticks(range(n)); a.set_yticks(range(n)); a.set_xticklabels(labels, fontsize=11, rotation=90)
        a.set_yticklabels([f"{d}  r/{submap[d]}" for d in dis] if a is ax[1] else labels, fontsize=11)
        for i in range(n):
            for j in range(n):
                if i != j and not np.isnan(M[i, j]):
                    a.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                           color="white" if abs(M[i, j]) > 0.6 * vm else "black")
        for k in bounds: a.axhline(k - .5, c="k", lw=1.2); a.axvline(k - .5, c="k", lw=1.2)
        a.set_title(ttl, fontsize=13); plt.colorbar(im, ax=a, fraction=0.046)
    a = ax[2]; cols = plt.cm.tab10(np.arange(len(FACTORS)))
    P = res["pairs"]; G = np.array([p[2] for p in P]); Tt = np.array([p[3] for p in P])
    resid = (Tt - Tt.mean()) / Tt.std() - (G - G.mean()) / G.std()
    far = set(np.argsort(-np.abs(resid))[:10])  # label within-factor pairs + the 10 largest disagreements
    for k, (d1, d2, g, t) in enumerate(P):
        same = FACTOR_OF[d1] == FACTOR_OF[d2]
        a.scatter(g, t, s=40, zorder=3, c=[cols[list(FACTORS).index(FACTOR_OF[d1])]] if same else "#9a9a9a",
                  edgecolors="k" if same else "none")
        if same or k in far:
            a.annotate(f"{d1}-{d2}", (g, t), fontsize=8, xytext=(3, 2), textcoords="offset points", color="#333")
    for f, c in zip(FACTORS, cols): a.scatter([], [], c=[c], edgecolors="k", label=f"within {f}")
    a.scatter([], [], c="#9a9a9a", label="between factors"); a.legend(fontsize=9, loc="lower right")
    a.set_xlabel("genetic correlation rg", fontsize=12); a.set_ylabel("text cosine", fontsize=12)
    a.set_title(f"r = {res['r']:.2f} (p = {res['p_r']:.3f}), rho = {res['rho']:.2f} (p = {res['p_rho']:.3f}); "
                f"{res['n_pairs']} pairs", fontsize=12)
    fig.text(0.01, 0.01, "Blocks = PGC 2025 genomic factors: " + " | ".join(FACTORS), fontsize=10)
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True); lines, table = [], []
    runs = [("qwen", "both", 20), ("qwen_abl", "both", 20), ("qwen", "posts", 20), ("qwen", "comments", 20),
            ("qwen", "both", 12), ("qwen", "both", 24)]
    lines.append("== 1. Text cosine vs genetic correlation (Mantel; null = disorder relabelling) ==")
    lines.append(f"{'source':24s} {'model':8s} {'kind':8s} L  map  {'dis':>3s} {'pairs':>5s} {'r':>6s} {'p':>6s} "
                 f"{'rho':>6s} {'p':>6s}  factor-gap  p   missing")
    for model, kind, layer in runs:
        subs, S = load(model, kind, layer)
        for src, label in SOURCES.items():
            rg = read_rg(src)
            for mname, submap in [("main", SUB), ("alt", SUB_ALT)]:
                dis, T, missing = text_block(subs, S, rg, submap)
                r = mantel(T, dis, rg)
                fg, pfg = factor_gap(T, dis) if src == "pgc2025" else (np.nan, np.nan)
                table.append(dict(source=src, model=model, kind=kind, layer=layer, map=mname, n_dis=r["n_dis"],
                                  n_pairs=r["n_pairs"], r=r["r"], p_r=r["p_r"], rho=r["rho"], p_rho=r["p_rho"],
                                  factor_gap=fg, p_factor_gap=pfg, missing=" ".join(missing)))
                lines.append(f"{label:24s} {model:8s} {kind:8s} {layer:<2d} {mname:4s} {r['n_dis']:3d} {r['n_pairs']:5d} "
                             f"{r['r']:6.2f} {r['p_r']:6.3f} {r['rho']:6.2f} {r['p_rho']:6.3f}  "
                             f"{fg:+.3f} {pfg:6.4f}   {' '.join(missing)}")
                if (model, kind, layer, mname) == ("qwen", "both", 20, "main"):
                    plot_genetic(dis, T, rg, r, SOURCES[src], os.path.join(OUT, f"genetic_vs_text_{src}_L20.png"), submap)
                    with open(os.path.join(OUT, f"genetic_pairs_{src}_L20.csv"), "w") as f:
                        f.write("d1,d2,rg,text_cos,same_factor\n")
                        for d1, d2, g, t in r["pairs"]:
                            f.write(f"{d1},{d2},{g},{t:.4f},{int(FACTOR_OF[d1] == FACTOR_OF[d2])}\n")
    with open(os.path.join(OUT, "genetics_results.csv"), "w") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0])); w.writeheader(); w.writerows(table)
    # also plot the layer with the highest PGC 2025 Mantel r (qwen both, main map), if it is not the map layer
    best = max((t for t in table if (t["source"], t["model"], t["kind"], t["map"]) == ("pgc2025", "qwen", "both", "main")),
               key=lambda t: t["r"])["layer"]
    if best != 20:
        subs, S = load("qwen", "both", best); rg = read_rg("pgc2025"); dis, T, _ = text_block(subs, S, rg, SUB)
        plot_genetic(dis, T, rg, mantel(T, dis, rg), SOURCES["pgc2025"],
                     os.path.join(OUT, f"genetic_vs_text_pgc2025_L{best}.png"), SUB, best)

    lines.append("\nLeave one disorder out (PGC 2025, qwen both L20, main map):")
    subs, S = load(); rg = read_rg("pgc2025"); dis, T, _ = text_block(subs, S, rg, SUB)
    for d in dis:
        k = [i for i, x in enumerate(dis) if x != d]; r = mantel(T[np.ix_(k, k)], [dis[i] for i in k], rg, n_perm=2000)
        lines.append(f"  without {d:5s}: r = {r['r']:.2f} (p = {r['p_r']:.3f})  rho = {r['rho']:.2f}")
    lines.append("\nLargest disagreements (PGC 2025, qwen both L20; z(text) - z(rg)):")
    r = mantel(T, dis, rg, n_perm=10)
    g = np.array([x[2] for x in r["pairs"]]); t = np.array([x[3] for x in r["pairs"]])
    z = (t - t.mean()) / t.std() - (g - g.mean()) / g.std()
    for i in np.argsort(z):
        if i in np.argsort(z)[:6] or i in np.argsort(z)[-6:]:
            d1, d2, gg, tt = r["pairs"][i]
            lines.append(f"  {d1}-{d2:5s} rg {gg:+.2f} text {tt:+.2f}  {'text >> genes' if z[i] > 0 else 'genes >> text'}")

    lines.append("\n== 2. DSM-5-TR chapter vs HiTOP spectrum, QAP regression of pairwise cosine (5000 node permutations) ==")
    for model, kind, layer in runs[:2]:
        subs, S = load(model, kind, layer)
        for vname, ch in VARIANTS.items():
            lab = dict(LAB); lab.update(ch)
            obs, p, n, ncross = qap(subs, S, lab)
            lines.append(f"{model} {kind} L{layer} [{vname}] n_subs={n}, cross-DSM same-HiTOP pairs={ncross}")
            for k in obs: lines.append(f"    {k:22s} {obs[k]:+.3f}  p = {p[k]:.4f}")
    txt = "\n".join(lines); print(txt)
    open(os.path.join(OUT, "summary.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
