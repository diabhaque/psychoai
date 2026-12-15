"""taxonomy_structure: which taxonomy emerges bottom-up from the concept vectors, and does it look more like DSM-5-TR
or HiTOP? Plan and hypotheses: Experiments/taxonomy_structure/README.md (fixed before the first run).

1) Clustering: average-linkage hierarchical clustering (cosine distance) of the 41 clinical communities in
   taxonomy.LAB, cut at k = #DSM chapters and k = #HiTOP spectra; adjusted Rand index (ARI) with each label set;
   null = labels shuffled across communities (10,000x).
2) Stability: ARI between clusterings of different settings (posts vs comments, qwen vs qwen_abl, layers).
3) Hierarchy: QAP regression of cosine on same HiTOP spectrum + same superspectrum (5,000 node permutations);
   gap = among different-spectrum pairs, same minus different superspectrum.
4) Dendrograms (descriptive): clinical communities with DSM/HiTOP colour bars; all 75 coloured by doc group.
Primary setting: qwen, both, layer 20. Every setting goes to structure_results.csv.
Input: Datasets/Preprocessed/concept_vectors_v1/<model>/<kind>/vectors_ext_L<l>.npz
Outputs: Experiments/taxonomy_structure/Results/{summary.txt, structure_results.csv, dendrogram_*.png}
Usage: python -m psy1.structure
"""
import csv, os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score as ari

from psy1 import config as C
from psy1.taxonomy import LAB

OUT = C.results("taxonomy_structure")
# HiTOP superspectra (Kotov et al. 2021, World Psychiatry 20:57). The proposed neurodevelopmental spectrum has none.
SUPER = {"internalizing": "emotional dysfunction", "somatoform": "emotional dysfunction", "thought": "psychosis",
         "disinhibited": "externalizing", "neurodev_proposed": "neurodevelopmental"}
SETTINGS = [("qwen", "both", 20), ("qwen", "both", 12), ("qwen", "both", 24), ("qwen_abl", "both", 20),
            ("qwen_abl", "both", 12), ("qwen_abl", "both", 24), ("qwen", "posts", 20), ("qwen", "comments", 20)]


def load(model, kind, layer):
    d = os.path.join(C.VECTORS, model, kind)
    p = os.path.join(d, f"vectors_ext_L{layer}.npz")
    z = np.load(p if os.path.exists(p) else os.path.join(d, f"vectors_L{layer}.npz"), allow_pickle=True)
    U = z["unit"].astype(np.float64); U /= np.linalg.norm(U, axis=1, keepdims=True)
    return [str(s) for s in z["subs"]], U, [str(g) for g in z["group"]]


def tree(U):
    D = np.clip(1 - U @ U.T, 0, 2); np.fill_diagonal(D, 0)
    return linkage(squareform(D, checks=False), method="average")


def ari_test(clusters, labels, n_perm=10000, seed=C.SEED):
    obs = ari(labels, clusters); rng = np.random.default_rng(seed)
    null = np.array([ari(rng.permutation(labels), clusters) for _ in range(n_perm)])
    return obs, (np.sum(null >= obs - 1e-12) + 1) / (n_perm + 1)


def hierarchy_qap(U, spec, n_perm=5000, seed=C.SEED):
    sup = np.array([SUPER[s] for s in spec]); spec = np.array(spec)
    iu = np.triu_indices(len(spec), 1)
    ss = (spec[:, None] == spec[None, :])[iu]; su = (sup[:, None] == sup[None, :])[iu]
    X = np.column_stack([np.ones(len(ss)), ss, su]).astype(float); S = U @ U.T

    def stats(M):
        y = M[iu]; b = np.linalg.lstsq(X, y, rcond=None)[0]
        return np.array([b[1], b[2], y[~ss & su].mean() - y[~ss & ~su].mean()])
    obs = stats(S); rng = np.random.default_rng(seed)
    null = np.array([stats(S[np.ix_(p, p)]) for p in (rng.permutation(len(spec)) for _ in range(n_perm))])
    p = (np.sum(null >= obs - 1e-12, 0) + 1) / (n_perm + 1)
    return obs, p, int((~ss & su).sum())


def analyse(model, kind, layer):
    subs, U, _ = load(model, kind, layer)
    keep = [s for s in LAB if s in subs]; X = U[[subs.index(s) for s in keep]]
    dsm = [LAB[s][0] for s in keep]; hit = [LAB[s][1] for s in keep]
    Z = tree(X); row = dict(model=model, kind=kind, layer=layer, n=len(keep))
    cuts = {}
    for cut, k in [("kDSM", len(set(dsm))), ("kHiTOP", len(set(hit)))]:
        cl = fcluster(Z, k, criterion="maxclust"); cuts[cut] = cl
        for lab, L in [("DSM", dsm), ("HiTOP", hit)]:
            row[f"ARI_{lab}_{cut}"], row[f"p_{lab}_{cut}"] = ari_test(cl, L)
    b, p, n_cross = hierarchy_qap(X, hit)
    row.update(beta_sameSpectrum=b[0], p_sameSpectrum=p[0], beta_sameSuper=b[1], p_sameSuper=p[1],
               gap_super_acrossSpectra=b[2], p_gap=p[2], n_pairs_gap=n_cross)
    return row, keep, cuts, Z


COL = plt.cm.tab20(np.arange(20))


def bars(ax, order_labels, title):
    cats = sorted(set(order_labels)); cmap = {c: COL[i % 20] for i, c in enumerate(cats)}
    ax.imshow([[cmap[c] for c in order_labels]], aspect="auto"); ax.set_yticks([0]); ax.set_yticklabels([title])
    ax.set_xticks([]); return cmap


def plot_clinical(keep, Z, path, layer):
    fig = plt.figure(figsize=(15, 8.5)); g = fig.add_gridspec(3, 1, height_ratios=[10, .6, .6], hspace=.05)
    a = fig.add_subplot(g[0]); d = dendrogram(Z, labels=keep, ax=a, leaf_rotation=90, color_threshold=0,
                                              above_threshold_color="#555")
    a.set_ylabel("cosine distance (average linkage)"); a.set_title(f"41 clinical communities, qwen, layer {layer}")
    order = d["ivl"]; a.set_xticklabels([])
    for row, (i, name) in enumerate([(0, "DSM-5-TR"), (1, "HiTOP")]):
        ax = fig.add_subplot(g[row + 1]); cm = bars(ax, [LAB[s][i] for s in order], name)
        if row == 1:
            ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=90, fontsize=9)
        h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in cm.values()]
        fig.legend(h, list(cm), title=name, loc="upper right", bbox_to_anchor=(.995, .97 - .33 * row), fontsize=8)
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)


def plot_all(path, layer=20):
    subs, U, grp = load("qwen", "both", layer); Z = tree(U)
    fig = plt.figure(figsize=(20, 8)); g = fig.add_gridspec(2, 1, height_ratios=[10, .6], hspace=.05)
    a = fig.add_subplot(g[0]); d = dendrogram(Z, labels=subs, ax=a, color_threshold=0, above_threshold_color="#555")
    a.set_xticklabels([]); a.set_ylabel("cosine distance (average linkage)")
    a.set_title(f"All {len(subs)} communities, qwen, layer {layer} (descriptive)")
    ax = fig.add_subplot(g[1]); order = d["ivl"]; gmap = dict(zip(subs, grp))
    cm = bars(ax, [gmap[s] for s in order], "doc group")
    ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=90, fontsize=8)
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in cm.values()], list(cm), loc="upper right", fontsize=8)
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)


def main():
    rows, cuts = [], {}
    for m, k, l in SETTINGS:
        if not os.path.exists(os.path.join(C.VECTORS, m, k)):
            print("skip", m, k); continue
        r, keep, c, Z = analyse(m, k, l); rows.append(r); cuts[(m, k, l)] = (keep, c)
        if (m, k, l) == ("qwen", "both", 20): plot_clinical(keep, Z, os.path.join(OUT, "dendrogram_clinical_L20.png"), 20)
        print(m, k, l, "done")
    with open(os.path.join(OUT, "structure_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader()
        w.writerows([{k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    def agree(a, b, c):                                  # ARI on the communities present in both settings
        (ka, ca), (kb, cb) = cuts[a], cuts[b]; common = [x for x in ka if x in kb]
        return ari([ca[c][ka.index(x)] for x in common], [cb[c][kb.index(x)] for x in common])
    base = ("qwen", "both", 20); stab = []
    for other in [("qwen", "posts", 20), ("qwen", "comments", 20), ("qwen_abl", "both", 20), ("qwen", "both", 12),
                  ("qwen", "both", 24)]:
        if other in cuts:
            stab.append((other, *[agree(base, other, c) for c in ("kDSM", "kHiTOP")]))
    if ("qwen", "posts", 20) in cuts and ("qwen", "comments", 20) in cuts:
        stab.append((("posts", "vs", "comments"),
                     *[agree(("qwen", "posts", 20), ("qwen", "comments", 20), c) for c in ("kDSM", "kHiTOP")]))
    plot_all(os.path.join(OUT, "dendrogram_all_L20.png"))
    r = rows[0]; L = [f"taxonomy_structure, primary setting qwen / both / layer 20, n = {r['n']} clinical communities", ""]
    L.append("1) Bottom-up clusters vs labels (ARI: 0 = chance, 1 = identical; p from 10,000 label shuffles)")
    for cut in ("kDSM", "kHiTOP"):
        L.append(f"   cut at {cut}: ARI with DSM = {r[f'ARI_DSM_{cut}']:.3f} (p = {r[f'p_DSM_{cut}']:.4f}), "
                 f"with HiTOP = {r[f'ARI_HiTOP_{cut}']:.3f} (p = {r[f'p_HiTOP_{cut}']:.4f})")
    L += ["", "2) Stability: ARI between clusterings (cut at kDSM, cut at kHiTOP); stable if posts vs comments >= 0.5"]
    L += [f"   {' '.join(map(str, o))} vs qwen/both/20: {a1:.3f}, {a2:.3f}" if o[1] != "vs" else
          f"   posts vs comments (qwen, 20): {a1:.3f}, {a2:.3f}" for o, a1, a2 in stab]
    L += ["", "3) Hierarchy (QAP, 5,000 node permutations)",
          f"   beta same spectrum = {r['beta_sameSpectrum']:.3f} (p = {r['p_sameSpectrum']:.4f}), "
          f"beta same superspectrum = {r['beta_sameSuper']:.3f} (p = {r['p_sameSuper']:.4f})",
          f"   different spectrum, same vs different superspectrum: {r['gap_super_acrossSpectra']:+.3f} "
          f"(p = {r['p_gap']:.4f}, {r['n_pairs_gap']} pairs in the 'same' cell)", "",
          "All settings: structure_results.csv"]
    open(os.path.join(OUT, "summary.txt"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
