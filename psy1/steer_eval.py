"""Independent check of the steering outputs (CPU): a TF-IDF + logistic-regression classifier trained only on the real
subreddit texts (reddit_v1/posts.jsonl, the mapped subreddits) predicts the subreddit of each generated text.

The classifier never sees the LLM. Train/test split by author (20% of authors held out) for its own accuracy.
For each steered output: rank of the steering subreddit among all subreddits (1 = best, chance = (S+1)/2), its
probability, and the predicted group. Baselines: the same subreddit's rank in unsteered and random-direction outputs
(same prompts), so a gain is measured against what the prompt alone gives. Also distinct-2 (share of unique word
bigrams) as a crude coherence measure.
Writes Experiments/steering/Results/eval_<model>.csv (one row per output) and summary_<model>.txt.
Usage: python -m psy1.steer_eval qwen|qwen_abl
"""
import json, os, sys, zlib

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier

from psy1 import config as C


def distinct2(t):
    w = t.lower().split(); b = list(zip(w, w[1:]))
    return len(set(b)) / max(1, len(b))


def main(key):
    out = C.results("steering")
    Z = np.load(os.path.join(C.VECTORS, key, "both", f"vectors_L{C.MAP_LAYER}.npz"))
    subs = [str(s) for s in Z["subs"]]; sidx = {s: i for i, s in enumerate(subs)}
    R = [r for r in map(json.loads, open(os.path.join(C.DATA, "posts.jsonl"))) if r["subreddit"] in sidx]
    test = np.array([zlib.crc32(r["author"].encode()) % 5 == 0 for r in R])
    y = np.array([sidx[r["subreddit"]] for r in R]); X_text = [r["text"] for r in R]
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=300_000, sublinear_tf=True, strip_accents="unicode")
    X = vec.fit_transform(X_text)
    clf = SGDClassifier(loss="log_loss", alpha=2e-6, max_iter=30, tol=1e-4, random_state=C.SEED, n_jobs=8)
    clf.fit(X[~test], y[~test])
    P = clf.predict_proba(X[test]); acc = (P.argmax(1) == y[test]).mean()
    rank_true = (P > P[np.arange(len(P)), y[test]][:, None]).sum(1) + 1
    grp = np.array([C.SUB2GROUP[s] for s in subs])
    gacc = (grp[P.argmax(1)] == grp[y[test]]).mean()
    lines = [f"Classifier (TF-IDF 1-2 grams + logistic regression), held-out authors: top-1 {acc:.3f}, group top-1 {gacc:.3f}, "
             f"median rank of true subreddit {np.median(rank_true):.0f} of {len(subs)} (chance {(len(subs) + 1) / 2:.1f})"]
    clf.fit(X, y)   # refit on all texts for the generated outputs

    G = [json.loads(l) for l in open(os.path.join(out, f"{key}.jsonl"))]
    PG = clf.predict_proba(vec.transform([g["output"] for g in G]))
    import csv
    with open(os.path.join(out, f"eval_{key}.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["prompt_id", "frac", "sample", "direction", "pred_sub", "pred_group", "own_rank", "own_prob", "distinct2"])
        for g, p in zip(G, PG):
            d = g["direction"]; own = sidx.get(d)
            rk = int((p > p[own]).sum() + 1) if own is not None else ""
            pr = float(p[own]) if own is not None else ""
            g.update(own_rank=rk, pred=subs[p.argmax()], d2=distinct2(g["output"]))
            w.writerow([g["prompt_id"], g["frac"], g["sample"], d, subs[p.argmax()], grp[p.argmax()], rk, pr, f"{g['d2']:.3f}"])

    # baseline: rank of each subreddit in outputs that were NOT steered towards it (unsteered + random directions)
    base = [p for g, p in zip(G, PG) if g["direction"] == "unsteered" or g["direction"].startswith("random")]
    base = np.array(base); base_rank = np.array([[(b > b[i]).sum() + 1 for i in range(len(subs))] for b in base])
    lines.append(f"Baseline (unsteered + random-direction outputs, n={len(base)}): median rank of a subreddit = "
                 f"{np.median(base_rank):.0f}; per-subreddit median baseline rank used for the gains below")
    bmed = np.median(base_rank, 0)
    lines.append("\nfrac | median own rank | top-1 own | top-5 own | group top-1 | median gain vs baseline rank | distinct-2 (steered / random)")
    for fr in sorted({g["frac"] for g in G if g["frac"] > 0}):
        S = [g for g in G if g["frac"] == fr and g["direction"] in sidx]
        Rn = [g for g in G if g["frac"] == fr and g["direction"].startswith("random")]
        rk = np.array([g["own_rank"] for g in S])
        gain = np.array([bmed[sidx[g["direction"]]] - g["own_rank"] for g in S])
        g1 = np.mean([C.SUB2GROUP[g["pred"]] == C.SUB2GROUP[g["direction"]] for g in S])
        lines.append(f"{fr:4.2f} | {np.median(rk):5.0f} | {np.mean(rk == 1):.3f} | {np.mean(rk <= 5):.3f} | {g1:.3f} | "
                     f"{np.median(gain):+.0f} | {np.mean([g['d2'] for g in S]):.2f} / {np.mean([g['d2'] for g in Rn]):.2f}")
    un = [g["d2"] for g in G if g["direction"] == "unsteered"]
    lines.append(f"unsteered distinct-2: {np.mean(un):.2f}")
    # per subreddit at the strongest frac where outputs stay coherent on average (reported for every frac in the csv)
    lines.append("\nPer subreddit, median own rank at frac 0.5 / 0.75 / 1.0 (baseline median rank):")
    for s in subs:
        r = [np.median([g["own_rank"] for g in G if g["direction"] == s and g["frac"] == fr]) for fr in (0.5, 0.75, 1.0)]
        lines.append(f"  {s:24s} {C.SUB2GROUP[s]:16s} {r[0]:4.0f} {r[1]:4.0f} {r[2]:4.0f}   ({bmed[sidx[s]]:.0f})")
    txt = "\n".join(lines); print(txt)
    open(os.path.join(out, f"summary_{key}.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
