"""Experiment C, every layer: text-vs-genetics correlation as a function of hidden-state index (0 = embeddings .. 28).

extract <key>  (GPU) one pass over reddit_v1/posts.jsonl + extra.jsonl with the same text handling as extract.py
               (plain text, tokens START_TOKEN..MAXLEN), but instead of saving per-text states it sums the per-text
               mean state per (subreddit, kind) at ALL layers -> qwen_states_v1/layer_sums_<key>.npz (stays on the cluster).
cos <key>      (CPU) concept_vectors_v1/<key>/layer_cos.npz: cosine matrices [kind, layer, sub, sub] for the taxonomy subreddits,
               centred exactly like extvec.py (minus the mean of the ORIGINAL subreddit means, >= MIN_POSTS_MAP texts).
plot           (local) Mantel r / rho per layer against PGC 2025, Grotzinger 2022, Lee 2019
               -> Experiments/genetics_taxonomy/Results/layerwise_genetics.png, layerwise_genetics.csv
Usage: python -m psy1.layerwise extract|cos qwen|qwen_abl ;  python -m psy1.layerwise plot
"""
import csv, json, os, sys, time

import numpy as np

from psy1 import config as C

KINDS = ("both", "posts", "comments")


def extract(key):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    name, rev = C.MODELS[key]
    R = [json.loads(l) for f in ("posts.jsonl", "extra.jsonl") for l in open(os.path.join(C.DATA, f))]
    groups = sorted({(r["subreddit"], r["kind"]) for r in R}); gid = {g: i for i, g in enumerate(groups)}
    G = torch.tensor([gid[(r["subreddit"], r["kind"])] for r in R], device="cuda")
    tok = AutoTokenizer.from_pretrained(name, revision=rev); tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(name, revision=rev, torch_dtype=torch.bfloat16).to("cuda").eval()
    nl = model.config.num_hidden_layers + 1
    S = torch.zeros(len(groups), nl, model.config.hidden_size, dtype=torch.float64, device="cuda")
    N = torch.zeros(len(groups), dtype=torch.long, device="cuda")
    texts = [r["text"] for r in R]; order = np.argsort([-len(t) for t in texts]); t0 = time.time()
    with torch.no_grad():
        for b in range(0, len(R), C.BATCH):
            ix = np.sort(order[b:b + C.BATCH])
            enc = tok([texts[i] for i in ix], return_tensors="pt", padding=True, truncation=True, max_length=C.MAXLEN,
                      add_special_tokens=False).to("cuda")
            hs = model(**enc, output_hidden_states=True).hidden_states
            m = enc.attention_mask.clone(); m[:, :C.START_TOKEN] = 0
            short = m.sum(1) == 0; m[short] = enc.attention_mask[short]
            m = m.float()[..., None]
            # per-text mean, rounded to fp16 like the saved states of extract.py, then summed per group
            X = torch.stack([(h.float() * m).sum(1) / m.sum(1) for h in hs], 1).half().double()
            g = G[torch.as_tensor(ix, device="cuda")]
            S.index_add_(0, g, X); N.index_add_(0, g, torch.ones_like(g))
            if b // C.BATCH % 500 == 0:
                print(f"{b + len(ix)}/{len(R)} | {time.time() - t0:.0f}s", flush=True)
    S, N = S.cpu().numpy(), N.cpu().numpy()
    os.makedirs(C.STATES, exist_ok=True)
    np.savez(os.path.join(C.STATES, f"layer_sums_{key}.npz"), sums=S, n=N, sub=np.array([g[0] for g in groups]),
             kind=np.array([g[1] for g in groups]), model=name, revision=rev)
    print("DONE extract", key, len(R), f"{time.time() - t0:.0f}s", flush=True)


def cosines(key):
    from psy1.taxonomy import SUB, SUB_ALT
    Z = np.load(os.path.join(C.STATES, f"layer_sums_{key}.npz"))
    S, N, sub, kind = Z["sums"], Z["n"], Z["sub"], Z["kind"]
    want = sorted(set(SUB.values()) | set(SUB_ALT.values())); orig = {s for L in C.SUBREDDITS.values() for s, _ in L}
    out = np.zeros((len(KINDS), S.shape[1], len(want), len(want)))
    for k, K in enumerate(KINDS):
        sel = np.ones(len(sub), bool) if K == "both" else kind == K
        subs = sorted(set(sub[sel]))
        n = {s: N[sel & (sub == s)].sum() for s in subs}
        M = {s: S[sel & (sub == s)].sum(0) / n[s] for s in subs}                  # [layers, d]
        gm = np.mean([M[s] for s in subs if s in orig and n[s] >= C.MIN_POSTS_MAP], 0)
        V = np.stack([M[s] - gm for s in want], 1)                                # [layers, subs, d]
        U = V / np.linalg.norm(V, axis=2, keepdims=True)
        out[k] = U @ U.transpose(0, 2, 1)
    d = os.path.join(C.VECTORS, key); os.makedirs(d, exist_ok=True)
    np.savez(os.path.join(d, "layer_cos.npz"), cos=out, subs=np.array(want), kinds=np.array(KINDS), model=str(Z["model"]))
    print("wrote", os.path.join(d, "layer_cos.npz"), out.shape, flush=True)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from psy1.taxonomy import OUT, SOURCES, SUB, mantel, read_rg, text_block
    SRC_COL = {"pgc2025": "#257de0", "grotzinger2022": "#f47230", "lee2019": "#00b894"}
    rows = []
    for key in ("qwen", "qwen_abl"):
        p = os.path.join(C.VECTORS, key, "layer_cos.npz")
        if not os.path.exists(p): print("missing", p); continue
        Z = np.load(p); subs = [str(s) for s in Z["subs"]]; k = list(Z["kinds"]).index("both")
        for li in range(Z["cos"].shape[1]):
            for src in SOURCES:
                rg = read_rg(src); dis, T, _ = text_block(subs, Z["cos"][k, li], rg, SUB)
                r = mantel(T, dis, rg, n_perm=2000)
                rows.append(dict(model=key, layer=li, source=src, r=r["r"], p_r=r["p_r"], rho=r["rho"], p_rho=r["p_rho"]))
    with open(os.path.join(OUT, "layerwise_genetics.csv"), "w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for a, stat, lab in [(ax[0], "r", "Pearson r"), (ax[1], "rho", "Spearman ρ")]:
        for src, c in SRC_COL.items():
            for key, ls in [("qwen", "-"), ("qwen_abl", "--")]:
                R = [x for x in rows if x["model"] == key and x["source"] == src]
                if not R: continue
                L = np.array([x["layer"] for x in R]); v = np.array([x[stat] for x in R])
                sig = np.array([x["p_" + ("r" if stat == "r" else "rho")] < .05 for x in R])
                a.plot(L, v, ls=ls, c=c, lw=2 if key == "qwen" else 1.2, alpha=1 if key == "qwen" else .7)
                if key == "qwen": a.scatter(L[sig], v[sig], s=18, c=c, zorder=3)
            best = max((x for x in rows if x["model"] == "qwen" and x["source"] == src), key=lambda x: x[stat], default=None)
            if best: a.annotate(f"L{best['layer']}", (best["layer"], best[stat]), xytext=(0, 6), textcoords="offset points",
                                ha="center", fontsize=9, color=c)
        a.axhline(0, c="#6b6b6b", lw=.8); a.axvline(C.MAP_LAYER, c="#bbbbbb", lw=1, ls=":")
        a.set_xlabel("hidden-state index (0 = embeddings)"); a.set_title(f"text cosine vs genetic rg ({lab})")
        a.grid(c="#e6e6e6"); a.spines[["top", "right"]].set_visible(False)
    ax[0].set_ylabel("Mantel correlation across disorder pairs")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], c=c, lw=2, label=SOURCES[s]) for s, c in SRC_COL.items()]
    h += [Line2D([], [], c="#6b6b6b", lw=2, label="Qwen2.5-7B"), Line2D([], [], c="#6b6b6b", lw=1.2, ls="--", label="abliterated"),
          Line2D([], [], ls="", marker="o", c="#6b6b6b", ms=5, label="p < .05 (Qwen)")]
    fig.legend(handles=h, loc="center left", bbox_to_anchor=(1.0, .5), frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "layerwise_genetics.png"), dpi=160, bbox_inches="tight")
    print("wrote layerwise_genetics.png")


if __name__ == "__main__":
    {"extract": lambda: extract(sys.argv[2]), "cos": lambda: cosines(sys.argv[2]), "plot": plot}[sys.argv[1]]()
