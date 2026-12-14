"""Concept vectors for the original subreddits plus config.EXTRA, on the ORIGINAL centring.

Original part is identical to maps.py (same selection, same MIN_POSTS_MAP); extra subreddits are their mean state minus
the original grand mean (mean of the original subreddit means), so adding them changes no existing vector.
Inputs: qwen_states_v1/states_<key>(_h.npy|.npz), states_extra_<key>(_h.npy|.npz)
Output: concept_vectors_v1/<key>/<kind>/vectors_ext_L<l>.npz (same fields as vectors_L<l>.npz)
Usage: python -m psy1.extvec qwen|qwen_abl
"""
import os, sys

import numpy as np

from psy1 import config as C
from psy1.maps import GROUPS

EXTRA_GROUPS = list(C.EXTRA)


def means(stem, kind, li, order):
    Z = np.load(os.path.join(C.STATES, f"{stem}.npz")); H = np.load(os.path.join(C.STATES, f"{stem}_h.npy"), mmap_mode="r")
    sel = np.ones(len(Z["ids"]), bool) if kind == "both" else Z["kind"] == kind
    sr = Z["subreddit"]
    allsubs = sorted(set(sr[sel]), key=lambda s: (order.index(C.SUB2GROUP[s]), s))
    n = {s: int((sel & (sr == s)).sum()) for s in allsubs}
    subs = [s for s in allsubs if n[s] >= C.MIN_POSTS_MAP]
    M = np.stack([H[np.flatnonzero(sel & (sr == s)), li].astype(np.float64).mean(0) for s in subs])
    return subs, M, [n[s] for s in subs], str(Z["model"]), [s for s in allsubs if s not in subs]


def main(key):
    layers = list(np.load(os.path.join(C.STATES, f"states_{key}.npz"))["layers"])
    for kind in ("both", "posts", "comments"):
        for layer in (12, 20, 24):
            li = layers.index(layer)
            s0, M0, n0, model, _ = means(f"states_{key}", kind, li, GROUPS)
            s1, M1, n1, _, drop = means(f"states_extra_{key}", kind, li, EXTRA_GROUPS)
            g = M0.mean(0); V = np.vstack([M0, M1]) - g; U = V / np.linalg.norm(V, axis=1, keepdims=True)
            subs = s0 + s1
            out = os.path.join(C.VECTORS, key, kind); os.makedirs(out, exist_ok=True)
            np.savez(os.path.join(out, f"vectors_ext_L{layer}.npz"), subs=np.array(subs),
                     group=np.array([C.SUB2GROUP[s] for s in subs]), role=np.array([C.SUB2ROLE[s] for s in subs]),
                     vectors=V.astype(np.float32), unit=U.astype(np.float32), n=np.array(n0 + n1), layer=layer, kind=kind,
                     model=model)
            print(f"{key} {kind} L{layer}: {len(s0)} original + extra {dict(zip(s1, n1))}; extra left out {drop}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
