"""Step 1b: usable posts and comments -> Datasets/Preprocessed/reddit_v1/posts.jsonl (one row per text, field `kind`).

Per subreddit and kind: exact duplicates removed, max PER_AUTHOR texts per author, random sample of PER_SUB.
Usage: python -m psy1.prepare [--extra]   (--extra: config.EXTRA -> extra.jsonl, extra_prepare_counts.json)
"""
import json, os, random, sys
from collections import defaultdict

from psy1 import config as C
from psy1.download import paths, text_of


def main():
    extra = "--extra" in sys.argv
    rng = random.Random(C.SEED)
    rows, counts = [], {}
    for g, L in (C.EXTRA if extra else C.SUBREDDITS).items():
        for sub, role in L:
            for kind in C.KINDS:
                path = paths(sub, kind)[0]
                items = [json.loads(l) for l in open(path)] if os.path.exists(path) else []
                seen, by_author = set(), defaultdict(list)
                for p in items:
                    text = text_of(p, kind)
                    if text is None or text in seen:
                        continue
                    seen.add(text); by_author[p["author"]].append((p, text))
                pool = []
                for a in sorted(by_author):
                    L2 = by_author[a]; rng.shuffle(L2); pool += L2[:C.PER_AUTHOR]
                rng.shuffle(pool); pool = pool[:C.PER_SUB]
                for p, text in pool:
                    rows.append({"id": p["id"], "kind": kind, "subreddit": sub, "group": g, "role": role, "author": p["author"],
                                 "created_utc": int(p["created_utc"]), "link_id": p.get("link_id"), "text": text})
                counts[f"{sub}|{kind}"] = {"group": g, "role": role, "downloaded": len(items), "usable_unique": len(seen),
                                           "authors": len(by_author), "sampled": len(pool)}
                print(f"{kind:8s} {sub:24s} {g:16s} downloaded {len(items):7d} usable {len(seen):6d} "
                      f"authors {len(by_author):6d} sampled {len(pool):5d}")
    os.makedirs(C.DATA, exist_ok=True)
    with open(os.path.join(C.DATA, "extra.jsonl" if extra else "posts.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    json.dump(counts, open(os.path.join(C.DATA, ("extra_" if extra else "") + "prepare_counts.json"), "w"), indent=1)
    print("DONE prepare", len(rows), "texts")


if __name__ == "__main__":
    main()
