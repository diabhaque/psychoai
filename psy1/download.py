"""Step 1: download submissions or comments for every subreddit in config.SUBREDDITS from the Arctic Shift API.

Pages backwards in time (newest first) until TARGET_TEXT_POSTS usable texts or the start of the subreddit.
Resumable. Files: posts -> Datasets/Raw/reddit/<sub>.jsonl (+ .state.json); comments -> Datasets/Raw/reddit/<sub>.comments.jsonl (+ .state.json).
Usage: python -m psy1.download posts|comments [n_threads] [--extra]   (--extra: only config.EXTRA)
"""
import json, os, re, sys, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor

from psy1 import config as C

RAW = os.path.join(C.RAW, "reddit")
BOT = re.compile(r"(^AutoModerator$|bot$|^\[deleted\]$)", re.I)


def paths(sub, kind):
    stem = os.path.join(RAW, sub if kind == "posts" else f"{sub}.comments")
    return stem + ".jsonl", stem + ".state.json"


def text_of(p, kind):
    """The text to model, or None if the item is not usable."""
    body = (p.get("selftext") if kind == "posts" else p.get("body")) or ""
    body = body.strip()
    if body in ("", "[removed]", "[deleted]") or not p.get("author") or BOT.search(p["author"]) or p.get("distinguished"):
        return None
    text = f"{(p.get('title') or '').strip()}\n\n{body}" if kind == "posts" else body
    return text if len(text.split()) >= C.MIN_WORDS else None


def usable(p, kind="posts"):
    return text_of(p, kind) is not None


def get(url, params, tries=8):
    url = url + "?" + urllib.parse.urlencode(params)
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "research-text-download/0.1"})
            with urllib.request.urlopen(req, timeout=90) as r:
                rem, reset = r.headers.get("X-RateLimit-Remaining"), r.headers.get("X-RateLimit-Reset")
                d = json.load(r)
                if rem is not None and int(rem) < 5:
                    time.sleep(max(1, int(reset or 5)))
                return d
        except urllib.error.HTTPError as e:
            if e.code == 400:
                return {"data": [], "error": e.read().decode()[:300]}
            time.sleep(min(60, 2 ** k))
        except Exception:
            time.sleep(min(60, 2 ** k))
    raise RuntimeError(f"failed: {url}")


def fetch(sub, kind):
    out, st_path = paths(sub, kind)
    st = json.load(open(st_path)) if os.path.exists(st_path) else {"before": None, "pages": 0, "n": 0, "n_text": 0, "done": False}
    if st["done"]:
        return sub, st
    seen = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
    with open(out, "a") as f:
        while not st["done"]:
            params = {"subreddit": sub, "limit": 100, "sort": "desc", "fields": C.FIELDS[kind]}
            if st["before"]:
                params["before"] = st["before"]
            d = get(C.API[kind], params)
            if d.get("error"):
                st["error"] = d["error"]
            rows = d.get("data") or []
            new = [p for p in rows if p["id"] not in seen]
            for p in new:
                seen.add(p["id"]); f.write(json.dumps(p) + "\n")
                st["n"] += 1; st["n_text"] += usable(p, kind)
            st["pages"] += 1
            if rows:
                oldest = min(int(p["created_utc"]) for p in rows)
                st["before"] = oldest if new else oldest - 1
            if not rows or st["n_text"] >= C.TARGET_TEXT_POSTS or st["pages"] >= C.MAX_PAGES:
                st["done"] = True
            f.flush(); json.dump(st, open(st_path, "w"))
            time.sleep(0.3)
    print(f"{kind:8s} {sub:24s} items {st['n']:7d} text {st['n_text']:6d} pages {st['pages']:5d} {st.get('error', '')}", flush=True)
    return sub, st


def main():
    os.makedirs(RAW, exist_ok=True)
    kind = sys.argv[1]; assert kind in C.KINDS
    extra = "--extra" in sys.argv; args = [a for a in sys.argv[1:] if a != "--extra"]
    n = int(args[1]) if len(args) > 1 else 4
    subs = [s for L in (C.EXTRA if extra else C.SUBREDDITS).values() for s, _ in L]
    with ThreadPoolExecutor(n) as ex:
        res = dict(ex.map(lambda s: fetch(s, kind), subs))
    json.dump(res, open(os.path.join(RAW, f"download_summary_{'extra_' if extra else ''}{kind}.json"), "w"), indent=1)
    print("DONE download", kind, sum(v["n_text"] for v in res.values()), "usable texts")


if __name__ == "__main__":
    main()
