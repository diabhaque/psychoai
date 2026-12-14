"""Download datasets from Google Drive into Datasets/ (as listed in Datasets/manifest.json).

  python scripts/get_data.py --list            what exists, where it lives, whether you already have it
  python scripts/get_data.py genetic_rg        one dataset
  python scripts/get_data.py --all             every dataset that is on Drive

Each dataset is one .tar.gz on Drive. The archive is saved in dist/, its SHA-256 checked against the manifest, and
unpacked at the repository root (archive paths start with Datasets/...).
If a download is refused (the file is shared only with named people), open the Drive link in your browser, save the
file into dist/ under the name the script prints, and run the same command again: it uses the file already there.
Standard library only.
"""
import hashlib, json, os, sys, tarfile, urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = os.path.join(REPO, "Datasets", "manifest.json")
DIST = os.path.join(REPO, "dist")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def present(d):
    p = os.path.join(REPO, d["path"])
    tracked = ("README.md", "SUBREDDITS.md", "prepare_counts.json")           # small files kept in git
    return os.path.isdir(p) and any(not f.startswith(".") and f not in tracked for f in os.listdir(p))


def safe_extract(archive, dest):
    """Unpack only regular files and folders, and only inside dest/Datasets."""
    root = os.path.realpath(os.path.join(dest, "Datasets"))
    with tarfile.open(archive, "r:gz") as t:
        for m in t.getmembers():
            target = os.path.realpath(os.path.join(dest, m.name))
            if not (m.isfile() or m.isdir()) or not (target == root or target.startswith(root + os.sep)):
                raise SystemExit(f"refusing archive member {m.name!r}")
        t.extractall(dest)


def fetch(name, d):
    if not d.get("drive_id"):
        raise SystemExit(f"{name}: not on Drive ({d.get('where', 'unknown')}). {d.get('note', '')}")
    os.makedirs(DIST, exist_ok=True)
    out = os.path.join(DIST, f"{name}.tar.gz")
    if not os.path.exists(out):
        url = f"https://drive.usercontent.google.com/download?id={d['drive_id']}&export=download&confirm=t"
        print(f"downloading {name} ({d.get('bytes', 0) / 1e6:.0f} MB) ...", flush=True)
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(out + ".part", "wb") as f:
                if "text/html" in r.headers.get("Content-Type", ""):
                    raise RuntimeError("Drive returned a web page instead of the file (no access with the link)")
                for b in iter(lambda: r.read(1 << 20), b""): f.write(b)
            os.replace(out + ".part", out)
        except Exception as e:
            if os.path.exists(out + ".part"): os.remove(out + ".part")
            raise SystemExit(f"{name}: download failed ({e}).\n  Open https://drive.google.com/file/d/{d['drive_id']}/view "
                             f"in your browser, save it as {out}, and run this command again.")
    if d.get("sha256") and sha256(out) != d["sha256"]:
        raise SystemExit(f"{name}: checksum mismatch for {out}; delete it and download again.")
    safe_extract(out, REPO)
    print(f"{name}: ready in {d['path']}")


def main(args):
    M = json.load(open(MANIFEST))["datasets"]
    if not args or "--list" in args:
        print(f"{'name':20s} {'where':13s} {'size':>9s}  have  path")
        for n, d in M.items():
            size = f"{d['bytes'] / 1e6:.1f} MB" if d.get("bytes") else "-"
            print(f"{n:20s} {d['where']:13s} {size:>9s}  {'yes ' if present(d) else 'no  '}  {d['path']}")
        return
    names = [n for n, d in M.items() if d.get("drive_id")] if "--all" in args else args
    for n in names:
        if n not in M: raise SystemExit(f"unknown dataset {n!r}; see --list")
        fetch(n, M[n])


if __name__ == "__main__":
    main(sys.argv[1:])
