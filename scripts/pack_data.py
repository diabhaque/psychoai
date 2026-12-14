"""For the person who uploads data: pack a dataset folder for Google Drive and record it in Datasets/manifest.json.

  python scripts/pack_data.py concept_vectors_v1           -> dist/concept_vectors_v1.tar.gz, size + SHA-256 in the manifest
  python scripts/pack_data.py concept_vectors_v1 --id <ID>  after uploading: record the Drive file ID
                                                            (from the share link .../file/d/<ID>/view)
Then commit Datasets/manifest.json so everyone's get_data.py can find the file. Standard library only.
"""
import json, os, sys, tarfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from get_data import DIST, MANIFEST, REPO, sha256


def main(name, drive_id=None):
    J = json.load(open(MANIFEST)); d = J["datasets"][name]
    if drive_id:
        d["drive_id"] = drive_id; d["where"] = "drive"
    else:
        src = os.path.join(REPO, d["path"]); os.makedirs(DIST, exist_ok=True)
        out = os.path.join(DIST, f"{name}.tar.gz")
        with tarfile.open(out, "w:gz") as t:
            for dp, dn, fn in os.walk(src):
                dn.sort()
                for f in sorted(fn):
                    if f.startswith(".") or f == "README.md": continue      # READMEs live in git
                    p = os.path.join(dp, f); t.add(p, arcname=os.path.relpath(p, REPO))
        d["bytes"] = os.path.getsize(out); d["sha256"] = sha256(out)
        print(f"wrote {out} ({d['bytes'] / 1e6:.1f} MB). Upload it to the project Drive folder, then run:\n"
              f"  python scripts/pack_data.py {name} --id <DRIVE_FILE_ID>")
    json.dump(J, open(MANIFEST, "w"), indent=2); open(MANIFEST, "a").write("\n")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[a.index("--id") + 1] if "--id" in a else None)
