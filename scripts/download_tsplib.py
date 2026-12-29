"""Downloads the TSPLIB instances this project uses -- via public URLs only,
never a manually-uploaded file.

Source priority, tried in order for each instance:
  1. The **official** TSPLIB95 archive (Heidelberg University,
     comopt.ifi.uni-heidelberg.de) -- the authoritative source the paper
     itself cites. Files there are gzip-compressed (`<name>.tsp.gz`).
  2. A public GitHub mirror (raw.githubusercontent.com/mastqe/tsplib) --
     used only as a fallback when the official host is unreachable (e.g.
     a sandboxed dev environment whose network allowlist doesn't include
     it; Kaggle itself, with internet access enabled, should reach the
     official host directly and won't need this fallback).

`.tsp` files are gitignored (see data/tsplib/.gitkeep) rather than
committed, so every environment that needs them -- a fresh clone, a Kaggle
session -- runs this once first. Kept as a tiny standalone script (stdlib
only, no project dependencies) so it also works as the very first cell of
a Kaggle notebook, before `src/mpaco` is even on the path.

Usage:
    python scripts/download_tsplib.py                 # the 5 instances currently used
    python scripts/download_tsplib.py lin318 pr1002    # just these
"""
import gzip
import os
import sys
import urllib.request

# The paper's 15 TSPLIB instances (Table 1). Only the first 5 are actually
# used by notebooks/mpaco_full_protocol.ipynb today -- see docs/benchmarks.md
# for which of the remaining 10 are still needed.
ALL_PAPER_INSTANCES = [
    "lin318", "pcb442", "att532", "rat783", "pr1002",
    "u1817", "pr2392", "fl3795", "fnl4461", "rl5915",
    "pla7397", "rl11849", "usa13509", "d15112", "d18512",
]
CURRENTLY_USED = ["lin318", "pcb442", "att532", "rat783", "pr1002"]

OFFICIAL_URL = "http://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/{name}.tsp.gz"
MIRROR_URL = "https://raw.githubusercontent.com/mastqe/tsplib/master/{name}.tsp"
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "tsplib")


def _fetch_official(name: str, out_path: str) -> bool:
    url = OFFICIAL_URL.format(name=name)
    gz_path = out_path + ".gz"
    try:
        urllib.request.urlretrieve(url, gz_path)
        with gzip.open(gz_path, "rb") as f_in, open(out_path, "wb") as f_out:
            f_out.write(f_in.read())
        os.remove(gz_path)
        return True
    except Exception as e:
        print(f"    official source failed ({e}), falling back to mirror...")
        for p in (gz_path, out_path):
            if os.path.exists(p):
                os.remove(p)
        return False


def _fetch_mirror(name: str, out_path: str) -> bool:
    url = MIRROR_URL.format(name=name)
    try:
        urllib.request.urlretrieve(url, out_path)
        return True
    except Exception as e:
        print(f"    mirror also failed ({e})")
        if os.path.exists(out_path):
            os.remove(out_path)
        return False


def download(name: str) -> bool:
    out_path = os.path.join(OUT_DIR, f"{name}.tsp")
    if os.path.exists(out_path):
        print(f"  {name}: already present, skipping")
        return True
    ok = _fetch_official(name, out_path)
    source = "official TSPLIB95 archive"
    if not ok:
        ok = _fetch_mirror(name, out_path)
        source = "GitHub mirror (fallback)"
    if ok:
        size = os.path.getsize(out_path)
        print(f"  {name}: downloaded via {source} ({size} bytes)")
        return True
    print(f"  {name}: FAILED -- both official source and mirror unreachable")
    return False


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    names = sys.argv[1:] if len(sys.argv) > 1 else CURRENTLY_USED
    unknown = [n for n in names if n not in ALL_PAPER_INSTANCES]
    if unknown:
        print(f"Not in the paper's instance list, downloading anyway (may not exist on either source): {unknown}")
    print(f"Downloading {len(names)} instance(s) to {os.path.abspath(OUT_DIR)}/")
    results = [download(n) for n in names]
    n_ok = sum(results)
    print(f"\n{n_ok}/{len(names)} succeeded.")
    sys.exit(0 if n_ok == len(names) else 1)
