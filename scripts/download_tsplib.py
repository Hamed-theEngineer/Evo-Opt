"""Downloads the TSPLIB instances this project uses.

`.tsp` files are gitignored (see data/tsplib/.gitkeep) rather than
committed, so every environment that needs them -- a fresh clone, a Kaggle
session -- runs this once first. Kept as a tiny standalone script (stdlib
only) so it also works as the very first cell of a Kaggle notebook before
any project dependencies are installed.

Usage:
    python scripts/download_tsplib.py                 # the 5 instances currently used
    python scripts/download_tsplib.py lin318 pr1002    # just these
"""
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

MIRROR = "https://raw.githubusercontent.com/mastqe/tsplib/master/{name}.tsp"
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "tsplib")


def download(name: str) -> bool:
    url = MIRROR.format(name=name)
    out_path = os.path.join(OUT_DIR, f"{name}.tsp")
    if os.path.exists(out_path):
        print(f"  {name}: already present, skipping")
        return True
    try:
        urllib.request.urlretrieve(url, out_path)
        size = os.path.getsize(out_path)
        print(f"  {name}: downloaded ({size} bytes)")
        return True
    except Exception as e:
        print(f"  {name}: FAILED -- {e}")
        if os.path.exists(out_path):
            os.remove(out_path)  # don't leave a partial/empty file behind
        return False


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    names = sys.argv[1:] if len(sys.argv) > 1 else CURRENTLY_USED
    unknown = [n for n in names if n not in ALL_PAPER_INSTANCES]
    if unknown:
        print(f"Not in the paper's instance list, downloading anyway (may not exist on the mirror): {unknown}")
    print(f"Downloading {len(names)} instance(s) to {os.path.abspath(OUT_DIR)}/")
    results = [download(n) for n in names]
    n_ok = sum(results)
    print(f"\n{n_ok}/{len(names)} succeeded.")
    sys.exit(0 if n_ok == len(names) else 1)
