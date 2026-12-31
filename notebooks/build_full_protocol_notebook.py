"""Generates notebooks/mpaco_full_protocol.ipynb -- the real, paper-matching,
checkpointed/resumable experiment (as opposed to mpaco_kaggle.ipynb, the fast
small-scale demo notebook used for the class presentation).

Run this script once locally; the .ipynb itself is what gets uploaded to
Kaggle and re-run every session until the protocol is fully complete."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

cells.append(nbf.v4.new_markdown_cell(
"""# MPACO — full paper-matching protocol (checkpointed, multi-session)

This is the **publication-track** experiment, not the class demo
(`mpaco_kaggle.ipynb` is the fast version for that). Every setting here
matches the reference paper and its own basis (FACO) exactly — see
`docs/benchmarks.md` for the source of every number:

- Real TSPLIB instances (`lin318`, `pcb442`, `att532`, `rat783`, `pr1002`),
  not synthetic random ones, with correct per-instance distance formulas
  (`att532` is `ATT`, not Euclidean) and the paper's own known-optimal
  tour lengths for gap% reporting.
- `max_iter = 5000`, `n_trials = 30` independent runs per condition,
  `k1 = k2 = 16`, `m = 1`, the paper's `n_ants` formula — all stated
  directly in the paper or in FACO, none guessed.
- The same 5-condition ablation design as the class demo (A..E).

**Why this notebook looks different from a normal one:** measured
end-to-end, this protocol is roughly 40-85 CPU-hours across all 5
instances even with process-pool parallelism across Kaggle's CPU cores —
far past a single free-tier Kaggle session's ~9-12 hour cap. So this
notebook is built to be **re-run every session until it reports fully
done**, picking up exactly where the previous session stopped. Nothing
about the experiment itself (seeds, hyperparameters, instances) changes
between sessions — only how the ~60-hour compute is spread across however
many sessions it takes.

## Getting the code onto Kaggle -- two ways, auto-detected below

This repo isn't pushed to a real GitHub remote yet (the notebook below no
longer assumes it is -- that line caused a hard failure in an earlier
version of this notebook, since `git clone` against a placeholder URL
fails, which then cascades into every later cell). Until the GitHub push
happens, use a **Kaggle Dataset** instead -- it needs no GitHub account
action at all:

1. On Kaggle: *Datasets* -> *New Dataset* -> upload `mpaco-lab.zip` (the
   file you already have) -> create it (can be private).
2. In this notebook: *Add Data* -> *Your Datasets* -> pick the dataset you
   just created.
3. Run all cells. The setup cell below scans `/kaggle/input/*/` for a
   folder containing `src/mpaco`, unzips/copies it into
   `/kaggle/working/mpaco-lab`, and uses that -- no cloning needed.

Once the repo *is* pushed to GitHub, set `REPO_URL` below to the real
URL; the setup cell tries the Kaggle Dataset first and only falls back to
`git clone` if no such dataset is attached, so either path keeps working.

## How to actually run this across multiple Kaggle sessions

Kaggle wipes `/kaggle/working/` between interactive sessions, but a
notebook's own prior **output** (from "Save Version" -> "Save & Run All")
can be reattached as an input to the next run. So each session:

1. If this is **not** the first session: click *Add Data* -> *Notebook
   Output Files* -> this same notebook -> pick the most recent version.
   That mounts the previous session's `checkpoints/` folder under
   `/kaggle/input/<this-notebook-slug>/checkpoints/`.
2. Run all cells. The setup cell below auto-detects and copies that
   mounted folder into `/kaggle/working/checkpoints/` before resuming, so
   you don't need to do anything else manually.
3. Set `SESSION_TIME_BUDGET_HOURS` below to something comfortably under
   Kaggle's session cap (default 8h). The run stops cleanly at that mark,
   checkpoints everything completed so far, and the notebook finishes
   normally (so it can be committed).
4. Click *Save Version* -> *Save & Run All* so this session's
   `checkpoints/` folder becomes the next session's input.
5. Repeat until the final cell reports **all instances complete**.
"""))

cells.append(nbf.v4.new_markdown_cell("## 1. Setup"))
cells.append(nbf.v4.new_code_cell(
"""import glob, os, shutil, sys, subprocess, zipfile

REPO_URL = "https://github.com/Hamed-theEngineer/evo-opt.git"
REPO_DIR = "/kaggle/working/mpaco-lab"
CKPT_DIR = "/kaggle/working/checkpoints"


def _find_code_in_inputs():
    \"\"\"Look for this project's code already attached as a Kaggle input --
    either an unzipped 'src/mpaco' folder, or a .zip containing one.\"\"\"
    for marker in glob.glob("/kaggle/input/**/src/mpaco", recursive=True):
        # marker = .../<something>/src/mpaco -> the repo root is two levels up
        return os.path.dirname(os.path.dirname(marker))
    for zpath in glob.glob("/kaggle/input/**/*.zip", recursive=True):
        try:
            with zipfile.ZipFile(zpath) as zf:
                names = zf.namelist()
                root_dirs = {n.split("/")[0] for n in names if "/" in n}
                for root in root_dirs:
                    if any(n.startswith(f"{root}/src/mpaco/") for n in names):
                        zf.extractall("/kaggle/working/_extracted")
                        return os.path.join("/kaggle/working/_extracted", root)
        except zipfile.BadZipFile:
            continue
    return None


def _clone_url():
    \"\"\"Public repo: REPO_URL as-is. Private repo: embed a token from Kaggle
    Secrets (Add-ons > Secrets > name it GITHUB_TOKEN) -- no code change
    needed beyond adding the secret.\"\"\"
    try:
        from kaggle_secrets import UserSecretsClient
        token = UserSecretsClient().get_secret("GITHUB_TOKEN")
        if token and REPO_URL.startswith("https://"):
            return REPO_URL.replace("https://", f"https://{token}@", 1)
    except Exception:
        pass  # no secret set, or not running on Kaggle -- fall back to plain URL
    return REPO_URL


if not os.path.exists(REPO_DIR):
    found = _find_code_in_inputs()
    if found:
        shutil.copytree(found, REPO_DIR)
        print(f"Using project code from Kaggle input dataset: {found}")
    else:
        print("No Kaggle Dataset with the project code found -- trying git clone...")
        subprocess.run(["git", "clone", "--depth", "1", _clone_url(), REPO_DIR], check=False)

src_path = os.path.join(REPO_DIR, "src")
if not os.path.isdir(src_path):
    raise RuntimeError(
        "Could not find the project code. Either (a) upload mpaco-lab.zip as a "
        "Kaggle Dataset and attach it via 'Add Data', or (b) set REPO_URL above "
        "to the real pushed GitHub repo. See the markdown cell above for details."
    )
if src_path not in sys.path:
    sys.path.insert(0, src_path)

!pip install -q numpy scipy networkx pandas matplotlib threadpoolctl

# TSPLIB .tsp files are gitignored in the repo (licensing). download_tsplib.py
# tries the official TSPLIB95 archive first, falling back to a GitHub mirror
# only if that host is unreachable -- never a manual upload.
subprocess.run([sys.executable, os.path.join(REPO_DIR, "scripts", "download_tsplib.py")], check=False)

# Auto-resume, tried in order:
#   1. A previous session's checkpoints mounted as a Kaggle input dataset
#      (see markdown above -- "Add Data > Notebook Output Files"). Freshest
#      when it's available, since it's this exact notebook's own last output.
#   2. A checkpoints folder committed into the GitHub repo itself (manual
#      pull/push workflow: download it from a finished session's
#      /kaggle/working/, `git add`/commit/push it from your own machine, and
#      the next session's `git clone` above brings it back automatically --
#      no "Add Data" step needed). Checked at results/checkpoints (matches
#      the layout already pushed to the repo) and, for safety, also at a
#      bare checkpoints/ in case that layout changes later.
#   3. Neither found -- start fresh.
if not os.path.isdir(CKPT_DIR):
    input_candidates = glob.glob("/kaggle/input/*/checkpoints")
    repo_ckpt_candidates = [
        os.path.join(REPO_DIR, "results", "checkpoints"),
        os.path.join(REPO_DIR, "checkpoints"),
    ]
    repo_ckpt = next((p for p in repo_ckpt_candidates if os.path.isdir(p)), None)
    if input_candidates:
        shutil.copytree(input_candidates[0], CKPT_DIR)
        print(f"Resumed from previous session's checkpoint (Add Data): {input_candidates[0]}")
    elif repo_ckpt:
        shutil.copytree(repo_ckpt, CKPT_DIR)
        print(f"Resumed from checkpoints committed in the repo: {repo_ckpt}")
    else:
        os.makedirs(CKPT_DIR, exist_ok=True)
        print("No previous checkpoint found -- starting fresh.")
else:
    print("Checkpoint directory already present in this session.")
"""))

cells.append(nbf.v4.new_code_cell(
"""from mpaco.tsp_io import load_tsplib
from mpaco.checkpoint import run_full_protocol, instance_progress, load_checkpointed_results
from mpaco.benchmark import summarize, plot_ablation_bars, plot_convergence

INSTANCE_NAMES = ["lin318", "pcb442", "att532", "rat783", "pr1002"]
instances = [load_tsplib(f"{REPO_DIR}/data/tsplib/{n}.tsp") for n in INSTANCE_NAMES]

for inst in instances:
    print(inst.name, inst.n, "cities, edge_weight_type =", inst.edge_weight_type)
"""))

cells.append(nbf.v4.new_markdown_cell(
"""## 2. Run (or resume) this session's share of the protocol

`N_TRIALS=30` and `MAX_ITER=5000` are the paper's own values -- do not
lower these to make a single session finish faster; that's exactly the
"smoke test" shortcut this notebook exists to avoid. The only knob meant
to be tuned per-session is the time budget.
"""))
cells.append(nbf.v4.new_code_cell(
"""N_TRIALS = 30
MAX_ITER = 5000
SESSION_TIME_BUDGET_HOURS = 8  # comfortably under Kaggle's free-tier session cap
N_WORKERS = -1  # use all available CPU cores

results = run_full_protocol(
    instances,
    checkpoint_dir=CKPT_DIR,
    n_trials=N_TRIALS,
    max_iter=MAX_ITER,
    n_workers=N_WORKERS,
    time_budget_s=SESSION_TIME_BUDGET_HOURS * 3600,
    progress=True,
)

all_done = all(r.done for r in results)
print()
print("ALL INSTANCES COMPLETE" if all_done else "Not finished yet -- commit this version and resume next session.")
"""))

cells.append(nbf.v4.new_markdown_cell(
"""## 3. Results so far (partial results are fine to look at any session)

This reads whatever has been checkpointed so far -- it works identically
whether the protocol is 10% done or 100% done, so you can sanity-check
progress every session without waiting for full completion.
"""))
cells.append(nbf.v4.new_code_cell(
"""combined = load_checkpointed_results(CKPT_DIR, INSTANCE_NAMES)
if len(combined):
    summary = summarize(combined)
    print(summary.to_string(index=False))
else:
    print("No completed runs yet.")
"""))

cells.append(nbf.v4.new_code_cell(
"""from IPython.display import Image, display

histories_by_instance = combined.attrs.get("histories_by_instance", {}) if len(combined) else {}
for inst in instances:
    inst_summary = summary[summary["instance"] == inst.name] if len(combined) else None
    if inst_summary is None or not len(inst_summary):
        continue
    plot_ablation_bars(
        inst_summary, f"Ablation study -- {inst.name} (partial or final)",
        f"/kaggle/working/ablation_{inst.name}.png",
    )
    display(Image(f"/kaggle/working/ablation_{inst.name}.png"))
    hist = histories_by_instance.get(inst.name, {})
    if hist:
        plot_convergence(hist, f"Convergence -- {inst.name}", f"/kaggle/working/convergence_{inst.name}.png")
        display(Image(f"/kaggle/working/convergence_{inst.name}.png"))
"""))

cells.append(nbf.v4.new_markdown_cell(
"""## 3b. Manual pull/push: taking checkpoints off Kaggle to commit yourself

Use this instead of "Add Data > Notebook Output Files" if that option isn't
available to you right now. Nothing here pushes anything automatically --
you do the git add/commit/push yourself, on your own machine, whenever
you choose.

1. In the Kaggle file browser (right-hand panel), open
   `/kaggle/working/checkpoints/` and download it: select the folder's
   files (or the whole `checkpoints` folder if Kaggle offers a folder
   download) and save them locally.
2. On your own machine, place that folder's contents at
   `results/checkpoints/` in your `evo-opt` repo (matching what's already
   pushed there), replacing whatever was there before.
3. `git add results/checkpoints/ && git commit -m "checkpoint: <instance/progress>" && git push`
   -- from your machine, when you've checked it.
4. Next Kaggle session: the setup cell's `git clone` above pulls your repo
   fresh, finds `results/checkpoints/` already inside it, and resumes from
   there automatically (step 2 of the auto-resume logic in section 1) --
   no "Add Data" needed.
"""))

cells.append(nbf.v4.new_markdown_cell(
"""## 4. When every instance reports complete

- `combined` holds all 30 runs x 5 conditions x 5 instances -- the same
  shape of data the paper reports in its Table 1-2, directly comparable
  because every parameter matches.
- Compare each instance's row A/B (baseline vs. published MPACO) against
  the paper's own reported numbers first, as a sanity check that this
  reproduction is faithful, before trusting the C/D/E novelty comparisons.
- `docs/ablation_study.md` should be rewritten from this real data once
  complete (it currently still describes the small-scale smoke test used
  before this notebook existed) -- that's the next step, not done yet.
"""))

nb["cells"] = cells
with open("mpaco_full_protocol.ipynb", "w") as f:
    nbf.write(nb, f)
print("wrote mpaco_full_protocol.ipynb")
