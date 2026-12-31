# MPACO — baseline reproduction + enhancement ablation study

Educational, from-scratch Python reproduction of:

> Liu, Q., Liu, Q., Zhu, K., Zhang, J. (2026). *A multi-pheromone ant colony
> optimization for large-scale traveling salesman problems.*
> Applied Soft Computing, 200, 115482.

Built for a university optimization course: reproduce the paper's method
(MPACO), then implement and isolate two enhancements that directly answer
the two gaps the paper's own conclusion names — toward a possible journal
submission.

## Repo layout

```
.
├── src/mpaco/              # the package: parallel structure to the Kaggle notebook
│   ├── tsp_io.py            # TSPLIB loader + synthetic instance generator
│   ├── alpha.py              # alpha-value (static pheromone) computation — Section 3.3.1
│   ├── candidate_lists.py    # CL_dist, CL_alpha, BL_dist — Section 3.3.2
│   ├── local_search.py       # focused 2-opt — Section 3.3.6
│   ├── aco.py                 # MPACO + 5 ablation conditions (Algorithms 1-2 + both fixes)
│   ├── benchmark.py           # trial runner, summary tables, dark-themed plots (incl. ablation bars)
│   └── checkpoint.py           # resumable/checkpointed runner for the full paper-scale protocol
├── notebooks/
│   ├── build_notebook.py             # generates mpaco_kaggle.ipynb (class demo, ~3 min, synthetic data)
│   ├── mpaco_kaggle.ipynb            # fast demo notebook — NOT publication evidence, see below
│   ├── build_full_protocol_notebook.py  # generates mpaco_full_protocol.ipynb
│   └── mpaco_full_protocol.ipynb     # the real, paper-matching, multi-session Kaggle run
├── tests/                      # pytest unit tests (alpha, ACO sanity, all 5 ablation conditions, checkpointing)
├── data/tsplib/                 # real TSPLIB instances used by the paper (lin318, pcb442, att532, rat783, pr1002)
├── docs/
│   ├── benchmarks.md             # exact provenance of every benchmark instance and hyperparameter default
│   ├── limitations.md           # honest list of where this baseline simplifies the paper
│   ├── novelty_candidates.md    # researched enhancement ideas, ranked; #3-#5 deliberately shelved
│   └── ablation_study.md        # the 5-condition design, how each fix works, demo vs. real-run results
└── .github/workflows/ci.yml      # runs the test suite on push/PR
```

## Quickstart (local)

macOS/Linux:
```bash
bash scripts/setup_venv.sh   # creates .venv/ and installs requirements.txt into it
source .venv/bin/activate
```

Windows:
```bat
scripts\setup_venv.bat
.venv\Scripts\activate
```
(PowerShell: `.venv\Scripts\Activate.ps1` instead -- if it refuses to run the
script the first time, run once, not as admin: `Set-ExecutionPolicy -Scope
CurrentUser RemoteSigned`)

```bash
python -m pytest tests/ -q
PYTHONPATH=src python -c "
from mpaco import random_euclidean_instance
from mpaco.benchmark import run_ablation_study, summarize
inst = random_euclidean_instance(100, seed=1, clustered=True)
df = run_ablation_study(inst, n_trials=3, max_iter=50)
print(summarize(df))
"
```

## Quickstart (Kaggle) — two different notebooks, two different jobs

**`mpaco_kaggle.ipynb`** — the fast class-demo notebook. Synthetic
instances, 3 seeds, 50 iterations, ~3 minutes total on a single free-tier
CPU core. Good for presenting the method and the ablation idea in class.
**Not comparable to the paper and not publication evidence** — see
`docs/ablation_study.md` for why.

**`mpaco_full_protocol.ipynb`** — the real experiment: the paper's exact
protocol (30 seeds x 5000 iterations x 5 conditions) on the paper's own
real TSPLIB instances. Measured at ~40-85 CPU-hours total even with
process-pool parallelism across Kaggle's CPU cores — far past a single
free session's ~9-12h cap — so it's built to be **re-run every session
until it reports fully done**, checkpointing every completed run to disk
so nothing is redone. See the notebook's own first cell for the
multi-session workflow (reattaching the previous session's output as the
next session's input). `docs/benchmarks.md` documents exactly where every
instance and hyperparameter value in this run comes from.

## The two gaps, and the two fixes

From the paper's own conclusion: the static (alpha) pheromone is
"unrefined" (just borrowed from LKH, never customized for what an ant
colony needs), and the static/dynamic synergy is "basic" (a strict
either/or gate, never a blend). Two isolated, independently switchable
fixes address each:

- **Gap 1 fix — Q-learning refinement of the alpha-list** (`use_q_refine`):
  a small per-edge Q-table, updated from the colony's own tour outcomes,
  re-ranks the alpha-candidate list over time instead of leaving it frozen.
- **Gap 2 fix — soft multiplicative fusion** (`use_soft_fusion`): replaces
  the either/or gate with one continuous score blending the dynamic
  pheromone, the distance heuristic, and the alpha-based desirability.

Both are tested **in isolation before being combined** — five conditions
(`BaselineACO`, `MPACOOriginal`, `MPACOGap1Only`, `MPACOGap2Only`,
`MPACOBothFixes`), so any improvement can be attributed to a specific
mechanism rather than asserted from a single combined run. Full rationale
and implementation details are in `docs/ablation_study.md`; that file also
tracks which results are from the fast demo (small-scale, not comparable
to the paper) versus the real checkpointed run (paper-scale, not yet
complete as of this writing).

## What's already here vs. what's next

- **Done:** a working, tested MPACO reproduction; a BaselineACO for a fair
  comparison; both enhancement fixes, implemented in isolation and
  combined, with a 5-condition ablation harness and class-presentation
  plots (bar chart with error bars, convergence overlay); real TSPLIB
  benchmark instances with correct per-instance distance formulas; every
  `ACOParams` default sourced from the paper or FACO with provenance
  documented (`docs/benchmarks.md`); a checkpointed/resumable runner
  (`src/mpaco/checkpoint.py`) so the paper's full 30-run x 5000-iteration
  protocol can be spread across as many Kaggle sessions as it takes,
  with process-pool parallelism across CPU cores and no change to the
  actual computation.
- **Honest caveats:** see `docs/limitations.md` (the alpha-value here is a
  single-pass approximation, not LKH's fully penalty-optimized version;
  only the 5 smallest of the paper's 15 TSPLIB instances are in yet, none
  of the Tnm or ArtTSP sets).
- **Shelved for later:** `docs/novelty_candidates.md` keeps the
  higher-effort candidates (GNN-learned heuristic, KL-divergence fusion,
  GFlowNet reformulation) on record for if there's time left.
- **Next:** actually run `mpaco_full_protocol.ipynb` to completion across
  however many Kaggle sessions it takes, rewrite `docs/ablation_study.md`'s
  real-results section from that output, then push this to an actual
  GitHub repo (the notebooks currently point at a placeholder URL in
  `ProHamedM/mpaco-lab` — update once the real repo exists).
