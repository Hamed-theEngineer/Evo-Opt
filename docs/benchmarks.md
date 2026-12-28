# Benchmarks and hyperparameters: sources and provenance

This file exists so every number in `ACOParams` and every benchmark
instance used in this project can be traced back to where it came from.
Nothing here is guessed; where a value isn't explicitly stated in the
reference paper, the fallback source is named.

## Reference paper

Liu, Q., Liu, Q., Zhu, K., Zhang, J. (2026). "A multi-pheromone ant colony
optimization for large-scale traveling salesman problems." *Applied Soft
Computing*, 200, 115482. ("MPACO")

## Benchmark instances (Section 4.1-4.2, Table 1)

The paper evaluates on three benchmark families. This repo currently covers
the first:

| Family | Count used in paper | Status here |
|---|---|---|
| TSPLIB | 15 instances (lin318 ... d18512) | **5 downloaded**: lin318, pcb442, att532, rat783, pr1002 (`data/tsplib/`). Remaining 10 (u1817, pr2392, fl3795, fnl4461, rl5915, pla7397, rl11849, usa13509, d15112, d18512) not yet downloaded. |
| Tnm | 24 instances (Hougardy & Zhong, 2021) | Not yet sourced. |
| ArtTSP | 6 instances (uwaterloo.ca/tsp/data/art) | Not yet sourced. |

TSPLIB files are gitignored (not redistributed in this repo) and fetched
via `scripts/download_tsplib.py`, which pulls from
`raw.githubusercontent.com/mastqe/tsplib` (a mirror of the canonical
University of Heidelberg TSPLIB); both notebooks run it as a setup step.
Each file's
`EDGE_WEIGHT_TYPE` is parsed and respected (`tsp_io.py`) rather than assumed
to be Euclidean -- `att532` is declared `ATT` (TSPLIB pseudo-Euclidean),
not `EUC_2D`, and using the wrong formula for it would silently corrupt
every result on that instance. Known-optimal tour lengths (`KNOWN_OPTIMAL_TSPLIB`
in `tsp_io.py`) are the paper's own Table 1 values, used to compute the
paper's gap% metric: `error_rate(length) = (length - optimal) / optimal`.

## Protocol (Section 4.3-4.4)

- `max_iter = 5000` -- stated directly (Section 4.4).
- `n_trials = 30` independent runs per (instance, condition) -- stated
  directly (Section 4.4), used for mean/std reporting.
- `k1 = 16` (CL_dist size), `k2 = 16` (CL_alpha size), `m = 1` (BL_dist
  size) -- stated directly (Section 4.3).
- `n_ants = 64 * ceil(sqrt(n) / 16)` -- the paper's own formula (Eq. 13).

## Hyperparameters not explicit in MPACO itself

MPACO builds directly on FACO (Skinderowicz, "Focused Ant Colony
Optimization", arXiv:2203.02228) for its construction/local-search
machinery, and borrows its defaults. Fetched and read directly rather than
guessed:

- `rho = 0.5` -- FACO Section 5.2, the reported pheromone evaporation rate
  *when local search is used* (a separate, lower value is reported for the
  no-local-search variant, which doesn't apply here since MPACO always
  runs focused 2-opt).
- `min_new_edges = 8` -- FACO Section 5.2/5.6: a **fixed integer**, not a
  fraction of instance size `n`. (An earlier draft of this repo used
  `min_new_edges_frac = 0.15 * n`, which has no basis in either paper and
  made per-iteration cost scale incorrectly with instance size -- corrected.)
- `p_use_global_as_source = 0.01` -- FACO Section 5.3: "the probability of
  using the best-so-far solution as the source solution was 1%." (An
  earlier draft used an arbitrary 50/50 coin flip -- corrected.)

## One hyperparameter neither paper states

- `p_best = 0.05` -- the MMAS pheromone-bound parameter (Stutzle & Hoos,
  2000), used in the `tau_max`/`tau_min` recalculation. Neither MPACO nor
  FACO states a value explicitly; `0.05` is the standard literature default
  for MMAS and is used here as a defensible, clearly-labeled choice rather
  than an unexamined guess. If the published MPACO source code ever
  surfaces, this is the one value worth double-checking against it.

## What this means for comparability

With the above, every number that goes into a run is either (a) stated
directly in the reference paper, (b) stated directly in the paper MPACO is
built on (FACO), or (c) a named, literature-standard default where neither
paper specifies one. None of the five ablation conditions (`A` through `E`
in `benchmark.ABLATION_CONDITIONS`) touch any of these -- they only differ
in the alpha-refinement/fusion mechanism being tested, so the comparison
across conditions is apples-to-apples, and the comparison against the
paper's own published numbers uses the same protocol it used.
