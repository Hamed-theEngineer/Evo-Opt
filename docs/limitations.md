# Known simplifications vs. the original paper

This is a from-scratch educational reproduction, not a drop-in replacement
for the paper's own (presumably C/C++, LKH-integrated) implementation.
Honest list of where it diverges:

0. **This list describes `src/mpaco/alpha.py`'s approximation and scale,
   not the benchmarks or hyperparameters.** As of the correction pass
   below, benchmark instances, distance formulas and every `ACOParams`
   default are sourced directly from the paper or FACO (see
   `docs/benchmarks.md` for exact provenance) — nothing in that part is a
   simplification anymore. The remaining items here are the parts that
   genuinely still diverge from the paper's own (likely LKH-integrated,
   C/C++) implementation.

1. **Alpha-values are approximated, not Held-Karp-optimized.**
   Real LKH computes alpha-values from a minimum 1-tree whose node penalties
   (pi-values) have been iteratively tuned via subgradient optimization,
   tightening the 1-tree bound close to the true TSP lower bound before
   alpha is read off it. This repo computes a **single-pass, un-penalized**
   minimum 1-tree and reads alpha directly off it (`src/mpaco/alpha.py`).
   The qualitative signal survives (edges near-certain to be optimal still
   get alpha close to 0), but the bound is looser, especially on irregular
   instances — which may partly explain why our MPACO doesn't yet show the
   large win margin the paper reports on its ArtTSP-scale instances.

2. **Scale.** The paper's benchmark set spans 15 TSPLIB instances
   (318 to 18,512 cities), 24 Tnm instances, and 6 ArtTSP instances
   (100,000+ cities). This repo currently runs the 5 smallest TSPLIB
   instances (lin318 through pr1002, 318-1,002 cities) under the full
   paper-matching protocol (`notebooks/mpaco_full_protocol.ipynb`,
   checkpointed across Kaggle sessions since even this scale is
   ~40-85 CPU-hours total — see `docs/benchmarks.md`). The remaining 10
   larger TSPLIB instances, the Tnm set, and ArtTSP are not yet
   downloaded or run; at ArtTSP's 100,000+-city scale the current runtime
   (which scales with n in the ant-construction and local-search steps,
   and with n^2 log n in the one-off alpha-value precomputation) would
   need the MST-backend optimization below before a checkpointed run
   becomes practical. The algorithm itself (candidate-list-restricted
   construction, focused 2-opt, partial reconstruction) is designed to
   scale; going larger is mainly a matter of a faster MST backend
   (`networkx`'s complete-graph MST is O(n^2 log n) — a k-d-tree-restricted
   MST would be the first optimization for n > ~5,000).

3. **ArtTSP instances are not redistributable here.** The paper's
   large-scale "ArtTSP" benchmark is derived from artwork (Mona Lisa, Van
   Gogh, etc.) via a specific point-sampling method (Cook, TSP art
   instances). We approximate the *qualitative* regime (large, irregular,
   non-uniform point density) with synthetic clustered instances
   (`random_euclidean_instance(..., clustered=True)`). For a closer match,
   download the real instances from
   https://www.math.uwaterloo.ca/tsp/data/art/ and load them with a small
   adapter (they're plain coordinate lists).

4. **No comparison against LKH-3 or GA-EAX.** Both are highly optimized,
   separately-engineered solvers; reproducing them is out of scope. The
   comparison here is MPACO vs. BaselineACO (classic single-pheromone
   MMAS) on identical infrastructure, which isolates exactly the effect
   the paper attributes to the alpha-pheromone — arguably the most useful
   comparison for understanding *why* MPACO works, even without LKH/GA-EAX
   as a ceiling reference.

5. **`p_switch` and ant parallelism.** The paper sets the alpha/distance
   candidate-list switch probability to 1 (always prefer alpha first when
   available) — same here. "Ants in parallel" is implemented as a plain
   Python loop for clarity; each ant's construction is independent, so it
   vectorizes or multiprocesses cleanly if runtime becomes a bottleneck.
