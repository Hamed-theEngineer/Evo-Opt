# Ablation study: isolating Gap 1's and Gap 2's fixes

## Why isolated, not just "baseline vs. both fixes combined"

Testing both fixes only in combination would make the result untrustworthy:
there'd be no way to tell whether an improvement came entirely from Gap 1's
fix, entirely from Gap 2's fix, or from genuine synergy between them — and
a regression could hide one fix helping while the other hurts enough to
mask it. This is a standard ablation concern, and the fix is a small
factorial design: vary each mechanism independently, then combine.

## The five conditions

Implemented in `src/mpaco/aco.py` as five convenience constructors, all
sharing the same candidate-list/local-search infrastructure so only the
pheromone logic differs:

| # | Constructor | Alpha source | Selection rule | Answers |
|---|---|---|---|---|
| A | `BaselineACO` | none | classic ACO | floor: single-pheromone ACO alone |
| B | `MPACOOriginal` | frozen LKH-style alpha | either/or gate | the paper's own method, as published |
| C | `MPACOGap1Only` | **Q-refined** alpha | either/or gate (unchanged) | does Gap-1's fix help, in isolation? |
| D | `MPACOGap2Only` | frozen alpha (unchanged) | **soft multiplicative fusion** | does Gap-2's fix help, in isolation? |
| E | `MPACOBothFixes` | Q-refined alpha | soft multiplicative fusion | do they compound, cancel, or is one redundant? |

A and B already existed from the baseline reproduction. C and D are
genuine one-variable-at-a-time changes — each touches *only* its own gap's
mechanism, leaving the other exactly as in the original paper. E combines
both. Comparing C and D against B attributes any improvement to a specific
fix; comparing E against C and D shows whether combining is better than
either alone, worse (interference), or roughly additive.

Run it with `mpaco.benchmark.run_ablation_study(instance, n_trials, max_iter)`.

## How each fix actually works

**Gap 1 fix — Q-learning refinement of the alpha-list** (`use_q_refine=True`):
a per-edge Q-table (same shape as the alpha matrix) starts at zero and is
updated after every iteration via an exponential moving average toward
`1/tour_length` for edges in the deposited tour — the same kind of signal
the dynamic pheromone uses, but kept in a separate table used only to
*re-rank* the alpha-candidate list (`CL_alpha`), not to influence the
ACO probability formula directly. Every `q_refine_every` iterations,
`CL_alpha` is rebuilt by sorting `alpha - q_scale * Q` instead of raw
alpha. Both alpha and Q are row-normalized to `[0, 1]` first
(`_row_normalize` in `aco.py`) — without this, the Q-table's
`1/tour_length`-scale correction would be numerically invisible next to
alpha-values living on the edge-distance scale, which varies hugely
across instances.

**Gap 2 fix — soft multiplicative fusion** (`use_soft_fusion=True`):
replaces the either/or gate with one continuous roulette-wheel score over
the *union* of `CL_dist` and `CL_alpha`:

```latex
\text{score}(u, v) = \tau_{uv}^{\alpha}\, \eta_{uv}^{\beta}\, \tilde{H}_{uv}^{\gamma}, \qquad \tilde{H}_{uv} = e^{-\text{effective\_alpha}_{uv}}
```

`effective_alpha` is the same row-normalized (and, when Gap 1 is also
enabled, Q-corrected) alpha used by the Gap-1 fix — so when both fixes run
together (condition E), Gap 1's correction actually feeds into Gap 2's
fusion score, not just into which edges are eligible candidates. This
was a real bug caught during testing: an earlier version scored fusion
using the raw, un-refined alpha even when Q-refinement was switched on,
which made conditions D and E produce identical results — i.e. Gap 1's
fix was invisible whenever Gap 2's fix was active. Fixed by routing both
through the same `effective_alpha` matrix.

## Two tiers of results: class demo vs. publication-track evidence

**`notebooks/mpaco_kaggle.ipynb` (class demo, ~3 minutes on CPU)** runs
5 conditions x 3 seeds x 50 iterations on small synthetic instances (60
and 150 cities). This is fast enough to live-demo and present in class,
but it is explicitly *not* comparable to the paper and *not* evidence for
a publication claim — different instances (synthetic, not TSPLIB),
different iteration count (50, not the paper's 5000), and far fewer
seeds (3, not 30). The numbers below are from that demo, kept here only
as a record of what the demo currently shows, not as a scientific result:

```
60 cities (50 iters, 3 seeds):
A: BaselineACO              5945.2  (std 0.0)
B: MPACOOriginal             5962.7  (std 10.6)
C: Gap1-only (Q-refine)      5991.8  (std 57.1)
D: Gap2-only (soft fusion)   5945.2  (std 0.0)
E: Both fixes                5945.2  (std 0.0)

150 cities, clustered (50 iters, 3 seeds):
A: BaselineACO               4852.4  (std 9.6)
B: MPACOOriginal             4937.3  (std 9.6)
C: Gap1-only (Q-refine)      4982.5  (std 66.4)
D: Gap2-only (soft fusion)   4857.7  (std 14.3)
E: Both fixes                4890.9  (std 4.3)
```

One pattern showed up at this tiny scale and is worth re-checking once
real results land: **Gap-1 alone (C) was the noisiest condition by a wide
margin**, while **Gap-2 alone (D) was the most stable**. Plausible
explanation: the Q-table's `1/length`-based update is noisy early on (few
tours deposited per edge), and an unlucky `CL_alpha` re-ranking can commit
an ant to a worse path — i.e. Gap 1's fix may need a slower `q_lr` or
less-frequent `q_refine_every`. This is a hypothesis to check against the
real run below, not a conclusion to repeat in class as if it were one.

**`notebooks/mpaco_full_protocol.ipynb` (publication-track, checkpointed
across Kaggle sessions)** runs the actual paper protocol — 5 conditions x
30 seeds x 5000 iterations, on the real TSPLIB instances `lin318`,
`pcb442`, `att532`, `rat783`, `pr1002` — with every hyperparameter sourced
from the paper or FACO (`docs/benchmarks.md`). This is the evidence that
would actually go in front of a professor or a reviewer. It is also
~40-85 CPU-hours total, which is why it's checkpointed rather than a
single notebook run — see that notebook's own first cell for the
multi-session workflow.

**This section is not yet filled in with real numbers** because that run
hasn't completed yet (status as of the correction pass that added
checkpointing: 0/5 instances started). Once `mpaco_full_protocol.ipynb`
reports all instances complete, replace this paragraph with:
- The same summary table as above, but for all 5 real instances.
- A comparison of row A/B against the paper's own Table 1-2 numbers, as a
  sanity check that this is a faithful reproduction before trusting any
  C/D/E conclusion.
- A Welch's t-test per condition pair (the paper's own significance test,
  Section 4.4), not just means +/- std.
