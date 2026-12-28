# Novelty candidates (for discussion — nothing here is implemented yet)

The paper's own conclusion names two explicit weaknesses:

- **Gap 1 — unrefined static pheromone:** MPACO just reuses LKH's alpha-values
  as-is; no extraction method customized to what an ACO colony needs.
- **Gap 2 — basic static/dynamic synergy:** the two pheromones never really
  blend — it's a strict either/or (alpha-list intersection, or pure dynamic
  fallback). No learned trust between the two signals.

Researched candidates, ranked by (addresses a gap well) x (feasible solo, in
weeks) x (novel enough to be publishable, not just an engineering tweak):

1. **Tabular Q-learning refinement of the alpha-list (targets Gap 1)** —
   keep the alpha-value as an *initializer*, but let a small per-edge
   Q-table adapt during the search (Sarsa/Q-learning), similar in spirit to
   "Reinforced LKH" (arXiv:2207.03876). No neural net needed — reuses the
   alpha machinery already built. **Difficulty: medium.** Directly answers
   the paper's own gap 1 without an LKH or heavy-ML dependency.

2. **Soft multiplicative fusion instead of either/or (targets Gap 2)** —
   replace the strict alpha-first/dynamic-fallback switch with a single
   continuous rule, `τ^α · η^β · H̃^γ`, where H̃ is a normalized
   alpha-based term with its own exponent γ (annealed or learned over
   iterations), in the style of HeatACO (arXiv:2601.19041). **Difficulty:
   low** — essentially a one-line change to the existing selection formula.
   Good as a fast, cheap ablation paired with #1.

3. **GNN-learned heuristic as a second opinion alongside alpha (targets Gap 1)** —
   following DeepACO (arXiv:2309.14032) or NeuFACO (arXiv:2509.16938, the
   same FACO/AFACO lineage MPACO descends from), train a small graph
   network to produce a per-edge prior and *fuse* it with the alpha-value
   rather than replacing it. **Difficulty: high** — needs a training
   pipeline (even a lightweight one). Biggest novelty ceiling, biggest
   time risk.

4. **KL-divergence-based pheromone fusion (targets Gap 2)** — a
   statistically principled way to weight/merge two differently-scaled
   pheromone distributions, adapted from heterogeneous multi-colony ACO
   work. **Difficulty: medium** — the fusion math needs deriving for two
   pheromone *types* rather than multiple colonies. Good formal/theoretical
   angle if the course values that.

5. **GFlowNet-style flow-matching reformulation** — reframes ACO's
   pheromone update as flow-matching (arXiv:2403.07041). **Difficulty:
   high**, new framework end to end. Interesting but risky for a course
   deadline.

## Decision (2026-12-27): #1 and #2 implemented, isolated first

Per discussion, #1 and #2 were implemented as isolated, independently
switchable fixes rather than merged in from the start — see
`src/mpaco/aco.py` (`use_q_refine`, `use_soft_fusion` on `ACOParams`) and
`docs/ablation_study.md` for the 5-condition factorial design and
preliminary results. #3-#5 remain shelved; see the ranked list above for
when there's time to revisit them.

**#3 (GNN-learned heuristic), #4 (KL-divergence fusion) and #5 (GFlowNet
reformulation) are deliberately not implemented** — kept here for later,
pending time/appetite after the core #1+#2 result is validated.
