"""MPACO main algorithm (Algorithms 1-2 in the paper), plus a BaselineACO
(single-pheromone MMAS) that reuses the same infrastructure with the
alpha-pheromone mechanism switched off -- this isolates exactly the effect
the paper claims for the alpha-pheromone, which is the question most worth
testing in an educational reproduction.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .tsp_io import TSPInstance
from .alpha import compute_alpha_values
from .candidate_lists import build_candidate_lists
from .local_search import focused_two_opt


@dataclass
class ACOParams:
    """Defaults below are the paper's own reported values where it gives
    them explicitly, and FACO's reported defaults (Skinderowicz 2022,
    arXiv:2203.02228) where the MPACO paper says "all other parameters
    were set to their default values, just as in FACO." See
    docs/benchmarks.md for the exact source of each number -- do not
    change these without updating that file, since the whole point of
    this dataclass's defaults is paper-comparability.
    """

    n_ants: int | None = None  # None -> MPACO's own formula, Eq. (13): 64*ceil(sqrt(n)/16)
    max_iter: int = 5000  # paper, Section 4.4: "terminated only after completing 5000 iterations"
    rho: float = 0.5  # FACO Section 5.6 (the with-local-search setting MPACO's construction mirrors)
    aco_alpha_exp: float = 1.0  # pheromone exponent (alpha in Eq. 1); distinct from alpha-value
    beta: float = 2.0  # heuristic exponent (not stated explicitly by either paper; MMAS convention)
    k1: int = 16  # CL_dist size -- paper, Section 4.3: "k1 = 16"
    k2: int = 16  # CL_alpha size -- paper, Section 4.3: "k2 = 16" (same as LKH)
    m: int = 1  # BL_dist size -- paper, Section 4.3: "m = 1" (NOT FACO's own default of 64;
    #   the paper explicitly overrides FACO's bl_size here)
    min_new_edges: int = 8  # FACO Section 5.2/5.6 default; NOT a fraction of n (an earlier version
    #   of this code used min_new_edges_frac=0.15, which has no basis in either paper -- fixed)
    p_use_global_as_source: float = 0.01  # FACO Section 5.3: "probability of using the best so
    #   far solution as the source solution was 1%"
    p_best: float = 0.05  # standard MMAS default (Stutzle & Hoos, 2000) -- neither paper states
    #   a value for this pheromone-bound parameter explicitly
    seed: int = 0
    use_alpha: bool = True  # False -> BaselineACO (classic single-pheromone MMAS)

    # -- Gap 1 fix: tabular Q-learning refinement of the alpha-list --------
    # Keeps the frozen LKH-style alpha-value as a prior, but lets a small
    # per-edge Q-table reshape which edges rank as alpha-candidates, based
    # on the colony's own tour outcomes -- i.e. "customized extraction
    # tailored to ACO characteristics" (the paper's own gap-1 wording).
    use_q_refine: bool = False
    q_lr: float = 0.15          # learning rate for the Q-table update
    q_scale: float = 1.0        # how strongly Q corrects the raw alpha ranking
    q_refine_every: int = 5     # iterations between CL_alpha re-ranking passes

    # -- Gap 2 fix: soft multiplicative fusion instead of the either/or gate
    # Both pheromones (and the heuristic) are weighed together in a single
    # roulette-wheel score, rather than alpha fully overriding the dynamic
    # pheromone whenever its candidate list is non-empty.
    use_soft_fusion: bool = False
    soft_gamma: float = 2.0     # exponent on the alpha-derived desirability term


def _row_normalize(matrix: np.ndarray) -> np.ndarray:
    """Scale each row to [0, 1] (ignoring +inf entries, e.g. the diagonal),
    so values from different sources/scales (alpha-values vs. a Q-table)
    become directly comparable before being combined."""
    import warnings

    finite = np.where(np.isfinite(matrix), matrix, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        row_min = np.nanmin(finite, axis=1, keepdims=True)
        row_max = np.nanmax(finite, axis=1, keepdims=True)
    row_min = np.where(np.isnan(row_min), 0.0, row_min)
    row_max = np.where(np.isnan(row_max), 0.0, row_max)
    spread = np.clip(row_max - row_min, 1e-12, None)
    norm = (matrix - row_min) / spread
    return np.where(np.isfinite(matrix), norm, np.inf)


def _nearest_neighbor_tour(dist: np.ndarray, start: int = 0) -> np.ndarray:
    n = dist.shape[0]
    visited = np.zeros(n, dtype=bool)
    tour = np.empty(n, dtype=int)
    tour[0] = start
    visited[start] = True
    for i in range(1, n):
        last = tour[i - 1]
        candidates = np.where(~visited)[0]
        nxt = candidates[np.argmin(dist[last, candidates])]
        tour[i] = nxt
        visited[nxt] = True
    return tour


class MPACO:
    """Multi-pheromone ACO. Set params.use_alpha=False to get BaselineACO."""

    def __init__(self, instance: TSPInstance, params: ACOParams | None = None):
        self.inst = instance
        self.params = params or ACOParams()
        self.dist = instance.distance_matrix()
        self.n = instance.n
        self.rng = np.random.default_rng(self.params.seed)
        self._history: list[float] = []

    # -- setup -----------------------------------------------------------
    def _setup(self):
        p = self.params
        n = self.n
        if p.use_alpha:
            self.alpha_vals = compute_alpha_values(self.dist)
        else:
            self.alpha_vals = np.full((n, n), np.inf)
            np.fill_diagonal(self.alpha_vals, np.inf)

        k2 = p.k2 if p.use_alpha else 0
        self.cl_dist, self.cl_alpha, self.bl_dist = build_candidate_lists(
            self.dist, self.alpha_vals, k1=p.k1, k2=k2, m=p.m
        )
        self.eta = np.divide(1.0, self.dist, out=np.zeros_like(self.dist), where=self.dist > 0)

        # Row-normalized alpha (per source city, smallest alpha among its
        # own row -> 0, largest -> 1). Needed because raw alpha-values live
        # on the same scale as edge distances (which varies hugely across
        # instances), while the Q-table lives on a 1/length scale -- without
        # normalizing both to [0, 1] first, q_scale would mean something
        # different on every instance and the correction could be
        # numerically invisible next to alpha. effective_alpha is what
        # scoring/ranking actually reads from: equal to this normalized
        # alpha until (and unless) Q-refinement starts correcting it, so
        # Gap-1's fix feeds into Gap-2's fusion score too when both are
        # enabled (condition E), not just into cl_alpha.
        self._alpha_norm = _row_normalize(self.alpha_vals)
        self.effective_alpha = self._alpha_norm.copy()

        self.global_best_tour = _nearest_neighbor_tour(self.dist, start=0)
        checklist = set(range(n))
        self.global_best_tour = focused_two_opt(
            self.global_best_tour, self.dist, self.cl_dist, checklist
        )
        self.global_best_len = self.inst.tour_length(self.global_best_tour)
        self.source_tour = self.global_best_tour.copy()

        self._update_pheromone_bounds()
        self.tau = np.full((n, n), self.tau_max, dtype=float)

        if p.n_ants is None:
            self.n_ants = int(64 * np.ceil(np.sqrt(n) / 16))
        else:
            self.n_ants = p.n_ants

        # Gap-1 fix state: a learned correction table, same shape as alpha.
        self.q_table = np.zeros((n, n), dtype=float)

    def _refine_alpha_candidate_lists(self):
        """Re-rank CL_alpha using alpha-value corrected by the learned Q-table.

        Smaller alpha = more desirable (paper's convention); Q accumulates
        1/length rewards (larger = more desirable), so we subtract the
        scaled Q-value from alpha before re-sorting -- an edge the colony
        has repeatedly found useful moves up the ranking even if its raw
        LKH alpha-value was mediocre.
        """
        p = self.params
        q_norm = _row_normalize(self.q_table)
        q_norm = np.where(np.isfinite(q_norm), q_norm, 0.0)
        refined = self._alpha_norm - p.q_scale * q_norm
        np.fill_diagonal(refined, np.inf)
        self.effective_alpha = refined
        order = np.argsort(refined, axis=1)
        n = self.n
        k2 = self.cl_alpha.shape[1]
        for i in range(n):
            neighbors = [v for v in order[i] if v != i]
            self.cl_alpha[i, :] = neighbors[:k2]

    def _update_q_table(self, tour: np.ndarray, length: float):
        p = self.params
        reward = 1.0 / length
        n = self.n
        for i in range(n):
            a, b = tour[i], tour[(i + 1) % n]
            self.q_table[a, b] = (1 - p.q_lr) * self.q_table[a, b] + p.q_lr * reward
            self.q_table[b, a] = self.q_table[a, b]

    def _update_pheromone_bounds(self):
        p = self.params
        n = self.n
        self.tau_max = 1.0 / (p.rho * self.global_best_len)
        k1 = max(2, p.k1)
        root = p.p_best ** (1.0 / n)
        self.tau_min = self.tau_max * (1 - root) / ((k1 - 1) * root)
        self.tau_min = max(self.tau_min, 1e-12)

    # -- construction ------------------------------------------------------
    def _select_next(self, u: int, visited: np.ndarray) -> int:
        p = self.params

        if p.use_alpha and p.use_soft_fusion:
            return self._select_next_soft_fusion(u, visited)

        if p.use_alpha:
            for v in self.cl_alpha[u]:
                if v >= 0 and not visited[v]:
                    return int(v)  # alpha-first: already sorted ascending by alpha

        unvisited_candidates = [v for v in self.cl_dist[u] if v >= 0 and not visited[v]]
        if not unvisited_candidates:
            unvisited_candidates = [v for v in self.bl_dist[u] if v >= 0 and not visited[v]]
        if not unvisited_candidates:
            unvisited_candidates = [v for v in range(self.n) if not visited[v]]
        if not unvisited_candidates:
            return -1

        weights = np.array(
            [
                (self.tau[u, v] ** p.aco_alpha_exp) * (self.eta[u, v] ** p.beta)
                for v in unvisited_candidates
            ]
        )
        total = weights.sum()
        if total <= 0 or not np.isfinite(total):
            probs = np.full(len(unvisited_candidates), 1.0 / len(unvisited_candidates))
        else:
            probs = weights / total
        choice = self.rng.choice(len(unvisited_candidates), p=probs)
        return int(unvisited_candidates[choice])

    def _select_next_soft_fusion(self, u: int, visited: np.ndarray) -> int:
        """Gap-2 fix: one continuous score blending tau, eta and alpha,
        instead of the paper's either/or gate. The candidate pool is the
        union of CL_dist and CL_alpha (falling back to BL_dist, then any
        unvisited city, exactly as the either/or path does)."""
        p = self.params
        pool = set()
        for v in self.cl_dist[u]:
            if v >= 0 and not visited[v]:
                pool.add(int(v))
        for v in self.cl_alpha[u]:
            if v >= 0 and not visited[v]:
                pool.add(int(v))
        if not pool:
            pool = {int(v) for v in self.bl_dist[u] if v >= 0 and not visited[v]}
        if not pool:
            pool = {int(v) for v in range(self.n) if not visited[v]}
        if not pool:
            return -1

        candidates = list(pool)
        # Uses effective_alpha (row-normalized, and Q-corrected when Gap-1's
        # fix is also enabled), not the raw frozen alpha_vals -- so when
        # both fixes are on (condition E), Gap-1's correction actually feeds
        # into this score, rather than only reshaping which edges are in
        # the candidate pool. exp(-x) (rather than 1/(1+x)) stays positive
        # and well-behaved even though effective_alpha can go slightly
        # negative once Q-refinement is subtracting from it.
        alpha_term = np.exp(-self.effective_alpha[u, candidates])
        weights = (
            (self.tau[u, candidates] ** p.aco_alpha_exp)
            * (self.eta[u, candidates] ** p.beta)
            * (alpha_term ** p.soft_gamma)
        )
        total = weights.sum()
        if total <= 0 or not np.isfinite(total):
            probs = np.full(len(candidates), 1.0 / len(candidates))
        else:
            probs = weights / total
        choice = self.rng.choice(len(candidates), p=probs)
        return int(candidates[choice])

    def _construct_ant_tour(self) -> tuple[np.ndarray, set[int]]:
        n = self.n
        p = self.params
        start = int(self.rng.integers(0, n))
        tour = np.empty(n, dtype=int)
        tour[0] = start
        visited = np.zeros(n, dtype=bool)
        visited[start] = True
        checklist: set[int] = set()

        source_pos = {city: i for i, city in enumerate(self.source_tour)}
        source_edges = set()
        for i in range(n):
            a, b = self.source_tour[i], self.source_tour[(i + 1) % n]
            source_edges.add((a, b))
            source_edges.add((b, a))

        min_new_edges = min(p.min_new_edges, n - 1)
        new_edges = 0
        k = 1
        while k < n and new_edges < min_new_edges:
            u = tour[k - 1]
            v = self._select_next(u, visited)
            if v == -1:
                break
            tour[k] = v
            visited[v] = True
            if (u, v) not in source_edges:
                new_edges += 1
                checklist.add(int(v))
            k += 1

        if k < n:
            # Complete the route by copying the remainder from the source tour.
            remaining_source = [c for c in self.source_tour[source_pos[tour[k - 1]] :]] + [
                c for c in self.source_tour[: source_pos[tour[k - 1]]]
            ]
            for c in remaining_source:
                if not visited[c]:
                    tour[k] = c
                    visited[c] = True
                    k += 1
        return tour, checklist

    # -- main loop ---------------------------------------------------------
    def run(self, verbose: bool = False) -> tuple[np.ndarray, float, list[float]]:
        self._setup()
        p = self.params
        self._history = [self.global_best_len]

        for it in range(p.max_iter):
            iter_best_tour = None
            iter_best_len = np.inf

            for _ in range(self.n_ants):
                tour, checklist = self._construct_ant_tour()
                tour = focused_two_opt(tour, self.dist, self.cl_dist, checklist)
                length = self.inst.tour_length(tour)
                if length < iter_best_len:
                    iter_best_len = length
                    iter_best_tour = tour

            improved = iter_best_len < self.global_best_len
            if improved:
                self.global_best_len = iter_best_len
                self.global_best_tour = iter_best_tour
                self._update_pheromone_bounds()

            # Evaporate.
            self.tau *= 1 - p.rho
            # Choose source solution probabilistically between global/iteration best
            # (FACO Section 5.3: "probability of using the best so far solution as
            # the source solution was 1%" -- i.e. iteration-best is used almost
            # always, with an occasional anchor back to the true global best).
            use_global = self.rng.random() < p.p_use_global_as_source
            self.source_tour = self.global_best_tour if use_global else iter_best_tour
            deposit_tour = self.source_tour
            deposit_len = (
                self.global_best_len if use_global else iter_best_len
            )
            for i in range(self.n):
                a, b = deposit_tour[i], deposit_tour[(i + 1) % self.n]
                self.tau[a, b] += 1.0 / deposit_len
                self.tau[b, a] += 1.0 / deposit_len
            np.clip(self.tau, self.tau_min, self.tau_max, out=self.tau)

            if p.use_alpha and p.use_q_refine:
                self._update_q_table(deposit_tour, deposit_len)
                if (it + 1) % p.q_refine_every == 0:
                    self._refine_alpha_candidate_lists()

            self._history.append(self.global_best_len)
            if verbose and (it % 20 == 0 or it == p.max_iter - 1):
                print(f"iter {it:4d}  best {self.global_best_len:.2f}")

        return self.global_best_tour, self.global_best_len, self._history


def BaselineACO(instance: TSPInstance, params: ACOParams | None = None) -> MPACO:
    """Condition A: classic single-pheromone MMAS (alpha mechanism off)."""
    p = params or ACOParams()
    p.use_alpha = False
    p.use_q_refine = False
    p.use_soft_fusion = False
    return MPACO(instance, p)


def MPACOOriginal(instance: TSPInstance, params: ACOParams | None = None) -> MPACO:
    """Condition B: MPACO exactly as published (frozen alpha, either/or gate)."""
    p = params or ACOParams()
    p.use_alpha = True
    p.use_q_refine = False
    p.use_soft_fusion = False
    return MPACO(instance, p)


def MPACOGap1Only(instance: TSPInstance, params: ACOParams | None = None) -> MPACO:
    """Condition C / Phase 1: Q-learning-refined alpha-list, either/or gate unchanged."""
    p = params or ACOParams()
    p.use_alpha = True
    p.use_q_refine = True
    p.use_soft_fusion = False
    return MPACO(instance, p)


def MPACOGap2Only(instance: TSPInstance, params: ACOParams | None = None) -> MPACO:
    """Condition D / Phase 2: frozen alpha, soft multiplicative fusion instead of the gate."""
    p = params or ACOParams()
    p.use_alpha = True
    p.use_q_refine = False
    p.use_soft_fusion = True
    return MPACO(instance, p)


def MPACOBothFixes(instance: TSPInstance, params: ACOParams | None = None) -> MPACO:
    """Condition E / Phase 3: Q-refined alpha AND soft multiplicative fusion together."""
    p = params or ACOParams()
    p.use_alpha = True
    p.use_q_refine = True
    p.use_soft_fusion = True
    return MPACO(instance, p)
