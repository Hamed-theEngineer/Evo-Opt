"""Alpha-value (structural pheromone) computation.

Reproduces the *concept* in Section 3.3.1 of the paper: the alpha-value of
an edge (i, j) is how much the optimal 1-tree's length grows if edge (i, j)
is forced into it.

IMPORTANT (documented simplification vs. the original paper):
Real LKH computes alpha-values via a Held-Karp 1-tree **with iterative
subgradient-optimized node penalties (pi-values)**, which tightens the
1-tree bound close to the true TSP optimum before alpha is read off it.
That iterative optimization is itself a research-grade piece of software.

This baseline instead computes a **single-pass, un-penalized minimum
1-tree** and reads off alpha directly, which is the standard first-order
approximation used in several ACO-reproduces-LKH papers when a full LKH
dependency isn't desired. It captures the same *qualitative* signal (edges
near-certain to be optimal get alpha close to 0) but is a looser bound.
Swapping in real LKH's alpha-values (e.g. by shelling out to an LKH
binary and parsing its candidate file) is the natural first upgrade and is
flagged as a novelty candidate in docs/report.
"""
from __future__ import annotations

import numpy as np
import networkx as nx


def _build_min_1_tree(dist: np.ndarray, special: int = 0):
    """Build a minimum 1-tree with the given special node.

    Returns (tree_graph_over_non_special_nodes, special_edges, one_tree_length).
    """
    n = dist.shape[0]
    rest = [v for v in range(n) if v != special]

    g = nx.Graph()
    g.add_nodes_from(rest)
    for a_idx in range(len(rest)):
        for b_idx in range(a_idx + 1, len(rest)):
            a, b = rest[a_idx], rest[b_idx]
            g.add_edge(a, b, weight=float(dist[a, b]))
    mst = nx.minimum_spanning_tree(g, weight="weight")

    edge_costs = dist[special, rest]
    order = np.argsort(edge_costs)
    e1, e2 = rest[order[0]], rest[order[1]]

    one_tree_length = sum(d["weight"] for _, _, d in mst.edges(data=True))
    one_tree_length += float(dist[special, e1]) + float(dist[special, e2])

    return mst, (e1, e2), one_tree_length


def _max_edge_on_path_from(tree: nx.Graph, source: int) -> dict[int, float]:
    """Bottleneck (max-edge) distance from `source` to every other node in `tree`."""
    maxedge = {source: 0.0}
    for u, v in nx.bfs_edges(tree, source):
        w = tree[u][v]["weight"]
        maxedge[v] = max(maxedge[u], w)
    return maxedge


def compute_alpha_values(dist: np.ndarray, special: int = 0) -> np.ndarray:
    """Compute the (symmetric, approximate) alpha-value matrix for a TSP instance.

    alpha[i, j] >= 0; smaller means edge (i, j) is more likely to belong to
    the optimal tour. alpha[i, i] is set to +inf (never a candidate).
    """
    n = dist.shape[0]
    mst, (e1, e2), _ = _build_min_1_tree(dist, special=special)
    rest = [v for v in range(n) if v != special]

    alpha = np.zeros((n, n), dtype=float)

    # Non-special <-> non-special edges: alpha = dist - bottleneck path cost in MST.
    maxedge_from = {s: _max_edge_on_path_from(mst, s) for s in rest}
    for i in rest:
        mi = maxedge_from[i]
        for j in rest:
            if i == j:
                continue
            alpha[i, j] = max(0.0, dist[i, j] - mi[j])

    # Special-node edges: forcing a third edge in means replacing the worse
    # of the two currently-chosen special edges.
    worse_special_cost = max(dist[special, e1], dist[special, e2])
    for j in rest:
        if j in (e1, e2):
            a = 0.0
        else:
            a = max(0.0, dist[special, j] - worse_special_cost)
        alpha[special, j] = a
        alpha[j, special] = a

    np.fill_diagonal(alpha, np.inf)
    return alpha
