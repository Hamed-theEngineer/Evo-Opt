"""Distance-based, alpha-based, and backup candidate lists (Section 3.3.2)."""
from __future__ import annotations

import numpy as np


def build_candidate_lists(
    dist: np.ndarray,
    alpha: np.ndarray,
    k1: int = 16,
    k2: int = 16,
    m: int = 1,
):
    """Build CL_dist, CL_alpha and BL_dist for every city.

    Returns three (n, *) integer arrays (ragged lengths handled by padding
    with -1 when n-1 < requested list size).
    """
    n = dist.shape[0]
    k1 = min(k1, n - 1)
    k2 = min(k2, n - 1)
    m = min(m, max(0, n - 1 - k1))

    cl_dist = np.full((n, k1), -1, dtype=int)
    bl_dist = np.full((n, m), -1, dtype=int) if m > 0 else np.zeros((n, 0), dtype=int)
    cl_alpha = np.full((n, k2), -1, dtype=int)

    dist_order = np.argsort(dist, axis=1)  # includes self at position 0 (dist=0)
    alpha_order = np.argsort(alpha, axis=1)  # self has alpha=inf, sorts last

    for i in range(n):
        neighbors = [v for v in dist_order[i] if v != i]
        cl_dist[i, :] = neighbors[:k1]
        if m > 0:
            bl_dist[i, :] = neighbors[k1 : k1 + m]

        a_neighbors = [v for v in alpha_order[i] if v != i]
        cl_alpha[i, :] = a_neighbors[:k2]

    return cl_dist, cl_alpha, bl_dist
