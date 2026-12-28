"""Focused 2-opt local search (Section 3.3.6), restricted to a checklist of
nodes and their nearest-neighbor candidate list."""
from __future__ import annotations

import numpy as np


def _tour_position_array(tour: np.ndarray) -> np.ndarray:
    pos = np.empty_like(tour)
    pos[tour] = np.arange(len(tour))
    return pos


def focused_two_opt(
    tour: np.ndarray,
    dist: np.ndarray,
    cl_dist: np.ndarray,
    checklist: set[int],
    max_changes: int | None = None,
) -> np.ndarray:
    """Apply focused 2-opt moves seeded from `checklist` nodes.

    Mirrors Algorithm 3 in the paper: pop a node from the checklist, look
    for an improving 2-opt move among its nearest neighbors (cl_dist), and
    if found, apply it and push the affected endpoints back onto the
    checklist.
    """
    n = len(tour)
    tour = tour.copy()
    pos = _tour_position_array(tour)
    checklist = list(checklist)
    changes = 0
    max_changes = max_changes if max_changes is not None else n

    while checklist and changes < max_changes:
        a = checklist.pop()
        pa = pos[a]
        a_next = tour[(pa + 1) % n]
        a_prev = tour[(pa - 1) % n]
        best_gain = 1e-9
        best_move = None

        for c in cl_dist[a]:
            if c < 0 or c == a:
                continue
            pc = pos[c]
            c_next = tour[(pc + 1) % n]
            # Candidate 2-opt move: remove (a, a_next) and (c, c_next),
            # add (a, c) and (a_next, c_next) -- reverses the segment between.
            if c == a_next or c_next == a:
                continue
            old = dist[a, a_next] + dist[c, c_next]
            new = dist[a, c] + dist[a_next, c_next]
            gain = old - new
            if gain > best_gain:
                best_gain = gain
                best_move = (pa, pc)

        if best_move is not None:
            i, j = best_move
            lo, hi = (i + 1, j) if i < j else (j + 1, i)
            if lo < hi:
                tour[lo : hi + 1] = tour[lo : hi + 1][::-1]
            pos = _tour_position_array(tour)
            changes += 1
            for node in (a, a_next, a_prev, tour[pos[a]]):
                checklist.append(int(node))

    return tour
