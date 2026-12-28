"""MPACO: Multi-Pheromone Ant Colony Optimization for the TSP.

Baseline reproduction of:
Liu, Q., Liu, Q., Zhu, K., Zhang, J. (2026). "A multi-pheromone ant colony
optimization for large-scale traveling salesman problems."
Applied Soft Computing, 200, 115482.

This package is an educational, from-scratch reimplementation written to
understand and validate the paper's method on small/medium TSPLIB-scale
instances, not a production large-scale solver. See docs/limitations.md
for where this baseline simplifies the original paper.
"""

from .tsp_io import TSPInstance, load_tsplib, random_euclidean_instance
from .alpha import compute_alpha_values
from .candidate_lists import build_candidate_lists
from .aco import (
    MPACO,
    BaselineACO,
    MPACOOriginal,
    MPACOGap1Only,
    MPACOGap2Only,
    MPACOBothFixes,
    ACOParams,
)
from .local_search import focused_two_opt

__all__ = [
    "TSPInstance",
    "load_tsplib",
    "random_euclidean_instance",
    "compute_alpha_values",
    "build_candidate_lists",
    "MPACO",
    "BaselineACO",
    "MPACOOriginal",
    "MPACOGap1Only",
    "MPACOGap2Only",
    "MPACOBothFixes",
    "ACOParams",
    "focused_two_opt",
]
