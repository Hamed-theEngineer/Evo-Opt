import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from mpaco import random_euclidean_instance, compute_alpha_values


def test_alpha_matrix_shape_and_diagonal():
    inst = random_euclidean_instance(25, seed=42)
    dist = inst.distance_matrix()
    alpha = compute_alpha_values(dist)
    assert alpha.shape == (25, 25)
    assert np.all(np.diag(alpha) == np.inf)


def test_alpha_nonnegative():
    inst = random_euclidean_instance(30, seed=7)
    dist = inst.distance_matrix()
    alpha = compute_alpha_values(dist)
    off_diag = alpha[~np.eye(30, dtype=bool)]
    assert np.all(off_diag >= -1e-9)


def test_alpha_symmetric():
    inst = random_euclidean_instance(20, seed=1)
    dist = inst.distance_matrix()
    alpha = compute_alpha_values(dist)
    assert np.allclose(alpha, alpha.T)


def test_tree_edges_have_zero_alpha_for_some_pairs():
    # At least a handful of edges (the 1-tree's own edges) should have
    # alpha == 0, since forcing an already-included edge costs nothing extra.
    inst = random_euclidean_instance(20, seed=1)
    dist = inst.distance_matrix()
    alpha = compute_alpha_values(dist)
    n_zero = int(np.sum(alpha == 0))
    assert n_zero >= 20  # n-1 tree edges, counted symmetrically (x2) minus diag
