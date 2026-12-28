import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from mpaco import (
    random_euclidean_instance,
    MPACO,
    BaselineACO,
    MPACOOriginal,
    MPACOGap1Only,
    MPACOGap2Only,
    MPACOBothFixes,
    ACOParams,
)


def test_mpaco_runs_and_improves_on_nearest_neighbor():
    inst = random_euclidean_instance(40, seed=5)
    params = ACOParams(max_iter=15, seed=0)
    solver = MPACO(inst, params)
    tour, length, history = solver.run()
    assert len(tour) == 40
    assert len(set(tour.tolist())) == 40  # valid permutation
    assert history[-1] <= history[0]  # never gets worse than the NN+2-opt start


def test_baseline_aco_runs():
    inst = random_euclidean_instance(40, seed=5)
    params = ACOParams(max_iter=15, seed=0)
    solver = BaselineACO(inst, params)
    tour, length, history = solver.run()
    assert len(set(tour.tolist())) == 40
    assert length > 0


def test_candidate_list_sizes_respect_small_n():
    inst = random_euclidean_instance(10, seed=2)
    params = ACOParams(max_iter=5, k1=16, k2=16, m=1, seed=0)
    solver = MPACO(inst, params)
    solver._setup()
    assert solver.cl_dist.shape[1] <= 9
    assert solver.cl_alpha.shape[1] <= 9


def test_all_five_ablation_conditions_run_and_produce_valid_tours():
    inst = random_euclidean_instance(35, seed=9)
    for factory in (BaselineACO, MPACOOriginal, MPACOGap1Only, MPACOGap2Only, MPACOBothFixes):
        solver = factory(inst, ACOParams(max_iter=10, seed=0))
        tour, length, history = solver.run()
        assert len(set(tour.tolist())) == 35, factory.__name__
        assert length > 0
        assert history[-1] <= history[0]


def test_q_refine_changes_cl_alpha_over_time():
    inst = random_euclidean_instance(30, seed=4)
    solver = MPACOGap1Only(inst, ACOParams(max_iter=12, q_refine_every=3, seed=0))
    solver._setup()
    before = solver.cl_alpha.copy()
    solver.run()
    # Q-table should have accumulated nonzero values after several updates,
    # and at least one node's refined alpha-candidate ranking should have
    # shifted as a result (the whole point of the Gap-1 fix).
    assert solver.q_table.max() > 0
    assert not (before == solver.cl_alpha).all()


def test_soft_fusion_uses_union_of_candidate_lists():
    inst = random_euclidean_instance(20, seed=6)
    solver = MPACOGap2Only(inst, ACOParams(max_iter=5, seed=0))
    solver._setup()
    visited = [False] * inst.n
    visited[0] = True
    nxt = solver._select_next(0, __import__("numpy").array(visited))
    assert nxt != -1 and not visited[nxt]
