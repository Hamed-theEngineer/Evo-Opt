"""Regression tests for the resumable/checkpointed protocol runner.

These guard the property the whole module exists for: a session that stops
partway through and a fresh session that resumes must together produce
exactly the paper-matching set of runs, with no run missing and none
duplicated, regardless of how the work was chopped up across calls.
"""
import json
import os

from mpaco.checkpoint import (
    instance_progress,
    load_checkpointed_results,
    run_ablation_study_checkpointed,
    run_full_protocol,
)
from mpaco.tsp_io import random_euclidean_instance


def _tiny_instance(seed=1):
    # Small synthetic instance -- these tests check checkpointing mechanics,
    # not solution quality, so a tiny random instance keeps them fast.
    return random_euclidean_instance(n=20, seed=seed)


def test_checkpoint_resumes_without_duplicating_or_skipping_runs(tmp_path):
    inst = _tiny_instance()
    ckpt_dir = str(tmp_path / "ckpt")
    n_trials = 2

    # Session 1: a budget tight enough to only complete a couple of runs.
    prog1 = run_ablation_study_checkpointed(
        inst, ckpt_dir, n_trials=n_trials, max_iter=5, n_workers=2,
        time_budget_s=0.01, progress=False,
    )
    assert not prog1.done
    assert 0 < prog1.completed_runs < prog1.total_runs

    # Session 2: no budget limit -- must finish exactly the remaining runs.
    prog2 = run_ablation_study_checkpointed(
        inst, ckpt_dir, n_trials=n_trials, max_iter=5, n_workers=2,
        time_budget_s=None, progress=False,
    )
    assert prog2.done
    assert prog2.completed_runs == prog2.total_runs

    df = load_checkpointed_results(ckpt_dir, [inst.name])
    # No duplicate (algorithm, trial) pairs, and every expected pair present.
    assert len(df) == len(df.drop_duplicates(["algorithm", "trial"]))
    assert len(df) == prog2.total_runs


def test_rerunning_a_complete_checkpoint_is_a_noop(tmp_path):
    inst = _tiny_instance(seed=2)
    ckpt_dir = str(tmp_path / "ckpt")
    n_trials = 2

    run_ablation_study_checkpointed(
        inst, ckpt_dir, n_trials=n_trials, max_iter=5, n_workers=2, progress=False
    )
    prog = instance_progress(ckpt_dir, inst, n_trials=n_trials)
    assert prog.done

    # Calling again must not add rows or change results.
    before = load_checkpointed_results(ckpt_dir, [inst.name])
    run_ablation_study_checkpointed(
        inst, ckpt_dir, n_trials=n_trials, max_iter=5, n_workers=2, progress=False
    )
    after = load_checkpointed_results(ckpt_dir, [inst.name])
    assert len(before) == len(after) == prog.total_runs


def test_full_protocol_skips_completed_instances_and_advances(tmp_path):
    inst_a = _tiny_instance(seed=3)
    inst_b = _tiny_instance(seed=4)
    inst_b.name = "instance_b"  # ensure distinct checkpoint subfolders
    ckpt_dir = str(tmp_path / "ckpt")
    n_trials = 2

    # Fully complete inst_a up front.
    run_ablation_study_checkpointed(
        inst_a, ckpt_dir, n_trials=n_trials, max_iter=5, n_workers=2, progress=False
    )

    results = run_full_protocol(
        [inst_a, inst_b], ckpt_dir, n_trials=n_trials, max_iter=5, n_workers=2,
        time_budget_s=None, progress=False,
    )
    by_name = {r.instance_name: r for r in results}
    assert by_name[inst_a.name].done
    assert by_name["instance_b"].done  # had the whole remaining budget to itself


def test_manifest_records_protocol_parameters(tmp_path):
    inst = _tiny_instance(seed=5)
    ckpt_dir = str(tmp_path / "ckpt")
    run_ablation_study_checkpointed(
        inst, ckpt_dir, n_trials=2, max_iter=5, n_workers=2, progress=False
    )
    manifest_path = os.path.join(ckpt_dir, inst.name, "manifest.json")
    assert os.path.exists(manifest_path)
    with open(manifest_path) as f:
        manifest = json.load(f)
    assert manifest["n_trials"] == 2
    assert manifest["max_iter"] == 5
    assert len(manifest["conditions"]) == 5
