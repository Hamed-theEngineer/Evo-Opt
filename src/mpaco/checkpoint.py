"""Checkpointed, resumable version of the full paper-matching protocol.

Why this exists: the paper's exact protocol (30 independent runs x 5000
iterations x 5 ablation conditions x N benchmark instances) takes tens of
hours *per instance* even with the process-pool parallelism in
`benchmark.run_trials`. Kaggle's free tier caps a single session at roughly
9-12 hours, so no single session can finish even one mid-sized instance.

This module makes the (instance, condition, seed) run the unit of
checkpointing: each completed run's row is flushed to a per-instance CSV the
moment it finishes, so a session that gets killed (timeout, disconnect,
manual stop) loses at most one in-flight run's time, never previously
completed work. Re-running the exact same call in a new session reads the
CSV, skips everything already there, and only submits the remaining
(condition, seed) pairs. The *results themselves* are untouched -- same
ACOParams, same seeds, same max_iter=5000, same n_trials=30 as the paper;
checkpointing only changes how the compute is spread across wall-clock
sessions, never what is computed.

Typical Kaggle usage (re-run this same cell every session until it reports
"fully complete" for every instance):

    from mpaco.checkpoint import run_full_protocol
    from mpaco.tsp_io import load_tsplib

    instances = [load_tsplib(f"data/tsplib/{n}.tsp")
                 for n in ["lin318", "pcb442", "att532", "rat783", "pr1002"]]
    run_full_protocol(
        instances,
        checkpoint_dir="checkpoints",
        n_trials=30,
        max_iter=5000,
        n_workers=-1,          # use all available cores
        time_budget_s=8*3600,  # stop cleanly ~8h in, well under Kaggle's cap
    )
"""
from __future__ import annotations

import json
import os
import re
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass

import pandas as pd

from .benchmark import ABLATION_CONDITIONS, _run_one, summarize
from .tsp_io import TSPInstance


def _sanitize(name: str) -> str:
    """Turn an algorithm label like 'C: Gap1-only (Q-refine)' into a safe
    filename fragment."""
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def _instance_dir(checkpoint_dir: str, instance_name: str) -> str:
    path = os.path.join(checkpoint_dir, instance_name)
    os.makedirs(path, exist_ok=True)
    return path


def _results_path(checkpoint_dir: str, instance_name: str) -> str:
    return os.path.join(_instance_dir(checkpoint_dir, instance_name), "results.csv")


def _history_path(checkpoint_dir: str, instance_name: str, algo_name: str) -> str:
    return os.path.join(
        _instance_dir(checkpoint_dir, instance_name), f"history_{_sanitize(algo_name)}.json"
    )


def _manifest_path(checkpoint_dir: str, instance_name: str) -> str:
    return os.path.join(_instance_dir(checkpoint_dir, instance_name), "manifest.json")


@dataclass
class InstanceProgress:
    instance_name: str
    total_runs: int
    completed_runs: int
    remaining_runs: int
    done: bool


def _load_completed(checkpoint_dir: str, instance_name: str) -> pd.DataFrame:
    path = _results_path(checkpoint_dir, instance_name)
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.DataFrame(columns=["instance", "algorithm", "trial", "best_length", "time_s", "seed"])


def _append_row(checkpoint_dir: str, instance_name: str, row: dict) -> None:
    path = _results_path(checkpoint_dir, instance_name)
    df_row = pd.DataFrame([row])
    header = not os.path.exists(path)
    # Append + flush immediately: this is the actual checkpoint write. Opening
    # in append mode each call (rather than holding a file handle open across
    # the whole run) means a hard kill between writes loses at most the one
    # row currently being written, never earlier ones.
    with open(path, "a", newline="") as f:
        df_row.to_csv(f, header=header, index=False)
        f.flush()
        os.fsync(f.fileno())


def _write_manifest(checkpoint_dir: str, instance: TSPInstance, n_trials: int, max_iter: int) -> None:
    """Records the protocol parameters alongside the results, so a later
    session (or a different person resuming the work) can confirm the
    checkpoint was produced with the paper-matching settings, not some
    other n_trials/max_iter."""
    manifest = {
        "instance": instance.name,
        "n_cities": instance.n,
        "edge_weight_type": instance.edge_weight_type,
        "known_optimal": instance.optimal,
        "n_trials": n_trials,
        "max_iter": max_iter,
        "conditions": [name for name, _ in ABLATION_CONDITIONS],
    }
    with open(_manifest_path(checkpoint_dir, instance.name), "w") as f:
        json.dump(manifest, f, indent=2)


def instance_progress(
    checkpoint_dir: str, instance: TSPInstance, n_trials: int = 30
) -> InstanceProgress:
    done_df = _load_completed(checkpoint_dir, instance.name)
    total = len(ABLATION_CONDITIONS) * n_trials
    completed = len(done_df)
    return InstanceProgress(
        instance_name=instance.name,
        total_runs=total,
        completed_runs=completed,
        remaining_runs=max(0, total - completed),
        done=completed >= total,
    )


def run_ablation_study_checkpointed(
    instance: TSPInstance,
    checkpoint_dir: str,
    n_trials: int = 30,
    max_iter: int = 5000,
    base_seed: int = 0,
    n_workers: int | None = -1,
    time_budget_s: float | None = None,
    progress: bool = True,
) -> InstanceProgress:
    """Run (or resume) the 5-condition ablation study for one instance,
    checkpointing every completed (condition, seed) run to disk.

    Returns an InstanceProgress describing how much of this instance's
    protocol is done after this call -- `.done` is True only once every
    condition x seed combination has a row in the checkpoint CSV.

    `time_budget_s`: if set, stops *submitting new runs* once this many
    seconds have elapsed in this call (already-submitted/in-flight runs are
    allowed to finish and are still checkpointed). Use this to make one
    Kaggle session self-limiting -- e.g. 8*3600 to stay comfortably under a
    ~9-12h session cap -- and just re-run the same call next session.
    """
    _write_manifest(checkpoint_dir, instance, n_trials, max_iter)
    done_df = _load_completed(checkpoint_dir, instance.name)
    done_keys = set(zip(done_df["algorithm"], done_df["trial"])) if len(done_df) else set()

    tasks = []
    for algo_name, factory in ABLATION_CONDITIONS:
        for trial in range(n_trials):
            if (algo_name, trial) in done_keys:
                continue
            tasks.append((algo_name, factory, trial, base_seed + trial))

    if progress:
        total = len(ABLATION_CONDITIONS) * n_trials
        print(
            f"[{instance.name}] {len(done_keys)}/{total} runs already checkpointed; "
            f"{len(tasks)} remaining this call."
        )

    t_start = time.time()
    workers = os.cpu_count() if n_workers in (-1, 0, None) else n_workers
    workers = max(1, workers or 1)

    def _within_budget() -> bool:
        return time_budget_s is None or (time.time() - t_start) < time_budget_s

    submitted = 0
    completed_this_call = 0
    task_iter = iter(tasks)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        in_flight = {}
        # Seed the pool up to `workers` in-flight tasks, respecting budget.
        for _ in range(workers):
            if not _within_budget():
                break
            try:
                algo_name, factory, trial, seed = next(task_iter)
            except StopIteration:
                break
            fut = pool.submit(_run_one, instance, factory, algo_name, trial, max_iter, seed)
            in_flight[fut] = (algo_name, trial)
            submitted += 1

        while in_flight:
            done_set, _pending = wait(list(in_flight.keys()), return_when=FIRST_COMPLETED)
            for fut in done_set:
                algo_name, trial = in_flight.pop(fut)
                row, hist_key, history = fut.result()
                row["seed"] = base_seed + trial
                _append_row(checkpoint_dir, instance.name, row)
                if hist_key is not None:
                    with open(_history_path(checkpoint_dir, instance.name, hist_key), "w") as hf:
                        json.dump(history, hf)
                completed_this_call += 1
                if progress:
                    elapsed = time.time() - t_start
                    print(
                        f"  [{instance.name}] {algo_name} trial={trial} "
                        f"len={row['best_length']:.1f} ({row['time_s']:.1f}s) "
                        f"-- {completed_this_call}/{submitted} this call, {elapsed/60:.1f} min elapsed"
                    )
                # top up the pool with one more task if budget allows
                if _within_budget():
                    try:
                        next_algo, next_factory, next_trial, next_seed = next(task_iter)
                        new_fut = pool.submit(
                            _run_one, instance, next_factory, next_algo, next_trial, max_iter, next_seed
                        )
                        in_flight[new_fut] = (next_algo, next_trial)
                        submitted += 1
                    except StopIteration:
                        pass

    result = instance_progress(checkpoint_dir, instance, n_trials)
    if progress:
        status = "COMPLETE" if result.done else f"{result.completed_runs}/{result.total_runs} done, stopped (budget or done for now)"
        print(f"[{instance.name}] {status}")
    return result


def run_full_protocol(
    instances: list[TSPInstance],
    checkpoint_dir: str,
    n_trials: int = 30,
    max_iter: int = 5000,
    n_workers: int | None = -1,
    time_budget_s: float | None = 8 * 3600,
    progress: bool = True,
) -> list[InstanceProgress]:
    """Session-level driver: walks `instances` in order, spending up to
    `time_budget_s` total across all of them, skipping any instance that's
    already fully checkpointed and moving to the next. Re-run this exact
    call at the start of every new Kaggle session -- it always resumes
    rather than restarting, and simply does less work (or none) once
    everything is done.
    """
    t_start = time.time()
    results = []
    for instance in instances:
        remaining_budget = None
        if time_budget_s is not None:
            remaining_budget = time_budget_s - (time.time() - t_start)
            if remaining_budget <= 0:
                if progress:
                    print(f"[{instance.name}] skipped this session -- time budget exhausted.")
                results.append(instance_progress(checkpoint_dir, instance, n_trials))
                continue
        prog = instance_progress(checkpoint_dir, instance, n_trials)
        if prog.done:
            if progress:
                print(f"[{instance.name}] already fully checkpointed ({prog.total_runs}/{prog.total_runs}) -- skipping.")
            results.append(prog)
            continue
        prog = run_ablation_study_checkpointed(
            instance,
            checkpoint_dir,
            n_trials=n_trials,
            max_iter=max_iter,
            n_workers=n_workers,
            time_budget_s=remaining_budget,
            progress=progress,
        )
        results.append(prog)

    if progress:
        n_done = sum(1 for r in results if r.done)
        print(f"\nSession summary: {n_done}/{len(results)} instances fully complete.")
        for r in results:
            if not r.done:
                print(f"  still remaining: {r.instance_name} ({r.completed_runs}/{r.total_runs})")
    return results


def load_checkpointed_results(checkpoint_dir: str, instance_names: list[str]) -> pd.DataFrame:
    """Combine all per-instance checkpoint CSVs into one DataFrame, with the
    seed-0 convergence histories attached the same way `run_trials` does
    (`df.attrs["histories"]`, keyed by instance name -> {algo_name: history})
    so existing plotting code (`plot_convergence`, `plot_ablation_bars`)
    works unchanged against partially- or fully-completed checkpoints."""
    frames = []
    all_histories = {}
    for name in instance_names:
        df = _load_completed(checkpoint_dir, name)
        if len(df):
            frames.append(df)
        histories = {}
        for algo_name, _ in ABLATION_CONDITIONS:
            hpath = _history_path(checkpoint_dir, name, algo_name)
            if os.path.exists(hpath):
                with open(hpath) as f:
                    histories[algo_name] = json.load(f)
        all_histories[name] = histories
    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    combined.attrs["histories_by_instance"] = all_histories
    return combined
