"""Benchmark harness: run MPACO vs. BaselineACO across instances/seeds and
summarize results, with dark-themed plots (per project convention)."""
from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from .tsp_io import TSPInstance
from .aco import (
    MPACO,
    BaselineACO,
    MPACOOriginal,
    MPACOGap1Only,
    MPACOGap2Only,
    MPACOBothFixes,
    ACOParams,
)

# Registry so worker processes can look a factory up by name (factories
# themselves are module-level functions/classes and pickle fine, but we also
# accept a plain condition name string for convenience/robustness).
_FACTORY_BY_NAME = {
    "BaselineACO": BaselineACO,
    "MPACO": MPACO,
    "MPACOOriginal": MPACOOriginal,
    "MPACOGap1Only": MPACOGap1Only,
    "MPACOGap2Only": MPACOGap2Only,
    "MPACOBothFixes": MPACOBothFixes,
}


def _run_one(instance: TSPInstance, factory, algo_name: str, trial: int, max_iter: int, seed: int):
    """One independent (condition, seed) run -- the unit of parallelism.

    Must be a module-level function (not a closure/lambda) so it can be
    pickled and shipped to a worker process.

    IMPORTANT: pins this process's BLAS/OpenMP thread pools to 1 thread.
    Without this, each worker process's NumPy also tries to multi-thread
    its own linear-algebra calls, so n_workers processes x (BLAS's own
    thread count, often = cpu count) threads end up fighting over the
    same cores -- oversubscription that was measured to cause a ~36x
    slowdown on a real run (20000+s per run instead of the ~500s
    sequential, single-thread measurement). Parallelism here already
    comes entirely from running independent runs in separate processes;
    each process's own math should stay single-threaded.
    """
    try:
        from threadpoolctl import threadpool_limits
        _limiter = threadpool_limits(limits=1)
    except ImportError:
        _limiter = None

    params = ACOParams(max_iter=max_iter, seed=seed)
    solver = factory(instance, params)
    t0 = time.time()
    _, best_len, history = solver.run()
    elapsed = time.time() - t0

    if _limiter is not None:
        _limiter.unregister()
    row = {
        "instance": instance.name,
        "algorithm": algo_name,
        "trial": trial,
        "best_length": best_len,
        "time_s": elapsed,
    }
    return row, (algo_name if trial == 0 else None), history

DARK_STYLE = {
    "figure.facecolor": "#111318",
    "axes.facecolor": "#111318",
    "axes.edgecolor": "#5a5f6b",
    "axes.labelcolor": "#e6e6e6",
    "text.color": "#e6e6e6",
    "xtick.color": "#c7c9d1",
    "ytick.color": "#c7c9d1",
    "grid.color": "#2a2d36",
    "axes.grid": True,
    "grid.alpha": 0.4,
    "savefig.facecolor": "#111318",
}


DEFAULT_CONDITIONS = (("MPACO", MPACO), ("BaselineACO", BaselineACO))

# The five-condition factorial ablation design, shared with checkpoint.py so
# a resumed run always sees the exact same (name, factory) set.
ABLATION_CONDITIONS = (
    ("A: BaselineACO", BaselineACO),
    ("B: MPACOOriginal", MPACOOriginal),
    ("C: Gap1-only (Q-refine)", MPACOGap1Only),
    ("D: Gap2-only (soft fusion)", MPACOGap2Only),
    ("E: Both fixes", MPACOBothFixes),
)


def run_trials(
    instance: TSPInstance,
    n_trials: int = 10,
    max_iter: int = 300,
    base_seed: int = 0,
    conditions=DEFAULT_CONDITIONS,
    n_workers: int | None = None,
    progress: bool = False,
) -> pd.DataFrame:
    """Run each (name, factory) condition for n_trials seeds on `instance`.

    `conditions` defaults to (MPACO, BaselineACO) but can be any iterable of
    (label, factory) pairs -- e.g. the five-condition ablation set in
    `run_ablation_study` below.

    Each (condition, seed) pair is an independent run (its own solver
    instance, own RNG, no shared state), so they're embarrassingly
    parallel. Set `n_workers` to parallelize across CPU cores via a
    process pool:
      - n_workers=None (default): sequential, exactly as before.
      - n_workers=1: sequential too, but goes through the pool machinery
        (useful for testing the parallel path on a single core).
      - n_workers=N>1 or n_workers=-1 (use os.cpu_count()): runs up to N
        (condition, seed) pairs concurrently. Wall-clock speedup is
        roughly min(N, os.cpu_count(), total_runs), since CPU-bound work
        doesn't benefit from oversubscription.
    This only parallelizes *across* independent runs -- it does not change
    what any single run computes, so results (best_length etc.) are
    identical to the sequential path for the same seeds; only time_s and
    wall-clock duration differ.
    """
    tasks = []
    for algo_name, factory in conditions:
        for trial in range(n_trials):
            tasks.append((algo_name, factory, trial, base_seed + trial))

    rows = []
    histories = {}

    if not n_workers or n_workers == 1:
        for algo_name, factory, trial, seed in tasks:
            row, hist_key, history = _run_one(instance, factory, algo_name, trial, max_iter, seed)
            rows.append(row)
            if hist_key is not None:
                histories[hist_key] = history
            if progress:
                print(f"  [{row['instance']}] {algo_name} trial={trial} "
                      f"len={row['best_length']:.1f} ({row['time_s']:.1f}s)")
    else:
        workers = os.cpu_count() if n_workers in (-1, 0) else n_workers
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(_run_one, instance, factory, algo_name, trial, max_iter, seed): (algo_name, trial)
                for algo_name, factory, trial, seed in tasks
            }
            for fut in as_completed(futures):
                row, hist_key, history = fut.result()
                rows.append(row)
                if hist_key is not None:
                    histories[hist_key] = history
                if progress:
                    print(f"  [{row['instance']}] {row['algorithm']} trial={row['trial']} "
                          f"len={row['best_length']:.1f} ({row['time_s']:.1f}s)")

    df = pd.DataFrame(rows).sort_values(["algorithm", "trial"]).reset_index(drop=True)
    df.attrs["histories"] = histories  # seed-0 convergence curve per condition
    return df


def run_ablation_study(
    instance: TSPInstance,
    n_trials: int = 5,
    max_iter: int = 150,
    base_seed: int = 0,
    n_workers: int | None = None,
    progress: bool = False,
) -> pd.DataFrame:
    """The five-condition factorial design discussed with Hamed:

      A. BaselineACO     -- no alpha at all (the floor)
      B. MPACOOriginal   -- the paper, as published (frozen alpha, either/or gate)
      C. MPACOGap1Only   -- Phase 1: Q-learning-refined alpha, gate unchanged
      D. MPACOGap2Only   -- Phase 2: frozen alpha, soft multiplicative fusion
      E. MPACOBothFixes  -- Phase 3: both fixes together

    Comparing C and D against B isolates which fix (if either) helps;
    comparing E against C/D shows whether combining them compounds,
    cancels, or is redundant.
    """
    return run_trials(
        instance,
        n_trials=n_trials,
        max_iter=max_iter,
        base_seed=base_seed,
        conditions=ABLATION_CONDITIONS,
        n_workers=n_workers,
        progress=progress,
    )


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(["instance", "algorithm"])["best_length"]
        .agg(["mean", "std", "min"])
        .rename(columns={"mean": "mean_length", "std": "std_length", "min": "best_length"})
        .reset_index()
    )


_PALETTE = ["#4fd1c5", "#f6ad55", "#f56565", "#9f7aea", "#68d391", "#63b3ed"]


def plot_convergence(histories: dict[str, list[float]], title: str, out_path: str):
    import matplotlib.pyplot as plt

    with plt.rc_context(DARK_STYLE):
        fig, ax = plt.subplots(figsize=(8, 5))
        for color, (label, hist) in zip(_PALETTE, histories.items()):
            ax.plot(hist, label=label, color=color, linewidth=2)
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Best tour length")
        ax.set_title(title)
        ax.legend(facecolor="#1a1d24", edgecolor="none", labelcolor="#e6e6e6")
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)


def plot_ablation_bars(summary_df: pd.DataFrame, title: str, out_path: str):
    """Bar chart with error bars: mean tour length +/- std per condition.

    Expects the output of `summarize()` (columns: algorithm, mean_length,
    std_length, best_length) for a single instance -- the class-presentation
    chart for the 5-condition ablation study.
    """
    import matplotlib.pyplot as plt

    with plt.rc_context(DARK_STYLE):
        fig, ax = plt.subplots(figsize=(8, 5))
        labels = summary_df["algorithm"].tolist()
        means = summary_df["mean_length"].to_numpy()
        stds = summary_df["std_length"].fillna(0).to_numpy()
        colors = [_PALETTE[i % len(_PALETTE)] for i in range(len(labels))]
        ax.bar(labels, means, yerr=stds, color=colors, capsize=5, edgecolor="none")
        ax.set_ylabel("Mean best tour length (lower is better)")
        ax.set_title(title)
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)


def plot_tour(instance: TSPInstance, tour: np.ndarray, title: str, out_path: str):
    import matplotlib.pyplot as plt

    with plt.rc_context(DARK_STYLE):
        fig, ax = plt.subplots(figsize=(6, 6))
        pts = instance.coords[tour]
        pts = np.vstack([pts, pts[0]])
        ax.plot(pts[:, 0], pts[:, 1], "-o", color="#4fd1c5", markersize=3, linewidth=1.2)
        ax.set_title(title)
        ax.set_aspect("equal")
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
