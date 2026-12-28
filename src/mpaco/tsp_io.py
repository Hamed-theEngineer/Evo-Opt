"""Loading TSP instances and computing distance matrices.

Supports:
  - Real TSPLIB .tsp files (EUC_2D, ATT pseudo-Euclidean, and CEIL_2D edge
    weight types -- covers all but two of the paper's 15 TSPLIB instances;
    see KNOWN_OPTIMAL_TSPLIB for exactly which instances and their
    published optimal tour lengths, Table 1 of the paper).
  - Synthetic random Euclidean instances, for quick experimentation and
    for approximating the paper's "ArtTSP"-style large, irregular instances
    without needing the original (unavailable-offline) image-derived data.

IMPORTANT: earlier versions of this module always used plain Euclidean
distance regardless of a file's declared EDGE_WEIGHT_TYPE. That silently
produced wrong distances (and therefore non-comparable tour lengths)
for att532, which TSPLIB declares as ATT (pseudo-Euclidean), not EUC_2D.
Fixed below -- distance_matrix() now dispatches on edge_weight_type.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
import numpy as np

# The paper's Table 1 (15 TSPLIB instances) and Table 2's "best known (LKH)"
# column, keyed by lowercase instance name, exactly as reported in the paper
# -- used to compute the same "error rate vs. best-known" metric the paper
# reports, rather than an arbitrary baseline.
KNOWN_OPTIMAL_TSPLIB: dict[str, float] = {
    "lin318": 42029,
    "pcb442": 50778,
    "att532": 27686,
    "rat783": 8806,
    "pr1002": 259045,
    "u1817": 57201,
    "pr2392": 378032,
    "fl3795": 28772,
    "fnl4461": 182566,
    "rl5915": 565530,
    "pla7397": 23260728,
    "rl11849": 923288,
    "usa13509": 19982859,
    "d15112": 1573084,
    "d18512": 645238,
}


@dataclass
class TSPInstance:
    name: str
    coords: np.ndarray  # shape (n, 2)
    edge_weight_type: str = "EUC_2D"
    dist: np.ndarray = field(default=None)  # shape (n, n), filled lazily
    optimal: float | None = None  # known optimal / best-known tour length, if any

    @property
    def n(self) -> int:
        return len(self.coords)

    def distance_matrix(self) -> np.ndarray:
        if self.dist is not None:
            return self.dist
        diff = self.coords[:, None, :] - self.coords[None, :, :]
        euclid = np.sqrt((diff ** 2).sum(axis=-1))

        ewt = self.edge_weight_type.upper()
        if ewt == "EUC_2D":
            self.dist = euclid
        elif ewt == "CEIL_2D":
            self.dist = np.ceil(euclid)
        elif ewt == "ATT":
            # TSPLIB's ATT pseudo-Euclidean distance (used by att48, att532):
            # rij = sqrt(((xi-xj)^2+(yi-yj)^2)/10); dij = ceil(rij) if that
            # rounds up past rij, else nint(rij)+1 -- i.e. the TSPLIB spec's
            # "round to nearest, then +1 unless it rounded down".
            r = euclid / np.sqrt(10.0)
            t = np.round(r)
            self.dist = np.where(t < r, t + 1, t)
        else:
            raise NotImplementedError(
                f"EDGE_WEIGHT_TYPE {self.edge_weight_type!r} is not supported yet "
                "(only EUC_2D, CEIL_2D, ATT). Add it to TSPInstance.distance_matrix "
                "before using this instance -- do not silently fall back to "
                "plain Euclidean distance, it will silently invalidate any "
                "comparison against the paper's reported tour lengths."
            )
        return self.dist

    def tour_length(self, tour: np.ndarray) -> float:
        d = self.distance_matrix()
        return float(d[tour, np.roll(tour, -1)].sum())

    def error_rate(self, length: float) -> float | None:
        """Percent above self.optimal, matching the paper's Table 1 metric."""
        if self.optimal is None:
            return None
        return 100.0 * (length - self.optimal) / self.optimal


def load_tsplib(path: str) -> TSPInstance:
    """Parse a TSPLIB .tsp file (EUC_2D, CEIL_2D or ATT) into a TSPInstance.

    Attaches the published optimal tour length automatically when the
    file's NAME matches one of the paper's 15 TSPLIB instances
    (KNOWN_OPTIMAL_TSPLIB), so error_rate() is directly comparable to the
    paper's own Table 1.
    """
    name = "unknown"
    edge_weight_type = "EUC_2D"
    coords = []
    in_coord_section = False
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if line.startswith("NAME"):
                name = line.split(":", 1)[1].strip()
            elif line.startswith("EDGE_WEIGHT_TYPE"):
                edge_weight_type = line.split(":", 1)[1].strip()
            elif line.startswith("NODE_COORD_SECTION"):
                in_coord_section = True
                continue
            elif line.startswith("EOF") or line == "":
                if in_coord_section and line.startswith("EOF"):
                    break
                continue
            elif in_coord_section:
                parts = re.split(r"\s+", line)
                if len(parts) >= 3:
                    coords.append((float(parts[1]), float(parts[2])))
    if not coords:
        raise ValueError(f"No NODE_COORD_SECTION found or empty in {path}")

    optimal = KNOWN_OPTIMAL_TSPLIB.get(name.lower())
    return TSPInstance(
        name=name, coords=np.array(coords), edge_weight_type=edge_weight_type, optimal=optimal
    )


def random_euclidean_instance(n: int, seed: int = 0, clustered: bool = False) -> TSPInstance:
    """Generate a synthetic random (optionally clustered) Euclidean TSP instance.

    For quick iteration/smoke-testing only -- NOT a substitute for the real
    TSPLIB/ArtTSP benchmarks the paper reports on. See docs/benchmarks.md
    for which real instances to use for any result meant to be comparable
    to the paper.
    """
    rng = np.random.default_rng(seed)
    if not clustered:
        coords = rng.uniform(0, 1000, size=(n, 2))
    else:
        n_clusters = max(3, n // 200)
        centers = rng.uniform(100, 900, size=(n_clusters, 2))
        assign = rng.integers(0, n_clusters, size=n)
        spread = rng.uniform(20, 80, size=n_clusters)[assign]
        coords = centers[assign] + rng.normal(0, 1, size=(n, 2)) * spread[:, None]
        coords = np.clip(coords, 0, 1000)
    return TSPInstance(name=f"rand{n}_seed{seed}", coords=coords, edge_weight_type="EUC_2D")
