"""Multi-objective Pareto dominance utilities."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def is_dominated_max(point: np.ndarray, others: np.ndarray) -> bool:
    """Return True if any row in `others` strictly Pareto-dominates `point` (maximization)."""
    ge_all = np.all(others >= point[None, :], axis=1)
    gt_any = np.any(others > point[None, :], axis=1)
    return bool(np.any(ge_all & gt_any))


def compute_pareto_ranks(
    records: list[dict],
    objective_keys: Sequence[str] = ("uts_mpa", "ductility_pct"),
) -> list[int]:
    """Compute 1-based non-dominated Pareto front ranks (1 = Pareto-optimal) for maximization."""
    n = len(records)
    if n == 0:
        return []

    mat = np.array([[float(r[k]) for k in objective_keys] for r in records], dtype=float)
    ranks = [0] * n
    remaining = list(range(n))
    current_rank = 1

    while remaining:
        sub = mat[remaining]
        front_indices = []
        for pos, orig_idx in enumerate(remaining):
            if not is_dominated_max(mat[orig_idx], sub):
                front_indices.append(orig_idx)
        for idx in front_indices:
            ranks[idx] = current_rank
        front_set = set(front_indices)
        remaining = [idx for idx in remaining if idx not in front_set]
        current_rank += 1

    return ranks
