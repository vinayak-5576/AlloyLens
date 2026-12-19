"""Deterministic leakage-resistant grouped train/calibration/test splitters."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

from alloylens.config import RANDOM_SEED

SPLIT_RATIOS = {"train": 0.70, "calibration": 0.15, "test": 0.15}
SPLIT_NAMES = ("train", "calibration", "test")


def make_grouped_splits(
    df: pd.DataFrame,
    group_col: str,
    target_col: str,
    strata_col: str | None = None,
    ratios: dict[str, float] | None = None,
    seed: int = RANDOM_SEED,
) -> pd.Series:
    """Assign each unique group_id deterministically to train/calibration/test.

    Uses greedy multi-objective balancing across row counts, target quartile bins,
    and optional categorical strata (e.g. processing cluster or steel subfamily)
    while guaranteeing zero group overlap across splits.
    """
    ratios = ratios or SPLIT_RATIOS
    rng = np.random.default_rng(seed)
    total_rows = len(df)

    # Target quartile bins per row for coarse stratification
    q_bins = pd.qcut(df[target_col].rank(method="first"), q=4, labels=[0, 1, 2, 3]).astype(int)

    groups_meta = []
    for gid, grp in df.groupby(group_col, sort=True):
        q_counts = np.bincount(q_bins.loc[grp.index].to_numpy(), minlength=4).astype(float)
        strata_counts = (
            grp[strata_col].value_counts().to_dict() if strata_col is not None else {}
        )
        groups_meta.append(
            {
                "group_id": gid,
                "n_rows": len(grp),
                "q_counts": q_counts,
                "strata_counts": strata_counts,
                "tie": float(rng.random()),
            }
        )

    # Sort larger groups first (with deterministic tie-break) so big groups anchor balance early
    groups_meta.sort(key=lambda g: (-g["n_rows"], g["tie"]))

    all_strata = sorted(df[strata_col].unique()) if strata_col is not None else []
    total_strata = (
        df[strata_col].value_counts().to_dict() if strata_col is not None else {}
    )
    total_strata_groups = (
        df.groupby(strata_col)[group_col].nunique().to_dict() if strata_col is not None else {}
    )
    total_q = np.bincount(q_bins.to_numpy(), minlength=4).astype(float)

    split_rows = {s: 0 for s in SPLIT_NAMES}
    split_q = {s: np.zeros(4, dtype=float) for s in SPLIT_NAMES}
    split_strata = {s: {k: 0 for k in all_strata} for s in SPLIT_NAMES}
    split_strata_groups = {s: {k: 0 for k in all_strata} for s in SPLIT_NAMES}
    remaining_strata_groups = dict(total_strata_groups)
    group_to_split: dict[Any, str] = {}

    for g in groups_meta:
        # Check if any multi-group stratum (>=3 groups) needs a mandatory empty-split fill
        eligible_splits = list(SPLIT_NAMES)
        if strata_col is not None:
            for st_val in g["strata_counts"]:
                if total_strata_groups.get(st_val, 0) >= 3:
                    empty_splits = [s for s in SPLIT_NAMES if split_strata_groups[s][st_val] == 0]
                    if empty_splits and remaining_strata_groups[st_val] <= len(empty_splits):
                        narrowed = [s for s in eligible_splits if s in empty_splits]
                        if narrowed:
                            eligible_splits = narrowed

        best_split = None
        best_score = np.inf
        n = g["n_rows"]
        for s in eligible_splits:
            # Compute global squared error across all 3 splits if g is placed in split s
            row_err = 0.0
            q_err = 0.0
            st_err = 0.0
            for k in SPLIT_NAMES:
                rk = ratios[k]
                add_n = n if k == s else 0
                row_err += ((split_rows[k] + add_n) / total_rows - rk) ** 2

                for qi in range(4):
                    if total_q[qi] > 0:
                        add_q = g["q_counts"][qi] if k == s else 0.0
                        q_err += ((split_q[k][qi] + add_q) / total_q[qi] - rk) ** 2

                if strata_col is not None:
                    for st_val in all_strata:
                        tot_st = total_strata.get(st_val, 1)
                        add_st = g["strata_counts"].get(st_val, 0) if k == s else 0
                        st_err += ((split_strata[k][st_val] + add_st) / tot_st - rk) ** 2

            score = 10.0 * row_err + 1.0 * q_err + 1.0 * st_err
            if score < best_score:
                best_score = score
                best_split = s

        assert best_split is not None
        group_to_split[g["group_id"]] = best_split
        split_rows[best_split] += n
        split_q[best_split] += g["q_counts"]
        for st_val, cnt in g["strata_counts"].items():
            split_strata[best_split][st_val] += cnt
            split_strata_groups[best_split][st_val] += 1
            remaining_strata_groups[st_val] -= 1

    return df[group_col].map(group_to_split).rename("split")


def evaluate_split_coverage(
    df: pd.DataFrame,
    split_col: str,
    group_col: str,
    target_cols: Sequence[str],
    elem_cols: Sequence[str],
    strata_col: str | None = None,
) -> dict[str, Any]:
    """Verify zero group leakage and compute row, group, target, strata, and near-chem coverage."""
    split_groups = {
        s: set(df.loc[df[split_col] == s, group_col].unique()) for s in SPLIT_NAMES
    }
    overlaps = {
        "train_vs_calibration": len(split_groups["train"] & split_groups["calibration"]),
        "train_vs_test": len(split_groups["train"] & split_groups["test"]),
        "calibration_vs_test": len(split_groups["calibration"] & split_groups["test"]),
    }

    per_split: dict[str, Any] = {}
    for s in SPLIT_NAMES:
        sub = df[df[split_col] == s]
        t_stats = {}
        for t in target_cols:
            t_stats[t] = {
                "mean": round(float(sub[t].mean()), 3),
                "median": round(float(sub[t].median()), 3),
                "min": round(float(sub[t].min()), 3),
                "max": round(float(sub[t].max()), 3),
            }
        per_split[s] = {
            "rows": int(len(sub)),
            "row_pct": round(100.0 * len(sub) / len(df), 2),
            "groups": int(sub[group_col].nunique()),
            "group_pct": round(100.0 * sub[group_col].nunique() / df[group_col].nunique(), 2),
            "target_stats": t_stats,
        }

    strata_coverage: dict[str, Any] = {}
    if strata_col is not None:
        for val, grp in df.groupby(strata_col):
            by_s = {}
            for s in SPLIT_NAMES:
                ss = grp[grp[split_col] == s]
                by_s[s] = {"rows": int(len(ss)), "groups": int(ss[group_col].nunique())}
            n_grps_total = int(grp[group_col].nunique())
            missing_splits = [s for s in SPLIT_NAMES if by_s[s]["rows"] == 0]
            strata_coverage[str(val)] = {
                "total_rows": int(len(grp)),
                "total_groups": n_grps_total,
                "splits": by_s,
                "missing_from_splits": missing_splits,
                "insufficient_coverage_flag": bool(n_grps_total < 3 or len(missing_splits) > 0),
            }

    # Cross-split near-identical chemistry check (train vs cal/test)
    u = df.drop_duplicates(subset=list(elem_cols) + [split_col, group_col]).reset_index(drop=True)
    tr = u[u[split_col] == "train"][list(elem_cols)].to_numpy(float)
    cross_near: dict[str, Any] = {}
    for eval_s in ("calibration", "test"):
        ev = u[u[split_col] == eval_s][list(elem_cols)].to_numpy(float)
        if len(tr) > 0 and len(ev) > 0:
            dmin = np.abs(ev[:, None, :] - tr[None, :, :]).max(axis=2).min(axis=1)
            cross_near[f"train_vs_{eval_s}"] = {
                "unique_eval_chems": int(len(ev)),
                "within_0_01_wt_pct": int((dmin <= 0.01).sum()),
                "within_0_05_wt_pct": int((dmin <= 0.05).sum()),
                "within_0_10_wt_pct": int((dmin <= 0.10).sum()),
                "min_linf_wt_pct": round(float(dmin.min()), 5),
                "median_linf_wt_pct": round(float(np.median(dmin)), 5),
            }

    return {
        "total_rows": int(len(df)),
        "total_groups": int(df[group_col].nunique()),
        "group_overlaps": overlaps,
        "per_split": per_split,
        "strata_coverage": strata_coverage,
        "cross_split_near_identical_chemistry": cross_near,
    }
