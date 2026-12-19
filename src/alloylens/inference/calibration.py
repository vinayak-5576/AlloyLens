"""Split-conformal prediction interval calibration (row-wise vs. group-aware)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _finite_sample_row_quantile(residuals: np.ndarray, alpha: float = 0.10) -> float:
    n = len(residuals)
    q_level = min(np.ceil((n + 1) * (1.0 - alpha)) / n, 1.0)
    return float(np.quantile(residuals, q_level, method="higher"))


def _group_weighted_quantile(
    residuals: np.ndarray,
    groups: pd.Series,
    alpha: float = 0.10,
) -> float:
    """Group-balanced split conformal quantile (each group carries total weight 1)."""
    tmp = pd.DataFrame({"g": groups.to_numpy(), "r": residuals})
    g_sizes = tmp.groupby("g")["r"].transform("count").to_numpy(dtype=float)
    n_groups = int(tmp["g"].nunique())
    weights = 1.0 / g_sizes

    order = np.argsort(residuals)
    r_sorted = residuals[order]
    w_sorted = weights[order]
    cdf = np.cumsum(w_sorted) / np.sum(w_sorted)

    target_level = min(((n_groups + 1) * (1.0 - alpha)) / n_groups, 1.0)
    idx = int(np.searchsorted(cdf, target_level, side="left"))
    idx = min(idx, len(r_sorted) - 1)
    return float(r_sorted[idx])


def _group_max_quantile(
    residuals: np.ndarray,
    groups: pd.Series,
    alpha: float = 0.10,
) -> float:
    """Conservative group-max conformal quantile over max residual per calibration group."""
    tmp = pd.DataFrame({"g": groups.to_numpy(), "r": residuals})
    g_max = tmp.groupby("g")["r"].max().to_numpy(dtype=float)
    n_groups = len(g_max)
    q_level = min(np.ceil((n_groups + 1) * (1.0 - alpha)) / n_groups, 1.0)
    return float(np.quantile(g_max, q_level, method="higher"))


def fit_conformal_calibrator(
    cal_df: pd.DataFrame,
    models: dict[str, Any],
    alpha: float = 0.10,
) -> dict[str, Any]:
    """Fit 90% split-conformal intervals strictly on the untouched calibration partition."""
    cal_groups = cal_df["group_id"]
    n_rows = int(len(cal_df))
    n_groups = int(cal_groups.nunique())

    cal_summary: dict[str, Any] = {
        "alpha": alpha,
        "nominal_coverage": round(1.0 - alpha, 4),
        "calibration_rows": n_rows,
        "calibration_groups": n_groups,
        "clusters_present": sorted(int(c) for c in cal_df["cluster_id"].unique()),
        "selected_method": "group_weighted",
        "selection_justification": (
            "Primary steel data contain repeated treatments within grade-chemistry groups (1 to 48 rows/group in cal). "
            "Row-wise conformal violates within-group exchangeability by overweighting large groups; group_max guarantees "
            "simultaneous all-treatment coverage but is inflated by single extreme residuals (e.g. +/-710 MPa for UTS). "
            "group_weighted assigns equal total weight (1.0) per calibration group with finite-sample (G+1)/G adjustment, "
            "targeting 90% group-balanced coverage with practical engineering widths."
        ),
        "targets": {},
    }

    for target, pipe in models.items():
        y_true = cal_df[target].to_numpy(dtype=float)
        y_pred = pipe.predict(cal_df)
        abs_res = np.abs(y_true - y_pred)

        q_row = _finite_sample_row_quantile(abs_res, alpha=alpha)
        q_gw = _group_weighted_quantile(abs_res, cal_groups, alpha=alpha)
        q_gmax = _group_max_quantile(abs_res, cal_groups, alpha=alpha)

        cal_summary["targets"][target] = {
            "cal_mae": round(float(np.mean(abs_res)), 4),
            "cal_median_abs_err": round(float(np.median(abs_res)), 4),
            "q_row_wise": round(q_row, 4),
            "q_group_weighted": round(q_gw, 4),
            "q_group_max": round(q_gmax, 4),
            "selected_half_width": round(q_gw, 4),
            "selected_full_width": round(2.0 * q_gw, 4),
        }

    return cal_summary


def evaluate_conformal_on_test(
    test_df: pd.DataFrame,
    models: dict[str, Any],
    cal_summary: dict[str, Any],
    test_dist_to_train: np.ndarray,
) -> dict[str, Any]:
    """Evaluate row-wise, group-weighted, and group-max intervals once on frozen test."""
    results: dict[str, Any] = {
        "test_rows": int(len(test_df)),
        "test_groups": int(test_df["group_id"].nunique()),
        "supported_clusters_test_rows": int((test_df["cluster_id"] != 11).sum()),
        "supported_clusters_test_groups": int(test_df.loc[test_df["cluster_id"] != 11, "group_id"].nunique()),
        "targets": {},
    }

    dist_masks = {
        "near_le_0.05": test_dist_to_train <= 0.05,
        "moderate_0.05_to_0.25": (test_dist_to_train > 0.05) & (test_dist_to_train <= 0.25),
        "distant_gt_0.25": test_dist_to_train > 0.25,
        "supported_clusters_0_to_10": (test_df["cluster_id"] != 11).to_numpy(),
    }

    for target, pipe in models.items():
        y_true = test_df[target].to_numpy(dtype=float)
        y_pred = pipe.predict(test_df)
        abs_res = np.abs(y_true - y_pred)
        t_cal = cal_summary["targets"][target]

        method_eval = {}
        for m_name, q_key in [
            ("row_wise", "q_row_wise"),
            ("group_weighted", "q_group_weighted"),
            ("group_max", "q_group_max"),
        ]:
            q = float(t_cal[q_key])
            covered = abs_res <= q
            tmp = pd.DataFrame({"g": test_df["group_id"].to_numpy(), "cov": covered.astype(float)})
            grp_cov = tmp.groupby("g")["cov"].mean()
            grp_all = tmp.groupby("g")["cov"].min()

            # Coverage by distance & supported clusters
            slice_cov = {}
            for sname, mask in dist_masks.items():
                if mask.any():
                    sub_tmp = pd.DataFrame(
                        {"g": test_df["group_id"].to_numpy()[mask], "cov": covered[mask].astype(float)}
                    )
                    slice_cov[sname] = {
                        "n_rows": int(mask.sum()),
                        "n_groups": int(sub_tmp["g"].nunique()),
                        "row_coverage": round(float(covered[mask].mean()), 4),
                        "group_mean_coverage": round(float(sub_tmp.groupby("g")["cov"].mean().mean()), 4),
                    }

            method_eval[m_name] = {
                "half_width": round(q, 4),
                "full_width": round(2.0 * q, 4),
                "row_coverage": round(float(covered.mean()), 4),
                "group_mean_coverage": round(float(grp_cov.mean()), 4),
                "group_simultaneous_coverage": round(float(grp_all.mean()), 4),
                "slices": slice_cov,
            }

        results["targets"][target] = method_eval

    return results
