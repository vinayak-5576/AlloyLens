"""Phase 2: Core ML training, grouped CV tuning, ablations, and frozen test evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from alloylens.config import (
    BIRBILIS_ELEMENTS,
    FIGURES_DIR,
    MANIFESTS_DIR,
    PROCESSED_DIR,
    RANDOM_SEED,
    REPORTS_DIR,
    ROOT_DIR,
    SPLITS_DIR,
)
from alloylens.features.descriptors import (
    DESCRIPTOR_DOCS,
    SteelFeatureSelector,
    get_feature_whitelist,
)
from alloylens.ingestion.provenance import sha256_file

ARTIFACTS_DIR = ROOT_DIR / "artifacts" / "models"
TARGETS = ["ys_mpa", "uts_mpa", "ductility_pct"]
TARGET_LABELS = {
    "ys_mpa": "Yield Strength (MPa)",
    "uts_mpa": "Ultimate Tensile Strength (MPa)",
    "ductility_pct": "Ductility (%)",
}
FEATURE_SETS = ["E1", "E2", "E3"]


def build_preprocessor(feature_set: str, scale_numeric: bool) -> ColumnTransformer:
    """Create train-only preprocessing ColumnTransformer for E1, E2, or E3."""
    spec = get_feature_whitelist(feature_set)
    num_cols = spec["numeric"] + spec["binary"]
    cat_cols = spec["categorical"]

    transformers = []
    if scale_numeric:
        transformers.append(("num", StandardScaler(), num_cols))
    else:
        transformers.append(("num", "passthrough", num_cols))

    if cat_cols:
        transformers.append(
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat_cols,
            )
        )

    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_pipeline(feature_set: str, model_family: str, params: dict[str, Any]) -> Pipeline:
    """Build end-to-end leakage-safe pipeline (whitelist selector -> preprocessor -> regressor)."""
    scale_num = model_family == "ridge"
    if model_family == "dummy":
        est = DummyRegressor(**params)
    elif model_family == "ridge":
        est = Ridge(**params)
    elif model_family == "random_forest":
        est = RandomForestRegressor(random_state=RANDOM_SEED, n_jobs=1, **params)
    elif model_family == "extra_trees":
        est = ExtraTreesRegressor(random_state=RANDOM_SEED, n_jobs=1, **params)
    elif model_family == "xgboost":
        est = XGBRegressor(
            random_state=RANDOM_SEED,
            n_jobs=4,
            tree_method="hist",
            verbosity=0,
            **params,
        )
    else:
        raise ValueError(f"Unknown model family: {model_family!r}")

    return Pipeline(
        steps=[
            ("select", SteelFeatureSelector(feature_set=feature_set)),
            ("prep", build_preprocessor(feature_set=feature_set, scale_numeric=scale_num)),
            ("model", est),
        ]
    )


def get_param_grid(model_family: str) -> list[dict[str, Any]]:
    """Compact deterministic hyperparameter grids tuned strictly inside training CV."""
    if model_family == "dummy":
        return [{"strategy": "mean"}]
    if model_family == "ridge":
        return [{"alpha": a} for a in (0.1, 1.0, 10.0, 50.0, 200.0)]
    if model_family == "random_forest":
        return [
            {"n_estimators": 200, "max_depth": md, "min_samples_leaf": msl, "max_features": mf}
            for md in (None, 16)
            for msl in (1, 3)
            for mf in ("sqrt", 0.6)
        ]
    if model_family == "extra_trees":
        return [
            {"n_estimators": 200, "max_depth": md, "min_samples_leaf": msl, "max_features": mf}
            for md in (None, 16)
            for msl in (1, 3)
            for mf in ("sqrt", 0.6)
        ]
    if model_family == "xgboost":
        return [
            {
                "n_estimators": 300,
                "max_depth": md,
                "learning_rate": lr,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "reg_lambda": rl,
            }
            for md in (4, 6)
            for lr in (0.04, 0.08)
            for rl in (1.0, 5.0)
        ]
    raise ValueError(f"Unknown model family: {model_family!r}")


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def evaluate_grouped_cv(
    train_df: pd.DataFrame,
    target_col: str,
    feature_set: str,
    model_family: str,
    params: dict[str, Any],
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[dict[str, Any], np.ndarray]:
    """Run deterministic grouped CV on identical folds and return summary + OOF predictions."""
    y = train_df[target_col].to_numpy(dtype=float)
    oof_pred = np.empty(len(train_df), dtype=float)
    fold_maes, fold_rmses, fold_r2s = [], [], []

    for tr_idx, va_idx in folds:
        pipe = build_pipeline(feature_set=feature_set, model_family=model_family, params=params)
        pipe.fit(train_df.iloc[tr_idx], y[tr_idx])
        pred = pipe.predict(train_df.iloc[va_idx])
        oof_pred[va_idx] = pred
        m = regression_metrics(y[va_idx], pred)
        fold_maes.append(m["mae"])
        fold_rmses.append(m["rmse"])
        fold_r2s.append(m["r2"])

    oof_m = regression_metrics(y, oof_pred)
    summary = {
        "cv_mae_mean": float(np.mean(fold_maes)),
        "cv_mae_std": float(np.std(fold_maes)),
        "cv_rmse_mean": float(np.mean(fold_rmses)),
        "cv_rmse_std": float(np.std(fold_rmses)),
        "cv_r2_mean": float(np.mean(fold_r2s)),
        "cv_r2_std": float(np.std(fold_r2s)),
        "oof_mae": oof_m["mae"],
        "oof_rmse": oof_m["rmse"],
        "oof_r2": oof_m["r2"],
    }
    return summary, oof_pred


def assign_near_chem_groups_within_df(
    df: pd.DataFrame,
    base_group_col: str,
    elem_cols: list[str],
    threshold_wt_pct: float,
) -> pd.Series:
    """Merge existing connected groups whenever any member compositions lie within L_inf <= threshold."""
    u = df.drop_duplicates(subset=[base_group_col] + elem_cols).reset_index(drop=True)
    arr = u[elem_cols].to_numpy(dtype=float)
    diff = np.abs(arr[:, None, :] - arr[None, :, :]).max(axis=2)

    grps = sorted(df[base_group_col].unique())
    g2i = {g: i for i, g in enumerate(grps)}
    parent = list(range(len(grps)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    u_g = u[base_group_col].to_numpy()
    ii, jj = np.where(diff <= threshold_wt_pct)
    for a, b in zip(ii, jj):
        union(g2i[u_g[a]], g2i[u_g[b]])

    mapping = {g: f"NC_{threshold_wt_pct:.2f}_{find(g2i[g]):03d}" for g in grps}
    return df[base_group_col].map(mapping)


def audit_physical_validity(
    ys_pred: np.ndarray,
    uts_pred: np.ndarray,
    duc_pred: np.ndarray,
    ref_df: pd.DataFrame,
) -> dict[str, Any]:
    """Check physical consistency of predictions without clipping."""
    ys_nonpos = int((ys_pred <= 0).sum())
    uts_nonpos = int((uts_pred <= 0).sum())
    duc_neg = int((duc_pred < 0).sum())
    ys_gt_uts_mask = ys_pred > uts_pred
    n_viol = int(ys_gt_uts_mask.sum())

    viol_examples = []
    for idx in np.where(ys_gt_uts_mask)[0][:15]:
        r = ref_df.iloc[idx]
        viol_examples.append(
            {
                "record_id": str(r["record_id"]),
                "grade_name_raw": str(r["grade_name_raw"]),
                "cluster_id": int(r["cluster_id"]),
                "ys_actual": float(r["ys_mpa"]),
                "uts_actual": float(r["uts_mpa"]),
                "ys_pred": round(float(ys_pred[idx]), 2),
                "uts_pred": round(float(uts_pred[idx]), 2),
                "pred_excess_ys_minus_uts": round(float(ys_pred[idx] - uts_pred[idx]), 2),
            }
        )

    return {
        "n_records": int(len(ref_df)),
        "ys_pred_le_0": ys_nonpos,
        "uts_pred_le_0": uts_nonpos,
        "ductility_pred_lt_0": duc_neg,
        "ys_pred_gt_uts_pred_count": n_viol,
        "ys_pred_gt_uts_pred_pct": round(100.0 * n_viol / max(len(ref_df), 1), 2),
        "ys_pred_gt_uts_examples": viol_examples,
    }


def make_phase2_plots(
    cv_df: pd.DataFrame,
    test_df: pd.DataFrame,
    test_preds: dict[str, np.ndarray],
    test_dist_to_train: np.ndarray,
    selected_models: dict[str, dict[str, Any]],
    per_cluster_errors: dict[str, dict[str, Any]],
    figures_dir: Path,
) -> list[str]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    created: list[str] = []

    # 1. Predicted vs Actual on Frozen Test Set (3 targets)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    c11_mask = (test_df["cluster_id"] == 11).to_numpy()
    for ax, target in zip(axes, TARGETS):
        y_true = test_df[target].to_numpy(dtype=float)
        y_pred = test_preds[target]
        m = regression_metrics(y_true, y_pred)
        sel = selected_models[target]

        ax.scatter(y_true[~c11_mask], y_pred[~c11_mask], s=20, alpha=0.72, color="#2b5c8f", label="Supported clusters (0-10)")
        if c11_mask.any():
            ax.scatter(y_true[c11_mask], y_pred[c11_mask], s=55, marker="D", color="#d95f02", label="Cluster 11 (2-group insufficient)")
        lo = min(y_true.min(), y_pred.min())
        hi = max(y_true.max(), y_pred.max())
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.1, label="y = x")
        ax.set_xlabel(f"Measured {TARGET_LABELS[target]}")
        ax.set_ylabel(f"Predicted {TARGET_LABELS[target]}")
        ax.set_title(
            f"{TARGET_LABELS[target]}\n{sel['model_family']} ({sel['feature_set']}) | "
            f"R²={m['r2']:.3f}, MAE={m['mae']:.1f}, RMSE={m['rmse']:.1f}",
            fontsize=10,
        )
        ax.legend(fontsize=8)
    fig.tight_layout()
    p1 = figures_dir / "phase2_pred_vs_actual.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    created.append(p1.name)

    # 2. Model & E1/E2/E3 Ablation Comparison (5-fold grouped CV RMSE)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    model_order = ["dummy", "ridge", "random_forest", "extra_trees", "xgboost"]
    for ax, target in zip(axes, TARGETS):
        sub = cv_df[cv_df["target"] == target]
        sns.barplot(
            data=sub,
            x="model_family",
            y="cv_rmse_mean",
            hue="feature_set",
            order=model_order,
            hue_order=["E1", "E2", "E3"],
            ax=ax,
        )
        ax.set_title(f"5-Fold Grouped CV RMSE: {TARGET_LABELS[target]}", fontsize=10)
        ax.set_xlabel("Model Family")
        ax.set_ylabel("CV Mean RMSE")
        ax.tick_params(axis="x", rotation=20)
        ax.legend(title="Ablation", fontsize=8)
    fig.tight_layout()
    p2 = figures_dir / "phase2_ablation_comparison.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    created.append(p2.name)

    # 3. Per-cluster MAE (UTS & YS) + Near vs Distant Chemistry Error
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    clusters_sorted = sorted(per_cluster_errors["uts_mpa"].keys(), key=int)
    ys_maes = [per_cluster_errors["ys_mpa"][c]["mae"] for c in clusters_sorted]
    uts_maes = [per_cluster_errors["uts_mpa"][c]["mae"] for c in clusters_sorted]
    x = np.arange(len(clusters_sorted))
    axes[0].bar(x - 0.18, ys_maes, width=0.36, label="YS MAE (MPa)", color="#3a7ca5")
    axes[0].bar(x + 0.18, uts_maes, width=0.36, label="UTS MAE (MPa)", color="#e07b39")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"C{c}*" if c == "11" else f"C{c}" for c in clusters_sorted])
    axes[0].set_xlabel("Cluster ID (*C11 = insufficient coverage, n=2 test)")
    axes[0].set_ylabel("Frozen Test MAE (MPa)")
    axes[0].set_title("Per-Cluster Test MAE (YS & UTS)")
    axes[0].legend(fontsize=8)

    bins = np.where(
        test_dist_to_train <= 0.05,
        "Near (<=0.05 wt%)",
        np.where(test_dist_to_train <= 0.25, "Moderate (0.05-0.25)", "Distant (>0.25 wt%)"),
    )
    bin_order = ["Near (<=0.05 wt%)", "Moderate (0.05-0.25)", "Distant (>0.25 wt%)"]
    dist_rows = []
    for b in bin_order:
        mask = bins == b
        if mask.any():
            for tgt in ["ys_mpa", "uts_mpa"]:
                err = np.abs(test_df[tgt].to_numpy()[mask] - test_preds[tgt][mask])
                dist_rows.append({"bin": b, "target": TARGET_LABELS[tgt], "mae": float(err.mean()), "n": int(mask.sum())})
    dist_df = pd.DataFrame(dist_rows)
    sns.barplot(data=dist_df, x="bin", y="mae", hue="target", order=bin_order, ax=axes[1])
    axes[1].set_xlabel("Nearest Training Composition L-inf Distance")
    axes[1].set_ylabel("Frozen Test MAE (MPa)")
    axes[1].set_title("Near vs. Distant Chemistry Test Error")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    p3 = figures_dir / "phase2_cluster_and_distance_errors.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    created.append(p3.name)

    return created


def run_phase2() -> dict[str, Any]:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    clean_path = PROCESSED_DIR / "steel_primary_clean.csv"
    manifest_path = SPLITS_DIR / "steel_primary_manifest.json"
    df = pd.read_csv(clean_path)

    # Verify frozen splits match manifest exactly; never regenerate splits
    with manifest_path.open("r", encoding="utf-8") as f:
        split_manifest = json.load(f)
    group_map = split_manifest["group_assignments"]
    assert (df["group_id"].map(group_map) == df["split"]).all(), "Split mismatch against frozen manifest!"

    # Calibration partition preserved untouched for Phase 3
    train_df = df[df["split"] == "train"].copy().reset_index(drop=True)
    test_df = df[df["split"] == "test"].copy().reset_index(drop=True)
    cal_count = int((df["split"] == "calibration").sum())

    # Identical 5-fold grouped CV splits on training data ONLY
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    folds = list(sgkf.split(train_df, train_df["cluster_id"], train_df["group_id"]))

    # Verify zero group overlap across CV folds
    for tr_i, va_i in folds:
        g_tr = set(train_df.iloc[tr_i]["group_id"])
        g_va = set(train_df.iloc[va_i]["group_id"])
        assert len(g_tr & g_va) == 0, "CV fold group leakage!"

    # 1. Run grouped CV model comparison and E1/E2/E3 ablations
    cv_rows = []
    best_by_target_fs: dict[tuple[str, str], dict[str, Any]] = {}
    best_oof_preds: dict[tuple[str, str], np.ndarray] = {}

    for target in TARGETS:
        for fs in FEATURE_SETS:
            best_rmse = np.inf
            best_entry = None
            best_oof = None
            for model_family in ["dummy", "ridge", "random_forest", "extra_trees", "xgboost"]:
                best_cfg_rmse = np.inf
                best_cfg_res = None
                best_cfg_params = None
                best_cfg_oof = None
                for params in get_param_grid(model_family):
                    res, oof = evaluate_grouped_cv(train_df, target, fs, model_family, params, folds)
                    if res["cv_rmse_mean"] < best_cfg_rmse:
                        best_cfg_rmse = res["cv_rmse_mean"]
                        best_cfg_res = res
                        best_cfg_params = params
                        best_cfg_oof = oof

                assert best_cfg_res is not None
                row = {
                    "target": target,
                    "feature_set": fs,
                    "model_family": model_family,
                    "best_params_json": json.dumps(best_cfg_params, sort_keys=True),
                    **best_cfg_res,
                }
                print(
                    f"[{target} | {fs} | {model_family}] CV RMSE={best_cfg_res['cv_rmse_mean']:.2f} "
                    f"R2={best_cfg_res['cv_r2_mean']:.3f}",
                    flush=True,
                )
                cv_rows.append(row)
                if best_cfg_rmse < best_rmse:
                    best_rmse = best_cfg_rmse
                    best_entry = {**row, "best_params": best_cfg_params}
                    best_oof = best_cfg_oof

            assert best_entry is not None and best_oof is not None
            best_by_target_fs[(target, fs)] = best_entry
            best_oof_preds[(target, fs)] = best_oof

    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(REPORTS_DIR / "phase2_cv_results.csv", index=False)

    # 2. Select winning (feature_set, model_family) per target strictly on training CV RMSE
    selected_models: dict[str, dict[str, Any]] = {}
    for target in TARGETS:
        candidates = [best_by_target_fs[(target, fs)] for fs in FEATURE_SETS]
        winner = min(candidates, key=lambda c: c["cv_rmse_mean"])
        selected_models[target] = winner

    # 3. Stricter near-chemistry sensitivity analysis within TRAIN ONLY
    train_nc_001 = assign_near_chem_groups_within_df(train_df, "group_id", BIRBILIS_ELEMENTS, 0.01)
    train_nc_005 = assign_near_chem_groups_within_df(train_df, "group_id", BIRBILIS_ELEMENTS, 0.05)

    folds_001 = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED).split(train_df, train_df["cluster_id"], train_nc_001))
    folds_005 = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED).split(train_df, train_df["cluster_id"], train_nc_005))

    sensitivity_results: dict[str, Any] = {
        "train_group_counts": {
            "primary_212_cg_in_train": int(train_df["group_id"].nunique()),
            "strict_linf_0_01_in_train": int(train_nc_001.nunique()),
            "strict_linf_0_05_in_train": int(train_nc_005.nunique()),
        },
        "by_target": {},
    }
    for target in TARGETS:
        sel = selected_models[target]
        res_001, _ = evaluate_grouped_cv(train_df, target, sel["feature_set"], sel["model_family"], sel["best_params"], folds_001)
        res_005, _ = evaluate_grouped_cv(train_df, target, sel["feature_set"], sel["model_family"], sel["best_params"], folds_005)
        sensitivity_results["by_target"][target] = {
            "selected_pipeline": f"{sel['model_family']} ({sel['feature_set']})",
            "primary_212_cg": {
                "cv_mae_mean": sel["cv_mae_mean"],
                "cv_mae_std": sel["cv_mae_std"],
                "cv_rmse_mean": sel["cv_rmse_mean"],
                "cv_rmse_std": sel["cv_rmse_std"],
                "cv_r2_mean": sel["cv_r2_mean"],
                "cv_r2_std": sel["cv_r2_std"],
            },
            "strict_linf_0_01": res_001,
            "strict_linf_0_05": res_005,
        }

    # 4. Fit winning models on full train_df & evaluate ONCE on frozen test_df
    test_preds: dict[str, np.ndarray] = {}
    test_metrics: dict[str, Any] = {}
    ablation_test_metrics: dict[str, Any] = {}
    per_cluster_errors: dict[str, dict[str, Any]] = {}
    train_importances: dict[str, list[dict[str, Any]]] = {}

    clean_sha = sha256_file(clean_path)
    manifest_sha = sha256_file(manifest_path)

    # Nearest training composition distance for every test row
    tr_chem = train_df[BIRBILIS_ELEMENTS].to_numpy(dtype=float)
    te_chem = test_df[BIRBILIS_ELEMENTS].to_numpy(dtype=float)
    test_dist_to_train = np.abs(te_chem[:, None, :] - tr_chem[None, :, :]).max(axis=2).min(axis=1)

    for target in TARGETS:
        # Also compute frozen CV-tuned E1/E2/E3 test comparison without re-tuning
        ablation_test_metrics[target] = {}
        for fs in FEATURE_SETS:
            cand = best_by_target_fs[(target, fs)]
            p_ab = build_pipeline(fs, cand["model_family"], cand["best_params"])
            p_ab.fit(train_df, train_df[target].to_numpy(dtype=float))
            ab_pred = p_ab.predict(test_df)
            ablation_test_metrics[target][fs] = {
                "model_family": cand["model_family"],
                "cv_rmse_mean": cand["cv_rmse_mean"],
                "cv_r2_mean": cand["cv_r2_mean"],
                "test": regression_metrics(test_df[target].to_numpy(dtype=float), ab_pred),
            }

        sel = selected_models[target]
        pipe = build_pipeline(sel["feature_set"], sel["model_family"], sel["best_params"])
        pipe.fit(train_df, train_df[target].to_numpy(dtype=float))
        pred = pipe.predict(test_df)
        test_preds[target] = pred
        y_te = test_df[target].to_numpy(dtype=float)

        overall_m = regression_metrics(y_te, pred)

        # Near vs distant chemistry breakdown on test
        bins = {
            "near_le_0.05": test_dist_to_train <= 0.05,
            "moderate_0.05_to_0.25": (test_dist_to_train > 0.05) & (test_dist_to_train <= 0.25),
            "distant_gt_0.25": test_dist_to_train > 0.25,
            "all_gt_0.05": test_dist_to_train > 0.05,
        }
        dist_breakdown = {}
        for bname, mask in bins.items():
            if mask.any():
                dist_breakdown[bname] = {
                    "n_rows": int(mask.sum()),
                    "n_groups": int(test_df.loc[mask, "group_id"].nunique()),
                    **regression_metrics(y_te[mask], pred[mask]),
                }

        # Per-cluster breakdown on test
        cl_err = {}
        for cl_id, grp in test_df.groupby("cluster_id"):
            idx = grp.index.to_numpy()
            cm = {
                "n_rows": int(len(grp)),
                "n_groups": int(grp["group_id"].nunique()),
                "mae": float(mean_absolute_error(y_te[idx], pred[idx])),
                "rmse": float(root_mean_squared_error(y_te[idx], pred[idx])),
                "insufficient_coverage_flag": bool(cl_id == 11),
            }
            if len(grp) >= 2 and np.std(y_te[idx]) > 0:
                cm["r2"] = float(r2_score(y_te[idx], pred[idx]))
            cl_err[str(int(cl_id))] = cm
        per_cluster_errors[target] = cl_err

        test_metrics[target] = {
            "selected_feature_set": sel["feature_set"],
            "selected_model_family": sel["model_family"],
            "selected_params": sel["best_params"],
            "cv_metrics": {
                "cv_mae_mean": sel["cv_mae_mean"],
                "cv_mae_std": sel["cv_mae_std"],
                "cv_rmse_mean": sel["cv_rmse_mean"],
                "cv_rmse_std": sel["cv_rmse_std"],
                "cv_r2_mean": sel["cv_r2_mean"],
                "cv_r2_std": sel["cv_r2_std"],
                "oof_mae": sel["oof_mae"],
                "oof_rmse": sel["oof_rmse"],
                "oof_r2": sel["oof_r2"],
            },
            "test_overall": {
                "n_rows": int(len(test_df)),
                "n_groups": int(test_df["group_id"].nunique()),
                **overall_m,
            },
            "test_by_chemistry_distance": dist_breakdown,
        }

        # Train-only permutation importance on fold 0 validation (leakage-free)
        tr0, va0 = folds[0]
        p_imp = build_pipeline(sel["feature_set"], sel["model_family"], sel["best_params"])
        p_imp.fit(train_df.iloc[tr0], train_df.iloc[tr0][target].to_numpy(dtype=float))
        raw_cols = list(train_df.columns)
        # Compute permutation importance on transformed feature matrix of validation fold 0
        X_va0_sel = p_imp.named_steps["select"].transform(train_df.iloc[va0])
        X_va0_prep = p_imp.named_steps["prep"].transform(X_va0_sel)
        feat_names = list(p_imp.named_steps["prep"].get_feature_names_out())
        perm = permutation_importance(
            p_imp.named_steps["model"],
            X_va0_prep,
            train_df.iloc[va0][target].to_numpy(dtype=float),
            n_repeats=10,
            random_state=RANDOM_SEED,
            scoring="neg_root_mean_squared_error",
        )
        order = np.argsort(perm.importances_mean)[::-1][:12]
        train_importances[target] = [
            {
                "feature": feat_names[i],
                "importance_rmse_drop": round(float(perm.importances_mean[i]), 3),
                "std": round(float(perm.importances_std[i]), 3),
            }
            for i in order
        ]

        # Save reproducible artifact + metadata
        model_id = f"steel_{target}_v1"
        artifact_path = ARTIFACTS_DIR / f"{model_id}.joblib"
        joblib.dump(pipe, artifact_path)

        meta = {
            "model_id": model_id,
            "model_version": "1.0.0-phase2",
            "target": target,
            "target_unit": "MPa" if target != "ductility_pct" else "%",
            "dataset_id": "birbilis_steel_2025",
            "dataset_clean_sha256": clean_sha,
            "split_manifest_sha256": manifest_sha,
            "split_counts": {"train_rows": len(train_df), "calibration_rows_untouched": cal_count, "test_rows": len(test_df)},
            "feature_set": sel["feature_set"],
            "feature_whitelist": get_feature_whitelist(sel["feature_set"]),
            "model_family": sel["model_family"],
            "hyperparameters": sel["best_params"],
            "cv_metrics": test_metrics[target]["cv_metrics"],
            "test_metrics": test_metrics[target]["test_overall"],
            "artifact_path": str(artifact_path.relative_to(ROOT_DIR)).replace("\\", "/"),
            "limitations": [
                "Cluster 11 has only 2 connected groups across the dataset (0 in calibration) and is insufficiently supported.",
                "Trained on deduplicated literature/handbook records; excludes creep, fatigue, and HEA domains.",
                "Unclipped independent target predictions; intervals require Phase 3 conformal calibration.",
            ],
        }
        with (ARTIFACTS_DIR / f"{model_id}_meta.json").open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    # 5. Physical validity audit (OOF on train and on frozen test)
    oof_ys = best_oof_preds[("ys_mpa", selected_models["ys_mpa"]["feature_set"])]
    oof_uts = best_oof_preds[("uts_mpa", selected_models["uts_mpa"]["feature_set"])]
    oof_duc = best_oof_preds[("ductility_pct", selected_models["ductility_pct"]["feature_set"])]
    physical_validity = {
        "train_cv_oof": audit_physical_validity(oof_ys, oof_uts, oof_duc, train_df),
        "frozen_test": audit_physical_validity(
            test_preds["ys_mpa"], test_preds["uts_mpa"], test_preds["ductility_pct"], test_df
        ),
    }

    # 6. Plots
    plots = make_phase2_plots(
        cv_df, test_df, test_preds, test_dist_to_train, selected_models, per_cluster_errors, FIGURES_DIR
    )

    # Save test predictions table for inspection
    pred_out = test_df[["record_id", "group_id", "grade_name_raw", "cluster_id", "ys_mpa", "uts_mpa", "ductility_pct"]].copy()
    pred_out["ys_pred"] = test_preds["ys_mpa"]
    pred_out["uts_pred"] = test_preds["uts_mpa"]
    pred_out["ductility_pred"] = test_preds["ductility_pct"]
    pred_out["nearest_train_linf_wt_pct"] = test_dist_to_train
    pred_out.to_csv(REPORTS_DIR / "phase2_test_predictions.csv", index=False)

    evaluation = {
        "split_integrity": {
            "train_rows": int(len(train_df)),
            "train_groups": int(train_df["group_id"].nunique()),
            "calibration_rows_preserved_untouched": cal_count,
            "test_rows": int(len(test_df)),
            "test_groups": int(test_df["group_id"].nunique()),
        },
        "selected_models": test_metrics,
        "ablation_frozen_comparison": ablation_test_metrics,
        "per_cluster_test_errors": per_cluster_errors,
        "near_chemistry_cv_sensitivity": sensitivity_results,
        "physical_validity": physical_validity,
        "train_fold0_permutation_importance": train_importances,
        "descriptor_documentation": DESCRIPTOR_DOCS,
        "generated_plots": plots,
    }
    with (REPORTS_DIR / "phase2_evaluation.json").open("w", encoding="utf-8") as f:
        json.dump(evaluation, f, indent=2)

    print("Phase 2 complete.")
    for t in TARGETS:
        tm = test_metrics[t]
        print(
            f"  {t}: {tm['selected_model_family']} ({tm['selected_feature_set']}) | "
            f"CV RMSE={tm['cv_metrics']['cv_rmse_mean']:.2f}±{tm['cv_metrics']['cv_rmse_std']:.2f}, R²={tm['cv_metrics']['cv_r2_mean']:.3f} | "
            f"TEST MAE={tm['test_overall']['mae']:.2f}, RMSE={tm['test_overall']['rmse']:.2f}, R²={tm['test_overall']['r2']:.3f}"
        )
    print(f"Physical validity (test YS_pred > UTS_pred): {physical_validity['frozen_test']['ys_pred_gt_uts_pred_count']}/{len(test_df)}")
    return evaluation


if __name__ == "__main__":
    run_phase2()
