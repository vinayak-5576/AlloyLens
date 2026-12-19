"""Model-compatible global and local feature explanations for AlloyLens."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.pipeline import Pipeline

from alloylens.config import BIRBILIS_ELEMENTS
from alloylens.features.descriptors import DESCRIPTOR_COLS, ROUTE_BINARY_COLS

CAUSAL_DISCLAIMER = (
    "Feature contributions reflect statistical model associations across correlated "
    "steel chemistry, processing, and descriptor variables, not causal metallurgical laws."
)


def _map_transformed_feature(feat_name: str) -> tuple[str, str]:
    """Map ColumnTransformer output name back to (original_feature, category)."""
    if feat_name.startswith("num__"):
        raw = feat_name[len("num__") :]
        if raw in BIRBILIS_ELEMENTS:
            return raw, "chemistry"
        if raw in ROUTE_BINARY_COLS:
            return raw, "processing"
        if raw in DESCRIPTOR_COLS:
            return raw, "descriptors"
        return raw, "other"
    if feat_name.startswith("cat__cluster_id_"):
        return "cluster_id", "processing"
    if feat_name.startswith("cat__quench_medium_"):
        return "quench_medium", "processing"
    if feat_name.startswith("cat__cooling_mode_"):
        return "cooling_mode", "processing"
    return feat_name, "other"


def _tree_ensemble_local_contribs(
    ensemble: ExtraTreesRegressor | RandomForestRegressor,
    x_row: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Exact Saabas tree-path decomposition for scikit-learn tree ensembles."""
    n_features = x_row.shape[0]
    total_contrib = np.zeros(n_features, dtype=float)
    base_sum = 0.0
    n_trees = len(ensemble.estimators_)

    for est in ensemble.estimators_:
        t = est.tree_
        node = 0
        base_sum += float(t.value[0, 0, 0])
        while t.children_left[node] != t.children_right[node]:
            feat = int(t.feature[node])
            thresh = float(t.threshold[node])
            parent_val = float(t.value[node, 0, 0])
            if x_row[feat] <= thresh:
                next_node = int(t.children_left[node])
            else:
                next_node = int(t.children_right[node])
            child_val = float(t.value[next_node, 0, 0])
            total_contrib[feat] += child_val - parent_val
            node = next_node

    return base_sum / n_trees, total_contrib / n_trees


def explain_local_prediction(
    pipe: Pipeline,
    row_df: pd.DataFrame,
    top_k: int = 8,
) -> dict[str, Any]:
    """Compute exact local feature contributions rolled up to original features."""
    x_sel = pipe.named_steps["select"].transform(row_df)
    x_prep = pipe.named_steps["prep"].transform(x_sel)
    feat_names = list(pipe.named_steps["prep"].get_feature_names_out())
    model = pipe.named_steps["model"]
    pred = float(model.predict(x_prep)[0])

    if isinstance(model, (ExtraTreesRegressor, RandomForestRegressor)):
        baseline, raw_contribs = _tree_ensemble_local_contribs(model, np.asarray(x_prep[0], dtype=float))
        method = "exact_tree_path_saabas"
    elif isinstance(model, xgb.XGBRegressor):
        booster = model.get_booster()
        dmat = xgb.DMatrix(np.asarray(x_prep, dtype=np.float32))
        shap_vals = booster.predict(dmat, pred_contribs=True)[0]
        raw_contribs = shap_vals[:-1].astype(float)
        baseline = float(shap_vals[-1])
        method = "exact_treeshap"
    else:
        raise TypeError(f"Unsupported model type for local tree explanation: {type(model)!r}")

    agg: dict[str, float] = defaultdict(float)
    cat_of: dict[str, str] = {}
    group_totals: dict[str, float] = defaultdict(float)

    for fname, val in zip(feat_names, raw_contribs):
        orig_name, grp = _map_transformed_feature(fname)
        agg[orig_name] += float(val)
        cat_of[orig_name] = grp
        group_totals[grp] += float(val)

    ranked = sorted(agg.items(), key=lambda kv: abs(kv[1]), reverse=True)
    top_features = [
        {
            "feature": name,
            "category": cat_of[name],
            "contribution": round(float(val), 4),
        }
        for name, val in ranked[:top_k]
    ]

    chemistry_contribs = [
        {"feature": n, "contribution": round(float(v), 4)}
        for n, v in ranked
        if cat_of[n] == "chemistry" and abs(v) > 1e-6
    ][:6]
    processing_contribs = [
        {"feature": n, "contribution": round(float(v), 4)}
        for n, v in ranked
        if cat_of[n] == "processing" and abs(v) > 1e-6
    ][:6]

    return {
        "method": method,
        "baseline_prediction": round(baseline, 4),
        "raw_prediction": round(pred, 4),
        "additivity_residual": round(abs((baseline + float(np.sum(raw_contribs))) - pred), 6),
        "category_net_contributions": {k: round(float(v), 4) for k, v in group_totals.items()},
        "top_contributions": top_features,
        "chemistry_contributions": chemistry_contribs,
        "processing_contributions": processing_contribs,
        "note": CAUSAL_DISCLAIMER,
    }


def compute_global_explanations(
    pipe: Pipeline,
    train_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute global original-feature mean |contribution| across training rows."""
    x_sel = pipe.named_steps["select"].transform(train_df)
    x_prep = pipe.named_steps["prep"].transform(x_sel)
    feat_names = list(pipe.named_steps["prep"].get_feature_names_out())
    model = pipe.named_steps["model"]

    if isinstance(model, xgb.XGBRegressor):
        dmat = xgb.DMatrix(np.asarray(x_prep, dtype=np.float32))
        contribs = model.get_booster().predict(dmat, pred_contribs=True)[:, :-1]
        method = "mean_abs_treeshap_on_train"
    elif isinstance(model, (ExtraTreesRegressor, RandomForestRegressor)):
        # Aggregate via path decomposition on deterministic 300-row stratified sample or full train
        rows = []
        arr = np.asarray(x_prep, dtype=float)
        for i in range(len(arr)):
            _, c = _tree_ensemble_local_contribs(model, arr[i])
            rows.append(c)
        contribs = np.vstack(rows)
        method = "mean_abs_tree_path_on_train"
    else:
        raise TypeError(f"Unsupported model type: {type(model)!r}")

    # Roll up transformed columns per row BEFORE taking mean(|contrib|) so one-hot cols combine properly
    orig_names = [_map_transformed_feature(fn)[0] for fn in feat_names]
    orig_cats = {_map_transformed_feature(fn)[0]: _map_transformed_feature(fn)[1] for fn in feat_names}
    unique_orig = list(dict.fromkeys(orig_names))
    col_indices = {u: [idx for idx, on in enumerate(orig_names) if on == u] for u in unique_orig}

    rolled = np.column_stack([contribs[:, col_indices[u]].sum(axis=1) for u in unique_orig])
    mean_abs = np.mean(np.abs(rolled), axis=0)
    total_abs = float(np.sum(mean_abs)) or 1.0

    ranked_idx = np.argsort(mean_abs)[::-1]
    global_list = [
        {
            "feature": unique_orig[i],
            "category": orig_cats[unique_orig[i]],
            "mean_abs_contribution": round(float(mean_abs[i]), 4),
            "share_pct": round(100.0 * float(mean_abs[i]) / total_abs, 2),
        }
        for i in ranked_idx
    ]

    cat_shares: dict[str, float] = defaultdict(float)
    for item in global_list:
        cat_shares[item["category"]] += item["share_pct"]

    return {
        "method": method,
        "category_importance_share_pct": {k: round(v, 2) for k, v in cat_shares.items()},
        "top_15_features": global_list[:15],
        "note": CAUSAL_DISCLAIMER,
    }
