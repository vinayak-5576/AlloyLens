"""Phase 5A: Creep Rupture Life Engine (training, calibration, OOD, inference, scenario explorer)."""

from __future__ import annotations

import json
import time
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
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from alloylens.config import CREEP_ELEMENTS, FIGURES_DIR, PROCESSED_DIR, RANDOM_SEED, REPORTS_DIR, ROOT_DIR, SPLITS_DIR
from alloylens.durability.creep_features import (
    CREEP_BINARY_COLS,
    CREEP_DESCRIPTOR_COLS,
    CREEP_HT_CAT_COLS,
    CREEP_HT_NUMERIC_COLS,
    CREEP_LOADING_COLS,
    CreepFeatureSelector,
    EmpiricalStressTempBaseline,
    LMPResidualHybridRegressor,
    LarsonMillerBaseline,
)
from alloylens.ingestion.creep import classify_creep_subfamily
from alloylens.ingestion.provenance import sha256_file
from alloylens.inference.calibration import (
    _finite_sample_row_quantile,
    _group_max_quantile,
    _group_weighted_quantile,
)

DURABILITY_DIR = ROOT_DIR / "artifacts" / "durability"

CREEP_SCREENING_DISCLAIMER = (
    "Empirical creep rupture screening under constant uniaxial applied material stress (MPa) and "
    "temperature (K) for 2.25Cr and 9-12 wt.% Cr ferritic steels. Applied stress is NOT external pressure. "
    "Source data contain no censoring/runout flags (failure-only analysis). Not certified design life, "
    "remaining useful life (RUL), or predictive maintenance."
)


class CreepValidationError(ValueError):
    """Raised when creep inference inputs violate units, bounds, or sentinel rules."""


def build_creep_preprocessor(scale_numeric: bool = False) -> ColumnTransformer:
    num_cols = (
        list(CREEP_ELEMENTS)
        + list(CREEP_HT_NUMERIC_COLS)
        + list(CREEP_LOADING_COLS)
        + list(CREEP_DESCRIPTOR_COLS)
        + list(CREEP_BINARY_COLS)
    )
    num_steps: list[tuple[str, Any]] = [("imp", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("sc", StandardScaler()))
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(CREEP_HT_CAT_COLS)),
        ],
        remainder="drop",
    )


def build_creep_pipeline(model_family: str, params: dict[str, Any]) -> Pipeline | Any:
    if model_family == "dummy":
        return Pipeline([("sel", CreepFeatureSelector()), ("prep", build_creep_preprocessor()), ("model", DummyRegressor(**params))])
    if model_family == "empirical_stress_temp":
        return EmpiricalStressTempBaseline(**params)
    if model_family == "larson_miller_linear":
        return LarsonMillerBaseline(**params)
    if model_family == "random_forest":
        est = RandomForestRegressor(random_state=RANDOM_SEED, n_jobs=1, **params)
        return Pipeline([("sel", CreepFeatureSelector()), ("prep", build_creep_preprocessor()), ("model", est)])
    if model_family == "extra_trees":
        est = ExtraTreesRegressor(random_state=RANDOM_SEED, n_jobs=1, **params)
        return Pipeline([("sel", CreepFeatureSelector()), ("prep", build_creep_preprocessor()), ("model", est)])
    if model_family == "xgboost":
        est = XGBRegressor(random_state=RANDOM_SEED, n_jobs=4, tree_method="hist", verbosity=0, **params)
        return Pipeline([("sel", CreepFeatureSelector()), ("prep", build_creep_preprocessor()), ("model", est)])
    if model_family == "lmp_residual_hybrid_et":
        lmp_alpha = params.get("lmp_alpha", 1.0)
        et_params = {k: v for k, v in params.items() if k != "lmp_alpha"}
        resid_pipe = Pipeline([
            ("sel", CreepFeatureSelector()),
            ("prep", build_creep_preprocessor()),
            ("model", ExtraTreesRegressor(random_state=RANDOM_SEED, n_jobs=1, **et_params)),
        ])
        return LMPResidualHybridRegressor(residual_pipeline=resid_pipe, lmp_alpha=lmp_alpha)
    if model_family == "lmp_residual_hybrid_xgb":
        lmp_alpha = params.get("lmp_alpha", 1.0)
        xgb_params = {k: v for k, v in params.items() if k != "lmp_alpha"}
        resid_pipe = Pipeline([
            ("sel", CreepFeatureSelector()),
            ("prep", build_creep_preprocessor()),
            ("model", XGBRegressor(random_state=RANDOM_SEED, n_jobs=4, tree_method="hist", verbosity=0, **xgb_params)),
        ])
        return LMPResidualHybridRegressor(residual_pipeline=resid_pipe, lmp_alpha=lmp_alpha)
    raise ValueError(f"Unknown creep model_family: {model_family!r}")


def get_creep_param_grid(model_family: str) -> list[dict[str, Any]]:
    if model_family == "dummy":
        return [{"strategy": "mean"}]
    if model_family in ("empirical_stress_temp", "larson_miller_linear"):
        return [{"alpha": a} for a in (0.1, 1.0, 10.0, 50.0)]
    if model_family in ("random_forest", "extra_trees"):
        return [
            {"n_estimators": 200, "max_depth": md, "min_samples_leaf": msl, "max_features": mf}
            for md in (None, 16)
            for msl in (1, 3)
            for mf in ("sqrt", 0.7)
        ]
    if model_family == "xgboost":
        return [
            {"n_estimators": 300, "max_depth": md, "learning_rate": lr, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": rl}
            for md in (4, 6)
            for lr in (0.04, 0.08)
            for rl in (1.0, 5.0)
        ]
    if model_family == "lmp_residual_hybrid_et":
        return [
            {"lmp_alpha": 1.0, "n_estimators": 200, "max_depth": md, "min_samples_leaf": msl, "max_features": 0.7}
            for md in (12, 18)
            for msl in (1, 3)
        ]
    if model_family == "lmp_residual_hybrid_xgb":
        return [
            {"lmp_alpha": 1.0, "n_estimators": 300, "max_depth": md, "learning_rate": lr, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": rl}
            for md in (3, 5)
            for lr in (0.04, 0.08)
            for rl in (1.0, 5.0)
        ]
    raise ValueError(f"Unknown model family: {model_family!r}")


def creep_metrics(y_log_true: np.ndarray, y_log_pred: np.ndarray, groups: pd.Series | None = None) -> dict[str, Any]:
    err_log = y_log_true - y_log_pred
    abs_err = np.abs(err_log)
    mult_factor = 10.0 ** abs_err
    out: dict[str, Any] = {
        "n_rows": int(len(y_log_true)),
        "log10_mae": round(float(mean_absolute_error(y_log_true, y_log_pred)), 4),
        "log10_rmse": round(float(root_mean_squared_error(y_log_true, y_log_pred)), 4),
        "log10_r2": round(float(r2_score(y_log_true, y_log_pred)), 4),
        "median_multiplicative_error_factor": round(float(np.median(mult_factor)), 4),
        "pct_within_factor_2": round(100.0 * float((abs_err <= np.log10(2.0)).mean()), 2),
        "pct_within_factor_3": round(100.0 * float((abs_err <= np.log10(3.0)).mean()), 2),
        "pct_within_factor_10": round(100.0 * float((abs_err <= 1.0).mean()), 2),
    }
    if groups is not None:
        tmp = pd.DataFrame({"g": groups.to_numpy(), "ae": abs_err, "se": err_log**2})
        g_mae = tmp.groupby("g")["ae"].mean()
        g_rmse = np.sqrt(tmp.groupby("g")["se"].mean())
        out["n_groups"] = int(tmp["g"].nunique())
        out["group_balanced_log10_mae"] = round(float(g_mae.mean()), 4)
        out["group_balanced_log10_rmse"] = round(float(g_rmse.mean()), 4)
    return out


class CreepApplicabilityDomain:
    """Creep-specific applicability domain calibrated strictly on train."""

    def __init__(self, state: dict[str, Any]) -> None:
        self.state = state
        self.train_chem = np.asarray(state["train_chem"], dtype=float)
        self.train_st = np.asarray(state["train_stress_temp"], dtype=float)
        self.train_ht = np.asarray(state["train_ht_vec"], dtype=float)
        self.train_subfam = np.asarray(state["train_subfamilies"])
        self.train_meta = state["train_meta"]

    @classmethod
    def fit_from_train(cls, train_df: pd.DataFrame) -> "CreepApplicabilityDomain":
        chem = train_df[CREEP_ELEMENTS].to_numpy(dtype=float)
        grps = train_df["group_id"].to_numpy()
        subfams = train_df["steel_subfamily"].to_numpy()
        st = train_df[["rupture_stress_mpa", "temperature_k"]].to_numpy(dtype=float)
        st_mean = st.mean(axis=0)
        st_std = np.maximum(st.std(axis=0), 1e-6)
        st_norm = (st - st_mean) / st_std

        ht_raw = train_df[["norm_temp_k", "temper_temp_k", "is_annealed"]].to_numpy(dtype=float)
        ht_mean = ht_raw.mean(axis=0)
        ht_std = np.maximum(ht_raw.std(axis=0), 1e-6)
        ht_norm = (ht_raw - ht_mean) / ht_std

        # LOGO chemistry L_inf across different groups
        c_diff = np.abs(chem[:, None, :] - chem[None, :, :]).max(axis=2)
        c_diff[grps[:, None] == grps[None, :]] = np.inf
        logo_chem = c_diff.min(axis=1)

        # Joint (stress, temp) distance within same subfamily (excl identical point)
        st_dist_mat = np.sqrt(((st_norm[:, None, :] - st_norm[None, :, :]) ** 2).sum(axis=2))
        same_sf = subfams[:, None] == subfams[None, :]
        st_dist_mat[~same_sf] = np.inf
        np.fill_diagonal(st_dist_mat, np.inf)
        # Keep finite distances (other_Cr_transitional may have only 1 group/4 points)
        nearest_st = st_dist_mat.min(axis=1)
        finite_st = nearest_st[np.isfinite(nearest_st)]

        # Treatment similarity within subfamily
        ht_dist_mat = np.sqrt(((ht_norm[:, None, :] - ht_norm[None, :, :]) ** 2).sum(axis=2))
        ht_dist_mat[grps[:, None] == grps[None, :]] = np.inf
        ht_dist_mat[~same_sf] = np.inf
        nearest_ht = ht_dist_mat.min(axis=1)
        finite_ht = nearest_ht[np.isfinite(nearest_ht)]

        subfamily_bounds = {}
        for sf, grp in train_df.groupby("steel_subfamily"):
            subfamily_bounds[str(sf)] = {
                "n_rows": int(len(grp)),
                "n_groups": int(grp["group_id"].nunique()),
                "stress_min": float(grp["rupture_stress_mpa"].min()),
                "stress_max": float(grp["rupture_stress_mpa"].max()),
                "temp_k_min": float(grp["temperature_k"].min()),
                "temp_k_max": float(grp["temperature_k"].max()),
            }

        elem_bounds = {
            el: {"min": float(train_df[el].min()), "max": float(train_df[el].max())}
            for el in CREEP_ELEMENTS
        }

        meta_cols = [
            "record_id", "group_id", "steel_subfamily", "rupture_stress_mpa",
            "temperature_k", "lifetime_h", "norm_temp_k", "temper_temp_k", "is_annealed",
        ]
        state = {
            "fitted_on": "creep_train_only",
            "train_rows": int(len(train_df)),
            "train_groups": int(train_df["group_id"].nunique()),
            "element_bounds": elem_bounds,
            "subfamily_bounds": subfamily_bounds,
            "supported_subfamilies": ["2.25Cr_low_alloy", "9_to_12Cr_ferritic_martensitic"],
            "st_mean": st_mean.tolist(),
            "st_std": st_std.tolist(),
            "ht_mean": ht_mean.tolist(),
            "ht_std": ht_std.tolist(),
            "thresholds": {
                "chem_linf_low_support_q90": round(float(np.quantile(logo_chem, 0.90)), 4),
                "chem_linf_unsupported_q99": round(float(np.quantile(logo_chem, 0.99)), 4),
                "joint_st_low_support_q95": round(float(np.quantile(finite_st, 0.95)), 4),
                "joint_st_unsupported_q99": round(float(np.quantile(finite_st, 0.99)), 4),
                "ht_dist_low_support_q95": round(float(np.quantile(finite_ht, 0.95)), 4),
            },
            "train_chem": chem.tolist(),
            "train_stress_temp": st_norm.tolist(),
            "train_ht_vec": ht_norm.tolist(),
            "train_subfamilies": subfams.tolist(),
            "train_meta": train_df[meta_cols].to_dict(orient="records"),
        }
        return cls(state)

    def to_dict(self) -> dict[str, Any]:
        return self.state

    @classmethod
    def from_dict(cls, state: dict[str, Any]) -> "CreepApplicabilityDomain":
        return cls(state)

    def assess(self, payload: dict[str, Any], top_k: int = 3) -> dict[str, Any]:
        th = self.state["thresholds"]
        subfam = classify_creep_subfamily(float(payload["Cr"]))
        q_chem = np.array([float(payload[el]) for el in CREEP_ELEMENTS], dtype=float)
        st_mean = np.asarray(self.state["st_mean"], dtype=float)
        st_std = np.asarray(self.state["st_std"], dtype=float)
        q_st = (np.array([float(payload["rupture_stress_mpa"]), float(payload["temperature_k"])]) - st_mean) / st_std

        ht_mean = np.asarray(self.state["ht_mean"], dtype=float)
        ht_std = np.asarray(self.state["ht_std"], dtype=float)
        q_ht = (np.array([float(payload["norm_temp_k"]), float(payload["temper_temp_k"]), float(payload["is_annealed"])]) - ht_mean) / ht_std

        chem_dists = np.abs(self.train_chem - q_chem[None, :]).max(axis=1)
        chem_linf = float(chem_dists.min())

        sf_mask = self.train_subfam == subfam
        st_dists = np.sqrt(((self.train_st - q_st[None, :]) ** 2).sum(axis=1))
        ht_dists = np.sqrt(((self.train_ht - q_ht[None, :]) ** 2).sum(axis=1))

        joint_st_dist = float(st_dists[sf_mask].min()) if sf_mask.any() else float("inf")
        ht_dist = float(ht_dists[sf_mask].min()) if sf_mask.any() else float("inf")

        # Combined nearest experimental reference (chemistry + stress/temp proximity)
        combined = chem_dists / max(th["chem_linf_low_support_q90"], 0.05) + 0.5 * st_dists
        order = np.argsort(combined)
        nearest_refs = []
        for idx in order[:top_k]:
            m = self.train_meta[int(idx)]
            nearest_refs.append(
                {
                    "record_id": m["record_id"],
                    "steel_subfamily": m["steel_subfamily"],
                    "rupture_stress_mpa": float(m["rupture_stress_mpa"]),
                    "temperature_k": float(m["temperature_k"]),
                    "measured_lifetime_h": float(m["lifetime_h"]),
                    "chem_linf_wt_pct": round(float(chem_dists[int(idx)]), 4),
                    "stress_temp_z_dist": round(float(st_dists[int(idx)]), 3),
                }
            )

        unsupported_reasons = []
        low_support_reasons = []

        if subfam not in self.state["supported_subfamilies"]:
            unsupported_reasons.append(
                f"Subfamily '{subfam}' (Cr={float(payload['Cr']):.2f} wt.%) is outside core supported 2.25Cr and 9-12Cr ferritic steels."
            )
        else:
            sfb = self.state["subfamily_bounds"][subfam]
            s_val = float(payload["rupture_stress_mpa"])
            t_val = float(payload["temperature_k"])
            if s_val < sfb["stress_min"] or s_val > sfb["stress_max"]:
                unsupported_reasons.append(
                    f"Stress {s_val:.1f} MPa is outside {subfam} training range [{sfb['stress_min']:.1f}, {sfb['stress_max']:.1f}] MPa."
                )
            if t_val < sfb["temp_k_min"] or t_val > sfb["temp_k_max"]:
                unsupported_reasons.append(
                    f"Temperature {t_val:.1f} K is outside {subfam} training range [{sfb['temp_k_min']:.1f}, {sfb['temp_k_max']:.1f}] K."
                )

        if chem_linf > th["chem_linf_unsupported_q99"]:
            unsupported_reasons.append(
                f"Chemistry L_inf={chem_linf:.3f} wt.% exceeds creep train 99th-percentile ({th['chem_linf_unsupported_q99']:.3f} wt.%)."
            )
        elif chem_linf > th["chem_linf_low_support_q90"]:
            low_support_reasons.append(
                f"Chemistry L_inf={chem_linf:.3f} wt.% exceeds creep train 90th-percentile ({th['chem_linf_low_support_q90']:.3f} wt.%)."
            )

        if not np.isfinite(joint_st_dist) or joint_st_dist > max(th["joint_st_unsupported_q99"], 1.5):
            unsupported_reasons.append(
                f"Joint (stress, temperature) z-distance {joint_st_dist:.3f} exceeds {subfam} supported envelope."
            )
        elif joint_st_dist > max(th["joint_st_low_support_q95"], 0.65):
            low_support_reasons.append(
                f"Joint (stress, temperature) z-distance {joint_st_dist:.3f} is near boundary of {subfam} envelope."
            )

        if np.isfinite(ht_dist) and ht_dist > th["ht_dist_low_support_q95"]:
            low_support_reasons.append(
                f"Heat-treatment z-distance {ht_dist:.3f} exceeds train 95th-percentile ({th['ht_dist_low_support_q95']:.3f})."
            )

        if unsupported_reasons:
            status = "unsupported"
            reasons = unsupported_reasons + low_support_reasons
            reliable = False
        elif low_support_reasons:
            status = "low_support"
            reasons = low_support_reasons
            reliable = True
        else:
            status = "supported"
            reasons = [
                f"Within {subfam} domain: chem L_inf={chem_linf:.3f} wt.%, joint (stress, T) z-dist={joint_st_dist:.3f}."
            ]
            reliable = True

        return {
            "status": status,
            "reliable_inference_allowed": reliable,
            "subfamily": subfam,
            "reasons": reasons,
            "chem_linf_wt_pct": round(chem_linf, 4),
            "joint_stress_temp_z_dist": round(joint_st_dist, 4) if np.isfinite(joint_st_dist) else None,
            "treatment_z_dist": round(ht_dist, 4) if np.isfinite(ht_dist) else None,
            "nearest_experimental_tests": nearest_refs,
        }


def validate_and_normalize_creep_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate creep inputs, explicit Kelvin/Celsius conversion, and annealing sentinel."""
    if not isinstance(payload, dict):
        raise CreepValidationError("Creep payload must be a dict.")
    out: dict[str, Any] = {}
    for el in CREEP_ELEMENTS:
        if el not in payload or payload[el] is None:
            raise CreepValidationError(f"Missing required creep element '{el}' (wt.%).")
        v = float(payload[el])
        if not np.isfinite(v) or v < 0.0 or v > 100.0:
            raise CreepValidationError(f"Element '{el}'={v} outside [0, 100] wt.%.")
        out[el] = v

    alloy_sum = sum(out[el] for el in CREEP_ELEMENTS)
    if alloy_sum > 35.0:
        raise CreepValidationError(
            f"Alloying sum={alloy_sum:.2f} wt.% exceeds ferritic heat-resistant steel domain (<=35 wt.% non-Fe)."
        )

    if "rupture_stress_mpa" not in payload or payload["rupture_stress_mpa"] is None:
        raise CreepValidationError("Missing required 'rupture_stress_mpa' (applied uniaxial stress in MPa).")
    stress = float(payload["rupture_stress_mpa"])
    if not np.isfinite(stress) or stress <= 0.0:
        raise CreepValidationError(f"Applied stress must be > 0 MPa, got {stress}.")
    out["rupture_stress_mpa"] = stress

    tk_raw = payload.get("temperature_k")
    tc_raw = payload.get("temperature_c")
    if tk_raw is not None and tc_raw is not None:
        tk_v = float(tk_raw)
        tc_v = float(tc_raw)
        if not (np.isfinite(tk_v) and np.isfinite(tc_v)):
            raise CreepValidationError("Service temperature values must be finite.")
        if abs(tk_v - (tc_v + 273.15)) > 0.1:
            raise CreepValidationError(
                f"Mutually inconsistent service temperatures: temperature_k={tk_v} vs temperature_c={tc_v} ({tc_v + 273.15:.2f} K)."
            )
        temp_k = tk_v
    elif tk_raw is not None:
        temp_k = float(tk_raw)
    elif tc_raw is not None:
        temp_k = float(tc_raw) + 273.15
    else:
        raise CreepValidationError("Must provide 'temperature_k' (K) or 'temperature_c' (C).")
    if not np.isfinite(temp_k) or temp_k <= 273.15:
        raise CreepValidationError(f"Service temperature must be > 273.15 K, got {temp_k}.")
    out["temperature_k"] = temp_k

    for c in ["norm_temp_k", "norm_time_h", "temper_temp_k", "temper_time_h"]:
        if c not in payload or payload[c] is None:
            raise CreepValidationError(f"Missing required heat-treatment field '{c}'.")
        fv = float(payload[c])
        if not np.isfinite(fv) or fv <= 0.0:
            raise CreepValidationError(f"'{c}' must be > 0, got {fv}.")
        out[c] = fv

    for cc in ["norm_cooling_code", "temper_cooling_code"]:
        if cc not in payload or payload[cc] is None:
            raise CreepValidationError(f"Missing cooling code '{cc}' (0..3).")
        fv_cc = float(payload[cc])
        if not np.isfinite(fv_cc) or abs(fv_cc - round(fv_cc)) > 1e-9 or int(round(fv_cc)) not in (0, 1, 2, 3):
            raise CreepValidationError(f"Cooling code '{cc}'={payload[cc]!r} must be integer 0..3.")
        out[cc] = int(round(fv_cc))

    if "is_annealed" in payload and payload["is_annealed"] is not None:
        fa = float(payload["is_annealed"])
        if not np.isfinite(fa) or fa not in (0.0, 1.0):
            raise CreepValidationError(f"'is_annealed' must be 0 or 1, got {payload['is_annealed']!r}.")
        is_ann = int(fa)
    else:
        is_ann = 0 if float(payload.get("anneal_temp_k") or 0.0) == 0.0 else 1
    out["is_annealed"] = is_ann
    if is_ann == 0:
        at_raw = payload.get("anneal_temp_k")
        atm_raw = payload.get("anneal_time_h")
        if at_raw is not None and not pd.isna(at_raw) and float(at_raw) > 0.0:
            raise CreepValidationError(
                f"Contradictory annealing input: is_annealed=0 cannot specify anneal_temp_k={at_raw} > 0."
            )
        if atm_raw is not None and not pd.isna(atm_raw) and float(atm_raw) > 0.0:
            raise CreepValidationError(
                f"Contradictory annealing input: is_annealed=0 cannot specify anneal_time_h={atm_raw} > 0."
            )
        out["anneal_temp_k"] = np.nan
        out["anneal_time_h"] = np.nan
        out["anneal_cooling_code"] = np.nan
    else:
        at = payload.get("anneal_temp_k")
        atm = payload.get("anneal_time_h")
        acc = payload.get("anneal_cooling_code")
        if at is None or pd.isna(at) or not np.isfinite(float(at)) or float(at) <= 0:
            raise CreepValidationError("When is_annealed=1, 'anneal_temp_k' must be finite > 0 K.")
        if atm is None or pd.isna(atm) or not np.isfinite(float(atm)) or float(atm) <= 0:
            raise CreepValidationError("When is_annealed=1, 'anneal_time_h' must be finite > 0 h.")
        if acc is None or pd.isna(acc) or not np.isfinite(float(acc)) or abs(float(acc) - round(float(acc))) > 1e-9 or int(round(float(acc))) not in (0, 1, 2, 3):
            raise CreepValidationError("When is_annealed=1, 'anneal_cooling_code' must be integer 0..3.")
        out["anneal_temp_k"] = float(at)
        out["anneal_time_h"] = float(atm)
        out["anneal_cooling_code"] = int(round(float(acc)))

    return out


class CreepInferenceEngine:
    """Validated, group-calibrated, OOD-aware creep rupture life inference engine."""

    def __init__(
        self,
        model: Any,
        applicability: CreepApplicabilityDomain,
        metadata: dict[str, Any],
    ) -> None:
        self.model = model
        self.applicability = applicability
        self.metadata = metadata

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        norm = validate_and_normalize_creep_payload(payload)
        app = self.applicability.assess(norm, top_k=3)
        row_df = pd.DataFrame([norm])

        pred_log10 = float(self.model.predict(row_df)[0])
        pred_hours = float(10.0**pred_log10)

        cal_q = float(self.metadata["calibration"]["selected_half_width_log10"])
        reliable = bool(app["reliable_inference_allowed"])

        if reliable:
            lo_log = pred_log10 - cal_q
            hi_log = pred_log10 + cal_q
            interval_hours = {
                "nominal_coverage": self.metadata["calibration"]["nominal_coverage"],
                "method": self.metadata["calibration"]["selected_method"],
                "half_width_log10": round(cal_q, 4),
                "multiplicative_factor": round(float(10.0**cal_q), 3),
                "lower_hours": round(float(10.0**lo_log), 2),
                "upper_hours": round(float(10.0**hi_log), 2),
                "lower_log10_h": round(lo_log, 4),
                "upper_log10_h": round(hi_log, 4),
                "note": (
                    "Calibrated in log10(hours) and transformed to hours; "
                    "coverage is not guaranteed under distribution shift or extrapolation."
                ),
            }
        else:
            interval_hours = None

        return {
            "status": "ok" if reliable else "blocked_unsupported",
            "reliable_inference_allowed": reliable,
            "inputs_normalized": {
                "rupture_stress_mpa": norm["rupture_stress_mpa"],
                "temperature_k": norm["temperature_k"],
                "temperature_c": round(norm["temperature_k"] - 273.15, 2),
                "subfamily": app["subfamily"],
                "is_annealed": norm["is_annealed"],
            },
            "prediction": {
                "estimated_rupture_hours": round(pred_hours, 2),
                "log10_rupture_hours": round(pred_log10, 4),
                "unit": "hours",
                "calibrated_interval_90": interval_hours,
                "interval_unavailable_reason": None if reliable else "Suppressed because condition is unsupported/out-of-domain.",
            },
            "applicability": app,
            "nearest_experimental_tests": app["nearest_experimental_tests"],
            "model_version": self.metadata["model_version"],
            "disclaimer": CREEP_SCREENING_DISCLAIMER,
        }


class CreepScenarioExplorer:
    """Compare constant stress and temperature scenarios for a fixed supported steel state."""

    def __init__(self, engine: CreepInferenceEngine) -> None:
        self.engine = engine

    def explore(
        self,
        base_state: dict[str, Any],
        stress_grid_mpa: list[float] | None = None,
        temp_grid_k: list[float] | None = None,
    ) -> dict[str, Any]:
        base_norm = validate_and_normalize_creep_payload(base_state)
        subfam = classify_creep_subfamily(base_norm["Cr"])
        sfb = self.engine.applicability.state["subfamily_bounds"].get(subfam)

        if stress_grid_mpa is None:
            lo_s = sfb["stress_min"] if sfb else 50.0
            hi_s = sfb["stress_max"] if sfb else 400.0
            stress_grid_mpa = [round(float(x), 1) for x in np.linspace(lo_s, hi_s, 10)]

        if temp_grid_k is None:
            lo_t = sfb["temp_k_min"] if sfb else 773.0
            hi_t = sfb["temp_k_max"] if sfb else 923.0
            temp_grid_k = [round(float(x), 1) for x in np.linspace(lo_t, hi_t, 8)]

        stress_curve = []
        for s in sorted(stress_grid_mpa):
            p = dict(base_norm)
            p["rupture_stress_mpa"] = float(s)
            res = self.engine.predict(p)
            rel = bool(res["reliable_inference_allowed"])
            stress_curve.append(
                {
                    "rupture_stress_mpa": float(s),
                    "temperature_k": base_norm["temperature_k"],
                    "estimated_rupture_hours": res["prediction"]["estimated_rupture_hours"] if rel else None,
                    "log10_rupture_hours": res["prediction"]["log10_rupture_hours"] if rel else None,
                    "calibrated_interval_90": res["prediction"]["calibrated_interval_90"],
                    "applicability_status": res["applicability"]["status"],
                    "reliable_inference_allowed": rel,
                    "is_exploratory_low_support": res["applicability"]["status"] == "low_support",
                    "is_gap": not rel,
                }
            )

        temp_curve = []
        for tk in sorted(temp_grid_k):
            p = dict(base_norm)
            p["temperature_k"] = float(tk)
            res = self.engine.predict(p)
            rel = bool(res["reliable_inference_allowed"])
            temp_curve.append(
                {
                    "rupture_stress_mpa": base_norm["rupture_stress_mpa"],
                    "temperature_k": float(tk),
                    "temperature_c": round(float(tk) - 273.15, 2),
                    "estimated_rupture_hours": res["prediction"]["estimated_rupture_hours"] if rel else None,
                    "log10_rupture_hours": res["prediction"]["log10_rupture_hours"] if rel else None,
                    "calibrated_interval_90": res["prediction"]["calibrated_interval_90"],
                    "applicability_status": res["applicability"]["status"],
                    "reliable_inference_allowed": rel,
                    "is_exploratory_low_support": res["applicability"]["status"] == "low_support",
                    "is_gap": not rel,
                }
            )

        # Quantify trend violations among comparable supported/low_support steps
        sup_s = [pt for pt in stress_curve if pt["reliable_inference_allowed"]]
        stress_violations = sum(
            1 for a, b in zip(sup_s, sup_s[1:]) if b["log10_rupture_hours"] > a["log10_rupture_hours"] + 1e-6
        )
        sup_t = [pt for pt in temp_curve if pt["reliable_inference_allowed"]]
        temp_violations = sum(
            1 for a, b in zip(sup_t, sup_t[1:]) if b["log10_rupture_hours"] > a["log10_rupture_hours"] + 1e-6
        )

        base_res = self.engine.predict(base_norm)
        return {
            "base_condition": base_res,
            "stress_life_curve": stress_curve,
            "temperature_life_curve": temp_curve,
            "trend_consistency": {
                "supported_stress_steps": max(len(sup_s) - 1, 0),
                "stress_monotonicity_violations": stress_violations,
                "supported_temp_steps": max(len(sup_t) - 1, 0),
                "temp_monotonicity_violations": temp_violations,
            },
            "disclaimer": CREEP_SCREENING_DISCLAIMER,
        }


def run_creep_pipeline() -> dict[str, Any]:
    """Train, select via grouped CV, calibrate on cal, and evaluate once on frozen creep test."""
    DURABILITY_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(PROCESSED_DIR / "creep_clean.csv")
    manifest = json.loads((SPLITS_DIR / "creep_manifest.json").read_text(encoding="utf-8"))
    assert (df["group_id"].map(manifest["group_assignments"]) == df["split"]).all()

    train_df = df[df["split"] == "train"].copy().reset_index(drop=True)
    cal_df = df[df["split"] == "calibration"].copy().reset_index(drop=True)
    test_df = df[df["split"] == "test"].copy().reset_index(drop=True)

    folds = list(
        StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED).split(
            train_df, train_df["steel_subfamily"], train_df["group_id"]
        )
    )
    y_tr = train_df["log10_lifetime_h"].to_numpy(dtype=float)

    model_families = [
        "dummy",
        "empirical_stress_temp",
        "larson_miller_linear",
        "random_forest",
        "extra_trees",
        "xgboost",
        "lmp_residual_hybrid_et",
        "lmp_residual_hybrid_xgb",
    ]

    cv_rows = []
    best_family = None
    best_params = None
    best_rmse = np.inf
    best_cv_row = None

    for mf in model_families:
        cfg_best_rmse = np.inf
        cfg_best_params = None
        cfg_best_metrics = None
        for params in get_creep_param_grid(mf):
            oof = np.empty(len(train_df), dtype=float)
            f_maes, f_rmses, f_r2s = [], [], []
            for tr_i, va_i in folds:
                pipe = build_creep_pipeline(mf, params)
                pipe.fit(train_df.iloc[tr_i], y_tr[tr_i])
                p = pipe.predict(train_df.iloc[va_i])
                oof[va_i] = p
                f_maes.append(float(mean_absolute_error(y_tr[va_i], p)))
                f_rmses.append(float(root_mean_squared_error(y_tr[va_i], p)))
                f_r2s.append(float(r2_score(y_tr[va_i], p)))

            m_rmse = float(np.mean(f_rmses))
            if m_rmse < cfg_best_rmse:
                cfg_best_rmse = m_rmse
                cfg_best_params = params
                oof_m = creep_metrics(y_tr, oof, train_df["group_id"])
                cfg_best_metrics = {
                    "cv_log10_mae_mean": round(float(np.mean(f_maes)), 4),
                    "cv_log10_mae_std": round(float(np.std(f_maes)), 4),
                    "cv_log10_rmse_mean": round(m_rmse, 4),
                    "cv_log10_rmse_std": round(float(np.std(f_rmses)), 4),
                    "cv_log10_r2_mean": round(float(np.mean(f_r2s)), 4),
                    "cv_log10_r2_std": round(float(np.std(f_r2s)), 4),
                    **{f"oof_{k}": v for k, v in oof_m.items()},
                }

        assert cfg_best_metrics is not None
        row = {"model_family": mf, "best_params_json": json.dumps(cfg_best_params, sort_keys=True), **cfg_best_metrics}
        cv_rows.append(row)
        print(f"  [Creep CV | {mf}] log10_RMSE={row['cv_log10_rmse_mean']:.4f}, R2={row['cv_log10_r2_mean']:.3f}, MedMult={row['oof_median_multiplicative_error_factor']:.2f}x", flush=True)

        if cfg_best_rmse < best_rmse:
            best_rmse = cfg_best_rmse
            best_family = mf
            best_params = cfg_best_params
            best_cv_row = row

    pd.DataFrame(cv_rows).to_csv(REPORTS_DIR / "phase5_creep_cv_results.csv", index=False)

    assert best_family is not None and best_params is not None
    final_model = build_creep_pipeline(best_family, best_params)
    final_model.fit(train_df, y_tr)

    # Fit applicability domain on train only
    app_domain = CreepApplicabilityDomain.fit_from_train(train_df)
    app_path = DURABILITY_DIR / "creep_applicability_domain.json"
    app_path.write_text(json.dumps(app_domain.to_dict(), indent=2), encoding="utf-8")

    # Calibrate 90% conformal intervals in log10(hours) on untouched calibration
    y_cal = cal_df["log10_lifetime_h"].to_numpy(dtype=float)
    cal_pred = final_model.predict(cal_df)
    cal_res = np.abs(y_cal - cal_pred)
    q_row = _finite_sample_row_quantile(cal_res, alpha=0.10)
    q_gw = _group_weighted_quantile(cal_res, cal_df["group_id"], alpha=0.10)
    q_gmax = _group_max_quantile(cal_res, cal_df["group_id"], alpha=0.10)

    cal_info = {
        "alpha": 0.10,
        "nominal_coverage": 0.90,
        "calibration_rows": int(len(cal_df)),
        "calibration_groups": int(cal_df["group_id"].nunique()),
        "selected_method": "group_weighted",
        "q_row_wise_log10": round(q_row, 4),
        "q_group_weighted_log10": round(q_gw, 4),
        "q_group_max_log10": round(q_gmax, 4),
        "selected_half_width_log10": round(q_gw, 4),
        "selected_multiplicative_factor": round(float(10.0**q_gw), 3),
    }

    # Evaluate once on frozen test
    y_te = test_df["log10_lifetime_h"].to_numpy(dtype=float)
    te_pred = final_model.predict(test_df)
    te_res = np.abs(y_te - te_pred)
    test_overall = creep_metrics(y_te, te_pred, test_df["group_id"])

    by_subfamily = {}
    for sf, grp in test_df.groupby("steel_subfamily"):
        idx = grp.index.to_numpy()
        by_subfamily[str(sf)] = creep_metrics(y_te[idx], te_pred[idx], grp["group_id"])

    # Coverage on test across calibration methods
    conformal_test = {}
    for m_name, q_val in [("row_wise", q_row), ("group_weighted", q_gw), ("group_max", q_gmax)]:
        cov = te_res <= q_val
        tmp = pd.DataFrame({"g": test_df["group_id"].to_numpy(), "cov": cov.astype(float)})
        conformal_test[m_name] = {
            "half_width_log10": round(q_val, 4),
            "multiplicative_factor": round(float(10.0**q_val), 3),
            "row_coverage": round(float(cov.mean()), 4),
            "group_mean_coverage": round(float(tmp.groupby("g")["cov"].mean().mean()), 4),
            "group_simultaneous_coverage": round(float(tmp.groupby("g")["cov"].min().mean()), 4),
        }

    # Save artifact & metadata
    model_path = DURABILITY_DIR / "creep_rupture_v1.joblib"
    joblib.dump(final_model, model_path)
    meta = {
        "model_id": "creep_rupture_v1",
        "model_version": "1.0.0-phase5",
        "target": "log10_lifetime_h",
        "output_unit": "hours (via 10**log10_lifetime_h)",
        "dataset_id": "cambridge_creep_taka",
        "dataset_clean_sha256": sha256_file(PROCESSED_DIR / "creep_clean.csv"),
        "split_manifest_sha256": sha256_file(SPLITS_DIR / "creep_manifest.json"),
        "model_family": best_family,
        "hyperparameters": best_params,
        "calibration": cal_info,
        "cv_metrics": best_cv_row,
        "test_metrics": test_overall,
        "artifact_path": str(model_path.relative_to(ROOT_DIR)).replace("\\", "/"),
        "artifact_sha256": sha256_file(model_path),
        "applicability_path": str(app_path.relative_to(ROOT_DIR)).replace("\\", "/"),
        "applicability_sha256": sha256_file(app_path),
        "limitations": [
            "Failure-only empirical screening (source contains no censoring/runout flag).",
            "Valid only for 2.25Cr and 9-12 wt.% Cr ferritic steels under constant uniaxial stress (MPa) and temperature (K).",
            "Not certified design life, remaining useful life (RUL), or external pressure analysis.",
        ],
    }

    engine = CreepInferenceEngine(final_model, app_domain, meta)
    explorer = CreepScenarioExplorer(engine)

    # Scenario demo on a real supported 9-12Cr test row
    demo_row = test_df[test_df["steel_subfamily"] == "9_to_12Cr_ferritic_martensitic"].iloc[0]
    base_state = {el: float(demo_row[el]) for el in CREEP_ELEMENTS}
    base_state.update(
        {
            "rupture_stress_mpa": float(demo_row["rupture_stress_mpa"]),
            "temperature_k": float(demo_row["temperature_k"]),
            "norm_temp_k": float(demo_row["norm_temp_k"]),
            "norm_time_h": float(demo_row["norm_time_h"]),
            "norm_cooling_code": int(demo_row["norm_cooling_code"]),
            "temper_temp_k": float(demo_row["temper_temp_k"]),
            "temper_time_h": float(demo_row["temper_time_h"]),
            "temper_cooling_code": int(demo_row["temper_cooling_code"]),
            "is_annealed": int(demo_row["is_annealed"]),
            "anneal_temp_k": None if pd.isna(demo_row["anneal_temp_k"]) else float(demo_row["anneal_temp_k"]),
            "anneal_time_h": None if pd.isna(demo_row["anneal_time_h"]) else float(demo_row["anneal_time_h"]),
            "anneal_cooling_code": None if pd.isna(demo_row["anneal_cooling_code"]) else int(demo_row["anneal_cooling_code"]),
        }
    )
    scenario_demo = explorer.explore(base_state)

    # Evaluate test OOD tiers
    ood_counts = {"supported": 0, "low_support": 0, "unsupported": 0}
    for _, r in test_df.iterrows():
        p = {el: float(r[el]) for el in CREEP_ELEMENTS}
        p.update({
            "rupture_stress_mpa": float(r["rupture_stress_mpa"]),
            "temperature_k": float(r["temperature_k"]),
            "norm_temp_k": float(r["norm_temp_k"]),
            "norm_time_h": float(r["norm_time_h"]),
            "norm_cooling_code": int(r["norm_cooling_code"]),
            "temper_temp_k": float(r["temper_temp_k"]),
            "temper_time_h": float(r["temper_time_h"]),
            "temper_cooling_code": int(r["temper_cooling_code"]),
            "is_annealed": int(r["is_annealed"]),
            "anneal_temp_k": None if pd.isna(r["anneal_temp_k"]) else float(r["anneal_temp_k"]),
            "anneal_time_h": None if pd.isna(r["anneal_time_h"]) else float(r["anneal_time_h"]),
            "anneal_cooling_code": None if pd.isna(r["anneal_cooling_code"]) else int(r["anneal_cooling_code"]),
        })
        st = app_domain.assess(p)["status"]
        ood_counts[st] += 1

    # Diagnostic plots
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.0))
    # 1. Actual vs predicted hours on log axes
    h_true = test_df["lifetime_h"].to_numpy(dtype=float)
    h_pred = 10.0**te_pred
    for sf, grp in test_df.groupby("steel_subfamily"):
        idx = grp.index.to_numpy()
        axes[0].scatter(h_true[idx], h_pred[idx], s=18, alpha=0.7, label=sf)
    lims = [min(h_true.min(), h_pred.min()) * 0.5, max(h_true.max(), h_pred.max()) * 1.5]
    axes[0].plot(lims, lims, "k--", linewidth=1.1, label="1:1")
    axes[0].plot(lims, [l * 3 for l in lims], "r:", linewidth=0.9, label="Factor of 3x")
    axes[0].plot(lims, [l / 3 for l in lims], "r:", linewidth=0.9)
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Measured Rupture Lifetime (hours)")
    axes[0].set_ylabel("Predicted Rupture Lifetime (hours)")
    axes[0].set_title(f"Creep Frozen Test ({best_family})\nlog10 R²={test_overall['log10_r2']:.3f}, MedMult={test_overall['median_multiplicative_error_factor']:.2f}x")
    axes[0].legend(fontsize=7.5)

    # 2. CV RMSE across model families
    cv_df = pd.DataFrame(cv_rows).sort_values("cv_log10_rmse_mean")
    axes[1].barh(cv_df["model_family"], cv_df["cv_log10_rmse_mean"], color="#3a7ca5")
    axes[1].set_xlabel("5-Fold Grouped CV log10(h) RMSE")
    axes[1].set_title("Creep Model Selection (Train CV)")

    # 3. Stress-life scenario curve with calibrated 90% interval
    sc = pd.DataFrame(scenario_demo["stress_life_curve"])
    axes[2].plot(sc["rupture_stress_mpa"], sc["estimated_rupture_hours"], "o-", color="#2b5c8f", label="Predicted hours")
    sup_sc = sc[sc["reliable_inference_allowed"]].copy()
    if len(sup_sc) > 0:
        lo_h = [pt["calibrated_interval_90"]["lower_hours"] for pt in sup_sc.to_dict("records")]
        hi_h = [pt["calibrated_interval_90"]["upper_hours"] for pt in sup_sc.to_dict("records")]
        axes[2].fill_between(sup_sc["rupture_stress_mpa"], lo_h, hi_h, alpha=0.2, color="#2b5c8f", label="90% conformal band")
    axes[2].set_yscale("log")
    axes[2].set_xlabel("Applied Stress (MPa)")
    axes[2].set_ylabel("Predicted Rupture Time (hours)")
    axes[2].set_title(f"Scenario Explorer ({demo_row['record_id']} @ {demo_row['temperature_k']:.0f} K)")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    plot_path = FIGURES_DIR / "phase5_creep_evaluation.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    summary = {
        "metadata": meta,
        "cv_comparison": cv_rows,
        "test_overall": test_overall,
        "test_by_subfamily": by_subfamily,
        "test_conformal_coverage": conformal_test,
        "test_ood_counts": ood_counts,
        "scenario_explorer_demo": {
            "record_id": str(demo_row["record_id"]),
            "measured_lifetime_h": float(demo_row["lifetime_h"]),
            "trend_consistency": scenario_demo["trend_consistency"],
            "stress_curve_len": len(scenario_demo["stress_life_curve"]),
            "temp_curve_len": len(scenario_demo["temperature_life_curve"]),
        },
        "generated_plot": plot_path.name,
    }
    (REPORTS_DIR / "phase5_creep_evaluation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
