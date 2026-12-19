"""Phase 5B: NIMS Fatigue Resistance Engine (10^7-cycle rotating-bending strength, MPa)."""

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
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from alloylens.config import (
    FATIGUE_ELEMENTS,
    FATIGUE_HT_COLS,
    FATIGUE_INCLUSION_COLS,
    FIGURES_DIR,
    PROCESSED_DIR,
    RANDOM_SEED,
    REPORTS_DIR,
    ROOT_DIR,
    SPLITS_DIR,
)
from alloylens.ingestion.provenance import sha256_file
from alloylens.inference.calibration import (
    _finite_sample_row_quantile,
    _group_max_quantile,
    _group_weighted_quantile,
)

DURABILITY_DIR = ROOT_DIR / "artifacts" / "durability"

FATIGUE_STAGE_FLAGS = [
    "has_through_hardening",
    "has_carburizing",
    "has_diffusion",
    "has_tempering",
]

FATIGUE_FORBIDDEN_COLS = {
    "record_id",
    "source_dataset",
    "source_row_id",
    "Sl. No.",
    "group_id",
    "split",
    "fatigue_strength_mpa",
}

FATIGUE_DISCLAIMER = (
    "Predicts rotating-bending fatigue strength at 10^7 cycles (MPa) from NIMS MatNavi data. "
    "This is a stress endurance threshold under standardized laboratory rotating-bending testing, "
    "NOT S-N cycle life, fatigue life hours, or certified component structural endurance."
)


class FatigueValidationError(ValueError):
    """Raised when fatigue inputs violate schema, unit, or inactive-stage rules."""


class FatigueFeatureSelector(BaseEstimator, TransformerMixin):
    """Strict whitelist selector for F1 (process design) or F2 (process + inclusions)."""

    def __init__(self, feature_set: str = "F1_process_design") -> None:
        self.feature_set = feature_set

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "FatigueFeatureSelector":
        base = list(FATIGUE_ELEMENTS) + list(FATIGUE_STAGE_FLAGS) + list(FATIGUE_HT_COLS) + ["RedRatio"]
        if self.feature_set == "F1_process_design":
            self.output_cols_ = base
        elif self.feature_set == "F2_enhanced_inclusions":
            self.output_cols_ = base + list(FATIGUE_INCLUSION_COLS)
        else:
            raise ValueError(f"Unknown fatigue feature_set: {self.feature_set!r}")
        if set(self.output_cols_) & FATIGUE_FORBIDDEN_COLS:
            raise ValueError("Leakage guard blocked forbidden fatigue column!")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=X.index)
        for c in self.output_cols_:
            out[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
        return out[self.output_cols_]


def build_fatigue_pipeline(feature_set: str, model_family: str, params: dict[str, Any]) -> Pipeline:
    sel = FatigueFeatureSelector(feature_set=feature_set)
    base_cols = list(FATIGUE_ELEMENTS) + list(FATIGUE_STAGE_FLAGS) + list(FATIGUE_HT_COLS) + ["RedRatio"]
    cols = base_cols if feature_set == "F1_process_design" else base_cols + list(FATIGUE_INCLUSION_COLS)

    num_steps: list[tuple[str, Any]] = [("imp", SimpleImputer(strategy="median"))]
    if model_family == "ridge":
        num_steps.append(("sc", StandardScaler()))
    prep = ColumnTransformer([("num", Pipeline(num_steps), cols)], remainder="drop")

    if model_family == "dummy":
        est = DummyRegressor(**params)
    elif model_family == "ridge":
        est = Ridge(**params)
    elif model_family == "random_forest":
        est = RandomForestRegressor(random_state=RANDOM_SEED, n_jobs=1, **params)
    elif model_family == "extra_trees":
        est = ExtraTreesRegressor(random_state=RANDOM_SEED, n_jobs=1, **params)
    elif model_family == "xgboost":
        est = XGBRegressor(random_state=RANDOM_SEED, n_jobs=4, tree_method="hist", verbosity=0, **params)
    else:
        raise ValueError(f"Unknown model family: {model_family!r}")

    return Pipeline([("sel", sel), ("prep", prep), ("model", est)])


def get_fatigue_param_grid(model_family: str) -> list[dict[str, Any]]:
    if model_family == "dummy":
        return [{"strategy": "mean"}]
    if model_family == "ridge":
        return [{"alpha": a} for a in (0.1, 1.0, 10.0, 50.0, 200.0)]
    if model_family in ("random_forest", "extra_trees"):
        return [
            {"n_estimators": 200, "max_depth": md, "min_samples_leaf": msl, "max_features": mf}
            for md in (None, 12)
            for msl in (1, 3)
            for mf in ("sqrt", 0.7)
        ]
    if model_family == "xgboost":
        return [
            {"n_estimators": 250, "max_depth": md, "learning_rate": lr, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": rl}
            for md in (3, 5)
            for lr in (0.04, 0.08)
            for rl in (1.0, 5.0)
        ]
    raise ValueError(f"Unknown model family: {model_family!r}")


class FatigueApplicabilityDomain:
    """Train-only applicability domain for NIMS fatigue strength."""

    def __init__(self, state: dict[str, Any]) -> None:
        self.state = state
        self.train_chem = np.asarray(state["train_chem"], dtype=float)
        self.train_meta = state["train_meta"]

    @classmethod
    def fit_from_train(cls, train_df: pd.DataFrame) -> "FatigueApplicabilityDomain":
        chem = train_df[FATIGUE_ELEMENTS].to_numpy(dtype=float)
        grps = train_df["group_id"].to_numpy()
        diff = np.abs(chem[:, None, :] - chem[None, :, :]).max(axis=2)
        diff[grps[:, None] == grps[None, :]] = np.inf
        logo_chem = diff.min(axis=1)

        elem_bounds = {el: {"min": float(train_df[el].min()), "max": float(train_df[el].max())} for el in FATIGUE_ELEMENTS}
        meta_cols = [
            "record_id", "group_id", "has_carburizing", "has_through_hardening",
            "NT", "TT", "RedRatio", "fatigue_strength_mpa",
        ]
        state = {
            "fitted_on": "fatigue_train_only",
            "train_rows": int(len(train_df)),
            "train_groups": int(train_df["group_id"].nunique()),
            "element_bounds": elem_bounds,
            "redratio_bounds": {"min": float(train_df["RedRatio"].min()), "max": float(train_df["RedRatio"].max())},
            "thresholds": {
                "chem_linf_low_support_q90": round(float(np.quantile(logo_chem, 0.90)), 4),
                "chem_linf_unsupported_q99": round(float(np.quantile(logo_chem, 0.99)), 4),
            },
            "train_chem": chem.tolist(),
            "train_meta": train_df[meta_cols].to_dict(orient="records"),
        }
        return cls(state)

    def to_dict(self) -> dict[str, Any]:
        return self.state

    @classmethod
    def from_dict(cls, state: dict[str, Any]) -> "FatigueApplicabilityDomain":
        return cls(state)

    def assess(self, payload: dict[str, Any], top_k: int = 3) -> dict[str, Any]:
        th = self.state["thresholds"]
        bounds = self.state["element_bounds"]
        q_chem = np.array([float(payload[el]) for el in FATIGUE_ELEMENTS], dtype=float)
        dists = np.abs(self.train_chem - q_chem[None, :]).max(axis=1)
        chem_linf = float(dists.min())

        order = np.argsort(dists)
        refs = []
        for idx in order[:top_k]:
            m = self.train_meta[int(idx)]
            refs.append(
                {
                    "record_id": m["record_id"],
                    "has_carburizing": int(m["has_carburizing"]),
                    "TT_C": None if pd.isna(m["TT"]) else float(m["TT"]),
                    "measured_fatigue_strength_mpa": float(m["fatigue_strength_mpa"]),
                    "chem_linf_wt_pct": round(float(dists[int(idx)]), 4),
                }
            )

        oor = [f"{el}={payload[el]:.3f} > max {bounds[el]['max']:.3f}" for el in FATIGUE_ELEMENTS if float(payload[el]) > bounds[el]["max"] + 1e-6]
        unsupported, low_sup = [], []
        if sum(float(payload[el]) for el in FATIGUE_ELEMENTS) > 15.0:
            unsupported.append("Alloying sum > 15 wt.% exceeds NIMS carbon/low-alloy fatigue steel domain.")
        if chem_linf > th["chem_linf_unsupported_q99"]:
            unsupported.append(f"Chemistry L_inf={chem_linf:.3f} wt.% exceeds train 99th-percentile ({th['chem_linf_unsupported_q99']:.3f}).")
        elif chem_linf > th["chem_linf_low_support_q90"]:
            low_sup.append(f"Chemistry L_inf={chem_linf:.3f} wt.% exceeds train 90th-percentile ({th['chem_linf_low_support_q90']:.3f}).")
        if oor:
            low_sup.append("Element(s) above train max: " + "; ".join(oor))

        if unsupported:
            status, reliable, reasons = "unsupported", False, unsupported + low_sup
        elif low_sup:
            status, reliable, reasons = "low_support", True, low_sup
        else:
            status, reliable, reasons = "supported", True, [f"Within NIMS fatigue steel domain (L_inf={chem_linf:.3f} wt.%)."]

        return {
            "status": status,
            "reliable_inference_allowed": reliable,
            "reasons": reasons,
            "chem_linf_wt_pct": round(chem_linf, 4),
            "nearest_experimental_tests": refs,
        }


def validate_fatigue_payload(payload: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for el in FATIGUE_ELEMENTS:
        if el not in payload or payload[el] is None:
            raise FatigueValidationError(f"Missing element '{el}'.")
        v = float(payload[el])
        if not np.isfinite(v) or v < 0 or v > 100:
            raise FatigueValidationError(f"Invalid '{el}'={v}.")
        out[el] = v

    for col in FATIGUE_HT_COLS + ["RedRatio"] + list(FATIGUE_INCLUSION_COLS):
        v = payload.get(col)
        out[col] = np.nan if (v is None or pd.isna(v)) else float(v)
    for flag in FATIGUE_STAGE_FLAGS:
        if flag not in payload:
            raise FatigueValidationError(f"Missing stage flag '{flag}'.")
        out[flag] = int(payload[flag])

    # Consistency check on inactive stages
    if out["has_through_hardening"] == 0:
        out["THT"], out["THQCr"], out["THt"] = np.nan, np.nan, 0.0
    if out["has_carburizing"] == 0:
        out["CT"], out["QmT"], out["Ct"] = np.nan, np.nan, 0.0
    if out["has_diffusion"] == 0:
        out["DT"], out["Dt"] = np.nan, 0.0
    if out["has_tempering"] == 0:
        out["TT"], out["TCr"], out["Tt"] = np.nan, np.nan, 0.0
    return out


class FatigueInferenceEngine:
    """Inference & process comparison for 10^7-cycle rotating-bending fatigue strength (MPa)."""

    def __init__(self, model: Any, applicability: FatigueApplicabilityDomain, metadata: dict[str, Any]) -> None:
        self.model = model
        self.applicability = applicability
        self.metadata = metadata

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        norm = validate_fatigue_payload(payload)
        app = self.applicability.assess(norm, top_k=3)
        val = float(self.model.predict(pd.DataFrame([norm]))[0])
        q = float(self.metadata["calibration"]["selected_half_width_mpa"])
        reliable = bool(app["reliable_inference_allowed"])

        return {
            "status": "ok" if reliable else "blocked_unsupported",
            "reliable_inference_allowed": reliable,
            "prediction": {
                "fatigue_strength_mpa": round(val, 2),
                "unit": "MPa (rotating-bending at 10^7 cycles)",
                "calibrated_interval_90": {
                    "nominal_coverage": 0.90,
                    "method": self.metadata["calibration"]["selected_method"],
                    "half_width_mpa": round(q, 2),
                    "lower_mpa": round(val - q, 2),
                    "upper_mpa": round(val + q, 2),
                } if reliable else None,
            },
            "applicability": app,
            "nearest_experimental_tests": app["nearest_experimental_tests"],
            "model_version": self.metadata["model_version"],
            "disclaimer": FATIGUE_DISCLAIMER,
        }


def run_fatigue_pipeline() -> dict[str, Any]:
    DURABILITY_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(PROCESSED_DIR / "fatigue_clean.csv")
    manifest = json.loads((SPLITS_DIR / "fatigue_manifest.json").read_text(encoding="utf-8"))
    assert (df["group_id"].map(manifest["group_assignments"]) == df["split"]).all()

    train_df = df[df["split"] == "train"].copy().reset_index(drop=True)
    cal_df = df[df["split"] == "calibration"].copy().reset_index(drop=True)
    test_df = df[df["split"] == "test"].copy().reset_index(drop=True)

    folds = list(
        StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED).split(
            train_df, train_df["has_carburizing"], train_df["group_id"]
        )
    )
    y_tr = train_df["fatigue_strength_mpa"].to_numpy(dtype=float)

    cv_rows = []
    best_by_fs: dict[str, dict[str, Any]] = {}

    for fs in ("F1_process_design", "F2_enhanced_inclusions"):
        best_rmse = np.inf
        for mf in ("dummy", "ridge", "random_forest", "extra_trees", "xgboost"):
            cfg_rmse = np.inf
            cfg_best = None
            cfg_params = None
            for params in get_fatigue_param_grid(mf):
                oof = np.empty(len(train_df), dtype=float)
                f_maes, f_rmses, f_r2s = [], [], []
                for tr_i, va_i in folds:
                    pipe = build_fatigue_pipeline(fs, mf, params)
                    pipe.fit(train_df.iloc[tr_i], y_tr[tr_i])
                    p = pipe.predict(train_df.iloc[va_i])
                    oof[va_i] = p
                    f_maes.append(float(mean_absolute_error(y_tr[va_i], p)))
                    f_rmses.append(float(root_mean_squared_error(y_tr[va_i], p)))
                    f_r2s.append(float(r2_score(y_tr[va_i], p)))
                m_rmse = float(np.mean(f_rmses))
                if m_rmse < cfg_rmse:
                    cfg_rmse = m_rmse
                    cfg_params = params
                    cfg_best = {
                        "feature_set": fs,
                        "model_family": mf,
                        "best_params_json": json.dumps(params, sort_keys=True),
                        "cv_mae_mean": round(float(np.mean(f_maes)), 2),
                        "cv_mae_std": round(float(np.std(f_maes)), 2),
                        "cv_rmse_mean": round(m_rmse, 2),
                        "cv_rmse_std": round(float(np.std(f_rmses)), 2),
                        "cv_r2_mean": round(float(np.mean(f_r2s)), 4),
                        "cv_r2_std": round(float(np.std(f_r2s)), 4),
                    }
            assert cfg_best is not None
            cv_rows.append(cfg_best)
            print(f"  [Fatigue CV | {fs} | {mf}] RMSE={cfg_best['cv_rmse_mean']:.2f} MPa, R2={cfg_best['cv_r2_mean']:.3f}", flush=True)
            if cfg_rmse < best_rmse:
                best_rmse = cfg_rmse
                best_by_fs[fs] = {**cfg_best, "best_params": cfg_params}

    pd.DataFrame(cv_rows).to_csv(REPORTS_DIR / "phase5_fatigue_cv_results.csv", index=False)

    # Fit applicability on train only
    app_domain = FatigueApplicabilityDomain.fit_from_train(train_df)
    app_path = DURABILITY_DIR / "fatigue_applicability_domain.json"
    app_path.write_text(json.dumps(app_domain.to_dict(), indent=2), encoding="utf-8")

    # Fit & evaluate both F1 (process design) and F2 (enhanced with inclusions)
    y_cal = cal_df["fatigue_strength_mpa"].to_numpy(dtype=float)
    y_te = test_df["fatigue_strength_mpa"].to_numpy(dtype=float)
    models_out: dict[str, Any] = {}
    eval_by_fs: dict[str, Any] = {}

    for fs in ("F1_process_design", "F2_enhanced_inclusions"):
        sel = best_by_fs[fs]
        pipe = build_fatigue_pipeline(fs, sel["model_family"], sel["best_params"])
        pipe.fit(train_df, y_tr)

        cal_res = np.abs(y_cal - pipe.predict(cal_df))
        q_row = _finite_sample_row_quantile(cal_res, 0.10)
        q_gw = _group_weighted_quantile(cal_res, cal_df["group_id"], 0.10)
        q_gmax = _group_max_quantile(cal_res, cal_df["group_id"], 0.10)

        te_pred = pipe.predict(test_df)
        te_res = np.abs(y_te - te_pred)
        cov_gw = te_res <= q_gw
        cov_rw = te_res <= q_row
        tmp_g = pd.DataFrame({"g": test_df["group_id"].to_numpy(), "cov": cov_gw.astype(float)})

        m_path = DURABILITY_DIR / f"fatigue_{fs}_v1.joblib"
        joblib.dump(pipe, m_path)
        models_out[fs] = pipe

        eval_by_fs[fs] = {
            "model_id": f"fatigue_{fs}_v1",
            "model_version": "1.0.0-phase5",
            "model_family": sel["model_family"],
            "hyperparameters": sel["best_params"],
            "cv_metrics": {k: v for k, v in sel.items() if k != "best_params"},
            "calibration": {
                "calibration_rows": int(len(cal_df)),
                "calibration_groups": int(cal_df["group_id"].nunique()),
                "selected_method": "group_weighted",
                "q_row_wise_mpa": round(q_row, 2),
                "q_group_weighted_mpa": round(q_gw, 2),
                "q_group_max_mpa": round(q_gmax, 2),
                "selected_half_width_mpa": round(q_gw, 2),
            },
            "test_metrics": {
                "n_rows": int(len(test_df)),
                "n_groups": int(test_df["group_id"].nunique()),
                "mae_mpa": round(float(mean_absolute_error(y_te, te_pred)), 2),
                "rmse_mpa": round(float(root_mean_squared_error(y_te, te_pred)), 2),
                "r2": round(float(r2_score(y_te, te_pred)), 4),
                "group_weighted_row_coverage": round(float(cov_gw.mean()), 4),
                "group_weighted_group_coverage": round(float(tmp_g.groupby("g")["cov"].mean().mean()), 4),
                "row_wise_coverage": round(float(cov_rw.mean()), 4),
            },
            "artifact_path": str(m_path.relative_to(ROOT_DIR)).replace("\\", "/"),
            "artifact_sha256": sha256_file(m_path),
        }

    # Process comparison demo on a fixed F1 test steel across observed coherent HT regimes
    f1_meta = eval_by_fs["F1_process_design"]
    f1_engine = FatigueInferenceEngine(models_out["F1_process_design"], app_domain, f1_meta)
    demo_row = test_df[test_df["has_carburizing"] == 0].iloc[0]
    base_p = {el: float(demo_row[el]) for el in FATIGUE_ELEMENTS}
    base_p.update({c: None if pd.isna(demo_row[c]) else float(demo_row[c]) for c in FATIGUE_HT_COLS + ["RedRatio"]})
    base_p.update({f: int(demo_row[f]) for f in FATIGUE_STAGE_FLAGS})

    # Compare 3 observed NIMS HT templates (baseline Q&T vs lower-temper Q&T vs carburized-quenched)
    templates = train_df.groupby(FATIGUE_STAGE_FLAGS, as_index=False).first()
    proc_comp = []
    for _, tpl in templates.iterrows():
        cand = dict(base_p)
        for c in FATIGUE_HT_COLS:
            cand[c] = None if pd.isna(tpl[c]) else float(tpl[c])
        for f in FATIGUE_STAGE_FLAGS:
            cand[f] = int(tpl[f])
        r = f1_engine.predict(cand)
        proc_comp.append(
            {
                "route_flags": {f: cand[f] for f in FATIGUE_STAGE_FLAGS},
                "TT_C": cand["TT"],
                "fatigue_strength_mpa": r["prediction"]["fatigue_strength_mpa"],
                "calibrated_interval_90": r["prediction"]["calibrated_interval_90"],
                "applicability_status": r["applicability"]["status"],
            }
        )

    # Plot
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for fs, color, marker in [("F1_process_design", "#2b5c8f", "o"), ("F2_enhanced_inclusions", "#d95f02", "^")]:
        pred = models_out[fs].predict(test_df)
        axes[0].scatter(y_te, pred, s=26, alpha=0.75, marker=marker, color=color, label=f"{fs} (R²={eval_by_fs[fs]['test_metrics']['r2']:.3f})")
    lims = [min(y_te.min(), 200), max(y_te.max(), 1150)]
    axes[0].plot(lims, lims, "k--", linewidth=1.1)
    axes[0].set_xlabel("Measured Fatigue Strength at 10^7 Cycles (MPa)")
    axes[0].set_ylabel("Predicted Fatigue Strength (MPa)")
    axes[0].set_title("Fatigue Frozen Test (n=65, 26 groups)")
    axes[0].legend(fontsize=8)

    cv_df = pd.DataFrame(cv_rows)
    sns.barplot(data=cv_df, x="model_family", y="cv_rmse_mean", hue="feature_set", ax=axes[1])
    axes[1].set_ylabel("5-Fold Grouped CV RMSE (MPa)")
    axes[1].set_xlabel("Model Family")
    axes[1].set_title("Fatigue CV Ablation (Process Design vs +Inclusions)")
    axes[1].tick_params(axis="x", rotation=20)
    fig.tight_layout()
    plot_path = FIGURES_DIR / "phase5_fatigue_evaluation.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    summary = {
        "dataset_id": "nims_fatigue_data",
        "dataset_clean_sha256": sha256_file(PROCESSED_DIR / "fatigue_clean.csv"),
        "split_manifest_sha256": sha256_file(SPLITS_DIR / "fatigue_manifest.json"),
        "target_verified_definition": "Rotating-bending fatigue strength at 10^7 cycles (MPa), NIMS MatNavi / Agrawal & Choudhary (2014)",
        "cv_comparison": cv_rows,
        "models": eval_by_fs,
        "applicability_path": str(app_path.relative_to(ROOT_DIR)).replace("\\", "/"),
        "applicability_sha256": sha256_file(app_path),
        "process_comparison_demo": {
            "record_id": str(demo_row["record_id"]),
            "measured_fatigue_strength_mpa": float(demo_row["fatigue_strength_mpa"]),
            "scenarios": proc_comp,
        },
        "generated_plot": plot_path.name,
        "disclaimer": FATIGUE_DISCLAIMER,
    }
    (REPORTS_DIR / "phase5_fatigue_evaluation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
