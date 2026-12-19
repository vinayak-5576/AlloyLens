"""Phase 3 orchestrator: conformal calibration, train-only OOD, XAI, registry, and evaluation."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from alloylens.config import (
    BIRBILIS_ELEMENTS,
    FIGURES_DIR,
    PROCESSED_DIR,
    REPORTS_DIR,
    ROOT_DIR,
    SPLITS_DIR,
)
from alloylens.features.descriptors import DESCRIPTOR_COLS, ROUTE_BINARY_COLS, get_feature_whitelist
from alloylens.ingestion.provenance import sha256_file
from alloylens.inference.applicability import ApplicabilityDomain, InputValidationError
from alloylens.inference.calibration import evaluate_conformal_on_test, fit_conformal_calibrator
from alloylens.inference.engine import SteelInferenceEngine, dataframe_row_to_payload
from alloylens.inference.explain import compute_global_explanations
from alloylens.inference.registry import DEFAULT_REGISTRY_PATH, save_registry

ARTIFACTS_DIR = ROOT_DIR / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
TARGETS = ["ys_mpa", "uts_mpa", "ductility_pct"]


def make_phase3_plots(
    cal_summary: dict[str, Any],
    test_conformal: dict[str, Any],
    global_exp: dict[str, Any],
    test_ood_df: pd.DataFrame,
    figures_dir: Path,
) -> list[str]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    created: list[str] = []

    # 1. Conformal coverage & shift breakdown
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.0))
    for ax, tgt, label in zip(axes, TARGETS, ["YS (MPa)", "UTS (MPa)", "Ductility (%)"]):
        m_eval = test_conformal["targets"][tgt]
        methods = ["row_wise", "group_weighted", "group_max"]
        row_covs = [m_eval[m]["row_coverage"] * 100 for m in methods]
        grp_covs = [m_eval[m]["group_mean_coverage"] * 100 for m in methods]
        x = np.arange(len(methods))
        ax.bar(x - 0.18, row_covs, width=0.35, label="Test Row Coverage (%)", color="#3a7ca5")
        ax.bar(x + 0.18, grp_covs, width=0.35, label="Test Group-Mean Cov (%)", color="#e07b39")
        ax.axhline(90.0, color="k", linestyle="--", linewidth=1.1, label="90% Nominal Target")
        ax.set_xticks(x)
        ax.set_xticklabels(
            [f"{m}\n(+/-{m_eval[m]['half_width']:.1f})" for m in methods],
            fontsize=8,
        )
        ax.set_ylim(0, 105)
        ax.set_ylabel("Empirical Coverage (%)")
        ax.set_title(f"{label} Conformal Test Coverage")
        ax.legend(fontsize=7.5)
    fig.tight_layout()
    p1 = figures_dir / "phase3_conformal_coverage.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    created.append(p1.name)

    # 2. Global rolled-up feature importance
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))
    cat_colors = {"chemistry": "#2b5c8f", "processing": "#d95f02", "descriptors": "#1b9e77"}
    for ax, tgt, label in zip(axes, TARGETS, ["YS (MPa)", "UTS (MPa)", "Ductility (%)"]):
        top_feats = global_exp[tgt]["top_15_features"][:10][::-1]
        names = [f["feature"] for f in top_feats]
        shares = [f["share_pct"] for f in top_feats]
        colors = [cat_colors.get(f["category"], "#666666") for f in top_feats]
        ax.barh(names, shares, color=colors)
        ax.set_xlabel("Share of Mean |Contribution| (%)")
        ax.set_title(f"Global Feature Share: {label}")
    fig.tight_layout()
    p2 = figures_dir / "phase3_global_explanations.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    created.append(p2.name)

    # 3. Applicability tier vs test error
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    order = ["supported", "low_support", "unsupported"]
    for ax, err_col, title in [
        (axes[0], "ys_abs_err", "YS Absolute Error by Applicability Tier"),
        (axes[1], "uts_abs_err", "UTS Absolute Error by Applicability Tier"),
    ]:
        present = [t for t in order if (test_ood_df["app_status"] == t).any()]
        sns.boxplot(data=test_ood_df, x="app_status", y=err_col, order=present, ax=ax, color="#74a9cf")
        counts = test_ood_df["app_status"].value_counts().to_dict()
        ax.set_xticklabels([f"{t}\n(n={counts.get(t, 0)})" for t in present])
        ax.set_xlabel("Train-Calibrated Applicability Tier")
        ax.set_ylabel("Frozen Test |Error| (MPa)")
        ax.set_title(title)
    fig.tight_layout()
    p3 = figures_dir / "phase3_ood_error_stratification.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    created.append(p3.name)

    return created


def run_phase3() -> dict[str, Any]:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    clean_path = PROCESSED_DIR / "steel_primary_clean.csv"
    manifest_path = SPLITS_DIR / "steel_primary_manifest.json"
    df = pd.read_csv(clean_path)

    train_df = df[df["split"] == "train"].copy().reset_index(drop=True)
    cal_df = df[df["split"] == "calibration"].copy().reset_index(drop=True)
    test_df = df[df["split"] == "test"].copy().reset_index(drop=True)

    # Load frozen Phase 2 models (never retrain)
    models = {}
    metas = {}
    for tgt in TARGETS:
        m_path = MODELS_DIR / f"steel_{tgt}_v1.joblib"
        meta_path = MODELS_DIR / f"steel_{tgt}_v1_meta.json"
        models[tgt] = joblib.load(m_path)
        metas[tgt] = json.loads(meta_path.read_text(encoding="utf-8"))

    # 1. Fit train-only Applicability Domain & save artifact
    print("Fitting train-only ApplicabilityDomain...", flush=True)
    app_domain = ApplicabilityDomain.fit_from_train(train_df)
    app_path = ARTIFACTS_DIR / "applicability_domain.json"
    app_path.write_text(json.dumps(app_domain.to_dict(), indent=2), encoding="utf-8")
    app_sha = sha256_file(app_path)

    # 2. Fit 90% split-conformal calibration strictly on untouched calibration split
    print("Calibrating 90% split-conformal intervals on calibration (n=268, G=54)...", flush=True)
    cal_summary = fit_conformal_calibrator(cal_df, models, alpha=0.10)

    # 3. Compute global rolled-up explanations on train
    print("Computing global original-feature explanations on train...", flush=True)
    global_exp = {}
    for tgt in TARGETS:
        global_exp[tgt] = compute_global_explanations(models[tgt], train_df)

    # 4. Build and save Model Registry (artifacts/registry.json)
    clean_sha = sha256_file(clean_path)
    manifest_sha = sha256_file(manifest_path)

    registry_models = {}
    for tgt in TARGETS:
        m_meta = metas[tgt]
        m_path = ROOT_DIR / m_meta["artifact_path"]
        registry_models[tgt] = {
            "model_id": m_meta["model_id"],
            "model_version": m_meta["model_version"],
            "target": tgt,
            "unit": m_meta["target_unit"],
            "model_family": m_meta["model_family"],
            "feature_set": m_meta["feature_set"],
            "feature_schema": m_meta["feature_whitelist"],
            "hyperparameters": m_meta["hyperparameters"],
            "artifact_path": m_meta["artifact_path"],
            "artifact_sha256": sha256_file(m_path),
            "cv_metrics": m_meta["cv_metrics"],
            "test_metrics": m_meta["test_metrics"],
            "calibration": cal_summary["targets"][tgt],
            "global_explanation": global_exp[tgt],
            "limitations": m_meta["limitations"],
        }

    registry_data = {
        "engine_id": "primary_steel_engine_v1",
        "registry_version": "1.0.0-phase3",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_id": "birbilis_steel_2025",
        "dataset_clean_sha256": clean_sha,
        "split_manifest_sha256": manifest_sha,
        "supported_domain": {
            "alloy_family": "Conventional and specialty Fe-based steels (Fe >= 50 wt.%, sum in [98.5, 101.5] wt.%)",
            "supported_clusters": list(range(11)),
            "blocked_clusters": [11],
            "elements_wt_pct": BIRBILIS_ELEMENTS,
            "route_flags": ROUTE_BINARY_COLS,
            "descriptors_e3": DESCRIPTOR_COLS,
        },
        "applicability": {
            "artifact_path": "artifacts/applicability_domain.json",
            "artifact_sha256": app_sha,
            "thresholds": app_domain.state["thresholds"],
        },
        "calibration": cal_summary,
        "models": registry_models,
    }
    save_registry(registry_data, DEFAULT_REGISTRY_PATH)

    # 5. Load SteelInferenceEngine FROM registry (verifying SHA-256 hashes)
    engine = SteelInferenceEngine.from_registry(DEFAULT_REGISTRY_PATH)

    # 6. Evaluate conformal coverage on frozen test
    tr_chem = train_df[BIRBILIS_ELEMENTS].to_numpy(dtype=float)
    te_chem = test_df[BIRBILIS_ELEMENTS].to_numpy(dtype=float)
    test_dist = np.abs(te_chem[:, None, :] - tr_chem[None, :, :]).max(axis=2).min(axis=1)
    test_conformal = evaluate_conformal_on_test(test_df, models, cal_summary, test_dist)

    # 7. Evaluate OOD statuses & offline equivalence across all 274 test rows + 268 cal rows
    print("Evaluating SteelInferenceEngine across frozen test & scenario suite...", flush=True)
    offline_preds = pd.read_csv(REPORTS_DIR / "phase2_test_predictions.csv")

    cal_status_counts: dict[str, int] = {"supported": 0, "low_support": 0, "unsupported": 0}
    for _, r in cal_df.iterrows():
        st = app_domain.assess(dataframe_row_to_payload(r))["status"]
        cal_status_counts[st] += 1

    test_records = []
    max_offline_diff = {t: 0.0 for t in TARGETS}
    for i, r in test_df.iterrows():
        res = engine.predict(dataframe_row_to_payload(r), explain=False)
        for t, off_col in [("ys_mpa", "ys_pred"), ("uts_mpa", "uts_pred"), ("ductility_pct", "ductility_pred")]:
            diff = abs(res["predictions"][t]["value"] - float(offline_preds.loc[i, off_col]))
            max_offline_diff[t] = max(max_offline_diff[t], diff)

        test_records.append(
            {
                "record_id": r["record_id"],
                "cluster_id": int(r["cluster_id"]),
                "app_status": res["applicability"]["status"],
                "reliable_allowed": res["reliable_inference_allowed"],
                "overall_linf": res["applicability"]["overall_linf_wt_pct"],
                "ys_abs_err": abs(res["predictions"]["ys_mpa"]["value"] - float(r["ys_mpa"])),
                "uts_abs_err": abs(res["predictions"]["uts_mpa"]["value"] - float(r["uts_mpa"])),
                "duc_abs_err": abs(res["predictions"]["ductility_pct"]["value"] - float(r["ductility_pct"])),
                "is_physically_consistent": res["physical_validity"]["is_physically_consistent"],
            }
        )

    test_ood_df = pd.DataFrame(test_records)
    ood_tier_summary = {}
    for st in ["supported", "low_support", "unsupported"]:
        sub = test_ood_df[test_ood_df["app_status"] == st]
        if len(sub) > 0:
            ood_tier_summary[st] = {
                "n_rows": int(len(sub)),
                "ys_mae": round(float(sub["ys_abs_err"].mean()), 2),
                "uts_mae": round(float(sub["uts_abs_err"].mean()), 2),
                "ductility_mae": round(float(sub["duc_abs_err"].mean()), 2),
            }

    # 8. Representative Scenario Checks (supported, low-support, blocked C11, non-steel OOD, invalid/contradictory)
    scenarios = {}

    # S1: Supported real test steel (Cluster 6 Oil Q&T)
    s1_row = test_df[test_df["cluster_id"] == 6].iloc[0]
    s1_out = engine.predict(dataframe_row_to_payload(s1_row), explain=True)
    scenarios["supported_test_example"] = {
        "record_id": s1_row["record_id"],
        "grade": s1_row["grade_name_raw"],
        "cluster_id": int(s1_row["cluster_id"]),
        "measured": {
            "ys_mpa": float(s1_row["ys_mpa"]),
            "uts_mpa": float(s1_row["uts_mpa"]),
            "ductility_pct": float(s1_row["ductility_pct"]),
        },
        "engine_output": s1_out,
    }

    # S2: Blocked Cluster 11 test steel (also triggers YS > UTS physical violation!)
    s2_row = test_df[test_df["cluster_id"] == 11].iloc[0]
    s2_out = engine.predict(dataframe_row_to_payload(s2_row), explain=True)
    scenarios["blocked_cluster11_ys_gt_uts"] = {
        "record_id": s2_row["record_id"],
        "grade": s2_row["grade_name_raw"],
        "cluster_id": int(s2_row["cluster_id"]),
        "engine_output": s2_out,
    }

    # S3: Unfamiliar high-alloy stainless/maraging steel (OOD)
    s3_payload = {el: 0.0 for el in BIRBILIS_ELEMENTS}
    s3_payload.update({"Fe": 69.0, "Ni": 18.0, "Co": 8.0, "Mo": 4.0, "Ti": 0.8, "Al": 0.2})
    s3_payload.update(
        {
            "cluster_id": 6,
            "quench_medium": "oil",
            "cooling_mode": "oil",
            "route_carburized": 0,
            "route_mock_or_pseudo_carburized": 0,
            "route_normalized": 0,
            "route_annealed": 0,
            "route_quenched": 1,
            "route_tempered": 1,
            "route_cold_worked": 0,
            "route_hot_rolled": 0,
            "route_grade_spec_only": 0,
        }
    )
    scenarios["unfamiliar_maraging_ood"] = engine.predict(s3_payload, explain=True)

    # S4: Non-steel copper alloy (Fe=5%, Cu=95%)
    s4_payload = dict(s3_payload)
    for el in BIRBILIS_ELEMENTS:
        s4_payload[el] = 0.0
    s4_payload.update({"Fe": 5.0, "Cu": 95.0, "cluster_id": 1, "quench_medium": "none", "cooling_mode": "unspecified", "route_quenched": 0, "route_tempered": 0, "route_hot_rolled": 1})
    scenarios["non_steel_copper_alloy"] = engine.predict(s4_payload, explain=False)

    # S5 & S6: Invalid / contradictory rejections
    bad_neg = dataframe_row_to_payload(s1_row)
    bad_neg["C"] = -0.2
    try:
        engine.predict(bad_neg)
        scenarios["invalid_negative_c"] = {"rejected": False}
    except InputValidationError as exc:
        scenarios["invalid_negative_c"] = {"rejected": True, "error": str(exc)}

    bad_contra = dataframe_row_to_payload(s1_row)
    bad_contra["quench_medium"] = "water"  # Cluster 6 Oil Q&T contradicts water quench
    try:
        engine.predict(bad_contra)
        scenarios["contradictory_processing"] = {"rejected": False}
    except InputValidationError as exc:
        scenarios["contradictory_processing"] = {"rejected": True, "error": str(exc)}

    # 9. Plots & Evaluation Report JSON
    plots = make_phase3_plots(cal_summary, test_conformal, global_exp, test_ood_df, FIGURES_DIR)

    phase3_eval = {
        "calibration_summary": cal_summary,
        "frozen_test_conformal_evaluation": test_conformal,
        "applicability_thresholds": app_domain.state["thresholds"],
        "calibration_ood_tier_counts": cal_status_counts,
        "test_ood_tier_summary": ood_tier_summary,
        "offline_vs_engine_max_abs_diff": max_offline_diff,
        "global_explanations": global_exp,
        "scenarios": scenarios,
        "generated_plots": plots,
    }
    (REPORTS_DIR / "phase3_evaluation.json").write_text(json.dumps(phase3_eval, indent=2), encoding="utf-8")

    print("Phase 3 complete.")
    for tgt in TARGETS:
        gw = test_conformal["targets"][tgt]["group_weighted"]
        rw = test_conformal["targets"][tgt]["row_wise"]
        gm = test_conformal["targets"][tgt]["group_max"]
        print(
            f"  {tgt}: GW half-width=+/-{gw['half_width']:.2f} | "
            f"Test row cov={gw['row_coverage']*100:.1f}%, group cov={gw['group_mean_coverage']*100:.1f}% | "
            f"RW cov={rw['row_coverage']*100:.1f}% | GMax(+/-{gm['half_width']:.1f}) cov={gm['row_coverage']*100:.1f}%"
        )
    print("  Test OOD tiers:", ood_tier_summary)
    print("  Max offline diff:", max_offline_diff)
    return phase3_eval


if __name__ == "__main__":
    run_phase3()
