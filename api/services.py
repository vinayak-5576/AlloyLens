"""Service helpers for schemas, presets, guarded inference, datasets, evidence, and export."""

from __future__ import annotations

import csv
import html
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from alloylens.config import (
    BIRBILIS_CLUSTER_DISPLAY_NAMES,
    BIRBILIS_ELEMENTS,
    CREEP_ELEMENTS,
    FATIGUE_ELEMENTS,
    FATIGUE_HT_COLS,
    FATIGUE_INCLUSION_COLS,
    FIGURES_DIR,
    MANIFESTS_DIR,
    PROCESSED_DIR,
    REPORTS_DIR,
    ROOT_DIR,
)
from alloylens.durability.creep_engine import (
    CREEP_HT_CAT_COLS,
    CREEP_HT_NUMERIC_COLS,
    CREEP_SCREENING_DISCLAIMER,
)
from alloylens.durability.fatigue_engine import (
    FATIGUE_DISCLAIMER,
    FATIGUE_STAGE_FLAGS,
    FatigueValidationError,
)
from alloylens.durability.fatigue_guard import FatigueGuardError
from alloylens.features.descriptors import ROUTE_BINARY_COLS
from alloylens.inference.engine import SCREENING_DISCLAIMER, dataframe_row_to_payload
from api.sanitize import ensure_finite_json
from api.schemas import ExportRequest
from api.state import WorkbenchState

ALLOWED_EVIDENCE_REPORTS = {
    "phase2": REPORTS_DIR / "phase2_evaluation.json",
    "phase3": REPORTS_DIR / "phase3_evaluation.json",
    "phase4": REPORTS_DIR / "phase4_benchmark.json",
    "phase5_creep": REPORTS_DIR / "phase5_creep_evaluation.json",
    "phase5_fatigue": REPORTS_DIR / "phase5_fatigue_evaluation.json",
    "splits": REPORTS_DIR / "split_coverage.json",
    "model_cards": ROOT_DIR / "docs" / "MODEL_CARDS.md",
}

ALLOWED_DATASET_CLEAN_FILES = {
    "birbilis_steel_2025": PROCESSED_DIR / "steel_primary_clean.csv",
    "cambridge_creep_taka": PROCESSED_DIR / "creep_clean.csv",
    "nims_fatigue_data": PROCESSED_DIR / "fatigue_clean.csv",
    "matminer_steel_strength": PROCESSED_DIR / "matminer_aux_clean.csv",
}


def build_schema_response(state: WorkbenchState, engine: str) -> dict[str, Any]:
    if engine == "steel":
        if not state.steel_available or state.steel_engine is None:
            raise RuntimeError(state.steel_error or "Steel engine unavailable")
        raw_schema = state.steel_engine.get_schema()
        raw_schema["units"] = {
            "composition": "wt.%",
            "ys_mpa": "MPa",
            "uts_mpa": "MPa",
            "ductility_pct": "%",
        }
        raw_schema["targets"] = ["ys_mpa", "uts_mpa", "ductility_pct"]
        raw_schema["blocked_clusters"] = [11]
        raw_schema["max_design_budget"] = 500
        raw_schema["disclaimer"] = SCREENING_DISCLAIMER
        return ensure_finite_json(raw_schema)

    if engine == "creep":
        if not state.creep_available or state.creep_engine is None:
            raise RuntimeError(state.creep_error or "Creep engine unavailable")
        app_state = state.creep_engine.applicability.state
        return ensure_finite_json(
            {
                "engine_id": "creep_rupture_v1",
                "engine_version": state.creep_engine.metadata["model_version"],
                "elements_wt_pct": CREEP_ELEMENTS,
                "element_bounds_train": app_state["element_bounds"],
                "subfamily_bounds_train": app_state["subfamily_bounds"],
                "supported_subfamilies": ["2.25Cr_low_alloy", "9_to_12Cr_ferritic_martensitic"],
                "blocked_subfamilies": ["other_Cr_transitional"],
                "cooling_codes": {"0": "furnace", "1": "air", "2": "oil", "3": "water"},
                "heat_treatment_numeric_cols": CREEP_HT_NUMERIC_COLS,
                "heat_treatment_categorical_cols": CREEP_HT_CAT_COLS,
                "units": {
                    "composition": "wt.%",
                    "rupture_stress_mpa": "MPa (applied uniaxial stress, NOT pressure)",
                    "temperature_k": "K (or temperature_c in C)",
                    "norm_temp_k": "K",
                    "temper_temp_k": "K",
                    "anneal_temp_k": "K",
                    "norm_time_h": "hours",
                    "temper_time_h": "hours",
                    "anneal_time_h": "hours",
                    "output": "hours (calibrated in log10(h))",
                },
                "calibration": state.creep_engine.metadata["calibration"],
                "disclaimer": CREEP_SCREENING_DISCLAIMER,
            }
        )

    if engine == "fatigue":
        if not state.fatigue_available or state.fatigue_f1 is None or state.fatigue_guard is None:
            raise RuntimeError(state.fatigue_error or "Fatigue engine unavailable")
        app_state = state.fatigue_f1.applicability.state
        return ensure_finite_json(
            {
                "engine_id": "nims_fatigue_engine",
                "engine_version": state.fatigue_f1.metadata["model_version"],
                "guard_version": state.fatigue_guard.state["guard_version"],
                "elements_wt_pct": FATIGUE_ELEMENTS,
                "element_bounds_train": app_state["element_bounds"],
                "redratio_bounds_train": app_state["redratio_bounds"],
                "stage_flags_binary": FATIGUE_STAGE_FLAGS,
                "heat_treatment_cols": FATIGUE_HT_COLS,
                "inclusion_cols_f2_only": FATIGUE_INCLUSION_COLS,
                "inclusion_bounds_f2": state.fatigue_guard.state["inclusion_bounds_f2"],
                "observed_recipes": [
                    {
                        "recipe_id": r["recipe_id"],
                        "label": r["label"],
                        "flags": r["flags"],
                        "train_row_count": r["train_row_count"],
                        "train_group_count": r["train_group_count"],
                        "active_param_columns": r["active_param_columns"],
                        "param_bounds": r["param_bounds"],
                        "default_ht_params": r["default_ht_params"],
                        "limited_evidence": r["limited_evidence"],
                        "warnings": r["warnings"],
                    }
                    for r in state.fatigue_guard.state["observed_recipes"]
                ],
                "units": {
                    "composition": "wt.%",
                    "NT": "C",
                    "THT": "C",
                    "CT": "C",
                    "DT": "C",
                    "QmT": "C",
                    "TT": "C",
                    "THt": "min",
                    "Ct": "min",
                    "Dt": "min",
                    "Tt": "min",
                    "THQCr": "C/s or rate code",
                    "TCr": "C/s or rate code",
                    "RedRatio": "forging reduction ratio (dimensionless)",
                    "dA": "inclusion index (F2 only)",
                    "dB": "inclusion index (F2 only)",
                    "dC": "inclusion index (F2 only)",
                    "output": "MPa (rotating-bending fatigue strength at 10^7 cycles)",
                },
                "disclaimer": FATIGUE_DISCLAIMER,
            }
        )

    raise KeyError(f"Unknown engine '{engine}'")


def build_presets_response(state: WorkbenchState, engine: str) -> dict[str, Any]:
    if engine == "steel":
        if not state.steel_available or state.steel_train_df is None:
            raise RuntimeError(state.steel_error or "Steel engine unavailable")
        df = state.steel_train_df
        picks = []
        # Representative training examples across non-blocked clusters
        for cid in [6, 1, 2, 0]:
            sub = df[df["cluster_id"] == cid]
            if len(sub) > 0:
                picks.append(sub.iloc[0])
        presets = []
        for row in picks:
            payload = dataframe_row_to_payload(row)
            presets.append(
                {
                    "preset_id": str(row["record_id"]),
                    "label": f"{row['grade_name_raw']} ({BIRBILIS_CLUSTER_DISPLAY_NAMES[int(row['cluster_id'])]})",
                    "provenance": "observed_training_reference",
                    "payload": payload,
                    "observed_reference_targets": {
                        "ys_mpa": float(row["ys_mpa"]),
                        "uts_mpa": float(row["uts_mpa"]),
                        "ductility_pct": float(row["ductility_pct"]),
                    },
                }
            )
        return ensure_finite_json({"engine": "steel", "presets": presets})

    if engine == "creep":
        if not state.creep_available or state.creep_train_df is None:
            raise RuntimeError(state.creep_error or "Creep engine unavailable")
        df = state.creep_train_df
        picks = []
        for subfam in ["9_to_12Cr_ferritic_martensitic", "2.25Cr_low_alloy"]:
            sub = df[df["steel_subfamily"] == subfam]
            if len(sub) > 0:
                picks.append(sub.iloc[0])
        presets = []
        for row in picks:
            payload: dict[str, Any] = {el: float(row[el]) for el in CREEP_ELEMENTS}
            for col in [
                "rupture_stress_mpa",
                "temperature_k",
                "norm_temp_k",
                "norm_time_h",
                "norm_cooling_code",
                "temper_temp_k",
                "temper_time_h",
                "temper_cooling_code",
                "is_annealed",
                "anneal_temp_k",
                "anneal_time_h",
                "anneal_cooling_code",
            ]:
                val = row[col]
                payload[col] = None if pd.isna(val) else (int(val) if col.endswith("_code") or col == "is_annealed" else float(val))
            presets.append(
                {
                    "preset_id": str(row["record_id"]),
                    "label": f"{row['steel_subfamily']} (Cr={row['Cr']:.2f} wt.%, T={row['temperature_k']:.0f} K, {row['rupture_stress_mpa']:.0f} MPa)",
                    "subfamily": str(row["steel_subfamily"]),
                    "provenance": "observed_training_reference",
                    "payload": payload,
                    "observed_reference_targets": {
                        "lifetime_h": float(row["lifetime_h"]),
                        "log10_lifetime_h": float(row["log10_lifetime_h"]),
                    },
                }
            )
        return ensure_finite_json({"engine": "creep", "presets": presets})

    if engine == "fatigue":
        if not state.fatigue_available or state.fatigue_train_df is None:
            raise RuntimeError(state.fatigue_error or "Fatigue engine unavailable")
        df = state.fatigue_train_df
        picks = []
        th_sub = df[(df["has_through_hardening"] == 1) & (df["has_carburizing"] == 0)]
        if len(th_sub) > 0:
            picks.append(("Through-Hardened + Tempered Training Steel", th_sub.iloc[0], False))
        carb_sub = df[df["has_carburizing"] == 1]
        if len(carb_sub) > 0:
            picks.append(("Carburized Training Steel (Limited Evidence)", carb_sub.iloc[0], True))
        presets = []
        for title, row, lim in picks:
            payload: dict[str, Any] = {el: float(row[el]) for el in FATIGUE_ELEMENTS}
            for col in FATIGUE_HT_COLS + ["RedRatio"] + FATIGUE_INCLUSION_COLS:
                val = row[col]
                payload[col] = None if pd.isna(val) else float(val)
            for flag in FATIGUE_STAGE_FLAGS:
                payload[flag] = int(row[flag])
            presets.append(
                {
                    "preset_id": str(row["record_id"]),
                    "label": f"{title} ({row['record_id']}, C={row['C']:.2f} wt.%)",
                    "limited_evidence": lim,
                    "provenance": "observed_training_reference",
                    "payload": payload,
                    "observed_reference_targets": {
                        "fatigue_strength_mpa": float(row["fatigue_strength_mpa"]),
                    },
                }
            )
        return ensure_finite_json({"engine": "fatigue", "presets": presets})

    raise KeyError(f"Unknown engine '{engine}'")


def predict_fatigue_with_guard(
    state: WorkbenchState,
    payload: dict[str, Any],
    feature_set: str = "F1_process_design",
) -> dict[str, Any]:
    if not state.fatigue_available or state.fatigue_guard is None:
        raise RuntimeError(state.fatigue_error or "Fatigue engine unavailable")
    engine = state.fatigue_f1 if feature_set == "F1_process_design" else state.fatigue_f2
    if engine is None:
        raise RuntimeError("Requested fatigue model unavailable.")

    guard_res = state.fatigue_guard.assess_and_validate(
        payload, feature_set=feature_set, require_exact_template=True
    )
    raw_res = engine.predict(payload)

    chem_status = raw_res["applicability"]["status"]
    route_status = guard_res["route_status"]

    # Combined joint chemistry + route applicability gate
    if chem_status == "unsupported" or route_status == "unsupported":
        joint_status = "unsupported"
        reliable = False
    elif chem_status == "low_support" or route_status == "low_support":
        joint_status = "low_support"
        reliable = True
    else:
        joint_status = "supported"
        reliable = True

    combined_reasons = list(raw_res["applicability"]["reasons"]) + list(guard_res["reasons"])
    warnings = list(guard_res["warnings"])

    if not reliable:
        raw_res["status"] = "blocked_unsupported"
        raw_res["reliable_inference_allowed"] = False
        raw_res["prediction"]["calibrated_interval_90"] = None
        raw_res["prediction"]["interval_unavailable_reason"] = (
            "Interval suppressed because chemistry or processing route/template is outside training support."
        )
    raw_res["applicability"]["chemistry_status"] = chem_status
    raw_res["applicability"]["route_status"] = route_status
    raw_res["applicability"]["status"] = joint_status
    raw_res["applicability"]["reliable_inference_allowed"] = reliable
    raw_res["applicability"]["reasons"] = combined_reasons
    raw_res["route_guard"] = guard_res
    raw_res["limited_evidence"] = bool(guard_res["limited_evidence"])
    raw_res["warnings"] = warnings
    raw_res["feature_set"] = feature_set
    return ensure_finite_json(raw_res)


def compare_fatigue_recipes(
    state: WorkbenchState,
    composition_wt_pct: dict[str, float],
    red_ratio: float | None = None,
    recipe_ids: list[str] | None = None,
    dA: float | None = None,
    dB: float | None = None,
    dC: float | None = None,
    feature_set: str = "F1_process_design",
) -> dict[str, Any]:
    if not state.fatigue_available or state.fatigue_guard is None:
        raise RuntimeError(state.fatigue_error or "Fatigue engine unavailable")

    for el in FATIGUE_ELEMENTS:
        if el not in composition_wt_pct:
            raise FatigueValidationError(f"Missing required fatigue element '{el}'.")

    recipes = state.fatigue_guard.state["observed_recipes"]
    if recipe_ids is not None:
        wanted = set(recipe_ids)
        recipes = [r for r in recipes if r["recipe_id"] in wanted]
        if not recipes:
            raise FatigueGuardError("No valid fatigue recipe_ids matched the train-only recipe catalog.")

    results: list[dict[str, Any]] = []
    for r in recipes:
        payload: dict[str, Any] = {el: float(composition_wt_pct[el]) for el in FATIGUE_ELEMENTS}
        for col, val in r["default_ht_params"].items():
            payload[col] = val
        if red_ratio is not None:
            payload["RedRatio"] = float(red_ratio)
        for flag, fval in r["flags"].items():
            payload[flag] = int(fval)
        if feature_set == "F2_enhanced_inclusions":
            payload["dA"] = dA
            payload["dB"] = dB
            payload["dC"] = dC

        try:
            pred = predict_fatigue_with_guard(
                state,
                payload,
                feature_set=feature_set,
            )
        except FatigueGuardError as exc:
            # e.g., custom RedRatio outside this recipe's observed training bounds
            pred = {
                "status": "blocked_unsupported",
                "reliable_inference_allowed": False,
                "prediction": {"fatigue_strength_mpa": None, "calibrated_interval_90": None},
                "applicability": {"status": "unsupported", "reasons": [str(exc)]},
                "limited_evidence": bool(r["limited_evidence"]),
                "warnings": list(r["warnings"]),
            }

        results.append(
            {
                "recipe_id": r["recipe_id"],
                "recipe_label": r["label"],
                "flags": r["flags"],
                "train_row_count": r["train_row_count"],
                "train_group_count": r["train_group_count"],
                "limited_evidence": bool(r["limited_evidence"]),
                "warnings": pred.get("warnings", r["warnings"]),
                "status": pred["status"],
                "reliable_inference_allowed": pred["reliable_inference_allowed"],
                "applicability_status": pred["applicability"]["status"],
                "reasons": pred["applicability"]["reasons"],
                "fatigue_strength_mpa": pred["prediction"]["fatigue_strength_mpa"],
                "calibrated_interval_90": pred["prediction"]["calibrated_interval_90"],
                "used_payload": payload,
            }
        )

    return ensure_finite_json(
        {
            "engine": "nims_fatigue_engine",
            "feature_set": feature_set,
            "guard_version": state.fatigue_guard.state["guard_version"],
            "comparisons": results,
            "disclaimer": (
                FATIGUE_DISCLAIMER
                + " Comparisons reflect statistical model associations across observed training recipes, not experimental causal effects."
            ),
        }
    )


def build_datasets_inventory() -> dict[str, Any]:
    manifest_path = MANIFESTS_DIR / "datasets.csv"
    df = pd.read_csv(manifest_path)
    split_cov = json.loads((REPORTS_DIR / "split_coverage.json").read_text(encoding="utf-8"))
    records = []
    for _, r in df.iterrows():
        ds_id = str(r["dataset_id"])
        rec = {
            "dataset_id": ds_id,
            "alloy_family": str(r["alloy_family"]),
            "source_author_year": str(r["source_author_year"]),
            "origin_url_doi": str(r["origin_url_doi"]),
            "license_reuse_status": str(r["license_reuse_status"]),
            "raw_rows": int(r["raw_rows"]),
            "target_units": str(r["target_units"]),
            "composition_basis": str(r["composition_basis"]),
            "phase0_role": str(r["phase0_role"]),
            "quarantined": ds_id == "alloys_csv",
            "summary_available": ds_id in ALLOWED_DATASET_CLEAN_FILES,
        }
        if ds_id == "birbilis_steel_2025":
            rec["usable_rows"] = 1942
            rec["split_summary"] = split_cov.get("steel_primary", {}).get("splits")
        elif ds_id == "cambridge_creep_taka":
            rec["usable_rows"] = 2066
            rec["split_summary"] = split_cov.get("creep", {}).get("splits")
        elif ds_id == "nims_fatigue_data":
            rec["usable_rows"] = 437
            rec["split_summary"] = split_cov.get("fatigue", {}).get("splits")
        elif ds_id == "matminer_steel_strength":
            rec["usable_rows"] = 312
        records.append(rec)
    return ensure_finite_json(
        {
            "datasets": records,
            "redistribution_policy": (
                "Aggregate distributions and bounded reference lookups are enabled locally. "
                "Bulk raw dataset redistribution and quarantined datasets (alloys_csv) are disabled."
            ),
        }
    )


def _histogram(series: pd.Series, bins: int = 12) -> list[dict[str, Any]]:
    clean = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
    if len(clean) == 0:
        return []
    counts, edges = np.histogram(clean, bins=bins)
    return [
        {"bin_start": round(float(edges[i]), 4), "bin_end": round(float(edges[i + 1]), 4), "count": int(counts[i])}
        for i in range(len(counts))
    ]


def build_dataset_summary(
    dataset_id: str,
    split: str | None = None,
    subfamily: str | None = None,
    cluster_id: int | None = None,
    limit: int = 15,
) -> dict[str, Any]:
    if dataset_id == "alloys_csv":
        raise PermissionError("Dataset 'alloys_csv' is quarantined and blocked due to unit ambiguity and unverified license.")
    if dataset_id == "borg_hea_2020":
        raise PermissionError("Dataset 'borg_hea_2020' is deferred beyond Phase 6 and has no active engine summary.")
    if dataset_id not in ALLOWED_DATASET_CLEAN_FILES:
        raise KeyError(f"Unknown or unsupported dataset_id '{dataset_id}'.")

    limit = max(1, min(int(limit), 25))
    df = pd.read_csv(ALLOWED_DATASET_CLEAN_FILES[dataset_id])

    total_clean_rows = int(len(df))
    if split is not None:
        if "split" not in df.columns:
            raise ValueError(f"Dataset '{dataset_id}' has no train/cal/test splits (auxiliary composition-only).")
        df = df[df["split"] == split]
    if subfamily is not None and "steel_subfamily" in df.columns:
        df = df[df["steel_subfamily"] == subfamily]
    if cluster_id is not None and "cluster_id" in df.columns:
        df = df[df["cluster_id"] == int(cluster_id)]

    missing_summary = {
        col: round(float(df[col].isna().mean() * 100.0), 2)
        for col in df.columns
        if df[col].isna().any()
    }

    histograms: dict[str, Any] = {}
    distributions: dict[str, Any] = {}
    sample_cols: list[str] = ["record_id"]

    if dataset_id == "birbilis_steel_2025":
        for t in ["ys_mpa", "uts_mpa", "ductility_pct"]:
            histograms[t] = _histogram(df[t], bins=14)
        distributions["split_counts"] = df["split"].value_counts().to_dict()
        distributions["cluster_counts"] = {str(k): int(v) for k, v in df["cluster_id"].value_counts().sort_index().items()}
        sample_cols = ["record_id", "grade_name_raw", "cluster_id", "C", "Cr", "Mn", "Ni", "Mo", "ys_mpa", "uts_mpa", "ductility_pct", "split"]
    elif dataset_id == "cambridge_creep_taka":
        histograms["log10_lifetime_h"] = _histogram(df["log10_lifetime_h"], bins=14)
        histograms["rupture_stress_mpa"] = _histogram(df["rupture_stress_mpa"], bins=12)
        histograms["temperature_k"] = _histogram(df["temperature_k"], bins=12)
        distributions["split_counts"] = df["split"].value_counts().to_dict()
        distributions["subfamily_counts"] = df["steel_subfamily"].value_counts().to_dict()
        sample_cols = ["record_id", "steel_subfamily", "C", "Cr", "Mo", "rupture_stress_mpa", "temperature_k", "lifetime_h", "is_annealed", "split"]
    elif dataset_id == "nims_fatigue_data":
        histograms["fatigue_strength_mpa"] = _histogram(df["fatigue_strength_mpa"], bins=12)
        distributions["split_counts"] = df["split"].value_counts().to_dict()
        distributions["carburized_counts"] = {str(k): int(v) for k, v in df["has_carburizing"].value_counts().items()}
        sample_cols = ["record_id", "C", "Cr", "Ni", "Mo", "has_through_hardening", "has_carburizing", "has_tempering", "RedRatio", "fatigue_strength_mpa", "split"]
    elif dataset_id == "matminer_steel_strength":
        for t in ["ys_mpa", "uts_mpa", "ductility_pct"]:
            histograms[t] = _histogram(df[t], bins=12)
        sample_cols = ["record_id", "formula", "c", "cr", "ni", "mo", "ys_mpa", "uts_mpa", "ductility_pct"]

    sample_rows = df[sample_cols].head(limit).to_dict(orient="records")
    return ensure_finite_json(
        {
            "dataset_id": dataset_id,
            "total_clean_rows": total_clean_rows,
            "filtered_rows": int(len(df)),
            "group_count": int(df["group_id"].nunique()) if "group_id" in df.columns else None,
            "missingness_pct": missing_summary,
            "histograms": histograms,
            "distributions": distributions,
            "reference_sample_limit": limit,
            "reference_sample": sample_rows,
            "redistribution_note": "Bounded reference sample for local inspection only; raw source dataset export is disabled.",
        }
    )


def build_evidence_report(report_id: str) -> dict[str, Any]:
    if report_id == "index":
        figs = sorted([p.name for p in FIGURES_DIR.glob("*.png")])
        return {
            "available_reports": sorted(ALLOWED_EVIDENCE_REPORTS.keys()),
            "available_figures": figs,
        }
    if report_id not in ALLOWED_EVIDENCE_REPORTS:
        raise KeyError(f"Unknown evidence report '{report_id}'.")
    path = ALLOWED_EVIDENCE_REPORTS[report_id]
    if path.suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if report_id == "phase2":
            csv_df = pd.read_csv(REPORTS_DIR / "phase2_cv_results.csv")
            data["cv_results_table"] = csv_df.to_dict(orient="records")
        elif report_id == "phase5_creep":
            csv_df = pd.read_csv(REPORTS_DIR / "phase5_creep_cv_results.csv")
            data["cv_results_table"] = csv_df.to_dict(orient="records")
        elif report_id == "phase5_fatigue":
            csv_df = pd.read_csv(REPORTS_DIR / "phase5_fatigue_cv_results.csv")
            data["cv_results_table"] = csv_df.to_dict(orient="records")
        return ensure_finite_json(data)
    return {"report_id": report_id, "format": "markdown", "content": path.read_text(encoding="utf-8")}


def render_export(req: ExportRequest) -> tuple[str, str, str]:
    clean_items = ensure_finite_json([item.model_dump() for item in req.items])
    export_obj = {
        "report_title": req.report_title,
        "export_policy": "Contains selected user inputs, model outputs, versions, and disclaimers only. Source datasets are not bundled.",
        "item_count": len(clean_items),
        "items": clean_items,
    }

    if req.format == "json":
        return json.dumps(export_obj, indent=2), "application/json", "alloylens_export.json"

    if req.format == "csv":
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["label", "engine", "model_version", "status", "provenance", "inputs_json", "units_json", "outputs_json", "assumptions", "disclaimer"])
        for it in clean_items:
            writer.writerow([
                it["label"],
                it["engine"],
                it["model_version"],
                it["status"],
                it["provenance"],
                json.dumps(it["inputs"]),
                json.dumps(it["units"]),
                json.dumps(it["outputs"]),
                " | ".join(it.get("assumptions", [])),
                it.get("disclaimer", ""),
            ])
        return buf.getvalue(), "text/csv", "alloylens_export.csv"

    # Print-friendly clean HTML report
    cards_html = []
    for it in clean_items:
        cards_html.append(
            f"""
            <section style="border:1px solid #cbd5e1;border-radius:8px;padding:16px;margin-bottom:16px;background:#fff;">
              <h2 style="margin:0 0 8px 0;color:#14283C;font-size:18px;">{html.escape(str(it['label']))}</h2>
              <p style="margin:4px 0;color:#334155;"><strong>Engine:</strong> {html.escape(str(it['engine']))} | <strong>Version:</strong> {html.escape(str(it['model_version']))} | <strong>Status:</strong> {html.escape(str(it['status']))} | <strong>Provenance:</strong> {html.escape(str(it['provenance']))}</p>
              <pre style="background:#f8fafc;padding:10px;border-radius:6px;overflow:auto;font-size:12px;">Outputs: {html.escape(json.dumps(it['outputs'], indent=2))}\nUnits: {html.escape(json.dumps(it['units']))}</pre>
              <p style="margin:6px 0;font-size:12px;color:#475569;"><strong>Assumptions:</strong> {html.escape('; '.join(it.get('assumptions', [])) or 'Standard engine assumptions')}</p>
              <p style="margin:6px 0;font-size:12px;color:#b42318;">{html.escape(str(it.get('disclaimer', '')))}</p>
            </section>
            """
        )
    page = f"""<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>{html.escape(req.report_title)}</title></head>
<body style="font-family:system-ui,sans-serif;background:#F4F7F9;color:#14283C;max-width:960px;margin:24px auto;padding:0 16px;">
  <h1 style="margin-bottom:4px;">{html.escape(req.report_title)}</h1>
  <p style="color:#475569;font-size:13px;margin-top:0;">Research screening export only. Not certified engineering qualification or experimental validation.</p>
  {''.join(cards_html)}
</body>
</html>"""
    return page, "text/html", "alloylens_export.html"
