"""Phase 1 orchestrator: clean ingestion, EDA, feature dictionary, and frozen grouped splits."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from alloylens.config import (
    BIRBILIS_ELEMENTS,
    CREEP_ELEMENTS,
    FATIGUE_ELEMENTS,
    FIGURES_DIR,
    MANIFESTS_DIR,
    MATMINER_ELEMENTS,
    PROCESSED_DIR,
    RANDOM_SEED,
    REPORTS_DIR,
    SPLITS_DIR,
)
from alloylens.ingestion.creep import ingest_creep
from alloylens.ingestion.eda import build_eda_summary, generate_eda_plots
from alloylens.ingestion.fatigue import ingest_fatigue
from alloylens.ingestion.matminer_aux import ingest_matminer_aux
from alloylens.ingestion.splits import evaluate_split_coverage, make_grouped_splits
from alloylens.ingestion.steel_primary import ingest_primary_steel


def build_feature_dictionary() -> dict[str, Any]:
    """Document exact cleaned feature schemas, types, units, and exclusions."""
    return {
        "birbilis_steel_2025": {
            "id_and_provenance_excluded_from_features": [
                "record_id", "source_dataset", "primary_source_entry",
                "source_entry_ids", "duplicate_merge_count", "group_id",
                "grade_name_raw", "grade_name_norm", "processing_condition_raw",
                "cluster_label_raw", "cluster_display_name", "cluster_insufficient_coverage",
                "comp_sum_wt_pct",
            ],
            "chemistry_features_wt_pct": BIRBILIS_ELEMENTS,
            "processing_features": {
                "cluster_id": {"type": "categorical_int", "values": list(range(12)), "note": "Cluster 11 has only 2 groups (insufficient coverage)"},
                "route_flags_binary": [
                    "route_carburized", "route_mock_or_pseudo_carburized",
                    "route_normalized", "route_annealed", "route_quenched",
                    "route_tempered", "route_cold_worked", "route_hot_rolled",
                    "route_grade_spec_only",
                ],
                "categorical_process": ["quench_medium", "cooling_mode"],
            },
            "targets": {
                "ys_mpa": "MPa",
                "uts_mpa": "MPa",
                "ductility_pct": "%",
            },
        },
        "cambridge_creep_taka": {
            "id_and_provenance_excluded_from_features": [
                "record_id", "source_dataset", "source_row_id",
                "group_id", "steel_subfamily", "is_core_subfamily",
                "is_replicate_condition", "temperature_c",
            ],
            "chemistry_features_wt_pct": CREEP_ELEMENTS,
            "heat_treatment_features": {
                "normalizing": ["norm_temp_k", "norm_time_h", "norm_cooling_code"],
                "tempering": ["temper_temp_k", "temper_time_h", "temper_cooling_code"],
                "annealing": ["is_annealed", "anneal_temp_k", "anneal_time_h", "anneal_cooling_code"],
                "anneal_sentinel_rule": "When is_annealed==0, anneal_temp_k/time_h/cooling_code are NaN; train-only imputer/indicator required.",
            },
            "loading_features": {"rupture_stress_mpa": "MPa", "temperature_k": "K"},
            "targets": {"lifetime_h": "hours", "log10_lifetime_h": "log10(hours)"},
        },
        "nims_fatigue_data": {
            "id_and_provenance_excluded_from_features": [
                "record_id", "source_dataset", "source_row_id", "group_id",
            ],
            "chemistry_features_wt_pct": FATIGUE_ELEMENTS,
            "stage_active_flags_binary": [
                "has_through_hardening", "has_carburizing", "has_diffusion", "has_tempering",
            ],
            "heat_treatment_and_rolling_features": [
                "NT", "THT", "THt", "THQCr", "CT", "Ct", "DT", "Dt", "QmT", "TT", "Tt", "TCr", "RedRatio",
            ],
            "optional_measured_inclusion_features": ["dA", "dB", "dC"],
            "targets": {"fatigue_strength_mpa": "MPa (rotating-bending at 10^7 cycles)"},
        },
        "matminer_steel_strength_aux": {
            "id_and_provenance_excluded_from_features": [
                "record_id", "source_dataset", "source_row_id", "group_id", "formula",
            ],
            "chemistry_features_wt_pct": MATMINER_ELEMENTS,
            "zero_fill_policy": "Do NOT fill unreported elements (Fe, Cu, P, S, Zr, B) with zeros.",
            "targets": {"ys_mpa": "MPa", "uts_mpa": "MPa", "ductility_pct": "% (9 missing)"},
        },
    }


def save_split_manifest(
    df: pd.DataFrame,
    split_col: str,
    group_col: str,
    coverage: dict[str, Any],
    out_prefix: str,
) -> None:
    """Save deterministic split assignment table (CSV) and summary JSON."""
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    assign_df = df[["record_id", group_col, split_col]].copy()
    assign_df.to_csv(SPLITS_DIR / f"{out_prefix}_assignments.csv", index=False)

    manifest = {
        "seed": RANDOM_SEED,
        "group_col": group_col,
        "coverage": coverage,
        "group_assignments": (
            df[[group_col, split_col]]
            .drop_duplicates()
            .sort_values(group_col)
            .set_index(group_col)[split_col]
            .to_dict()
        ),
    }
    with (SPLITS_DIR / f"{out_prefix}_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def run_phase1() -> dict[str, Any]:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MANIFESTS_DIR.mkdir(parents=True, exist_ok=True)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Ingest & clean datasets
    steel_res = ingest_primary_steel()
    creep_res = ingest_creep()
    fatigue_res = ingest_fatigue()
    matminer_res = ingest_matminer_aux()

    steel_df = steel_res["clean_df"]
    quarantine_df = steel_res["quarantine_df"]
    creep_df = creep_res["clean_df"]
    fatigue_df = fatigue_res["clean_df"]
    matminer_df = matminer_res["clean_df"]

    # 2. Generate frozen grouped train / calibration / test splits
    steel_df["split"] = make_grouped_splits(
        steel_df, group_col="group_id", target_col="uts_mpa", strata_col="cluster_id", seed=RANDOM_SEED
    )
    creep_df["split"] = make_grouped_splits(
        creep_df, group_col="group_id", target_col="log10_lifetime_h", strata_col="steel_subfamily", seed=RANDOM_SEED
    )
    fatigue_df["split"] = make_grouped_splits(
        fatigue_df, group_col="group_id", target_col="fatigue_strength_mpa", strata_col="has_carburizing", seed=RANDOM_SEED
    )

    # 3. Evaluate split coverage & zero-leakage guarantees
    steel_cov = evaluate_split_coverage(
        steel_df, "split", "group_id", ["ys_mpa", "uts_mpa", "ductility_pct"], BIRBILIS_ELEMENTS, strata_col="cluster_id"
    )
    creep_cov = evaluate_split_coverage(
        creep_df, "split", "group_id", ["log10_lifetime_h", "lifetime_h"], CREEP_ELEMENTS, strata_col="steel_subfamily"
    )
    fatigue_cov = evaluate_split_coverage(
        fatigue_df, "split", "group_id", ["fatigue_strength_mpa"], FATIGUE_ELEMENTS, strata_col="has_carburizing"
    )

    # 4. Write cleaned tables & exclusion logs
    steel_df.to_csv(PROCESSED_DIR / "steel_primary_clean.csv", index=False)
    quarantine_df.to_csv(PROCESSED_DIR / "steel_primary_quarantine.csv", index=False)
    creep_df.to_csv(PROCESSED_DIR / "creep_clean.csv", index=False)
    fatigue_df.to_csv(PROCESSED_DIR / "fatigue_clean.csv", index=False)
    matminer_df.to_csv(PROCESSED_DIR / "matminer_aux_clean.csv", index=False)
    steel_res["numeric_ht_df"].to_csv(PROCESSED_DIR / "steel_primary_numeric_ht_audit.csv", index=False)

    exclusions = list(steel_res["exclusions"]) + [
        {
            "dataset_id": "alloys_csv",
            "source_row_id": "ALL (2672 rows)",
            "grade_or_label": "Alloys.csv",
            "stage": "dataset_quarantine",
            "reason": "UTS unit ambiguity (psi header vs MPa values), conflicting UTS, no YS, unverified license",
        },
        {
            "dataset_id": "borg_hea_2020",
            "source_row_id": "ALL (1545 rows)",
            "grade_or_label": "High Entropy Alloy Properties.csv",
            "stage": "deferred_p3",
            "reason": "Deferred optional P3 HEA/MPEA module; kept separate from conventional steels",
        },
    ]
    pd.DataFrame(exclusions).to_csv(PROCESSED_DIR / "exclusions_log.csv", index=False)

    # 5. Save frozen split manifests
    save_split_manifest(steel_df, "split", "group_id", steel_cov, "steel_primary")
    save_split_manifest(creep_df, "split", "group_id", creep_cov, "creep")
    save_split_manifest(fatigue_df, "split", "group_id", fatigue_cov, "fatigue")

    # 6. Write feature dictionary & audit reports
    with (MANIFESTS_DIR / "feature_dictionary.json").open("w", encoding="utf-8") as f:
        json.dump(build_feature_dictionary(), f, indent=2)

    with (REPORTS_DIR / "numeric_ht_audit.json").open("w", encoding="utf-8") as f:
        json.dump(steel_res["numeric_ht_summary"], f, indent=2)

    split_report = {
        "steel_primary": {
            "coverage": steel_cov,
            "near_identical_chemistry_all_groups": steel_res["near_identical_chemistry_audit"],
            "cluster_purity": steel_res["cluster_purity"],
        },
        "creep": {
            "coverage": creep_cov,
            "near_identical_chemistry_all_groups": creep_res["near_identical_chemistry_audit"],
            "anneal_sentinel_masked_rows": creep_res["anneal_sentinel_masked_rows"],
            "replicate_condition_rows_preserved": creep_res["replicate_condition_rows"],
        },
        "fatigue": {
            "coverage": fatigue_cov,
            "near_identical_chemistry_all_groups": fatigue_res["near_identical_chemistry_audit"],
            "inactive_stage_counts": fatigue_res["inactive_stage_counts"],
        },
    }
    with (REPORTS_DIR / "split_coverage.json").open("w", encoding="utf-8") as f:
        json.dump(split_report, f, indent=2)

    # 7. EDA summary & plots
    plots = generate_eda_plots(steel_df, quarantine_df, creep_df, fatigue_df, FIGURES_DIR)
    eda_summary = build_eda_summary(steel_df, creep_df, fatigue_df, matminer_df)
    eda_summary["generated_plots"] = plots
    with (REPORTS_DIR / "eda_summary.json").open("w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2)

    print("Phase 1 pipeline completed successfully.")
    print(f"Steel primary: {steel_res['raw_rows']} raw -> {steel_res['dedup_rows']} dedup -> {len(steel_df)} clean ({steel_df['group_id'].nunique()} connected groups)")
    print(f"Creep: {len(creep_df)} clean ({creep_df['group_id'].nunique()} chemistry groups, {creep_res['anneal_sentinel_masked_rows']} anneal-masked)")
    print(f"Fatigue: {len(fatigue_df)} clean ({fatigue_df['group_id'].nunique()} chemistry groups)")
    print(f"Matminer aux: {len(matminer_df)} clean ({matminer_res['missing_elongation_rows']} missing elongation)")
    print(f"Plots created: {plots}")
    return split_report


if __name__ == "__main__":
    run_phase1()
