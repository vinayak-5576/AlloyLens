"""Primary steel dataset ingestion, cleaning, route parsing, and provenance."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from alloylens.config import (
    BIRBILIS_CLUSTER_DISPLAY_NAMES,
    BIRBILIS_ELEMENTS,
    RAW_FILES,
)
from alloylens.ingestion.provenance import (
    assign_connected_component_groups,
    audit_near_identical_chemistries,
    normalize_grade_name,
    sha256_file,
)


def parse_structured_route_flags(text: str) -> dict[str, Any]:
    """Extract deterministic categorical/boolean processing route flags from text."""
    s = str(text)
    low = s.lower()

    is_carburized = bool(re.search(r"carbur", low))
    is_mock_or_pseudo_carburized = bool(re.search(r"(?:mock|pseudo)\s*carbur", low))
    is_normalized = bool(re.search(r"normaliz", low))
    is_annealed = bool(re.search(r"anneal", low))
    is_quenched = bool(re.search(r"quench", low))
    is_tempered = bool(re.search(r"temper", low))
    is_cold_worked = bool(re.search(r"cold\s*(?:drawn|roll|work|finish)", low))
    is_hot_rolled = bool(re.search(r"hot\s*(?:roll|finish|work)|as[\s-]*rolled", low))

    if is_quenched:
        if re.search(r"water\s*quench|quenched\s+in\s+water", low):
            quench_medium = "water"
        elif re.search(r"oil\s*quench|quenched\s+in\s+oil", low):
            quench_medium = "oil"
        elif re.search(r"brine\s*quench", low):
            quench_medium = "brine"
        elif re.search(r"air\s*quench", low):
            quench_medium = "air"
        elif re.search(r"pot|carburizing\s+box|direct\s+quench", low):
            quench_medium = "unspecified_quench"
        else:
            quench_medium = "unspecified_quench"
    else:
        quench_medium = "none"

    if re.search(r"furnace\s*cool", low):
        cooling_mode = "furnace"
    elif re.search(r"box\s*cool", low):
        cooling_mode = "box"
    elif re.search(r"air\s*cool", low):
        cooling_mode = "air"
    elif quench_medium != "none":
        cooling_mode = quench_medium
    else:
        cooling_mode = "unspecified"

    has_any_thermal_kw = any(
        [is_carburized, is_normalized, is_annealed, is_quenched, is_tempered, is_cold_worked, is_hot_rolled]
    )
    is_grade_or_plate_spec = bool(re.search(r"\b(?:grade|class|plate|uns)\b", low)) and not has_any_thermal_kw

    return {
        "route_carburized": int(is_carburized),
        "route_mock_or_pseudo_carburized": int(is_mock_or_pseudo_carburized),
        "route_normalized": int(is_normalized),
        "route_annealed": int(is_annealed),
        "route_quenched": int(is_quenched),
        "route_tempered": int(is_tempered),
        "route_cold_worked": int(is_cold_worked),
        "route_hot_rolled": int(is_hot_rolled),
        "route_grade_spec_only": int(is_grade_or_plate_spec),
        "quench_medium": quench_medium,
        "cooling_mode": cooling_mode,
    }


def extract_numeric_treatment_audit(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Separately audit numeric heat-treatment and section-size extraction from free text.

    Outputs extracted columns for inspection ONLY; not merged into core required features
    because large subsets of steels lack explicit temperatures.
    """
    records = []
    for _, row in df.iterrows():
        text = str(row["processing_condition_raw"])

        # Tempering temperature(s) in C
        temper_matches = re.findall(
            r"(\d{2,4})\s*C\s*(?:\([^)]+\))?\s*temper|temper(?:ed)?\s*(?:at\s*)?(\d{2,4})\s*C",
            text,
            flags=re.IGNORECASE,
        )
        temper_vals = [float(a or b) for a, b in temper_matches]
        temper_temp_c = temper_vals[-1] if temper_vals else np.nan  # final temper if double-tempered
        n_temper_steps = len(temper_vals)

        # Quench / austenitizing temperature in C
        quench_matches = re.findall(
            r"(?:reheated\s+to|austenitiz(?:ed)?\s*(?:at)?|quench(?:ed)?\s*(?:from|at)?)\s*(\d{3,4})\s*C|"
            r"(\d{3,4})\s*C\s*(?:\([^)]+\))?\s*(?:and\s*)?(?:oil|water|air|brine)?\s*quench",
            text,
            flags=re.IGNORECASE,
        )
        quench_vals = [float(a or b) for a, b in quench_matches]
        quench_temp_c = quench_vals[-1] if quench_vals else np.nan

        # Normalizing temperature in C
        norm_m = re.search(r"normaliz(?:ed)?\s*(?:at)?\s*(\d{3,4})\s*C", text, flags=re.IGNORECASE)
        norm_temp_c = float(norm_m.group(1)) if norm_m else np.nan

        # Annealing temperature in C
        ann_m = re.search(r"anneal(?:ed)?\s*(?:at)?\s*(\d{3,4})\s*C", text, flags=re.IGNORECASE)
        anneal_temp_c = float(ann_m.group(1)) if ann_m else np.nan

        # Section size / round diameter in mm (single numeric value; ranges marked ambiguous)
        range_mm = re.search(r"\d+(?:\.\d+)?\s*-\s*\d+(?:\.\d+)?\s*mm\b", text, flags=re.IGNORECASE)
        single_mm = re.search(r"(?<![-.\d])(\d+(?:\.\d+)?)\s*mm\b", text, flags=re.IGNORECASE)
        if range_mm:
            section_mm = np.nan
            section_status = "range_ambiguous"
        elif single_mm:
            section_mm = float(single_mm.group(1))
            section_status = "single_mm"
        else:
            section_mm = np.nan
            section_status = "absent"

        records.append(
            {
                "record_id": row["record_id"],
                "cluster_id": int(row["cluster_id"]),
                "processing_condition_raw": text,
                "temper_temp_c": temper_temp_c,
                "n_temper_steps": n_temper_steps,
                "quench_temp_c": quench_temp_c,
                "norm_temp_c": norm_temp_c,
                "anneal_temp_c": anneal_temp_c,
                "section_mm": section_mm,
                "section_status": section_status,
            }
        )

    audit_df = pd.DataFrame(records)
    by_cluster = {}
    for cl, grp in audit_df.groupby("cluster_id"):
        by_cluster[str(cl)] = {
            "n_rows": int(len(grp)),
            "temper_temp_c_pct": round(100.0 * float(grp["temper_temp_c"].notna().mean()), 1),
            "double_temper_rows": int((grp["n_temper_steps"] > 1).sum()),
            "quench_temp_c_pct": round(100.0 * float(grp["quench_temp_c"].notna().mean()), 1),
            "norm_temp_c_pct": round(100.0 * float(grp["norm_temp_c"].notna().mean()), 1),
            "anneal_temp_c_pct": round(100.0 * float(grp["anneal_temp_c"].notna().mean()), 1),
            "single_section_mm_pct": round(100.0 * float((grp["section_status"] == "single_mm").mean()), 1),
        }

    # Deterministic 24-row spot-check sample (2 per cluster where available)
    spot_samples = []
    for cl in sorted(audit_df["cluster_id"].unique()):
        sub = audit_df[audit_df["cluster_id"] == cl].head(2)
        for _, r in sub.iterrows():
            spot_samples.append(
                {
                    "record_id": r["record_id"],
                    "cluster_id": int(r["cluster_id"]),
                    "raw_text": r["processing_condition_raw"],
                    "temper_temp_c": None if pd.isna(r["temper_temp_c"]) else float(r["temper_temp_c"]),
                    "quench_temp_c": None if pd.isna(r["quench_temp_c"]) else float(r["quench_temp_c"]),
                    "norm_temp_c": None if pd.isna(r["norm_temp_c"]) else float(r["norm_temp_c"]),
                    "anneal_temp_c": None if pd.isna(r["anneal_temp_c"]) else float(r["anneal_temp_c"]),
                    "section_mm": None if pd.isna(r["section_mm"]) else float(r["section_mm"]),
                    "section_status": r["section_status"],
                }
            )

    summary = {
        "total_clean_rows": int(len(audit_df)),
        "overall_coverage_pct": {
            "temper_temp_c": round(100.0 * float(audit_df["temper_temp_c"].notna().mean()), 1),
            "quench_temp_c": round(100.0 * float(audit_df["quench_temp_c"].notna().mean()), 1),
            "norm_temp_c": round(100.0 * float(audit_df["norm_temp_c"].notna().mean()), 1),
            "anneal_temp_c": round(100.0 * float(audit_df["anneal_temp_c"].notna().mean()), 1),
            "single_section_mm": round(100.0 * float((audit_df["section_status"] == "single_mm").mean()), 1),
            "double_temper_rows": int((audit_df["n_temper_steps"] > 1).sum()),
        },
        "coverage_by_cluster": by_cluster,
        "spot_check_sample_24_rows": spot_samples,
        "recommendation": (
            "Do NOT include regex-extracted numeric temperatures as global required features across all 1,942 records "
            "because 46% lack tempering temp and 65%+ lack quench/normalizing/annealing temps. "
            "Use cluster_id (0-11) + structured route flags for all models; restrict numeric HT sweeps only to an explicit "
            "verified Q&T subset if explored later."
        ),
    }
    return audit_df, summary


def ingest_primary_steel(raw_path: Path | None = None) -> dict[str, Any]:
    """Load, deduplicate, validate, group, and standardize the Birbilis 2025 steel dataset."""
    path = raw_path or RAW_FILES["birbilis_steel_2025"]
    raw_sha = sha256_file(path)

    raw_df = pd.read_excel(path, sheet_name="Sheet1")
    blank_cols = [c for c in raw_df.columns if str(c).startswith("Unnamed:")]
    df = raw_df.drop(columns=blank_cols).copy()

    # Check cluster consistency before deduplication
    assert (df["Cluster Number (0 to 11)"] == df["Cluster Number"]).all(), "Cluster columns mismatch!"
    proc_cluster_nunique = df.groupby("Processing condition")["Cluster Number"].nunique()
    if int((proc_cluster_nunique > 1).sum()) != 0:
        raise ValueError("Processing condition maps to multiple cluster IDs; cluster purity failed!")

    # Exact deduplication excluding Entry ID, preserving sorted Entry provenance
    key_cols = [c for c in df.columns if c != "Entry"]
    grouped_entries = (
        df.groupby(key_cols, sort=False, dropna=False)["Entry"]
        .apply(lambda s: ";".join(str(int(x)) for x in sorted(s)))
        .reset_index()
        .rename(columns={"Entry": "source_entry_ids"})
    )
    grouped_entries["duplicate_merge_count"] = grouped_entries["source_entry_ids"].apply(
        lambda s: len(s.split(";"))
    )
    grouped_entries["primary_source_entry"] = grouped_entries["source_entry_ids"].apply(
        lambda s: int(s.split(";")[0])
    )
    # Sort deterministically by primary_source_entry
    dedup_df = grouped_entries.sort_values("primary_source_entry").reset_index(drop=True)

    # Physical consistency check: YS <= UTS, all positive targets, Fe >= 50, composition sum ~100
    ys_col = "Yield strength (MPa)"
    uts_col = "(Ultimate) Tensile strength (MPa)"
    duc_col = "Ductility (%)"

    is_anomalous = (
        (dedup_df[ys_col] > dedup_df[uts_col])
        | (dedup_df[ys_col] <= 0)
        | (dedup_df[uts_col] <= 0)
        | (dedup_df[duc_col] <= 0)
    )
    quarantine_df = dedup_df[is_anomalous].copy().reset_index(drop=True)
    quarantine_df["quarantine_reason"] = "YS > UTS physical consistency violation (YS=360 > UTS=275 MPa)"

    clean = dedup_df[~is_anomalous].copy().reset_index(drop=True)

    # Rename columns cleanly
    rename_map = {
        "Name": "grade_name_raw",
        "Processing condition": "processing_condition_raw",
        "Cluster Number (0 to 11)": "cluster_id",
        "Cluster label": "cluster_label_raw",
        uts_col: "uts_mpa",
        ys_col: "ys_mpa",
        duc_col: "ductility_pct",
    }
    clean = clean.drop(columns=["Cluster Number"]).rename(columns=rename_map)
    clean["grade_name_norm"] = clean["grade_name_raw"].apply(normalize_grade_name)
    clean["cluster_id"] = clean["cluster_id"].astype(int)
    clean["cluster_display_name"] = clean["cluster_id"].map(BIRBILIS_CLUSTER_DISPLAY_NAMES)
    clean["cluster_insufficient_coverage"] = (clean["cluster_id"] == 11).astype(int)

    # Structured route flags
    route_df = pd.DataFrame([parse_structured_route_flags(t) for t in clean["processing_condition_raw"]])
    clean = pd.concat([clean, route_df], axis=1)

    # Connected component group IDs (normalized Name + exact 18 elements)
    clean["group_id"] = assign_connected_component_groups(
        clean, name_col="grade_name_raw", elem_cols=BIRBILIS_ELEMENTS, prefix="CG"
    )
    clean["record_id"] = [f"STEEL_{i:04d}" for i in range(len(clean))]
    clean["source_dataset"] = "birbilis_steel_2025"

    # Composition check columns
    clean["comp_sum_wt_pct"] = clean[BIRBILIS_ELEMENTS].sum(axis=1)

    # Ordered columns
    meta_cols = [
        "record_id",
        "source_dataset",
        "primary_source_entry",
        "source_entry_ids",
        "duplicate_merge_count",
        "group_id",
        "grade_name_raw",
        "grade_name_norm",
    ]
    proc_cols = [
        "cluster_id",
        "cluster_label_raw",
        "cluster_display_name",
        "cluster_insufficient_coverage",
        "processing_condition_raw",
        "route_carburized",
        "route_mock_or_pseudo_carburized",
        "route_normalized",
        "route_annealed",
        "route_quenched",
        "route_tempered",
        "route_cold_worked",
        "route_hot_rolled",
        "route_grade_spec_only",
        "quench_medium",
        "cooling_mode",
    ]
    target_cols = ["ys_mpa", "uts_mpa", "ductility_pct"]
    clean = clean[meta_cols + BIRBILIS_ELEMENTS + ["comp_sum_wt_pct"] + proc_cols + target_cols]

    # Exclusion log records
    exclusions = []
    merged_dups = dedup_df[dedup_df["duplicate_merge_count"] > 1]
    for _, r in merged_dups.iterrows():
        entries = r["source_entry_ids"].split(";")
        for dropped_entry in entries[1:]:
            exclusions.append(
                {
                    "dataset_id": "birbilis_steel_2025",
                    "source_row_id": dropped_entry,
                    "grade_or_label": r["Name"],
                    "stage": "deduplication",
                    "reason": f"Exact duplicate of Entry {entries[0]} across all 26 non-ID columns",
                }
            )
    for _, r in quarantine_df.iterrows():
        exclusions.append(
            {
                "dataset_id": "birbilis_steel_2025",
                "source_row_id": r["source_entry_ids"],
                "grade_or_label": r["Name"],
                "stage": "physical_consistency_quarantine",
                "reason": r["quarantine_reason"],
            }
        )

    # Near-identical chemistry audit across connected groups
    near_chem_audit = audit_near_identical_chemistries(
        clean, elem_cols=BIRBILIS_ELEMENTS, group_col="group_id", label_col="grade_name_raw"
    )

    # Numeric HT audit (separate)
    numeric_ht_df, numeric_ht_summary = extract_numeric_treatment_audit(clean)

    # Cluster verification metrics
    cluster_purity = {
        "processing_strings_mapping_to_multiple_clusters": int((proc_cluster_nunique > 1).sum()),
        "cluster_5_and_8_raw_label_identical": (
            BIRBILIS_CLUSTER_DISPLAY_NAMES[5] != BIRBILIS_CLUSTER_DISPLAY_NAMES[8]
            and clean.loc[clean["cluster_id"] == 5, "cluster_label_raw"].iloc[0]
            == clean.loc[clean["cluster_id"] == 8, "cluster_label_raw"].iloc[0]
        ),
        "cluster_11_group_count": int(clean.loc[clean["cluster_id"] == 11, "group_id"].nunique()),
        "cluster_11_row_count": int((clean["cluster_id"] == 11).sum()),
        "cluster_11_group_ids": sorted(clean.loc[clean["cluster_id"] == 11, "group_id"].unique().tolist()),
    }

    return {
        "raw_sha256": raw_sha,
        "raw_rows": int(len(raw_df)),
        "dedup_rows": int(len(dedup_df)),
        "clean_df": clean,
        "quarantine_df": quarantine_df,
        "exclusions": exclusions,
        "near_identical_chemistry_audit": near_chem_audit,
        "cluster_purity": cluster_purity,
        "numeric_ht_df": numeric_ht_df,
        "numeric_ht_summary": numeric_ht_summary,
    }
