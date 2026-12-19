"""Phase 0 Data Audit script for AlloyLens.

Read-only inspection of all raw datasets in Datasets/.
Computes SHA-256 hashes, schema profiles, duplicate/anomaly checks,
composition balances, processing-cluster and heat-treatment extraction coverage,
creep sentinel patterns, fatigue sentinel patterns, Alloys.csv unit ambiguity,
cross-dataset overlap, and grouping statistics.

Outputs:
- data/manifests/datasets.csv
- data/manifests/field_dictionary.json
- data/manifests/supported_domain.json
- reports/data_quality.json
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = ROOT / "Datasets"
MANIFESTS_DIR = ROOT / "data" / "manifests"
REPORTS_DIR = ROOT / "reports"


RAW_FILES = {
    "birbilis_steel_2025": DATASETS_DIR
    / "A database of mechanical properties of steels"
    / "A database of mechanical properties of steels"
    / "Steel database with labelled clusters.xlsx",
    "matminer_steel_strength": DATASETS_DIR / "archive (1)" / "steel_strength.csv",
    "alloys_csv": DATASETS_DIR / "archive (2)" / "Alloys.csv",
    "nims_fatigue_data": DATASETS_DIR / "archive (3)" / "data.csv",
    "borg_hea_2020": DATASETS_DIR / "archive (4)" / "High Entropy Alloy Properties.csv",
    "cambridge_creep_taka": DATASETS_DIR / "creeprupt" / "taka",
    "cambridge_creep_doc": DATASETS_DIR / "creeprupt" / "creeprupt.txt",
}


CREEP_COLUMNS = [
    "lifetime_h",
    "rupture_stress_mpa",
    "temperature_k",
    "C",
    "Si",
    "Mn",
    "P",
    "S",
    "Cr",
    "Mo",
    "W",
    "Ni",
    "Cu",
    "V",
    "Nb",
    "N",
    "Al",
    "B",
    "Co",
    "Ta",
    "O",
    "norm_temp_k",
    "norm_time_h",
    "norm_cooling_code",
    "temper_temp_k",
    "temper_time_h",
    "temper_cooling_code",
    "anneal_temp_k",
    "anneal_time_h",
    "anneal_cooling_code",
    "Re",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def to_py(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        if np.isnan(obj):
            return None
        return float(obj)
    if isinstance(obj, np.ndarray):
        return [to_py(x) for x in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): to_py(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_py(x) for x in obj]
    return obj


def summarize_numeric(series: pd.Series) -> dict[str, Any]:
    s = pd.to_numeric(series, errors="coerce")
    non_null = s.dropna()
    if len(non_null) == 0:
        return {"count": 0, "missing": int(len(s))}
    return {
        "count": int(len(non_null)),
        "missing": int(s.isna().sum()),
        "min": float(non_null.min()),
        "p05": float(non_null.quantile(0.05)),
        "median": float(non_null.median()),
        "mean": float(non_null.mean()),
        "p95": float(non_null.quantile(0.95)),
        "max": float(non_null.max()),
        "zeros": int((non_null == 0).sum()),
        "negatives": int((non_null < 0).sum()),
    }


def audit_birbilis(path: Path) -> tuple[dict[str, Any], pd.DataFrame]:
    raw_df = pd.read_excel(path, sheet_name="Sheet1")
    blank_cols = [c for c in raw_df.columns if str(c).startswith("Unnamed:")]
    blank_col_non_null = {str(c): int(raw_df[c].notna().sum()) for c in blank_cols}

    df = raw_df.drop(columns=blank_cols).copy()
    # Rename columns cleanly while preserving original names in dictionary
    elem_cols = ["Al", "Cu", "Mn", "N", "Ni", "Ti", "S", "Fe", "Zr", "P", "Si", "V", "Mo", "Co", "C", "Nb", "B", "Cr"]
    other_elems = [c for c in elem_cols if c != "Fe"]

    # Check Cluster consistency between col E ('Cluster Number (0 to 11)') and col AD ('Cluster Number')
    c_e = df["Cluster Number (0 to 11)"]
    c_ad = df["Cluster Number"]
    cluster_col_mismatches = int((c_e != c_ad).sum())
    cluster_label_map = (
        df.groupby("Cluster Number")["Cluster label"]
        .unique()
        .apply(lambda x: [str(v) for v in x])
        .to_dict()
    )
    cluster_counts = df["Cluster Number"].value_counts().sort_index().to_dict()

    # Composition sums
    comp_sum = df[elem_cols].sum(axis=1)
    other_sum = df[other_elems].sum(axis=1)
    fe_diff_from_100 = (df["Fe"] - (100.0 - other_sum)).abs()

    # Duplicate checks
    exact_all_dups = int(df.duplicated().sum())
    no_entry_cols = [c for c in df.columns if c != "Entry"]
    exact_no_entry_dups = int(df.duplicated(subset=no_entry_cols).sum())
    dup_no_entry_rows = df[df.duplicated(subset=no_entry_cols, keep=False)].sort_values(
        ["Name", "Yield strength (MPa)", "(Ultimate) Tensile strength (MPa)", "Entry"]
    )

    state_cols = ["Name", "Processing condition"] + elem_cols
    same_state_rows = int(df.duplicated(subset=state_cols, keep=False).sum())
    unique_states = int(df.drop_duplicates(subset=state_cols).shape[0])
    unique_names = int(df["Name"].nunique())
    unique_chem = int(df.drop_duplicates(subset=elem_cols).shape[0])
    unique_proc = int(df["Processing condition"].nunique())

    # Conflicting targets for exact same (Name, Processing condition, chemistry)
    state_target_conflicts = []
    for key, grp in df.groupby(state_cols, dropna=False):
        if len(grp) > 1:
            ys_u = grp["Yield strength (MPa)"].nunique()
            uts_u = grp["(Ultimate) Tensile strength (MPa)"].nunique()
            duc_u = grp["Ductility (%)"].nunique()
            if ys_u > 1 or uts_u > 1 or duc_u > 1:
                state_target_conflicts.append(
                    {
                        "name": str(key[0]),
                        "count": int(len(grp)),
                        "ys_values": [float(v) for v in grp["Yield strength (MPa)"].tolist()],
                        "uts_values": [float(v) for v in grp["(Ultimate) Tensile strength (MPa)"].tolist()],
                        "ductility_values": [float(v) for v in grp["Ductility (%)"].tolist()],
                    }
                )

    # Physical consistency checks
    ys = df["Yield strength (MPa)"]
    uts = df["(Ultimate) Tensile strength (MPa)"]
    duc = df["Ductility (%)"]
    ys_gt_uts = df[ys > uts][["Entry", "Name", "Processing condition", "Cluster Number", "Yield strength (MPa)", "(Ultimate) Tensile strength (MPa)", "Ductility (%)"]]
    ys_eq_uts = df[ys == uts][["Entry", "Name", "Yield strength (MPa)", "(Ultimate) Tensile strength (MPa)"]]

    # Regex extraction audit on Processing condition
    proc_s = df["Processing condition"].astype(str)
    has_temp_c = proc_s.str.contains(r"\b\d{2,4}\s*C\b", case=False, regex=True)
    has_quench_kw = proc_s.str.contains(r"quench|water|oil|air|furnace|brine|salt", case=False, regex=True)
    has_temper_kw = proc_s.str.contains(r"temper", case=False, regex=True)
    has_norm_kw = proc_s.str.contains(r"normaliz", case=False, regex=True)
    has_anneal_kw = proc_s.str.contains(r"anneal", case=False, regex=True)
    has_carbur_kw = proc_s.str.contains(r"carbur", case=False, regex=True)
    has_size_mm = proc_s.str.contains(r"\d+(?:\.\d+)?\s*mm\b|\d+(?:\.\d+)?\s*in\.", case=False, regex=True)

    # Extract specific numeric temperatures to measure recoverability
    def extract_temper_temp(text: str) -> float | None:
        m = re.search(r"(\d{2,4})\s*C\s*(?:\([^)]+\))?\s*temper|temper(?:ed)?\s*(?:at\s*)?(\d{2,4})\s*C", text, re.I)
        if m:
            val = m.group(1) or m.group(2)
            return float(val)
        return None

    def extract_quench_temp(text: str) -> float | None:
        m = re.search(r"(?:quench(?:ed)?|reheated\s+to|austenitiz(?:ed)?\s*(?:at)?)\s*(?:in\s+\w+\s*(?:at|from)?\s*)?(\d{3,4})\s*C|(\d{3,4})\s*C\s*(?:\([^)]+\))?\s*(?:and\s*)?(?:oil|water|air|brine)?\s*quench", text, re.I)
        if m:
            val = m.group(1) or m.group(2)
            return float(val)
        return None

    temper_temps = proc_s.apply(extract_temper_temp)
    quench_temps = proc_s.apply(extract_quench_temp)

    # Group sizes for grouped split assessment
    name_grp_sizes = df.groupby("Name").size()
    chem_grp_sizes = df.groupby(elem_cols).size()

    summary = {
        "raw_rows": int(len(raw_df)),
        "raw_columns": int(raw_df.shape[1]),
        "blank_spacer_columns": blank_col_non_null,
        "cleaned_columns": int(df.shape[1]),
        "missing_values_per_col": {str(c): int(df[c].isna().sum()) for c in df.columns},
        "cluster_column_e_vs_ad_mismatches": cluster_col_mismatches,
        "cluster_labels": cluster_label_map,
        "cluster_row_counts": {str(k): int(v) for k, v in cluster_counts.items()},
        "unique_names": unique_names,
        "unique_processing_strings": unique_proc,
        "unique_exact_compositions": unique_chem,
        "unique_name_proc_comp_states": unique_states,
        "exact_duplicates_all_cols": exact_all_dups,
        "exact_duplicates_excluding_entry_id": exact_no_entry_dups,
        "duplicate_excluding_entry_sample": dup_no_entry_rows[["Entry", "Name", "Cluster Number", "Yield strength (MPa)", "(Ultimate) Tensile strength (MPa)", "Ductility (%)"]].head(20).to_dict(orient="records"),
        "rows_in_repeated_name_proc_comp_states": same_state_rows,
        "same_state_with_conflicting_targets_count": len(state_target_conflicts),
        "same_state_with_conflicting_targets_sample": state_target_conflicts[:10],
        "composition_sum_wt_pct": summarize_numeric(comp_sum),
        "composition_sum_lt_99": int((comp_sum < 99.0).sum()),
        "composition_sum_gt_101": int((comp_sum > 101.0).sum()),
        "fe_wt_pct": summarize_numeric(df["Fe"]),
        "fe_equals_100_minus_others_within_0_01": int((fe_diff_from_100 <= 0.01).sum()),
        "fe_equals_100_minus_others_within_0_1": int((fe_diff_from_100 <= 0.1).sum()),
        "negative_element_counts": {c: int((df[c] < 0).sum()) for c in elem_cols if (df[c] < 0).sum() > 0},
        "targets": {
            "yield_strength_mpa": summarize_numeric(ys),
            "uts_mpa": summarize_numeric(uts),
            "ductility_pct": summarize_numeric(duc),
        },
        "physical_consistency": {
            "ys_gt_uts_count": int(len(ys_gt_uts)),
            "ys_gt_uts_rows": ys_gt_uts.to_dict(orient="records"),
            "ys_eq_uts_count": int(len(ys_eq_uts)),
            "non_positive_ys": int((ys <= 0).sum()),
            "non_positive_uts": int((uts <= 0).sum()),
            "non_positive_ductility": int((duc <= 0).sum()),
        },
        "processing_text_coverage": {
            "has_temp_C": int(has_temp_c.sum()),
            "has_quench_or_cooling_kw": int(has_quench_kw.sum()),
            "has_temper_kw": int(has_temper_kw.sum()),
            "has_normalize_kw": int(has_norm_kw.sum()),
            "has_anneal_kw": int(has_anneal_kw.sum()),
            "has_carburize_kw": int(has_carbur_kw.sum()),
            "has_section_size": int(has_size_mm.sum()),
            "regex_extracted_temper_temp_count": int(temper_temps.notna().sum()),
            "regex_extracted_quench_temp_count": int(quench_temps.notna().sum()),
        },
        "grouping_stats": {
            "rows_per_name": summarize_numeric(name_grp_sizes),
            "rows_per_exact_composition": summarize_numeric(chem_grp_sizes),
            "names_with_multiple_clusters": int((df.groupby("Name")["Cluster Number"].nunique() > 1).sum()),
            "compositions_with_multiple_names": int((df.groupby(elem_cols)["Name"].nunique() > 1).sum()),
        },
    }
    return summary, df


def audit_creep(path: Path) -> tuple[dict[str, Any], pd.DataFrame]:
    df = pd.read_csv(path, sep=r"\s+", header=None, names=CREEP_COLUMNS)
    elem_cols = CREEP_COLUMNS[3:21] + ["Re"]
    alloying_sum = df[elem_cols].sum(axis=1)

    exact_dups = int(df.duplicated().sum())
    chem_groups = int(df.drop_duplicates(subset=elem_cols).shape[0])
    chem_ht_cols = elem_cols + CREEP_COLUMNS[21:30]
    chem_ht_groups = int(df.drop_duplicates(subset=chem_ht_cols).shape[0])
    same_cond_dups = int(df.duplicated(subset=["rupture_stress_mpa", "temperature_k"] + chem_ht_cols).sum())

    # Sentinel check on heat-treatment triples
    ht_sentinels = {}
    for prefix in ["norm", "temper", "anneal"]:
        t_col = f"{prefix}_temp_k"
        tm_col = f"{prefix}_time_h"
        c_col = f"{prefix}_cooling_code"
        t_zero = df[df[t_col] == 0]
        ht_sentinels[prefix] = {
            "temp_summary": summarize_numeric(df[t_col]),
            "time_summary": summarize_numeric(df[tm_col]),
            "cooling_code_counts": {str(k): int(v) for k, v in df[c_col].value_counts().sort_index().items()},
            "when_temp_is_0_count": int(len(t_zero)),
            "when_temp_is_0_time_values": {str(k): int(v) for k, v in t_zero[tm_col].value_counts().items()} if len(t_zero) else {},
            "when_temp_is_0_cooling_values": {str(k): int(v) for k, v in t_zero[c_col].value_counts().items()} if len(t_zero) else {},
        }

    # Steel subfamily breakdown by Cr wt.%
    cr = df["Cr"]
    subfamilies = {
        "cr_lt_1_5": int((cr < 1.5).sum()),
        "cr_1_5_to_3_5_low_alloy_2_25Cr": int(((cr >= 1.5) & (cr <= 3.5)).sum()),
        "cr_3_5_to_8_0": int(((cr > 3.5) & (cr < 8.0)).sum()),
        "cr_8_0_to_13_0_ferritic_martensitic": int(((cr >= 8.0) & (cr <= 13.0)).sum()),
        "cr_gt_13_0": int((cr > 13.0).sum()),
    }

    chem_grp_sizes = df.groupby(elem_cols).size()

    summary = {
        "raw_rows": int(len(df)),
        "raw_columns": int(df.shape[1]),
        "missing_values": int(df.isna().sum().sum()),
        "exact_duplicate_rows": exact_dups,
        "same_inputs_repeat_tests": same_cond_dups,
        "unique_compositions": chem_groups,
        "unique_composition_plus_ht_states": chem_ht_groups,
        "rows_per_composition": summarize_numeric(chem_grp_sizes),
        "alloying_sum_wt_pct_excluding_fe_balance": summarize_numeric(alloying_sum),
        "targets_and_loading": {
            "lifetime_h": summarize_numeric(df["lifetime_h"]),
            "log10_lifetime_h": summarize_numeric(np.log10(df["lifetime_h"])),
            "rupture_stress_mpa": summarize_numeric(df["rupture_stress_mpa"]),
            "temperature_k": summarize_numeric(df["temperature_k"]),
        },
        "heat_treatment_sentinels": ht_sentinels,
        "cr_subfamily_counts": subfamilies,
        "censoring_flag_present": False,
        "non_positive_lifetimes": int((df["lifetime_h"] <= 0).sum()),
        "non_positive_stress": int((df["rupture_stress_mpa"] <= 0).sum()),
    }
    return summary, df


def audit_matminer_steel(path: Path) -> tuple[dict[str, Any], pd.DataFrame]:
    df = pd.read_csv(path)
    elem_cols = ["c", "mn", "si", "cr", "ni", "mo", "v", "n", "nb", "co", "w", "al", "ti"]
    ys = df["yield strength"]
    uts = df["tensile strength"]
    el = df["elongation"]
    alloying_sum = df[elem_cols].sum(axis=1)

    summary = {
        "raw_rows": int(len(df)),
        "raw_columns": int(df.shape[1]),
        "missing_values_per_col": {str(c): int(df[c].isna().sum()) for c in df.columns if df[c].isna().sum() > 0},
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "exact_duplicate_compositions": int(df.duplicated(subset=elem_cols).sum()),
        "unique_formulas": int(df["formula"].nunique()),
        "unique_13_elem_patterns": int(df.drop_duplicates(subset=elem_cols).shape[0]),
        "alloying_sum_wt_pct_excluding_fe_balance": summarize_numeric(alloying_sum),
        "targets": {
            "yield_strength_mpa": summarize_numeric(ys),
            "tensile_strength_mpa": summarize_numeric(uts),
            "elongation_pct": summarize_numeric(el),
        },
        "ys_gt_uts_count": int((ys > uts).sum()),
        "usable_ys_and_uts": int((ys.notna() & uts.notna()).sum()),
        "usable_all_three": int((ys.notna() & uts.notna() & el.notna()).sum()),
    }
    return summary, df


def audit_fatigue(path: Path) -> tuple[dict[str, Any], pd.DataFrame]:
    df = pd.read_csv(path)
    no_id = [c for c in df.columns if c != "Sl. No."]
    elem_cols = ["C", "Si", "Mn", "P", "S", "Ni", "Cr", "Cu", "Mo"]
    ht_cols = ["NT", "THT", "THt", "THQCr", "CT", "Ct", "DT", "Dt", "QmT", "TT", "Tt", "TCr"]
    proc_incl_cols = ["RedRatio", "dA", "dB", "dC"]

    # Check 30 / 0 sentinel pattern in treatment columns
    sentinel_checks = {}
    for t_col, tm_col in [("THT", "THt"), ("CT", "Ct"), ("DT", "Dt"), ("TT", "Tt")]:
        t30 = df[df[t_col] == 30]
        tm0 = df[df[tm_col] == 0]
        sentinel_checks[f"{t_col}_vs_{tm_col}"] = {
            f"{t_col}_eq_30_count": int(len(t30)),
            f"{tm_col}_eq_0_count": int(len(tm0)),
            "both_30_and_0_count": int(((df[t_col] == 30) & (df[tm_col] == 0)).sum()),
        }
    sentinel_checks["QmT_eq_30_count"] = int((df["QmT"] == 30).sum())
    sentinel_checks["NT_eq_30_count"] = int((df["NT"] == 30).sum())

    chem_grp_sizes = df.groupby(elem_cols).size()

    summary = {
        "raw_rows": int(len(df)),
        "raw_columns": int(df.shape[1]),
        "missing_values": int(df.isna().sum().sum()),
        "exact_duplicates_all_cols": int(df.duplicated().sum()),
        "exact_duplicates_excluding_sl_no": int(df.duplicated(subset=no_id).sum()),
        "unique_compositions": int(df.drop_duplicates(subset=elem_cols).shape[0]),
        "rows_per_composition": summarize_numeric(chem_grp_sizes),
        "alloying_sum_wt_pct_excluding_fe_balance": summarize_numeric(df[elem_cols].sum(axis=1)),
        "fatigue_target_mpa": summarize_numeric(df["Fatigue"]),
        "sentinel_30C_and_0h_patterns": sentinel_checks,
        "sl_no_correlation_with_fatigue": float(df["Sl. No."].corr(df["Fatigue"])),
        "feature_groups": {
            "elements": elem_cols,
            "heat_treatment": ht_cols,
            "rolling_and_inclusions": proc_incl_cols,
        },
    }
    return summary, df


def audit_alloys_csv(path: Path) -> tuple[dict[str, Any], pd.DataFrame]:
    df = pd.read_csv(path)
    elem_cols = [c for c in df.columns if c not in ["Alloy", "Tensile Strength: Ultimate (UTS) (psi)", "Melting Completion (Liquidus)"]]
    comp_sum = df[elem_cols].sum(axis=1)
    uts_col = "Tensile Strength: Ultimate (UTS) (psi)"
    liq_col = "Melting Completion (Liquidus)"

    # Identify dominant base element per row to show mixed alloy families
    dom_elem = df[elem_cols].idxmax(axis=1).value_counts().head(10).to_dict()

    # Check conflicting UTS values among identical composition patterns
    multi_uts = 0
    for _, grp in df.groupby(elem_cols):
        if grp[uts_col].nunique() > 1:
            multi_uts += 1

    # Sample recognizable steel / aluminum grades to demonstrate MPa-magnitude values
    samples = []
    for pat in ["CA15 ", "304 ", "316 ", "4140", "6061", "1018", "1045", "Ti-6Al-4V"]:
        m = df[df["Alloy"].astype(str).str.contains(pat, case=False, regex=False)]
        if len(m) > 0:
            r = m.iloc[0]
            samples.append(
                {
                    "alloy": str(r["Alloy"]),
                    "csv_uts_col_psi_header": float(r[uts_col]) if pd.notna(r[uts_col]) else None,
                    "liquidus": float(r[liq_col]) if pd.notna(r[liq_col]) else None,
                    "comp_sum": float(r[elem_cols].sum()),
                }
            )

    summary = {
        "raw_rows": int(len(df)),
        "raw_columns": int(df.shape[1]),
        "missing_values_per_col": {str(c): int(df[c].isna().sum()) for c in df.columns if df[c].isna().sum() > 0},
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "unique_alloy_names": int(df["Alloy"].nunique()),
        "unique_exact_compositions": int(df.drop_duplicates(subset=elem_cols).shape[0]),
        "compositions_with_multiple_uts_values": int(multi_uts),
        "composition_sum": summarize_numeric(comp_sum),
        "dominant_element_counts_top10": {str(k): int(v) for k, v in dom_elem.items()},
        "uts_column_values": summarize_numeric(df[uts_col]),
        "liquidus_values": summarize_numeric(df[liq_col]),
        "unit_ambiguity_examples": samples,
    }
    return summary, df


def audit_hea(path: Path) -> tuple[dict[str, Any], pd.DataFrame]:
    df = pd.read_csv(path)
    exact_dups = int(df.duplicated().sum())
    df_dedup = df.drop_duplicates()

    test_col = "PROPERTY: Type of test"
    ys_col = "PROPERTY: YS (MPa)"
    uts_col = "PROPERTY: UTS (MPa)"
    el_col = "PROPERTY: Elongation (%)"

    tensile = df_dedup[df_dedup[test_col] == "T"]
    comp = df_dedup[df_dedup[test_col] == "C"]

    tensile_both = tensile[tensile[ys_col].notna() & tensile[uts_col].notna()]
    ys_gt_uts_t = int((tensile_both[ys_col] > tensile_both[uts_col]).sum())

    summary = {
        "raw_rows": int(len(df)),
        "raw_columns": int(df.shape[1]),
        "exact_duplicate_rows": exact_dups,
        "rows_after_exact_dedup": int(len(df_dedup)),
        "test_type_counts_raw": {str(k): int(v) for k, v in df[test_col].fillna("<MISSING>").value_counts().items()},
        "test_type_counts_dedup": {str(k): int(v) for k, v in df_dedup[test_col].fillna("<MISSING>").value_counts().items()},
        "missing_values_per_col_raw": {str(c): int(df[c].isna().sum()) for c in df.columns},
        "tensile_dedup_counts": {
            "total_T_rows": int(len(tensile)),
            "T_with_YS": int(tensile[ys_col].notna().sum()),
            "T_with_UTS": int(tensile[uts_col].notna().sum()),
            "T_with_Elongation": int(tensile[el_col].notna().sum()),
            "T_with_YS_and_UTS": int(len(tensile_both)),
            "T_with_YS_UTS_and_Elongation": int((tensile[ys_col].notna() & tensile[uts_col].notna() & tensile[el_col].notna()).sum()),
            "T_unique_formulas": int(tensile["FORMULA"].nunique()),
            "T_unique_references": int(tensile["IDENTIFIER: Reference ID"].nunique()),
            "T_ys_gt_uts_count": ys_gt_uts_t,
        },
        "compression_dedup_count": int(len(comp)),
        "unique_formulas_all": int(df_dedup["FORMULA"].nunique()),
        "unique_references_all": int(df_dedup["IDENTIFIER: Reference ID"].nunique()),
    }
    return summary, df


def check_cross_dataset_overlap(
    birbilis: pd.DataFrame,
    matminer: pd.DataFrame,
    fatigue: pd.DataFrame,
    creep: pd.DataFrame,
) -> dict[str, Any]:
    # 1. Birbilis vs Matminer on 12 common elements (Al, C, Co, Cr, Mn, Mo, N, Nb, Ni, Si, Ti, V) + W in Matminer
    common_12 = ["C", "Mn", "Si", "Cr", "Ni", "Mo", "V", "N", "Nb", "Co", "Al", "Ti"]
    b_arr = birbilis[common_12].to_numpy(dtype=float)
    m_cols = [c.lower() for c in common_12]
    m_arr = matminer[m_cols].to_numpy(dtype=float)
    m_has_w = int((matminer["w"] > 0).sum())

    # Deduplicate composition matrices for comparison
    b_u = np.unique(np.round(b_arr, 4), axis=0)
    m_u = np.unique(np.round(m_arr, 4), axis=0)

    # Pairwise L-infinity distance between Matminer unique compositions and Birbilis unique compositions
    # Shape: (len(m_u), len(b_u))
    diff = np.abs(m_u[:, None, :] - b_u[None, :, :]).max(axis=2)
    min_linf = diff.min(axis=1)
    # Also check target proximity for exact/near matches (tol <= 0.05 wt%)
    exact_001 = int((min_linf <= 0.01).sum())
    near_005 = int((min_linf <= 0.05).sum())
    near_010 = int((min_linf <= 0.10).sum())

    # Check full-row L-inf across all 312 Matminer rows (with W==0 constraint for true match)
    diff_all = np.abs(m_arr[:, None, :] - b_arr[None, :, :]).max(axis=2)
    w_zero = (matminer["w"].to_numpy(dtype=float) <= 0.01)
    best_idx = diff_all.argmin(axis=1)
    best_dist = diff_all[np.arange(len(matminer)), best_idx]
    row_match_005 = int(((best_dist <= 0.05) & w_zero).sum())

    # Check Fe-rich / Cr-range comparison between Birbilis and Creep
    b_fe_ge_50 = int((birbilis["Fe"] >= 50.0).sum())
    b_2_25_cr = int(((birbilis["Cr"] >= 1.8) & (birbilis["Cr"] <= 2.7) & (birbilis["Mo"] >= 0.8)).sum())
    b_9_12_cr = int(((birbilis["Cr"] >= 8.0) & (birbilis["Cr"] <= 13.0)).sum())

    # Compare Birbilis vs Fatigue on 9 fatigue elements
    fat_elems = ["C", "Si", "Mn", "P", "S", "Ni", "Cr", "Cu", "Mo"]
    f_arr = np.unique(np.round(fatigue[fat_elems].to_numpy(dtype=float), 4), axis=0)
    b_f_arr = np.unique(np.round(birbilis[fat_elems].to_numpy(dtype=float), 4), axis=0)
    f_diff = np.abs(f_arr[:, None, :] - b_f_arr[None, :, :]).max(axis=2).min(axis=1)
    fatigue_near_005 = int((f_diff <= 0.05).sum())

    # Compare Birbilis vs Creep on 18 common elements (excl Re, W, Ta, O vs Zr)
    common_bc = ["C", "Si", "Mn", "P", "S", "Cr", "Mo", "Ni", "Cu", "V", "Nb", "N", "Al", "B", "Co"]
    c_arr = np.unique(np.round(creep[common_bc].to_numpy(dtype=float), 4), axis=0)
    b_c_arr = np.unique(np.round(birbilis[common_bc].to_numpy(dtype=float), 4), axis=0)
    bc_diff = np.abs(c_arr[:, None, :] - b_c_arr[None, :, :]).max(axis=2).min(axis=1)
    creep_near_005 = int((bc_diff <= 0.05).sum())

    return {
        "birbilis_vs_matminer": {
            "common_elements_12": common_12,
            "matminer_rows_with_W_gt_0": m_has_w,
            "birbilis_unique_12elem_compositions": int(len(b_u)),
            "matminer_unique_12elem_compositions": int(len(m_u)),
            "matminer_unique_compositions_within_0_01_wt_pct": exact_001,
            "matminer_unique_compositions_within_0_05_wt_pct": near_005,
            "matminer_unique_compositions_within_0_10_wt_pct": near_010,
            "matminer_rows_within_0_05_wt_pct_and_W_le_0_01": row_match_005,
            "matminer_min_linf_wt_pct_median": float(np.median(min_linf)),
            "matminer_min_linf_wt_pct_min": float(min_linf.min()),
        },
        "birbilis_vs_fatigue": {
            "common_elements_9": fat_elems,
            "fatigue_unique_compositions": int(len(f_arr)),
            "fatigue_compositions_within_0_05_wt_pct_of_birbilis": fatigue_near_005,
            "fatigue_min_linf_wt_pct_min": float(f_diff.min()),
        },
        "birbilis_vs_creep": {
            "common_elements_15": common_bc,
            "creep_unique_compositions": int(len(c_arr)),
            "creep_compositions_within_0_05_wt_pct_of_birbilis": creep_near_005,
            "creep_min_linf_wt_pct_min": float(bc_diff.min()),
            "birbilis_rows_with_Fe_ge_50": b_fe_ge_50,
            "birbilis_rows_2_25Cr_Mo_like": b_2_25_cr,
            "birbilis_rows_9_12Cr_like": b_9_12_cr,
        },
    }


def main() -> None:
    MANIFESTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    hashes = {k: sha256_file(p) for k, p in RAW_FILES.items()}

    birbilis_sum, birbilis_df = audit_birbilis(RAW_FILES["birbilis_steel_2025"])
    creep_sum, creep_df = audit_creep(RAW_FILES["cambridge_creep_taka"])
    matminer_sum, matminer_df = audit_matminer_steel(RAW_FILES["matminer_steel_strength"])
    fatigue_sum, fatigue_df = audit_fatigue(RAW_FILES["nims_fatigue_data"])
    alloys_sum, alloys_df = audit_alloys_csv(RAW_FILES["alloys_csv"])
    hea_sum, hea_df = audit_hea(RAW_FILES["borg_hea_2020"])
    overlap_sum = check_cross_dataset_overlap(birbilis_df, matminer_df, fatigue_df, creep_df)

    quality_report = {
        "hashes_sha256": hashes,
        "datasets": {
            "birbilis_steel_2025": birbilis_sum,
            "cambridge_creep_taka": creep_sum,
            "matminer_steel_strength": matminer_sum,
            "nims_fatigue_data": fatigue_sum,
            "alloys_csv": alloys_sum,
            "borg_hea_2020": hea_sum,
        },
        "cross_dataset_overlap": overlap_sum,
    }

    with (REPORTS_DIR / "data_quality.json").open("w", encoding="utf-8") as f:
        json.dump(to_py(quality_report), f, indent=2)

    # Write data/manifests/datasets.csv
    manifest_rows = [
        {
            "dataset_id": "birbilis_steel_2025",
            "registered_path": str(RAW_FILES["birbilis_steel_2025"].relative_to(ROOT)).replace("\\", "/"),
            "filename_version": "Steel database with labelled clusters.xlsx (v1, Oct 2025)",
            "sha256": hashes["birbilis_steel_2025"],
            "origin_url_doi": "https://data.mendeley.com/datasets/jmwb9ddd43/1 | DOI:10.17632/jmwb9ddd43.1",
            "source_author_year": "Birbilis, Ghorbani & Zhao (2025)",
            "license_reuse_status": "CC BY 4.0 (verified via Mendeley Data metadata)",
            "alloy_family": "Conventional & specialty steels (228 grades)",
            "raw_rows": birbilis_sum["raw_rows"],
            "columns_sheets": "Sheet1: 31 raw cols (27 populated cols + 4 blank spacer cols)",
            "target_units": "YS (MPa), UTS (MPa), Ductility (%)",
            "composition_basis": "wt.% (18 elements including Fe; Fe matches 100 - sum(others) for most rows)",
            "treatment_test_metadata": "Free-text Processing condition + 12 NLP cluster numbers/labels (0-11)",
            "measured_vs_spec": "Compiled literature/handbook steel property records (mix of standard/spec/tested states)",
            "grouping_identifiers": "Name (228 grades), exact chemistry (18 elements), Processing condition, Cluster Number",
            "phase0_role": "PRIMARY (P0/P1): Steel Property Engine, Inverse Design & Process Explorer",
        },
        {
            "dataset_id": "cambridge_creep_taka",
            "registered_path": str(RAW_FILES["cambridge_creep_taka"].relative_to(ROOT)).replace("\\", "/"),
            "filename_version": "taka + creeprupt.txt (MAP_DATA_CREEP_RUPTURE)",
            "sha256": hashes["cambridge_creep_taka"],
            "origin_url_doi": "https://www.phase-trans.msm.cam.ac.uk/map/data/materials/creeprupt-b.html",
            "source_author_year": "Brun & Yoshida (Cambridge MAP / IHI)",
            "license_reuse_status": "Cambridge MAP academic/open library (attribution required; verify commercial redistribution)",
            "alloy_family": "Heat-resistant ferritic steels (mainly 2.25Cr and 9-12 wt.% Cr)",
            "raw_rows": creep_sum["raw_rows"],
            "columns_sheets": "ASCII whitespace-delimited, 31 numeric columns (no header row; documented in creeprupt.txt)",
            "target_units": "Lifetime (hours; log10(h) for modeling)",
            "composition_basis": "wt.% (19 alloying/impurity elements; Fe balance implicit)",
            "treatment_test_metadata": "Applied stress (MPa), test temp (K), norm/temper/anneal temp (K), time (h), cooling code (0-3); 0K anneal sentinel",
            "measured_vs_spec": "Experimental uniaxial creep rupture tests",
            "grouping_identifiers": "19-element chemistry signature (154 groups), chemistry+heat-treatment state",
            "phase0_role": "PROVISIONAL P2 (preferred durability branch): Creep Life Engine",
        },
        {
            "dataset_id": "matminer_steel_strength",
            "registered_path": str(RAW_FILES["matminer_steel_strength"].relative_to(ROOT)).replace("\\", "/"),
            "filename_version": "steel_strength.csv (Matminer/Citrine mirror)",
            "sha256": hashes["matminer_steel_strength"],
            "origin_url_doi": "https://hackingmaterials.lbl.gov/matminer/dataset_summary.html#steel-strength",
            "source_author_year": "Citrine Informatics / Matminer (Agrawal et al. compilation)",
            "license_reuse_status": "Open academic benchmark via Matminer/Citrine (verify Kaggle mirror provenance)",
            "alloy_family": "High-strength steels (maraging/stainless/high-alloy; YS 1005.9-2510.3 MPa)",
            "raw_rows": matminer_sum["raw_rows"],
            "columns_sheets": "CSV: 17 cols (formula + 13 elements + 3 targets)",
            "target_units": "YS (MPa), UTS (MPa), elongation (%)",
            "composition_basis": "wt.% in element columns (13 elements, Fe balance implicit); formula uses atomic fractions",
            "treatment_test_metadata": "None (composition-only)",
            "measured_vs_spec": "Measured tensile properties compiled from literature/patents",
            "grouping_identifiers": "formula, 13-element chemistry vector",
            "phase0_role": "SECONDARY: Composition-only baseline / independent check after overlap filtering",
        },
        {
            "dataset_id": "nims_fatigue_data",
            "registered_path": str(RAW_FILES["nims_fatigue_data"].relative_to(ROOT)).replace("\\", "/"),
            "filename_version": "data.csv (NIMS MatNavi fatigue benchmark)",
            "sha256": hashes["nims_fatigue_data"],
            "origin_url_doi": "https://github.com/qq-shu/Fatigue-Dataset | DOI:10.3390/ma16237354",
            "source_author_year": "NIMS MatNavi / Agrawal & Choudhary (2014)",
            "license_reuse_status": "Open academic benchmark derived from NIMS MatNavi (cite NIMS & Agrawal/Choudhary)",
            "alloy_family": "Carbon, low-alloy, and carburized steels",
            "raw_rows": fatigue_sum["raw_rows"],
            "columns_sheets": "CSV: 27 cols (Sl. No., 12 HT vars, 9 elements, RedRatio, 3 inclusions, Fatigue)",
            "target_units": "Rotating-bending fatigue strength at 10^7 cycles (MPa)",
            "composition_basis": "wt.% (9 elements; Fe balance implicit)",
            "treatment_test_metadata": "12 HT variables (C/K sentinel 30C + 0h for inactive steps), RedRatio, dA/dB/dC inclusions",
            "measured_vs_spec": "Measured NIMS rotating-bending fatigue tests and optical inclusion ratings",
            "grouping_identifiers": "9-element chemistry pattern (155 unique compositions); exclude Sl. No.",
            "phase0_role": "SECONDARY P2 (optional/parallel durability branch): Fatigue Resistance Engine",
        },
        {
            "dataset_id": "alloys_csv",
            "registered_path": str(RAW_FILES["alloys_csv"].relative_to(ROOT)).replace("\\", "/"),
            "filename_version": "Alloys.csv",
            "sha256": hashes["alloys_csv"],
            "origin_url_doi": "Unverified Kaggle compilation (values match MakeItFrom.com handbook entries)",
            "source_author_year": "Unverified third-party compilation",
            "license_reuse_status": "UNVERIFIED / RESTRICTED — block from training and redistribution",
            "alloy_family": "Fe-dominant and Cr-dominant steels/alloys (2,670 Fe-dominant, 2 Cr-dominant)",
            "raw_rows": alloys_sum["raw_rows"],
            "columns_sheets": "CSV: 33 cols (Alloy, UTS, Liquidus, 30 elements)",
            "target_units": "Header says psi; empirical values match MPa (e.g., CA15=700) — AMBIGUOUS",
            "composition_basis": "wt.% specification midpoints/bounds (sums 95.01-105.23%)",
            "treatment_test_metadata": "Implicit in Alloy name string only; no structured treatment fields",
            "measured_vs_spec": "Handbook specification values, not raw tensile test records; 476 compositions have conflicting UTS",
            "grouping_identifiers": "Alloy name, 30-element chemistry (1,299 unique)",
            "phase0_role": "QUARANTINED: Excluded from all modeling",
        },
        {
            "dataset_id": "borg_hea_2020",
            "registered_path": str(RAW_FILES["borg_hea_2020"].relative_to(ROOT)).replace("\\", "/"),
            "filename_version": "High Entropy Alloy Properties.csv (Borg et al., 2020)",
            "sha256": hashes["borg_hea_2020"],
            "origin_url_doi": "https://doi.org/10.1038/s41597-020-00768-9",
            "source_author_year": "Borg et al. (2020), Scientific Data",
            "license_reuse_status": "CC BY 4.0 (Scientific Data open-access article)",
            "alloy_family": "Multi-principal element / High-entropy alloys (MPEAs/HEAs)",
            "raw_rows": hea_sum["raw_rows"],
            "columns_sheets": "CSV: 20 cols (Reference ID, FORMULA, 18 property/processing/test columns)",
            "target_units": "YS (MPa), UTS (MPa), Elongation (%), Temperature (C)",
            "composition_basis": "Molar/atomic formula ratios in FORMULA (distinct from steel wt.%)",
            "treatment_test_metadata": "Processing method, microstructure/phase, Type of test (T=tensile, C=compression, blank=unknown)",
            "measured_vs_spec": "Mixed measured (YS, UTS, Exp. density/modulus, grain size) and calculated (Calc. density/modulus)",
            "grouping_identifiers": "FORMULA, IDENTIFIER: Reference ID",
            "phase0_role": "DEFERRED P3 (optional): Separate tensile-only (T) HEA/MPEA module",
        },
    ]

    with (MANIFESTS_DIR / "datasets.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)

    # Write data/manifests/field_dictionary.json
    field_dictionary = {
        "birbilis_steel_2025": {
            "Entry": {"role": "id", "dtype": "int", "unit": "none", "notes": "Row index 1..3234; never use as feature"},
            "Name": {"role": "group_id", "dtype": "string", "unit": "none", "notes": "Steel grade designation (228 unique); use for provenance and grouped split analysis"},
            "Processing condition": {"role": "raw_text_context", "dtype": "string", "unit": "mixed", "notes": "Free-text processing description; source for categorical/regex parser"},
            "Cluster Number (0 to 11)": {"role": "feature_categorical", "dtype": "int", "unit": "category_0_11", "notes": "NLP-derived processing cluster ID; verified 0 mismatches with col AD"},
            "Cluster Number": {"role": "duplicate_metadata", "dtype": "int", "unit": "category_0_11", "notes": "Identical to Cluster Number (0 to 11); drop duplicate col"},
            "Cluster label": {"role": "metadata_label", "dtype": "string", "unit": "none", "notes": "Human-readable label for each cluster 0..11"},
            "elements_wt_pct": {
                "columns": ["Al", "Cu", "Mn", "N", "Ni", "Ti", "S", "Fe", "Zr", "P", "Si", "V", "Mo", "Co", "C", "Nb", "B", "Cr"],
                "role": "feature_chemistry",
                "dtype": "float",
                "unit": "wt.%",
                "notes": "18 elemental weight percentages; Fe tracks 100 - sum(others)",
            },
            "(Ultimate) Tensile strength (MPa)": {"role": "target", "dtype": "float", "unit": "MPa", "notes": "UTS target; 3234 non-null"},
            "Yield strength (MPa)": {"role": "target", "dtype": "float", "unit": "MPa", "notes": "YS target; 3234 non-null; 2 anomalous rows where YS > UTS"},
            "Ductility (%)": {"role": "target_optional", "dtype": "float", "unit": "%", "notes": "Elongation/ductility target; 3234 non-null"},
        },
        "cambridge_creep_taka": {
            "lifetime_h": {"col_1_based": 1, "role": "target", "dtype": "float", "unit": "hours", "notes": "Model as log10(lifetime_h); all 2066 rows > 0; no explicit censoring flag"},
            "rupture_stress_mpa": {"col_1_based": 2, "role": "feature_loading", "dtype": "float", "unit": "MPa", "notes": "Constant uniaxial applied stress"},
            "temperature_k": {"col_1_based": 3, "role": "feature_loading", "dtype": "float", "unit": "K", "notes": "Creep test temperature in Kelvin"},
            "elements_wt_pct": {
                "cols_1_based": "4-21, 31",
                "columns": ["C", "Si", "Mn", "P", "S", "Cr", "Mo", "W", "Ni", "Cu", "V", "Nb", "N", "Al", "B", "Co", "Ta", "O", "Re"],
                "role": "feature_chemistry",
                "dtype": "float",
                "unit": "wt.%",
                "notes": "19 elements in wt.%; Fe balance implicit",
            },
            "norm_temp_k": {"col_1_based": 22, "role": "feature_process", "dtype": "float", "unit": "K", "notes": "Normalising temperature (1123-1453 K)"},
            "norm_time_h": {"col_1_based": 23, "role": "feature_process", "dtype": "float", "unit": "hours", "notes": "Normalising duration"},
            "norm_cooling_code": {"col_1_based": 24, "role": "feature_process_cat", "dtype": "int", "unit": "code", "notes": "0=furnace, 1=air, 2=oil quench, 3=water quench"},
            "temper_temp_k": {"col_1_based": 25, "role": "feature_process", "dtype": "float", "unit": "K", "notes": "Tempering temperature (823-1133 K)"},
            "temper_time_h": {"col_1_based": 26, "role": "feature_process", "dtype": "float", "unit": "hours", "notes": "Tempering duration"},
            "temper_cooling_code": {"col_1_based": 27, "role": "feature_process_cat", "dtype": "int", "unit": "code", "notes": "0=furnace, 1=air, 2=oil quench, 3=water quench"},
            "anneal_temp_k": {"col_1_based": 28, "role": "feature_process", "dtype": "float", "unit": "K", "notes": "SENTINEL: 0 means no annealing applied (1557/2066 rows); nonzero 873-1023 K"},
            "anneal_time_h": {"col_1_based": 29, "role": "feature_process", "dtype": "float", "unit": "hours", "notes": "Placeholder/non-zero value even when anneal_temp_k==0; must gate on anneal_temp_k > 0"},
            "anneal_cooling_code": {"col_1_based": 30, "role": "feature_process_cat", "dtype": "int", "unit": "code", "notes": "Must treat as 'not annealed' when anneal_temp_k==0"},
        },
        "matminer_steel_strength": {
            "formula": {"role": "group_id_provenance", "dtype": "string", "unit": "atomic_fraction_formula", "notes": "Provenance & grouping key only"},
            "elements_wt_pct": {
                "columns": ["c", "mn", "si", "cr", "ni", "mo", "v", "n", "nb", "co", "w", "al", "ti"],
                "role": "feature_chemistry",
                "dtype": "float",
                "unit": "wt.%",
                "notes": "13 elements in wt.% (Fe omitted)",
            },
            "yield strength": {"role": "target", "dtype": "float", "unit": "MPa", "notes": "312/312 present (1005.9-2510.3 MPa)"},
            "tensile strength": {"role": "target", "dtype": "float", "unit": "MPa", "notes": "312/312 present (1019-2570 MPa)"},
            "elongation": {"role": "target_optional", "dtype": "float", "unit": "%", "notes": "303/312 present (9 missing)"},
        },
        "nims_fatigue_data": {
            "Sl. No.": {"role": "id", "dtype": "int", "unit": "none", "notes": "Row serial number; EXCLUDE from features (corr with Fatigue = -0.26)"},
            "heat_treatment": {
                "columns": ["NT", "THT", "THt", "THQCr", "CT", "Ct", "DT", "Dt", "QmT", "TT", "Tt", "TCr"],
                "role": "feature_process",
                "dtype": "float",
                "unit": "C / min_or_h / C_per_s",
                "notes": "30 C + 0 time codes inactive treatment step (e.g., non-carburized steels have CT=30, Ct=0, DT=30, Dt=0)",
            },
            "elements_wt_pct": {
                "columns": ["C", "Si", "Mn", "P", "S", "Ni", "Cr", "Cu", "Mo"],
                "role": "feature_chemistry",
                "dtype": "float",
                "unit": "wt.%",
                "notes": "9 elements in wt.% (Fe balance implicit)",
            },
            "RedRatio": {"role": "feature_process", "dtype": "float", "unit": "ratio", "notes": "Ingot-to-bar reduction ratio"},
            "dA_dB_dC": {
                "columns": ["dA", "dB", "dC"],
                "role": "feature_optional_measured",
                "dtype": "float",
                "unit": "area_%",
                "notes": "Measured inclusion area fractions (JIS/NIMS); exclude from composition+HT-only design mode",
            },
            "Fatigue": {"role": "target", "dtype": "float", "unit": "MPa", "notes": "Rotating-bending fatigue strength at 10^7 cycles (MPa)"},
        },
        "alloys_csv": {
            "status": "QUARANTINED",
            "reason": "UTS header says (psi) while inspected values (e.g., CA15=700) are MPa; 476 compositions have conflicting UTS; spec sums 95.01-105.23%; no YS; unverified license",
        },
        "borg_hea_2020": {
            "status": "DEFERRED_P3",
            "notes": "Tensile-only subset (Type of test == 'T', n=357 after dedup) must be strictly separated from compression ('C', n=780) and unknown (n=388). Atomic/molar formula basis.",
        },
    }

    with (MANIFESTS_DIR / "field_dictionary.json").open("w", encoding="utf-8") as f:
        json.dump(field_dictionary, f, indent=2)

    # Write data/manifests/supported_domain.json
    supported_domain = {
        "primary_steel_engine": {
            "dataset_id": "birbilis_steel_2025",
            "material_domain": "Conventional and specialty steels (228 grades across 12 processing clusters)",
            "raw_records": birbilis_sum["raw_rows"],
            "expected_dedup_exact_records": birbilis_sum["raw_rows"] - birbilis_sum["exact_duplicates_excluding_entry_id"],
            "anomalous_rows_to_quarantine_or_review": birbilis_sum["physical_consistency"]["ys_gt_uts_count"],
            "targets": {
                "yield_strength": {"column": "Yield strength (MPa)", "unit": "MPa", "min_observed": 159.0, "max_observed": 2395.0},
                "uts": {"column": "(Ultimate) Tensile strength (MPa)", "unit": "MPa", "min_observed": 275.0, "max_observed": 2451.0},
                "ductility": {"column": "Ductility (%)", "unit": "%", "min_observed": 3.0, "max_observed": 46.0},
            },
            "composition_schema": {
                "unit": "wt.%",
                "elements": ["Al", "Cu", "Mn", "N", "Ni", "Ti", "S", "Fe", "Zr", "P", "Si", "V", "Mo", "Co", "C", "Nb", "B", "Cr"],
                "fe_balance_rule": "Explicit Fe column; validate sum in [98.5, 101.5] wt.% and Fe >= 50 wt.% for steels",
            },
            "processing_schema": {
                "categorical_cluster": "Cluster Number (0 to 11) + Cluster label (3234/3234 complete)",
                "numeric_extraction_candidate": "Secondary/optional parsed temperatures (temper/quench) only if validated in Phase 1; primary Process Explorer uses verified categorical cluster comparisons",
            },
            "recommended_split_strategy": "Group split by exact 18-element composition (or Name where multiple grades share chemistry) -> 70/15/15 train/calibration/test grouped manifests so no identical steel grade/composition leaks across splits.",
        },
        "creep_rupture_engine": {
            "dataset_id": "cambridge_creep_taka",
            "priority": "P2 (preferred durability branch)",
            "material_domain": "Heat-resistant ferritic steels (primarily 2.25Cr and 9-12 wt.% Cr steels)",
            "raw_records": creep_sum["raw_rows"],
            "usable_records_estimate": creep_sum["raw_rows"] - creep_sum["exact_duplicate_rows"],
            "target": {"column": "lifetime_h", "model_space": "log10(hours)", "unit": "hours", "min_observed": 0.6, "max_observed": 192607.0},
            "loading_inputs": {"rupture_stress_mpa": "18-530 MPa", "temperature_k": "723-977 K (UI may display C)"},
            "sentinel_handling": "When anneal_temp_k == 0 (1557 rows), set is_annealed=0 and mask anneal_temp_k / anneal_time_h / anneal_cooling_code as Not Applicable.",
            "recommended_split_strategy": "Group split by 19-element composition signature (154 unique chemistries) -> grouped train/calibration/test or grouped K-fold CV with independent calibration.",
            "limitations": "No censoring/runout indicator column in source; failure-only empirical screening under constant uniaxial stress & temperature; not RUL or component safety life.",
        },
        "fatigue_resistance_engine": {
            "dataset_id": "nims_fatigue_data",
            "priority": "P2 (secondary/parallel if schedule permits)",
            "material_domain": "NIMS rotating-bending fatigue steels (carbon, low-alloy, carburized)",
            "raw_records": fatigue_sum["raw_rows"],
            "target": {"column": "Fatigue", "unit": "MPa", "criterion": "Rotating-bending fatigue strength at 10^7 cycles"},
            "recommended_split_strategy": "Group split by 9-element composition (155 unique chemistries); exclude Sl. No.; separate chemistry+HT model vs chemistry+HT+inclusions model.",
        },
        "quarantined_or_deferred": {
            "alloys_csv": "QUARANTINED — unit mismatch (psi label vs MPa values), conflicting UTS across 476 chemistries, no YS, unverified license.",
            "matminer_steel_strength": "AUXILIARY — composition-only high-strength steels (312 rows); evaluate overlap (especially W-free rows) before any external challenge test.",
            "borg_hea_2020": "DEFERRED P3 — separate tensile-only (n=357 dedup; 275 YS+UTS; 248 all 3) MPEA domain if Phases 0-7 complete ahead of schedule.",
        },
    }

    with (MANIFESTS_DIR / "supported_domain.json").open("w", encoding="utf-8") as f:
        json.dump(supported_domain, f, indent=2)

    print("Phase 0 audit complete.")
    print(f"Birbilis rows: {birbilis_sum['raw_rows']}, exact dups (excl Entry): {birbilis_sum['exact_duplicates_excluding_entry_id']}, YS>UTS: {birbilis_sum['physical_consistency']['ys_gt_uts_count']}")
    print(f"Creep rows: {creep_sum['raw_rows']}, exact dups: {creep_sum['exact_duplicate_rows']}, unique chems: {creep_sum['unique_compositions']}")
    print(f"Matminer rows: {matminer_sum['raw_rows']}, overlap <=0.05 wt% (W<=0.01): {overlap_sum['birbilis_vs_matminer']['matminer_rows_within_0_05_wt_pct_and_W_le_0_01']}")
    print(f"Fatigue rows: {fatigue_sum['raw_rows']}, unique chems: {fatigue_sum['unique_compositions']}")
    print(f"HEA rows: {hea_sum['raw_rows']}, tensile dedup: {hea_sum['tensile_dedup_counts']['total_T_rows']}")


if __name__ == "__main__":
    main()
