"""Cambridge MAP creep rupture dataset ingestion and sentinel handling."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from alloylens.config import CREEP_ELEMENTS, CREEP_RAW_COLUMNS, RAW_FILES
from alloylens.ingestion.provenance import (
    assign_chemistry_groups,
    audit_near_identical_chemistries,
    sha256_file,
)


def classify_creep_subfamily(cr_wt_pct: float) -> str:
    """Classify heat-resistant ferritic steel subfamily by Cr content."""
    if 1.5 <= cr_wt_pct <= 3.5:
        return "2.25Cr_low_alloy"
    if 8.0 <= cr_wt_pct <= 13.0:
        return "9_to_12Cr_ferritic_martensitic"
    return "other_Cr_transitional"


def ingest_creep(raw_path: Path | None = None) -> dict[str, Any]:
    """Parse Cambridge MAP taka file, apply annealing sentinel rules, and preserve replicates."""
    path = raw_path or RAW_FILES["cambridge_creep_taka"]
    raw_sha = sha256_file(path)

    df = pd.read_csv(path, sep=r"\s+", header=None, names=CREEP_RAW_COLUMNS)
    df["source_row_id"] = np.arange(1, len(df) + 1)
    df["record_id"] = [f"CREEP_{i:04d}" for i in range(len(df))]
    df["source_dataset"] = "cambridge_creep_taka"

    # Preserve genuine repeat experiments; verify positive physical values
    assert (df["lifetime_h"] > 0).all(), "Non-positive rupture lifetime detected"
    assert (df["rupture_stress_mpa"] > 0).all(), "Non-positive stress detected"
    assert (df["temperature_k"] > 273.15).all(), "Invalid test temperature detected"

    # Documented annealing sentinel handling:
    # When anneal_temp_k == 0, source stores placeholder anneal_time_h=2.0 and cooling_code=1.
    is_annealed = df["anneal_temp_k"] > 0
    df["is_annealed"] = is_annealed.astype(int)
    df.loc[~is_annealed, ["anneal_temp_k", "anneal_time_h", "anneal_cooling_code"]] = np.nan

    # Explicit temperature in Celsius for convenience alongside Kelvin
    df["temperature_c"] = df["temperature_k"] - 273.15

    # Log10 target
    df["log10_lifetime_h"] = np.log10(df["lifetime_h"])

    # Subfamily classification & supported domain flag
    df["steel_subfamily"] = df["Cr"].apply(classify_creep_subfamily)
    df["is_core_subfamily"] = df["steel_subfamily"].isin(
        ["2.25Cr_low_alloy", "9_to_12Cr_ferritic_martensitic"]
    ).astype(int)

    # Chemistry grouping (154 unique 19-element chemistries)
    df["group_id"] = assign_chemistry_groups(df, elem_cols=CREEP_ELEMENTS, prefix="CREEP_G")

    # Mark repeat-condition tests for transparency (preserved, NOT dropped)
    ht_cols = [
        "norm_temp_k", "norm_time_h", "norm_cooling_code",
        "temper_temp_k", "temper_time_h", "temper_cooling_code",
        "is_annealed", "anneal_temp_k", "anneal_time_h", "anneal_cooling_code",
    ]
    cond_cols = ["group_id", "rupture_stress_mpa", "temperature_k"] + [
        c for c in ht_cols
    ]
    df["is_replicate_condition"] = df.duplicated(subset=cond_cols, keep=False).astype(int)

    ordered_cols = (
        [
            "record_id",
            "source_dataset",
            "source_row_id",
            "group_id",
            "steel_subfamily",
            "is_core_subfamily",
            "is_replicate_condition",
        ]
        + CREEP_ELEMENTS
        + [
            "norm_temp_k", "norm_time_h", "norm_cooling_code",
            "temper_temp_k", "temper_time_h", "temper_cooling_code",
            "is_annealed", "anneal_temp_k", "anneal_time_h", "anneal_cooling_code",
            "rupture_stress_mpa", "temperature_k", "temperature_c",
            "lifetime_h", "log10_lifetime_h",
        ]
    )
    clean = df[ordered_cols].copy()

    near_chem_audit = audit_near_identical_chemistries(
        clean, elem_cols=CREEP_ELEMENTS, group_col="group_id", label_col="steel_subfamily"
    )

    return {
        "raw_sha256": raw_sha,
        "raw_rows": int(len(clean)),
        "clean_df": clean,
        "exclusions": [],
        "near_identical_chemistry_audit": near_chem_audit,
        "subfamily_counts": clean["steel_subfamily"].value_counts().to_dict(),
        "anneal_sentinel_masked_rows": int((clean["is_annealed"] == 0).sum()),
        "replicate_condition_rows": int((clean["is_replicate_condition"] == 1).sum()),
    }
