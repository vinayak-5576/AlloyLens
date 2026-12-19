"""NIMS-derived steel fatigue strength ingestion and inactive-stage handling."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from alloylens.config import (
    FATIGUE_ELEMENTS,
    FATIGUE_HT_COLS,
    FATIGUE_INCLUSION_COLS,
    RAW_FILES,
)
from alloylens.ingestion.provenance import (
    assign_chemistry_groups,
    audit_near_identical_chemistries,
    sha256_file,
)


def ingest_fatigue(raw_path: Path | None = None) -> dict[str, Any]:
    """Load NIMS fatigue data, remove Sl. No. from features, and handle 30C/0h sentinels."""
    path = raw_path or RAW_FILES["nims_fatigue_data"]
    raw_sha = sha256_file(path)

    raw_df = pd.read_csv(path)
    df = raw_df.copy()

    # Keep Sl. No. strictly as provenance ID, NEVER as a model feature
    df["source_row_id"] = df["Sl. No."].astype(int)
    df = df.drop(columns=["Sl. No."])

    df["record_id"] = [f"FAT_{i:04d}" for i in range(len(df))]
    df["source_dataset"] = "nims_fatigue_data"
    df = df.rename(columns={"Fatigue": "fatigue_strength_mpa"})

    # Explicit inactive-stage indicators for 30 C + 0 h sentinels
    df["has_through_hardening"] = ((df["THT"] > 30) | (df["THt"] > 0)).astype(int)
    df["has_carburizing"] = ((df["CT"] > 30) | (df["Ct"] > 0)).astype(int)
    df["has_diffusion"] = ((df["DT"] > 30) | (df["Dt"] > 0)).astype(int)
    df["has_tempering"] = ((df["TT"] > 30) | (df["Tt"] > 0)).astype(int)

    # Mask temperatures/cooling rates for inactive stages so 30 C sentinel is not treated as real HT temp
    df.loc[df["has_through_hardening"] == 0, ["THT", "THQCr"]] = np.nan
    df.loc[df["has_carburizing"] == 0, ["CT", "QmT"]] = np.nan
    df.loc[df["has_diffusion"] == 0, ["DT"]] = np.nan
    df.loc[df["has_tempering"] == 0, ["TT", "TCr"]] = np.nan

    # Chemistry grouping (155 unique 9-element compositions)
    df["group_id"] = assign_chemistry_groups(df, elem_cols=FATIGUE_ELEMENTS, prefix="FAT_G")

    stage_flags = [
        "has_through_hardening",
        "has_carburizing",
        "has_diffusion",
        "has_tempering",
    ]
    ordered_cols = (
        ["record_id", "source_dataset", "source_row_id", "group_id"]
        + FATIGUE_ELEMENTS
        + stage_flags
        + FATIGUE_HT_COLS
        + ["RedRatio"]
        + FATIGUE_INCLUSION_COLS
        + ["fatigue_strength_mpa"]
    )
    clean = df[ordered_cols].copy()

    near_chem_audit = audit_near_identical_chemistries(
        clean, elem_cols=FATIGUE_ELEMENTS, group_col="group_id"
    )

    return {
        "raw_sha256": raw_sha,
        "raw_rows": int(len(clean)),
        "clean_df": clean,
        "exclusions": [],
        "near_identical_chemistry_audit": near_chem_audit,
        "inactive_stage_counts": {
            "no_through_hardening": int((clean["has_through_hardening"] == 0).sum()),
            "no_carburizing": int((clean["has_carburizing"] == 0).sum()),
            "no_diffusion": int((clean["has_diffusion"] == 0).sum()),
            "no_tempering": int((clean["has_tempering"] == 0).sum()),
        },
    }
