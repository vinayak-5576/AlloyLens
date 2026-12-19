"""Auxiliary Matminer steel_strength adapter (no zero-filling of unreported elements)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from alloylens.config import MATMINER_ELEMENTS, RAW_FILES
from alloylens.ingestion.provenance import assign_chemistry_groups, sha256_file


def ingest_matminer_aux(raw_path: Path | None = None) -> dict[str, Any]:
    """Standardize Matminer steel_strength.csv as auxiliary composition-only dataset.

    Preserves only its 13 documented elemental columns (does NOT zero-fill unreported
    elements such as Fe, Cu, P, S, Zr, B) and keeps 9 missing elongation labels as NaN.
    """
    path = raw_path or RAW_FILES["matminer_steel_strength"]
    raw_sha = sha256_file(path)

    raw_df = pd.read_csv(path)
    df = raw_df.copy()
    df["source_row_id"] = range(1, len(df) + 1)
    df["record_id"] = [f"MATM_{i:04d}" for i in range(len(df))]
    df["source_dataset"] = "matminer_steel_strength"

    df = df.rename(
        columns={
            "yield strength": "ys_mpa",
            "tensile strength": "uts_mpa",
            "elongation": "ductility_pct",
        }
    )
    assert (df["ys_mpa"] <= df["uts_mpa"]).all(), "Unexpected YS > UTS in Matminer"

    df["group_id"] = assign_chemistry_groups(df, elem_cols=MATMINER_ELEMENTS, prefix="MATM_G")

    ordered_cols = (
        ["record_id", "source_dataset", "source_row_id", "group_id", "formula"]
        + MATMINER_ELEMENTS
        + ["ys_mpa", "uts_mpa", "ductility_pct"]
    )
    clean = df[ordered_cols].copy()

    return {
        "raw_sha256": raw_sha,
        "raw_rows": int(len(clean)),
        "clean_df": clean,
        "missing_elongation_rows": int(clean["ductility_pct"].isna().sum()),
    }
