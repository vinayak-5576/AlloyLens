"""Provenance, hashing, connected-component grouping, and exclusion logging."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_grade_name(name: str) -> str:
    """Normalize steel grade designation for consistent grouping."""
    s = str(name).strip().upper()
    return re.sub(r"\s+", " ", s)


def compute_chemistry_signature(row: pd.Series, elem_cols: Sequence[str], decimals: int = 6) -> tuple[float, ...]:
    """Build deterministic rounded tuple signature of composition."""
    return tuple(round(float(row[c]), decimals) for c in elem_cols)


def assign_connected_component_groups(
    df: pd.DataFrame,
    name_col: str,
    elem_cols: Sequence[str],
    prefix: str = "CG",
) -> pd.Series:
    """Assign connected-component group IDs linking rows by normalized name or exact chemistry.

    Orders component IDs deterministically by sorted member names/indices so IDs are reproducible.
    """
    n = len(df)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    by_name: dict[str, list[int]] = defaultdict(list)
    by_chem: dict[tuple[float, ...], list[int]] = defaultdict(list)

    for pos, (_, row) in enumerate(df.iterrows()):
        by_name[normalize_grade_name(row[name_col])].append(pos)
        by_chem[compute_chemistry_signature(row, elem_cols)].append(pos)

    for members in by_name.values():
        for m in members[1:]:
            union(members[0], m)
    for members in by_chem.values():
        for m in members[1:]:
            union(members[0], m)

    roots = [find(i) for i in range(n)]
    # Deterministically number components by earliest row / sorted name
    comp_members: dict[int, list[int]] = defaultdict(list)
    for pos, r in enumerate(roots):
        comp_members[r].append(pos)

    ordered_roots = sorted(
        comp_members.keys(),
        key=lambda r: (
            min(normalize_grade_name(df.iloc[p][name_col]) for p in comp_members[r]),
            min(comp_members[r]),
        ),
    )
    root_to_id = {r: f"{prefix}_{idx:03d}" for idx, r in enumerate(ordered_roots)}
    return pd.Series([root_to_id[r] for r in roots], index=df.index, name="group_id")


def assign_chemistry_groups(
    df: pd.DataFrame,
    elem_cols: Sequence[str],
    prefix: str = "CHEM",
) -> pd.Series:
    """Assign deterministic group IDs based on exact rounded chemistry signature."""
    sigs = [compute_chemistry_signature(row, elem_cols) for _, row in df.iterrows()]
    unique_sigs = sorted(set(sigs))
    sig_to_id = {sig: f"{prefix}_{idx:03d}" for idx, sig in enumerate(unique_sigs)}
    return pd.Series([sig_to_id[s] for s in sigs], index=df.index, name="group_id")


def audit_near_identical_chemistries(
    df: pd.DataFrame,
    elem_cols: Sequence[str],
    group_col: str,
    label_col: str | None = None,
    thresholds: Iterable[float] = (0.01, 0.05, 0.10),
) -> dict:
    """Measure cross-group pairs with near-identical compositions under L-infinity distance (wt.%)."""
    dedup_cols = list(elem_cols) + [group_col]
    if label_col and label_col not in dedup_cols:
        dedup_cols.append(label_col)
    u = df.drop_duplicates(subset=list(elem_cols) + [group_col]).reset_index(drop=True)
    arr = u[list(elem_cols)].to_numpy(dtype=float)
    grps = u[group_col].to_numpy()

    diff = np.abs(arr[:, None, :] - arr[None, :, :]).max(axis=2)
    diff[grps[:, None] == grps[None, :]] = np.inf
    triu = np.arange(len(u))[:, None] < np.arange(len(u))[None, :]

    results: dict[str, object] = {"unique_chem_group_pairs_checked": int(len(u))}
    for thr in thresholds:
        ii, jj = np.where((diff <= thr) & triu)
        key = f"cross_group_pairs_linf_le_{thr:.2f}"
        results[key] = int(len(ii))
        if abs(thr - 0.05) < 1e-9:
            sample = []
            for a, b in list(zip(ii, jj))[:25]:
                rec = {
                    "group_a": str(grps[a]),
                    "group_b": str(grps[b]),
                    "linf_wt_pct": round(float(diff[a, b]), 5),
                }
                if label_col:
                    rec["label_a"] = str(u.loc[a, label_col])
                    rec["label_b"] = str(u.loc[b, label_col])
                sample.append(rec)
            results["sample_pairs_le_0_05"] = sample
    return results
