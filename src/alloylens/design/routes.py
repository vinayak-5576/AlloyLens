"""Canonical coherent observed processing routes extracted from training data."""

from __future__ import annotations

from typing import Any

import pandas as pd

from alloylens.config import BIRBILIS_CLUSTER_DISPLAY_NAMES
from alloylens.features.descriptors import ROUTE_BINARY_COLS

PROCESS_KEY_COLS = ["cluster_id", "quench_medium", "cooling_mode"] + ROUTE_BINARY_COLS


def describe_route(row: dict[str, Any]) -> str:
    """Build a concise human-readable description of a coherent processing route."""
    flags = [c.replace("route_", "").replace("_", " ") for c in ROUTE_BINARY_COLS if int(row[c]) == 1]
    flag_str = ", ".join(flags) if flags else "unspecified route"
    return (
        f"Cluster {int(row['cluster_id'])} | {flag_str} | "
        f"quench={row['quench_medium']} | cooling={row['cooling_mode']}"
    )


def get_observed_training_routes(
    train_df: pd.DataFrame,
    min_count: int = 5,
    exclude_clusters: tuple[int, ...] = (11,),
) -> list[dict[str, Any]]:
    """Return coherent non-blocked processing routes observed in the training partition."""
    sub = train_df[~train_df["cluster_id"].isin(exclude_clusters)].copy()
    grouped = (
        sub.groupby(PROCESS_KEY_COLS, as_index=False)
        .size()
        .rename(columns={"size": "train_count"})
    )
    grouped = grouped[grouped["train_count"] >= min_count].sort_values(
        ["train_count", "cluster_id"], ascending=[False, True]
    ).reset_index(drop=True)

    routes: list[dict[str, Any]] = []
    for idx, r in grouped.iterrows():
        rec = {
            "route_id": f"R{idx:02d}",
            "cluster_id": int(r["cluster_id"]),
            "cluster_display_name": BIRBILIS_CLUSTER_DISPLAY_NAMES[int(r["cluster_id"])],
            "quench_medium": str(r["quench_medium"]),
            "cooling_mode": str(r["cooling_mode"]),
            "train_count": int(r["train_count"]),
        }
        for c in ROUTE_BINARY_COLS:
            rec[c] = int(r[c])
        rec["route_summary"] = describe_route(rec)
        routes.append(rec)
    return routes
