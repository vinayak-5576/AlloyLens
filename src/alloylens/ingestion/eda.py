"""Phase 1 EDA summaries and static diagnostic plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from alloylens.config import BIRBILIS_ELEMENTS, CREEP_ELEMENTS, FATIGUE_ELEMENTS


def generate_eda_plots(
    steel_df: pd.DataFrame,
    quarantine_df: pd.DataFrame,
    creep_df: pd.DataFrame,
    fatigue_df: pd.DataFrame,
    figures_dir: Path,
) -> list[str]:
    """Generate clean, legible EDA plots for Phase 1 review."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    created: list[str] = []

    # 1. Primary steel targets & clusters
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    sc = axes[0].scatter(
        steel_df["ys_mpa"],
        steel_df["uts_mpa"],
        c=steel_df["cluster_id"],
        cmap="tab20",
        s=14,
        alpha=0.75,
    )
    if len(quarantine_df) > 0:
        axes[0].scatter(
            quarantine_df["Yield strength (MPa)"],
            quarantine_df["(Ultimate) Tensile strength (MPa)"],
            color="red",
            marker="x",
            s=80,
            linewidths=2,
            label="Quarantined (YS > UTS)",
        )
    lims = [100, 2600]
    axes[0].plot(lims, lims, "k--", linewidth=1, label="YS = UTS boundary")
    axes[0].set_xlabel("Yield Strength (MPa)")
    axes[0].set_ylabel("Ultimate Tensile Strength (MPa)")
    axes[0].set_title("Primary Steel: YS vs UTS (n=1,942 valid)")
    axes[0].legend(fontsize=8)

    axes[1].scatter(
        steel_df["ductility_pct"],
        steel_df["uts_mpa"],
        c=steel_df["cluster_id"],
        cmap="tab20",
        s=14,
        alpha=0.75,
    )
    axes[1].set_xlabel("Ductility (%)")
    axes[1].set_ylabel("Ultimate Tensile Strength (MPa)")
    axes[1].set_title("Strength-Ductility Trade-off")

    cl_counts = steel_df.groupby("cluster_id").agg(
        rows=("record_id", "count"),
        groups=("group_id", "nunique"),
    )
    x = np.arange(len(cl_counts))
    axes[2].bar(x - 0.2, cl_counts["rows"], width=0.4, label="Rows", color="#2b5c8f")
    axes[2].bar(x + 0.2, cl_counts["groups"], width=0.4, label="Connected Groups", color="#e07b39")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([str(i) for i in cl_counts.index])
    axes[2].set_xlabel("Processing Cluster ID (0-11)")
    axes[2].set_ylabel("Count")
    axes[2].set_title("Cluster Coverage (C11 has only 2 groups)")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    p1 = figures_dir / "steel_primary_targets_clusters.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    created.append(p1.name)

    # 2. Primary steel chemistry & grouped split balance
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    nonzero_pct = (steel_df[BIRBILIS_ELEMENTS] > 0).mean().sort_values(ascending=True) * 100.0
    axes[0].barh(nonzero_pct.index, nonzero_pct.values, color="#3a7ca5")
    axes[0].set_xlabel("% of Records with Element > 0 wt.%")
    axes[0].set_title("Primary Steel Element Presence (n=1,942)")

    sns.boxplot(data=steel_df, x="split", y="uts_mpa", order=["train", "calibration", "test"], ax=axes[1], color="#74a9cf")
    axes[1].set_xlabel("Frozen Grouped Split")
    axes[1].set_ylabel("UTS (MPa)")
    axes[1].set_title("Primary Steel UTS Across Connected-Group Splits")
    fig.tight_layout()
    p2 = figures_dir / "steel_primary_chemistry_splits.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    created.append(p2.name)

    # 3. Creep EDA
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for subfam, grp in creep_df.groupby("steel_subfamily"):
        axes[0].scatter(grp["rupture_stress_mpa"], grp["log10_lifetime_h"], s=14, alpha=0.65, label=subfam)
    axes[0].set_xlabel("Applied Stress (MPa)")
    axes[0].set_ylabel("log10(Rupture Time / h)")
    axes[0].set_title("Cambridge Creep: Stress vs log10(Lifetime)")
    axes[0].legend(fontsize=8)

    ann_counts = creep_df["is_annealed"].map({0: "Not Annealed (0K sentinel)", 1: "Annealed (>0K)"}).value_counts()
    axes[1].bar(ann_counts.index, ann_counts.values, color=["#c06c84", "#355c7d"])
    axes[1].set_ylabel("Test Rows")
    axes[1].set_title("Creep Annealing Sentinel Breakdown (n=2,066)")
    axes[1].tick_params(axis="x", rotation=10)

    sns.boxplot(data=creep_df, x="split", y="log10_lifetime_h", order=["train", "calibration", "test"], ax=axes[2], color="#88b04b")
    axes[2].set_xlabel("Frozen Chemistry-Grouped Split")
    axes[2].set_ylabel("log10(Rupture Time / h)")
    axes[2].set_title("Creep log10(Lifetime) Across Splits")
    fig.tight_layout()
    p3 = figures_dir / "creep_eda_overview.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    created.append(p3.name)

    # 4. Fatigue EDA
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for carb, grp in fatigue_df.groupby("has_carburizing"):
        lbl = "Carburized" if carb == 1 else "Non-carburized (CT=30C, Ct=0h)"
        axes[0].scatter(grp["C"], grp["fatigue_strength_mpa"], s=20, alpha=0.75, label=lbl)
    axes[0].set_xlabel("Carbon (wt.%)")
    axes[0].set_ylabel("Fatigue Strength at 10^7 cycles (MPa)")
    axes[0].set_title("NIMS Fatigue Strength vs Carbon (n=437)")
    axes[0].legend(fontsize=8)

    sns.boxplot(data=fatigue_df, x="split", y="fatigue_strength_mpa", order=["train", "calibration", "test"], ax=axes[1], color="#f6b26b")
    axes[1].set_xlabel("Frozen Chemistry-Grouped Split")
    axes[1].set_ylabel("Fatigue Strength (MPa)")
    axes[1].set_title("Fatigue Strength Across Chemistry Splits")
    fig.tight_layout()
    p4 = figures_dir / "fatigue_eda_overview.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    created.append(p4.name)

    return created


def build_eda_summary(
    steel_df: pd.DataFrame,
    creep_df: pd.DataFrame,
    fatigue_df: pd.DataFrame,
    matminer_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute quantitative EDA summary across cleaned datasets (no held-out fitting)."""
    steel_target_corr = (
        steel_df[BIRBILIS_ELEMENTS + ["ys_mpa", "uts_mpa", "ductility_pct"]]
        .corr(numeric_only=True)[["ys_mpa", "uts_mpa", "ductility_pct"]]
        .round(4)
        .to_dict()
    )
    creep_corr = (
        creep_df[["rupture_stress_mpa", "temperature_k", "is_annealed"] + CREEP_ELEMENTS + ["log10_lifetime_h"]]
        .corr(numeric_only=True)["log10_lifetime_h"]
        .round(4)
        .to_dict()
    )
    fatigue_corr = (
        fatigue_df[FATIGUE_ELEMENTS + ["has_carburizing", "has_through_hardening", "RedRatio", "fatigue_strength_mpa"]]
        .corr(numeric_only=True)["fatigue_strength_mpa"]
        .round(4)
        .to_dict()
    )
    return {
        "steel_primary": {
            "rows": int(len(steel_df)),
            "connected_groups": int(steel_df["group_id"].nunique()),
            "target_summary": steel_df[["ys_mpa", "uts_mpa", "ductility_pct"]].describe().round(3).to_dict(),
            "pearson_corr_with_targets": steel_target_corr,
        },
        "creep": {
            "rows": int(len(creep_df)),
            "chemistry_groups": int(creep_df["group_id"].nunique()),
            "subfamily_counts": creep_df["steel_subfamily"].value_counts().to_dict(),
            "target_summary": creep_df[["lifetime_h", "log10_lifetime_h", "rupture_stress_mpa", "temperature_k"]].describe().round(3).to_dict(),
            "pearson_corr_with_log10_lifetime": creep_corr,
        },
        "fatigue": {
            "rows": int(len(fatigue_df)),
            "chemistry_groups": int(fatigue_df["group_id"].nunique()),
            "target_summary": fatigue_df[["fatigue_strength_mpa", "RedRatio"]].describe().round(3).to_dict(),
            "pearson_corr_with_fatigue": fatigue_corr,
        },
        "matminer_aux": {
            "rows": int(len(matminer_df)),
            "chemistry_groups": int(matminer_df["group_id"].nunique()),
            "missing_elongation": int(matminer_df["ductility_pct"].isna().sum()),
            "target_summary": matminer_df[["ys_mpa", "uts_mpa", "ductility_pct"]].describe().round(3).to_dict(),
        },
    }
