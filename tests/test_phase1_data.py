"""Phase 1 data integrity, cleaning, sentinel, and zero-leakage tests."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alloylens.config import (  # noqa: E402
    BIRBILIS_ELEMENTS,
    CREEP_ELEMENTS,
    FATIGUE_ELEMENTS,
    MANIFESTS_DIR,
    MATMINER_ELEMENTS,
    PROCESSED_DIR,
    RAW_FILES,
    REPORTS_DIR,
    SPLITS_DIR,
)
from alloylens.ingestion.provenance import sha256_file  # noqa: E402


class TestPhase1DataAndSplits(unittest.TestCase):
    def test_raw_files_immutable_hashes(self) -> None:
        manifest = pd.read_csv(MANIFESTS_DIR / "datasets.csv")
        for _, row in manifest.iterrows():
            did = row["dataset_id"]
            if did in RAW_FILES:
                self.assertEqual(sha256_file(RAW_FILES[did]), row["sha256"], f"Raw hash changed for {did}")

    def test_steel_primary_dedup_quarantine_and_physics(self) -> None:
        clean = pd.read_csv(PROCESSED_DIR / "steel_primary_clean.csv")
        quar = pd.read_csv(PROCESSED_DIR / "steel_primary_quarantine.csv")
        self.assertEqual(len(clean), 1942)
        self.assertEqual(len(quar), 1)
        self.assertEqual(int(clean["duplicate_merge_count"].sum()) + int(quar["duplicate_merge_count"].sum()), 3234)
        self.assertTrue((clean["ys_mpa"] <= clean["uts_mpa"]).all())
        self.assertTrue((clean["ys_mpa"] > 0).all())
        self.assertTrue((clean["uts_mpa"] > 0).all())
        self.assertTrue((clean["ductility_pct"] > 0).all())
        self.assertTrue(((clean["comp_sum_wt_pct"] >= 99.9) & (clean["comp_sum_wt_pct"] <= 100.1)).all())

    def test_steel_primary_zero_leakage_connected_groups(self) -> None:
        clean = pd.read_csv(PROCESSED_DIR / "steel_primary_clean.csv")
        self.assertEqual(clean["group_id"].nunique(), 212)
        splits = ["train", "calibration", "test"]
        self.assertEqual(set(clean["split"].unique()), set(splits))

        for i, s1 in enumerate(splits):
            for s2 in splits[i + 1 :]:
                d1 = clean[clean["split"] == s1]
                d2 = clean[clean["split"] == s2]
                # Disjoint connected group_id
                self.assertEqual(len(set(d1["group_id"]) & set(d2["group_id"])), 0)
                # Disjoint normalized grade names
                self.assertEqual(len(set(d1["grade_name_norm"]) & set(d2["grade_name_norm"])), 0)
                # Disjoint exact 18-element chemistry tuples
                c1 = {tuple(round(float(x), 6) for x in r) for r in d1[BIRBILIS_ELEMENTS].to_numpy()}
                c2 = {tuple(round(float(x), 6) for x in r) for r in d2[BIRBILIS_ELEMENTS].to_numpy()}
                self.assertEqual(len(c1 & c2), 0)

    def test_steel_cluster_purity_and_edge_cases(self) -> None:
        clean = pd.read_csv(PROCESSED_DIR / "steel_primary_clean.csv")
        self.assertEqual(int((clean.groupby("processing_condition_raw")["cluster_id"].nunique() > 1).sum()), 0)
        d5 = clean.loc[clean["cluster_id"] == 5, "cluster_display_name"].iloc[0]
        d8 = clean.loc[clean["cluster_id"] == 8, "cluster_display_name"].iloc[0]
        self.assertNotEqual(d5, d8)
        c11 = clean[clean["cluster_id"] == 11]
        self.assertEqual(c11["group_id"].nunique(), 2)
        self.assertTrue((c11["cluster_insufficient_coverage"] == 1).all())

    def test_creep_sentinels_replicates_and_splits(self) -> None:
        creep = pd.read_csv(PROCESSED_DIR / "creep_clean.csv")
        self.assertEqual(len(creep), 2066)
        self.assertEqual(creep["group_id"].nunique(), 154)
        un_ann = creep[creep["is_annealed"] == 0]
        self.assertEqual(len(un_ann), 1557)
        self.assertTrue(un_ann["anneal_temp_k"].isna().all())
        self.assertTrue(un_ann["anneal_time_h"].isna().all())
        self.assertTrue(un_ann["anneal_cooling_code"].isna().all())
        ann = creep[creep["is_annealed"] == 1]
        self.assertTrue((ann["anneal_temp_k"] > 0).all())
        self.assertTrue(np.allclose(10 ** creep["log10_lifetime_h"], creep["lifetime_h"], rtol=1e-6))

        # Zero chemistry group overlap across splits
        splits = ["train", "calibration", "test"]
        for i, s1 in enumerate(splits):
            for s2 in splits[i + 1 :]:
                g1 = set(creep.loc[creep["split"] == s1, "group_id"])
                g2 = set(creep.loc[creep["split"] == s2, "group_id"])
                self.assertEqual(len(g1 & g2), 0)

    def test_fatigue_no_serial_feature_sentinels_and_splits(self) -> None:
        fat = pd.read_csv(PROCESSED_DIR / "fatigue_clean.csv")
        with (MANIFESTS_DIR / "feature_dictionary.json").open("r", encoding="utf-8") as f:
            fdict = json.load(f)
        self.assertEqual(len(fat), 437)
        self.assertEqual(fat["group_id"].nunique(), 155)
        self.assertNotIn("Sl. No.", fat.columns)
        self.assertIn("source_row_id", fdict["nims_fatigue_data"]["id_and_provenance_excluded_from_features"])
        no_carb = fat[fat["has_carburizing"] == 0]
        self.assertEqual(len(no_carb), 389)
        self.assertTrue(no_carb["CT"].isna().all())
        self.assertTrue(no_carb["QmT"].isna().all())
        self.assertTrue((no_carb["Ct"] == 0).all())

        splits = ["train", "calibration", "test"]
        for i, s1 in enumerate(splits):
            for s2 in splits[i + 1 :]:
                g1 = set(fat.loc[fat["split"] == s1, "group_id"])
                g2 = set(fat.loc[fat["split"] == s2, "group_id"])
                self.assertEqual(len(g1 & g2), 0)
        # Ensure carburized steels (12 groups) are present in all 3 splits
        for s in splits:
            self.assertGreater(int(((fat["split"] == s) & (fat["has_carburizing"] == 1)).sum()), 0)

    def test_matminer_no_zero_fill_and_quarantine(self) -> None:
        mat = pd.read_csv(PROCESSED_DIR / "matminer_aux_clean.csv")
        self.assertEqual(len(mat), 312)
        self.assertEqual(int(mat["ductility_pct"].isna().sum()), 9)
        # Ensure unreported Birbilis elements (Fe, Cu, P, S, Zr, B) were NOT added/zero-filled
        for col in ["Fe", "Cu", "P", "S", "Zr", "B", "fe", "cu", "p", "s", "zr", "b"]:
            self.assertNotIn(col, mat.columns)
        for el in MATMINER_ELEMENTS:
            self.assertIn(el, mat.columns)
        # Quarantine / deferral check
        processed_files = {p.name for p in PROCESSED_DIR.glob("*.csv")}
        self.assertFalse(any("alloys" in name.lower() or "hea" in name.lower() for name in processed_files))

    def test_split_artifacts_and_eda_plots_exist(self) -> None:
        for prefix in ["steel_primary", "creep", "fatigue"]:
            self.assertTrue((SPLITS_DIR / f"{prefix}_assignments.csv").exists())
            self.assertTrue((SPLITS_DIR / f"{prefix}_manifest.json").exists())
        for name in ["split_coverage.json", "eda_summary.json", "numeric_ht_audit.json"]:
            self.assertTrue((REPORTS_DIR / name).exists())
        self.assertGreaterEqual(len(list((REPORTS_DIR / "figures").glob("*.png"))), 4)


if __name__ == "__main__":
    unittest.main()
