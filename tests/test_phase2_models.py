"""Phase 2 model artifact, descriptor, leakage-guard, and evaluation tests."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alloylens.config import BIRBILIS_ELEMENTS, PROCESSED_DIR, REPORTS_DIR, ROOT_DIR  # noqa: E402
from alloylens.features.descriptors import (  # noqa: E402
    DESCRIPTOR_COLS,
    FORBIDDEN_LEAKAGE_COLS,
    SteelFeatureSelector,
    compute_steel_descriptors,
    get_feature_whitelist,
)

ARTIFACTS_DIR = ROOT_DIR / "artifacts" / "models"


class TestPhase2Models(unittest.TestCase):
    def test_descriptor_equations_and_finiteness(self) -> None:
        df = pd.read_csv(PROCESSED_DIR / "steel_primary_clean.csv")
        desc = compute_steel_descriptors(df)
        self.assertEqual(list(desc.columns), DESCRIPTOR_COLS)
        self.assertFalse(desc.isna().any().any())
        self.assertTrue(np.isfinite(desc.to_numpy()).all())
        self.assertTrue((desc["mixing_entropy_r"] >= 0).all())

        # Exact manual check on synthetic 4140-like composition
        row = pd.DataFrame([{el: 0.0 for el in BIRBILIS_ELEMENTS}])
        row["C"] = 0.40
        row["Mn"] = 0.80
        row["Si"] = 0.25
        row["Cr"] = 1.00
        row["Mo"] = 0.20
        row["Fe"] = 97.35
        d1 = compute_steel_descriptors(row).iloc[0]
        expected_ce = 0.40 + 0.80 / 6.0 + (1.00 + 0.20) / 5.0
        self.assertAlmostEqual(float(d1["ce_iiw_wt_pct"]), expected_ce, places=9)
        self.assertAlmostEqual(float(d1["total_alloying_wt_pct"]), 2.65, places=9)

    def test_feature_whitelist_blocks_leakage(self) -> None:
        for fs in ("E1", "E2", "E3"):
            wl = get_feature_whitelist(fs)
            all_cols = set(wl["numeric"] + wl["binary"] + wl["categorical"])
            self.assertEqual(len(all_cols & FORBIDDEN_LEAKAGE_COLS), 0)
            sel = SteelFeatureSelector(feature_set=fs).fit(pd.DataFrame())
            self.assertEqual(len(set(sel.output_cols_) & FORBIDDEN_LEAKAGE_COLS), 0)

    def test_artifacts_reproduce_frozen_test_predictions(self) -> None:
        clean = pd.read_csv(PROCESSED_DIR / "steel_primary_clean.csv")
        test_df = clean[clean["split"] == "test"].reset_index(drop=True)
        preds_csv = pd.read_csv(REPORTS_DIR / "phase2_test_predictions.csv")
        self.assertEqual(len(preds_csv), len(test_df))

        for target, pred_col in [("ys_mpa", "ys_pred"), ("uts_mpa", "uts_pred"), ("ductility_pct", "ductility_pred")]:
            pipe = joblib.load(ARTIFACTS_DIR / f"steel_{target}_v1.joblib")
            pred = pipe.predict(test_df)
            self.assertTrue(np.allclose(pred, preds_csv[pred_col].to_numpy(), rtol=1e-7, atol=1e-7))

    def test_cv_table_completeness_and_evaluation_schema(self) -> None:
        cv_df = pd.read_csv(REPORTS_DIR / "phase2_cv_results.csv")
        self.assertEqual(len(cv_df), 45)  # 3 targets * 3 feature sets * 5 model families
        with (REPORTS_DIR / "phase2_evaluation.json").open("r", encoding="utf-8") as f:
            ev = json.load(f)
        self.assertEqual(ev["split_integrity"]["calibration_rows_preserved_untouched"], 268)
        self.assertEqual(ev["split_integrity"]["train_rows"], 1400)
        self.assertEqual(ev["split_integrity"]["test_rows"], 274)
        self.assertTrue(ev["per_cluster_test_errors"]["uts_mpa"]["11"]["insufficient_coverage_flag"])
        self.assertIn("strict_linf_0_01", ev["near_chemistry_cv_sensitivity"]["by_target"]["uts_mpa"])
        self.assertIn("strict_linf_0_05", ev["near_chemistry_cv_sensitivity"]["by_target"]["uts_mpa"])


if __name__ == "__main__":
    unittest.main()
