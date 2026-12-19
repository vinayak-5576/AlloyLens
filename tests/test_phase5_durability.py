"""Phase 5 tests: Creep Rupture Life Engine & NIMS Fatigue Resistance Engine."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alloylens.config import (  # noqa: E402
    CREEP_ELEMENTS,
    FATIGUE_ELEMENTS,
    FATIGUE_HT_COLS,
    FIGURES_DIR,
    PROCESSED_DIR,
    REPORTS_DIR,
    ROOT_DIR,
)
from alloylens.durability.creep_engine import (  # noqa: E402
    CreepScenarioExplorer,
    CreepValidationError,
    validate_and_normalize_creep_payload,
)
from alloylens.durability.fatigue_engine import (  # noqa: E402
    FATIGUE_STAGE_FLAGS,
    FatigueValidationError,
    validate_fatigue_payload,
)
from alloylens.durability.registry import (  # noqa: E402
    DURABILITY_REGISTRY_PATH,
    load_creep_engine,
    load_fatigue_engine,
)


class TestPhase5Durability(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.creep_engine = load_creep_engine(DURABILITY_REGISTRY_PATH)
        cls.fatigue_f1 = load_fatigue_engine("F1_process_design", DURABILITY_REGISTRY_PATH)
        cls.fatigue_f2 = load_fatigue_engine("F2_enhanced_inclusions", DURABILITY_REGISTRY_PATH)
        cls.creep_df = pd.read_csv(PROCESSED_DIR / "creep_clean.csv")
        cls.fatigue_df = pd.read_csv(PROCESSED_DIR / "fatigue_clean.csv")

    def test_durability_registry_artifacts_and_reports_exist(self) -> None:
        self.assertTrue(DURABILITY_REGISTRY_PATH.exists())
        reg = json.loads(DURABILITY_REGISTRY_PATH.read_text(encoding="utf-8"))
        self.assertTrue((ROOT_DIR / reg["creep_engine"]["artifact_path"]).exists())
        self.assertTrue((ROOT_DIR / reg["creep_engine"]["applicability_path"]).exists())
        self.assertTrue((ROOT_DIR / reg["fatigue_engine"]["applicability_path"]).exists())
        self.assertTrue((REPORTS_DIR / "phase5_creep_evaluation.json").exists())
        self.assertTrue((REPORTS_DIR / "phase5_creep_cv_results.csv").exists())
        self.assertTrue((REPORTS_DIR / "phase5_fatigue_evaluation.json").exists())
        self.assertTrue((REPORTS_DIR / "phase5_fatigue_cv_results.csv").exists())
        self.assertTrue((FIGURES_DIR / "phase5_creep_evaluation.png").exists())
        self.assertTrue((FIGURES_DIR / "phase5_fatigue_evaluation.png").exists())

    def test_creep_supported_prediction_matches_log_to_hours_interval(self) -> None:
        test_row = self.creep_df[self.creep_df["split"] == "test"].iloc[0]
        payload = {col: (0.0 if pd.isna(test_row[col]) else float(test_row[col])) for col in CREEP_ELEMENTS}
        for col in [
            "rupture_stress_mpa",
            "temperature_k",
            "norm_temp_k",
            "norm_time_h",
            "norm_cooling_code",
            "temper_temp_k",
            "temper_time_h",
            "temper_cooling_code",
            "is_annealed",
            "anneal_temp_k",
            "anneal_time_h",
            "anneal_cooling_code",
        ]:
            payload[col] = None if pd.isna(test_row[col]) else float(test_row[col])

        res = self.creep_engine.predict(payload)
        self.assertEqual(res["status"], "ok")
        self.assertTrue(res["reliable_inference_allowed"])
        pred = res["prediction"]
        ci = pred["calibrated_interval_90"]
        self.assertIsNotNone(ci)
        self.assertLess(ci["lower_hours"], pred["estimated_rupture_hours"])
        self.assertLess(pred["estimated_rupture_hours"], ci["upper_hours"])
        self.assertEqual(pred["unit"], "hours")
        self.assertGreater(len(res["nearest_experimental_tests"]), 0)

    def test_creep_sentinel_and_temperature_conversion(self) -> None:
        base = {el: 0.0 for el in CREEP_ELEMENTS}
        base.update({
            "C": 0.1,
            "Si": 0.3,
            "Mn": 0.5,
            "Cr": 9.0,
            "Mo": 1.0,
            "rupture_stress_mpa": 150.0,
            "temperature_c": 600.0,
            "norm_temp_k": 1323.0,
            "norm_time_h": 1.0,
            "norm_cooling_code": 1,
            "temper_temp_k": 1033.0,
            "temper_time_h": 1.0,
            "temper_cooling_code": 1,
            "is_annealed": 0,
            "anneal_temp_k": 0.0,
            "anneal_time_h": 0.0,
            "anneal_cooling_code": 0,
        })
        norm = validate_and_normalize_creep_payload(base)
        self.assertAlmostEqual(norm["temperature_k"], 873.15, places=2)
        self.assertTrue(pd.isna(norm["anneal_temp_k"]))
        self.assertTrue(pd.isna(norm["anneal_time_h"]))
        self.assertTrue(pd.isna(norm["anneal_cooling_code"]))

        bad = dict(base)
        bad["rupture_stress_mpa"] = -10.0
        with self.assertRaises(CreepValidationError):
            validate_and_normalize_creep_payload(bad)

    def test_creep_ood_blocks_unsupported_steel_and_extreme_loading(self) -> None:
        # Other Cr subfamily (5 wt.% Cr) and austenitic Ni-rich composition must be blocked
        ood_payload = {el: 0.0 for el in CREEP_ELEMENTS}
        ood_payload.update({
            "C": 0.1,
            "Cr": 18.0,
            "Ni": 10.0,
            "rupture_stress_mpa": 200.0,
            "temperature_k": 900.0,
            "norm_temp_k": 1323.0,
            "norm_time_h": 1.0,
            "norm_cooling_code": 1,
            "temper_temp_k": 1033.0,
            "temper_time_h": 1.0,
            "temper_cooling_code": 1,
            "is_annealed": 0,
        })
        res = self.creep_engine.predict(ood_payload)
        self.assertEqual(res["status"], "blocked_unsupported")
        self.assertFalse(res["reliable_inference_allowed"])
        self.assertIsNone(res["prediction"]["calibrated_interval_90"])

    def test_creep_scenario_explorer_generates_curves_and_flags_extrapolation(self) -> None:
        test_row = self.creep_df[self.creep_df["split"] == "test"].iloc[0]
        base = {col: (0.0 if pd.isna(test_row[col]) else float(test_row[col])) for col in CREEP_ELEMENTS}
        for col in [
            "rupture_stress_mpa",
            "temperature_k",
            "norm_temp_k",
            "norm_time_h",
            "norm_cooling_code",
            "temper_temp_k",
            "temper_time_h",
            "temper_cooling_code",
            "is_annealed",
            "anneal_temp_k",
            "anneal_time_h",
            "anneal_cooling_code",
        ]:
            base[col] = None if pd.isna(test_row[col]) else float(test_row[col])

        explorer = CreepScenarioExplorer(self.creep_engine)
        out = explorer.explore(
            base,
            stress_grid_mpa=[80.0, 150.0, 900.0],  # 900 MPa must be flagged unsupported
            temp_grid_k=[823.0, 873.0, 1150.0],   # 1150 K must be flagged unsupported
        )
        self.assertEqual(len(out["stress_life_curve"]), 3)
        self.assertEqual(len(out["temperature_life_curve"]), 3)
        self.assertEqual(out["stress_life_curve"][-1]["applicability_status"], "unsupported")
        self.assertEqual(out["temperature_life_curve"][-1]["applicability_status"], "unsupported")

    def test_fatigue_excludes_serial_no_and_masks_inactive_stages(self) -> None:
        # Ensure Sl. No. is not in any feature selector input
        f1_cols = self.fatigue_f1.model.named_steps["sel"].output_cols_
        f2_cols = self.fatigue_f2.model.named_steps["sel"].output_cols_
        self.assertNotIn("sl_no", f1_cols)
        self.assertNotIn("Sl. No.", f1_cols)
        self.assertNotIn("sl_no", f2_cols)
        self.assertNotIn("dA", f1_cols)
        self.assertIn("dA", f2_cols)

        test_row = self.fatigue_df[self.fatigue_df["split"] == "test"].iloc[0]
        payload = {c: float(test_row[c]) for c in FATIGUE_ELEMENTS}
        for c in FATIGUE_HT_COLS + ["RedRatio", "dA", "dB", "dC"]:
            payload[c] = None if pd.isna(test_row[c]) else float(test_row[c])
        for f in FATIGUE_STAGE_FLAGS:
            payload[f] = int(test_row[f])

        res = self.fatigue_f1.predict(payload)
        self.assertEqual(res["status"], "ok")
        self.assertIn("10^7 cycles", res["prediction"]["unit"])
        self.assertIsNotNone(res["prediction"]["calibrated_interval_90"])

        res_f2 = self.fatigue_f2.predict(payload)
        self.assertEqual(res_f2["status"], "ok")
        self.assertIsNotNone(res_f2["prediction"]["calibrated_interval_90"])

        # Inactive stage masking verification
        no_stage_payload = dict(payload)
        no_stage_payload["has_through_hardening"] = 0
        no_stage_payload["THT"] = 850.0
        norm = validate_fatigue_payload(no_stage_payload)
        self.assertTrue(pd.isna(norm["THT"]))
        self.assertEqual(norm["THt"], 0.0)

        # Invalid negative element rejected
        bad_fat = dict(payload)
        bad_fat["C"] = -0.2
        with self.assertRaises(FatigueValidationError):
            validate_fatigue_payload(bad_fat)


if __name__ == "__main__":
    unittest.main()
