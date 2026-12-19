"""Phase 3 tests: registry integrity, conformal calibration, OOD, XAI, and physical checks."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alloylens.config import BIRBILIS_ELEMENTS, PROCESSED_DIR, REPORTS_DIR, ROOT_DIR  # noqa: E402
from alloylens.inference.applicability import InputValidationError  # noqa: E402
from alloylens.inference.engine import SteelInferenceEngine, dataframe_row_to_payload  # noqa: E402

REGISTRY_PATH = ROOT_DIR / "artifacts" / "registry.json"


class TestPhase3Inference(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = SteelInferenceEngine.from_registry(REGISTRY_PATH)
        df = pd.read_csv(PROCESSED_DIR / "steel_primary_clean.csv")
        cls.test_df = df[df["split"] == "test"].reset_index(drop=True)

    def test_registry_and_schema_match(self) -> None:
        schema = self.engine.get_schema()
        self.assertEqual(schema["elements_wt_pct"], BIRBILIS_ELEMENTS)
        self.assertTrue(schema["cluster_options"]["11"]["blocked"])
        self.assertFalse(schema["cluster_options"]["6"]["blocked"])

    def test_supported_steel_prediction_intervals_and_xai_additivity(self) -> None:
        row = self.test_df[self.test_df["cluster_id"] == 6].iloc[0]
        out = self.engine.predict(dataframe_row_to_payload(row), explain=True)
        self.assertEqual(out["status"], "ok")
        self.assertTrue(out["reliable_inference_allowed"])
        self.assertIn(out["applicability"]["status"], {"supported", "low_support"})
        self.assertEqual(len(out["nearest_experimental_references"]), 3)

        for tgt in ("ys_mpa", "uts_mpa", "ductility_pct"):
            p = out["predictions"][tgt]
            self.assertIsNotNone(p["calibrated_interval_90"])
            self.assertLess(p["calibrated_interval_90"]["lower"], p["value"])
            self.assertGreater(p["calibrated_interval_90"]["upper"], p["value"])
            self.assertLess(p["local_explanation"]["additivity_residual"], 1e-2)
            self.assertIn("chemistry", p["local_explanation"]["category_net_contributions"])
            self.assertIn("processing", p["local_explanation"]["category_net_contributions"])

    def test_cluster11_blocked_and_raw_ys_gt_uts_unclipped(self) -> None:
        row = self.test_df[self.test_df["cluster_id"] == 11].iloc[0]
        out = self.engine.predict(dataframe_row_to_payload(row), explain=False)
        self.assertEqual(out["status"], "blocked_unsupported")
        self.assertFalse(out["reliable_inference_allowed"])
        self.assertEqual(out["applicability"]["status"], "unsupported")
        self.assertFalse(out["physical_validity"]["is_physically_consistent"])
        # Raw predictions preserved unclipped (YS > UTS)
        self.assertGreater(out["predictions"]["ys_mpa"]["value"], out["predictions"]["uts_mpa"]["value"])
        # Calibrated intervals suppressed for blocked cluster
        self.assertIsNone(out["predictions"]["ys_mpa"]["calibrated_interval_90"])

    def test_non_steel_ood_rejected_as_unsupported(self) -> None:
        row = self.test_df[self.test_df["cluster_id"] == 1].iloc[0]
        payload = dataframe_row_to_payload(row)
        for el in BIRBILIS_ELEMENTS:
            payload[el] = 0.0
        payload["Fe"] = 5.0
        payload["Cu"] = 95.0
        out = self.engine.predict(payload, explain=False)
        self.assertEqual(out["applicability"]["status"], "unsupported")
        self.assertFalse(out["reliable_inference_allowed"])
        self.assertIsNone(out["predictions"]["uts_mpa"]["calibrated_interval_90"])

    def test_invalid_and_contradictory_inputs_rejected(self) -> None:
        base = dataframe_row_to_payload(self.test_df[self.test_df["cluster_id"] == 6].iloc[0])

        # Negative element
        bad1 = dict(base)
        bad1["C"] = -0.1
        with self.assertRaises(InputValidationError):
            self.engine.predict(bad1)

        # Invalid mass balance
        bad2 = dict(base)
        bad2["Fe"] = 10.0
        with self.assertRaises(InputValidationError):
            self.engine.predict(bad2)

        # Unknown cluster
        bad3 = dict(base)
        bad3["cluster_id"] = 99
        with self.assertRaises(InputValidationError):
            self.engine.predict(bad3)

        # Contradictory processing: Cluster 6 Oil Q&T with water quench
        bad4 = dict(base)
        bad4["quench_medium"] = "water"
        with self.assertRaises(InputValidationError):
            self.engine.predict(bad4)

        # Contradictory processing: route_quenched=1 with quench_medium='none'
        bad5 = dict(base)
        bad5["cluster_id"] = 0
        bad5["quench_medium"] = "none"
        with self.assertRaises(InputValidationError):
            self.engine.predict(bad5)

    def test_phase3_evaluation_and_offline_equivalence(self) -> None:
        ev = json.loads((REPORTS_DIR / "phase3_evaluation.json").read_text(encoding="utf-8"))
        for tgt, diff in ev["offline_vs_engine_max_abs_diff"].items():
            self.assertLess(diff, 1e-2, f"Offline diff too high for {tgt}")
        for pname in ev["generated_plots"]:
            self.assertTrue((REPORTS_DIR / "figures" / pname).exists())


if __name__ == "__main__":
    unittest.main()
