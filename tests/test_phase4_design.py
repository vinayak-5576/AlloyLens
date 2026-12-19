"""Phase 4 tests: Inverse Alloy Design, Process Explorer, Pareto, constraints, and determinism."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alloylens.config import BIRBILIS_ELEMENTS, PROCESSED_DIR, REPORTS_DIR, ROOT_DIR  # noqa: E402
from alloylens.design.inverse_design import InverseAlloyDesigner, InverseDesignError  # noqa: E402
from alloylens.design.pareto import compute_pareto_ranks  # noqa: E402
from alloylens.design.process_explorer import ProcessExplorer  # noqa: E402
from alloylens.design.routes import get_observed_training_routes  # noqa: E402
from alloylens.inference.applicability import InputValidationError  # noqa: E402
from alloylens.inference.engine import SteelInferenceEngine  # noqa: E402

REGISTRY_PATH = ROOT_DIR / "artifacts" / "registry.json"


class TestPhase4DesignAndProcess(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        df = pd.read_csv(PROCESSED_DIR / "steel_primary_clean.csv")
        cls.train_df = df[df["split"] == "train"].copy().reset_index(drop=True)
        cls.test_df = df[df["split"] == "test"].copy().reset_index(drop=True)
        cls.engine = SteelInferenceEngine.from_registry(REGISTRY_PATH)
        cls.routes = get_observed_training_routes(cls.train_df, min_count=5)
        cls.designer = InverseAlloyDesigner(cls.engine, cls.train_df, cls.routes)
        cls.explorer = ProcessExplorer(cls.engine, cls.train_df, cls.routes)

    def test_pareto_correctness(self) -> None:
        pts = [
            {"uts_mpa": 1000.0, "ductility_pct": 10.0},
            {"uts_mpa": 800.0, "ductility_pct": 20.0},
            {"uts_mpa": 800.0, "ductility_pct": 15.0},  # dominated by #2
            {"uts_mpa": 700.0, "ductility_pct": 10.0},  # dominated by #1 and #2
        ]
        ranks = compute_pareto_ranks(pts, ("uts_mpa", "ductility_pct"))
        self.assertEqual(ranks, [1, 1, 2, 3])

    def test_impossible_and_invalid_design_constraints_rejected(self) -> None:
        # ys_min > ys_max
        with self.assertRaises(InverseDesignError):
            self.designer.search({"ys_min": 800.0, "ys_max": 600.0})

        # ys_min > uts_max
        with self.assertRaises(InverseDesignError):
            self.designer.search({"ys_min": 900.0, "uts_max": 850.0})

        # Cluster 11 explicitly blocked
        with self.assertRaises(InverseDesignError):
            self.designer.search({"uts_min": 600.0, "allowed_clusters": [11]})

        # Impossible Fe mass balance from element bounds
        with self.assertRaises(InverseDesignError):
            self.designer.search(
                {"uts_min": 600.0, "locked_elements": {"Cr": 30.0, "Ni": 25.0}}
            )

    def test_locked_elements_mass_balance_and_determinism(self) -> None:
        req = {
            "ys_min": 550.0,
            "uts_min": 750.0,
            "ductility_min": 14.0,
            "locked_elements": {"C": 0.40, "Cr": 1.00},
            "budget": 100,
            "top_k": 5,
            "seed": 42,
        }
        r1 = self.designer.search(req)
        r2 = self.designer.search(req)
        self.assertEqual(r1["search_summary"], r2["search_summary"])
        self.assertGreater(len(r1["recommendations"]), 0)
        for rec in r1["recommendations"]:
            comp = rec["composition_wt_pct"]
            self.assertAlmostEqual(comp["C"], 0.40, places=4)
            self.assertAlmostEqual(comp["Cr"], 1.00, places=4)
            self.assertAlmostEqual(sum(comp.values()), 100.0, places=2)
            self.assertGreaterEqual(comp["Fe"], 50.0)
            self.assertNotEqual(rec["cluster_id"], 11)
            self.assertEqual(rec["applicability_status"], "supported")
            self.assertGreaterEqual(rec["uts_mpa"], rec["ys_mpa"])
            self.assertIn("local_explanations", rec)

    def test_zero_match_impossible_targets_honest_abstention(self) -> None:
        res = self.designer.search({"uts_min": 1600.0, "ductility_min": 35.0, "budget": 80, "seed": 42})
        self.assertEqual(res["status"], "no_feasible_candidates")
        self.assertEqual(res["search_summary"]["interval_feasible_count"], 0)
        self.assertEqual(res["search_summary"]["nominal_feasible_count"], 0)
        self.assertEqual(len(res["recommendations"]), 0)
        self.assertGreater(len(res["near_misses"]), 0)

    def test_process_explorer_routes_no_cluster11_and_validation(self) -> None:
        row = self.test_df[self.test_df["record_id"] == "STEEL_0095"].iloc[0]
        chem = {el: float(row[el]) for el in BIRBILIS_ELEMENTS}
        out = self.explorer.explore(chem)
        self.assertEqual(out["routes_evaluated"], len(self.routes))
        self.assertGreater(len(out["supported_routes"]), 0)
        self.assertGreater(len(out["pareto_optimal_routes"]), 0)
        for r in out["supported_routes"]:
            self.assertNotEqual(r["cluster_id"], 11)
            self.assertEqual(r["applicability_status"], "supported")
            self.assertTrue(r["is_physically_consistent"])

        # Invalid composition rejected
        bad_chem = dict(chem)
        bad_chem["Fe"] = 10.0
        with self.assertRaises(InputValidationError):
            self.explorer.explore(bad_chem)

    def test_phase4_benchmark_artifacts_exist(self) -> None:
        bm = json.loads((REPORTS_DIR / "phase4_benchmark.json").read_text(encoding="utf-8"))
        self.assertEqual(len(bm["retrospective_heldout_benchmark"]["queries"]), 6)
        q0 = bm["retrospective_heldout_benchmark"]["queries"][0]
        self.assertGreater(q0["interval_screened_ranking"]["candidate_count"], 0)
        for pname in bm["generated_plots"]:
            self.assertTrue((REPORTS_DIR / "figures" / pname).exists())


if __name__ == "__main__":
    unittest.main()
