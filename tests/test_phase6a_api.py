"""Phase 6A API integration tests covering parity, guards, OOD, corruption (503), and exports."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from api.main import create_app  # noqa: E402
from api.state import WorkbenchState, load_workbench_state  # noqa: E402


class TestPhase6AApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.state = load_workbench_state()
        cls.app = create_app(initial_state=cls.state)
        cls.client = TestClient(cls.app)

    def _assert_no_nan_inf_bytes(self, text: str) -> None:
        for bad in (": NaN", ": Infinity", ": -Infinity", "NaN,", "Infinity,"):
            self.assertNotIn(bad, text)

    def test_health_openapi_schemas_and_routes(self) -> None:
        root_r = self.client.get("/")
        self.assertEqual(root_r.status_code, 200)
        self.assertEqual(root_r.json()["docs_url"], "/docs")

        r = self.client.get("/api/v1/health")
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertEqual(data["status"], "ok")
        self.assertTrue(data["engines"]["steel"]["available"])
        self.assertTrue(data["engines"]["creep"]["available"])
        self.assertTrue(data["engines"]["fatigue"]["available"])
        # No local Windows filesystem paths leaked
        self.assertNotIn("E:\\", r.text)
        self.assertNotIn("C:\\", r.text)

        oa = self.client.get("/openapi.json")
        self.assertEqual(oa.status_code, 200)
        self.assertIn("/api/v1/steel/predict", oa.json()["paths"])

        for eng in ("steel", "creep", "fatigue"):
            sr = self.client.get(f"/api/v1/schema/{eng}")
            self.assertEqual(sr.status_code, 200)
            self._assert_no_nan_inf_bytes(sr.text)

            pr = self.client.get(f"/api/v1/presets/{eng}")
            self.assertEqual(pr.status_code, 200)
            self.assertGreater(len(pr.json()["presets"]), 0)
            self._assert_no_nan_inf_bytes(pr.text)

        rr = self.client.get("/api/v1/steel/routes")
        self.assertEqual(rr.status_code, 200)
        routes = rr.json()["routes"]
        self.assertEqual(len(routes), 37)
        self.assertTrue(all(rt["cluster_id"] != 11 for rt in routes))

    def test_steel_scalar_parity_ood_and_invalid(self) -> None:
        preset = self.client.get("/api/v1/presets/steel").json()["presets"][0]
        payload = preset["payload"]

        # Exact parity with Python SteelInferenceEngine
        py_res = self.state.steel_engine.predict(dict(payload), explain=True)
        api_res = self.client.post("/api/v1/steel/predict", json={**payload, "explain": True})
        self.assertEqual(api_res.status_code, 200)
        self._assert_no_nan_inf_bytes(api_res.text)
        body = api_res.json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["units"]["ys_mpa"], "MPa")
        for target in ("ys_mpa", "uts_mpa", "ductility_pct"):
            self.assertEqual(body["predictions"][target]["value"], py_res["predictions"][target]["value"])

        # Contradictory Cluster 11 + Cluster 6/0 route flags -> 422
        c11_bad = dict(payload)
        c11_bad["cluster_id"] = 11
        self.assertEqual(self.client.post("/api/v1/steel/predict", json=c11_bad).status_code, 422)

        # Clean Cluster 11 / grade-spec route -> structured blocked_unsupported (200, no interval)
        c11 = {k: payload[k] for k in ["Al", "Cu", "Mn", "N", "Ni", "Ti", "S", "Fe", "Zr", "P", "Si", "V", "Mo", "Co", "C", "Nb", "B", "Cr"]}
        c11.update({
            "cluster_id": 11,
            "quench_medium": "none",
            "cooling_mode": "none",
            "route_carburized": 0,
            "route_mock_or_pseudo_carburized": 0,
            "route_normalized": 0,
            "route_annealed": 0,
            "route_quenched": 0,
            "route_tempered": 0,
            "route_cold_worked": 0,
            "route_hot_rolled": 0,
            "route_grade_spec_only": 1,
        })
        r_c11 = self.client.post("/api/v1/steel/predict", json=c11)
        self.assertEqual(r_c11.status_code, 200)
        self.assertEqual(r_c11.json()["status"], "blocked_unsupported")
        self.assertFalse(r_c11.json()["reliable_inference_allowed"])
        self.assertIsNone(r_c11.json()["predictions"]["ys_mpa"]["calibrated_interval_90"])

        # Invalid composition sum -> 422
        bad = dict(payload)
        bad["Fe"] = 30.0
        r_bad = self.client.post("/api/v1/steel/predict", json=bad)
        self.assertEqual(r_bad.status_code, 422)

        # Literal NaN in JSON body rejected cleanly -> 422
        nan_resp = self.client.post(
            "/api/v1/steel/predict",
            content='{"Fe": NaN, "cluster_id": 6}',
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(nan_resp.status_code, 422)

    def test_creep_parity_units_gaps_and_guards(self) -> None:
        preset = self.client.get("/api/v1/presets/creep").json()["presets"][0]
        payload = preset["payload"]

        py_res = self.state.creep_engine.predict(dict(payload))
        api_res = self.client.post("/api/v1/creep/predict", json=payload)
        self.assertEqual(api_res.status_code, 200)
        self._assert_no_nan_inf_bytes(api_res.text)
        self.assertEqual(
            api_res.json()["prediction"]["estimated_rupture_hours"],
            py_res["prediction"]["estimated_rupture_hours"],
        )

        # Mutually inconsistent K and C temperatures -> 422
        inconsistent = dict(payload)
        inconsistent["temperature_c"] = 500.0  # while temperature_k is != 773.15
        self.assertEqual(self.client.post("/api/v1/creep/predict", json=inconsistent).status_code, 422)

        # Contradictory is_annealed=0 with positive anneal_temp_k -> 422
        bad_ann = dict(payload)
        bad_ann["is_annealed"] = 0
        bad_ann["anneal_temp_k"] = 950.0
        self.assertEqual(self.client.post("/api/v1/creep/predict", json=bad_ann).status_code, 422)

        # Scenario explore leaves unsupported curve points as gaps (estimated_rupture_hours=None)
        exp = self.client.post(
            "/api/v1/creep/explore",
            json={
                "base_state": payload,
                "stress_grid_mpa": [80.0, 150.0, 950.0],
                "temp_grid_c": [550.0, 600.0, 900.0],
            },
        )
        self.assertEqual(exp.status_code, 200)
        self._assert_no_nan_inf_bytes(exp.text)
        scurve = exp.json()["stress_life_curve"]
        self.assertTrue(scurve[-1]["is_gap"])
        self.assertIsNone(scurve[-1]["estimated_rupture_hours"])
        self.assertIsNone(scurve[-1]["calibrated_interval_90"])

    def test_fatigue_guard_f1_f2_compare_and_rejection(self) -> None:
        preset = self.client.get("/api/v1/presets/fatigue").json()["presets"][0]
        payload = preset["payload"]

        # F1 parity
        py_f1 = self.state.fatigue_f1.predict(dict(payload))
        api_f1 = self.client.post("/api/v1/fatigue/predict", json={**payload, "feature_set": "F1_process_design"})
        self.assertEqual(api_f1.status_code, 200)
        self.assertEqual(
            api_f1.json()["prediction"]["fatigue_strength_mpa"],
            py_f1["prediction"]["fatigue_strength_mpa"],
        )

        # F2 missing inclusion inputs -> 422
        no_inc = dict(payload)
        no_inc["dA"] = None
        no_inc["feature_set"] = "F2_enhanced_inclusions"
        self.assertEqual(self.client.post("/api/v1/fatigue/predict", json=no_inc).status_code, 422)

        # Contradictory inactive stage parameter (has_carburizing=0 but CT=930) -> 422
        bad_stage = dict(payload)
        bad_stage["has_carburizing"] = 0
        bad_stage["CT"] = 930.0
        self.assertEqual(self.client.post("/api/v1/fatigue/predict", json=bad_stage).status_code, 422)

        # Unobserved stage flag combination -> structured blocked_unsupported
        unobs = dict(payload)
        unobs["has_through_hardening"] = 1
        unobs["has_carburizing"] = 1
        unobs["has_diffusion"] = 0
        unobs["has_tempering"] = 0
        unobs["CT"] = 930.0
        unobs["Ct"] = 120.0
        unobs["QmT"] = 100.0
        unobs["TT"] = None
        unobs["Tt"] = 0.0
        unobs["TCr"] = 0.0
        r_unobs = self.client.post("/api/v1/fatigue/predict", json=unobs)
        self.assertEqual(r_unobs.status_code, 200)
        self.assertEqual(r_unobs.json()["status"], "blocked_unsupported")
        self.assertFalse(r_unobs.json()["reliable_inference_allowed"])
        self.assertIsNone(r_unobs.json()["prediction"]["calibrated_interval_90"])

        # Client-side bypass option require_exact_template must not exist / must fail 422
        bypass_attempt = dict(payload)
        bypass_attempt["require_exact_template"] = False
        self.assertEqual(self.client.post("/api/v1/fatigue/predict", json=bypass_attempt).status_code, 422)

        # Off-template in-range interpolated HT parameters must be blocked consistently
        off_tpl = dict(payload)
        off_tpl["TT"] = 412.5
        off_tpl["THT"] = 842.5
        off_tpl["RedRatio"] = 18.7
        off_tpl["THQCr"] = 3.5
        r_off = self.client.post("/api/v1/fatigue/predict", json=off_tpl)
        self.assertEqual(r_off.status_code, 200)
        self.assertEqual(r_off.json()["status"], "blocked_unsupported")
        self.assertFalse(r_off.json()["reliable_inference_allowed"])
        self.assertIsNone(r_off.json()["prediction"]["calibrated_interval_90"])

        # Fatigue recipe comparison flags carburized recipe with limited_evidence=True
        comp_payload = {k: payload[k] for k in ["C", "Si", "Mn", "P", "S", "Ni", "Cr", "Cu", "Mo"]}
        cmp_res = self.client.post(
            "/api/v1/fatigue/compare",
            json={"composition_wt_pct": comp_payload, "feature_set": "F1_process_design"},
        )
        self.assertEqual(cmp_res.status_code, 200)
        comps = {c["recipe_id"]: c for c in cmp_res.json()["comparisons"]}
        self.assertIn("FAT_R01", comps)
        self.assertTrue(comps["FAT_R01"]["limited_evidence"])
        self.assertTrue(comps["FAT_R02"]["reliable_inference_allowed"])

        # Out-of-template RedRatio on /fatigue/compare is also consistently blocked across all recipes
        cmp_ood = self.client.post(
            "/api/v1/fatigue/compare",
            json={"composition_wt_pct": comp_payload, "RedRatio": 99999.0, "feature_set": "F1_process_design"},
        )
        self.assertEqual(cmp_ood.status_code, 200)
        for c in cmp_ood.json()["comparisons"]:
            self.assertFalse(c["reliable_inference_allowed"])
            self.assertEqual(c["status"], "blocked_unsupported")
            self.assertIsNone(c["calibrated_interval_90"])

    def test_design_budget_cap_cluster11_and_process_explore(self) -> None:
        # Budget above server cap (500) -> 422
        r_cap = self.client.post("/api/v1/steel/design", json={"ys_min": 400.0, "budget": 9999})
        self.assertEqual(r_cap.status_code, 422)

        # Cluster 11 only -> 422
        r_c11 = self.client.post("/api/v1/steel/design", json={"ys_min": 400.0, "allowed_clusters": [11]})
        self.assertEqual(r_c11.status_code, 422)

        # Valid bounded design query + deterministic seed + Q5 honest zero-match
        r_ok = self.client.post("/api/v1/steel/design", json={"ys_min": 350.0, "uts_min": 500.0, "ductility_min": 10.0, "budget": 60, "seed": 42})
        self.assertEqual(r_ok.status_code, 200)
        body_ok = r_ok.json()
        self.assertEqual(body_ok["status"], "interval_matches_found")
        sm = body_ok["search_summary"]
        self.assertEqual(sm["nominal_feasible_count"], sm["interval_feasible_count"] + sm["nominal_only_feasible_count"])

        r_ok2 = self.client.post("/api/v1/steel/design", json={"ys_min": 350.0, "uts_min": 500.0, "ductility_min": 10.0, "budget": 60, "seed": 42})
        self.assertEqual(r_ok2.status_code, 200)
        self.assertEqual(
            [c["composition_wt_pct"] for c in r_ok.json()["recommendations"][:3]],
            [c["composition_wt_pct"] for c in r_ok2.json()["recommendations"][:3]],
        )

        r_zero = self.client.post("/api/v1/steel/design", json={"uts_min": 1600.0, "ductility_min": 35.0, "budget": 60, "seed": 42})
        self.assertEqual(r_zero.status_code, 200)
        self.assertEqual(r_zero.json()["status"], "no_feasible_candidates")
        self.assertEqual(r_zero.json()["search_summary"]["interval_feasible_count"], 0)

        # Process explore on preset chemistry
        preset = self.client.get("/api/v1/presets/steel").json()["presets"][0]["payload"]
        comp = {k: preset[k] for k in ["Al", "Cu", "Mn", "N", "Ni", "Ti", "S", "Fe", "Zr", "P", "Si", "V", "Mo", "Co", "C", "Nb", "B", "Cr"]}
        pe = self.client.post("/api/v1/steel/process-explore", json={"composition_wt_pct": comp})
        self.assertEqual(pe.status_code, 200)
        self.assertIn("tradeoff_summary", pe.json())

    def test_datasets_quarantine_evidence_and_export(self) -> None:
        inv = self.client.get("/api/v1/datasets")
        self.assertEqual(inv.status_code, 200)
        ds_map = {d["dataset_id"]: d for d in inv.json()["datasets"]}
        self.assertTrue(ds_map["alloys_csv"]["quarantined"])

        # Quarantined dataset blocked (403)
        self.assertEqual(self.client.get("/api/v1/datasets/alloys_csv/summary").status_code, 403)

        # Primary dataset summary bounded
        sum_r = self.client.get("/api/v1/datasets/birbilis_steel_2025/summary?split=train&limit=5")
        self.assertEqual(sum_r.status_code, 200)
        self.assertEqual(len(sum_r.json()["reference_sample"]), 5)

        # Evidence + figures + traversal block
        self.assertEqual(self.client.get("/api/v1/evidence/phase5_creep").status_code, 200)
        self.assertEqual(self.client.get("/api/v1/evidence/figures/phase5_creep_evaluation.png").status_code, 200)
        self.assertIn(self.client.get("/api/v1/evidence/figures/..%2F..%2Fpyproject.toml").status_code, (400, 404))
        self.assertEqual(self.client.get("/api/v1/evidence/figures/bad_secret.txt").status_code, 400)

        # Exports (JSON, CSV, HTML)
        sample_item = {
            "label": "Test Case",
            "engine": "primary_steel_engine",
            "model_version": "1.0.0-phase3",
            "status": "ok",
            "provenance": "model_estimate",
            "inputs": {"Fe": 98.0},
            "units": {"ys_mpa": "MPa"},
            "outputs": {"ys_mpa": 500.0},
            "assumptions": ["Research screening only"],
            "disclaimer": "Not certified",
        }
        for fmt, ctype in [("json", "application/json"), ("csv", "text/csv"), ("html", "text/html")]:
            er = self.client.post("/api/v1/export", json={"format": fmt, "items": [sample_item]})
            self.assertEqual(er.status_code, 200)
            self.assertIn(ctype, er.headers["content-type"])

    def test_corrupted_artifact_and_absent_engine_return_503_safely(self) -> None:
        # 1. Corrupt primary registry SHA-256 -> primary 503 while creep/fatigue still work
        with tempfile.TemporaryDirectory() as tmp:
            reg = json.loads((ROOT / "artifacts" / "registry.json").read_text(encoding="utf-8"))
            reg["models"]["ys_mpa"]["artifact_sha256"] = "0" * 64
            bad_reg = Path(tmp) / "bad_registry.json"
            bad_reg.write_text(json.dumps(reg), encoding="utf-8")

            degraded_state = load_workbench_state(primary_registry_path=bad_reg)
            degraded_app = create_app(initial_state=degraded_state)
            c = TestClient(degraded_app)

            h = c.get("/api/v1/health")
            self.assertEqual(h.status_code, 200)
            self.assertEqual(h.json()["status"], "degraded")
            self.assertFalse(h.json()["engines"]["steel"]["available"])
            self.assertTrue(h.json()["engines"]["creep"]["available"])
            self.assertNotIn("C:\\", h.text)
            self.assertNotIn("E:\\", h.text)

            preset = self.client.get("/api/v1/presets/steel").json()["presets"][0]["payload"]
            self.assertEqual(c.post("/api/v1/steel/predict", json=preset).status_code, 503)

        # 2. Missing fatigue guard / broken durability registry -> 503
        absent_state = WorkbenchState()
        absent_app = create_app(initial_state=absent_state)
        c2 = TestClient(absent_app)
        self.assertEqual(c2.get("/api/v1/health").json()["status"], "degraded")
        self.assertEqual(c2.get("/api/v1/schema/creep").status_code, 503)
        self.assertEqual(c2.get("/api/v1/schema/fatigue").status_code, 503)


if __name__ == "__main__":
    unittest.main()
