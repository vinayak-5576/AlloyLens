"""Shared trustworthy inference engine for the Primary Steel Engine."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from alloylens.config import BIRBILIS_CLUSTER_DISPLAY_NAMES, BIRBILIS_ELEMENTS
from alloylens.features.descriptors import ROUTE_BINARY_COLS
from alloylens.inference.applicability import (
    ApplicabilityDomain,
    InputValidationError,
    validate_and_normalize_payload,
)
from alloylens.inference.explain import explain_local_prediction
from alloylens.inference.registry import DEFAULT_REGISTRY_PATH, load_registry_bundle

SCREENING_DISCLAIMER = (
    "Research screening estimate only. Not a structural certification, design allowable, "
    "or substitute for experimental mechanical testing."
)


class SteelInferenceEngine:
    """Validated, calibrated, and OOD-aware inference engine backed by registry.json."""

    def __init__(
        self,
        registry: dict[str, Any],
        models: dict[str, Any],
        applicability: ApplicabilityDomain,
    ) -> None:
        self.registry = registry
        self.models = models
        self.applicability = applicability

    @classmethod
    def from_registry(cls, registry_path: Path = DEFAULT_REGISTRY_PATH) -> "SteelInferenceEngine":
        bundle = load_registry_bundle(registry_path=registry_path)
        return cls(
            registry=bundle["registry"],
            models=bundle["models"],
            applicability=bundle["applicability"],
        )

    def get_schema(self) -> dict[str, Any]:
        """Return exact input schema, units, categories, and train bounds from registry."""
        return {
            "engine_id": self.registry["engine_id"],
            "engine_version": self.registry["registry_version"],
            "elements_wt_pct": BIRBILIS_ELEMENTS,
            "element_bounds_train": self.applicability.state["element_bounds"],
            "cluster_options": {
                str(k): {
                    "display_name": v,
                    "blocked": k in self.applicability.state["thresholds"]["blocked_clusters"],
                }
                for k, v in BIRBILIS_CLUSTER_DISPLAY_NAMES.items()
            },
            "route_flags_binary": ROUTE_BINARY_COLS,
            "quench_media": ["none", "oil", "water", "brine", "air", "unspecified_quench"],
            "cooling_modes": [
                "none", "oil", "water", "brine", "air", "box", "furnace", "unspecified", "unspecified_quench"
            ],
        }

    def _format_single_result(
        self,
        raw_preds: dict[str, float],
        app: dict[str, Any],
        row_df: pd.DataFrame,
        explain: bool,
    ) -> dict[str, Any]:
        ys_p = raw_preds["ys_mpa"]
        uts_p = raw_preds["uts_mpa"]
        duc_p = raw_preds["ductility_pct"]

        phys_warnings: list[str] = []
        if ys_p <= 0:
            phys_warnings.append(f"Non-physical yield strength prediction: ys_mpa={ys_p:.2f} <= 0 MPa.")
        if uts_p <= 0:
            phys_warnings.append(f"Non-physical UTS prediction: uts_mpa={uts_p:.2f} <= 0 MPa.")
        if duc_p < 0:
            phys_warnings.append(f"Non-physical negative ductility prediction: ductility_pct={duc_p:.2f}% < 0.")
        if ys_p > uts_p:
            phys_warnings.append(
                f"Physical consistency violation: predicted YS ({ys_p:.2f} MPa) > predicted UTS ({uts_p:.2f} MPa). "
                "Raw predictions preserved without clipping."
            )

        is_phys_consistent = len(phys_warnings) == 0
        reliable = bool(app["reliable_inference_allowed"])
        cal_cfg = self.registry["calibration"]
        predictions_out: dict[str, Any] = {}
        for target, raw_val in raw_preds.items():
            m_entry = self.registry["models"][target]
            q_gw = float(cal_cfg["targets"][target]["selected_half_width"])
            if reliable:
                interval = {
                    "nominal_coverage": cal_cfg["nominal_coverage"],
                    "method": cal_cfg["selected_method"],
                    "half_width": round(q_gw, 2),
                    "lower": round(raw_val - q_gw, 2),
                    "upper": round(raw_val + q_gw, 2),
                    "note": (
                        "Group-weighted 90% split-conformal interval calibrated on Clusters 0-10; "
                        "nominal coverage is NOT guaranteed under chemistry/processing distribution shift."
                        + (" Lower bound extends below 0; raw interval preserved." if raw_val - q_gw < 0 else "")
                    ),
                }
            else:
                interval = None

            explanations = (
                explain_local_prediction(self.models[target], row_df, top_k=8)
                if explain
                else None
            )

            predictions_out[target] = {
                "value": round(raw_val, 3),
                "unit": m_entry["unit"],
                "calibrated_interval_90": interval,
                "interval_unavailable_reason": (
                    None
                    if reliable
                    else "Calibrated interval suppressed because query is unsupported or in blocked Cluster 11."
                ),
                "local_explanation": explanations,
                "model_id": m_entry["model_id"],
                "model_version": m_entry["model_version"],
            }

        return {
            "status": "blocked_unsupported" if not reliable else "ok",
            "reliable_inference_allowed": reliable,
            "applicability": app,
            "physical_validity": {
                "is_physically_consistent": is_phys_consistent,
                "warnings": phys_warnings,
            },
            "predictions": predictions_out,
            "nearest_experimental_references": app["nearest_train_references"],
            "provenance": {
                "engine_id": self.registry["engine_id"],
                "registry_version": self.registry["registry_version"],
                "dataset_id": self.registry["dataset_id"],
                "dataset_clean_sha256": self.registry["dataset_clean_sha256"],
                "split_manifest_sha256": self.registry["split_manifest_sha256"],
                "calibration_rows": cal_cfg["calibration_rows"],
                "calibration_groups": cal_cfg["calibration_groups"],
            },
            "disclaimer": SCREENING_DISCLAIMER,
        }

    def _norms_to_df(self, norms: list[dict[str, Any]]) -> pd.DataFrame:
        rows = []
        for norm in norms:
            row_dict = {el: norm[el] for el in BIRBILIS_ELEMENTS}
            row_dict["cluster_id"] = norm["cluster_id"]
            row_dict["quench_medium"] = norm["quench_medium"]
            row_dict["cooling_mode"] = norm["cooling_mode"]
            for col in ROUTE_BINARY_COLS:
                row_dict[col] = norm[col]
            rows.append(row_dict)
        return pd.DataFrame(rows)

    def predict(self, payload: dict[str, Any], explain: bool = True) -> dict[str, Any]:
        """Run end-to-end validated, calibrated, and explained prediction."""
        norm = validate_and_normalize_payload(payload)
        app = self.applicability.assess(norm, top_k=3)
        row_df = self._norms_to_df([norm])
        raw_preds = {target: float(pipe.predict(row_df)[0]) for target, pipe in self.models.items()}
        return self._format_single_result(raw_preds, app, row_df, explain=explain)

    def predict_batch(
        self,
        payloads: list[dict[str, Any]],
        top_k_refs: int = 1,
        explain: bool = False,
    ) -> list[dict[str, Any]]:
        """Validated batch inference preserving all single-row validation and OOD rules."""
        if not payloads:
            return []
        norms = [validate_and_normalize_payload(p) for p in payloads]
        apps = self.applicability.assess_batch(norms, top_k=top_k_refs)
        batch_df = self._norms_to_df(norms)

        pred_vectors = {
            target: pipe.predict(batch_df) for target, pipe in self.models.items()
        }
        results = []
        for i in range(len(norms)):
            raw_preds = {t: float(pred_vectors[t][i]) for t in self.models}
            row_df = batch_df.iloc[i : i + 1] if explain else batch_df.iloc[0:0]
            results.append(self._format_single_result(raw_preds, apps[i], row_df, explain=explain))
        return results


def dataframe_row_to_payload(row: pd.Series) -> dict[str, Any]:
    """Convert a cleaned steel_primary_clean.csv row into a strict inference payload."""
    payload: dict[str, Any] = {el: float(row[el]) for el in BIRBILIS_ELEMENTS}
    payload["cluster_id"] = int(row["cluster_id"])
    payload["quench_medium"] = str(row["quench_medium"])
    payload["cooling_mode"] = str(row["cooling_mode"])
    for col in ROUTE_BINARY_COLS:
        payload[col] = int(row[col])
    return payload
