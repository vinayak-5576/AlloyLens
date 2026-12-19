"""Process Explorer: compare coherent observed processing routes at fixed chemistry."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from alloylens.config import BIRBILIS_ELEMENTS
from alloylens.design.pareto import compute_pareto_ranks
from alloylens.design.routes import get_observed_training_routes
from alloylens.features.descriptors import ROUTE_BINARY_COLS
from alloylens.inference.applicability import InputValidationError
from alloylens.inference.engine import SteelInferenceEngine

PROCESS_ASSOCIATION_DISCLAIMER = (
    "Processing comparisons reflect statistical model-based associations across observed "
    "training routes, not experimentally established causal heat-treatment effects. "
    "Cluster 11 is excluded due to insufficient group coverage."
)


class ProcessExplorer:
    """Evaluate coherent training processing routes for a fixed alloy composition."""

    def __init__(
        self,
        engine: SteelInferenceEngine,
        train_df: pd.DataFrame,
        routes: list[dict[str, Any]] | None = None,
    ) -> None:
        self.engine = engine
        self.routes = routes if routes is not None else get_observed_training_routes(train_df, min_count=5)

    def explore(
        self,
        composition_wt_pct: dict[str, float],
        include_low_support: bool = True,
        objectives: tuple[str, ...] = ("uts_mpa", "ductility_pct"),
    ) -> dict[str, Any]:
        """Predict YS, UTS, and ductility across all coherent observed training routes."""
        t0 = time.perf_counter()

        # Validate fixed chemistry upfront
        chem: dict[str, float] = {}
        for el in BIRBILIS_ELEMENTS:
            if el not in composition_wt_pct or composition_wt_pct[el] is None:
                raise InputValidationError(f"Missing element '{el}' (wt.%).")
            v = float(composition_wt_pct[el])
            if not np.isfinite(v) or v < 0.0 or v > 100.0:
                raise InputValidationError(f"Element '{el}'={v} outside [0, 100] wt.%.")
            chem[el] = v

        comp_sum = sum(chem.values())
        if comp_sum < 98.5 or comp_sum > 101.5:
            raise InputValidationError(
                f"Composition sum={comp_sum:.2f} wt.% outside supported [98.5, 101.5] wt.%."
            )
        if chem["Fe"] < 50.0:
            raise InputValidationError(
                f"Fe={chem['Fe']:.2f} wt.% < 50.0 wt.% (outside conventional Fe-based steel domain)."
            )

        payloads = []
        for rt in self.routes:
            p: dict[str, Any] = dict(chem)
            p["cluster_id"] = int(rt["cluster_id"])
            p["quench_medium"] = str(rt["quench_medium"])
            p["cooling_mode"] = str(rt["cooling_mode"])
            for col in ROUTE_BINARY_COLS:
                p[col] = int(rt[col])
            payloads.append(p)

        batch_res = self.engine.predict_batch(payloads, top_k_refs=1, explain=False)

        supported_routes: list[dict[str, Any]] = []
        low_support_routes: list[dict[str, Any]] = []
        unsupported_or_invalid_routes: list[dict[str, Any]] = []

        for rt, res in zip(self.routes, batch_res):
            app = res["applicability"]
            phys = res["physical_validity"]
            preds = res["predictions"]

            entry = {
                "route_id": rt["route_id"],
                "cluster_id": rt["cluster_id"],
                "cluster_display_name": rt["cluster_display_name"],
                "route_summary": rt["route_summary"],
                "train_route_count": rt["train_count"],
                "applicability_status": app["status"],
                "reliable_inference_allowed": res["reliable_inference_allowed"],
                "same_cluster_linf_wt_pct": app["same_cluster_linf_wt_pct"],
                "applicability_reasons": app["reasons"],
                "is_physically_consistent": phys["is_physically_consistent"],
                "physical_warnings": phys["warnings"],
                "ys_mpa": preds["ys_mpa"]["value"],
                "uts_mpa": preds["uts_mpa"]["value"],
                "ductility_pct": preds["ductility_pct"]["value"],
                "intervals_90": {
                    t: preds[t]["calibrated_interval_90"] for t in ("ys_mpa", "uts_mpa", "ductility_pct")
                },
                "is_pareto_optimal": False,
                "pareto_rank": None,
            }

            if not res["reliable_inference_allowed"] or app["status"] == "unsupported" or not phys["is_physically_consistent"]:
                unsupported_or_invalid_routes.append(entry)
            elif app["status"] == "supported":
                supported_routes.append(entry)
            else:
                low_support_routes.append(entry)

        # Pareto ranking strictly among supported, physically valid routes
        if supported_routes:
            ranks = compute_pareto_ranks(supported_routes, objective_keys=objectives)
            for e, rk in zip(supported_routes, ranks):
                e["pareto_rank"] = rk
                e["is_pareto_optimal"] = rk == 1
            supported_routes.sort(key=lambda e: (e["pareto_rank"], -e["uts_mpa"]))

        pareto_routes = [e for e in supported_routes if e["is_pareto_optimal"]]

        # Trade-off quantification across supported routes (fallback to supported+low_support only if 0 supported)
        analysis_pool = supported_routes if supported_routes else (low_support_routes if include_low_support else [])
        tradeoff_summary: dict[str, Any] = {
            "n_supported_routes": len(supported_routes),
            "n_low_support_routes": len(low_support_routes),
            "n_unsupported_or_invalid_routes": len(unsupported_or_invalid_routes),
            "n_pareto_optimal_supported": len(pareto_routes),
        }
        if analysis_pool:
            ys_vals = [e["ys_mpa"] for e in analysis_pool]
            uts_vals = [e["uts_mpa"] for e in analysis_pool]
            duc_vals = [e["ductility_pct"] for e in analysis_pool]
            max_uts_e = max(analysis_pool, key=lambda e: e["uts_mpa"])
            max_duc_e = max(analysis_pool, key=lambda e: e["ductility_pct"])
            tradeoff_summary.update(
                {
                    "ys_span_mpa": round(max(ys_vals) - min(ys_vals), 2),
                    "uts_span_mpa": round(max(uts_vals) - min(uts_vals), 2),
                    "ductility_span_pct": round(max(duc_vals) - min(duc_vals), 2),
                    "highest_strength_route": {
                        "route_id": max_uts_e["route_id"],
                        "route_summary": max_uts_e["route_summary"],
                        "uts_mpa": max_uts_e["uts_mpa"],
                        "ductility_pct": max_uts_e["ductility_pct"],
                    },
                    "highest_ductility_route": {
                        "route_id": max_duc_e["route_id"],
                        "route_summary": max_duc_e["route_summary"],
                        "uts_mpa": max_duc_e["uts_mpa"],
                        "ductility_pct": max_duc_e["ductility_pct"],
                    },
                }
            )
            if len(analysis_pool) >= 3 and np.std(uts_vals) > 0 and np.std(duc_vals) > 0:
                tradeoff_summary["uts_ductility_pearson_r"] = round(
                    float(np.corrcoef(uts_vals, duc_vals)[0, 1]), 3
                )

        return {
            "composition_wt_pct": chem,
            "routes_evaluated": len(self.routes),
            "runtime_seconds": round(time.perf_counter() - t0, 4),
            "tradeoff_summary": tradeoff_summary,
            "pareto_optimal_routes": pareto_routes,
            "supported_routes": supported_routes,
            "low_support_routes": low_support_routes if include_low_support else [],
            "unsupported_or_invalid_routes": unsupported_or_invalid_routes,
            "disclaimer": PROCESS_ASSOCIATION_DISCLAIMER,
        }
