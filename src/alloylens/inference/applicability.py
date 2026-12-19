"""Input validation, processing-consistency checks, and train-calibrated OOD detection."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from alloylens.config import BIRBILIS_CLUSTER_DISPLAY_NAMES, BIRBILIS_ELEMENTS
from alloylens.features.descriptors import ROUTE_BINARY_COLS

VALID_CLUSTERS = set(range(12))
VALID_QUENCH_MEDIA = {"none", "oil", "water", "brine", "air", "unspecified_quench"}
VALID_COOLING_MODES = {
    "none",
    "oil",
    "water",
    "brine",
    "air",
    "box",
    "furnace",
    "unspecified",
    "unspecified_quench",
}


class InputValidationError(ValueError):
    """Raised when an inference payload violates schema, unit, or processing rules."""


def validate_and_normalize_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate required features, wt.% units, and processing route consistency."""
    if not isinstance(payload, dict):
        raise InputValidationError("Input payload must be a JSON object / dict.")

    out: dict[str, Any] = {}

    # 1. Validate all 18 elements (wt.%)
    elem_sum = 0.0
    for el in BIRBILIS_ELEMENTS:
        if el not in payload or payload[el] is None:
            raise InputValidationError(f"Missing required element '{el}' (wt.%).")
        try:
            val = float(payload[el])
        except (TypeError, ValueError) as exc:
            raise InputValidationError(f"Element '{el}' must be numeric wt.%, got {payload[el]!r}.") from exc
        if not np.isfinite(val):
            raise InputValidationError(f"Element '{el}' must be finite, got {val!r}.")
        if val < 0.0 or val > 100.0:
            raise InputValidationError(f"Element '{el}'={val} wt.% is outside valid [0, 100] wt.% range.")
        out[el] = val
        elem_sum += val

    if elem_sum < 90.0 or elem_sum > 110.0:
        raise InputValidationError(
            f"Elemental composition sum is {elem_sum:.2f} wt.%, violating wt.% mass balance (expected ~100 wt.%)."
        )
    out["comp_sum_wt_pct"] = elem_sum

    # 2. Validate processing cluster & categorical modes
    if "cluster_id" not in payload or payload["cluster_id"] is None:
        raise InputValidationError("Missing required 'cluster_id' (integer 0-11).")
    try:
        cid = int(payload["cluster_id"])
    except (TypeError, ValueError) as exc:
        raise InputValidationError(f"Invalid 'cluster_id': {payload['cluster_id']!r}.") from exc
    if cid not in VALID_CLUSTERS:
        raise InputValidationError(f"Unknown 'cluster_id'={cid}; supported values are 0..11.")
    out["cluster_id"] = cid

    qm = str(payload.get("quench_medium", "")).strip()
    if qm not in VALID_QUENCH_MEDIA:
        raise InputValidationError(f"Unknown 'quench_medium'={qm!r}; valid values: {sorted(VALID_QUENCH_MEDIA)}.")
    out["quench_medium"] = qm

    cm = str(payload.get("cooling_mode", "")).strip()
    if cm not in VALID_COOLING_MODES:
        raise InputValidationError(f"Unknown 'cooling_mode'={cm!r}; valid values: {sorted(VALID_COOLING_MODES)}.")
    out["cooling_mode"] = cm

    # 3. Validate binary route flags
    for col in ROUTE_BINARY_COLS:
        if col not in payload or payload[col] is None:
            raise InputValidationError(f"Missing required processing flag '{col}' (0 or 1).")
        raw_flag = payload[col]
        if isinstance(raw_flag, bool):
            flag_val = int(raw_flag)
        else:
            try:
                flag_val = int(raw_flag)
            except (TypeError, ValueError) as exc:
                raise InputValidationError(f"Processing flag '{col}' must be 0 or 1, got {raw_flag!r}.") from exc
        if flag_val not in (0, 1):
            raise InputValidationError(f"Processing flag '{col}' must be 0 or 1, got {flag_val}.")
        out[col] = flag_val

    # 4. Reject contradictory processing combinations
    rq = out["route_quenched"]
    rc = out["route_carburized"]
    ra = out["route_annealed"]

    if rq == 0 and qm != "none":
        raise InputValidationError(
            f"Contradictory processing: route_quenched=0 cannot be combined with quench_medium={qm!r}."
        )
    if rq == 1 and qm == "none":
        raise InputValidationError(
            "Contradictory processing: route_quenched=1 requires a non-'none' quench_medium."
        )
    if cid == 6 and (rq != 1 or qm != "oil"):
        raise InputValidationError(
            "Contradictory processing: Cluster 6 (Oil Q&T) requires route_quenched=1 and quench_medium='oil'."
        )
    if cid == 10 and (rq != 1 or qm != "water"):
        raise InputValidationError(
            "Contradictory processing: Cluster 10 (Water Q&T) requires route_quenched=1 and quench_medium='water'."
        )
    if cid == 7 and (ra != 1 or rq != 0):
        raise InputValidationError(
            "Contradictory processing: Cluster 7 (Annealed) requires route_annealed=1 and route_quenched=0."
        )
    if cid == 5 and rq != 1:
        raise InputValidationError(
            "Contradictory processing: Cluster 5 (Carburized pot-quenched) requires route_quenched=1."
        )
    if cid == 8 and rc != 1:
        raise InputValidationError(
            "Contradictory processing: Cluster 8 (Mock carburized) requires route_carburized=1."
        )
    if cid in {1, 3, 4, 9, 11} and rq == 1:
        raise InputValidationError(
            f"Contradictory processing: Cluster {cid} represents non-quenched stock/routes and cannot have route_quenched=1."
        )

    return out


class ApplicabilityDomain:
    """Train-calibrated applicability domain and nearest-reference index."""

    def __init__(self, state: dict[str, Any]) -> None:
        self.state = state
        self.train_chem = np.asarray(state["train_chem"], dtype=float)
        self.train_clusters = np.asarray(state["train_clusters"], dtype=int)
        self.train_meta = state["train_meta"]

    @classmethod
    def fit_from_train(cls, train_df: pd.DataFrame) -> "ApplicabilityDomain":
        """Learn element bounds and LOGO chemistry distance thresholds strictly from train."""
        arr = train_df[BIRBILIS_ELEMENTS].to_numpy(dtype=float)
        grps = train_df["group_id"].to_numpy()
        clusters = train_df["cluster_id"].to_numpy(dtype=int)

        diff = np.abs(arr[:, None, :] - arr[None, :, :]).max(axis=2)
        diff[grps[:, None] == grps[None, :]] = np.inf
        logo_overall = diff.min(axis=1)

        diff_sc = diff.copy()
        diff_sc[clusters[:, None] != clusters[None, :]] = np.inf
        logo_sc = diff_sc.min(axis=1)
        finite_sc = logo_sc[np.isfinite(logo_sc)]

        elem_bounds = {}
        for el in BIRBILIS_ELEMENTS:
            col = train_df[el].to_numpy(dtype=float)
            elem_bounds[el] = {
                "min": float(col.min()),
                "max": float(col.max()),
                "p99": float(np.quantile(col, 0.99)),
            }

        # Deduplicate exact (chemistry, cluster) or keep all train refs for nearest lookup
        meta_cols = [
            "record_id", "grade_name_raw", "group_id", "cluster_id",
            "processing_condition_raw", "ys_mpa", "uts_mpa", "ductility_pct",
        ]
        train_meta = train_df[meta_cols].to_dict(orient="records")

        state = {
            "fitted_on": "train_only",
            "train_rows": int(len(train_df)),
            "train_groups": int(train_df["group_id"].nunique()),
            "element_bounds": elem_bounds,
            "thresholds": {
                "overall_linf_low_support_q90": round(float(np.quantile(logo_overall, 0.90)), 4),
                "overall_linf_unsupported_q99": round(float(np.quantile(logo_overall, 0.99)), 4),
                "same_cluster_linf_low_support_q90": round(float(np.quantile(finite_sc, 0.90)), 4),
                "same_cluster_linf_unsupported_q99": round(float(np.quantile(finite_sc, 0.99)), 4),
                "fe_min_wt_pct": 50.0,
                "comp_sum_min_wt_pct": 98.5,
                "comp_sum_max_wt_pct": 101.5,
                "blocked_clusters": [11],
            },
            "train_chem": arr.tolist(),
            "train_clusters": clusters.tolist(),
            "train_meta": train_meta,
        }
        return cls(state)

    def to_dict(self) -> dict[str, Any]:
        return self.state

    @classmethod
    def from_dict(cls, state: dict[str, Any]) -> "ApplicabilityDomain":
        return cls(state)

    def _classify_row(
        self,
        norm_input: dict[str, Any],
        q_vec: np.ndarray,
        all_dists: np.ndarray,
        top_k: int = 3,
    ) -> dict[str, Any]:
        """Classify applicability and find nearest references from precomputed distances."""
        th = self.state["thresholds"]
        bounds = self.state["element_bounds"]
        cid = int(norm_input["cluster_id"])
        overall_linf = float(all_dists.min())

        sc_mask = self.train_clusters == cid
        if sc_mask.any():
            same_cluster_linf = float(all_dists[sc_mask].min())
        else:
            same_cluster_linf = float("inf")

        # Nearest top_k distinct train examples
        order = np.argsort(all_dists)
        nearest_refs = []
        seen_keys = set()
        for idx in order:
            m = self.train_meta[int(idx)]
            k = (m["grade_name_raw"], m["cluster_id"], m["ys_mpa"], m["uts_mpa"])
            if k in seen_keys:
                continue
            seen_keys.add(k)
            nearest_refs.append(
                {
                    "record_id": m["record_id"],
                    "grade_name_raw": m["grade_name_raw"],
                    "cluster_id": int(m["cluster_id"]),
                    "processing_condition_raw": m["processing_condition_raw"],
                    "linf_wt_pct": round(float(all_dists[int(idx)]), 4),
                    "measured_ys_mpa": float(m["ys_mpa"]),
                    "measured_uts_mpa": float(m["uts_mpa"]),
                    "measured_ductility_pct": float(m["ductility_pct"]),
                }
            )
            if len(nearest_refs) >= top_k:
                break

        out_of_range = []
        severe_oor_count = 0
        for el, v in zip(BIRBILIS_ELEMENTS, q_vec):
            b = bounds[el]
            if v > b["max"] + 1e-6:
                out_of_range.append(f"{el}={v:.3f} > train max {b['max']:.3f} wt.%")
                if v > b["max"] + 0.5:
                    severe_oor_count += 1

        unsupported_reasons = []
        low_support_reasons = []

        if cid in th["blocked_clusters"]:
            unsupported_reasons.append(
                f"Cluster {cid} ({BIRBILIS_CLUSTER_DISPLAY_NAMES[cid]}) has only 2 connected groups in the dataset "
                "and 0 calibration records; reliable inference and design are blocked."
            )
        if norm_input["Fe"] < th["fe_min_wt_pct"]:
            unsupported_reasons.append(
                f"Fe={norm_input['Fe']:.2f} wt.% < {th['fe_min_wt_pct']:.1f} wt.% (outside conventional Fe-based steel domain)."
            )
        if not (th["comp_sum_min_wt_pct"] <= float(q_vec.sum()) <= th["comp_sum_max_wt_pct"]):
            unsupported_reasons.append(
                f"Composition sum={float(q_vec.sum()):.2f} wt.% is outside supported [{th['comp_sum_min_wt_pct']}, {th['comp_sum_max_wt_pct']}] wt.%."
            )
        if overall_linf > th["overall_linf_unsupported_q99"]:
            unsupported_reasons.append(
                f"Nearest training composition L_inf={overall_linf:.3f} wt.% exceeds train 99th-percentile threshold ({th['overall_linf_unsupported_q99']:.3f} wt.%)."
            )
        elif overall_linf > th["overall_linf_low_support_q90"]:
            low_support_reasons.append(
                f"Nearest training composition L_inf={overall_linf:.3f} wt.% exceeds train 90th-percentile threshold ({th['overall_linf_low_support_q90']:.3f} wt.%)."
            )

        if not np.isfinite(same_cluster_linf) or same_cluster_linf > th["same_cluster_linf_unsupported_q99"]:
            unsupported_reasons.append(
                f"Joint (chemistry, Cluster {cid}) nearest training L_inf={same_cluster_linf:.3f} wt.% exceeds supported joint threshold ({th['same_cluster_linf_unsupported_q99']:.3f} wt.%)."
            )
        elif same_cluster_linf > th["same_cluster_linf_low_support_q90"]:
            low_support_reasons.append(
                f"Joint (chemistry, Cluster {cid}) nearest training L_inf={same_cluster_linf:.3f} wt.% exceeds train 90th-percentile joint threshold ({th['same_cluster_linf_low_support_q90']:.3f} wt.%)."
            )

        if severe_oor_count >= 2:
            unsupported_reasons.append(
                f"{severe_oor_count} elements exceed training maxima by >0.5 wt.% ({'; '.join(out_of_range)})."
            )
        elif out_of_range:
            low_support_reasons.append("Element(s) above training max: " + "; ".join(out_of_range))

        if unsupported_reasons:
            status = "unsupported"
            reasons = unsupported_reasons + low_support_reasons
            reliable_allowed = False
        elif low_support_reasons:
            status = "low_support"
            reasons = low_support_reasons
            reliable_allowed = True
        else:
            status = "supported"
            reasons = [
                f"Within train element ranges, Cluster {cid} is supported, overall L_inf={overall_linf:.3f} wt.%, "
                f"and same-cluster L_inf={same_cluster_linf:.3f} wt.%."
            ]
            reliable_allowed = True

        return {
            "status": status,
            "reliable_inference_allowed": reliable_allowed,
            "reasons": reasons,
            "overall_linf_wt_pct": round(overall_linf, 4),
            "same_cluster_linf_wt_pct": round(same_cluster_linf, 4) if np.isfinite(same_cluster_linf) else None,
            "out_of_range_elements": out_of_range,
            "nearest_train_references": nearest_refs,
        }

    def assess(self, norm_input: dict[str, Any], top_k: int = 3) -> dict[str, Any]:
        """Evaluate joint chemistry + processing applicability and retrieve nearest train examples."""
        q_vec = np.array([norm_input[el] for el in BIRBILIS_ELEMENTS], dtype=float)
        all_dists = np.abs(self.train_chem - q_vec[None, :]).max(axis=1)
        return self._classify_row(norm_input, q_vec, all_dists, top_k=top_k)

    def assess_batch(self, norm_inputs: list[dict[str, Any]], top_k: int = 1) -> list[dict[str, Any]]:
        """Vectorized batch applicability assessment preserving identical single-row rules."""
        if not norm_inputs:
            return []
        q_mat = np.array([[inp[el] for el in BIRBILIS_ELEMENTS] for inp in norm_inputs], dtype=float)
        # Process in chunks of 128 to bound peak memory while remaining vectorized
        results: list[dict[str, Any]] = []
        for start in range(0, len(norm_inputs), 128):
            end = min(start + 128, len(norm_inputs))
            chunk_dists = np.abs(q_mat[start:end, None, :] - self.train_chem[None, :, :]).max(axis=2)
            for local_i, global_i in enumerate(range(start, end)):
                results.append(
                    self._classify_row(norm_inputs[global_i], q_mat[global_i], chunk_dists[local_i], top_k=top_k)
                )
        return results
