"""Constrained, uncertainty-aware multi-objective Inverse Alloy Design Engine."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from alloylens.config import BIRBILIS_ELEMENTS, RANDOM_SEED
from alloylens.design.pareto import compute_pareto_ranks
from alloylens.design.routes import get_observed_training_routes
from alloylens.features.descriptors import ROUTE_BINARY_COLS
from alloylens.inference.engine import SteelInferenceEngine, dataframe_row_to_payload

ALLOYING_ELEMENTS_NO_FE = [el for el in BIRBILIS_ELEMENTS if el != "Fe"]

INVERSE_DESIGN_DISCLAIMER = (
    "Inverse design outputs are preliminary, unvalidated material-design hypotheses. "
    "Calibrated 90% conformal intervals are evaluated marginally per property and do NOT imply "
    "simultaneous 90% joint feasibility, manufacturability, or experimental validation."
)


class InverseDesignError(ValueError):
    """Raised when design constraints are contradictory, invalid, or completely outside support."""


def _validate_and_parse_request(
    request: dict[str, Any],
    train_bounds: dict[str, dict[str, float]],
    all_routes: list[dict[str, Any]],
) -> dict[str, Any]:
    targets = {
        "ys_min": request.get("ys_min"),
        "ys_max": request.get("ys_max"),
        "uts_min": request.get("uts_min"),
        "uts_max": request.get("uts_max"),
        "ductility_min": request.get("ductility_min"),
        "ductility_max": request.get("ductility_max"),
    }
    if all(v is None for v in targets.values()):
        raise InverseDesignError("At least one target constraint (YS, UTS, or ductility min/max) is required.")

    for k, v in list(targets.items()):
        if v is not None:
            fv = float(v)
            if not np.isfinite(fv) or fv < 0:
                raise InverseDesignError(f"Target constraint '{k}'={v!r} must be finite and >= 0.")
            targets[k] = fv

    if targets["ys_min"] is not None and targets["ys_max"] is not None and targets["ys_min"] > targets["ys_max"]:
        raise InverseDesignError(f"Impossible constraint: ys_min ({targets['ys_min']}) > ys_max ({targets['ys_max']}).")
    if targets["uts_min"] is not None and targets["uts_max"] is not None and targets["uts_min"] > targets["uts_max"]:
        raise InverseDesignError(f"Impossible constraint: uts_min ({targets['uts_min']}) > uts_max ({targets['uts_max']}).")
    if targets["ductility_min"] is not None and targets["ductility_max"] is not None and targets["ductility_min"] > targets["ductility_max"]:
        raise InverseDesignError(
            f"Impossible constraint: ductility_min ({targets['ductility_min']}) > ductility_max ({targets['ductility_max']})."
        )
    if targets["ys_min"] is not None and targets["uts_max"] is not None and targets["ys_min"] > targets["uts_max"]:
        raise InverseDesignError(
            f"Physically impossible constraint: ys_min ({targets['ys_min']}) > uts_max ({targets['uts_max']})."
        )

    locked = {str(k): float(v) for k, v in (request.get("locked_elements") or {}).items()}
    user_bounds = dict(request.get("element_bounds") or {})
    for el in list(locked.keys()) + list(user_bounds.keys()):
        if el not in BIRBILIS_ELEMENTS:
            raise InverseDesignError(f"Unknown element {el!r}; allowed: {BIRBILIS_ELEMENTS}.")

    # Build effective [lo, hi] per non-Fe element intersected with train domain
    eff_bounds: dict[str, tuple[float, float]] = {}
    for el in ALLOYING_ELEMENTS_NO_FE:
        tr_lo = float(train_bounds[el]["min"])
        tr_hi = float(train_bounds[el]["max"])
        lo, hi = tr_lo, tr_hi
        if el in user_bounds:
            u_lo, u_hi = float(user_bounds[el][0]), float(user_bounds[el][1])
            if u_lo > u_hi or u_lo < 0 or u_hi > 100:
                raise InverseDesignError(f"Invalid bounds for {el}: [{u_lo}, {u_hi}].")
            lo = max(lo, u_lo)
            hi = min(hi, u_hi)
            if lo > hi + 1e-9:
                raise InverseDesignError(
                    f"Element bounds for {el} [{u_lo}, {u_hi}] lie outside supported training range [{tr_lo}, {tr_hi}] wt.%."
                )
        if el in locked:
            lv = locked[el]
            if lv < tr_lo - 1e-9 or lv > tr_hi + 1e-9:
                raise InverseDesignError(
                    f"Locked {el}={lv} wt.% is outside supported training range [{tr_lo}, {tr_hi}] wt.%."
                )
            if lv < lo - 1e-9 or lv > hi + 1e-9:
                raise InverseDesignError(f"Locked {el}={lv} wt.% conflicts with element_bounds [{lo}, {hi}].")
            lo, hi = lv, lv
        eff_bounds[el] = (lo, hi)

    min_non_fe_sum = sum(b[0] for b in eff_bounds.values())
    max_non_fe_sum = sum(b[1] for b in eff_bounds.values())
    fe_lo = 50.0
    fe_hi = float(train_bounds["Fe"]["max"])
    if "Fe" in user_bounds:
        u_fe_lo, u_fe_hi = float(user_bounds["Fe"][0]), float(user_bounds["Fe"][1])
        if u_fe_lo > u_fe_hi:
            raise InverseDesignError(f"Invalid Fe bounds [{u_fe_lo}, {u_fe_hi}].")
        fe_lo = max(fe_lo, u_fe_lo)
        fe_hi = min(fe_hi, u_fe_hi)
    if "Fe" in locked:
        fe_val = locked["Fe"]
        if fe_val < 50.0 or fe_val > fe_hi:
            raise InverseDesignError(f"Locked Fe={fe_val} wt.% outside supported steel range [50.0, {fe_hi}] wt.%.")
        fe_lo, fe_hi = fe_val, fe_val

    if 100.0 - min_non_fe_sum < fe_lo - 1e-6:
        raise InverseDesignError(
            f"Impossible mass balance: minimum non-Fe elements sum to {min_non_fe_sum:.2f} wt.%, leaving Fe <= {100.0 - min_non_fe_sum:.2f} < {fe_lo:.2f} wt.%."
        )
    if 100.0 - max_non_fe_sum > fe_hi + 1e-6:
        raise InverseDesignError(
            f"Impossible mass balance: maximum non-Fe elements sum to {max_non_fe_sum:.2f} wt.%, forcing Fe >= {100.0 - max_non_fe_sum:.2f} > {fe_hi:.2f} wt.%."
        )

    allowed_clusters_raw = request.get("allowed_clusters")
    warnings: list[str] = []
    if allowed_clusters_raw is not None:
        req_clusters = [int(c) for c in allowed_clusters_raw]
        if req_clusters == [11]:
            raise InverseDesignError("Cluster 11 is blocked due to insufficient coverage (only 2 connected groups).")
        if 11 in req_clusters:
            warnings.append("Cluster 11 was removed from allowed_clusters (blocked due to insufficient coverage).")
        allowed_clusters = [c for c in req_clusters if c != 11 and 0 <= c <= 10]
    else:
        allowed_clusters = list(range(11))

    if not allowed_clusters:
        raise InverseDesignError("No supported clusters remaining after filtering.")

    allowed_route_ids = request.get("allowed_route_ids")
    routes = [r for r in all_routes if r["cluster_id"] in allowed_clusters]
    if allowed_route_ids is not None:
        rset = set(allowed_route_ids)
        routes = [r for r in routes if r["route_id"] in rset]
    if not routes:
        raise InverseDesignError("No coherent observed processing routes match allowed_clusters / allowed_route_ids.")

    budget = max(20, int(request.get("budget", 240)))
    top_k = max(1, int(request.get("top_k", 10)))
    seed = int(request.get("seed", RANDOM_SEED))
    include_low_support = bool(request.get("include_low_support", False))
    objectives = tuple(request.get("objectives") or ("uts_mpa", "ductility_pct"))

    return {
        "targets": targets,
        "locked_elements": locked,
        "eff_bounds": eff_bounds,
        "fe_bounds": (fe_lo, fe_hi),
        "allowed_clusters": allowed_clusters,
        "routes": routes,
        "budget": budget,
        "top_k": top_k,
        "seed": seed,
        "include_low_support": include_low_support,
        "objectives": objectives,
        "warnings": warnings,
    }


def _apply_constraints_and_balance(
    chem_dict: dict[str, float],
    eff_bounds: dict[str, tuple[float, float]],
    fe_bounds: tuple[float, float],
) -> dict[str, float] | None:
    out = {}
    for el in ALLOYING_ELEMENTS_NO_FE:
        lo, hi = eff_bounds[el]
        out[el] = round(float(np.clip(chem_dict[el], lo, hi)), 4)

    fe = round(100.0 - sum(out.values()), 4)
    if fe < fe_bounds[0] - 1e-6 or fe > fe_bounds[1] + 1e-6:
        return None
    out["Fe"] = fe
    return out


def _evaluate_constraints(
    vals: dict[str, float],
    targets: dict[str, float | None],
    scales: dict[str, float],
) -> tuple[bool, dict[str, float], float]:
    """Check constraint satisfaction and compute normalized shortfall & margin."""
    shortfalls: dict[str, float] = {}
    margins: list[float] = []
    checks = [
        ("ys_min", "ys_mpa", "min"),
        ("ys_max", "ys_mpa", "max"),
        ("uts_min", "uts_mpa", "min"),
        ("uts_max", "uts_mpa", "max"),
        ("ductility_min", "ductility_pct", "min"),
        ("ductility_max", "ductility_pct", "max"),
    ]
    for ckey, prop, kind in checks:
        bound = targets[ckey]
        if bound is None:
            continue
        v = vals[prop]
        sc = scales[prop]
        if kind == "min":
            diff = v - bound
            if diff < 0:
                shortfalls[ckey] = round(float(-diff), 3)
            margins.append(diff / sc)
        else:
            diff = bound - v
            if diff < 0:
                shortfalls[ckey] = round(float(-diff), 3)
            margins.append(diff / sc)

    satisfied = len(shortfalls) == 0
    if satisfied:
        score = float(min(margins)) if margins else 0.0  # larger positive margin is better
    else:
        score = -float(sum(max(-m, 0.0) for m in margins))  # closer to 0 is better
    return satisfied, shortfalls, score


class InverseAlloyDesigner:
    """Constrained multi-objective steel composition & route search engine."""

    def __init__(
        self,
        engine: SteelInferenceEngine,
        train_df: pd.DataFrame,
        routes: list[dict[str, Any]] | None = None,
    ) -> None:
        self.engine = engine
        self.train_df = train_df[train_df["cluster_id"] != 11].copy().reset_index(drop=True)
        self.routes = routes if routes is not None else get_observed_training_routes(self.train_df, min_count=5)
        self.train_bounds = engine.applicability.state["element_bounds"]
        self.target_scales = {
            "ys_mpa": max(float(self.train_df["ys_mpa"].std()), 1.0),
            "uts_mpa": max(float(self.train_df["uts_mpa"].std()), 1.0),
            "ductility_pct": max(float(self.train_df["ductility_pct"].std()), 1.0),
        }
        self.elem_stds = {
            el: max(float(self.train_df[el].std()), 0.02) for el in ALLOYING_ELEMENTS_NO_FE
        }

    def _build_payload(self, chem: dict[str, float], route: dict[str, Any]) -> dict[str, Any]:
        payload: dict[str, Any] = {el: chem[el] for el in BIRBILIS_ELEMENTS}
        payload["cluster_id"] = int(route["cluster_id"])
        payload["quench_medium"] = str(route["quench_medium"])
        payload["cooling_mode"] = str(route["cooling_mode"])
        for col in ROUTE_BINARY_COLS:
            payload[col] = int(route[col])
        return payload

    def _candidate_key(self, payload: dict[str, Any]) -> tuple:
        chem_k = tuple(round(float(payload[el]), 3) for el in BIRBILIS_ELEMENTS)
        proc_k = (
            int(payload["cluster_id"]),
            str(payload["quench_medium"]),
            str(payload["cooling_mode"]),
        ) + tuple(int(payload[c]) for c in ROUTE_BINARY_COLS)
        return chem_k + proc_k

    def search(
        self,
        request: dict[str, Any],
        random_baseline_mode: bool = False,
        baseline_mode: str | None = None,
    ) -> dict[str, Any]:
        """Run constrained search.

        baseline_mode:
          - None (or random_baseline_mode=False): guided observed seeds + local perturbations
          - 'hypercube_ood_demo' (or random_baseline_mode=True): uniform sampling in 18-D train box
          - 'supported_random': unguided random observed seeds + random local perturbations (stronger baseline)
        """
        t0 = time.perf_counter()
        cfg = _validate_and_parse_request(request, self.train_bounds, self.routes)
        rng = np.random.default_rng(cfg["seed"])
        budget = cfg["budget"]
        routes = cfg["routes"]
        eff_bounds = cfg["eff_bounds"]
        fe_bounds = cfg["fe_bounds"]

        if baseline_mode is None and random_baseline_mode:
            baseline_mode = "hypercube_ood_demo"

        seen_keys: set[tuple] = set()
        candidates_meta: list[dict[str, Any]] = []
        candidates_payloads: list[dict[str, Any]] = []

        def try_add(chem: dict[str, float] | None, route: dict[str, Any], source: str, obs_ref: str | None) -> bool:
            if chem is None:
                return False
            p = self._build_payload(chem, route)
            k = self._candidate_key(p)
            if k in seen_keys:
                return False
            seen_keys.add(k)
            candidates_payloads.append(p)
            candidates_meta.append(
                {
                    "candidate_source": source,
                    "is_hypothetical_unvalidated": source != "observed_training_seed",
                    "observed_seed_record_id": obs_ref,
                    "route_id": route["route_id"],
                    "route_summary": route["route_summary"],
                }
            )
            return True

        if baseline_mode == "hypercube_ood_demo":
            # Uniform random bounded search over 18-D hyperbox (demonstrates OOD trap)
            attempts = 0
            while len(candidates_payloads) < budget and attempts < budget * 12:
                attempts += 1
                chem_raw = {
                    el: float(rng.uniform(eff_bounds[el][0], eff_bounds[el][1]))
                    for el in ALLOYING_ELEMENTS_NO_FE
                }
                chem = _apply_constraints_and_balance(chem_raw, eff_bounds, fe_bounds)
                route = routes[int(rng.integers(0, len(routes)))]
                try_add(chem, route, source="random_hypercube_ood_demo", obs_ref=None)
            eval_results = self.engine.predict_batch(candidates_payloads, top_k_refs=1, explain=False)
        elif baseline_mode == "supported_random":
            # Stronger unguided baseline: random observed seeds + unguided random local perturbations
            allowed_cl_set = set(cfg["allowed_clusters"])
            tr_sub = self.train_df[self.train_df["cluster_id"].isin(allowed_cl_set)].copy()
            perm_idx = rng.permutation(len(tr_sub))
            tr_sub = tr_sub.iloc[perm_idx].reset_index(drop=True)
            route_by_key = {
                (r["cluster_id"], r["quench_medium"], r["cooling_mode"]) + tuple(r[c] for c in ROUTE_BINARY_COLS): r
                for r in routes
            }
            seed_budget = max(10, budget // 2)
            for _, row in tr_sub.iterrows():
                if len(candidates_payloads) >= seed_budget:
                    break
                rk = (int(row["cluster_id"]), str(row["quench_medium"]), str(row["cooling_mode"])) + tuple(
                    int(row[c]) for c in ROUTE_BINARY_COLS
                )
                route = route_by_key.get(rk) or routes[int(rng.integers(0, len(routes)))]
                raw_chem = {el: float(row[el]) for el in ALLOYING_ELEMENTS_NO_FE}
                adj_chem = _apply_constraints_and_balance(raw_chem, eff_bounds, fe_bounds)
                if adj_chem is None:
                    continue
                is_exact_obs = (
                    rk in route_by_key
                    and all(abs(adj_chem[el] - raw_chem[el]) < 1e-4 for el in ALLOYING_ELEMENTS_NO_FE)
                    and abs(adj_chem["Fe"] - float(row["Fe"])) < 1e-3
                )
                src = "observed_training_seed" if is_exact_obs else "constrained_adapted_seed"
                try_add(adj_chem, route, source=src, obs_ref=str(row["record_id"]))

            n_seeds = len(candidates_payloads)
            free_elems = [el for el in ALLOYING_ELEMENTS_NO_FE if eff_bounds[el][1] > eff_bounds[el][0] + 1e-6]
            attempts = 0
            while len(candidates_payloads) < budget and attempts < budget * 12 and n_seeds > 0:
                attempts += 1
                base_idx = int(rng.integers(0, n_seeds))  # UNGUIDED random seed pick
                base_p = candidates_payloads[base_idx]
                pert_chem = {el: float(base_p[el]) for el in ALLOYING_ELEMENTS_NO_FE}
                if free_elems:
                    k_change = int(rng.integers(1, min(4, len(free_elems)) + 1))
                    for el in rng.choice(free_elems, size=k_change, replace=False):
                        pert_chem[str(el)] += float(rng.normal(0.0, 0.35 * self.elem_stds[str(el)]))
                adj = _apply_constraints_and_balance(pert_chem, eff_bounds, fe_bounds)
                route = routes[int(rng.integers(0, len(routes)))]  # UNGUIDED random route
                try_add(adj, route, source="unguided_local_perturbation", obs_ref=candidates_meta[base_idx]["observed_seed_record_id"])
            eval_results = self.engine.predict_batch(candidates_payloads, top_k_refs=1, explain=False)
        else:
            # Stage 1: Observed training compositions matching constraints (up to half budget)
            seed_budget = max(10, budget // 2)
            # Filter train rows belonging to allowed clusters first
            allowed_cl_set = set(cfg["allowed_clusters"])
            tr_sub = self.train_df[self.train_df["cluster_id"].isin(allowed_cl_set)].copy()
            # Order deterministically by proximity to locked elements + shuffled tie
            perm_idx = rng.permutation(len(tr_sub))
            tr_sub = tr_sub.iloc[perm_idx].reset_index(drop=True)

            route_by_key = {}
            for r in routes:
                rk = (r["cluster_id"], r["quench_medium"], r["cooling_mode"]) + tuple(r[c] for c in ROUTE_BINARY_COLS)
                route_by_key[rk] = r

            for _, row in tr_sub.iterrows():
                if len(candidates_payloads) >= seed_budget:
                    break
                rk = (int(row["cluster_id"]), str(row["quench_medium"]), str(row["cooling_mode"])) + tuple(
                    int(row[c]) for c in ROUTE_BINARY_COLS
                )
                route = route_by_key.get(rk)
                if route is None:
                    route = routes[int(rng.integers(0, len(routes)))]

                raw_chem = {el: float(row[el]) for el in ALLOYING_ELEMENTS_NO_FE}
                adj_chem = _apply_constraints_and_balance(raw_chem, eff_bounds, fe_bounds)
                if adj_chem is None:
                    continue
                is_exact_obs = (
                    rk in route_by_key
                    and all(abs(adj_chem[el] - raw_chem[el]) < 1e-4 for el in ALLOYING_ELEMENTS_NO_FE)
                    and abs(adj_chem["Fe"] - float(row["Fe"])) < 1e-3
                )
                src = "observed_training_seed" if is_exact_obs else "constrained_adapted_seed"
                try_add(adj_chem, route, source=src, obs_ref=str(row["record_id"]))

            # Fallback if few training rows fit tight bounds: sample constrained seeds directly
            attempts = 0
            while len(candidates_payloads) < min(20, budget) and attempts < 500:
                attempts += 1
                chem_raw = {
                    el: float(rng.uniform(eff_bounds[el][0], eff_bounds[el][1]))
                    for el in ALLOYING_ELEMENTS_NO_FE
                }
                chem = _apply_constraints_and_balance(chem_raw, eff_bounds, fe_bounds)
                route = routes[int(rng.integers(0, len(routes)))]
                try_add(chem, route, source="hypothetical_perturbation", obs_ref=None)

            # Evaluate Stage 1 seeds
            stage1_res = self.engine.predict_batch(candidates_payloads, top_k_refs=1, explain=False)

            # Rank Stage 1 seeds by nominal feasibility/margin to guide Stage 2 perturbations
            seed_scores = []
            for idx, res in enumerate(stage1_res):
                if not res["reliable_inference_allowed"] or not res["physical_validity"]["is_physically_consistent"]:
                    sc = -1e6
                else:
                    nom_vals = {t: res["predictions"][t]["value"] for t in ("ys_mpa", "uts_mpa", "ductility_pct")}
                    _, _, sc = _evaluate_constraints(nom_vals, cfg["targets"], self.target_scales)
                seed_scores.append((sc, idx))
            seed_scores.sort(reverse=True)
            top_seed_indices = [idx for _, idx in seed_scores[: max(8, min(20, len(seed_scores)))]]

            # Stage 2: Bounded local perturbations around promising Stage 1 seeds
            stage1_n = len(candidates_payloads)
            free_elems = [el for el in ALLOYING_ELEMENTS_NO_FE if eff_bounds[el][1] > eff_bounds[el][0] + 1e-6]
            attempts = 0
            while len(candidates_payloads) < budget and attempts < budget * 12 and top_seed_indices:
                attempts += 1
                base_idx = top_seed_indices[int(rng.integers(0, len(top_seed_indices)))]
                base_p = candidates_payloads[base_idx]
                pert_chem = {el: float(base_p[el]) for el in ALLOYING_ELEMENTS_NO_FE}

                if free_elems:
                    k_change = int(rng.integers(1, min(4, len(free_elems)) + 1))
                    chosen = rng.choice(free_elems, size=k_change, replace=False)
                    for el in chosen:
                        step = float(rng.normal(0.0, 0.35 * self.elem_stds[str(el)]))
                        pert_chem[str(el)] += step

                adj = _apply_constraints_and_balance(pert_chem, eff_bounds, fe_bounds)
                if rng.random() < 0.75:
                    route = next(r for r in routes if r["route_id"] == candidates_meta[base_idx]["route_id"])
                else:
                    route = routes[int(rng.integers(0, len(routes)))]
                try_add(adj, route, source="hypothetical_perturbation", obs_ref=candidates_meta[base_idx]["observed_seed_record_id"])

            stage2_res = self.engine.predict_batch(candidates_payloads[stage1_n:], top_k_refs=1, explain=False)
            eval_results = stage1_res + stage2_res

        # Screen & categorize all evaluated candidates
        rejected_counts = {
            "cluster_11_or_unsupported": 0,
            "low_support": 0,
            "physical_inconsistency": 0,
        }
        interval_matches: list[dict[str, Any]] = []
        nominal_matches: list[dict[str, Any]] = []
        near_misses: list[dict[str, Any]] = []
        valid_supported_count = 0

        for idx, (payload, meta, res) in enumerate(zip(candidates_payloads, candidates_meta, eval_results)):
            app_status = res["applicability"]["status"]
            if not res["reliable_inference_allowed"] or app_status == "unsupported":
                rejected_counts["cluster_11_or_unsupported"] += 1
                continue
            if app_status == "low_support" and not cfg["include_low_support"]:
                rejected_counts["low_support"] += 1
                continue
            if not res["physical_validity"]["is_physically_consistent"]:
                rejected_counts["physical_inconsistency"] += 1
                continue

            valid_supported_count += 1
            preds = res["predictions"]
            nom_vals = {t: float(preds[t]["value"]) for t in ("ys_mpa", "uts_mpa", "ductility_pct")}
            nom_ok, nom_shortfalls, nom_margin = _evaluate_constraints(nom_vals, cfg["targets"], self.target_scales)

            # Check calibrated 90% interval bounds (never modified or shrunk)
            iv_shortfalls: dict[str, float] = {}
            iv_margins: list[float] = []
            for ckey, prop, kind in [
                ("ys_min", "ys_mpa", "min"),
                ("ys_max", "ys_mpa", "max"),
                ("uts_min", "uts_mpa", "min"),
                ("uts_max", "uts_mpa", "max"),
                ("ductility_min", "ductility_pct", "min"),
                ("ductility_max", "ductility_pct", "max"),
            ]:
                b = cfg["targets"][ckey]
                if b is None:
                    continue
                iv = preds[prop]["calibrated_interval_90"]
                sc = self.target_scales[prop]
                if kind == "min":
                    diff = float(iv["lower"]) - b
                    if diff < 0:
                        iv_shortfalls[ckey] = round(float(-diff), 2)
                    iv_margins.append(diff / sc)
                else:
                    diff = b - float(iv["upper"])
                    if diff < 0:
                        iv_shortfalls[ckey] = round(float(-diff), 2)
                    iv_margins.append(diff / sc)

            iv_ok = len(iv_shortfalls) == 0
            iv_margin = float(min(iv_margins)) if iv_margins else 0.0

            rec = {
                "_pool_idx": idx,
                "composition_wt_pct": {el: payload[el] for el in BIRBILIS_ELEMENTS},
                "route_id": meta["route_id"],
                "cluster_id": int(payload["cluster_id"]),
                "route_summary": meta["route_summary"],
                "candidate_source": meta["candidate_source"],
                "is_hypothetical_unvalidated": meta["is_hypothetical_unvalidated"],
                "observed_seed_record_id": meta["observed_seed_record_id"],
                "applicability_status": app_status,
                "overall_linf_wt_pct": res["applicability"]["overall_linf_wt_pct"],
                "same_cluster_linf_wt_pct": res["applicability"]["same_cluster_linf_wt_pct"],
                "nearest_train_reference": res["nearest_experimental_references"][0] if res["nearest_experimental_references"] else None,
                "ys_mpa": nom_vals["ys_mpa"],
                "uts_mpa": nom_vals["uts_mpa"],
                "ductility_pct": nom_vals["ductility_pct"],
                "intervals_90": {
                    t: {
                        "lower": preds[t]["calibrated_interval_90"]["lower"],
                        "upper": preds[t]["calibrated_interval_90"]["upper"],
                    }
                    for t in ("ys_mpa", "uts_mpa", "ductility_pct")
                },
                "nominal_satisfied": nom_ok,
                "nominal_shortfalls": nom_shortfalls,
                "nominal_margin_score": round(nom_margin, 4),
                "interval_satisfied": iv_ok,
                "interval_shortfalls": iv_shortfalls,
                "interval_margin_score": round(iv_margin, 4),
            }

            if iv_ok:
                interval_matches.append(rec)
            if nom_ok:
                nominal_matches.append(rec)
            else:
                near_misses.append(rec)

        # Compute Pareto ranks on interval matches & nominal matches
        if interval_matches:
            iv_ranks = compute_pareto_ranks(interval_matches, objective_keys=cfg["objectives"])
            for r, rk in zip(interval_matches, iv_ranks):
                r["pareto_rank_interval"] = rk
                r["is_pareto_optimal_interval"] = rk == 1
            interval_matches.sort(key=lambda r: (r["pareto_rank_interval"], -r["interval_margin_score"]))

        if nominal_matches:
            nom_ranks = compute_pareto_ranks(nominal_matches, objective_keys=cfg["objectives"])
            for r, rk in zip(nominal_matches, nom_ranks):
                r["pareto_rank_nominal"] = rk
                r["is_pareto_optimal_nominal"] = rk == 1
            nominal_matches.sort(key=lambda r: (r["pareto_rank_nominal"], -r["nominal_margin_score"]))

        near_misses.sort(key=lambda r: -r["nominal_margin_score"])

        # Explain ONLY final selected top-K candidates
        top_k = cfg["top_k"]
        selected_pool = interval_matches[:top_k] if interval_matches else nominal_matches[:top_k]
        selected_out = []
        for rec in selected_pool:
            p_idx = rec["_pool_idx"]
            full_pred = self.engine.predict(candidates_payloads[p_idx], explain=True)
            item = {k: v for k, v in rec.items() if k != "_pool_idx"}
            item["local_explanations"] = {
                t: full_pred["predictions"][t]["local_explanation"]
                for t in ("ys_mpa", "uts_mpa", "ductility_pct")
            }
            item["nearest_train_references"] = full_pred["nearest_experimental_references"]
            selected_out.append(item)

        def strip_internal(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
            return [{k: v for k, v in it.items() if k != "_pool_idx"} for it in items]

        nominal_only_matches = [r for r in nominal_matches if not r["interval_satisfied"]]

        # Build honest status & shortfall explanation
        if interval_matches:
            status = "interval_matches_found"
            explanation = (
                f"Found {len(interval_matches)} interval-screened candidates ({sum(1 for r in interval_matches if r['is_pareto_optimal_interval'])} Pareto-optimal) "
                f"and {len(nominal_only_matches)} exclusively nominal-only candidates ({len(nominal_matches)} total nominal matches) across {len(candidates_payloads)} evaluated candidates."
            )
        elif nominal_matches:
            status = "nominal_matches_only"
            best_nom = nominal_matches[0]
            explanation = (
                f"Zero candidates satisfy all calibrated 90% interval bounds ({len(nominal_matches)} nominal matches exist). "
                f"Closest nominal match still has interval shortfalls: {best_nom['interval_shortfalls']}. "
                "Calibrated intervals were preserved unmodified."
            )
        else:
            status = "no_feasible_candidates"
            if near_misses:
                explanation = (
                    f"Zero nominal or interval-screened candidates satisfy target constraints among {valid_supported_count} valid supported evaluations. "
                    f"Closest near-miss shortfalls: {near_misses[0]['nominal_shortfalls']}."
                )
            else:
                explanation = (
                    "Zero valid supported candidates remained after applicability and physical-consistency filtering."
                )

        elapsed = round(time.perf_counter() - t0, 4)
        return {
            "status": status,
            "status_explanation": explanation,
            "warnings": cfg["warnings"],
            "runtime_seconds": elapsed,
            "search_summary": {
                "seed": cfg["seed"],
                "budget_requested": budget,
                "top_k_limit": top_k,
                "near_miss_limit": 5,
                "candidates_evaluated": len(candidates_payloads),
                "observed_seed_count": sum(1 for m in candidates_meta if m["candidate_source"] == "observed_training_seed"),
                "hypothetical_count": sum(1 for m in candidates_meta if m["is_hypothetical_unvalidated"]),
                "rejected_counts": rejected_counts,
                "valid_supported_count": valid_supported_count,
                "interval_feasible_count": len(interval_matches),
                "nominal_feasible_count": len(nominal_matches),
                "nominal_only_feasible_count": len(nominal_only_matches),
                "near_miss_count": len(near_misses),
            },
            "recommendations": selected_out,
            "pareto_frontier_interval": strip_internal([r for r in interval_matches if r["is_pareto_optimal_interval"]]),
            "pareto_frontier_nominal": strip_internal([r for r in nominal_matches if r["is_pareto_optimal_nominal"]]),
            "nominal_alternatives": strip_internal(nominal_matches[:top_k]),
            "nominal_only_alternatives": strip_internal(nominal_only_matches[:top_k]),
            "near_misses": strip_internal(near_misses[:5]),
            "disclaimer": INVERSE_DESIGN_DISCLAIMER,
        }
