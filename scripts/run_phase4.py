"""Phase 4 orchestrator: retrospective design benchmark, generative search, and Process Explorer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from alloylens.config import BIRBILIS_ELEMENTS, FIGURES_DIR, PROCESSED_DIR, RANDOM_SEED, REPORTS_DIR, ROOT_DIR
from alloylens.design.inverse_design import (
    ALLOYING_ELEMENTS_NO_FE,
    InverseAlloyDesigner,
    _evaluate_constraints,
)
from alloylens.design.pareto import compute_pareto_ranks
from alloylens.design.process_explorer import ProcessExplorer
from alloylens.design.routes import get_observed_training_routes
from alloylens.inference.engine import SteelInferenceEngine, dataframe_row_to_payload

REGISTRY_PATH = ROOT_DIR / "artifacts" / "registry.json"


def define_train_derived_queries(train_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Define benchmark target queries strictly from train quantiles (before viewing test labels)."""
    q = train_df[["ys_mpa", "uts_mpa", "ductility_pct"]].quantile([0.10, 0.25, 0.50, 0.75, 0.90])
    return [
        {
            "query_id": "Q0_exploratory_moderate_interval_feasible",
            "benchmark_role": "exploratory_post_hoc_query",
            "description": "Exploratory query (added after initial benchmark) for moderate interval-screenable steel",
            "ys_min": 350.0,
            "uts_min": 500.0,
            "ductility_min": 10.0,
        },
        {
            "query_id": "Q1_structural_balanced",
            "benchmark_role": "primary_train_quantile_query",
            "description": "Balanced structural steel (train P25 YS/UTS, median ductility)",
            "ys_min": round(float(q.loc[0.25, "ys_mpa"]), 0),
            "uts_min": round(float(q.loc[0.25, "uts_mpa"]), 0),
            "ductility_min": round(float(q.loc[0.50, "ductility_pct"]), 0),
        },
        {
            "query_id": "Q2_high_strength_structural",
            "benchmark_role": "primary_train_quantile_query",
            "description": "High-strength structural steel (train P75 YS/UTS, P10 ductility)",
            "ys_min": round(float(q.loc[0.75, "ys_mpa"]), 0),
            "uts_min": round(float(q.loc[0.75, "uts_mpa"]), 0),
            "ductility_min": round(float(q.loc[0.10, "ductility_pct"]), 0),
        },
        {
            "query_id": "Q3_high_ductility_formable",
            "benchmark_role": "primary_train_quantile_query",
            "description": "Formable ductile steel (train P10 UTS, ~P80 ductility)",
            "uts_min": round(float(q.loc[0.10, "uts_mpa"]), 0),
            "ductility_min": 24.0,
        },
        {
            "query_id": "Q4_ultra_high_strength",
            "benchmark_role": "primary_train_quantile_query",
            "description": "Stringent ultra-high strength (train P90 YS/UTS, >=10% ductility)",
            "ys_min": round(float(q.loc[0.90, "ys_mpa"]), 0),
            "uts_min": round(float(q.loc[0.90, "uts_mpa"]), 0),
            "ductility_min": 10.0,
        },
        {
            "query_id": "Q5_infeasible_in_search_space",
            "benchmark_role": "infeasible_within_evaluated_search_space",
            "description": "Infeasible within evaluated search space and domain constraints (not universally impossible)",
            "uts_min": 1600.0,
            "ductility_min": 35.0,
        },
    ]


def _check_measured_satisfaction(row: pd.Series, query: dict[str, Any]) -> bool:
    if query.get("ys_min") is not None and float(row["ys_mpa"]) < query["ys_min"]:
        return False
    if query.get("ys_max") is not None and float(row["ys_mpa"]) > query["ys_max"]:
        return False
    if query.get("uts_min") is not None and float(row["uts_mpa"]) < query["uts_min"]:
        return False
    if query.get("uts_max") is not None and float(row["uts_mpa"]) > query["uts_max"]:
        return False
    if query.get("ductility_min") is not None and float(row["ductility_pct"]) < query["ductility_min"]:
        return False
    if query.get("ductility_max") is not None and float(row["ductility_pct"]) > query["ductility_max"]:
        return False
    return True


def run_retrospective_heldout_benchmark(
    engine: SteelInferenceEngine,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    queries: list[dict[str, Any]],
) -> dict[str, Any]:
    """Score held-out test features with labels hidden; reveal measured labels only after selection."""
    scales = {
        "ys_mpa": max(float(train_df["ys_mpa"].std()), 1.0),
        "uts_mpa": max(float(train_df["uts_mpa"].std()), 1.0),
        "ductility_pct": max(float(train_df["ductility_pct"].std()), 1.0),
    }

    # Evaluate ONLY features of test_df (never pass targets to engine)
    payloads = [dataframe_row_to_payload(r) for _, r in test_df.iterrows()]
    preds = engine.predict_batch(payloads, top_k_refs=1, explain=False)

    rng = np.random.default_rng(RANDOM_SEED)
    per_query = []

    for q in queries:
        targets = {
            "ys_min": q.get("ys_min"),
            "ys_max": q.get("ys_max"),
            "uts_min": q.get("uts_min"),
            "uts_max": q.get("uts_max"),
            "ductility_min": q.get("ductility_min"),
            "ductility_max": q.get("ductility_max"),
        }

        # Ground-truth prevalence in test (revealed only for evaluation)
        measured_hits = np.array([_check_measured_satisfaction(r, q) for _, r in test_df.iterrows()], dtype=bool)
        prevalence = float(measured_hits.mean())

        # Score candidates blindly
        nom_cands = []
        iv_cands = []
        for idx, res in enumerate(preds):
            if not res["reliable_inference_allowed"] or res["applicability"]["status"] != "supported":
                continue
            if not res["physical_validity"]["is_physically_consistent"]:
                continue

            pr = res["predictions"]
            nom_vals = {t: float(pr[t]["value"]) for t in ("ys_mpa", "uts_mpa", "ductility_pct")}
            nom_ok, _, nom_margin = _evaluate_constraints(nom_vals, targets, scales)

            iv_ok = True
            iv_margins = []
            for ckey, prop, kind in [
                ("ys_min", "ys_mpa", "min"),
                ("uts_min", "uts_mpa", "min"),
                ("ductility_min", "ductility_pct", "min"),
            ]:
                b = targets[ckey]
                if b is None:
                    continue
                iv = pr[prop]["calibrated_interval_90"]
                diff = float(iv["lower"]) - b if kind == "min" else b - float(iv["upper"])
                if diff < 0:
                    iv_ok = False
                iv_margins.append(diff / scales[prop])

            if nom_ok:
                nom_cands.append({"idx": idx, "uts_mpa": nom_vals["uts_mpa"], "ductility_pct": nom_vals["ductility_pct"], "margin": nom_margin})
            if iv_ok:
                iv_cands.append({"idx": idx, "uts_mpa": nom_vals["uts_mpa"], "ductility_pct": nom_vals["ductility_pct"], "margin": min(iv_margins) if iv_margins else 0.0})

        if nom_cands:
            rks = compute_pareto_ranks(nom_cands, ("uts_mpa", "ductility_pct"))
            for c, rk in zip(nom_cands, rks):
                c["rank"] = rk
            nom_cands.sort(key=lambda c: (c["rank"], -c["margin"]))

        if iv_cands:
            rks = compute_pareto_ranks(iv_cands, ("uts_mpa", "ductility_pct"))
            for c, rk in zip(iv_cands, rks):
                c["rank"] = rk
            iv_cands.sort(key=lambda c: (c["rank"], -c["margin"]))

        # Budget-matched random selection baseline (20 trials)
        rand_p5, rand_p10 = [], []
        for _ in range(20):
            perm = rng.permutation(len(test_df))
            rand_p5.append(float(measured_hits[perm[:5]].mean()))
            rand_p10.append(float(measured_hits[perm[:10]].mean()))

        def precision_at_k(cands: list[dict], k: int) -> float | None:
            if not cands:
                return None
            sel = cands[:k]
            return round(float(np.mean([measured_hits[c["idx"]] for c in sel])), 4)

        per_query.append(
            {
                "query_id": q["query_id"],
                "description": q["description"],
                "heldout_pool_size": int(len(test_df)),
                "measured_true_hits_in_pool": int(measured_hits.sum()),
                "measured_prevalence": round(prevalence, 4),
                "random_baseline": {
                    "precision_at_5": round(float(np.mean(rand_p5)), 4),
                    "precision_at_10": round(float(np.mean(rand_p10)), 4),
                },
                "nominal_ranking": {
                    "candidate_count": len(nom_cands),
                    "abstained": len(nom_cands) == 0,
                    "precision_at_5": precision_at_k(nom_cands, 5),
                    "precision_at_10": precision_at_k(nom_cands, 10),
                },
                "interval_screened_ranking": {
                    "candidate_count": len(iv_cands),
                    "abstained": len(iv_cands) == 0,
                    "precision_at_5": precision_at_k(iv_cands, 5),
                    "precision_at_10": precision_at_k(iv_cands, 10),
                },
            }
        )

    return {
        "heldout_pool_rows": int(len(test_df)),
        "heldout_pool_groups": int(test_df["group_id"].nunique()),
        "queries": per_query,
    }


def make_phase4_plots(
    retro: dict[str, Any],
    q1_design: dict[str, Any],
    proc_demo: dict[str, Any],
    figures_dir: Path,
) -> list[str]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    created: list[str] = []

    # 1. Retrospective Held-Out Precision@5 & Precision@10
    rows = []
    for q in retro["queries"]:
        if q["measured_true_hits_in_pool"] == 0:
            continue
        qid = q["query_id"].split("_")[0]
        rows.append({"query": qid, "method": "Random Baseline", "p5": q["random_baseline"]["precision_at_5"] * 100})
        rows.append({"query": qid, "method": "Nominal Guided", "p5": (q["nominal_ranking"]["precision_at_5"] or 0.0) * 100})
        iv_p5 = q["interval_screened_ranking"]["precision_at_5"]
        rows.append({"query": qid, "method": "Interval-Screened", "p5": (iv_p5 * 100) if iv_p5 is not None else np.nan})

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    p_df = pd.DataFrame(rows)
    sns.barplot(data=p_df, x="query", y="p5", hue="method", ax=axes[0])
    axes[0].set_ylim(0, 108)
    axes[0].set_ylabel("Measured Precision@5 (%)")
    axes[0].set_xlabel("Train-Derived Benchmark Query")
    axes[0].set_title("Retrospective Held-Out Candidate Precision@5\n(Missing bar = Interval-Screened Abstained)")

    # Candidate counts bar
    cnt_rows = []
    for q in retro["queries"]:
        qid = q["query_id"].split("_")[0]
        cnt_rows.append({"query": qid, "tier": "Nominal Matches", "count": q["nominal_ranking"]["candidate_count"]})
        cnt_rows.append({"query": qid, "tier": "Interval-Screened", "count": q["interval_screened_ranking"]["candidate_count"]})
    sns.barplot(data=pd.DataFrame(cnt_rows), x="query", y="count", hue="tier", ax=axes[1])
    axes[1].set_ylabel("Selected Held-Out Candidates (out of 274)")
    axes[1].set_xlabel("Train-Derived Benchmark Query")
    axes[1].set_title("Nominal vs. Interval-Screened Selection Counts")
    fig.tight_layout()
    p1 = figures_dir / "phase4_retrospective_benchmark.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    created.append(p1.name)

    # 2. Generative Design Pareto + Process Explorer trade-off
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.0))
    nom_alt = q1_design["nominal_alternatives"] + q1_design["near_misses"]
    if q1_design["pareto_frontier_nominal"]:
        nom_pts = q1_design["pareto_frontier_nominal"]
        obs_pts = [r for r in nom_pts if not r["is_hypothetical_unvalidated"]]
        hyp_pts = [r for r in nom_pts if r["is_hypothetical_unvalidated"]]
        if obs_pts:
            axes[0].scatter([r["ductility_pct"] for r in obs_pts], [r["uts_mpa"] for r in obs_pts], s=55, color="#2b5c8f", label="Observed Train Seed (Pareto)")
        if hyp_pts:
            axes[0].scatter([r["ductility_pct"] for r in hyp_pts], [r["uts_mpa"] for r in hyp_pts], s=55, marker="^", color="#d95f02", label="Hypothetical Perturbation (Pareto)")
    if q1_design["pareto_frontier_interval"]:
        iv_pts = sorted(q1_design["pareto_frontier_interval"], key=lambda r: r["ductility_pct"])
        axes[0].plot([r["ductility_pct"] for r in iv_pts], [r["uts_mpa"] for r in iv_pts], "g--o", linewidth=1.6, label="Interval-Screened Pareto")
    axes[0].set_xlabel("Predicted Ductility (%)")
    axes[0].set_ylabel("Predicted UTS (MPa)")
    axes[0].set_title("Q1 Inverse Design: Strength-Ductility Pareto Frontier")
    axes[0].legend(fontsize=8)

    sup = proc_demo["supported_routes"]
    par = proc_demo["pareto_optimal_routes"]
    axes[1].scatter([r["ductility_pct"] for r in sup], [r["uts_mpa"] for r in sup], s=35, color="#74a9cf", label="Supported Routes")
    par_sorted = sorted(par, key=lambda r: r["ductility_pct"])
    axes[1].plot([r["ductility_pct"] for r in par_sorted], [r["uts_mpa"] for r in par_sorted], "r-o", linewidth=1.6, label="Pareto-Optimal Routes")
    axes[1].set_xlabel("Predicted Ductility (%)")
    axes[1].set_ylabel("Predicted UTS (MPa)")
    axes[1].set_title("Process Explorer (AISI 4150H): Observed Coherent Routes\n(Model Associations, Not Causal Effects)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    p2 = figures_dir / "phase4_design_pareto_and_process.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    created.append(p2.name)

    return created


def run_phase4() -> dict[str, Any]:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(PROCESSED_DIR / "steel_primary_clean.csv")
    train_df = df[df["split"] == "train"].copy().reset_index(drop=True)
    test_df = df[df["split"] == "test"].copy().reset_index(drop=True)

    engine = SteelInferenceEngine.from_registry(REGISTRY_PATH)
    routes = get_observed_training_routes(train_df, min_count=5)
    designer = InverseAlloyDesigner(engine=engine, train_df=train_df, routes=routes)
    explorer = ProcessExplorer(engine=engine, train_df=train_df, routes=routes)

    # 1. Train-derived benchmark queries
    queries = define_train_derived_queries(train_df)

    # 2. Retrospective held-out benchmark (labels hidden during scoring)
    print("Running retrospective held-out benchmark on frozen test (n=274)...", flush=True)
    retro = run_retrospective_heldout_benchmark(engine, train_df, test_df, queries)

    # 3. Generative inverse design vs random baseline (budget=200)
    print("Running generative inverse design vs random baseline across Q1-Q5 + locked query...", flush=True)
    gen_benchmarks = []
    q1_result = None
    for q in queries:
        req = {**q, "budget": 200, "top_k": 8, "seed": RANDOM_SEED}
        res_opt = designer.search(req)
        res_sup_rand = designer.search(req, baseline_mode="supported_random")
        res_hyper = designer.search(req, baseline_mode="hypercube_ood_demo")
        if q["query_id"] == "Q1_structural_balanced":
            q1_result = res_opt
            # Determinism verification
            res_opt_repeat = designer.search(req)
            assert res_opt["search_summary"] == res_opt_repeat["search_summary"]
            assert [r["uts_mpa"] for r in res_opt["recommendations"]] == [
                r["uts_mpa"] for r in res_opt_repeat["recommendations"]
            ]

        gen_benchmarks.append(
            {
                "query_id": q["query_id"],
                "benchmark_role": q["benchmark_role"],
                "guided_search": {
                    "status": res_opt["status"],
                    "runtime_s": res_opt["runtime_seconds"],
                    **res_opt["search_summary"],
                    "pareto_interval_count": len(res_opt["pareto_frontier_interval"]),
                    "pareto_nominal_count": len(res_opt["pareto_frontier_nominal"]),
                },
                "supported_random_baseline": {
                    "status": res_sup_rand["status"],
                    "runtime_s": res_sup_rand["runtime_seconds"],
                    **res_sup_rand["search_summary"],
                },
                "hypercube_ood_demo": {
                    "status": res_hyper["status"],
                    "runtime_s": res_hyper["runtime_seconds"],
                    **res_hyper["search_summary"],
                },
            }
        )

    # Locked elements benchmark (Cr-Mo structural steel with locked C=0.40, Cr=1.00, Mo=0.20)
    locked_req = {
        "ys_min": 650.0,
        "uts_min": 850.0,
        "ductility_min": 14.0,
        "locked_elements": {"C": 0.40, "Cr": 1.00, "Mo": 0.20},
        "budget": 200,
        "top_k": 5,
        "seed": RANDOM_SEED,
    }
    locked_res = designer.search(locked_req)

    # 4. Process Explorer case study on fixed AISI 4150H composition
    s_row = test_df[test_df["record_id"] == "STEEL_0095"].iloc[0]
    fixed_chem = {el: float(s_row[el]) for el in BIRBILIS_ELEMENTS}
    proc_demo = explorer.explore(fixed_chem)

    plots = make_phase4_plots(retro, q1_result, proc_demo, FIGURES_DIR)

    report_data = {
        "coherent_observed_routes_count": len(routes),
        "train_derived_queries": queries,
        "retrospective_heldout_benchmark": retro,
        "generative_design_benchmarks": gen_benchmarks,
        "locked_element_demo_summary": {
            "request": locked_req,
            "status": locked_res["status"],
            "status_explanation": locked_res["status_explanation"],
            "search_summary": locked_res["search_summary"],
            "top_recommendation": locked_res["recommendations"][0] if locked_res["recommendations"] else None,
        },
        "process_explorer_demo": {
            "steel_record": "STEEL_0095 (AISI 4150H)",
            "routes_evaluated": proc_demo["routes_evaluated"],
            "runtime_seconds": proc_demo["runtime_seconds"],
            "tradeoff_summary": proc_demo["tradeoff_summary"],
            "pareto_optimal_routes": proc_demo["pareto_optimal_routes"],
        },
        "generated_plots": plots,
    }
    (REPORTS_DIR / "phase4_benchmark.json").write_text(json.dumps(report_data, indent=2), encoding="utf-8")

    print("Phase 4 complete.")
    for q in retro["queries"]:
        print(
            f"  Retro {q['query_id']}: pool_hits={q['measured_true_hits_in_pool']} | "
            f"Rand P@5={q['random_baseline']['precision_at_5']} | "
            f"Nom(n={q['nominal_ranking']['candidate_count']}) P@5={q['nominal_ranking']['precision_at_5']} | "
            f"Int(n={q['interval_screened_ranking']['candidate_count']}) P@5={q['interval_screened_ranking']['precision_at_5']}"
        )
    for g in gen_benchmarks:
        gs, sr, hb = g["guided_search"], g["supported_random_baseline"], g["hypercube_ood_demo"]
        print(
            f"  Gen {g['query_id']}: Guided(nom={gs['nominal_feasible_count']}, int={gs['interval_feasible_count']}, t={gs['runtime_s']}s) "
            f"| SupRand(nom={sr['nominal_feasible_count']}, int={sr['interval_feasible_count']}) "
            f"| HypercubeOOD(nom={hb['nominal_feasible_count']}, rej={hb['rejected_counts']['cluster_11_or_unsupported']})"
        )
    print(f"  Process Explorer (AISI 4150H): {proc_demo['tradeoff_summary']}")
    return report_data


if __name__ == "__main__":
    run_phase4()
