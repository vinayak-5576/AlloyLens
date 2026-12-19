# AlloyLens — Phase 4 Completion Report (Inverse Alloy Design & Process Explorer)

**Date:** 2026-12-18  
**Scope:** Constrained multi-objective Inverse Alloy Design Engine, uncertainty-aware screening, coherent Process Explorer, and retrospective held-out candidate benchmarking. All Phase 1 splits, Phase 2 models, and Phase 3 calibration/registry artifacts were preserved unchanged.

---

## 1. Architecture & Modules Created

- [engine.py](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/src/alloylens/inference/engine.py) & [applicability.py](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/src/alloylens/inference/applicability.py) — added `assess_batch` and `predict_batch` preserving identical validation, applicability, and physical-validity checks while deferring local explanations solely to selected top-K candidates.
- [routes.py](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/src/alloylens/design/routes.py) — extracts **37 coherent non-Cluster-11 processing routes** (`train_count >= 5`) from `train`.
- [pareto.py](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/src/alloylens/design/pareto.py) — exact non-dominated sorting (`compute_pareto_ranks`).
- [inverse_design.py](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/src/alloylens/design/inverse_design.py) — `InverseAlloyDesigner` supporting min/max targets, locked elements, element bounds, Fe balance (`100 - sum(others)`), observed training seeds + bounded local perturbations, and strict distinction between `interval_screened_matches`, `nominal_matches`, and `near_misses`.
- [process_explorer.py](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/src/alloylens/design/process_explorer.py) — `ProcessExplorer` evaluating coherent observed training routes at fixed composition (`0.076s` runtime for 37 routes), Pareto frontier, and strength–ductility trade-off summary.

---

## 2. Retrospective Held-Out Candidate Pool Benchmark (`test`, `n=274`, `56` Groups)

Benchmark queries were defined from `train` quantiles **before** inspecting held-out labels; measured `test` properties were revealed only after ranking/selection.

| Query (Train-Derived) | True Pool Hits | Random Baseline P@5 / P@10 | Nominal Guided Count (P@5 / P@10) | Interval-Screened Count (P@5 / P@10) |
|---|---:|---|---|---|
| `Q0_exploratory_moderate_interval_feasible` *(exploratory)* (`YS>=350, UTS>=500, Duc>=10%`) | 211 / 274 | `0.75` / `0.74` | `161` (**`1.00` / `1.00`**) | `22` (**`1.00` / `1.00`**) |
| `Q1_structural_balanced` (`YS>=400, UTS>=585, Duc>=18%`) | 77 / 274 | `0.21` / `0.23` | `50` (**`0.80` / `0.70`**) | `0` *(Abstained)* |
| `Q2_high_strength_structural` (`YS>=779, UTS>=979, Duc>=12%`) | 59 / 274 | `0.29` / `0.265` | `74` (**`1.00` / `1.00`**) | `0` *(Abstained)* |
| `Q3_high_ductility_formable` (`UTS>=450, Duc>=24%`) | 39 / 274 | `0.15` / `0.13` | `10` (**`0.80` / `0.90`**) | `0` *(Abstained)* |
| `Q4_ultra_high_strength` (`YS>=1021, UTS>=1227, Duc>=10%`) | 9 / 274 | `0.01` / `0.035` | `0` *(Abstained)* | `0` *(Abstained)* |
| `Q5_infeasible_in_search_space` *(infeasible in evaluated space)* (`UTS>=1600, Duc>=35%`) | 0 / 274 | `0.00` / `0.00` | `0` *(Abstained)* | `0` *(Abstained)* |

**Key scientific takeaway:**
- On `Q0` (post-hoc exploratory query), both nominal and conservative interval-screened rankings achieve **100% precision@5 and @10** (`1.00` vs `0.75` random).
- On `Q1–Q3`, nominal ranking lifts Precision@5 by **3.4× to 5.3×** over random retrieval (`0.80–1.00` vs `0.15–0.29`). Meanwhile, conservative interval screening (`±289.5 MPa YS`, `±237.6 MPa UTS`, `±8.61% Ductility`) honestly **abstains (`0` candidates)** because requiring lower interval bounds to clear both strength AND median-to-high ductility simultaneously exceeds the calibrated uncertainty margin. Intervals were never shrunk to force results.
- `Q5_infeasible_in_search_space` represents a target infeasible within the evaluated steel search space and domain constraints, not a claim of universal impossibility across untested alloys.

---

## 3. Generative Search vs. Budget-Matched Baselines (`budget=200`, `seed=42`)

| Query | Guided Search (`observed seeds + bounded perturbations`) | Supported Observed-Seed Random (`budget=200`) | Random Bounded Hypercube OOD Demo (`budget=200`) |
|---|---|---|---|
| `Q0_exploratory_moderate_interval_feasible` | `153` nominal, **`33` interval**, `1.14s` | `116` nominal, `9` interval (`60` low-support), `1.03s` | `0` (`200/200` OOD `unsupported`) |
| `Q1_structural_balanced` | `88` nominal (`16` Pareto), `0` interval, `1.05s` | `39` nominal, `0` interval, `1.11s` | `0` (`200/200` OOD `unsupported`) |
| `Q2_high_strength_structural` | `68` nominal (`10` Pareto), `0` interval, `1.35s` | `23` nominal, `0` interval, `1.01s` | `0` (`200/200` OOD `unsupported`) |
| `Q3_high_ductility_formable` | `50` nominal (`8` Pareto), `0` interval, `1.32s` | `17` nominal, `0` interval, `1.22s` | `0` (`200/200` OOD `unsupported`) |
| `Q4_ultra_high_strength` | `7` nominal, `0` interval, `1.06s` | `2` nominal, `0` interval, `0.40s` | `0` (`200/200` OOD `unsupported`) |
| `Q5_infeasible_in_search_space` | `0` nominal, `0` interval (`0.21s`, clean zero-match) | `0` nominal, `0` interval, `0.15s` | `0` (`200/200` OOD `unsupported`) |

- **Locked-element Cr-Mo query (`C=0.40, Cr=1.00, Mo=0.20`, `YS>=650, UTS>=850, Duc>=14%`):** `85` valid supported candidates (`113` low-support filtered out), **`47` nominal matches**, top recommendation `Cluster 6 (Oil Q&T)` with `YS=909.5 MPa`, `UTS=1,061.1 MPa`, `Ductility=18.82%`, `Fe=97.08 wt.%` (explicitly marked `is_hypothetical_unvalidated=True`).
- **Baseline Insights:** Against a fair budget-matched `supported_random` baseline seeded from observed steels (`140/200` supported vs `170–178/200` for guided search), guided optimization produces **1.3× to 3.7× more feasible candidates** (`Q0–Q4`, and `33` vs `9` interval-screened matches on `Q0`). Separately, the uniform 18-element `[train_min, train_max]` hypercube baseline serves as an OOD demonstration (`200/200` rejected as `unsupported` with `L_inf > 1.606 wt.%`).

---

## 4. Process Explorer Case Study (`STEEL_0095`, `AISI 4150H Steel`)

Evaluated across **37 coherent observed training routes** in `0.076s` (`23` supported, `13` low-support, `1` unsupported/invalid, `0` Cluster 11):
- **Trade-off span across supported routes:** `YS` span `728.49 MPa`, `UTS` span `600.03 MPa`, `Ductility` span `10.37%` (`r = -0.265` between UTS and ductility).
- **8 Pareto-optimal supported routes** ranging from `R21` (`Cluster 7, Annealed furnace-cooled`: `UTS = 675.6 MPa`, `Ductility = 21.75%`) to `R14` (`Cluster 0, Carburized & tempered`: `UTS = 1,275.6 MPa`, `Ductility = 15.79%`).
- Explicitly labeled as **model-based associations across observed training routes, not causal experimental effects**.

---

## 5. Artifacts, Plots & Verification

- **Benchmark Artifact:** [phase4_benchmark.json](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/reports/phase4_benchmark.json)
- **Plots:** [phase4_retrospective_benchmark.png](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/reports/figures/phase4_retrospective_benchmark.png), [phase4_design_pareto_and_process.png](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/reports/figures/phase4_design_pareto_and_process.png)
- **Automated Tests:** `24 / 24` tests in `tests/test_phase1_data.py`, `tests/test_phase2_models.py`, `tests/test_phase3_inference.py`, and [test_phase4_design.py](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/tests/test_phase4_design.py) passed (`3.264s`).
