# AlloyLens — Project Status

Last updated: 2026-12-18

## Phase Gate Progress

- [x] **Phase 0 — Data Audit**
  - [x] Dedicated Python 3.15 `.venv` + `requirements.txt`.
  - [x] Raw SHA-256 manifest (`data/manifests/datasets.csv`), `field_dictionary.json`, `supported_domain.json`, `data_quality.json`, `data_audit.md`.
- [x] **Phase 1 — Clean Pipeline, EDA & Frozen Grouped Splits**
  - [x] Primary steel cleaned (`1,942` valid rows, `212` connected groups), creep (`2,066` rows, `154` groups), fatigue (`437` rows, `155` groups), Matminer aux (`312` rows).
  - [x] Frozen split manifests (`data/manifests/splits/`), `feature_dictionary.json`, EDA plots, `8 / 8` Phase 1 tests passing.
- [x] **Phase 2 — Core ML (P0 Primary Steel Engine)**
  - [x] Verified Devraju/Birbilis et al. (2026) unsupervised NLP clustering used zero target properties.
  - [x] E1/E2/E3 ablations on 5-fold `StratifiedGroupKFold`, frozen test evaluation (`n=274`), near-chem sensitivity, `docs/MODEL_CARDS.md`, `reports/phase2_report.md`, `12 / 12` tests passing.
- [x] **Phase 3 — Trustworthy Inference, Calibration & Model Registry**
  - [x] 90% split-conformal calibration on untouched `calibration` (`n=268`, `54` groups), train-only Applicability Domain (`artifacts/applicability_domain.json`), exact rolled-up local/global explanations, SHA-256-verified `artifacts/registry.json`, `reports/phase3_report.md`, `18 / 18` tests passing.
- [x] **Phase 4 — Inverse Alloy Design & Process Explorer** *(Approved; Phase 4 evidence corrections applied)*
  - [x] Batch inference (`predict_batch`, `assess_batch`), coherent observed route catalog (`37` non-C11 routes), exact Pareto sorting (`src/alloylens/design/`).
  - [x] Uncertainty-aware `InverseAlloyDesigner` (observed seeds + bounded perturbations, locked elements, Fe balance, strict interval vs nominal vs near-miss screening, zero-match abstention), plus budget-matched `supported_random` baseline alongside 18-D hypercube OOD demonstration.
  - [x] `ProcessExplorer` (coherent route comparisons, strength–ductility trade-offs, Pareto-optimal routes, association disclaimer).
  - [x] Retrospective held-out benchmark (`reports/phase4_benchmark.json`), `reports/phase4_report.md`, 2 plots, `24 / 24` Phase 1–4 tests passing, with `Q0` labeled exploratory and `Q5` labeled infeasible within the evaluated search space.
- [x] **Phase 5 — Durability Engines (Creep / Fatigue)** *(Approved; subject to Phase 6 blueprint safeguards)*
  - [x] **Phase 5A Creep Rupture Life (`creep_rupture_v1`):** `2,066` rows (`154` groups), frozen splits (`1,455 / 305 / 306`), 8-model CV benchmark led by physics-guided `lmp_residual_hybrid_et` (`log10 RMSE = 0.4281`, `R² = 0.8064`, `MedMult = 1.672x`, within 3x `80.39%` on frozen test), 90% group-weighted conformal intervals (`±1.1145` log10 / `13.018x`, test coverage `97.06%`), creep-specific `CreepApplicabilityDomain`, and `CreepScenarioExplorer`.
  - [x] **Phase 5B Fatigue Strength (`fatigue_F1_process_design_v1` & `fatigue_F2_enhanced_inclusions_v1`):** Verified NIMS `10^7`-cycle rotating-bending strength (MPa); `437` rows (`155` groups, `307 / 65 / 65`); `RandomForest` selected (`F1` test `MAE = 24.60 MPa`, `R² = 0.9503`; `F2` test `MAE = 24.31 MPa`, `R² = 0.9521`; 90% GW coverage `98.46%`).
  - [x] Independent durability registry ([durability_registry.json](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/artifacts/durability_registry.json)), [phase5_report.md](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/reports/phase5_report.md), updated [MODEL_CARDS.md](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/docs/MODEL_CARDS.md), and automated Phase 5 tests.
- [x] **Phase 6 — API & Dashboard Integration** *(Completed; awaiting review before Phase 7)*
  - [x] **Phase 6A — FastAPI Backend & Integration Guards:** `/api/v1` router (`16` routes across health, schema, presets, steel predict/design/process-explore/routes, creep predict/explore, guarded fatigue predict/compare, dataset summary/quarantine, evidence/figures, JSON/CSV/HTML export), server-enforced train-only `FatigueRouteConditionGuard` ([fatigue_route_guard.json](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/artifacts/durability/fatigue_route_guard.json)) with zero client-side bypass, Creep unit/gap guards, [API_REFERENCE.md](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/docs/API_REFERENCE.md), and [test_phase6a_api.py](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/tests/test_phase6a_api.py).
  - [x] **Phase 6B–6F — Full React + TypeScript + Vite + Plotly Workbench:** All 8 pages live (`Overview`, `Property Lab`, `Design Studio` with exclusive nominal-only counts/top-K/stale handling, `Process Explorer`, `Creep Life Lab` with log10 gap-safe curves & A/B compare, `Fatigue Lab` with F1/F2 & carburized guard, `Alloy Comparison` tray with domain isolation & JSON/CSV/HTML export, and `Data & Model Evidence`), internal phase clutter removed, [launch_alloylens.ps1](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/launch_alloylens.ps1), [README.md](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/README.md), [phase6_report.md](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/reports/phase6_report.md), `37/37` Python + `5/5` Vitest tests, Vite build, and desktop/mobile live browser E2E verification.
- [x] **Phase 7 — Final Verification & Academic Evidence** *(Verified & Release-Ready)*
  - [x] Immutable `submittedRun` snapshots, `isStale` action locks, and `requestIdRef` async race guards across all interactive modules, plus Vitest regression tests (`6/6` passing).
  - [x] Visual polish (`PlotlyChart` / `EvidencePage` margin/label cleanup, offline local typography without external CDN fonts).
  - [x] Hardened [launch_alloylens.ps1](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/launch_alloylens.ps1) (`-CheckOnly`, `-SmokeTest`, `-OpenBrowser`) with `.venv`/registry/port/HTTP readiness checks verified cleanly from cold start.
  - [x] Full academic evidence package ([phase7_final_report.md](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/reports/phase7_final_report.md)) and faculty demonstration script ([DEMO_GUIDE.md](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/docs/DEMO_GUIDE.md)), alongside full post-edit test/build verification (`37/37` Python + `6/6` Vitest + `vite build` + live desktop/mobile browser audit).
