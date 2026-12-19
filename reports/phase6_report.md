# Phase 6 Report — API Integration & Interactive Research Workbench

**Date:** 2026-12-18  
**Scope:** FastAPI `/api/v1` Backend (Phase 6A), Guard Hardening, React + TypeScript + Vite + Plotly Frontend (Phases 6B–6F), Windows Launch Scripts, and End-to-End Verification. All Phase 1–5 datasets, frozen splits, trained models, and calibration artifacts were preserved unmodified.

---

## 1. Backend API & Scientific Safeguards (Phase 6A + Guard Hardening)

- **FastAPI Entrypoint & Services:** [api/main.py](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/api/main.py), [api/schemas.py](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/api/schemas.py), [api/state.py](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/api/state.py), [api/services.py](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/api/services.py), [api/sanitize.py](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/api/sanitize.py).
- **16 Verified Endpoints:** `GET /api/v1/health`, `GET /api/v1/schema/{engine}`, `GET /api/v1/presets/{engine}`, `GET /api/v1/steel/routes`, `POST /api/v1/steel/predict`, `POST /api/v1/steel/design`, `POST /api/v1/steel/process-explore`, `POST /api/v1/creep/predict`, `POST /api/v1/creep/explore`, `POST /api/v1/fatigue/predict`, `POST /api/v1/fatigue/compare`, `GET /api/v1/datasets`, `GET /api/v1/datasets/{dataset_id}/summary`, `GET /api/v1/evidence/{report}`, `GET /api/v1/evidence/figures/{figure_name}`, `POST /api/v1/export` (JSON / CSV / HTML).
- **Non-Bypassable Guards:**
  - **Fatigue Guard ([fatigue_guard.py](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/src/alloylens/durability/fatigue_guard.py), [fatigue_route_guard.json](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/artifacts/durability/fatigue_route_guard.json)):** Enforces `require_exact_template=True` uniformly on both `/fatigue/predict` and `/fatigue/compare` with zero client-side override (`extra="forbid"` rejects bypass flags with `422`), validates `{0, 1}` stage flags, blocks contradictory inactive-stage values, restricts `F2` to supplied finite inclusion descriptors (`dA, dB, dC`), and flags carburized `FAT_R01` (`limited_evidence=true`).
  - **Creep Guard ([creep_engine.py](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/src/alloylens/durability/creep_engine.py)):** Checks `temperature_k` vs. `temperature_c` mutual consistency (`<= 0.1 K`), integer cooling codes (`0..3`), `is_annealed=0` conflict rejection, and `is_gap=true` (`null` plot values) on unsupported scenario curve points.
  - **Finite JSON & Quarantine Enforcement:** Rejects literal JSON `NaN` via custom `RequestValidationError` handler, converts NumPy/non-finite outputs to `null`, redacts local filesystem paths from HTTP errors, and returns `403` on quarantined `alloys_csv`.

---

## 2. Design Studio Refinement (Post-6C Review Fix)

- **Exclusive vs. Total Nominal Counts ([inverse_design.py](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/src/alloylens/design/inverse_design.py), [DesignStudioPage.tsx](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/frontend/src/pages/DesignStudioPage.tsx)):** Added `nominal_only_feasible_count` and `nominal_only_alternatives` (`nominal_feasible_count == interval_feasible_count + nominal_only_feasible_count` — e.g., `137 = 33 + 104` on Q0) so the **Nominal-Only Exclusive** tab displays only candidates failing the interval check without duplicating Interval-Screened entries.
- **Top-K Truncation & Stale Handling:** Added explicit truncation banners when `totalCountInActiveTier > currentList.length` (e.g., `12 of 33`) and added live stale-constraint tracking (`isStale`) whenever target bounds, element locks, clusters, budget, or seed change before re-running search.

---

## 3. Complete Research Workbench Frontend (`frontend/`)

All 8 workbench pages were implemented in React 19 + TypeScript + Vite + Plotly (`plotly.js-dist-min` isolated in a dedicated Vite bundle chunk) with internal development-phase labels removed:
- **Shell & Reusable Evidence Drawer:** [App.tsx](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/frontend/src/App.tsx), [EvidenceDrawer.tsx](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/frontend/src/components/EvidenceDrawer.tsx), [StatusBadges.tsx](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/frontend/src/components/StatusBadges.tsx), [PlotlyChart.tsx](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/frontend/src/components/PlotlyChart.tsx).
- **Primary Steel Labs:** [OverviewPage.tsx](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/frontend/src/pages/OverviewPage.tsx), [PropertyLabPage.tsx](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/frontend/src/pages/PropertyLabPage.tsx), [DesignStudioPage.tsx](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/frontend/src/pages/DesignStudioPage.tsx), [ProcessExplorerPage.tsx](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/frontend/src/pages/ProcessExplorerPage.tsx).
- **Durability Labs:** [CreepLifeLabPage.tsx](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/frontend/src/pages/CreepLifeLabPage.tsx) (`°C`/`K` controls, `log10` stress-life & temperature-life plots with 90% shaded uncertainty bands and unsupported `connectgaps: false` gaps, trend check, hypothetical non-safety study horizon, Scenario A/B side-by-side comparison) and [FatigueLabPage.tsx](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/frontend/src/pages/FatigueLabPage.tsx) (`F1` default vs. validated `F2` inclusion gate, observed training recipes only, carburized limited-evidence banner, recipe bar/interval chart).
- **Analysis & Evidence:** [AlloyComparisonPage.tsx](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/frontend/src/pages/AlloyComparisonPage.tsx) (2–4 cases per compatible domain, chemistry delta table, error-bar Plotly chart, JSON/CSV/HTML export) and [EvidencePage.tsx](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/frontend/src/pages/EvidencePage.tsx) (Dataset Explorer with quarantine block + Model Evidence tables/charts/saved PNG figures).
- **Local Launch:** [launch_alloylens.ps1](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/launch_alloylens.ps1) and [README.md](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/README.md).

---

## 4. Verification Results & Limitations

- **Python Unit & API Integration Tests (`unittest discover -s tests -v`):** All **37 / 37** tests passed across Phases 1–6A.
- **Frontend Unit Tests ([App.test.tsx](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/frontend/src/__tests__/App.test.tsx) via `npm test`):** **5 / 5** tests passed.
- **Frontend TypeScript & Production Build (`tsc -b && vite build`):** Succeeded with `index-CG3dQ0ZB.js` (`362.04 kB`) and chunked `plotly` (`4,843.01 kB`).
- **Live Browser E2E Inspection (`http://127.0.0.1:5173`, `1280x800` desktop & `390x844` mobile):**
  - Verified all 8 pages, Design Studio `Q0`/`Q1` stale banner/`12 of 33` truncation/`104` exclusive nominal-only counts, Property Lab/Design Studio/Creep -> Comparison Tray (`3` steel + `1` creep), Creep A/B comparison & blocked `5% Cr` subfamily, Fatigue `F1`/`F2` & carburized warning, Dataset Explorer `cambridge_creep_taka` + quarantined `alloys_csv` `403`, Model Evidence PNG plots, and clean `390x844` mobile wrapping with **0 console errors** and **0 unexpected HTTP errors**.
  - Host-verified mobile screenshot saved at [final_step_30.png](file:///C:/Users/Vinayak%20B%20K/.gemini/antigravity/brain/f46bd181-f7d1-4777-af95-6ab0b4b73b75/browser_evidence/e7f3b0d2-2ade-4408-9aee-72d56c20f618/final_step_30.png).
- **Known Limitations Preserved in UI:**
  - Research screening tool only (never structural certification, RUL, or safety allowable).
  - Primary steel Cluster 11 (`2` groups) blocked; carburized fatigue (`has_carburizing=1`) flagged for sparse calibration/test group coverage (`1` group each); creep dataset is failure-only (no censoring indicator) and restricted to `2.25Cr` and `9–12Cr` ferritic steels under constant uniaxial stress.
