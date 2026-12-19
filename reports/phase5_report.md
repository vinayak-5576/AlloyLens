# Phase 5 Report — Material Durability Engines (Creep Rupture Life & Fatigue Resistance)

**Date:** 2026-12-18  
**Phase Status:** Complete (awaiting review before Phase 6)  
**Artifact Registry:** [durability_registry.json](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/artifacts/durability_registry.json)

---

## 0. Phase 4 Evidence Corrections Applied First

1. **Stronger Budget-Matched Random Baseline:** Added `baseline_mode="supported_random"` to [inverse_design.py](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/src/alloylens/design/inverse_design.py) sampling observed training alloy seeds and routes with unguided uniform local composition perturbations, while retaining `baseline_mode="hypercube_ood_demo"` explicitly as an 18-D uniform-box OOD demonstration (`200/200` rejected as OOD across `Q0–Q5`).
2. **Query Labeling Corrections:** Updated `Q0` in [run_phase4.py](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/scripts/run_phase4.py) and [phase4_report.md](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/reports/phase4_report.md) to `Q0_exploratory_moderate_interval_feasible` (post-hoc exploratory query) and `Q5` to `Q5_infeasible_in_search_space` (infeasible within the evaluated search space, not universally impossible).

---

## 1. Phase 5A — Creep Rupture Life Engine (`creep_rupture_v1`)

### 1.1 Source Audit, Units, Sentinels, and Physical Scope

- **Dataset:** Cleaned Cambridge MAP `taka` ferritic steel creep dataset ([creep_clean.csv](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/data/processed/creep_clean.csv)) with **2,066 records** across **154 exact-chemistry groups**, evaluated strictly on the frozen grouped split manifest (`1,455` train / `81` groups, `305` calibration / `36` groups, `306` test / `37` groups; SHA-256 `7e592db577bbe0708941e01b7f13f2761feba841dadbc084ad6391bb045b108d`).
- **Source Documentation (`Datasets/creeprupt/creeprupt.txt`):**
  - Target: Rupture lifetime in hours (modeled as `log10_lifetime_h`, converted back to hours via `10**log10_lifetime_h`). **No censoring or runout column exists** in the source documentation; predictions represent failure-only empirical screening, not survival curves, predictive maintenance, certified design life, or Remaining Useful Life (RUL).
  - Loading Inputs: Applied uniaxial creep rupture stress (`rupture_stress_mpa`, MPa; **not external pressure**) and test temperature (`temperature_k`, Kelvin; Celsius conversions handled explicitly in [creep_engine.py](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/src/alloylens/durability/creep_engine.py)).
  - Composition & Heat Treatment: 19 alloying elements in `wt.%`; normalizing and tempering temperatures (`K`), times (`h`), and cooling codes (`0=furnace`, `1=air`, `2=oil`, `3=water`).
  - **Annealing Sentinel Handling:** `1,557 / 2,066` rows have no annealing stage (`is_annealed = 0`), with `anneal_temp_k`, `anneal_time_h`, and `anneal_cooling_code` masked to `NaN` rather than treated as `0 K / 0 h`. Median imputers fit strictly inside training folds alongside `is_annealed`.

### 1.2 Physics-Guided Modeling & Grouped CV Selection

We compared 8 model families on 5-fold `StratifiedGroupKFold` over the training split (`n=1,455`, `81` groups), implemented in [creep_features.py](file:///e:/Noooo!\RVCE\Subject%20El,%20PBL\sem%203\mat%20sci\src\alloylens\durability\creep_features.py) and [creep_engine.py](file:///e:/Noooo!\RVCE\Subject%20El,%20PBL\sem%203\mat%20sci\src\alloylens\durability\creep_engine.py):

| Model Family | CV `log10 MAE` | CV `log10 RMSE` | CV `R²` | OOF Med Mult Error | OOF <= 3x (%) |
|---|---:|---:|---:|---:|---:|
| `dummy` (train mean) | `0.8254 ± 0.0199` | `1.0110 ± 0.0176` | `-0.0106` | `5.3447x` | `33.81%` |
| `empirical_stress_temp` (`Ridge`) | `0.5564 ± 0.0440` | `0.6970 ± 0.0720` | `0.5155` | `2.9307x` | `50.79%` |
| `larson_miller_linear` (`Ridge`) | `0.4655 ± 0.0509` | `0.5876 ± 0.0741` | `0.6546` | `2.4319x` | `59.18%` |
| `random_forest` | `0.3637 ± 0.0658` | `0.4902 ± 0.0847` | `0.7568` | `1.8241x` | `72.16%` |
| `extra_trees` | `0.3267 ± 0.0709` | `0.4513 ± 0.0848` | `0.7928` | `1.7022x` | `76.91%` |
| `xgboost` | `0.3675 ± 0.0575` | `0.5097 ± 0.0717` | `0.7392` | `1.8030x` | `73.20%` |
| **`lmp_residual_hybrid_et`** *(selected)* | **`0.3208 ± 0.0779`** | **`0.4423 ± 0.0910`** | **`0.7998`** | **`1.6576x`** | **`76.77%`** |
| `lmp_residual_hybrid_xgb` | `0.3542 ± 0.0547` | `0.4817 ± 0.0697` | `0.7672` | `1.7992x` | `74.98%` |

- `lmp_residual_hybrid_et` explicitly fits a Ridge Larson-Miller Parameter linear backbone (`1000/T`, `log10(stress)`, `(1000/T)*log10(stress)` + chemistry/HT terms) and trains an `ExtraTreesRegressor` (`n_estimators=200`, `max_depth=18`, `max_features=0.7`) on the log-residual, improving both `log10 RMSE` and OOF group-balanced `log10 MAE` (`0.3256`) over pure `extra_trees` (`0.3319`).

### 1.3 Frozen Test Evaluation, Subfamilies & Conformal Intervals

Evaluated once on the untouched frozen test set (`n=306`, `37` chemistry groups):

- **Overall Frozen Test (`n=306`, `37` groups):**
  - `log10 MAE = 0.3052`, `log10 RMSE = 0.4281`, `log10 R² = 0.8064`
  - `Median Multiplicative Error = 1.672x`
  - Within **2x**: `60.78%` | Within **3x**: `80.39%` | Within **10x**: `96.41%`
  - Group-balanced (`37` groups): `log10 MAE = 0.3379`, `log10 RMSE = 0.3877`
- **Subfamily Breakdown:**
  - `2.25Cr_low_alloy` (`n=63`, `3` groups): `log10 MAE = 0.2170`, `log10 RMSE = 0.2796`, `R² = 0.9101`, `MedMult = 1.4607x`, within 3x = `88.89%`, within 10x = `100.0%`
  - `9_to_12Cr_ferritic_martensitic` (`n=243`, `34` groups): `log10 MAE = 0.3281`, `log10 RMSE = 0.4588`, `R² = 0.7483`, `MedMult = 1.7105x`, within 3x = `78.19%`, within 10x = `95.47%`
  - `other_Cr_transitional` (only `1` chemistry group in training, `0` in cal/test): **explicitly blocked** by `CreepApplicabilityDomain`.
- **90% Conformal Calibration (Calibration Split: `n=305`, `36` groups):**
  - `row_wise`: half-width `±0.9653` in `log10(h)` (`9.233x` factor) -> Test row coverage `96.08%`, group-mean `93.51%`, group-simultaneous `83.78%`.
  - **`group_weighted`** *(selected)*: half-width **`±1.1145` in `log10(h)`** (**`13.018x`** multiplicative factor `[pred / 13.018, pred * 13.018]`) -> Test row coverage **`97.06%`**, group-mean **`96.08%`**, group-simultaneous `86.49%`.
  - `group_max`: half-width `±1.8329` (`68.063x` factor) -> Test row coverage `100.0%`.
  - *Coverage Limitation:* Nominal 90% coverage holds only under exchangeability of chemistry groups within supported ferritic domains and does **not** hold under novel alloy distribution shifts or stress/temperature extrapolation.

### 1.4 Creep Applicability Domain & Scenario Explorer

- `CreepApplicabilityDomain` checks: (1) supported steel subfamily (`2.25Cr_low_alloy` or `9_to_12Cr_ferritic_martensitic`), (2) chemistry $L_\infty$ distance to training alloys, (3) joint standardized `(rupture_stress_mpa, temperature_k)` distance and 2D convex hull / bounding check within subfamily, and (4) heat-treatment distance.
- Across frozen test (`n=306`), counts are: **`230` supported**, **`63` low_support**, and **`13` unsupported** (not reused from tensile thresholds).
- `CreepScenarioExplorer` (`CREEP_0720`, measured `67.0 h`): across 10 stress levels and 8 temperature levels within subfamily bounds, produced **`0` monotonicity violations** out of `9` supported stress steps and `4` supported temperature steps (`stress_curve_len = 10`, `temp_curve_len = 8`), while tagging boundary extrapolations.
- Plot saved to [phase5_creep_evaluation.png](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/reports/figures/phase5_creep_evaluation.png).

---

## 2. Phase 5B — Fatigue Resistance Engine (`fatigue_F1` & `fatigue_F2`)

### 2.1 Verification of Target, Loading Protocol & Units

Verified against `Datasets/Fatigue/fatigue_data.csv` and Agrawal & Choudhary (2014) / NIMS MatNavi metadata:
- **Target:** Rotating-bending fatigue strength at **$10^7$ cycles** (`fatigue_strength_mpa`, MPa; range `225–1190 MPa`). This is an endurance stress threshold, **NOT S-N cycle life or structural component lifetime**.
- **Loading & Cleaning Rules Preserved:** `Sl. No.` (`sl_no`) explicitly blocked by `FATIGUE_FORBIDDEN_COLS`; inactive heat-treatment placeholders (`30 °C` / `0 min`) masked to `NaN / 0` via stage flags (`has_through_hardening`, `has_carburizing`, `has_diffusion`, `has_tempering`).
- **Frozen Grouped Splits:** `437` rows (`155` chemistry groups): `307` train (`103` groups), `65` calibration (`26` groups), `65` test (`26` groups).

### 2.2 Dual Feature Sets & Grouped CV Comparison

| Feature Set | Best Model | CV `MAE (MPa)` | CV `RMSE (MPa)` | CV `R²` |
|---|---|---:|---:|---:|
| **`F1_process_design`** *(chemistry + process + RedRatio; no inclusions)* | **`random_forest`** | `25.41 ± 6.31` | `37.55 ± 9.30` | `0.9596 ± 0.0155` |
| **`F2_enhanced_inclusions`** *(`F1 + dA, dB, dC`)* | **`random_forest`** | `25.24 ± 6.10` | `37.37 ± 8.40` | `0.9597 ± 0.0143` |

*(For reference on `F1`: `dummy` RMSE `190.13 MPa`, `ridge` `42.88 MPa` (`R²=0.9481`), `extra_trees` `37.59 MPa`, `xgboost` `40.28 MPa`.)*

### 2.3 Frozen Test Evaluation & Process Comparison

- **`fatigue_F1_process_design_v1` (Test `n=65`, `26` groups):**
  - `MAE = 24.60 MPa`, `RMSE = 37.78 MPa`, `R² = 0.9503`
  - 90% Group-Weighted Conformal Half-Width (`cal n=65`, `26` groups): **`±125.72 MPa`** (`row_wise = ±106.75 MPa`), Test row coverage **`98.46%`**, group coverage **`96.15%`**.
- **`fatigue_F2_enhanced_inclusions_v1` (Test `n=65`, `26` groups):**
  - `MAE = 24.31 MPa`, `RMSE = 37.11 MPa`, `R² = 0.9521`
  - 90% Group-Weighted Conformal Half-Width (`cal n=65`, `26` groups): **`±120.11 MPa`** (`row_wise = ±93.91 MPa`), Test row coverage **`98.46%`**, group coverage **`96.15%`**.
- **Process Comparison Demo (`FAT_0000`, measured `232.0 MPa`):**
  - Untreated (`all flags = 0`): **`241.07 MPa`** (`[115.35, 366.79] MPa`, `supported`)
  - Through-hardened + Tempered (`TT = 550 °C`): **`383.60 MPa`** (`[257.88, 509.32] MPa`, `supported`)
  - Carburized + Diffused + Tempered (`TT = 160 °C`): **`882.88 MPa`** (`[757.16, 1008.60] MPa`, `supported`) — note `has_carburizing=1` has only `1` group each in calibration and test.
- Plot saved to [phase5_fatigue_evaluation.png](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/reports/figures/phase5_fatigue_evaluation.png).

---

## 3. Deliverables & Verification Summary

- Modules: [creep_features.py](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/src/alloylens/durability/creep_features.py), [creep_engine.py](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/src/alloylens/durability/creep_engine.py), [fatigue_engine.py](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/src/alloylens/durability/fatigue_engine.py), [registry.py](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/src/alloylens/durability/registry.py).
- Artifacts & JSONs: [durability_registry.json](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/artifacts/durability_registry.json), [phase5_creep_evaluation.json](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/reports/phase5_creep_evaluation.json), [phase5_fatigue_evaluation.json](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/reports/phase5_fatigue_evaluation.json).
- Automated Test Suite: All Phase 1–5 unit tests in `tests/` (`30` tests total).
