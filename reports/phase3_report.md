# AlloyLens — Phase 3 Completion Report (Trustworthy Inference, Calibration & Registry)

**Date:** 2026-12-18  
**Scope:** Split-conformal uncertainty calibration on the untouched calibration partition (`n=268`, `54` groups), train-only applicability/OOD detection, physical validity checks, local & global explainability, trusted model registry, and shared inference engine. Frozen Phase 2 E3 models and Phase 1 splits were preserved unchanged.

---

## 1. Split-Conformal Prediction Intervals (90% Nominal, `alpha = 0.10`)

Calibrated strictly on `calibration` (`n=268`, `54` connected groups across Clusters `0–10`; Cluster `11` has `0` calibration records) and evaluated once on frozen `test` (`n=274`, `56` groups).

### Method Comparison (`row_wise` vs. `group_weighted` vs. `group_max`)

| Target | Method | Half-Width (±) | Full Width | Test Row Cov (%) | Test Group-Mean Cov (%) | Test Simultaneous Group Cov (%) |
|---|---|---:|---:|---:|---:|---:|
| **ys_mpa** | `row_wise` | 290.54 MPa | 581.08 MPa | 88.32% | 86.77% | 71.43% |
| | **`group_weighted` (Selected)** | **289.53 MPa** | **579.07 MPa** | **88.32%** | **86.77%** | **71.43%** |
| | `group_max` | 504.42 MPa | 1,008.84 MPa | 98.18% | 97.52% | 92.86% |
| **uts_mpa** | `row_wise` | 242.23 MPa | 484.45 MPa | 90.88% | 89.77% | 76.79% |
| | **`group_weighted` (Selected)** | **237.56 MPa** | **475.11 MPa** | **90.15%** | **89.45%** | **75.00%** |
| | `group_max` | 710.13 MPa | 1,420.26 MPa | 99.27% | 98.21% | 98.21% |
| **ductility_pct** | `row_wise` | 7.61% | 15.22% | 94.53% | 90.62% | 85.71% |
| | **`group_weighted` (Selected)** | **8.61%** | **17.23%** | **96.72%** | **93.35%** | **89.29%** |
| | `group_max` | 12.43% | 24.87% | 98.91% | 95.83% | 94.64% |

- **Justification of `group_weighted`:** Calibration groups contain `1` to `48` rows/group. Row-wise conformal violates within-group exchangeability by overweighting large groups (for ductility, small groups have larger residuals so `group_weighted` widens from `7.61%` to `8.61%`, improving group-mean coverage from `90.62%` to `93.35%`). Conversely, `group_max` targets simultaneous coverage across all treatments of an unseen grade and is inflated by single extreme group residuals (`±710.1 MPa` for UTS). `group_weighted` weights each calibration group equally (`1/n_g` per row with `(G+1)/G` adjustment), giving practical engineering intervals near 90% group-mean coverage.
- **Coverage Under Distribution Shift (Why Nominal 90% Is Not Guaranteed):**
  - `ys_mpa` (`group_weighted`): test row coverage is **93.55%** for Near (`<= 0.05 wt.%`, `n=62`) and **89.42%** for Moderate (`0.05–0.25 wt.%`, `n=189`), dropping sharply to **65.22%** (`63.89%` group-mean) for Distant (`> 0.25 wt.%`, `n=23`, `12` groups).
  - `uts_mpa` (`group_weighted`): drops from **93.55%** (Near) and **90.48%** (Moderate) to **78.26%** (`72.22%` group-mean) on Distant (`> 0.25 wt.%`).
  - `ductility_pct` (`group_weighted`): drops from **98.39%** (Near) and **97.35%** (Moderate) to **86.96%** (`80.56%` group-mean) on Distant.
  - Split-conformal coverage holds only under exchangeability/in-domain support and degrades under covariate shift.

---

## 2. Train-Calibrated Applicability & OOD Detection

All bounds and distance thresholds were derived **strictly from `train` (`n=1,400`, `102` groups)** via leave-one-group-out (LOGO) nearest-other-group $L_\infty$ distances (wt.%):
- Overall $L_\infty$: `q90 = 0.258 wt.%` (`low_support`), `q99 = 1.6058 wt.%` (`unsupported`).
- Joint same-cluster $L_\infty$: `q90 = 0.350 wt.%` (`low_support`), `q99 = 5.120 wt.%` (`unsupported`).
- Hard domain gates: `Fe >= 50.0 wt.%`, composition sum in `[98.5, 101.5] wt.%`, and **`cluster_id == 11` blocked** (`2` connected groups, `0` calibration records).

### Unbiased Error Stratification on Frozen Test (No Threshold Tuning on Test)
- **`supported` (`n=203`):** YS MAE `111.63 MPa`, UTS MAE `101.16 MPa`, Ductility MAE `2.49%`
- **`low_support` (`n=62`):** YS MAE `150.81 MPa`, UTS MAE `164.35 MPa`, Ductility MAE `3.55%`
- **`unsupported` (`n=9`):** YS MAE `287.57 MPa`, UTS MAE `163.33 MPa`, Ductility MAE `9.57%`

*(On `calibration`: `134` supported, `126` low_support, `8` unsupported.)*

---

## 3. Physical Validity, Cluster 11 Blocking & Input Validation

- Raw predictions are **never silently clipped or reordered**.
- `Cluster 11` (`ASTM A678 Steel` in frozen test) triggers `status='blocked_unsupported'`, `reliable_inference_allowed=False`, `calibrated_interval_90=None`, and preserves the raw violation (`YS = 676.82 > UTS = 650.87 MPa`) with explicit warning.
- Invalid or contradictory inputs (negative elements, invalid mass balance, unknown `cluster_id`, or contradictions like `Cluster 6` Oil Q&T with `quench_medium='water'`) raise `InputValidationError` before model execution.

---

## 4. Global & Local Explainability (Rolled Up to Original Inputs)

- **Methods:** Exact tree-path decomposition (`ExtraTreesRegressor` for YS and UTS) and native exact TreeSHAP (`XGBRegressor` for Ductility), verified to satisfy `additivity_residual < 1e-4` and aggregated over one-hot categories back to original chemistry, processing, and descriptor inputs.
- **Global Category Importance Shares on Train:**
  - `ys_mpa`: Processing `51.65%`, Descriptors `24.56%`, Chemistry `23.78%` (top: `route_tempered` `22.86%`, `cluster_id` `7.04%`, `quench_medium` `6.26%`, `Si` `4.57%`).
  - `uts_mpa`: Processing `49.89%`, Descriptors `26.85%`, Chemistry `23.27%` (top: `route_tempered` `11.11%`, `cluster_id` `8.13%`, `quench_medium` `6.79%`, `route_quenched` `4.87%`).
  - `ductility_pct`: Processing `45.03%`, Descriptors `35.74%`, Chemistry `19.21%` (top: `route_cold_worked` `13.27%`, `cluster_id` `12.60%`, `Fe` `11.65%`, `ce_iiw_wt_pct` `8.19%`).
- All outputs include explicit association-not-causation disclaimers.

---

## 5. Registry, Scenario Checks & Verification

- **Registry & Engine:** [registry.json](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/artifacts/registry.json), [applicability_domain.json](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/artifacts/applicability_domain.json), [engine.py](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/src/alloylens/inference/engine.py) (`SHA-256` verified on load; max offline vs. engine rounding diff `< 0.0005` across all 274 test rows).
- **Scenarios Verified ([phase3_evaluation.json](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/reports/phase3_evaluation.json)):**
  - Supported test steel (`STEEL_0095`, `AISI 4150H`, Cluster 6): `status='ok'`, `applicability='supported'`, nearest ref `AISI 4140H` (`0.10 wt.%`), `additivity_residual=0.0`, calibrated 90% intervals returned.
  - Blocked Cluster 11 (`STEEL_1249`, `ASTM A678`): `blocked_unsupported`, interval suppressed, `YS > UTS` flagged unclipped.
  - Unfamiliar Maraging + Cluster 6 (`Fe=69, Ni=18, Co=8, Mo=4`): caught by joint same-cluster distance (`26.70 wt.% > 5.12 wt.%`) -> `blocked_unsupported`.
  - Non-steel Cu alloy (`Fe=5, Cu=95`): `blocked_unsupported` (`Fe < 50 wt.%`).
  - Negative carbon (`C=-0.2`) & contradictory processing (`Cluster 6 + water`): rejected with `InputValidationError`.
- **Plots:** [phase3_conformal_coverage.png](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/reports/figures/phase3_conformal_coverage.png), [phase3_global_explanations.png](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/reports/figures/phase3_global_explanations.png), [phase3_ood_error_stratification.png](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/reports/figures/phase3_ood_error_stratification.png).
