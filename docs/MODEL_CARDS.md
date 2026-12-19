# AlloyLens — Model Cards (Phase 2)

Last updated: 2026-12-17

---

## 1. `steel_ys_v1` — Steel Yield Strength Predictor

- **Target & Unit:** Yield strength (`ys_mpa`, MPa)
- **Model Family & Feature Set:** `ExtraTreesRegressor` (`n_estimators=200`, `max_depth=16`, `min_samples_leaf=3`, `max_features=0.6`) on **E3** (18 elements wt.% + verified processing cluster/routes + 14 deterministic materials-science descriptors).
- **Artifact:** [steel_ys_mpa_v1.joblib](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/artifacts/models/steel_ys_mpa_v1.joblib) | [steel_ys_mpa_v1_meta.json](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/artifacts/models/steel_ys_mpa_v1_meta.json)
- **Training Data:** `birbilis_steel_2025` frozen `train` split (`n=1,400`, `102` connected grade-chemistry groups). `calibration` (`n=268`) preserved untouched for Phase 3.
- **5-Fold Grouped CV (Train):** `MAE = 104.81 ± 18.93 MPa`, `RMSE = 159.27 ± 25.09 MPa`, `R² = 0.725 ± 0.051`
- **Frozen Test Evaluation (`n=274`, `56` groups):**
  - Overall: `MAE = 126.28 MPa`, `RMSE = 178.89 MPa`, `R² = 0.605`
  - Near (`<= 0.05 wt.%`, `n=62`): `MAE = 111.14 MPa`, `R² = 0.666` | Moderate (`0.05–0.25 wt.%`, `n=189`): `MAE = 117.64 MPa`, `R² = 0.654` | Distant (`> 0.25 wt.%`, `n=23`): `MAE = 238.05 MPa`, `R² = 0.296`
- **Known Limitations:** Cluster 11 has only 2 connected groups across the dataset (0 in calibration) and is insufficiently supported; `2/274` test rows (both Cluster 11 `ASTM A678`) yielded `ys_pred > uts_pred` without clipping; accuracy drops sharply beyond `0.25 wt.%` distance from training compositions.

---

## 2. `steel_uts_v1` — Steel Ultimate Tensile Strength Predictor

- **Target & Unit:** Ultimate tensile strength (`uts_mpa`, MPa)
- **Model Family & Feature Set:** `ExtraTreesRegressor` (`n_estimators=200`, `max_depth=16`, `min_samples_leaf=1`, `max_features="sqrt"`) on **E3**.
- **Artifact:** [steel_uts_mpa_v1.joblib](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/artifacts/models/steel_uts_mpa_v1.joblib) | [steel_uts_mpa_v1_meta.json](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/artifacts/models/steel_uts_mpa_v1_meta.json)
- **5-Fold Grouped CV (Train):** `MAE = 98.24 ± 14.32 MPa`, `RMSE = 149.49 ± 19.00 MPa`, `R² = 0.771 ± 0.029`
- **Frozen Test Evaluation (`n=274`, `56` groups):**
  - Overall: `MAE = 117.50 MPa`, `RMSE = 169.58 MPa`, `R² = 0.674`
  - Near (`<= 0.05 wt.%`, `n=62`): `MAE = 92.31 MPa`, `R² = 0.802` | Moderate (`0.05–0.25 wt.%`, `n=189`): `MAE = 114.97 MPa`, `R² = 0.698` | Distant (`> 0.25 wt.%`, `n=23`): `MAE = 206.23 MPa`, `R² = 0.460`
- **Known Limitations:** Same domain boundaries and Cluster 11 warning as `steel_ys_v1`; independent model (does not enforce joint `UTS >= YS` constraint).

---

## 3. `steel_ductility_v1` — Steel Ductility Predictor

- **Target & Unit:** Ductility / elongation (`ductility_pct`, %)
- **Model Family & Feature Set:** `XGBRegressor` (`n_estimators=300`, `max_depth=4`, `learning_rate=0.08`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_lambda=5.0`) on **E3**.
- **Artifact:** [steel_ductility_pct_v1.joblib](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/artifacts/models/steel_ductility_pct_v1.joblib) | [steel_ductility_pct_v1_meta.json](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/artifacts/models/steel_ductility_pct_v1_meta.json)
- **5-Fold Grouped CV (Train):** `MAE = 2.56 ± 0.19%`, `RMSE = 3.43 ± 0.36%`, `R² = 0.664 ± 0.094`
- **Frozen Test Evaluation (`n=274`, `56` groups):**
  - Overall: `MAE = 2.96%`, `RMSE = 4.07%`, `R² = 0.568`
  - Near (`<= 0.05 wt.%`, `n=62`): `MAE = 2.43%`, `R² = 0.672` | Moderate (`0.05–0.25 wt.%`, `n=189`): `MAE = 2.80%`, `R² = 0.685` | Distant (`> 0.25 wt.%`, `n=23`): `MAE = 5.73%`, `R² = -1.778`
- **Known Limitations:** Ductility depends strongly on unrecorded specimen geometry, inclusion cleanliness, and exact tempering time/temperature; high error on distant compositions (`> 0.25 wt.%`).

---

## 4. `creep_rupture_v1` — Ferritic Steel Creep Rupture Life Engine

- **Target & Unit:** `log10(lifetime_h)` converted back to rupture hours (`10**log10_lifetime_h`).
- **Dataset & Frozen Splits:** Cambridge MAP `taka` (`2,066` rows, `154` chemistry groups; `1,455` train / `305` calibration / `306` test).
- **Model Family:** `LMPResidualHybridRegressor` (`lmp_residual_hybrid_et`, `alpha=1.0`, `ExtraTreesRegressor(n_estimators=200, max_depth=18, max_features=0.7, min_samples_leaf=1)` fitting residuals over a linear Larson-Miller relationship).
- **Artifact:** [creep_rupture_v1.joblib](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/artifacts/durability/creep_rupture_v1.joblib) | [durability_registry.json](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/artifacts/durability_registry.json)
- **5-Fold Grouped CV (Train, `n=1,455`, `81` groups):** `log10 MAE = 0.3208 ± 0.0779`, `log10 RMSE = 0.4423 ± 0.0910`, `R² = 0.7998 ± 0.0742` (`OOF MedMult = 1.6576x`).
- **Frozen Test Evaluation (`n=306`, `37` groups):**
  - Overall: `log10 MAE = 0.3052`, `log10 RMSE = 0.4281`, `R² = 0.8064`, `MedMult = 1.672x`, within 2x `60.78%`, within 3x `80.39%`, within 10x `96.41%`, group-balanced `log10 MAE = 0.3379`.
  - `2.25Cr_low_alloy` (`n=63`, `3` groups): `log10 MAE = 0.2170`, `R² = 0.9101`, `MedMult = 1.4607x`.
  - `9_to_12Cr_ferritic_martensitic` (`n=243`, `34` groups): `log10 MAE = 0.3281`, `R² = 0.7483`, `MedMult = 1.7105x`.
  - 90% Group-Weighted Conformal Calibration (`calibration n=305`, `36` groups): `q = ±1.1145` in `log10(h)` (`13.018x` multiplicative factor); observed test row coverage `97.06%`, group-mean coverage `96.08%`.
- **Known Limitations & Engineering Guardrails:** Source contains no censoring/runout indicator (failure-only empirical screening). Valid only for `2.25Cr_low_alloy` and `9_to_12Cr_ferritic_martensitic` ferritic steels (`other_Cr_transitional` has only 1 training group and is blocked as unsupported). Applied uniaxial stress (MPa) != external pressure. Not certified design life or RUL.

---

## 5. `fatigue_F1_process_design_v1` & `fatigue_F2_enhanced_inclusions_v1` — NIMS Fatigue Strength Engines

- **Target & Unit:** Rotating-bending fatigue strength at $10^7$ cycles (`fatigue_strength_mpa`, MPa). Source: NIMS MatNavi / Agrawal & Choudhary (2014).
- **Dataset & Frozen Splits:** `fatigue_clean.csv` (`437` rows, `155` chemistry groups; `307` train / `65` calibration / `65` test). `Sl. No.` excluded; `30 C / 0` inactive stage flags explicitly masked to `NaN / 0`.
- **Model Families:**
  - `F1_process_design` (chemistry + heat-treatment process stages + reduction ratio; no optical inclusions): `RandomForestRegressor(n_estimators=200, max_depth=12, max_features=0.7, min_samples_leaf=1)`.
  - `F2_enhanced_inclusions` (F1 + `dA, dB, dC` inclusion descriptors): `RandomForestRegressor(n_estimators=200, max_depth=12, max_features=0.7, min_samples_leaf=1)`.
- **Artifacts:** [fatigue_F1_process_design_v1.joblib](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/artifacts/durability/fatigue_F1_process_design_v1.joblib) | [fatigue_F2_enhanced_inclusions_v1.joblib](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/artifacts/durability/fatigue_F2_enhanced_inclusions_v1.joblib)
- **Frozen Test Evaluation (`n=65`, `26` groups):**
  - `F1_process_design`: `MAE = 24.60 MPa`, `RMSE = 37.78 MPa`, `R² = 0.9503`; 90% group-weighted conformal half-width `±125.72 MPa`, test row coverage `98.46%` (`group cov = 96.15%`).
  - `F2_enhanced_inclusions`: `MAE = 24.31 MPa`, `RMSE = 37.11 MPa`, `R² = 0.9521`; 90% group-weighted conformal half-width `±120.11 MPa`, test row coverage `98.46%` (`group cov = 96.15%`).
- **Known Limitations:** Laboratory rotating-bending endurance threshold at $10^7$ cycles only — NOT S-N cycle life, fatigue hours, or full-component structural endurance. Note `has_carburizing=1` has only 1 group each in calibration and test.
