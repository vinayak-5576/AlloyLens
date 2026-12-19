# AlloyLens — Phase 2 Completion Report (Primary Steel Engine)

**Date:** 2026-12-17  
**Scope:** Core ML development for the primary steel dataset (birbilis_steel_2025, 1,942 cleaned records) using the frozen Phase 1 split (train=1,400 / 102 groups, calibration=268 / 54 groups preserved untouched for Phase 3, test=274 / 56 groups).

---

## 1. Source Verification of Processing Cluster Purity

- **Literature verification:** Companion publication *An Integrated NLP-ML Framework for Property Prediction and Design of Steels* (Devraju, Rai, Thomson, Ghorbani, Zhao & Birbilis, *Advanced Science*, 2026; dataset DOI: 10.17632/jmwb9ddd43.1) documents that the 12 clusters were derived via an **unsupervised NLP pipeline** (all-MiniLM-L6-v2 sentence embeddings of Processing condition text + BIRCH + Agglomerative Hierarchical Clustering), **without** using mechanical target properties (YS, UTS, Ductility).
- **Local verification:** Combined with our Phase 1 check (0 processing strings mapping to multiple cluster IDs), cluster features (cluster_id 0-11) carry zero target leakage.
- **Note on published random-split benchmarks:** Literature baselines on raw un-deduplicated rows (n=3,234, containing 1,291 exact duplicates) under random splits yield artificially optimistic MAEs (< 15 MPa). Our deduplicated, connected-component grouped splits evaluate realistic generalization to unseen steel grades.

---

## 2. Feature Whitelist & Descriptor Verification

Implemented in src/alloylens/features/descriptors.py (SteelFeatureSelector) with explicit leakage blocking of IDs, grade names, group_id, split, coverage flags, raw processing text, and non-target properties:

- **E1 (Chemistry only):** 18 elemental weight percentages (Al, Cu, Mn, N, Ni, Ti, S, Fe, Zr, P, Si, V, Mo, Co, C, Nb, B, Cr).
- **E2 (Chemistry + verified processing):** E1 + cluster_id (0-11, one-hot), quench_medium (one-hot), cooling_mode (one-hot), and 9 deterministic binary route flags (route_carburized, route_mock_or_pseudo_carburized, route_normalized, route_annealed, route_quenched, route_tempered, route_cold_worked, route_hot_rolled, route_grade_spec_only).
- **E3 (E2 + 14 documented materials-science descriptors):**
  - Atomic-fraction weighted moments via IUPAC atomic weights: mean_atomic_mass_amu, mean_atomic_radius_pm, std_atomic_radius_pm, mean_electronegativity, std_electronegativity, mean_vec, mixing_entropy_r.
  - Steel metallurgical parameters (wt.%): ce_iiw_wt_pct, pcm_ito_bessyo_wt_pct, total_alloying_wt_pct (100 - Fe), interstitial_cn_wt_pct (C + N), carbide_formers_wt_pct (Cr + Mo + V + Nb + Ti), ni_eq_schaeffler, and cr_eq_schaeffler.

---

## 3. Grouped 5-Fold CV Model Comparison & E1-E3 Ablations (Train Only, n=1,400)

All pipelines fit StandardScaler, OneHotEncoder(handle_unknown='ignore'), and estimators strictly inside identical 5-fold StratifiedGroupKFold (group_id, stratified by cluster_id). Full 45-row table: reports/phase2_cv_results.csv.

| Target | Ablation | Dummy RMSE (R2) | Ridge RMSE (R2) | Random Forest RMSE (R2) | Extra Trees RMSE (R2) | XGBoost RMSE (R2) | Best CV Model |
|---|---|---:|---:|---:|---:|---:|---|
| YS (MPa) | E1 | 312.30 (-0.066) | 255.95 (0.275) | 210.53 (0.517) | 209.61 (0.517) | 217.37 (0.482) | Extra Trees |
| | E2 | 312.30 (-0.066) | 212.56 (0.507) | 159.65 (0.722) | 162.06 (0.714) | 167.71 (0.695) | Random Forest |
| | E3 | 312.30 (-0.066) | 201.06 (0.554) | 162.35 (0.713) | 159.27 (0.725) | 170.81 (0.676) | Extra Trees (Selected) |
| UTS (MPa) | E1 | 321.85 (-0.070) | 261.95 (0.292) | 208.84 (0.555) | 202.40 (0.581) | 213.73 (0.530) | Extra Trees |
| | E2 | 321.85 (-0.070) | 205.88 (0.559) | 152.74 (0.762) | 154.56 (0.754) | 168.35 (0.707) | Random Forest |
| | E3 | 321.85 (-0.070) | 196.05 (0.603) | 153.72 (0.757) | 149.49 (0.771) | 164.83 (0.716) | Extra Trees (Selected) |
| Ductility (%) | E1 | 6.20 (-0.066) | 5.84 (0.055) | 5.33 (0.196) | 5.32 (0.207) | 5.61 (0.123) | Extra Trees |
| | E2 | 6.20 (-0.066) | 4.71 (0.381) | 3.57 (0.635) | 3.70 (0.595) | 3.59 (0.634) | Random Forest |
| | E3 | 6.20 (-0.066) | 4.34 (0.471) | 3.46 (0.660) | 3.45 (0.664) | 3.43 (0.664) | XGBoost (Selected) |

---

## 4. Frozen Test Set Evaluation (n=274, 56 Groups) & Sensitivity

| Target | Selected Model | Train CV MAE / RMSE / R2 (mean +/- std) | Frozen Test MAE | Frozen Test RMSE | Frozen Test R2 |
|---|---|---|---:|---:|---:|
| ys_mpa | Extra Trees (E3) | 104.81+/-18.93 / 159.27+/-25.09 / 0.725+/-0.051 | 126.28 MPa | 178.89 MPa | 0.605 |
| uts_mpa | Extra Trees (E3) | 98.24+/-14.32 / 149.49+/-19.00 / 0.771+/-0.029 | 117.50 MPa | 169.58 MPa | 0.674 |
| ductility_pct | XGBoost (E3) | 2.56+/-0.19 / 3.43+/-0.36 / 0.664+/-0.094 | 2.96% | 4.07% | 0.568 |

### Near vs. Distant Chemistry Test Error

| Chemistry Distance Bin | Test Rows (Groups) | YS MAE / RMSE / R2 | UTS MAE / RMSE / R2 | Ductility MAE / RMSE / R2 |
|---|---:|---|---|---|
| Near (L_inf <= 0.05 wt.%) | 62 (16) | 111.14 / 147.28 / 0.666 | 92.31 / 125.73 / 0.802 | 2.43 / 3.03 / 0.672 |
| Moderate (0.05 < L_inf <= 0.25 wt.%) | 189 (33) | 117.64 / 165.51 / 0.654 | 114.97 / 152.97 / 0.698 | 2.80 / 3.64 / 0.685 |
| Distant (L_inf > 0.25 wt.%) | 23 (12) | 238.05 / 312.55 / 0.296 | 206.23 / 328.14 / 0.460 | 5.73 / 8.00 / -1.778 |

### Stricter Near-Chemistry CV Sensitivity (Within Training Only)

| Target | Primary 212-CG (102 train groups) | Strict L_inf <= 0.01 (99 train groups) | Strict L_inf <= 0.05 (84 train groups) |
|---|---|---|---|
| ys_mpa (ExtraTrees E3) | RMSE 159.27+/-25.09, R2 0.725+/-0.051 | RMSE 171.74+/-28.05, R2 0.681+/-0.087 | RMSE 176.97+/-32.76, R2 0.656+/-0.107 |
| uts_mpa (ExtraTrees E3) | RMSE 149.49+/-19.00, R2 0.771+/-0.029 | RMSE 162.42+/-26.04, R2 0.735+/-0.052 | RMSE 163.90+/-33.25, R2 0.730+/-0.068 |
| ductility_pct (XGBoost E3) | RMSE 3.43+/-0.36, R2 0.664+/-0.094 | RMSE 3.59+/-0.29, R2 0.659+/-0.039 | RMSE 3.56+/-0.34, R2 0.659+/-0.031 |

### Physical Validity & Cluster 11 Flag (No Clipping Applied)
- **Train CV OOF (n=1,400):** 0 non-positive strengths, 0 negative ductility, 14 (1.00%) ys_pred > uts_pred.
- **Frozen Test (n=274):** 0 non-positive strengths, 0 negative ductility, 2 (0.73%) ys_pred > uts_pred — both are STEEL_1249 and STEEL_1261 (ASTM A678 Steel) in Cluster 11 (ys_pred = 676.82 > uts_pred = 650.87 MPa), which is explicitly flagged as insufficiently supported (2 total groups, 0 in calibration).

---

## 5. Artifacts & Verification
- **Artifacts:** artifacts/models/steel_{ys_mpa,uts_mpa,ductility_pct}_v1.joblib + *_meta.json, reports/phase2_evaluation.json, reports/phase2_test_predictions.csv, docs/MODEL_CARDS.md.
- **Plots:** reports/figures/phase2_pred_vs_actual.png, reports/figures/phase2_ablation_comparison.png, reports/figures/phase2_cluster_and_distance_errors.png.
