# AlloyLens — Phase 1 Completion Report

**Date:** 2026-12-17  
**Gate Status:** Phase 1 complete (deterministic cleaning, EDA, feature dictionaries, frozen grouped splits, and validation tests passing). **No preprocessing transformations were fit on held-out data, no ML models were trained, and no frontend was built.**

---

## 1. Reusable Ingestion & Cleaning Pipeline

Implemented under [src/alloylens/ingestion/](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/src/alloylens/ingestion/__init__.py) and orchestrated by [run_phase1.py](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/scripts/run_phase1.py):

- [config.py](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/src/alloylens/config.py) — paths, element schemas, disambiguated cluster names, `RANDOM_SEED = 42`.
- [provenance.py](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/src/alloylens/ingestion/provenance.py) — SHA-256 verification, connected-component grouping, exact-chemistry grouping, and cross-group $L_\infty$ chemistry distance auditing.
- [steel_primary.py](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/src/alloylens/ingestion/steel_primary.py) — Birbilis 2025 steel adapter.
- [creep.py](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/src/alloylens/ingestion/creep.py) — Cambridge MAP `taka` creep adapter.
- [fatigue.py](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/src/alloylens/ingestion/fatigue.py) — NIMS `data.csv` fatigue adapter.
- [matminer_aux.py](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/src/alloylens/ingestion/matminer_aux.py) — auxiliary composition-only Matminer adapter.
- [splits.py](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/src/alloylens/ingestion/splits.py) — deterministic grouped `70 / 15 / 15` splitter and coverage/near-chemistry auditor.
- [eda.py](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/src/alloylens/ingestion/eda.py) — summary metrics and diagnostic plots.

---

## 2. Raw-to-Usable Counts & Quarantine/Exclusion Summary

| Dataset | Raw Rows | Dedup / Filtered | Usable Clean Rows | Provenance & Exclusion Output |
|---|---:|---:|---:|---|
| `birbilis_steel_2025` | 3,234 | 1,943 exact dedup (`-1,291`) | **1,942** (`YS`, `UTS`, `Ductility`) | [steel_primary_clean.csv](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/data/processed/steel_primary_clean.csv); 1 anomalous `YS > UTS` record (`Entry=1357;2664`, `ASTM A611 Steel Grade D`, `360 > 275 MPa`) quarantined in [steel_primary_quarantine.csv](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/data/processed/steel_primary_quarantine.csv). |
| `cambridge_creep_taka` | 2,066 | 2,066 (replicates kept) | **2,066** (`lifetime_h`) | [creep_clean.csv](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/data/processed/creep_clean.csv); `1,557` un-annealed rows (`anneal_temp_k == 0`) flagged `is_annealed=0` and masked to `NaN` for `anneal_temp_k/time_h/cooling_code`; `131` replicate-condition rows preserved. |
| `nims_fatigue_data` | 437 | 437 | **437** (`fatigue_strength_mpa`) | [fatigue_clean.csv](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/data/processed/fatigue_clean.csv); `Sl. No.` removed from features (kept only as `source_row_id`); `30 C / 0 h` inactive HT steps flagged and masked to `NaN`. |
| `matminer_steel_strength` | 312 | 312 | **312** (`YS`, `UTS`), **303** (`ductility_pct`) | [matminer_aux_clean.csv](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/data/processed/matminer_aux_clean.csv); only 13 documented elements preserved (no zero-filling of unreported elements; 9 missing elongation kept `NaN`). |
| `alloys_csv` | 2,672 | Quarantined | **0** | Logged in [exclusions_log.csv](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/data/processed/exclusions_log.csv); excluded from modeling. |
| `borg_hea_2020` | 1,545 | Deferred (P3) | **0** (deferred) | Logged in [exclusions_log.csv](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/data/processed/exclusions_log.csv); excluded from P0–P2 tables. |

---

## 3. Leakage Prevention, Connected Components & Near-Identical Chemistry Risks

- **Primary Steel Connected Components:** Linking rows by normalized `grade_name_norm` and exact 18-element chemistry yields **212 connected groups** (`CG_000`–`CG_211`) across the 1,942 valid records (exact, whitespace-normalized, and alphanumeric-normalized names all yield 212 components).
- **Zero Group Overlap:** Across all three frozen split manifests ([steel_primary_manifest.json](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/data/manifests/splits/steel_primary_manifest.json), [creep_manifest.json](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/data/manifests/splits/creep_manifest.json), [fatigue_manifest.json](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/data/manifests/splits/fatigue_manifest.json)):
  - `train_vs_calibration = 0`, `train_vs_test = 0`, `calibration_vs_test = 0` for group IDs, normalized grade names, and exact chemistries.
- **Near-Identical Chemistry Risk (Audited Explicitly in [split_coverage.json](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/reports/split_coverage.json)):**
  - Across `birbilis_steel_2025`'s 345 unique chemistries, there are **12** cross-group pairs within `0.01 wt.%` $L_\infty$ and **95** pairs within `0.05 wt.%` — driven primarily by standard vs. H-band hardenability designations (`AISI 4140` vs `4140H`, `4130` vs `4130H`, `4815` vs `4815H`, `5160` vs `51B60`, `4340` vs `UNS G43400`). In the frozen split, `train_vs_test` has `2` unique test chemistries within `0.01 wt.%` and `16` within `0.05 wt.%` of a training composition (median min distance `0.10 wt.%`).
  - Across `cambridge_creep_taka` (`154` groups), `train_vs_test` has `1` test chemistry within `0.01 wt.%` and `5` within `0.05 wt.%` (median `0.24 wt.%`).
  - Across `nims_fatigue_data` (`155` groups), `train_vs_test` has `0` test chemistries within `0.01 wt.%` and `15` within `0.05 wt.%` (median `0.05 wt.%` because NIMS varies C/alloying in small increments).
  - **Phase 2 mitigation:** Keep the frozen 212-group split as primary, and report nearest-neighbor training distance alongside test errors (plus an optional strict chemistry-cluster sensitivity check) so Phase 2 transparently separates close-composition generalization from distant-composition generalization.

---

## 4. Processing Cluster Verification & Numeric Treatment Extraction Audit

- **Cluster Purity (No Target Leakage):** Across all 939 unique `Processing condition` strings, **0** strings map to multiple cluster IDs (`processing_strings_mapping_to_multiple_clusters = 0`). Clusters `0–11` were derived purely from processing text.
- **Clusters 5 & 8 Disambiguation:** Both raw `Cluster label` columns are identical (`"Carburized – quenched (oil) – wear-resistant surface steel (variant)"`), so models must use numeric `cluster_id` (`0–11`) and disambiguated display labels (`C05: Carburized (direct/pot quenched) - tempered` vs `C08: Carburized (mock carburized/reheated) - oil quenched - tempered`), plus the 9 structured binary route flags (`route_carburized`, `route_quenched`, `route_tempered`, etc.) and `quench_medium` / `cooling_mode`.
- **Cluster 11 Coverage Warning:** Cluster `11` (`34` rows: `ASTM A514 Steel` and `ASTM A678 Steel`) spans **only 2 connected groups** (`CG_159` and `CG_175`). As a result, Cluster `11` is absent from `calibration` (`32` train / `0` cal / `2` test) and is flagged `cluster_insufficient_coverage = 1` and `insufficient_coverage_flag = true`. AlloyLens will **not** claim reliable calibrated predictions or Process Explorer sweeps for Cluster `11`.
- **Separate Numerical HT Audit ([numeric_ht_audit.json](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/reports/numeric_ht_audit.json)):**
  - Across `1,942` clean rows, regex extraction recovers `temper_temp_c` in `46.1%`, `quench_temp_c` in `34.7%`, `norm_temp_c` in `10.0%`, `anneal_temp_c` in `3.9%`, and single-value `section_mm` in `62.7%` (`13` rows also contain double-tempering schedules, and plate/bar specs often report thickness ranges).
  - Coverage is high only in Q&T clusters (`C06`: `100%` temper, `97.4%` quench; `C10`: `99.1%` temper, `100%` quench) and `0%` in `C01, C03, C09, C11`. Therefore, numeric HT parameters remain excluded from global P0/P1 required features.

---

## 5. Frozen Split Coverage Statistics

| Dataset | Split | Rows | Row % | Groups | Group % | Target Mean (Median) |
|---|---|---:|---:|---:|---:|---|
| **Steel Primary** (`n=1,942`, `212` CGs) | `train` | 1,400 | 72.09% | 102 | 48.11% | YS `620.2 (550.0)` / UTS `825.3 (786.0)` MPa |
| | `calibration` | 268 | 13.80% | 54 | 25.47% | YS `590.9 (542.5)` / UTS `807.9 (774.5)` MPa |
| | `test` | 274 | 14.11% | 56 | 26.42% | YS `610.9 (590.0)` / UTS `817.7 (803.5)` MPa |
| **Cambridge Creep** (`n=2,066`, `154` groups) | `train` | 1,455 | 70.43% | 81 | 52.60% | `log10(h)` `3.060 (3.123)` / `7,865 h` mean |
| | `calibration` | 305 | 14.76% | 36 | 23.38% | `log10(h)` `2.922 (3.031)` / `6,782 h` mean |
| | `test` | 306 | 14.81% | 37 | 24.03% | `log10(h)` `2.934 (3.004)` / `5,556 h` mean |
| **NIMS Fatigue** (`n=437`, `155` groups) | `train` | 307 | 70.25% | 103 | 66.45% | Fatigue `557.7 (504.0)` MPa |
| | `calibration` | 65 | 14.87% | 26 | 16.77% | Fatigue `546.4 (505.0)` MPa |
| | `test` | 65 | 14.87% | 26 | 16.77% | Fatigue `537.0 (508.0)` MPa |

- **Creep Subfamilies:** `9_to_12Cr_ferritic_martensitic` (`71 / 33 / 34` groups, `1,652` rows) and `2.25Cr_low_alloy` (`9 / 3 / 3` groups, `410` rows) are well represented across all splits; `other_Cr_transitional` (`4` rows, `1` group) is flagged `insufficient_coverage_flag = true`.
- **Fatigue Regimes:** Both non-carburized (`93 / 25 / 25` groups, `389` rows) and carburized (`10 / 1 / 1` groups, `40 / 4 / 4` rows) steels appear in all three splits.

---

## 6. EDA Outputs & Automated Verification

- **EDA Summaries & Feature Dictionary:** [eda_summary.json](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/reports/eda_summary.json), [feature_dictionary.json](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/data/manifests/feature_dictionary.json)
- **EDA Figures:**
  - [steel_primary_targets_clusters.png](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/reports/figures/steel_primary_targets_clusters.png)
  - [steel_primary_chemistry_splits.png](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/reports/figures/steel_primary_chemistry_splits.png)
  - [creep_eda_overview.png](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/reports/figures/creep_eda_overview.png)
  - [fatigue_eda_overview.png](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/reports/figures/fatigue_eda_overview.png)
- **Automated Tests ([test_phase1_data.py](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/tests/test_phase1_data.py)):** `8 / 8` tests passed (`.\.venv\Scripts\python.exe -m unittest discover -s tests -v`, `0.146s`), verifying raw hash immutability, deduplication/quarantine counts, physical invariants, zero cross-split leakage across connected groups/names/chemistries, cluster purity & Cluster 5/8/11 handling, creep annealing sentinel masking, fatigue `Sl. No.` exclusion & `30 C / 0 h` masking, Matminer non-zero-filling, and quarantine of `Alloys.csv` / deferral of HEA.
