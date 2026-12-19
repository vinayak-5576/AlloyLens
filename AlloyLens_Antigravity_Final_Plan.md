# AlloyLens — Final Antigravity Implementation Plan (v2)

**Academic title:** Machine Learning-Based Prediction of Mechanical Properties of Metallic Alloys  
**Product/demo name:** AlloyLens  
**Course:** Smart & AI Materials, RVCE  
**Status:** Proposed implementation; no model has been trained or evaluated yet. Revised after auditing the four supplied CSV files and the user's confirmation that the recommended steel-properties and Cambridge creep datasets have now been obtained.

---

## 0. Instructions to Antigravity — read before writing code

Act as the engineering implementation partner. Build a scientifically defensible material informatics application, not a collection of decorative charts or independent regression notebooks.

1. Read this document completely. Inspect the actual project tree and all supplied datasets before choosing a schema or model. Preserve existing files; do not overwrite raw data or the approved academic proposal.
2. **Implement only Phase 0 first. STOP and show the evidence report for review.** Do not scaffold a full dashboard, invent sample data, train models or commit to a final dataset until the audit passes.
3. Work incrementally, following the phase gates in Section 10. After each phase, show changes, actual outputs/metrics, test results, unresolved issues, assumptions and the next proposed action. Wait for approval before proceeding to the next phase.
4. Use real source data, reproducible preprocessing and real fitted model artifacts. No synthetic performance metrics, fabricated prediction confidence, mock success responses, invented columns, fake degradation curves or unvalidated claims.
5. If an expected file is missing, incompatible, ambiguous or cannot legally be reused, report it. Do not silently substitute data, infer missing values without justification or download bulk data from restricted databases.
6. Do not merge all datasets merely because they describe alloys. Keep alloy families, testing methods, target definitions, and units consistent. Each deployed model must have its own supported domain and validation.
7. Keep implementation simple enough for the team to explain and defend. Prefer solid baselines over deep learning, unnecessary LLMs, auth, microservices, or complex infrastructure.
8. Maintain a living `docs/PROJECT_STATUS.md` with checked tasks and measured results. Never mark a phase complete just because UI screenshots look good.

---

## 1. Project purpose and approved academic scope

The approved presentation requires:

- Predict yield strength (YS) and ultimate tensile strength (UTS) of metallic alloys, in MPa, using chemistry and processing information where available.
- Collect, clean, preprocess and select relevant features from material datasets.
- Train and compare regression algorithms; use MAE, RMSE and R², and identify influential variables.
- Deliver a working interactive prediction application and explain limitations.
- Follow the eight-week academic timeline (literature, data, cleaning, features, training, evaluation, application/documentation).

### Problem statement

Experimental mechanical testing and trial-and-error material development require significant effort. Rapid preliminary property prediction and bounded material/process screening may help researchers prioritize promising material combinations before physical tests.

### Final research question

How reliably can ML predict mechanical properties from alloy composition and manufacturing conditions, and how can those predictions support constrained alloy design, processing exploration and mechanism-specific durability assessment?

### Proposed contribution

An integrated, evidence-based engineering workbench that combines:

1. **Forward property prediction** — what properties might this alloy/material state have?
2. **Processing exploration** — how might changing a supported treatment affect properties?
3. **Inverse design** — which plausible compositions/treatments meet a user's target properties?
4. **Trustworthy ML** — uncertainty, explainability, applicability checks and independent validation.
5. **Durability screening** — fatigue resistance and, if the supplied creep data pass validation, rupture lifetime under specified constant stress and temperature.

This is an integration and evaluation contribution for a college project, not a claim to have invented inverse design, discovered a new alloy, or replaced engineering qualification/testing.

---

## 2. Scope and priority — locked unless the data audit changes it

| Priority | Module | Domain | Output |
|---|---|---|---|
| P0 — mandatory | Steel Property Engine | Supported conventional steels | YS and UTS (MPa); elongation (%) if usable |
| P0 — mandatory | Model Evidence | Each deployed model | Baselines, grouped metrics, data audit, ablations and actual-vs-predicted plots |
| P1 — signature | Trustworthy Inference | Steel engine | Calibrated intervals, explanation and out-of-domain checks |
| P1 — signature | Inverse Alloy Design | Steel engine | Bounded candidate screening and strength–ductility trade-off |
| P1 — signature | Process Explorer | Steel engine | Supported processing categories or numerical process sweeps, depending on observed data |
| P2 | Fatigue Resistance Engine | NIMS-derived supported steels | Fatigue strength (MPa) at the source-defined test criterion; independent model |
| P2 | Creep Life Engine | Supported heat-resistant steels only | Time to rupture under constant uniaxial stress and temperature, with uncertainty |
| P3 — optional | HEA/MPEA research module | Supported high-entropy/multi-principal-element alloy subset | Separate tensile YS/UTS/elongation and/or phase model, where data suffice |
| P3 — optional | Next Experiment Selection | A sufficiently large supported candidate pool | Retrospective comparison of uncertainty-aware selection vs random acquisition |

**Release rule:** P0 first, P1 next. Prefer a properly validated steel predictor + inverse design + one solid durability module to a poorly validated system with all tabs. P2 creep is the preferred life extension because the team has acquired the lifetime dataset. Fatigue strength is useful independently and must not be passed off as life prediction. P3 can be deferred entirely without compromising the academic project. If the primary steel data do not support numeric treatments, implement categorical process comparisons instead of fabricating sliders.

### Domain boundaries

- Conventional steels and high-entropy alloys are not a single interchangeable population.
- A material composition does not uniquely determine strength without its processing state, microstructure and test conditions. Make unobserved factors explicit.
- A fatigue strength estimate is not a cycles-to-failure estimate; a creep rupture estimate is not a future YS/UTS prediction, corrosion model, certified design life, or remaining useful life of an inspected component.
- The platform supports preliminary research screening only; no operational safety/maintenance decisions, allowable-load certifications or claims that a part is safe. No real-time predictive maintenance or digital twin claim without field instrumentation and validated operating history.

---

## 3. Actual dataset inventory and findings

### 3.1 Four supplied CSVs — previously audited

Counts here are from inspection of the supplied files, before final cleaning. Recompute them in the local project. Exact duplicates are preliminary flags, not automatic deletion of genuine repeat experiments.

| Local filename | Raw records | Available fields/targets | Known issues | Proposed role |
|---|---:|---|---|---|
| `steel_strength.csv` | 312 | 13 explicit elemental inputs, composition formula, YS, UTS; 303 elongation labels | All 312 YS and UTS present; no exact duplicate rows; no explicit manufacturing/heat treatment fields; high-strength-biased sample | Composition-only baseline; possible external challenge set if independent of primary data |
| `Alloys.csv` | 2,672 | Alloy name, 30 elemental columns, UTS, liquidus temperature | 62 exact duplicate rows; 1,299 unique exact composition patterns; 476 patterns have multiple UTS values; label says psi but matching CA15 reference reports 700 MPa; incomplete/implicit processing context; composition sums approx. 95.01–105.23% | Quarantine from training until source, units, composition meaning and processing state are verified; then optional UTS-only secondary study/data explorer |
| `data.csv` | 437 | 12 heat-treatment variables, 9 elemental inputs, rolling/reduction ratio, inclusion parameters, fatigue target, serial number | No blank cells or exact duplicate rows even without serial number; only 155 unique exact composition patterns; serial number is not a feature; fatigue appears to be rotating-bending fatigue strength, not cycles | Separate fatigue resistance prediction and process optimization branch |
| `High Entropy Alloy Properties.csv` | 1,545 | Formula, reference ID, processing category, phase/microstructure, type of test, temperature, YS, ultimate strength, elongation, hardness/density/modulus | 20 exact duplicate rows; 792 compression and 358 tensile rows before dedup; 395 unspecified test-type rows; after exact dedup 357 tensile rows, 275 with both YS and UTS, 248 with all three tensile targets; grain size and several measured columns very sparse | Optional separate, tensile-only HEA/MPEA module, with grouped-by-reference/formula evaluation |

Total: 4,966 raw records in these four files only. **This is not the number of compatible training samples.** Targets and testing domains differ.

#### steel_strength.csv

- Matches the public Matminer / Citrine steel dataset. Chemical inputs are published as weight percent; strength in MPa, elongation as percent.
- YS range 1,005.9–2,510.3 MPa; UTS range 1,019–2,570 MPa. All records satisfy UTS ≥ YS.
- Do not claim it covers low-strength mild steels or processing effects. Keep formulas for provenance/grouping and avoid counting formula and element columns inconsistently.
- See [Matminer dataset documentation](https://hackingmaterials.lbl.gov/matminer/dataset_summary.html#steel-strength).

#### Alloys.csv

- Verify the original data source against the downloaded dataset metadata and multiple reference values before performing a unit conversion. A suspicious header does not establish the correct unit for every row.
- Example: the CSV's CA15 strength of 700 matches the reference's value reported in MPa, not psi: [reference CA15 comparison](https://www.makeitfrom.com/compare/ACI-ASTM-CA15-SCS1-J91150-Cast-Stainless-Steel/ACI-ASTM-CA15M-J91540-Cast-Stainless-Steel).
- Report sample composition sums and whether they represent midpoint specifications, full analyses or partially reported elements. Never blindly normalize them to 100%.
- Alloy name may encode treatment conditions; only use verified structured information, not a name as an identity shortcut for prediction.
- Liquidus temperature is a different property. Optional separate output, never silently use an observed liquidus target as an input when the user would not know it.
- No YS target. Not a substitute for primary YS data.

#### data.csv fatigue branch

- Columns include NT, THT, THt, THQCr, CT, Ct, DT, Dt, QmT, TT, Tt, TCr, C, Si, Mn, P, S, Ni, Cr, Cu, Mo, RedRatio, dA, dB, dC, Fatigue and Sl. No.
- Target values range 225–1,190 in the CSV. Identify exact fatigue strength unit, loading/test protocol, cycle criterion, composition basis, treatment units and sentinel conventions from original metadata; do not infer duration from the magnitude of Fatigue.
- Related dataset documentation: [NIMS-derived fatigue dataset repository](https://github.com/qq-shu/Fatigue-Dataset); [interpretable fatigue-strength study](https://doi.org/10.3390/ma16237354); [public source candidate](https://www.kaggle.com/datasets/chaozhuang/steel-fatigue-strength-prediction).
- Some abbreviations denote treatment or inclusion descriptors; verify definitions from primary documentation, not third-party guesswork. Treat 30°C/zero-style process values as domain-specific codes only after verification.
- Group by equivalent composition/grade/heat when constructing holdouts. Use a chemistry+manufacturing model and optionally an enhanced model including measured inclusion descriptors if those are available at inference time.
- Do not use unavailable measured inclusion parameters in a user-facing composition-only design mode without explicitly asking for them.

#### High Entropy Alloy Properties.csv

- Appears to match Borg et al. (2020), an open research compilation of MPEAs with 630 distinct formulas and 265 references. [Scientific Data article](https://doi.org/10.1038/s41597-020-00768-9).
- T = tensile and C = compression according to source metadata; confirm mapping. Compression ultimate strength/strain are not UTS or tensile elongation.
- Separate measured vs calculated features. Use elemental fractions from formulas on their documented basis; not the steel weight-percent schema by default.
- For tensile predictions filter T rows and target availability; do not impute missing labels. Grain size is missing in 1,308/1,545 rows, so require only for explicitly supported optional models.
- If adding BCC/FCC/other classification, don't use the microstructure label or an equivalent column as an input. Evaluate separately from regression.

### 3.2 Newly acquired datasets — must inspect local bytes in Phase 0

The user confirms they obtained the two recommended datasets. Exact filenames, worksheets, usable sample counts, licensing, schema, and overlap with the existing CSVs have **not** been inspected in this planning session.

| Expected source | Published coverage (not locally verified) | Decision |
|---|---|---|
| [Steel mechanical properties database, Birbilis, Ghorbani & Zhao, 2025](https://data.mendeley.com/datasets/jmwb9ddd43/1) | 3,234 steel records, chemistry, processing, YS, UTS and ductility; 12 processing clusters | **Preferred primary steel dataset**, pending audit of target coverage, treatment descriptions, units and group metadata. If a reference/grade appears in Matminer, avoid overlap in external validation. |
| [Cambridge MAP creep rupture dataset](https://www.phase-trans.msm.cam.ac.uk/map/data/materials/creeprupt-b.html) | 2,066 rupture tests, mainly 2.25Cr and 9–12 wt.% Cr ferritic steels; stress (MPa), temperature (K), lifetime (h), chemistry and heat treatment | **Preferred creep branch**. Expected `creeprupt.tar`, containing ASCII data file `taka` and documentation `creeprupt.txt`. Verify archive contents, exact 31-column mapping and any censoring/sentinel values from documentation before parsing. Do not invent headers. |
| [Wang Q&T steel supplementary data](https://doi.org/10.1016/j.jmrt.2023.03.215) | 765 initial records, chemistry, specimen diameter, quench/temper temperatures, cooling and strength/elongation | Optional, only if actually present or later obtained; especially useful if primary process information is not numeric. Verify supplementary data and its license. |

If the newly supplied steel database contains both YS/UTS and usable process labels, choose it as primary; use Matminer for a reproducible baseline/independent comparison when genuinely independent. If only composition is available, reduce process scope or use an audited Q&T subset. Do not combine records blindly.

---

## 4. Dataset intake, provenance and validation

Create an ingestion adapter for each source; keep originals immutable under `data/raw/`. Save normalized tables under `data/processed/` only after review.

### Raw manifest

Record: dataset ID, registered path, filename/version, SHA-256, origin URL/DOI, source author/year, access/license/reuse status, alloy family, raw rows, columns/sheets, field definitions, target units, composition basis, treatment/test metadata, measured vs calculated/specification values and available grouping identifiers.

Write `data/manifests/datasets.csv`, `data/manifests/field_dictionary.json`, `reports/data_audit.md`, and `reports/data_quality.json`.

### Cleaning and standardization

1. Inspect CSV parsing and Excel worksheets; guard against duplicate headers, malformed rows, decimal or unit inconsistencies, and nonnumeric symbols. Extract documented values from the creep archive using a safe parser; never execute archive content.
2. Convert verified targets to MPa/percent/hours and processing/service temperatures into explicit internal units (e.g., °C or K). Reject or quarantine ambiguous units, not guess.
3. Keep at.% and wt.% distinct. Convert using atomic masses only where documented and appropriate. Preserve the original values and transformation metadata.
4. Distinguish absent element from unknown value; never blanket-fill missing elements with zero. Derive Fe balance only if the source explicitly supports a full Fe-based composition. Don't normalize partial analyses incorrectly.
5. Preserve replicate tests and changes in manufacturing state; remove verified duplicate reports, or group equivalent samples to avoid leakage. Source IDs, row IDs, grade and formula are useful metadata; avoid treating them as prediction shortcuts.
6. Do not impute YS/UTS, elongation, fatigue strength or rupture-time labels. Train separate target-specific models or use documented complete subsets.
7. Check positive strengths and times, valid temperature and composition ranges, YS ≤ UTS when both are ordinary tensile measurements (review exceptions rather than silently clipping), consistent process sequence and specimen definitions.
8. Parse primary treatment descriptions into categorical route fields first. Extract quantitative fields only if a documented parser correctly handles units and context; validate a manually checked sample, preserve unsupported/unknown category.
9. Keep original source reference, row ID and group ID with every cleaned record. Report all exclusions and after-cleaning usable counts per target; don't claim publisher counts as usable labels.
10. Produce an overlap/conflict report between the steel datasets, including grade/formula/chemistry matching, with uncertainty where identifiers are missing.

**Gate:** approve a data dictionary and supported-domain specification before any training or public UI controls. If origin/license cannot be verified, block redistribution and disclose provenance status.

---

## 5. Modeling, research experiments and scientific evaluation

### A. Main steel strength prediction

- Inputs: approved composition features, processing category, independently available numeric treatment/test features where supported. Optionally temperature, diameter or geometry only if meaningful and populated.
- Targets: independently train YS and UTS; optionally elongation. Compare with a multi-output or constrained YS + UTS–YS model later if it actually improves physical consistency.
- Compare DummyRegressor (median/mean), Ridge/ElasticNet, Random Forest, XGBoost or HistGradientBoosting; optional Gaussian Process Regression or Extra Trees for suitable sample sizes.
- Python preprocessing pipelines with train-only scaling/imputation/encoding; limit feature count to what data support. Use deterministic seeds and save exact versions. No neural network requirement.
- Chemistry features: elemental fractions and weighted stats/spread of elemental radius, electronegativity, atomic mass, valence electron concentration, etc., using validated matminer/pymatgen descriptors. For steels, documented carbon equivalent or temperature–time parameters may be evaluated where physically applicable, with input units and equations recorded. Do not use data-inappropriate formulas for every alloy.

### B. Leakage-resistant evaluation

- Select a target-specific, grouped train/calibration/test split before model selection. Suggested starting ratio 70/15/15 only if group counts/label coverage support it; use group-aware alternatives when sample size is limited.
- Group by grade/heat/reference/near-identical chemistry or composition cluster. Use consistent group assignment across label-specific splits when feasible. For HEA, manage both formula and publication overlap; test a stricter by-formula/by-reference split as applicable.
- Freeze held-out row/group IDs in versioned split manifests. No test-set tuning, preprocessing fit on test data, or hyperparameter selection using test scores. For small data, report grouped CV variation honestly; keep independent calibration if intervals are displayed.
- Compare a common random split only as an interpolation diagnostic, then report realistic grouped performance side-by-side.
- Evaluate each target separately using MAE, RMSE and R² (MPa for strengths, percentage points for elongation), number of records/groups, CV mean/std, held-out error distributions, predicted-vs-measured plots and per-group failure cases.
- When testing on external datasets, verify overlapping references/specimens and compatibility first. Do not call an overlapping compilation independent validation.

### C. Required ablation study

On identical data, splits and target rows compare:

| Experiment | Features |
|---|---|
| E1 | Chemistry only |
| E2 | Chemistry + verified processing |
| E3 | Chemistry + processing + physically meaningful descriptors |

Report actual performance changes, not just the best number. If E2 cannot be run because a source has no processing data, select a compatible primary dataset or explicitly mark it unavailable.

### D. Trust and interpretation

- Fit split-conformal prediction intervals using independent calibration residuals (nominal 90% coverage target if data support an honest calculation); report empirical held-out coverage and width. For creep, calibrate in log-time and transform the interval back to hours.
- Check inference domain using feature ranges, known treatment categories and train-calibrated distances to nearest material examples. Set acceptance thresholds using training/validation data and evaluate false acceptance/rejection on deliberately challenging cases.
- Return in-domain / low-support / unsupported statuses with reasons and nearest examples. Only display intervals if actually calibrated; never describe nominal coverage as safety confidence or guarantee under distribution shift.
- Include model explanation: global permutation importance and/or SHAP; local feature contribution for a prediction. Associations are not causal; correlated features can change attribution.
- Report violations of physical consistency (negative predictions, ordinary UTS < YS, impossible compositions or invalid treatment conditions). Do not silently correct a bad prediction to manufacture physical accuracy. Consider a documented constraint-aware model after comparison.

### E. External/academic validation (high value)

Request independent faculty/lab records of steel chemistry, manufacturing state, test standard/temperature and measured YS/UTS if available. Prefer 3–10 genuinely independent results or an independently sourced literature dataset with provenance/overlap checks. Predict before revealing labels, then compare. Optional supervised UTM tests require lab access/approval. A hardness-only test is not direct validation of tensile YS/UTS. If external evidence is unavailable, report that limitation and rely on honest grouped holdouts.

---

## 6. Inverse Alloy Design Studio (main standout feature)

### Use case

A researcher specifies minimum YS, UTS and optionally elongation, a supported alloy family, processing constraints, locked elements and allowable composition ranges. The tool returns a small number of plausible candidates to investigate, rather than claiming a manufactured new material.

### Implementation

1. Start with retrieval/filtering of observed material compositions and known treatment routes. This is the baseline.
2. Generate bounded candidates from nearby known examples, small grid/random perturbations or constrained local search. Preserve mass balance where valid; enforce allowed elements, family-specific bounds, fixed values, minimum/maximum constraints, valid process values and provenance/applicability guardrails.
3. Score candidates with selected fitted models. Compare nominal predictions and conservative lower interval bounds if calibrated. Rank by target feasibility; do not claim feasibility of a real structure or manufacturing route without testing.
4. Calculate nondominated candidates across meaningful conflicting objectives (e.g., UTS vs elongation); display the Pareto frontier, uncertainty, nearest observed references, distance and whether a point is measured or hypothetical.
5. Add constrained Bayesian optimization or NSGA-II only if the baseline is working and benchmarked. Compare target hit rate/search quality under the same budget and starting pool; not mandatory for release.
6. Provide meaningful failure outputs: no plausible supported candidates; target/candidate constraint contradictory; candidate too far from data. Never fabricate a successful recommendation.

### Evaluation — required

Use a held-out candidate pool with known measured labels hidden during search/ranking. Evaluate measured target hit rate, precision of candidate selection, best feasible material and budget relative to observed retrieval or random search. Use a validation/development pool to build the search policy; keep final held-out candidate evaluation separate. Hypothetical candidates cannot be called experimentally validated without tests.

### Process Explorer

At fixed chemistry and known material context, change one or two documented processing parameters or select observed treatment categories. Show predicted YS/UTS/elongation with interval and applicability status. Sweep only supported combinations; mask sparse or unsupported regions. If the dataset has treatment groups only, provide category comparisons rather than numerical heat-treatment controls. State association/limited inference, not proof of causal treatment response.

---

## 7. Durability — two distinct modules

### 7.1 Fatigue resistance (from existing data.csv)

**Target:** measured fatigue strength at the verified source protocol/cycle criterion, in MPa after source verification. This is a strength threshold/result under a test setup, not fatigue life or actual structural endurance for arbitrary service conditions.

- Input: supported steel chemistry plus verified normalization, carburization, diffusion, hardening, quenching, tempering parameters, and rolling/inclusion descriptors if available.
- Compare chemistry-only to chemistry + treatment, then enhanced model with optional descriptors. Exclude serial number. Compare Dummy/Ridge/RF/XGB using grouped composition splits.
- Treatment sandbox: compare supported process routes/values, show predicted fatigue strength and uncertainty, and identify key features.
- Optional inverse process optimization: hold composition fixed; search bounded valid observed treatment combinations for higher predicted fatigue strength. Benchmark against random or observed process choices.
- Model independently from steel YS/UTS. Do not feed a predicted steel UTS into this model unless such an integration is scientifically justified, trained, and validated on linked material states.
- No fatigue cycle-life graph, arbitrary S–N curve or calendar-life number from this file alone. An additional S–N experiment dataset would be required to estimate cycles to failure.

### 7.2 Creep rupture lifetime (new Cambridge dataset — subject to audit)

**Target:** estimated rupture time (hours) for supported heat-resistant steel specimens loaded at an explicitly specified constant uniaxial stress and temperature. It is a mechanism-specific empirical screening forecast, not future yield/tensile strength, exact component failure time or remaining life.

**Pipeline:**

1. Parse `taka` (if present) according to `creeprupt.txt` and original source table. Keep the raw archive, parser and row provenance. Verify field count, types, units, special codes and whether tests ended in rupture or are censored/runouts.
2. Reconcile composition and treatment definitions; verify service-temperature field vs heat-treatment temperature; group by grade/heat/chemistry to prevent repeat tests leaking across splits. If group metadata is absent, use a documented approximate chemistry group and report limitation.
3. Features: known chemistry, treatment, applied stress (MPa), service temperature (K internally, UI may show °C). Any conversion must be explicit. Verify positive rupture hours; target log10(hours) because reported durations may span orders of magnitude. Do not drop legitimate long tests just to make the model fit.
4. Establish a simple baseline (e.g., grouped stress/temperature model; Larson–Miller parameter approach where applicable, fitting constants/model on training data only). Compare RF/XGBoost or justified residual hybrid. Do not call a model physics-informed unless the physical relationship or residual method is actually implemented and tested.
5. Report log-space MAE, RMSE and R², median multiplicative error factor, actual-vs-predicted hours on log axes, independent interval coverage and representative material group errors. Handle censored data appropriately or disclose the failure-only analysis limitation.
6. Check predicted stress-temperature trend consistency at fixed supported chemistry and processing; higher stress/temperature often shortens life within comparable creep regimes, but do not impose an indiscriminate global law or monotonic behavior across different mechanisms.
7. Build a scenario comparison chart: fixed supported steel state, compare two stress/temperature scenarios within observed data. Display predicted rupture hours, calibrated range (when valid), nearest measured test and model limitations. A calendar conversion is illustrative only under continuous fixed operation; never show arbitrary years of safe remaining life.
8. Applied material stress is not pressure. If only external pressure is specified, do not convert to stress without geometry and a verified mechanics model. No actual component geometry, defects, stress concentration, variable history or environment means no certified service-life or maintenance decision.

**Optional UI demonstration:** mark whether a predicted (uncertain) rupture time is above/below a user-set hypothetical study horizon, with a non-safety disclaimer and support status. This is not an inspection alert, maintenance schedule or a safe-operating threshold.

### 7.3 Relationship between engines

Separate models, separate validation and separate domains. The UI may offer independent case studies for each engine. Share an alloy state only when source chemistry, material grade, processing and test definitions genuinely match. It is acceptable if the core steel predictor and creep lab use different supported steel subfamilies; label those explicitly rather than creating a fake end-to-end predicted life for any alloy.

---

## 8. Application architecture and dashboard

### Recommended stack

- Data/ML: Python, pandas, NumPy, scikit-learn, XGBoost, matplotlib/seaborn; matminer/pymatgen optional for descriptors; SHAP optional for explanations.
- API: FastAPI + Pydantic, model artifacts loaded from a versioned local registry; no training on user requests.
- Frontend: React + TypeScript + Vite + Plotly (responsive engineering UI). If schedule becomes tight, use Streamlit + Plotly (the approved presentation suggests Streamlit) against the same inference functions.
- Use local files / SQLite only for saved experiment history if needed. No authentication, database server, subscriptions, LLM calls or cloud deployment required for MVP.
- Pin versions compatible with the local Python environment, prefer a CPU-reproducible setup, document installation and commands. Don't hard-code a Python version unavailable locally.

### Suggested project layout

```
alloylens/
  README.md
  pyproject.toml              # or requirements.txt plus documented environment
  .gitignore
  data/
    raw/                      # immutable; exclude restricted/source files from Git as appropriate
    processed/
    manifests/                # schemas, data versions, split manifests
  notebooks/                  # exploration only
  src/alloylens/
    ingestion/                # per-source adapters, unit handling, parsing/audit
    features/                 # shared fit/transform pipelines
    models/                   # target-specific training, validation, registry
    inference/                # input validation, prediction, uncertainty, applicability, explanation
    design/                   # candidate generation, constraints, rank/Pareto evaluation
    durability/               # independent fatigue and creep pipelines
  artifacts/                  # trusted model pipelines, calibration metadata, model registry
  reports/                    # data audit, evaluation JSON/figures, model cards, test evidence
  api/                        # FastAPI endpoints
  frontend/                   # React dashboard or approved Streamlit fallback
  tests/                      # unit, leakage, API and scenario tests
  docs/
    PROJECT_STATUS.md
    MODEL_CARDS.md
    DEMO_GUIDE.md
```

### Model registry contract

Each entry should declare model_id, model_version, dataset_id/hash, supported material domain, target name and unit, feature schema, preprocessing, split ID, model artifact path, actual evaluation metrics, availability of calibration, applicability limits, nearest-data reference availability and known limitations. Only load locally generated trusted model artifacts; do not execute externally sourced serialized models.

### API contracts (exact field names decided after audit)

| Endpoint | Purpose |
|---|---|
| GET /health | API + model registry status |
| GET /models | Available, validated engines and supported targets |
| GET /models/{id}/schema | Actual required features, units, categories, constraints and supported ranges |
| GET /datasets/{id}/summary | Data audit, counts, distributions and provenance |
| GET /evidence/{model_id} | Actual evaluation metrics/figures from frozen report artifacts |
| POST /predict | Alloy state + requested model/targets → predictions, intervals if available, applicability, explanations and nearest references |
| POST /explore | Constrained process/composition sweep → predictions, supported/unsupported points, warnings |
| POST /design | Feasible target constraints, element locks, supported route and search budget → evaluated candidates, feasibility and Pareto rank |
| POST /fatigue/predict | Supported steel state + treatment → estimated fatigue strength in verified unit |
| POST /creep/predict | Supported creep material state, constant stress, service temp → estimated rupture hours, range and assumptions |

Input errors must surface as explicit validation errors; unavailable features/models must be disabled, not faked. Use one preprocessing implementation for training and inference. Include model/data versions and field units in every result. Frontend should be designed from API schemas rather than inventing allowed chemistry or heat-treatment bounds.

### Dashboard pages

| Page | Required, working content |
|---|---|
| Overview | Core workflow, supported alloy domains, available engines and actual model status. |
| Data Explorer | Filter real dataset rows/grade/process; chemistry, property and missingness charts; source labels and sample counts; raw-vs-cleaned summary. |
| Property Predictor | Load a real example or enter composition; show unit-aware checks, YS/UTS, optional ductility, interval, explanation and nearest experimental examples. Compare two supported states. |
| Process Explorer | Select fixed chemistry and supported process inputs; graph strength/ductility response or compare categories; mark unsupported combinations. |
| Design Studio | Set desired targets and composition/treatment constraints. Display ranked candidates, Pareto plot, measured vs proposed distinction, uncertainty, detailed candidate card and supported/unsupported search output. |
| Fatigue Lab | If validated, supervised steel-processing fatigue-strength prediction and what-if comparison. Display source test context. |
| Creep Life Lab | If validated, select a supported heat-resistant steel, vary constant service stress/temperature within support, show estimated hours/range, nearest tests and log stress–life scenario plot with explicit assumptions. |
| Model Evidence | Grouped vs random metrics (if run), actual-vs-predicted, residuals, model comparison, E1–E3 ablation, interval coverage and widths, group errors, out-of-domain examples, model/data version, limitations. |
| Report Export | Export inputs, units, model/data versions, predictions, assumptions and evidence status via JSON/CSV or printable report; do not redistribute restricted source data. |

**Visual direction:** clean materials-engineering research workbench. Strong hierarchy, constrained controls, comparative data visualizations, legible units, physical interpretation, responsive layout. Avoid generic dashboards filled with meaningless KPI cards, decorative graphs, chatbots, login walls or flashy 3D atomic structures that don't represent the actual alloy.

---

## 9. Verification and demo acceptance

### Required automated tests

- Raw parser and field mapping fixtures; CSV/Excel handling; documented creep mapping; reproducible hashes; source row provenance retained.
- Unit conversion (including Kelvin↔Celsius), composition bounds, supported Fe balance and wt.% vs at.% handling, missing target exclusion, no serial-number/target leakage.
- No duplicate/equivalent specimen group crosses train/calibration/test boundaries; transformations fit only on train; deterministic split and model artifacts.
- Inference pipeline yields same result as offline prediction for fixed real examples.
- Input rejection for malformed or unsupported composition, unknown treatment, invalid units, unavailable targets, out-of-domain conditions.
- Valid candidate chemistry, treatment bounds, locks, feasibility labels and genuine Pareto dominance; impossible request yields honest no-candidate response.
- Measured results vs predictions remain distinguishable; reported metrics come from actual artifacts (not UI constants).
- Fatigue units/target verified; creep stress/temperature and hours conversion validated; log-target transform roundtrip and interval handling; no arbitrary pressure-to-stress or strength-degradation conversion.
- End-to-end smoke test for real model API and dashboard. Export includes actual values, assumptions, version and disclaimer.
- Test failures are blockers to shipping the corresponding module. Uncalibrated interval and unsupported feature must be unavailable with a meaningful explanation.

### Evaluation outputs

Produce a reproducible experiment report containing dataset inventory, split sizes, baseline comparison, chosen hyperparameters, MAE/RMSE/R² by target, test scatter/residuals, grouped validation, ablations, interval coverage, failure modes, candidate-pool benchmark and optional durability results.

No guaranteed accuracy target before data audit. Report negative or modest results honestly; avoid choosing a model solely for a high random-split R². Use the best justified result, with actual model domain and known limitations.

### Suggested live demo (5–7 min)

1. Show audited data inventory (raw, valid target counts, provenance) and model evidence.
2. Select a real untouched steel example; run YS/UTS prediction and reveal measured result and error. Explain feature contributions with material science.
3. Compare a supported processing change or category; inspect interval and domain warning.
4. Query a desired strength/ductility combination; show ranked observed and predicted candidates and Pareto trade-offs. Inspect the nearest actual test.
5. Enter an intentionally unsupported alloy condition; system rejects it rather than inventing a confident number.
6. Open the fatigue module (if validated) and compare two heat-treatment scenarios; then, if creep passes, compare two constant stress/temperature conditions for a supported heat-resistant steel. Explain why these are distinct mechanisms and why the program is research screening, not a safety guarantee.
7. Show grouped test metrics and limitations; end with the actual contribution and proposed experimental validation.

---

## 10. Phase-gated build sequence for Antigravity

| Phase | Goal | Exact deliverable / acceptance checkpoint |
|---|---|---|
| 0 — Data audit | Discover real files, validate units and provenance | Manifest, schema, row/target/group counts, audit and dataset choice; explicitly verify newly obtained datasets; list blockers. **STOP for approval.** |
| 1 — Clean pipeline | Reproducible ingestion, EDA and frozen holdouts | Source adapters, cleaned tables, exclusion logs, plots, group splits, data tests; no train/test leakage. |
| 2 — Core ML | Train and evaluate the P0 main predictor | Baselines, selected model(s), target metrics, ablations, saved pipelines/model cards and untouched held-out evaluation; actual examples. |
| 3 — Reliable inference | Trustworthy prediction and material interpretation | Input/schema validators, domain checks, calibration/coverage, explanations, model registry, versioned inference tests. |
| 4 — Design/processing | Core differentiator | Bounded inverse search, feasibility status, Pareto, process explorer, retrospective known-label ranking benchmark. |
| 5 — Fatigue and creep | Independent durability models if verified | Separate documented datasets/pipelines, grouped metrics, appropriate baselines, actual scenario test results; creep hours with assumptions; no fake degradation/RUL. Prioritize one if time tight. |
| 6 — Product integration | Connect real models to the interactive interface | API, responsive dashboard, errors, export, end-to-end verified app; no placeholder fake numbers. |
| 7 — Final evidence | Academic report and presentation demo | Reproducible run instructions, model cards, local launch, live demo script, research comparison and limitations; faculty/lab validation where possible. |
| Optional — HEA/active learning | Research bonus | Implement only after 0–7 meet gates and time remains; separate domain and evaluation. |

### Eight-week academic mapping

- Week 1: literature and source confirmation / Phase 0.
- Week 2: complete audit and begin cleaning / Phase 1.
- Week 3: EDA, unit conversion, group splits / Phase 1.
- Week 4: feature engineering and baselines / Phase 2.
- Weeks 5–6: selected models, uncertainty and inverse design / Phases 2–4; start validated durability branch if time.
- Week 7: grouped validation, fatigue/creep evidence and API / Phases 5–6.
- Week 8: dashboard, demonstration, report and presentation / Phases 6–7.

Given the academic schedule, don't commit to all optional modules. Phase gates are more important than filling every week. Core steel predictor, trustworthy inference, inverse design, and at least one validated processing/durability exploration are the target.

---

## 11. Ready-to-use phase prompts

Keep this .md document at the repository root alongside the original datasets in a dedicated `data/raw/` folder (leave existing files where appropriate before audit). Copy just one prompt to Antigravity at a time.

### Initial prompt — Phase 0 only (use this first)

> Read this plan end-to-end and inspect the actual repository, project files and every supplied dataset. The user has four previously audited CSVs plus newly downloaded steel mechanical-property and Cambridge creep-rupture data. Do not assume filenames, columns, units, labels or cleaned counts for the new files. Locate source metadata, inspect all sheets/archive documentation, compare prior audit findings with local bytes, and verify the steel primary dataset and creep target mapping. Check composition basis, YS/UTS coverage, process information, source/license, duplicates, incomplete values, cross-source overlap and grouping/leakage risks. Produce data/manifests/datasets.csv, data/manifests/field_dictionary.json, reports/data_audit.md and reports/data_quality.json (or equivalent existing structure), plus a proposed supported-domain and target-specific schema. Report exactly which files/columns can be used for each module and what is unverifiable. No training, UI or broad architectural build yet. Stop for review with concrete audit artifacts and recommendations.

### Phase 1 prompt

> Based only on the approved audit and schema, implement reusable source adapters and deterministic cleaning, provenance tracking, unit normalization, EDA and leakage-resistant grouped train/calibration/test splits. Keep originals immutable. Include data validation tests, rejected-row logs, processed tables, and frozen splits. Report raw-to-usable sample counts and split group counts per target, verify no overlap, then stop for review. Do not tune models or build UI.

### Phase 2 prompt

> Train only the approved primary steel domain. Compare simple baseline, Ridge/RF/XGBoost or equivalent methods with grouped validation. Run chemistry-only, chemistry+processing and chemistry+processing+descriptors ablations on identical feasible splits. Save reproducible versioned pipelines and actual metrics/plots. Choose models using validation, then evaluate on the final untouched held-out groups. Document meaningful errors and physical inconsistency. No invented accuracy targets. Stop with evidence and model cards.

### Phase 3 prompt

> Implement a shared inference API/library using the actual fitted artifacts: validated input schema, unit-aware checks, applicability thresholds, nearest real material records, calibrated prediction intervals where supported, and global/local explanations. Evaluate held-out interval coverage, physical consistency and OOD behavior. Add tests. Do not claim confidence equals probability of structural safety.

### Phase 4 prompt

> Implement a bounded inverse alloy design and process exploration engine from approved steel models only. Search observed candidates first and then plausible local constrained perturbations; enforce locks, family bounds, composition balance and process validity. Display target feasibility, uncertainty and Pareto trade-offs. Benchmark on a hidden-label candidate pool versus simple observed/random retrieval. Only add more advanced optimization if evidence supports it. Do not claim that hypothetical candidates have been synthesized or experimentally verified.

### Phase 5 prompt

> For the approved fatigue-strength and creep-rupture files, build separate independently validated models, not a common lifetime model. First verify the test criterion/unit and treatment definitions. For fatigue, predict fatigue strength and compare process scenarios. For creep, parse the documented ASCII layout, model log10(rupture hours) using chemistry, treatment, stress and service temperature, compare empirical/physics-guided baseline and ML, and evaluate grouped splits, interval coverage and trend checks. If time is limited ship one validated engine (prefer creep for the lifetime concept) and defer the other. Keep limitations explicit: no future-strength estimate, operational RUL, maintenance decision, or arbitrary calendar countdown. Report all results and test evidence before UI integration.

### Phase 6 prompt

> Build the interactive engineering dashboard against only the real versioned model registry and API. Use the actual schema for controls, supported units, process options, constraints and evidence. Implement property prediction, data explorer, design studio, process views, model-evidence pages, and only approved validated durability modules. Show real estimates, intervals, nearest data, honest warnings and unavailable status. Build end-to-end checks and export. No mock graphs, fake metrics, dummy confidence or unsupported controls.

### Phase 7 prompt

> Run the full end-to-end verification suite, check representative supported and unsupported scenarios, verify every displayed result against actual artifacts, and document reproducibility, setup, model cards, evaluation, research basis, limitations, and a 5–7 minute live demo. Produce a concise technical evaluation report including any failed/negative findings. Do not add new modules before release acceptance.

---

## 12. Research and reference material

These are references for design choices, not evidence of AlloyLens performance. Verify bibliographic details and dataset rights when preparing the final academic report.

1. Hart et al., Machine learning for alloys, Nature Reviews Materials (2021). [DOI](https://doi.org/10.1038/s41578-021-00340-w) — overview of alloy prediction and discovery.
2. Wang et al., An optimized machine-learning model for mechanical properties prediction and domain knowledge clarification in quenched and tempered steels (2023). [DOI](https://doi.org/10.1016/j.jmrt.2023.03.215) — chemistry/process interactions, feature selection, explanatory process grids.
3. Sohail et al., Machine-learning design of ductile FeNiCoAlTa alloys with high strength, Nature (2025). [DOI](https://doi.org/10.1038/s41586-025-09160-2); [research repo](https://github.com/diegoxue/Active-learning-for-Record-Setting-Alloy) — inverse design and strength/ductility trade-off.
4. Wu & Hufnagel, Efficient searching of processing parameter space to enable inverse microstructural design of materials (2024). [DOI](https://doi.org/10.1016/j.actamat.2023.119562) — Bayesian and multi-objective search.
5. Probing out-of-distribution generalization in machine learning for materials (2025). [DOI](https://doi.org/10.1038/s43246-024-00731-w) — train-domain coverage and realistic generalization.
6. Small data machine learning in materials science (2023). [DOI](https://doi.org/10.1038/s41524-023-01000-z) — disciplined small-data workflow.
7. Borg et al., Expanded dataset of mechanical properties and observed phases of multi-principal element alloys (2020). [DOI](https://doi.org/10.1038/s41597-020-00768-9) — optional HEA domain, tensile versus compression distinction.
8. Prediction of the Fatigue Strength of Steel Based on Interpretable Machine Learning (2023). [DOI](https://doi.org/10.3390/ma16237354) — useful reference for NIMS-derived fatigue data, feature ablation and interpretation.
9. Machine learning-based fatigue life prediction of metal materials: Perspectives of physics-informed and data-driven hybrid methods (2023). [DOI](https://doi.org/10.1016/j.engfracmech.2023.109242) — distinction between experimental life and fatigue strength; future work if S–N data acquired.
10. [Cambridge MAP creep source and data documentation](https://www.phase-trans.msm.cam.ac.uk/map/data/materials/creeprupt-b.html) — rupture data definitions and original materials references.
11. [Birbilis et al. Steel Mechanical Properties Database](https://data.mendeley.com/datasets/jmwb9ddd43/1) — preferred main dataset.
12. [matminer project](https://github.com/hackingmaterials/matminer) — composition-based feature reference and datasets.

---

## 13. Definition of done

A completed project has a reproducible dataset-to-model-to-UI pipeline, tested YS and UTS prediction for a well-defined material family, actual model comparisons and ablation evidence, reliable input validation and transparent limitations, working inverse design and processing exploration, and a demo grounded in real measured material examples. A fatigue or creep extension is included only when its own dataset, target and evaluation are verified.

**Immediate action: load and audit actual data files. Do not launch Phase 1 before inspecting the newly acquired datasets and reviewing Phase 0.**

