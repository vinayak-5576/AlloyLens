# AlloyLens — Phase 6 Dashboard & API Blueprint

**Project:** RVCE Smart & AI Materials | **Status:** Phases 1–5 completed; Phase 6 integration only | **Audience:** Antigravity implementation agent

## 1. Mission and non-negotiable scope

Build an elegant, responsive, genuinely interactive materials-engineering research workbench around the existing Python engines. A professor should be able to predict mechanical properties, specify desired properties and search candidate alloys, compare treatment routes, explore creep rupture scenarios, and inspect measured evidence without touching a notebook.

Do not alter frozen data splits, fitted models, calibration artifacts, or benchmark outcomes. Read `AlloyLens_Antigravity_Final_Plan.md`, `docs/PROJECT_STATUS.md`, `docs/MODEL_CARDS.md`, the Phase 1–5 reports, existing engine interfaces and both registries before implementation. These are the source of truth; this blueprint describes the product and API rather than replacing scientifically verified definitions. No placeholder metrics, invented data, test labels used for optimization, fake remaining-life curves, or fake XAI. Never promote an unsupported prediction to a recommendation. Do not call this a certified engineering, safety, inspection, or maintenance tool.

### Integration gates before any UI work

- Confirm the primary and durability registry artifacts load successfully using SHA-256 verification. Preserve their versions and report hashes; no model refitting.
- Check scalar/batch primary predictions agree, exact units and schemas match, and observed versus hypothetical candidate provenance is preserved. API responses must contain finite JSON numbers or explicit nulls, not NaN/Infinity.
- **Fatigue guard:** the current `FatigueApplicabilityDomain.assess` checks chemistry but does not establish joint processing support. Before exposing the fatigue module, add a train-only, versioned route/condition applicability guard without changing trained models. At minimum, restrict selectable templates to complete observed compatible training recipes, verify active flags are binary, reject missing/invalid active-stage inputs and incompatible combinations, and label limited-evidence strata such as carburized steels. Restrict inclusion-enhanced F2 to validated measured inclusion inputs. If the guard cannot be validated, release F1 as observed-template comparison only or mark Fatigue Lab unavailable; never let arbitrary unsupported heat-treatment sliders produce confident results. Keep new guard metadata distinct from the frozen model registry.
- **Creep guard:** use the creep-specific domain and valid complete treatment templates; do not equate a subfamily-wide stress/temperature envelope with validation for every chemistry or treatment. Treat low-support queries as exploratory only. Verify exact Celsius-to-Kelvin conversion, cooling-code integrity, inactive-stage masking, positive finite inputs, and mutually consistent service temperature units. No unsupported points connected by an apparently valid curve.
- Display group-weighted intervals as nominal 90% prediction intervals, not confidence scores or simultaneous guarantees. Creep interval half-width is approximately 1.1145 log10(h), i.e. a factor of 13.018. Show the two transformed endpoints, not a misleading ±13 hours or a single calendar countdown.
- Confirm dataset redistribution permissions before exposing row-level exports; when unclear, show allowed aggregate evidence and individual case references locally, and export user inputs/model outputs without bundling original datasets.

## 2. Product navigation and visual identity

Desktop-first research workstation; responsive down to tablets and phones. Use React + TypeScript + Vite, a mature component/styling system (Tailwind optional), Plotly charts and FastAPI/Pydantic. Avoid a generic Streamlit screen, landing-page marketing, login/authentication systems, chatbots, unnecessary 3D, decorative KPI card grids, and fake loading animations. No paid service required for the local demo.

**Visual direction:** light technical lab theme. Off-white background (#F4F7F9), white work surfaces, ink/navy (#14283C), teal (#087F85) for selected controls, restrained blue (#3568A8) for predictions, amber (#B76E11) for low support, red (#B42318) for unsupported. Use humanist sans typography, tabular numerals, legible scientific labels, clean dividers and generous space. Reserve color for semantic meaning. Charts should use real uncertainty bands, measured vs predicted markers, log axes where scientifically appropriate, hover values and units. Do not use a glossy gradient or decorative imagery that displaces meaningful engineering data. An optional secondary dark theme is not required.

**Shell:** compact persistent left navigation, top header with active workspace title and model/data version, main canvas, collapsible Evidence Drawer. Desktop lab pages use a roughly 30% inputs / 70% results layout; mobile stacks inputs before results. The drawer displays support reasons, nearest experimental cases, model/version, assumptions, and limitations for the selected result. Breadcrumbs only where necessary. A persistent badge states that this is a research screening tool, not certified material qualification.

Navigation:

1. Overview
2. Property Lab
3. Design Studio
4. Process Explorer
5. Creep Life Lab
6. Fatigue Lab (gated)
7. Alloy Comparison
8. Data & Model Evidence

Each lab includes contextual help, a default valid training-derived preset loaded through the real backend, an explicit run/apply action, reset, loading/error/empty states, selected-result comparison/export, and visible unit labels. No result appears as valid before API response. Do not add duplicate headings or filler text.

## 3. Screen-by-screen implementation

### Overview — meaningful entry point

One line explaining the workbench; five task entry cards with direct actions (predict, design, compare routes, explore creep, evidence); fatigue displayed only if its verification gate passes. A compact summary of actual dataset counts, model availability and grouped validation evidence from report JSON, not inflated composite accuracy. A small workflow diagram (Chemistry + Processing → Property Estimate → Uncertainty + Evidence → Design / Durability) with domain-separated durability. Resume the last local session only if present. No full-page hero or splash screen hiding the tools.

### Property Lab — forward prediction

**Inputs:** actual steel composition schema in wt.%, selected observed steel preset or custom chemistry with editable element fields, grouped common/minor elements, total composition check and balance Fe action (explicit; respect locked Fe), validated processing route selection, supported-domain information. No independent contradictory treatment toggles. On a modified input, mark previous results stale until recomputed; no silent normalization.

**Outputs:** predicted YS (MPa), UTS (MPa), ductility (%), each with a point estimate and horizontal interval glyph showing lower/upper endpoints. Applicability state (Supported / Low support / Unsupported), physical consistency alert if YS > UTS or other failure, chemistry/process distance, nearest training reference IDs and measured properties clearly distinct from estimates. A selected-target contribution waterfall/bar chart using the actual engine explanation (ExtraTrees path decomposition or XGBoost TreeSHAP as appropriate); derived descriptor attribution is not an independently adjustable element. Show exact explanation method and 'association, not causation.' Support status and physical warnings must be visible before any save/recommend action. Unsupported estimates, if retained internally, may only appear behind a diagnostic disclosure and have no calibrated interval.

### Design Studio — main differentiator

**Inputs:** min/max constraints for YS, UTS, ductility; selected allowed coherent routes; element bounds, locks and Fe balance; search budget capped by server policy; repeatable seed in advanced options. Show impossible/conflicting constraints and estimate runtime, never promise findings. Provide an explicitly moderate exploratory preset and a challenging preset from the training-derived examples. Use the existing inverse design engine, not a new browser heuristic.

**Results:** summary of evaluated, supported, nominal and interval-screened candidate counts plus rejection reasons; tabs for interval-screened, nominal-only and near misses. If no interval-screened match, state this plainly and show shortfalls; never auto-relabel nominal as robust. Main plot: interactive UTS versus ductility Pareto scatter (YS accessible through hover/axis selection), distinct measured training seeds versus hypothetical candidates, visually highlight Pareto frontier and selection; mark target constraints where relevant. Plot only actual returned candidate points, label if result is truncated/top-K. Clicking a point selects the candidate, loads composition and full route, estimates/intervals, XAI if available and nearest training evidence. Side-by-side comparison table with PIs, lock/bounds compliance, provenance and support. Allow a candidate to open in Property Lab or Process Explorer with exact full payload. Export only selected results and their assumptions.

### Process Explorer — same chemistry, different treatment

Select a steel preset or import an exact valid composition from Property Lab/Design Studio. Compare observed, coherent training `route_id` templates without changing chemistry; the engine decides support. Show coordinated strength/ductility interval chart, sortable table, Pareto scatter, and selected-route difference relative to a user-chosen baseline. Use MPa and percentage points, not mixed unlabeled axes. Show full route context and actual nearby evidence; never claim causal heat-treatment effects. Do not offer arbitrary continuous temperature controls for the primary steel engine. Low-support rows clearly exploratory, unsupported rows disabled for recommendation. Clicking a route opens Property Lab with full payload.

### Creep Life Lab — time-dependent materials simulation

Separate Cambridge dataset and model; do not silently carry primary steel composition or processing into the creep schema. Select a supported creep subfamily/preset with complete chemistry and observed treatment data; allow bounded advanced custom chemistry only when validated. Service controls: applied uniaxial material stress (MPa) and temperature (°C or K; backend K), not pressure. Fixed chemistry and processing for scenario curves. Show normalized input and whether annealing is active.

**Result layout:** top estimate in rupture hours, transformed 90% interval endpoints and multiplicative width; optional days/years conversion only under constant tested conditions, not safe remaining life. Two coordinated interactive plots on log10(hours) y scale: stress vs rupture hours at fixed temperature, and temperature vs rupture hours at fixed stress. Use uncertainty bands only where the engine provides valid intervals, visually distinguish low-support points, gaps for unsupported points, and show measured neighboring tests as separate markers with their own conditions. Trend-check summary for comparable supported steps, not a guarantee of global monotonicity.

**Compare scenarios A/B:** same validated material state, separate stress/temperature inputs, estimate, interval and support for each; show estimated ratio only if both supported, with explicit warning that this is a model-based comparison and not a calibrated ratio interval. Optionally compare to a hypothetical user-specified study horizon, using non-safety terminology and labeling uncertainty crossing that horizon. Do not add damage percentages, wear gauges, survival probability, failure countdown, inspection schedule or RUL. Explicitly state the failure-only empirical test context and constant conditions assumption. A design candidate cannot be automatically assigned creep life unless separately mapped and validated within the creep domain.

### Fatigue Lab — conditional release

Use rotating-bending fatigue strength at 10^7 cycles in MPa. Select observed coherent treatment templates; expose process-design F1 by default and F2 only when actual measured inclusion inputs are supplied and validated. Show estimate, interval, chemistry and treatment support separately, measured nearby records, and a comparison of supported process templates. No cycles-to-failure chart, arbitrary frequency, S-N curve or operational fatigue life claim. Warn about limited calibration/test group coverage in carburized steels. If not verified, display a concise unavailable reason rather than fake functionality.

### Alloy Comparison — cross-page handoff

Local session comparison tray supports 2–4 primary alloy candidates or same-domain predicted cases (creep-to-creep, fatigue-to-fatigue only). Compare chemistry and exact processes via table/difference views, identical property axes with error bars, and provenance (measured / model estimate / hypothetical). Do not compare incompatible targets across domains or reinterpret composition across different schemas. Remove/reorder entries, export a reproducible comparison. Client-side state includes source engine, schema/model version, payload and result; never edits model outputs.

### Data & Model Evidence — research credibility

Two tabs: Dataset Explorer and Model Evidence. Dataset Explorer uses API-provided metadata/aggregates, filter by dataset and split/subfamily/route, actual target distribution histograms (creep hours on log scale), chemistry vs property scatter, representative rows where license allows, source and exclusions/duplicate counts. Do not conflate raw and usable counts. Model Evidence serves measured JSON/CSV or backend-produced summaries from Phase 2–5 reports: baseline/E1–E3 comparison, grouped CV/test metrics and residuals, calibration coverage and widths, OOD-stratified error, inverse benchmark (including supported-random comparison; Q0 exploratory, Q5 infeasible in evaluated space), creep empirical/LMP/hybrid comparison, fatigue F1 vs F2, group counts, model cards and weaknesses. Use actual saved metrics and plots or faithful charts from structured artifacts; no unsupported feature importance or universal accuracy. Provide denominators and units. Report the limited group counts and non-guaranteed interval coverage.

## 4. API contract and integration architecture

Implement a thin FastAPI layer over `src/alloylens` existing engines. Load models/applicability once at application startup with integrity checks, from trusted local artifacts only. JSON requests/responses with validated Pydantic models, explicit unit fields and typed result status. Prefer extending existing engine schemas rather than duplicating model logic. Make unavailable engines explicit. API prefix `/api/v1`; proposed endpoints may be refined to fit actual schemas, but document all changes:

| Method and endpoint | Purpose |
|---|---|
| GET `/health` | startup/model availability and artifact version IDs; no local secret paths |
| GET `/schema/{engine}` | fields, units, valid options, model constraints, support policy |
| GET `/presets/{engine}` | validated training-derived preset IDs and full allowed payloads |
| GET `/steel/routes` | coherent route catalog from existing design module |
| POST `/steel/predict` | `SteelInferenceEngine` validated scalar prediction/explanation |
| POST `/steel/design` | `InverseAlloyDesigner.search`, constrained budget and seed |
| POST `/steel/process-explore` | `ProcessExplorer.explore`, exact composition |
| POST `/creep/predict` | `CreepInferenceEngine.predict` |
| POST `/creep/explore` | `CreepScenarioExplorer.explore` |
| POST `/fatigue/predict` | gated F1/F2 model |
| POST `/fatigue/compare` | gated observed-route comparison |
| GET `/evidence/{report}` | approved, versioned report summaries/metrics only |
| GET `/datasets` | dataset metadata and aggregate summaries |
| GET `/datasets/{id}/summary` | allowlisted, bounded filters and aggregates |
| POST `/export` | reproducible JSON/CSV or print-friendly HTML from selected results |

Use correct 400/422 errors for bad input, 503 for unavailable engines, bounded timeouts and request limits for search and plots. Return scientifically unsupported as a normal structured result (status, reasons, no reliable interval), not an HTTP crash. Sanitize error details and prevent arbitrary file reads or joblib uploads. Use local development proxy/CORS only as needed; no credentials or unrelated network integrations. API response envelope includes engine/model version, inputs + units, status, outputs, interval method/nominal coverage, support and reasons, provenance/evidence, disclaimers and limitations. Frontend parses types and doesn't calculate predictions; UI may convert/display units and compute simple derived comparisons only with clear labels. Handle concurrent requests, cancel stale UI requests, and avoid automatic search on every keystroke.

## 5. Implementation sequence and acceptance gates

**6A — API:** implement schemas, health, registry startup, presets, prediction, process/design, durability, evidence and data endpoints. Add integration tests for scalar parity with Python, invalid/unsupported input, exact units, null/NaN handling, artifact corruption, route constraints, budget caps and absent models. Document example requests/OpenAPI. Stop briefly and report working endpoints before UI scaffolding.

**6B — Shell and Property Lab:** responsive navigation, theme, typed API client, validated composition/route controls, result cards with interval whiskers, explanation and drawer. Verify a real training preset and unsupported case visually against API. Establish shared chart and state components.

**6C — Design + Process:** build the signature labs and cross-navigation. Check exact candidate provenance, interval vs nominal vs near miss tabs, genuine zero-match case, Pareto chart labels, same-chemistry route comparison and deterministic search. Compare supported-random benchmark in evidence only; no synthetic demo numbers.

**6D — Durability:** creep scenario plots and compare workflow, warnings; include fatigue only after guard tests. Check stress/temperature units, asymmetric rupture interval (= multiplicative), unsupported curve gaps, limited-evidence warnings and no RUL claims.

**6E — Evidence, comparison and export:** real reports and dataset metadata; selection tray, export with model/data provenance and assumptions. Add printable report layout, no restricted raw dataset redistribution. All pages support keyboard navigation, meaningful accessible labels, color-independent status, readable chart labels and responsive layout. Test empty/loading/error/stale state and no hidden controls.

**6F — Local launch and verification:** provide one-command or documented reliable Windows-compatible local launch for backend/frontend, dependency pinning and `README` instructions. Use the existing `.venv` for Python. Do not silently install dependencies outside the project. Run full existing test suite plus API and frontend tests, build frontend successfully, inspect screenshots at desktop and mobile, exercise real user journeys and confirm rendered values match engine outputs. You may add new tests, guard metadata, frontend/backend code and documentation; do not change frozen trained models or original datasets. Record changed files, test counts, measured runtime, actual screenshot paths and known limitations in `reports/phase6_report.md`; update `docs/PROJECT_STATUS.md`. No deployment without user approval. Stop at Phase 6 review.

## 6. Demo acceptance journey (no fabricated values)

1. Open Overview, show source data/engine availability and grouped validation context.
2. Predict from a real supported steel preset, explain an actual feature contribution, expose a low-support or blocked case and why it is blocked.
3. Specify a realistic design target, lock chemistry elements, run budgeted search and select a Pareto candidate. Explicitly show nominal vs interval-screened results, including a real zero-screened case. Export selected design.
4. Open that candidate in Process Explorer; compare two supported coherent routes, keeping composition unchanged. Label association rather than causation.
5. Switch to a separate creep preset, change applied stress or temperature, compare two supported scenarios and inspect the broad hour intervals. Explain that estimated rupture hours under constant conditions are not remaining service life.
6. Optionally compare validated fatigue templates; show actual target test context. Open Model Evidence to demonstrate grouped splits, benchmark and failure modes.

**Definition of done:** a scientist or faculty member can complete every demonstrated workflow using real model outputs and evidence, reproduce selected results, and distinguish measured, estimated, hypothetical, nominal, interval-screened and unsupported cases. Deliver a credible instrument, not merely a pretty wrapper around regressors.
