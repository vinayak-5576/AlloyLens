export type ApplicabilityStatus = 'supported' | 'low_support' | 'unsupported'

export interface HealthEngineStatus {
  available: boolean
  engine_id?: string | null
  model_id?: string | null
  model_ids?: string[]
  version?: string | null
  guard_version?: string | null
  dataset_sha256_prefix?: string | null
  error?: string | null
}

export interface HealthResponse {
  status: 'ok' | 'degraded'
  api_version: string
  engines: {
    steel: HealthEngineStatus
    creep: HealthEngineStatus
    fatigue: HealthEngineStatus
  }
  screening_notice: string
}

export interface ElementBound {
  min: number
  max: number
  median?: number
  q99?: number
}

export interface SteelSchema {
  engine_id: string
  engine_version: string
  elements_wt_pct: string[]
  element_bounds_train: Record<string, ElementBound>
  cluster_options: Record<string, { display_name: string; blocked: boolean }>
  route_flags_binary: string[]
  quench_media: string[]
  cooling_modes: string[]
  units: Record<string, string>
  targets: string[]
  blocked_clusters: number[]
  max_design_budget: number
  disclaimer: string
}

export interface SteelPredictPayload {
  [element: string]: number | string | boolean | undefined
  Al: number
  Cu: number
  Mn: number
  N: number
  Ni: number
  Ti: number
  S: number
  Fe: number
  Zr: number
  P: number
  Si: number
  V: number
  Mo: number
  Co: number
  C: number
  Nb: number
  B: number
  Cr: number
  cluster_id: number
  quench_medium: string
  cooling_mode: string
  route_carburized: number
  route_mock_or_pseudo_carburized: number
  route_normalized: number
  route_annealed: number
  route_quenched: number
  route_tempered: number
  route_cold_worked: number
  route_hot_rolled: number
  route_grade_spec_only: number
  explain?: boolean
}

export interface SteelPreset {
  preset_id: string
  label: string
  provenance: string
  payload: SteelPredictPayload
  observed_reference_targets: {
    ys_mpa: number
    uts_mpa: number
    ductility_pct: number
  }
}

export interface SteelRoute {
  route_id: string
  cluster_id: number
  cluster_display_name: string
  quench_medium: string
  cooling_mode: string
  train_count: number
  route_summary: string
  route_carburized: number
  route_mock_or_pseudo_carburized: number
  route_normalized: number
  route_annealed: number
  route_quenched: number
  route_tempered: number
  route_cold_worked: number
  route_hot_rolled: number
  route_grade_spec_only: number
}

export interface ConformalInterval {
  nominal_coverage: number
  method: string
  half_width: number
  lower: number
  upper: number
  note: string
}

export interface FeatureContribution {
  feature: string
  display_name?: string
  contribution: number
  feature_value?: number | string | null
  category?: string
}

export interface LocalExplanation {
  method: string
  baseline_prediction: number
  raw_prediction: number
  additivity_residual?: number
  category_net_contributions?: Record<string, number>
  top_contributions: FeatureContribution[]
  chemistry_contributions?: FeatureContribution[]
  processing_contributions?: FeatureContribution[]
  note?: string
  contributions?: FeatureContribution[]
  base_value?: number
  prediction?: number
  association_notice?: string
}

export interface TargetPrediction {
  value: number
  unit: string
  calibrated_interval_90: ConformalInterval | null
  interval_unavailable_reason: string | null
  local_explanation: LocalExplanation | null
  model_id: string
  model_version: string
}

export interface NearestReference {
  record_id: string
  grade_name_raw?: string
  cluster_id: number
  cluster_display_name?: string
  linf_wt_pct: number
  measured_ys_mpa: number
  measured_uts_mpa: number
  measured_ductility_pct: number
}

export interface ApplicabilityInfo {
  status: ApplicabilityStatus
  reliable_inference_allowed: boolean
  reasons: string[]
  overall_linf_wt_pct: number
  same_cluster_linf_wt_pct: number | null
  nearest_train_references: NearestReference[]
}

export interface SteelPredictResponse {
  engine: string
  model_version: string
  status: 'ok' | 'blocked_unsupported'
  reliable_inference_allowed: boolean
  applicability: ApplicabilityInfo
  physical_validity: {
    is_physically_consistent: boolean
    warnings: string[]
  }
  predictions: {
    ys_mpa: TargetPrediction
    uts_mpa: TargetPrediction
    ductility_pct: TargetPrediction
  }
  nearest_experimental_references: NearestReference[]
  provenance: {
    engine_id: string
    registry_version: string
    dataset_id: string
    dataset_clean_sha256: string
    split_manifest_sha256: string
    calibration_rows: number
    calibration_groups: number
  }
  interval_policy: {
    method: string
    nominal_coverage: number
    note: string
  }
  limitations: string[]
  disclaimer: string
}

export interface DesignCandidate {
  composition_wt_pct: Record<string, number>
  route_id: string
  cluster_id: number
  route_summary: string
  candidate_source: 'observed_training_seed' | 'local_perturbation'
  is_hypothetical_unvalidated: boolean
  observed_seed_record_id: string | null
  applicability_status: ApplicabilityStatus
  overall_linf_wt_pct: number
  same_cluster_linf_wt_pct: number | null
  nearest_train_reference: NearestReference | null
  ys_mpa: number
  uts_mpa: number
  ductility_pct: number
  intervals_90: {
    ys_mpa: { lower: number; upper: number } | null
    uts_mpa: { lower: number; upper: number } | null
    ductility_pct: { lower: number; upper: number } | null
  }
  interval_satisfied?: boolean
  nominal_satisfied?: boolean
  nominal_shortfalls?: Record<string, number>
  interval_shortfalls?: Record<string, number>
  pareto_rank_interval?: number
  is_pareto_optimal_interval?: boolean
  pareto_rank_nominal?: number
  is_pareto_optimal_nominal?: boolean
  local_explanations?: Record<string, LocalExplanation | null>
  nearest_train_references?: NearestReference[]
}

export interface SteelDesignResponse {
  engine: string
  model_version: string
  status: 'interval_matches_found' | 'nominal_matches_only' | 'no_feasible_candidates'
  status_explanation: string
  warnings: string[]
  runtime_seconds: number
  search_summary: {
    seed: number
    budget_requested: number
    top_k_limit?: number
    near_miss_limit?: number
    candidates_evaluated: number
    observed_seed_count: number
    hypothetical_count: number
    rejected_counts: Record<string, number>
    valid_supported_count: number
    interval_feasible_count: number
    nominal_feasible_count: number
    nominal_only_feasible_count?: number
    near_miss_count: number
  }
  recommendations: DesignCandidate[]
  pareto_frontier_interval: DesignCandidate[]
  pareto_frontier_nominal: DesignCandidate[]
  nominal_alternatives: DesignCandidate[]
  nominal_only_alternatives?: DesignCandidate[]
  near_misses: DesignCandidate[]
  disclaimer: string
  limitations: string[]
}

export interface ProcessRouteEntry {
  route_id: string
  cluster_id: number
  cluster_display_name: string
  route_summary: string
  train_route_count: number
  applicability_status: ApplicabilityStatus
  reliable_inference_allowed: boolean
  same_cluster_linf_wt_pct: number | null
  applicability_reasons: string[]
  is_physically_consistent: boolean
  physical_warnings: string[]
  ys_mpa: number
  uts_mpa: number
  ductility_pct: number
  intervals_90: {
    ys_mpa: ConformalInterval | null
    uts_mpa: ConformalInterval | null
    ductility_pct: ConformalInterval | null
  }
  is_pareto_optimal: boolean
  pareto_rank: number | null
}

export interface SteelProcessExploreResponse {
  engine: string
  model_version: string
  supported_routes: ProcessRouteEntry[]
  low_support_routes: ProcessRouteEntry[]
  unsupported_or_invalid_routes: ProcessRouteEntry[]
  pareto_optimal_routes: ProcessRouteEntry[]
  tradeoff_summary: {
    n_supported_routes: number
    n_low_support_routes: number
    n_unsupported_or_invalid_routes: number
    n_pareto_optimal_supported: number
    ys_span_mpa?: number
    uts_span_mpa?: number
    ductility_span_pct?: number
  }
  runtime_seconds: number
  disclaimer: string
  limitations: string[]
}

export interface DatasetManifestRecord {
  dataset_id: string
  alloy_family: string
  source_author_year: string
  license_reuse_status: string
  raw_rows: number
  usable_rows?: number
  quarantined: boolean
  summary_available: boolean
  split_summary?: Record<string, { rows: number; groups: number }>
}

export interface EvidenceDrawerPayload {
  title: string
  status: ApplicabilityStatus
  reliable: boolean
  provenanceLabel: string
  modelVersion: string
  reasons: string[]
  overallDistanceWtPct?: number | null
  clusterDistanceWtPct?: number | null
  physicalWarnings?: string[]
  nearestReferences?: NearestReference[]
  intervalPolicy?: string
  limitations?: string[]
  disclaimer: string
}

export interface CreepSchema {
  engine_id: string
  engine_version: string
  elements_wt_pct: string[]
  element_bounds_train: Record<string, ElementBound>
  subfamily_bounds_train: Record<
    string,
    { n_rows: number; n_groups: number; stress_min: number; stress_max: number; temp_k_min: number; temp_k_max: number }
  >
  supported_subfamilies: string[]
  blocked_subfamilies: string[]
  cooling_codes: Record<string, string>
  units: Record<string, string>
  calibration: {
    selected_method: string
    selected_half_width_log10: number
    selected_multiplicative_factor: number
    nominal_coverage: number
  }
  disclaimer: string
}

export interface CreepPredictPayload {
  [key: string]: number | null | undefined
  C: number
  Si: number
  Mn: number
  P: number
  S: number
  Cr: number
  Mo: number
  W: number
  Ni: number
  Cu: number
  V: number
  Nb: number
  N: number
  Al: number
  B: number
  Co: number
  Ta: number
  O: number
  Re: number
  rupture_stress_mpa: number
  temperature_k?: number | null
  temperature_c?: number | null
  norm_temp_k: number
  norm_time_h: number
  norm_cooling_code: number
  temper_temp_k: number
  temper_time_h: number
  temper_cooling_code: number
  is_annealed: number
  anneal_temp_k?: number | null
  anneal_time_h?: number | null
  anneal_cooling_code?: number | null
}

export interface CreepPreset {
  preset_id: string
  label: string
  subfamily: string
  provenance: string
  payload: CreepPredictPayload
  observed_reference_targets: { lifetime_h: number; log10_lifetime_h: number }
}

export interface CreepIntervalHours {
  nominal_coverage: number
  method: string
  half_width_log10: number
  multiplicative_factor: number
  lower_hours: number
  upper_hours: number
  lower_log10_h: number
  upper_log10_h: number
  note: string
}

export interface CreepNearestTest {
  record_id: string
  steel_subfamily: string
  chem_linf_wt_pct: number
  rupture_stress_mpa: number
  temperature_k: number
  measured_lifetime_h: number
}

export interface CreepPredictResponse {
  engine: string
  model_version: string
  status: 'ok' | 'blocked_unsupported'
  reliable_inference_allowed: boolean
  inputs_normalized: {
    rupture_stress_mpa: number
    temperature_k: number
    temperature_c: number
    subfamily: string
    is_annealed: number
  }
  prediction: {
    estimated_rupture_hours: number
    log10_rupture_hours: number
    unit: string
    calibrated_interval_90: CreepIntervalHours | null
    interval_unavailable_reason: string | null
  }
  applicability: {
    status: ApplicabilityStatus
    reliable_inference_allowed: boolean
    subfamily: string
    reasons: string[]
    chem_linf_wt_pct: number
    joint_stress_temp_z_dist: number | null
    treatment_z_dist: number | null
    nearest_experimental_tests: CreepNearestTest[]
  }
  nearest_experimental_tests: CreepNearestTest[]
  limitations: string[]
  disclaimer: string
}

export interface CreepCurvePoint {
  rupture_stress_mpa: number
  temperature_k: number
  temperature_c?: number
  estimated_rupture_hours: number | null
  log10_rupture_hours: number | null
  calibrated_interval_90: CreepIntervalHours | null
  applicability_status: ApplicabilityStatus
  reliable_inference_allowed: boolean
  is_exploratory_low_support: boolean
  is_gap: boolean
}

export interface CreepExploreResponse {
  engine: string
  model_version: string
  base_condition: CreepPredictResponse
  stress_life_curve: CreepCurvePoint[]
  temperature_life_curve: CreepCurvePoint[]
  trend_consistency: {
    supported_stress_steps: number
    stress_monotonicity_violations: number
    supported_temp_steps: number
    temp_monotonicity_violations: number
  }
  disclaimer: string
  limitations: string[]
}

export interface FatigueObservedRecipe {
  recipe_id: string
  label: string
  flags: Record<string, number>
  train_row_count: number
  train_group_count: number
  active_param_columns: string[]
  param_bounds: Record<string, ElementBound>
  default_ht_params: Record<string, number | null>
  limited_evidence: boolean
  warnings: string[]
}

export interface FatigueSchema {
  engine_id: string
  engine_version: string
  guard_version: string
  elements_wt_pct: string[]
  element_bounds_train: Record<string, ElementBound>
  redratio_bounds_train: ElementBound
  stage_flags_binary: string[]
  heat_treatment_cols: string[]
  inclusion_cols_f2_only: string[]
  inclusion_bounds_f2: Record<string, ElementBound>
  observed_recipes: FatigueObservedRecipe[]
  units: Record<string, string>
  disclaimer: string
}

export interface FatiguePredictPayload {
  [key: string]: number | string | null | undefined
  C: number
  Si: number
  Mn: number
  P: number
  S: number
  Ni: number
  Cr: number
  Cu: number
  Mo: number
  RedRatio: number
  NT?: number | null
  THT?: number | null
  THt?: number | null
  THQCr?: number | null
  CT?: number | null
  Ct?: number | null
  DT?: number | null
  Dt?: number | null
  QmT?: number | null
  TT?: number | null
  Tt?: number | null
  TCr?: number | null
  has_through_hardening: number
  has_carburizing: number
  has_diffusion: number
  has_tempering: number
  dA?: number | null
  dB?: number | null
  dC?: number | null
  feature_set?: 'F1_process_design' | 'F2_enhanced_inclusions'
}

export interface FatiguePreset {
  preset_id: string
  label: string
  limited_evidence: boolean
  provenance: string
  payload: FatiguePredictPayload
  observed_reference_targets: { fatigue_strength_mpa: number }
}

export interface FatiguePredictResponse {
  engine: string
  model_version: string
  feature_set: string
  status: 'ok' | 'blocked_unsupported'
  reliable_inference_allowed: boolean
  limited_evidence: boolean
  warnings: string[]
  prediction: {
    fatigue_strength_mpa: number
    unit: string
    calibrated_interval_90: {
      nominal_coverage: number
      method: string
      half_width_mpa: number
      lower_mpa: number
      upper_mpa: number
    } | null
    interval_unavailable_reason?: string | null
  }
  applicability: {
    status: ApplicabilityStatus
    chemistry_status: ApplicabilityStatus
    route_status: ApplicabilityStatus
    reliable_inference_allowed: boolean
    reasons: string[]
    chem_linf_wt_pct: number
    nearest_experimental_tests: Array<{
      record_id: string
      has_carburizing: number
      TT_C: number | null
      measured_fatigue_strength_mpa: number
      chem_linf_wt_pct: number
    }>
  }
  route_guard: {
    route_supported: boolean
    route_status: ApplicabilityStatus
    recipe_id: string | null
    recipe_label: string
    limited_evidence: boolean
    reasons: string[]
    warnings: string[]
  }
  nearest_experimental_tests: Array<{
    record_id: string
    has_carburizing: number
    TT_C: number | null
    measured_fatigue_strength_mpa: number
    chem_linf_wt_pct: number
  }>
  limitations: string[]
  disclaimer: string
}

export interface FatigueCompareResponse {
  engine: string
  feature_set: string
  guard_version: string
  comparisons: Array<{
    recipe_id: string
    recipe_label: string
    flags: Record<string, number>
    train_row_count: number
    train_group_count: number
    limited_evidence: boolean
    warnings: string[]
    status: string
    reliable_inference_allowed: boolean
    applicability_status: ApplicabilityStatus
    reasons: string[]
    fatigue_strength_mpa: number | null
    calibrated_interval_90: {
      nominal_coverage: number
      method: string
      half_width_mpa: number
      lower_mpa: number
      upper_mpa: number
    } | null
    used_payload: Record<string, unknown>
  }>
  disclaimer: string
}

export interface DatasetSummaryResponse {
  dataset_id: string
  total_clean_rows: number
  filtered_rows: number
  group_count: number | null
  missingness_pct: Record<string, number>
  histograms: Record<string, Array<{ bin_start: number; bin_end: number; count: number }>>
  distributions: Record<string, Record<string, number>>
  reference_sample_limit: number
  reference_sample: Array<Record<string, unknown>>
  redistribution_note: string
}

export type ComparisonDomain = 'primary_steel' | 'creep' | 'fatigue'

export interface ComparisonTrayItem {
  id: string
  domain: ComparisonDomain
  label: string
  routeOrCondition: string
  provenance: string
  modelVersion: string
  status: ApplicabilityStatus
  reliable: boolean
  composition: Record<string, number>
  payload: Record<string, unknown>
  metrics: Record<string, { value: number | null; lower?: number | null; upper?: number | null; unit: string }>
  disclaimer: string
}
