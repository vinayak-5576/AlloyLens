import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import Plotly from 'plotly.js-dist-min'
import { EvidenceDrawer } from '../components/EvidenceDrawer'
import { ApplicabilityBadge } from '../components/StatusBadges'
import { AlloyComparisonPage } from '../pages/AlloyComparisonPage'
import { CreepLifeLabPage } from '../pages/CreepLifeLabPage'
import { PropertyLabPage } from '../pages/PropertyLabPage'
import App from '../App'

vi.mock('plotly.js-dist-min', () => ({
  default: {
    react: vi.fn().mockResolvedValue(undefined),
    purge: vi.fn(),
    Plots: { resize: vi.fn() },
  },
}))

const mockHealth = {
  status: 'ok',
  api_version: '1.0.0-phase6a',
  engines: {
    steel: { available: true, engine_id: 'primary_steel_engine_v1', version: '1.0.0-phase3', dataset_sha256_prefix: '66dfbd110e18' },
    creep: { available: true, model_id: 'creep_rupture_v1', version: '1.0.0-phase5' },
    fatigue: { available: true, guard_version: '1.0.0-phase6a' },
  },
  screening_notice: 'Research screening tool only.',
}

const mockSchema = {
  engine_id: 'primary_steel_engine_v1',
  engine_version: '1.0.0-phase3',
  elements_wt_pct: ['Fe', 'C', 'Mn', 'Cr', 'Mo'],
  element_bounds_train: {
    Fe: { min: 55, max: 99.8 },
    C: { min: 0.0, max: 1.5 },
    Mn: { min: 0.0, max: 2.5 },
    Cr: { min: 0.0, max: 18.0 },
    Mo: { min: 0.0, max: 3.0 },
  },
  cluster_options: { '6': { display_name: 'C06', blocked: false } },
  route_flags_binary: [],
  quench_media: ['oil'],
  cooling_modes: ['oil'],
  units: { ys_mpa: 'MPa' },
  targets: ['ys_mpa', 'uts_mpa', 'ductility_pct'],
  blocked_clusters: [11],
  max_design_budget: 500,
  disclaimer: 'Screening only',
}

const mockPresetPayload = {
  Al: 0, Cu: 0, Mn: 0.8, N: 0, Ni: 0, Ti: 0, S: 0.02, Fe: 98.4, Zr: 0,
  P: 0.02, Si: 0.25, V: 0, Mo: 0.25, Co: 0, C: 0.26, Nb: 0, B: 0, Cr: 0,
  cluster_id: 6, quench_medium: 'oil', cooling_mode: 'oil',
  route_carburized: 0, route_mock_or_pseudo_carburized: 0, route_normalized: 1,
  route_annealed: 0, route_quenched: 1, route_tempered: 1,
  route_cold_worked: 0, route_hot_rolled: 0, route_grade_spec_only: 0,
}

const mockPredictRes = {
  engine: 'primary_steel_engine',
  model_version: '1.0.0-phase3',
  status: 'ok',
  reliable_inference_allowed: true,
  applicability: {
    status: 'supported',
    reliable_inference_allowed: true,
    reasons: ['Within supported steel domain'],
    overall_linf_wt_pct: 0.01,
    same_cluster_linf_wt_pct: 0.02,
    nearest_train_references: [],
  },
  physical_validity: { is_physically_consistent: true, warnings: [] },
  predictions: {
    ys_mpa: {
      value: 700, unit: 'MPa',
      calibrated_interval_90: { nominal_coverage: 0.9, method: 'group_weighted', half_width: 289.5, lower: 410.5, upper: 989.5, note: 'GW' },
      interval_unavailable_reason: null,
      local_explanation: {
        method: 'exact_tree_path_saabas',
        baseline_prediction: 620.2,
        raw_prediction: 700.0,
        top_contributions: [
          { feature: 'route_tempered', category: 'processing', contribution: 89.9 },
          { feature: 'cluster_id', category: 'processing', contribution: -24.9 },
        ],
        note: 'Feature contributions reflect statistical model associations, not causal metallurgical laws.',
      },
      model_id: 'ys', model_version: '1',
    },
    uts_mpa: {
      value: 900, unit: 'MPa',
      calibrated_interval_90: { nominal_coverage: 0.9, method: 'group_weighted', half_width: 237.6, lower: 662.4, upper: 1137.6, note: 'GW' },
      interval_unavailable_reason: null,
      local_explanation: {
        method: 'exact_tree_path_saabas',
        baseline_prediction: 825.3,
        raw_prediction: 900.0,
        top_contributions: [
          { feature: 'carbide_formers_wt_pct', category: 'descriptors', contribution: 64.2 },
          { feature: 'Fe', category: 'chemistry', contribution: -18.5 },
        ],
        note: 'Feature contributions reflect statistical model associations, not causal metallurgical laws.',
      },
      model_id: 'uts', model_version: '1',
    },
    ductility_pct: {
      value: 16.5, unit: '%',
      calibrated_interval_90: { nominal_coverage: 0.9, method: 'group_weighted', half_width: 8.6, lower: 7.9, upper: 25.1, note: 'GW' },
      interval_unavailable_reason: null,
      local_explanation: {
        method: 'exact_treeshap',
        baseline_prediction: 19.16,
        raw_prediction: 16.5,
        top_contributions: [
          { feature: 'C', category: 'chemistry', contribution: -2.15 },
          { feature: 'cluster_id', category: 'processing', contribution: 0.88 },
        ],
        note: 'Feature contributions reflect statistical model associations, not causal metallurgical laws.',
      },
      model_id: 'duc', model_version: '1',
    },
  },
  nearest_experimental_references: [],
  provenance: { engine_id: 'p', registry_version: '1', dataset_id: 'b', dataset_clean_sha256: 'x', split_manifest_sha256: 'y', calibration_rows: 268, calibration_groups: 54 },
  interval_policy: { method: 'group_weighted', nominal_coverage: 0.9, note: 'Nominal 90%' },
  limitations: ['Cluster 11 blocked'],
  disclaimer: 'Research screening only.',
}

describe('AlloyLens Frontend Phase 6B-6C', () => {
  it('renders color-independent status pills', () => {
    render(
      <div>
        <ApplicabilityBadge status="supported" />
        <ApplicabilityBadge status="low_support" />
        <ApplicabilityBadge status="unsupported" />
      </div>
    )
    expect(screen.getByText('Supported')).toBeInTheDocument()
    expect(screen.getByText('Low support (exploratory)')).toBeInTheDocument()
    expect(screen.getByText('Unsupported / Blocked')).toBeInTheDocument()
  })

  it('renders EvidenceDrawer details and disclaimers when open', () => {
    render(
      <EvidenceDrawer
        open={true}
        onClose={() => {}}
        evidence={{
          title: 'AISI 4140 Test Case',
          status: 'low_support',
          reliable: true,
          provenanceLabel: 'Model Estimate',
          modelVersion: '1.0.0-phase3',
          reasons: ['L_inf distance exceeds median threshold'],
          overallDistanceWtPct: 0.14,
          disclaimer: 'Research screening tool only.',
          nearestReferences: [
            {
              record_id: 'STEEL_0010',
              cluster_id: 6,
              linf_wt_pct: 0.14,
              measured_ys_mpa: 680,
              measured_uts_mpa: 890,
              measured_ductility_pct: 17,
            },
          ],
        }}
      />
    )
    expect(screen.getByText('AISI 4140 Test Case')).toBeInTheDocument()
    expect(screen.getByText('STEEL_0010')).toBeInTheDocument()
    expect(screen.getByText('Research screening tool only.')).toBeInTheDocument()
  })

  it('renders shell navigation, disclaimer badge, and Overview live API data', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: string) => {
        if (url.includes('/health')) return new Response(JSON.stringify(mockHealth))
        if (url.includes('/datasets')) {
          return new Response(
            JSON.stringify({
              datasets: [
                { dataset_id: 'birbilis_steel_2025', alloy_family: 'Steels', raw_rows: 3234, usable_rows: 1942, quarantined: false, summary_available: true },
              ],
            })
          )
        }
        if (url.includes('/evidence/phase2')) {
          return new Response(
            JSON.stringify({
              split_integrity: { train_rows: 1400, train_groups: 102, calibration_rows_preserved_untouched: 268, test_rows: 274, test_groups: 56 },
              selected_models: {
                ys_mpa: { selected_model_family: 'extra_trees', selected_feature_set: 'E3', test_overall: { mae: 126.28, rmse: 178.9, r2: 0.605, n_rows: 274, n_groups: 56 } },
                uts_mpa: { selected_model_family: 'extra_trees', selected_feature_set: 'E3', test_overall: { mae: 117.5, rmse: 169.5, r2: 0.674, n_rows: 274, n_groups: 56 } },
                ductility_pct: { selected_model_family: 'xgboost', selected_feature_set: 'E3', test_overall: { mae: 2.96, rmse: 4.07, r2: 0.568, n_rows: 274, n_groups: 56 } },
              },
            })
          )
        }
        if (url.includes('/evidence/phase3')) {
          return new Response(
            JSON.stringify({
              calibration_summary: { calibration_rows: 268, calibration_groups: 54, selected_method: 'group_weighted', targets: { ys_mpa: { selected_half_width: 289.5 }, uts_mpa: { selected_half_width: 237.6 }, ductility_pct: { selected_half_width: 8.61 } } },
              frozen_test_conformal_evaluation: { targets: { ys_mpa: { group_weighted: { row_coverage: 0.883 } }, uts_mpa: { group_weighted: { row_coverage: 0.901 } }, ductility_pct: { group_weighted: { row_coverage: 0.898 } } } },
            })
          )
        }
        return new Response(JSON.stringify({}))
      })
    )

    render(<App />)
    expect(screen.getByText(/Research screening tool — not certified material qualification/i)).toBeInTheDocument()
    await waitFor(() => expect(screen.getByText('1942')).toBeInTheDocument())
    expect(screen.getByRole('button', { name: /^Creep Life Lab$/i })).not.toBeDisabled()
    expect(screen.getByRole('button', { name: /^Fatigue Lab$/i })).not.toBeDisabled()
  })

  it('enforces domain isolation inside AlloyComparisonPage', () => {
    render(
      <AlloyComparisonPage
        items={[
          {
            id: 's1',
            domain: 'primary_steel',
            label: 'Steel Case A',
            routeOrCondition: 'Cluster 6',
            provenance: 'model_estimate',
            modelVersion: '1.0',
            status: 'supported',
            reliable: true,
            composition: { Fe: 98.0, C: 0.4 },
            payload: {},
            metrics: { ys_mpa: { value: 700, unit: 'MPa' } },
            disclaimer: 'Screening only',
          },
          {
            id: 'c1',
            domain: 'creep',
            label: 'Creep Case B',
            routeOrCondition: '600C / 150 MPa',
            provenance: 'model_estimate',
            modelVersion: '1.0',
            status: 'supported',
            reliable: true,
            composition: { Cr: 9.0, Mo: 1.0 },
            payload: {},
            metrics: { rupture_hours: { value: 1200, unit: 'hours' } },
            disclaimer: 'Screening only',
          },
        ]}
        onRemove={() => {}}
        onMove={() => {}}
        onClearDomain={() => {}}
      />
    )
    expect(screen.getByText(/Steel Case A/i)).toBeInTheDocument()
    expect(screen.queryByText(/Creep Case B/i)).not.toBeInTheDocument()
    expect(screen.getByText(/Domain isolation enforced/i)).toBeInTheDocument()
  })

  it('marks PropertyLab estimates stale when inputs are modified until Run Prediction is clicked', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: string) => {
        if (url.includes('/schema/steel')) return new Response(JSON.stringify(mockSchema))
        if (url.includes('/presets/steel')) {
          return new Response(
            JSON.stringify({
              engine: 'steel',
              presets: [{ preset_id: 'STEEL_01', label: 'AISI 4140', provenance: 'observed_training_reference', payload: mockPresetPayload, observed_reference_targets: { ys_mpa: 680, uts_mpa: 890, ductility_pct: 17 } }],
            })
          )
        }
        if (url.includes('/steel/routes')) {
          return new Response(
            JSON.stringify({ count: 1, blocked_clusters: [11], routes: [{ route_id: 'R00', cluster_id: 6, cluster_display_name: 'C06', quench_medium: 'oil', cooling_mode: 'oil', train_count: 100, route_summary: 'Cluster 6 | oil', route_carburized: 0, route_mock_or_pseudo_carburized: 0, route_normalized: 1, route_annealed: 0, route_quenched: 1, route_tempered: 1, route_cold_worked: 0, route_hot_rolled: 0, route_grade_spec_only: 0 }] })
          )
        }
        if (url.includes('/steel/predict')) return new Response(JSON.stringify(mockPredictRes))
        return new Response(JSON.stringify({}))
      })
    )

    const addCompareSpy = vi.fn()
    render(<PropertyLabPage onOpenEvidence={() => {}} onSendToProcess={() => {}} onAddToComparison={addCompareSpy} />)

    await waitFor(() => expect(screen.getByTestId('applicability-badge')).toBeInTheDocument())
    expect(screen.queryByText(/Inputs modified — current estimates are stale/i)).not.toBeInTheDocument()
    expect(screen.getByTestId('prop-export-btn')).not.toBeDisabled()
    expect(screen.getByTestId('prop-add-compare-btn')).not.toBeDisabled()

    const cInput = screen.getByLabelText('C wt.%')
    fireEvent.change(cInput, { target: { value: '0.42' } })
    expect(screen.getByText(/Inputs modified — current estimates are stale/i)).toBeInTheDocument()
    expect(screen.getByTestId('prop-export-btn')).toBeDisabled()
    expect(screen.getByTestId('prop-add-compare-btn')).toBeDisabled()

    fireEvent.click(screen.getByTestId('run-predict-btn'))
    await waitFor(() => expect(screen.queryByText(/Inputs modified — current estimates are stale/i)).not.toBeInTheDocument())
    expect(screen.getByTestId('prop-export-btn')).not.toBeDisabled()
    fireEvent.click(screen.getByTestId('prop-add-compare-btn'))
    expect(addCompareSpy).toHaveBeenCalledTimes(1)
    expect(addCompareSpy.mock.calls[0][0].composition.C).toBe(0.42)
  })

  it('renders Local Feature Attribution bars across YS, UTS and Ductility from API top_contributions', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: string) => {
        if (url.includes('/schema/steel')) return new Response(JSON.stringify(mockSchema))
        if (url.includes('/presets/steel')) {
          return new Response(
            JSON.stringify({
              engine: 'steel',
              presets: [{ preset_id: 'STEEL_01', label: 'AISI 4140', provenance: 'observed_training_reference', payload: mockPresetPayload, observed_reference_targets: { ys_mpa: 680, uts_mpa: 890, ductility_pct: 17 } }],
            })
          )
        }
        if (url.includes('/steel/routes')) {
          return new Response(
            JSON.stringify({ count: 1, blocked_clusters: [11], routes: [{ route_id: 'R00', cluster_id: 6, cluster_display_name: 'C06', quench_medium: 'oil', cooling_mode: 'oil', train_count: 100, route_summary: 'Cluster 6 | oil', route_carburized: 0, route_mock_or_pseudo_carburized: 0, route_normalized: 1, route_annealed: 0, route_quenched: 1, route_tempered: 1, route_cold_worked: 0, route_hot_rolled: 0, route_grade_spec_only: 0 }] })
          )
        }
        if (url.includes('/steel/predict')) return new Response(JSON.stringify(mockPredictRes))
        return new Response(JSON.stringify({}))
      })
    )

    const reactSpy = vi.mocked(Plotly.react)
    reactSpy.mockClear()

    render(<PropertyLabPage onOpenEvidence={() => {}} onSendToProcess={() => {}} />)

    await waitFor(() => expect(screen.getByTestId('attribution-disclaimer')).toBeInTheDocument())
    expect(screen.getByTestId('attribution-subtitle')).toHaveTextContent(/Exact Tree Path \(Saabas\) \| Baseline: 825\.3 MPa -> Pred: 900\.0 MPa/i)
    expect(screen.getByTestId('attribution-disclaimer')).toHaveTextContent(/statistical model associations, not causal/i)

    const findAttrCallWith = (label: string) =>
      reactSpy.mock.calls.find((call) => {
        const traces = call[1] as Array<{ type?: string; orientation?: string; y?: string[]; x?: number[] }>
        return Array.isArray(traces) && traces[0]?.type === 'bar' && traces[0]?.orientation === 'h' && traces[0]?.y?.includes(label)
      })

    const utsCall = findAttrCallWith('Carbide Formers (wt.%)')
    expect(utsCall).toBeTruthy()
    expect((utsCall![1] as Array<{ x: number[]; marker: { color: string[] } }>)[0].x).toEqual([-18.5, 64.2])
    expect((utsCall![1] as Array<{ marker: { color: string[] } }>)[0].marker.color).toEqual(['#B76E11', '#087F85'])
    expect((utsCall![2] as { xaxis?: { title?: { text?: string } } }).xaxis?.title?.text).toContain('Contribution (MPa)')

    const targetSelect = screen.getByLabelText('Explanation Target')
    fireEvent.change(targetSelect, { target: { value: 'ys_mpa' } })
    const ysCall = await waitFor(() => {
      const c = findAttrCallWith('Tempered Route')
      expect(c).toBeTruthy()
      return c!
    })
    expect((ysCall[1] as Array<{ x: number[]; marker: { color: string[] } }>)[0].x).toEqual([-24.9, 89.9])
    expect((ysCall[1] as Array<{ marker: { color: string[] } }>)[0].marker.color).toEqual(['#B76E11', '#087F85'])
    expect(screen.getByTestId('attribution-subtitle')).toHaveTextContent(/Baseline: 620\.2 MPa -> Pred: 700\.0 MPa/i)

    fireEvent.change(targetSelect, { target: { value: 'ductility_pct' } })
    const ducCall = await waitFor(() => {
      const c = findAttrCallWith('C (wt.%)')
      expect(c).toBeTruthy()
      return c!
    })
    expect((ducCall[2] as { xaxis?: { title?: { text?: string } } }).xaxis?.title?.text).toContain('Contribution (%)')
    expect(screen.getByTestId('attribution-subtitle')).toHaveTextContent(/Exact TreeSHAP \| Baseline: 19\.16 % -> Pred: 16\.50 %/i)
  })

  it('locks stale CreepLifeLab actions and prevents out-of-order async responses overwriting newer results', async () => {
    const creepSchemaMock = {
      engine_id: 'creep_rupture_v1',
      model_version: '1.0.0-phase5',
      units: { log10_lifetime_h: 'log10(hours)', lifetime_h: 'hours', rupture_stress_mpa: 'MPa', temperature_k: 'K' },
      elements_wt_pct: ['Fe', 'C', 'Cr', 'Mo', 'W', 'Mn', 'Si', 'Ni', 'V', 'Nb', 'N'],
      cooling_codes: { '1': 'Air cooled' },
      annealing_sentinel_rule: 'anneal_temp_k = NaN when is_annealed = 0',
      subfamilies: ['9-12Cr'],
      limitations: ['Constant condition only'],
      disclaimer: 'Screening only',
    }
    const creepBasePayload = {
      C: 0.1, Cr: 9.0, Mo: 1.0, W: 0, Mn: 0.45, Si: 0.3, Ni: 0.2, V: 0.2, Nb: 0.08, N: 0.05,
      Co: 0, Cu: 0, Ti: 0, Al: 0.01, B: 0, P: 0.01, S: 0.005,
      rupture_stress_mpa: 150, temperature_k: 873.15,
      norm_temp_k: 1323, norm_time_h: 1, norm_cooling_code: 1,
      temper_temp_k: 1033, temper_time_h: 1, temper_cooling_code: 1,
      is_annealed: 0, anneal_temp_k: null, anneal_time_h: null, anneal_cooling_code: null,
    }
    const makeExploreRes = (hours: number, stress: number) => ({
      engine: 'creep_rupture_engine',
      model_version: '1.0.0-phase5',
      base_condition: {
        engine: 'creep_rupture_engine',
        model_version: '1.0.0-phase5',
        status: 'ok',
        subfamily: '9-12Cr',
        reliable_inference_allowed: true,
        inputs_normalized: {
          rupture_stress_mpa: stress,
          temperature_k: 873.15,
          temperature_c: 600,
          subfamily: '9-12Cr',
          is_annealed: 0,
        },
        applicability: {
          status: 'supported',
          reliable_inference_allowed: true,
          subfamily: '9-12Cr',
          reasons: ['Supported 9-12Cr'],
          chem_linf_wt_pct: 0.02,
          joint_stress_temp_z_dist: 0.3,
          treatment_z_dist: 0.2,
          nearest_experimental_tests: [],
        },
        prediction: {
          log10_rupture_hours: Math.log10(hours),
          estimated_rupture_hours: hours,
          unit: 'hours',
          calibrated_interval_90: {
            lower_hours: hours / 13.0,
            upper_hours: hours * 13.0,
            lower_log10_h: Math.log10(hours) - 1.1145,
            upper_log10_h: Math.log10(hours) + 1.1145,
            multiplicative_factor: 13.018,
            nominal_coverage: 0.9,
            method: 'group_weighted_log10',
            half_width_log10: 1.1145,
            note: '90% group-weighted log10 PI',
          },
          interval_unavailable_reason: null,
        },
        nearest_experimental_tests: [],
        limitations: ['Constant condition only'],
        disclaimer: 'Research screening only.',
      },
      stress_life_curve: [],
      temperature_life_curve: [],
      trend_consistency: {
        supported_stress_steps: 0,
        stress_monotonicity_violations: 0,
        supported_temp_steps: 0,
        temp_monotonicity_violations: 0,
      },
      disclaimer: 'Research screening only.',
      limitations: ['Constant condition only'],
    })

    const slowHolder: { resolve?: (r: Response) => void } = {}
    let exploreCount = 0
    vi.stubGlobal(
      'fetch',
      vi.fn((url: string, init?: RequestInit) => {
        if (url.includes('/schema/creep')) return Promise.resolve(new Response(JSON.stringify(creepSchemaMock)))
        if (url.includes('/presets/creep')) {
          return Promise.resolve(
            new Response(
              JSON.stringify({
                engine: 'creep',
                presets: [
                  {
                    preset_id: 'P91',
                    label: 'P91 9Cr-1Mo',
                    provenance: 'observed_training_reference',
                    subfamily: '9-12Cr',
                    payload: creepBasePayload,
                    observed_reference_targets: { lifetime_h: 4800, log10_lifetime_h: 3.68 },
                  },
                  {
                    preset_id: 'T22',
                    label: 'T22 2.25Cr-1Mo',
                    provenance: 'observed_training_reference',
                    subfamily: '2.25Cr',
                    payload: { ...creepBasePayload, Cr: 2.25, rupture_stress_mpa: 210 },
                    observed_reference_targets: { lifetime_h: 2200, log10_lifetime_h: 3.34 },
                  },
                ],
              })
            )
          )
        }
        if (url.includes('/creep/explore')) {
          exploreCount += 1
          const body = init?.body ? JSON.parse(String(init.body)) : {}
          if (exploreCount === 1) {
            return Promise.resolve(new Response(JSON.stringify(makeExploreRes(5000, body.rupture_stress_mpa ?? 150))))
          }
          if (exploreCount === 2) {
            // Slower second call intentionally resolves AFTER third call
            return new Promise<Response>((resolve) => {
              slowHolder.resolve = resolve
            })
          }
          return Promise.resolve(new Response(JSON.stringify(makeExploreRes(2222, body.rupture_stress_mpa ?? 210))))
        }
        return Promise.resolve(new Response(JSON.stringify({})))
      })
    )

    const compareSpy = vi.fn()
    render(<CreepLifeLabPage onOpenEvidence={() => {}} onAddToComparison={compareSpy} />)

    await waitFor(() => expect(screen.getByText(/5000 hours/i)).toBeInTheDocument())
    expect(screen.getByTestId('creep-export-btn')).not.toBeDisabled()
    expect(screen.getByTestId('creep-add-compare-btn')).not.toBeDisabled()

    // Edit stress -> actions immediately locked while stale
    const stressInput = screen.getByLabelText(/Applied Uniaxial Stress/i)
    fireEvent.change(stressInput, { target: { value: '240' } })
    expect(screen.getByText(/Creep inputs changed — export, comparison, and scenario actions are locked/i)).toBeInTheDocument()
    expect(screen.getByTestId('creep-export-btn')).toBeDisabled()
    expect(screen.getByTestId('creep-add-compare-btn')).toBeDisabled()
    expect(screen.getByRole('button', { name: /Compare A vs B/i })).toBeDisabled()
    expect(screen.getByRole('button', { name: /Evidence Drawer/i })).toBeDisabled()

    // Fire slow call #2 (240 MPa -> 1111 h if it leaked)
    fireEvent.click(screen.getByTestId('run-creep-btn'))
    // Switch preset while call #2 is still pending -> fires fast call #3 (T22 @ 210 MPa -> 2222 h)
    fireEvent.change(screen.getByLabelText(/Supported Heat-Resistant Preset/i), { target: { value: 'T22' } })

    await waitFor(() => expect(screen.getByText(/2222 hours/i)).toBeInTheDocument())

    // Now resolve slow call #2 out-of-order; must NOT overwrite 2222 hours!
    slowHolder.resolve?.(new Response(JSON.stringify(makeExploreRes(1111, 240))))
    await new Promise((r) => setTimeout(r, 20))
    expect(screen.getByText(/2222 hours/i)).toBeInTheDocument()
    expect(screen.queryByText(/1111 hours/i)).not.toBeInTheDocument()

    // Submitted snapshot in comparison tray matches fast call #3 (210 MPa)
    fireEvent.click(screen.getByTestId('creep-add-compare-btn'))
    expect(compareSpy).toHaveBeenCalledTimes(1)
    expect(compareSpy.mock.calls[0][0].payload.rupture_stress_mpa).toBe(210)
  })
})
