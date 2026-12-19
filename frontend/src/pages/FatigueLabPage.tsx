import { Activity, AlertTriangle, BookOpen, Download, GitCompare, Play } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { apiClient } from '../api/client'
import { PlotlyChart } from '../components/PlotlyChart'
import { ApplicabilityBadge } from '../components/StatusBadges'
import type {
  ComparisonTrayItem,
  EvidenceDrawerPayload,
  FatigueCompareResponse,
  FatiguePredictPayload,
  FatiguePredictResponse,
  FatiguePreset,
  FatigueSchema,
} from '../types/api'

const FATIGUE_ELEMENTS = ['C', 'Si', 'Mn', 'P', 'S', 'Ni', 'Cr', 'Cu', 'Mo'] as const

interface FatigueLabPageProps {
  onOpenEvidence: (ev: EvidenceDrawerPayload) => void
  onAddToComparison?: (item: ComparisonTrayItem) => void
}

export function FatigueLabPage({ onOpenEvidence, onAddToComparison }: FatigueLabPageProps) {
  const [schema, setSchema] = useState<FatigueSchema | null>(null)
  const [presets, setPresets] = useState<FatiguePreset[]>([])
  const [selectedPresetId, setSelectedPresetId] = useState<string>('')
  const [selectedRecipeId, setSelectedRecipeId] = useState<string>('')
  const [payload, setPayload] = useState<FatiguePredictPayload | null>(null)
  const [featureSet, setFeatureSet] = useState<'F1_process_design' | 'F2_enhanced_inclusions'>('F1_process_design')
  const [isStale, setIsStale] = useState<boolean>(false)

  const [submittedRun, setSubmittedRun] = useState<{
    result: FatiguePredictResponse
    compareRes: FatigueCompareResponse
    payload: FatiguePredictPayload
    preset: FatiguePreset | null
  } | null>(null)
  const [isModifiedFromPreset, setIsModifiedFromPreset] = useState<boolean>(false)
  const [loading, setLoading] = useState<boolean>(false)
  const [error, setError] = useState<string | null>(null)

  const abortRef = useRef<AbortController | null>(null)
  const requestIdRef = useRef<number>(0)

  const runPredictAndCompare = async (
    target: FatiguePredictPayload,
    fset: 'F1_process_design' | 'F2_enhanced_inclusions',
    matchedPreset?: FatiguePreset | null
  ) => {
    abortRef.current?.abort()
    const ctrl = new AbortController()
    abortRef.current = ctrl
    const reqId = ++requestIdRef.current
    const snapshot = structuredClone(target)
    setLoading(true)
    setError(null)
    try {
      const comp: Record<string, number> = {}
      FATIGUE_ELEMENTS.forEach((el) => {
        comp[el] = Number(snapshot[el] ?? 0)
      })
      const [predRes, cmpRes] = await Promise.all([
        apiClient.predictFatigue({ ...snapshot, feature_set: fset }, ctrl.signal),
        apiClient.compareFatigue(
          {
            composition_wt_pct: comp,
            dA: fset === 'F2_enhanced_inclusions' ? snapshot.dA : null,
            dB: fset === 'F2_enhanced_inclusions' ? snapshot.dB : null,
            dC: fset === 'F2_enhanced_inclusions' ? snapshot.dC : null,
            feature_set: fset,
          },
          ctrl.signal
        ),
      ])
      if (reqId !== requestIdRef.current) return
      const curPreset = matchedPreset !== undefined ? matchedPreset : (!isModifiedFromPreset ? (presets.find((p) => p.preset_id === selectedPresetId) ?? null) : null)
      setSubmittedRun({ result: predRes, compareRes: cmpRes, payload: snapshot, preset: curPreset })
      setIsStale(false)
    } catch (err) {
      if (reqId !== requestIdRef.current) return
      if ((err as Error).name !== 'AbortError') setError((err as Error).message)
    } finally {
      if (reqId === requestIdRef.current) setLoading(false)
    }
  }

  useEffect(() => {
    const ctrl = new AbortController()
    Promise.all([apiClient.getFatigueSchema(ctrl.signal), apiClient.getFatiguePresets(ctrl.signal)])
      .then(([sch, pr]) => {
        setSchema(sch)
        setPresets(pr.presets)
        if (pr.presets.length > 0) {
          const p0 = pr.presets[0]
          setSelectedPresetId(p0.preset_id)
          setPayload({ ...p0.payload })
          const matchedRecipe = sch.observed_recipes.find((r) =>
            Object.entries(r.flags).every(([k, v]) => Number(p0.payload[k]) === v)
          )
          setSelectedRecipeId(matchedRecipe?.recipe_id ?? sch.observed_recipes[0]?.recipe_id ?? '')
          void runPredictAndCompare(p0.payload, 'F1_process_design', p0)
        }
      })
      .catch((err) => {
        if ((err as Error).name !== 'AbortError') setError((err as Error).message)
      })
    return () => {
      ctrl.abort()
      abortRef.current?.abort()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const applyPreset = (pid: string) => {
    const p = presets.find((x) => x.preset_id === pid)
    if (!p || !schema) return
    setSelectedPresetId(pid)
    setPayload({ ...p.payload })
    setIsModifiedFromPreset(false)
    const matched = schema.observed_recipes.find((r) =>
      Object.entries(r.flags).every(([k, v]) => Number(p.payload[k]) === v)
    )
    setSelectedRecipeId(matched?.recipe_id ?? '')
    void runPredictAndCompare(p.payload, featureSet, p)
  }

  const applyRecipeTemplate = (rid: string) => {
    if (!schema || !payload) return
    const rec = schema.observed_recipes.find((r) => r.recipe_id === rid)
    if (!rec) return
    setSelectedRecipeId(rid)
    const next: FatiguePredictPayload = {
      ...payload,
      ...rec.default_ht_params,
      ...rec.flags,
    } as FatiguePredictPayload
    setPayload(next)
    setIsModifiedFromPreset(true)
    setIsStale(true)
  }

  const result = submittedRun?.result ?? null
  const compareRes = submittedRun?.compareRes ?? null

  const compareChartData = useMemo(() => {
    if (!compareRes) return []
    const valid = compareRes.comparisons.filter((c) => c.reliable_inference_allowed && c.fatigue_strength_mpa !== null)
    if (!valid.length) return []
    return [
      {
        type: 'bar',
        name: '10^7-Cycle Fatigue Strength (MPa)',
        x: valid.map((c) => `${c.recipe_id}${c.limited_evidence ? ' (Limited Ev.)' : ''}`),
        y: valid.map((c) => c.fatigue_strength_mpa),
        error_y: {
          type: 'data',
          array: valid.map((c) => c.calibrated_interval_90?.half_width_mpa ?? 0),
          visible: true,
          color: '#14283C',
        },
        marker: {
          color: valid.map((c) => (c.limited_evidence ? '#B76E11' : '#3568A8')),
        },
        hovertemplate: '%{x}: %{y:.1f} MPa<extra></extra>',
      },
    ]
  }, [compareRes])

  if (!payload || !schema) {
    return (
      <div className="card">
        <p style={{ margin: 0, color: 'var(--ink-secondary)' }}>Loading NIMS Fatigue Resistance engine and route-condition guard...</p>
      </div>
    )
  }

  const currentPreset = submittedRun?.preset ?? null
  const activeRecipe = schema.observed_recipes.find((r) => r.recipe_id === selectedRecipeId) ?? null

  return (
    <div className="lab-grid">
      {/* LEFT 30%: Guarded Recipe & Chemistry Inputs */}
      <div className="lab-inputs">
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">NIMS Fatigue Preset &amp; Model Mode</h2>
              <p className="card-subtitle">10^7-cycle rotating-bending endurance (MPa) only</p>
            </div>
          </div>

          <label className="field-label" htmlFor="fat-preset-sel">Observed NIMS Training Preset</label>
          <select id="fat-preset-sel" className="select" value={selectedPresetId} onChange={(e) => applyPreset(e.target.value)}>
            {presets.map((p) => (
              <option key={p.preset_id} value={p.preset_id}>{p.label}</option>
            ))}
          </select>

          <div style={{ marginTop: 10 }}>
            <label className="field-label" htmlFor="fat-recipe-sel">Verified Observed Processing Recipe</label>
            <select id="fat-recipe-sel" className="select" value={selectedRecipeId} onChange={(e) => applyRecipeTemplate(e.target.value)}>
              {schema.observed_recipes.map((r) => (
                <option key={r.recipe_id} value={r.recipe_id}>
                  {r.recipe_id}: {r.label} (n={r.train_row_count}{r.limited_evidence ? ', limited' : ''})
                </option>
              ))}
            </select>
            {activeRecipe && (
              <div style={{ fontSize: 11.5, color: 'var(--ink-muted)', marginTop: 4 }} className="num">
                Template TT={activeRecipe.default_ht_params.TT ?? 'N/A'}°C | THT={activeRecipe.default_ht_params.THT ?? 'N/A'}°C | RedRatio={payload.RedRatio}
              </div>
            )}
          </div>

          <div style={{ marginTop: 10 }}>
            <label style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 12, fontWeight: 600 }}>
              <input
                type="checkbox"
                checked={featureSet === 'F2_enhanced_inclusions'}
                onChange={(e) => {
                  setFeatureSet(e.target.checked ? 'F2_enhanced_inclusions' : 'F1_process_design')
                  setIsStale(true)
                }}
              />
              Enable Inclusion-Enhanced F2 (requires measured dA, dB, dC)
            </label>

            {featureSet === 'F2_enhanced_inclusions' && (
              <div className="element-grid" style={{ marginTop: 8 }}>
                {(['dA', 'dB', 'dC'] as const).map((col) => (
                  <div className="element-cell" key={col}>
                    <label htmlFor={`fat-inc-${col}`}>{col}</label>
                    <input
                      id={`fat-inc-${col}`}
                      type="number"
                      step="0.01"
                      min={0}
                      value={payload[col] ?? ''}
                      onChange={(e) => {
                        setPayload({ ...payload, [col]: e.target.value === '' ? null : Number(e.target.value) })
                        setIsStale(true)
                      }}
                    />
                  </div>
                ))}
              </div>
            )}
          </div>

          <div style={{ display: 'flex', gap: 8, marginTop: 12, flexWrap: 'wrap' }}>
            <button
              type="button"
              className="btn btn-primary"
              onClick={() => void runPredictAndCompare(payload, featureSet)}
              disabled={loading}
              data-testid="run-fatigue-btn"
            >
              <Play size={14} /> {loading ? 'Evaluating Guarded Fatigue...' : 'Run Fatigue Screening'}
            </button>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => {
                const ood = { ...payload, Cr: 18.0 }
                setPayload(ood)
                setIsModifiedFromPreset(true)
                void runPredictAndCompare(ood, featureSet, null)
              }}
            >
              Test OOD Alloy
            </button>
          </div>
        </div>

        <div className="card">
          <h3 className="card-title" style={{ marginBottom: 6 }}>Composition (9 Elements, wt.%)</h3>
          <div className="element-grid">
            {FATIGUE_ELEMENTS.map((el) => {
              const b = schema.element_bounds_train[el]
              return (
                <div className="element-cell" key={el}>
                  <label htmlFor={`fat-el-${el}`}>
                    <span>{el}</span>
                    {b && <span style={{ color: 'var(--ink-muted)' }}>{b.max}</span>}
                  </label>
                  <input
                    id={`fat-el-${el}`}
                    type="number"
                    step="0.01"
                    min={0}
                    value={Number(Number(payload[el] ?? 0).toFixed(4))}
                    onChange={(e) => {
                      setPayload({ ...payload, [el]: Number(e.target.value) || 0 })
                      setIsStale(true)
                    }}
                  />
                </div>
              )
            })}
          </div>
        </div>
      </div>

      {/* RIGHT 70%: Results & Recipe Comparison */}
      <div className="lab-results">
        {error && (
          <div className="alert alert-danger" role="alert">
            <AlertTriangle size={16} />
            <span>{error}</span>
          </div>
        )}

        {isStale && (
          <div className="alert alert-warning" role="status">
            <AlertTriangle size={16} />
            <span>Fatigue recipe, inclusions, or chemistry edited — export and comparison are locked until you click <strong>Run Fatigue Screening</strong>.</span>
          </div>
        )}

        {submittedRun && result && (
          <>
            <div className="card">
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                  <Activity size={17} color="#087F85" aria-hidden="true" />
                  <ApplicabilityBadge status={result.applicability.status} />
                  <span className="status-pill status-neutral num">
                    Chem: {result.applicability.chemistry_status} | Route: {result.applicability.route_status}
                  </span>
                  <span className="status-pill status-neutral num">{result.feature_set}</span>
                </div>

                <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={isStale || loading}
                    onClick={() =>
                      onOpenEvidence({
                        title: `Fatigue Endurance — ${result.route_guard.recipe_label}`,
                        status: result.applicability.status,
                        reliable: result.reliable_inference_allowed,
                        provenanceLabel: result.feature_set,
                        modelVersion: result.model_version,
                        reasons: result.applicability.reasons,
                        overallDistanceWtPct: result.applicability.chem_linf_wt_pct,
                        limitations: result.limitations,
                        disclaimer: result.disclaimer,
                      })
                    }
                  >
                    <BookOpen size={14} /> Evidence Drawer
                  </button>
                  {onAddToComparison && result.reliable_inference_allowed && (
                    <button
                      type="button"
                      className="btn btn-sm"
                      disabled={isStale || loading}
                      data-testid="fatigue-add-compare-btn"
                      onClick={() => {
                        const snap = submittedRun.payload
                        onAddToComparison({
                          id: `fatigue-${Date.now()}-${result.route_guard.recipe_id}`,
                          domain: 'fatigue',
                          label: `${result.route_guard.recipe_id ?? 'Recipe'} (${result.feature_set === 'F1_process_design' ? 'F1' : 'F2'})`,
                          routeOrCondition: result.route_guard.recipe_label,
                          provenance: result.limited_evidence ? 'model_estimate (limited stratum)' : 'model_estimate',
                          modelVersion: result.model_version,
                          status: result.applicability.status,
                          reliable: result.reliable_inference_allowed,
                          composition: Object.fromEntries(FATIGUE_ELEMENTS.map((el) => [el, Number(snap[el] ?? 0)])),
                          payload: { ...snap },
                          metrics: {
                            fatigue_strength_mpa: {
                              value: result.prediction.fatigue_strength_mpa,
                              lower: result.prediction.calibrated_interval_90?.lower_mpa,
                              upper: result.prediction.calibrated_interval_90?.upper_mpa,
                              unit: 'MPa (10^7 cycles)',
                            },
                          },
                          disclaimer: result.disclaimer,
                        })
                      }}
                    >
                      <GitCompare size={14} /> Add to Comparison
                    </button>
                  )}
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={isStale || loading}
                    data-testid="fatigue-export-btn"
                    onClick={() =>
                      void apiClient.exportSession('html', 'Fatigue Resistance Screening Export', [
                        {
                          label: `${result.route_guard.recipe_label} (${result.feature_set})`,
                          engine: result.engine,
                          model_version: result.model_version,
                          status: result.status,
                          provenance: 'model_estimate',
                          inputs: submittedRun.payload,
                          units: { fatigue_strength_mpa: 'MPa (rotating-bending at 10^7 cycles)' },
                          outputs: result.prediction,
                          assumptions: result.limitations,
                          disclaimer: result.disclaimer,
                        },
                      ])
                    }
                  >
                    <Download size={14} /> Export
                  </button>
                </div>
              </div>

              {result.limited_evidence && (
                <div className="alert alert-warning" style={{ marginTop: 10 }}>
                  <AlertTriangle size={16} />
                  <span>
                    <strong>Limited-Evidence Stratum Warning:</strong> {result.warnings.join(' ') || 'Minority route stratum with sparse calibration/test group coverage (carburized steels have 1 group each in calibration and test).'}
                  </span>
                </div>
              )}

              {!result.reliable_inference_allowed ? (
                <div className="alert alert-danger" style={{ marginTop: 10 }}>
                  <AlertTriangle size={16} />
                  <span>
                    <strong>Fatigue Guard Blocked:</strong> {result.applicability.reasons.join(' ')} Calibrated intervals are suppressed.
                  </span>
                </div>
              ) : (
                <div style={{ marginTop: 14, display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))', gap: 12 }}>
                  <div className="prop-card">
                    <div className="prop-card-label">Fatigue Strength @ 10^7 Cycles</div>
                    <div className="prop-card-val">
                      {result.prediction.fatigue_strength_mpa.toFixed(1)} <span style={{ fontSize: 13 }}>MPa</span>
                    </div>
                    <div className="prop-card-ci">
                      {result.prediction.calibrated_interval_90
                        ? `90% PI: [${result.prediction.calibrated_interval_90.lower_mpa.toFixed(1)}, ${result.prediction.calibrated_interval_90.upper_mpa.toFixed(1)}] MPa`
                        : result.prediction.interval_unavailable_reason}
                    </div>
                    {currentPreset && (
                      <div style={{ marginTop: 6, fontSize: 12, color: '#147A53', fontWeight: 600 }} className="num">
                        Preset measured ref: {currentPreset.observed_reference_targets.fatigue_strength_mpa} MPa
                      </div>
                    )}
                  </div>

                  <div className="prop-card">
                    <div className="prop-card-label">Verified Treatment Guard Recipe</div>
                    <div style={{ fontWeight: 700, marginTop: 4 }}>{result.route_guard.recipe_id} — {result.route_guard.recipe_label}</div>
                    <div style={{ fontSize: 12, color: 'var(--ink-secondary)', marginTop: 4 }} className="num">
                      Guard: {schema.guard_version} | Chem L_inf: {result.applicability.chem_linf_wt_pct.toFixed(4)} wt.%
                    </div>
                  </div>
                </div>
              )}

              <div className="alert alert-info" style={{ marginTop: 10 }}>
                <span>{result.disclaimer}</span>
              </div>
            </div>

            {compareRes && (
              <div className="card">
                <h3 className="card-title">Observed Processing Recipe Comparison (Fixed Chemistry)</h3>
                <p className="card-subtitle">Compares observed NIMS recipes only (no synthetic S-N curves or arbitrary heat-treatment sliders)</p>

                {compareChartData.length > 0 && (
                  <PlotlyChart
                    height={260}
                    data={compareChartData}
                    layout={{
                      yaxis: { title: 'Predicted 10^7-Cycle Strength (MPa)' },
                      xaxis: { title: 'Observed Training Recipe' },
                    }}
                  />
                )}

                <div className="table-wrap" style={{ marginTop: 10 }}>
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Recipe</th>
                        <th>Support</th>
                        <th className="num">Train Rows / Groups</th>
                        <th className="num">Strength (MPa)</th>
                        <th className="num">90% PI (MPa)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {compareRes.comparisons.map((c) => (
                        <tr key={c.recipe_id}>
                          <td>
                            <div className="num" style={{ fontWeight: 600 }}>{c.recipe_id} {c.limited_evidence ? '(Limited Evidence)' : ''}</div>
                            <div style={{ fontSize: 11, color: 'var(--ink-muted)' }}>{c.recipe_label}</div>
                          </td>
                          <td><ApplicabilityBadge status={c.applicability_status} /></td>
                          <td className="num">{c.train_row_count} / {c.train_group_count}</td>
                          <td className="num">{c.reliable_inference_allowed && c.fatigue_strength_mpa !== null ? `${c.fatigue_strength_mpa.toFixed(1)} MPa` : 'Blocked'}</td>
                          <td className="num">
                            {c.calibrated_interval_90 ? `[${c.calibrated_interval_90.lower_mpa.toFixed(0)}, ${c.calibrated_interval_90.upper_mpa.toFixed(0)}]` : 'Suppressed'}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}

            <div className="card">
              <h3 className="card-title" style={{ marginBottom: 8 }}>Nearest Experimental NIMS Fatigue Tests</h3>
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Record ID</th>
                      <th className="num">Carburized</th>
                      <th className="num">Temper Temp (°C)</th>
                      <th className="num">Chem L_inf</th>
                      <th className="num">Measured Fatigue Strength (MPa)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {result.nearest_experimental_tests.map((t) => (
                      <tr key={t.record_id}>
                        <td className="num" style={{ fontWeight: 600 }}>{t.record_id}</td>
                        <td className="num">{t.has_carburizing === 1 ? 'Yes (limited stratum)' : 'No'}</td>
                        <td className="num">{t.TT_C ?? '—'}</td>
                        <td className="num">{t.chem_linf_wt_pct.toFixed(4)} wt.%</td>
                        <td className="num">{t.measured_fatigue_strength_mpa}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </>
        )}
      </div>
    </div>
  )
}
