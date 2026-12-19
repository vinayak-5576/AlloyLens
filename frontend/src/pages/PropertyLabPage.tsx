import { AlertTriangle, BookOpen, Download, GitCompare, Play, RotateCcw, Scale, SlidersHorizontal } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { apiClient } from '../api/client'
import { PlotlyChart } from '../components/PlotlyChart'
import { ApplicabilityBadge } from '../components/StatusBadges'
import type {
  ComparisonTrayItem,
  EvidenceDrawerPayload,
  SteelPredictPayload,
  SteelPredictResponse,
  SteelPreset,
  SteelRoute,
  SteelSchema,
} from '../types/api'

const COMMON_ELEMENTS = ['Fe', 'C', 'Mn', 'Si', 'Cr', 'Ni', 'Mo', 'V', 'Cu'] as const
const MINOR_ELEMENTS = ['Al', 'Nb', 'Ti', 'Co', 'N', 'P', 'S', 'B', 'Zr'] as const
const ALL_ELEMENTS = [...COMMON_ELEMENTS, ...MINOR_ELEMENTS]

const ATTRIBUTION_LABELS: Record<string, string> = {
  mean_atomic_mass_amu: 'Mean Atomic Mass (amu)',
  mean_atomic_radius_pm: 'Mean Atomic Radius (pm)',
  std_atomic_radius_pm: 'Atomic Radius Std (pm)',
  mean_electronegativity: 'Mean Electronegativity',
  std_electronegativity: 'Electronegativity Std',
  mean_vec: 'Mean Valence Electron (VEC)',
  mixing_entropy_r: 'Mixing Entropy (ΔS/R)',
  ce_iiw_wt_pct: 'Carbon Equiv. CE(IIW) (wt.%)',
  pcm_ito_bessyo_wt_pct: 'Crack Param. Pcm (wt.%)',
  total_alloying_wt_pct: 'Total Alloying (wt.%)',
  interstitial_cn_wt_pct: 'Interstitial C+N (wt.%)',
  carbide_formers_wt_pct: 'Carbide Formers (wt.%)',
  ni_eq_schaeffler: 'Ni Equiv. (Schaeffler)',
  cr_eq_schaeffler: 'Cr Equiv. (Schaeffler)',
  cluster_id: 'Processing Cluster',
  quench_medium: 'Quench Medium',
  cooling_mode: 'Cooling Mode',
  route_carburized: 'Carburized Route',
  route_mock_or_pseudo_carburized: 'Pseudo-Carburized Route',
  route_normalized: 'Normalized Route',
  route_annealed: 'Annealed Route',
  route_quenched: 'Quenched Route',
  route_tempered: 'Tempered Route',
  route_cold_worked: 'Cold-Worked Route',
  route_hot_rolled: 'Hot-Rolled Route',
  route_grade_spec_only: 'Grade Spec Only Flag',
  Fe: 'Fe Balance (wt.%)',
}

function formatAttributionLabel(feature: string): string {
  if (ATTRIBUTION_LABELS[feature]) return ATTRIBUTION_LABELS[feature]
  if (/^[A-Z][a-z]?$/.test(feature)) return `${feature} (wt.%)`
  return feature.replace(/_/g, ' ')
}

function formatAttributionMethod(method?: string): string {
  if (method === 'exact_tree_path_saabas') return 'Exact Tree Path (Saabas)'
  if (method === 'exact_treeshap') return 'Exact TreeSHAP'
  return method || 'Tree attribution'
}

interface PropertyLabPageProps {
  externalPayload?: SteelPredictPayload | null
  externalLabel?: string | null
  onOpenEvidence: (ev: EvidenceDrawerPayload) => void
  onSendToProcess: (composition: Record<string, number>, label: string) => void
  onAddToComparison?: (item: ComparisonTrayItem) => void
}

export function PropertyLabPage({
  externalPayload,
  externalLabel,
  onOpenEvidence,
  onSendToProcess,
  onAddToComparison,
}: PropertyLabPageProps) {
  const [schema, setSchema] = useState<SteelSchema | null>(null)
  const [presets, setPresets] = useState<SteelPreset[]>([])
  const [routes, setRoutes] = useState<SteelRoute[]>([])
  const [selectedPresetId, setSelectedPresetId] = useState<string>('')
  const [selectedRouteId, setSelectedRouteId] = useState<string>('')
  const [payload, setPayload] = useState<SteelPredictPayload | null>(null)
  const [lockFe, setLockFe] = useState<boolean>(false)
  const [isModifiedFromPreset, setIsModifiedFromPreset] = useState<boolean>(false)

  const [submittedRun, setSubmittedRun] = useState<{
    result: SteelPredictResponse
    payload: SteelPredictPayload
    label: string
    isPreset: boolean
    measuredTargets: SteelPreset['observed_reference_targets'] | null
  } | null>(null)
  const [isStale, setIsStale] = useState<boolean>(false)
  const [loading, setLoading] = useState<boolean>(false)
  const [error, setError] = useState<string | null>(null)
  const [explainTarget, setExplainTarget] = useState<'ys_mpa' | 'uts_mpa' | 'ductility_pct'>('uts_mpa')

  const abortRef = useRef<AbortController | null>(null)
  const requestIdRef = useRef<number>(0)

  const runPrediction = async (
    targetPayload: SteelPredictPayload,
    meta?: { label?: string; isPreset?: boolean; measuredTargets?: SteelPreset['observed_reference_targets'] | null }
  ) => {
    abortRef.current?.abort()
    const ctrl = new AbortController()
    abortRef.current = ctrl
    const reqId = ++requestIdRef.current
    const snapshot = structuredClone(targetPayload)
    setLoading(true)
    setError(null)
    try {
      const res = await apiClient.predictSteel({ ...snapshot, explain: true }, ctrl.signal)
      if (reqId !== requestIdRef.current) return
      const curPreset = presets.find((p) => p.preset_id === selectedPresetId) ?? null
      const isPres = meta?.isPreset ?? (!isModifiedFromPreset && curPreset !== null)
      const lbl =
        meta?.label ??
        (isPres && curPreset ? curPreset.label : externalLabel ?? `Custom Steel (Cluster ${snapshot.cluster_id})`)
      const meas = meta?.measuredTargets !== undefined ? meta.measuredTargets : isPres && curPreset ? curPreset.observed_reference_targets : null
      setSubmittedRun({ result: res, payload: snapshot, label: lbl, isPreset: isPres, measuredTargets: meas })
      setIsStale(false)
    } catch (err) {
      if (reqId !== requestIdRef.current) return
      if ((err as Error).name !== 'AbortError') {
        setError((err as Error).message)
      }
    } finally {
      if (reqId === requestIdRef.current) setLoading(false)
    }
  }

  useEffect(() => {
    const ctrl = new AbortController()
    Promise.all([
      apiClient.getSteelSchema(ctrl.signal),
      apiClient.getSteelPresets(ctrl.signal),
      apiClient.getSteelRoutes(ctrl.signal),
    ])
      .then(([sch, pr, rt]) => {
        setSchema(sch)
        setPresets(pr.presets)
        setRoutes(rt.routes)

        if (externalPayload) {
          setPayload({ ...externalPayload })
          const matchedRoute = rt.routes.find(
            (r) =>
              r.cluster_id === externalPayload.cluster_id &&
              r.quench_medium === externalPayload.quench_medium &&
              r.cooling_mode === externalPayload.cooling_mode &&
              r.route_quenched === externalPayload.route_quenched &&
              r.route_tempered === externalPayload.route_tempered &&
              r.route_annealed === externalPayload.route_annealed
          )
          setSelectedRouteId(matchedRoute?.route_id ?? 'CUSTOM')
          void runPrediction(externalPayload, { label: externalLabel ?? 'Imported Alloy', isPreset: false, measuredTargets: null })
        } else if (pr.presets.length > 0) {
          const first = pr.presets[0]
          setSelectedPresetId(first.preset_id)
          setPayload({ ...first.payload })
          const matchedRoute = rt.routes.find(
            (r) =>
              r.cluster_id === first.payload.cluster_id &&
              r.quench_medium === first.payload.quench_medium &&
              r.cooling_mode === first.payload.cooling_mode
          )
          setSelectedRouteId(matchedRoute?.route_id ?? rt.routes[0]?.route_id ?? '')
          void runPrediction(first.payload, { label: first.label, isPreset: true, measuredTargets: first.observed_reference_targets })
        }
      })
      .catch((err) => {
        if ((err as Error).name !== 'AbortError') {
          setError((err as Error).message)
        }
      })
    return () => {
      ctrl.abort()
      abortRef.current?.abort()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [externalPayload])

  const compSum = useMemo(() => {
    if (!payload) return 0
    return ALL_ELEMENTS.reduce((acc, el) => acc + (Number(payload[el]) || 0), 0)
  }, [payload])

  const result = submittedRun?.result ?? null

  const updateElement = (el: string, rawVal: string) => {
    if (!payload) return
    const val = rawVal === '' ? 0 : Number(rawVal)
    setPayload({ ...payload, [el]: Number.isFinite(val) ? val : 0 })
    setIsModifiedFromPreset(true)
    setIsStale(true)
  }

  const handleBalanceFe = () => {
    if (!payload || lockFe) return
    const nonFe = ALL_ELEMENTS.filter((e) => e !== 'Fe').reduce((acc, el) => acc + (Number(payload[el]) || 0), 0)
    const balancedFe = Math.max(0, Number((100 - nonFe).toFixed(4)))
    setPayload({ ...payload, Fe: balancedFe })
    setIsModifiedFromPreset(true)
    setIsStale(true)
  }

  const handleSelectRoute = (routeId: string) => {
    if (!payload) return
    setSelectedRouteId(routeId)
    const rt = routes.find((r) => r.route_id === routeId)
    if (!rt) return
    setPayload({
      ...payload,
      cluster_id: rt.cluster_id,
      quench_medium: rt.quench_medium,
      cooling_mode: rt.cooling_mode,
      route_carburized: rt.route_carburized,
      route_mock_or_pseudo_carburized: rt.route_mock_or_pseudo_carburized,
      route_normalized: rt.route_normalized,
      route_annealed: rt.route_annealed,
      route_quenched: rt.route_quenched,
      route_tempered: rt.route_tempered,
      route_cold_worked: rt.route_cold_worked,
      route_hot_rolled: rt.route_hot_rolled,
      route_grade_spec_only: rt.route_grade_spec_only,
    })
    setIsModifiedFromPreset(true)
    setIsStale(true)
  }

  const handleApplyPreset = (pid: string) => {
    const p = presets.find((x) => x.preset_id === pid)
    if (!p) return
    setSelectedPresetId(pid)
    setPayload({ ...p.payload })
    const matched = routes.find(
      (r) =>
        r.cluster_id === p.payload.cluster_id &&
        r.quench_medium === p.payload.quench_medium &&
        r.cooling_mode === p.payload.cooling_mode
    )
    setSelectedRouteId(matched?.route_id ?? '')
    setIsModifiedFromPreset(false)
    void runPrediction(p.payload, { label: p.label, isPreset: true, measuredTargets: p.observed_reference_targets })
  }

  const handleLoadBlockedDiagnostic = (mode: 'cluster11' | 'ood_alloy') => {
    if (!payload) return
    const next: SteelPredictPayload = { ...payload }
    if (mode === 'cluster11') {
      next.cluster_id = 11
      next.quench_medium = 'none'
      next.cooling_mode = 'none'
      next.route_carburized = 0
      next.route_mock_or_pseudo_carburized = 0
      next.route_normalized = 0
      next.route_annealed = 0
      next.route_quenched = 0
      next.route_tempered = 0
      next.route_cold_worked = 0
      next.route_hot_rolled = 0
      next.route_grade_spec_only = 1
      setSelectedRouteId('BLOCKED_C11')
    } else {
      next.Cu = 18.0
      next.Fe = 80.5
      setSelectedRouteId('OOD_TEST')
    }
    setPayload(next)
    setIsModifiedFromPreset(true)
    void runPrediction(next, { label: mode === 'cluster11' ? 'Blocked Cluster 11 Diagnostic' : 'OOD High-Cu Diagnostic', isPreset: false, measuredTargets: null })
  }

  const pushToDrawer = () => {
    if (!submittedRun) return
    const r = submittedRun.result
    onOpenEvidence({
      title: submittedRun.label,
      status: r.applicability.status,
      reliable: r.reliable_inference_allowed,
      provenanceLabel: submittedRun.isPreset ? 'Observed Training Preset' : 'Model Estimate',
      modelVersion: r.model_version,
      reasons: r.applicability.reasons,
      overallDistanceWtPct: r.applicability.overall_linf_wt_pct,
      clusterDistanceWtPct: r.applicability.same_cluster_linf_wt_pct,
      physicalWarnings: r.physical_validity.warnings,
      nearestReferences: r.nearest_experimental_references,
      intervalPolicy: r.interval_policy?.note,
      limitations: r.limitations,
      disclaimer: r.disclaimer,
    })
  }

  // Plotly chart for YS / UTS horizontal intervals
  const intervalChartData = useMemo(() => {
    if (!submittedRun || !submittedRun.result.reliable_inference_allowed) return []
    const res = submittedRun.result
    const ys = res.predictions.ys_mpa
    const uts = res.predictions.uts_mpa
    const traces: Record<string, unknown>[] = [
      {
        type: 'scatter',
        mode: 'markers',
        name: 'Model Estimate ± 90% Group-Weighted PI',
        y: ['Yield Strength (MPa)', 'Ultimate Tensile Strength (MPa)'],
        x: [ys.value, uts.value],
        marker: { color: '#3568A8', size: 11 },
        error_x: {
          type: 'data',
          symmetric: false,
          array: [
            ys.calibrated_interval_90 ? ys.calibrated_interval_90.upper - ys.value : 0,
            uts.calibrated_interval_90 ? uts.calibrated_interval_90.upper - uts.value : 0,
          ],
          arrayminus: [
            ys.calibrated_interval_90 ? ys.value - ys.calibrated_interval_90.lower : 0,
            uts.calibrated_interval_90 ? uts.value - uts.calibrated_interval_90.lower : 0,
          ],
          color: '#3568A8',
          thickness: 2,
          width: 7,
        },
        hovertemplate: '%{y}: %{x:.1f} MPa<extra></extra>',
      },
    ]
    if (submittedRun.measuredTargets) {
      traces.push({
        type: 'scatter',
        mode: 'markers',
        name: 'Measured Reference (Training)',
        y: ['Yield Strength (MPa)', 'Ultimate Tensile Strength (MPa)'],
        x: [submittedRun.measuredTargets.ys_mpa, submittedRun.measuredTargets.uts_mpa],
        marker: { color: '#147A53', size: 11, symbol: 'diamond' },
        hovertemplate: 'Measured %{y}: %{x:.1f} MPa<extra></extra>',
      })
    }
    return traces
  }, [submittedRun])

  const activeExplain = result?.predictions?.[explainTarget]?.local_explanation ?? null
  const explainUnit = explainTarget === 'ductility_pct' ? '%' : 'MPa'
  const explainDecimals = explainTarget === 'ductility_pct' ? 2 : 1

  const explanationData = useMemo(() => {
    if (!activeExplain) return []
    const rawItems = activeExplain.top_contributions?.length
      ? activeExplain.top_contributions
      : activeExplain.contributions ?? []
    if (!rawItems.length) return []
    const items = [...rawItems].slice(0, 8).reverse()
    return [
      {
        type: 'bar',
        orientation: 'h',
        y: items.map((c) => c.display_name ?? formatAttributionLabel(c.feature)),
        x: items.map((c) => c.contribution),
        customdata: items.map((c) => c.category ?? 'feature'),
        marker: {
          color: items.map((c) => (c.contribution >= 0 ? '#087F85' : '#B76E11')),
        },
        hovertemplate: `%{y} [%{customdata}]: %{x:+.2f} ${explainUnit}<extra></extra>`,
      },
    ]
  }, [activeExplain, explainUnit])

  if (!payload) {
    return (
      <div className="card">
        <p style={{ margin: 0, color: 'var(--ink-secondary)' }}>Loading Property Lab schema and training presets...</p>
      </div>
    )
  }

  return (
    <div className="lab-grid">
      {/* LEFT 30%: Inputs */}
      <div className="lab-inputs">
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Alloy Preset &amp; Actions</h2>
              <p className="card-subtitle">Training-verified baseline compositions</p>
            </div>
          </div>

          <label className="field-label" htmlFor="preset-select">Observed Training Steel Preset</label>
          <select
            id="preset-select"
            className="select"
            value={selectedPresetId}
            onChange={(e) => handleApplyPreset(e.target.value)}
          >
            <option value="">{externalLabel ? `Imported: ${externalLabel}` : 'Custom composition'}</option>
            {presets.map((p) => (
              <option key={p.preset_id} value={p.preset_id}>
                {p.label}
              </option>
            ))}
          </select>

          <div style={{ display: 'flex', gap: 8, marginTop: 10, flexWrap: 'wrap' }}>
            <button
              type="button"
              className="btn btn-primary"
              onClick={() => void runPrediction(payload)}
              disabled={loading}
              data-testid="run-predict-btn"
            >
              <Play size={14} /> {loading ? 'Computing...' : 'Run Prediction'}
            </button>
            <button
              type="button"
              className="btn"
              onClick={() => presets[0] && handleApplyPreset(presets[0].preset_id)}
              disabled={loading || presets.length === 0}
            >
              <RotateCcw size={14} /> Reset
            </button>
          </div>

          <div style={{ display: 'flex', gap: 6, marginTop: 10, flexWrap: 'wrap' }}>
            <button type="button" className="btn btn-sm" onClick={() => handleLoadBlockedDiagnostic('cluster11')}>
              Test Blocked Cluster 11
            </button>
            <button type="button" className="btn btn-sm" onClick={() => handleLoadBlockedDiagnostic('ood_alloy')}>
              Test OOD Alloy (Cu=18%)
            </button>
          </div>
        </div>

        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Processing Route (Clusters 0–10)</h2>
              <p className="card-subtitle">Coherent observed routes only (Cluster 11 blocked)</p>
            </div>
          </div>

          <label className="field-label" htmlFor="route-select">Heat Treatment &amp; Mechanical Route</label>
          <select
            id="route-select"
            className="select"
            value={selectedRouteId}
            onChange={(e) => handleSelectRoute(e.target.value)}
          >
            {selectedRouteId === 'BLOCKED_C11' && (
              <option value="BLOCKED_C11">Cluster 11 (Blocked: insufficient coverage)</option>
            )}
            {(selectedRouteId === 'CUSTOM' || selectedRouteId === 'OOD_TEST' || selectedRouteId === '') && (
              <option value={selectedRouteId}>Current / Custom Route (Cluster {payload.cluster_id})</option>
            )}
            {routes.map((rt) => (
              <option key={rt.route_id} value={rt.route_id}>
                {rt.route_id}: {rt.route_summary} (n={rt.train_count})
              </option>
            ))}
          </select>
        </div>

        <div className="card">
          <div className="card-header" style={{ marginBottom: 8 }}>
            <div>
              <h2 className="card-title">Composition (wt.%)</h2>
              <p className="card-subtitle num">
                Sum: <strong>{compSum.toFixed(3)} wt.%</strong> {compSum < 98.5 || compSum > 101.5 ? '(outside ~100 wt.% check)' : '(balanced)'}
              </p>
            </div>
            <button
              type="button"
              className="btn btn-sm"
              onClick={handleBalanceFe}
              disabled={lockFe}
              title={lockFe ? 'Unlock Fe first to rebalance Fe automatically' : 'Set Fe = 100 - sum(other elements)'}
            >
              <Scale size={13} /> Balance Fe
            </button>
          </div>

          <label style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 12, marginBottom: 10, color: 'var(--ink-secondary)' }}>
            <input type="checkbox" checked={lockFe} onChange={(e) => setLockFe(e.target.checked)} />
            Lock Fe (prevent Balance Fe overwrite)
          </label>

          <div style={{ fontSize: 11, fontWeight: 700, color: 'var(--ink-muted)', marginBottom: 6 }}>MAJOR &amp; COMMON ALLOYING</div>
          <div className="element-grid" style={{ marginBottom: 12 }}>
            {COMMON_ELEMENTS.map((el) => {
              const b = schema?.element_bounds_train[el]
              return (
                <div className="element-cell" key={el}>
                  <label htmlFor={`el-${el}`} title={b ? `Train range: ${b.min}–${b.max} wt.%` : undefined}>
                    <span>{el}</span>
                    {b && <span style={{ color: 'var(--ink-muted)', fontWeight: 400 }}>{b.max}</span>}
                  </label>
                  <input
                    id={`el-${el}`}
                    aria-label={`${el} wt.%`}
                    type="number"
                    step="0.01"
                    min={0}
                    max={100}
                    value={Number(Number(payload[el] ?? 0).toFixed(4))}
                    disabled={el === 'Fe' && lockFe}
                    onChange={(e) => updateElement(el, e.target.value)}
                  />
                </div>
              )
            })}
          </div>

          <details>
            <summary style={{ cursor: 'pointer', fontSize: 12, fontWeight: 600, color: 'var(--ink-secondary)' }}>
              Microalloying &amp; Trace Elements (Al, Nb, Ti, Co, N, P, S, B, Zr)
            </summary>
            <div className="element-grid" style={{ marginTop: 8 }}>
              {MINOR_ELEMENTS.map((el) => {
                const b = schema?.element_bounds_train[el]
                return (
                  <div className="element-cell" key={el}>
                    <label htmlFor={`el-${el}`} title={b ? `Train range: ${b.min}–${b.max} wt.%` : undefined}>
                      <span>{el}</span>
                      {b && <span style={{ color: 'var(--ink-muted)', fontWeight: 400 }}>{b.max}</span>}
                    </label>
                    <input
                      id={`el-${el}`}
                      type="number"
                      step="0.005"
                      min={0}
                      max={100}
                      value={Number(Number(payload[el] ?? 0).toFixed(4))}
                      onChange={(e) => updateElement(el, e.target.value)}
                    />
                  </div>
                )
              })}
            </div>
          </details>
        </div>
      </div>

      {/* RIGHT 70%: Results */}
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
            <span>Inputs modified — current estimates are stale. Export, comparison, and route handoff are locked until you click <strong>Run Prediction</strong>.</span>
          </div>
        )}

        {submittedRun && result && (
          <>
            {/* Status & Toolbar Card */}
            <div className="card">
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
                  <ApplicabilityBadge status={result.applicability.status} />
                  <span className="status-pill status-neutral num">
                    L_inf = {result.applicability.overall_linf_wt_pct.toFixed(3)} wt.%
                  </span>
                  <span className="status-pill status-neutral">
                    {submittedRun.isPreset ? 'Observed Training Preset' : 'Model Estimate'}
                  </span>
                </div>

                <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                  <button type="button" className="btn btn-sm" onClick={pushToDrawer} disabled={isStale || loading}>
                    <BookOpen size={14} /> Evidence Drawer
                  </button>
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={isStale || loading}
                    onClick={() => {
                      const comp: Record<string, number> = {}
                      ALL_ELEMENTS.forEach((e) => {
                        comp[e] = Number(submittedRun.payload[e] ?? 0)
                      })
                      onSendToProcess(comp, submittedRun.label)
                    }}
                  >
                    <SlidersHorizontal size={14} /> Explore Routes
                  </button>
                  {onAddToComparison && result.reliable_inference_allowed && (
                    <button
                      type="button"
                      className="btn btn-sm"
                      disabled={isStale || loading}
                      data-testid="prop-add-compare-btn"
                      onClick={() => {
                        const snap = submittedRun.payload
                        const comp: Record<string, number> = {}
                        ALL_ELEMENTS.forEach((e) => {
                          comp[e] = Number(snap[e] ?? 0)
                        })
                        onAddToComparison({
                          id: `steel-${Date.now()}-${snap.cluster_id}`,
                          domain: 'primary_steel',
                          label: submittedRun.label,
                          routeOrCondition: `Cluster ${snap.cluster_id} | quench=${snap.quench_medium} | cooling=${snap.cooling_mode}`,
                          provenance: submittedRun.isPreset ? 'observed_training_reference' : 'model_estimate',
                          modelVersion: result.model_version,
                          status: result.applicability.status,
                          reliable: result.reliable_inference_allowed,
                          composition: comp,
                          payload: { ...snap },
                          metrics: {
                            ys_mpa: {
                              value: result.predictions.ys_mpa.value,
                              lower: result.predictions.ys_mpa.calibrated_interval_90?.lower,
                              upper: result.predictions.ys_mpa.calibrated_interval_90?.upper,
                              unit: 'MPa',
                            },
                            uts_mpa: {
                              value: result.predictions.uts_mpa.value,
                              lower: result.predictions.uts_mpa.calibrated_interval_90?.lower,
                              upper: result.predictions.uts_mpa.calibrated_interval_90?.upper,
                              unit: 'MPa',
                            },
                            ductility_pct: {
                              value: result.predictions.ductility_pct.value,
                              lower: result.predictions.ductility_pct.calibrated_interval_90?.lower,
                              upper: result.predictions.ductility_pct.calibrated_interval_90?.upper,
                              unit: '%',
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
                    data-testid="prop-export-btn"
                    onClick={() =>
                      void apiClient.exportSession('html', 'Property Lab Screening Report', [
                        {
                          label: submittedRun.label,
                          engine: result.engine,
                          model_version: result.model_version,
                          status: result.status,
                          provenance: submittedRun.isPreset ? 'observed_training_reference' : 'model_estimate',
                          inputs: submittedRun.payload,
                          units: { ys_mpa: 'MPa', uts_mpa: 'MPa', ductility_pct: '%' },
                          outputs: {
                            ys_mpa: result.reliable_inference_allowed ? result.predictions.ys_mpa.value : null,
                            uts_mpa: result.reliable_inference_allowed ? result.predictions.uts_mpa.value : null,
                            ductility_pct: result.reliable_inference_allowed ? result.predictions.ductility_pct.value : null,
                          },
                          assumptions: result.limitations,
                          disclaimer: result.disclaimer,
                        },
                      ])
                    }
                  >
                    <Download size={14} /> Export HTML
                  </button>
                </div>
              </div>

              {!result.physical_validity.is_physically_consistent && (
                <div className="alert alert-danger" style={{ marginTop: 10 }}>
                  <AlertTriangle size={16} />
                  <div>
                    <strong>Physical Consistency Alert:</strong> {result.physical_validity.warnings.join(' ')}
                  </div>
                </div>
              )}

              {!result.reliable_inference_allowed && (
                <div className="alert alert-danger" style={{ marginTop: 10 }}>
                  <AlertTriangle size={16} />
                  <div>
                    <strong>Reliable Inference Blocked:</strong> {result.applicability.reasons.join(' ')} Calibrated intervals are suppressed.
                    <details style={{ marginTop: 6 }}>
                      <summary style={{ cursor: 'pointer', fontWeight: 600 }}>Diagnostic uncalibrated model readout (do not use for recommendations)</summary>
                      <div className="num" style={{ marginTop: 4 }}>
                        Raw uncalibrated: YS={result.predictions.ys_mpa.value.toFixed(1)} MPa | UTS={result.predictions.uts_mpa.value.toFixed(1)} MPa | Ductility={result.predictions.ductility_pct.value.toFixed(2)}%
                      </div>
                    </details>
                  </div>
                </div>
              )}

              {result.reliable_inference_allowed && (
                <div className="prop-grid" style={{ marginTop: 14 }}>
                  {(
                    [
                      ['ys_mpa', 'Yield Strength', 'MPa'],
                      ['uts_mpa', 'Ultimate Tensile Strength', 'MPa'],
                      ['ductility_pct', 'Elongation / Ductility', '%'],
                    ] as const
                  ).map(([key, title, unit]) => {
                    const p = result.predictions[key]
                    const ci = p.calibrated_interval_90
                    const measured = submittedRun?.measuredTargets ? submittedRun.measuredTargets[key] : null
                    return (
                      <div className="prop-card" key={key}>
                        <div className="prop-card-label">{title}</div>
                        <div className="prop-card-val">
                          {p.value.toFixed(key === 'ductility_pct' ? 2 : 1)} <span style={{ fontSize: 13 }}>{unit}</span>
                        </div>
                        <div className="prop-card-ci">
                          {ci ? `90% PI: [${ci.lower.toFixed(1)}, ${ci.upper.toFixed(1)}] ${unit}` : p.interval_unavailable_reason}
                        </div>
                        {measured !== null && (
                          <div style={{ marginTop: 6, fontSize: 12, color: '#147A53', fontWeight: 600 }} className="num">
                            Measured ref: {measured} {unit}
                          </div>
                        )}
                      </div>
                    )
                  })}
                </div>
              )}
            </div>

            {result.reliable_inference_allowed && (
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(360px, 1fr))', gap: 14 }}>
                <div className="card">
                  <h3 className="card-title">Strength Estimates &amp; 90% Group-Weighted Intervals (MPa)</h3>
                  <p className="card-subtitle">Horizontal whiskers show calibrated group-weighted bounds (not simultaneous guarantees)</p>
                  <PlotlyChart
                    height={250}
                    data={intervalChartData}
                    layout={{
                      margin: { t: 24, r: 18, b: 44, l: 190 },
                      xaxis: { title: 'Strength (MPa)', zeroline: false },
                      legend: { orientation: 'h', y: -0.28 },
                    }}
                  />
                </div>

                <div className="card">
                  <div className="card-header" style={{ marginBottom: 4 }}>
                    <div>
                      <h3 className="card-title">Local Feature Attribution</h3>
                      <p className="card-subtitle" data-testid="attribution-subtitle">
                        {`${formatAttributionMethod(activeExplain?.method)}${
                          activeExplain && typeof activeExplain.baseline_prediction === 'number' && typeof activeExplain.raw_prediction === 'number'
                            ? ` | Baseline: ${activeExplain.baseline_prediction.toFixed(explainDecimals)} ${explainUnit} -> Pred: ${activeExplain.raw_prediction.toFixed(explainDecimals)} ${explainUnit}`
                            : ''
                        }`}
                      </p>
                    </div>
                    <select
                      aria-label="Explanation Target"
                      className="select"
                      style={{ width: 'auto' }}
                      value={explainTarget}
                      onChange={(e) => setExplainTarget(e.target.value as 'ys_mpa' | 'uts_mpa' | 'ductility_pct')}
                    >
                      <option value="ys_mpa">YS (MPa)</option>
                      <option value="uts_mpa">UTS (MPa)</option>
                      <option value="ductility_pct">Ductility (%)</option>
                    </select>
                  </div>

                  {explanationData.length > 0 ? (
                    <PlotlyChart
                      height={260}
                      data={explanationData}
                      layout={{
                        margin: { t: 16, r: 22, b: 56, l: 170 },
                        yaxis: { automargin: true },
                        xaxis: { title: { text: `Contribution (${explainUnit}) — Teal (+) / Amber (-)` }, zeroline: true, zerolinewidth: 1.5, zerolinecolor: '#5C6F84' },
                      }}
                    />
                  ) : (
                    <p style={{ margin: '18px 0', color: 'var(--ink-secondary)', fontSize: 13 }}>
                      No local feature attributions were returned for this target.
                    </p>
                  )}

                  <p style={{ margin: '6px 0 0', fontSize: 11.5, color: 'var(--ink-muted)' }} data-testid="attribution-disclaimer">
                    {activeExplain?.note ?? activeExplain?.association_notice ?? 'Feature contributions reflect statistical model associations across correlated steel chemistry, processing, and descriptor variables, not causal metallurgical laws.'}
                  </p>
                </div>
              </div>
            )}

            {/* Nearest Experimental Training References */}
            <div className="card">
              <div className="card-header">
                <div>
                  <h3 className="card-title">Nearest Experimental Training Cases</h3>
                  <p className="card-subtitle">Measured training values are kept strictly distinct from predicted estimates</p>
                </div>
              </div>
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Record ID</th>
                      <th>Grade &amp; Cluster</th>
                      <th className="num">Chem Dist (L_inf)</th>
                      <th className="num">Measured YS (MPa)</th>
                      <th className="num">Measured UTS (MPa)</th>
                      <th className="num">Measured Ductility (%)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {result.nearest_experimental_references.map((ref, idx) => (
                      <tr key={`${ref.record_id}-${idx}`}>
                        <td className="num" style={{ fontWeight: 600 }}>{ref.record_id}</td>
                        <td>
                          <div>{ref.grade_name_raw ?? '—'}</div>
                          <div style={{ fontSize: 11, color: 'var(--ink-muted)' }}>{ref.cluster_display_name ?? `Cluster ${ref.cluster_id}`}</div>
                        </td>
                        <td className="num">{ref.linf_wt_pct.toFixed(4)} wt.%</td>
                        <td className="num">{ref.measured_ys_mpa}</td>
                        <td className="num">{ref.measured_uts_mpa}</td>
                        <td className="num">{ref.measured_ductility_pct}</td>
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
