import { AlertTriangle, BookOpen, Download, Flame, GitCompare, Play } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { apiClient } from '../api/client'
import { PlotlyChart } from '../components/PlotlyChart'
import { ApplicabilityBadge } from '../components/StatusBadges'
import type {
  ComparisonTrayItem,
  CreepCurvePoint,
  CreepExploreResponse,
  CreepPredictPayload,
  CreepPredictResponse,
  CreepPreset,
  CreepSchema,
  EvidenceDrawerPayload,
} from '../types/api'

const CREEP_EDIT_ELEMENTS = ['C', 'Cr', 'Mo', 'W', 'Mn', 'Si', 'Ni', 'V', 'Nb', 'N'] as const

interface CreepLifeLabPageProps {
  onOpenEvidence: (ev: EvidenceDrawerPayload) => void
  onAddToComparison?: (item: ComparisonTrayItem) => void
}

function formatHoursDuration(hours: number): string {
  if (hours < 24) return `${hours.toFixed(1)} hours`
  const days = hours / 24
  if (days < 730) return `${hours.toFixed(0)} hours (~${days.toFixed(0)} days, illustrative constant-condition only)`
  const years = hours / 8760
  return `${hours.toFixed(0)} hours (~${years.toFixed(1)} years, illustrative constant-condition only)`
}

function buildGapSafeBandTraces(
  curve: CreepCurvePoint[],
  xAccessor: (pt: CreepCurvePoint) => number,
  namePrefix: string
): Record<string, unknown>[] {
  // Supported / low-support points carry valid values; unsupported points have y=null with connectgaps=false
  const xAll = curve.map(xAccessor)
  const yCenter = curve.map((pt) => (pt.is_gap ? null : pt.estimated_rupture_hours))
  const yUpper = curve.map((pt) => (pt.is_gap || !pt.calibrated_interval_90 ? null : pt.calibrated_interval_90.upper_hours))
  const yLower = curve.map((pt) => (pt.is_gap || !pt.calibrated_interval_90 ? null : pt.calibrated_interval_90.lower_hours))

  const supPts = curve.filter((pt) => !pt.is_gap && !pt.is_exploratory_low_support)
  const lowPts = curve.filter((pt) => !pt.is_gap && pt.is_exploratory_low_support)

  const traces: Record<string, unknown>[] = [
    {
      type: 'scatter',
      mode: 'lines',
      name: `${namePrefix} Upper 90% PI`,
      x: xAll,
      y: yUpper,
      connectgaps: false,
      line: { width: 0 },
      showlegend: false,
      hoverinfo: 'skip',
    },
    {
      type: 'scatter',
      mode: 'lines',
      name: '90% Prediction Band (13.018x)',
      x: xAll,
      y: yLower,
      connectgaps: false,
      fill: 'tonexty',
      fillcolor: 'rgba(53, 104, 168, 0.14)',
      line: { width: 0 },
      hoverinfo: 'skip',
    },
    {
      type: 'scatter',
      mode: 'lines',
      name: 'Model Trajectory (valid steps)',
      x: xAll,
      y: yCenter,
      connectgaps: false,
      line: { color: '#3568A8', width: 2.2 },
      hovertemplate: '%{x:.1f} → %{y:.1f} h<extra></extra>',
    },
  ]

  if (supPts.length) {
    traces.push({
      type: 'scatter',
      mode: 'markers',
      name: 'Supported',
      x: supPts.map(xAccessor),
      y: supPts.map((pt) => pt.estimated_rupture_hours),
      marker: { color: '#147A53', size: 8, symbol: 'circle' },
      hovertemplate: 'Supported: %{y:.1f} h<extra></extra>',
    })
  }
  if (lowPts.length) {
    traces.push({
      type: 'scatter',
      mode: 'markers',
      name: 'Low Support (Exploratory)',
      x: lowPts.map(xAccessor),
      y: lowPts.map((pt) => pt.estimated_rupture_hours),
      marker: { color: '#B76E11', size: 9, symbol: 'diamond-open', line: { width: 2 } },
      hovertemplate: 'Exploratory Low Support: %{y:.1f} h<extra></extra>',
    })
  }
  return traces
}

export function CreepLifeLabPage({ onOpenEvidence, onAddToComparison }: CreepLifeLabPageProps) {
  const [schema, setSchema] = useState<CreepSchema | null>(null)
  const [presets, setPresets] = useState<CreepPreset[]>([])
  const [selectedPresetId, setSelectedPresetId] = useState<string>('')
  const [payload, setPayload] = useState<CreepPredictPayload | null>(null)
  const [tempUnit, setTempUnit] = useState<'C' | 'K'>('C')
  const [studyHorizonHours, setStudyHorizonHours] = useState<string>('10000')
  const [isStale, setIsStale] = useState<boolean>(false)

  const [submittedRun, setSubmittedRun] = useState<{
    result: CreepExploreResponse
    payload: CreepPredictPayload
    preset: CreepPreset | null
  } | null>(null)
  const [isModifiedFromPreset, setIsModifiedFromPreset] = useState<boolean>(false)
  const [loading, setLoading] = useState<boolean>(false)
  const [error, setError] = useState<string | null>(null)

  // Scenario A / B comparison
  const [stressA, setStressA] = useState<number>(150)
  const [tempCA, setTempCA] = useState<number>(600)
  const [stressB, setStressB] = useState<number>(100)
  const [tempCB, setTempCB] = useState<number>(625)
  const [compareRes, setCompareRes] = useState<{ a: CreepPredictResponse; b: CreepPredictResponse } | null>(null)
  const [compareLoading, setCompareLoading] = useState<boolean>(false)

  const abortRef = useRef<AbortController | null>(null)
  const requestIdRef = useRef<number>(0)
  const compareReqIdRef = useRef<number>(0)

  const runExplore = async (target: CreepPredictPayload, matchedPreset?: CreepPreset | null) => {
    abortRef.current?.abort()
    const ctrl = new AbortController()
    abortRef.current = ctrl
    const reqId = ++requestIdRef.current
    const snapshot = structuredClone(target)
    delete snapshot.temperature_c
    setLoading(true)
    setError(null)
    try {
      const res = await apiClient.exploreCreep(snapshot, {}, ctrl.signal)
      if (reqId !== requestIdRef.current) return
      const curPreset = matchedPreset !== undefined ? matchedPreset : (!isModifiedFromPreset ? (presets.find((p) => p.preset_id === selectedPresetId) ?? null) : null)
      setSubmittedRun({ result: res, payload: snapshot, preset: curPreset })
      setIsStale(false)
    } catch (err) {
      if (reqId !== requestIdRef.current) return
      if ((err as Error).name !== 'AbortError') setError((err as Error).message)
    } finally {
      if (reqId === requestIdRef.current) setLoading(false)
    }
  }

  const runCompareAB = async (base: CreepPredictPayload) => {
    const cmpId = ++compareReqIdRef.current
    setCompareLoading(true)
    try {
      const baseClean: CreepPredictPayload = structuredClone(base)
      delete baseClean.temperature_c
      const payA = { ...baseClean, rupture_stress_mpa: stressA, temperature_k: Number((tempCA + 273.15).toFixed(2)) }
      const payB = { ...baseClean, rupture_stress_mpa: stressB, temperature_k: Number((tempCB + 273.15).toFixed(2)) }
      const [resA, resB] = await Promise.all([apiClient.predictCreep(payA), apiClient.predictCreep(payB)])
      if (cmpId !== compareReqIdRef.current) return
      setCompareRes({ a: resA, b: resB })
    } catch (err) {
      if (cmpId === compareReqIdRef.current) setError((err as Error).message)
    } finally {
      if (cmpId === compareReqIdRef.current) setCompareLoading(false)
    }
  }

  useEffect(() => {
    const ctrl = new AbortController()
    Promise.all([apiClient.getCreepSchema(ctrl.signal), apiClient.getCreepPresets(ctrl.signal)])
      .then(([sch, pr]) => {
        setSchema(sch)
        setPresets(pr.presets)
        if (pr.presets.length > 0) {
          const p0 = pr.presets[0]
          setSelectedPresetId(p0.preset_id)
          setPayload({ ...p0.payload })
          setStressA(p0.payload.rupture_stress_mpa)
          setTempCA(Math.round((Number(p0.payload.temperature_k ?? 873.15) - 273.15) * 10) / 10)
          setStressB(Math.max(40, Math.round(p0.payload.rupture_stress_mpa * 0.75)))
          setTempCB(Math.round((Number(p0.payload.temperature_k ?? 873.15) - 273.15 + 25) * 10) / 10)
          void runExplore(p0.payload, p0)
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
    if (!p) return
    setSelectedPresetId(pid)
    setPayload({ ...p.payload })
    setIsModifiedFromPreset(false)
    setCompareRes(null)
    setStressA(p.payload.rupture_stress_mpa)
    setTempCA(Math.round((Number(p.payload.temperature_k ?? 873.15) - 273.15) * 10) / 10)
    void runExplore(p.payload, p)
  }

  const result = submittedRun?.result ?? null

  const horizonVal = studyHorizonHours.trim() ? Number(studyHorizonHours) : null

  const stressTraces = useMemo(() => {
    if (!result) return []
    const base = result.base_condition
    const traces = buildGapSafeBandTraces(result.stress_life_curve, (pt) => pt.rupture_stress_mpa, 'Stress')
    const refs = base.nearest_experimental_tests.filter((t) => Math.abs(t.temperature_k - base.inputs_normalized.temperature_k) <= 35)
    if (refs.length) {
      traces.push({
        type: 'scatter',
        mode: 'markers',
        name: 'Nearby Experimental Tests',
        x: refs.map((t) => t.rupture_stress_mpa),
        y: refs.map((t) => t.measured_lifetime_h),
        marker: { color: '#14283C', size: 9, symbol: 'cross' },
        text: refs.map((t) => `${t.record_id}: ${t.measured_lifetime_h} h @ ${t.rupture_stress_mpa} MPa, ${(t.temperature_k - 273.15).toFixed(0)}°C`),
        hovertemplate: '%{text}<extra>Measured</extra>',
      })
    }
    return traces
  }, [result])

  const tempTraces = useMemo(() => {
    if (!result) return []
    const xAcc = (pt: CreepCurvePoint) => (tempUnit === 'C' ? Number((pt.temperature_k - 273.15).toFixed(1)) : pt.temperature_k)
    const traces = buildGapSafeBandTraces(result.temperature_life_curve, xAcc, 'Temperature')
    const refs = result.base_condition.nearest_experimental_tests
    if (refs.length) {
      traces.push({
        type: 'scatter',
        mode: 'markers',
        name: 'Nearby Experimental Tests',
        x: refs.map((t) => (tempUnit === 'C' ? t.temperature_k - 273.15 : t.temperature_k)),
        y: refs.map((t) => t.measured_lifetime_h),
        marker: { color: '#14283C', size: 9, symbol: 'cross' },
        text: refs.map((t) => `${t.record_id}: ${t.measured_lifetime_h} h @ ${t.rupture_stress_mpa} MPa`),
        hovertemplate: '%{text}<extra>Measured</extra>',
      })
    }
    return traces
  }, [result, tempUnit])

  if (!payload) {
    return (
      <div className="card">
        <p style={{ margin: 0, color: 'var(--ink-secondary)' }}>Loading Creep Rupture Life engine &amp; Cambridge MAP domain bounds...</p>
      </div>
    )
  }

  const basePred = result?.base_condition
  const displayTempVal = tempUnit === 'C' ? Number(((Number(payload.temperature_k ?? 873.15)) - 273.15).toFixed(2)) : Number(Number(payload.temperature_k ?? 873.15).toFixed(2))
  const currentPreset = submittedRun?.preset ?? null

  return (
    <div className="lab-grid">
      {/* LEFT 30%: Separate Cambridge MAP Controls */}
      <div className="lab-inputs">
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Ferritic Steel State (Cambridge MAP)</h2>
              <p className="card-subtitle">Separate 2.25Cr &amp; 9–12 wt.% Cr domain</p>
            </div>
          </div>

          <label className="field-label" htmlFor="creep-preset-sel">Supported Heat-Resistant Preset</label>
          <select id="creep-preset-sel" className="select" value={selectedPresetId} onChange={(e) => applyPreset(e.target.value)}>
            {presets.map((p) => (
              <option key={p.preset_id} value={p.preset_id}>{p.label}</option>
            ))}
          </select>

          <div style={{ marginTop: 10, fontSize: 12, color: 'var(--ink-secondary)' }} className="num">
            <div>Norm: {payload.norm_temp_k} K / {payload.norm_time_h} h ({schema?.cooling_codes[String(payload.norm_cooling_code)] ?? payload.norm_cooling_code})</div>
            <div>Temper: {payload.temper_temp_k} K / {payload.temper_time_h} h ({schema?.cooling_codes[String(payload.temper_cooling_code)] ?? payload.temper_cooling_code})</div>
            <div>Annealing: <strong>{payload.is_annealed === 1 ? `Active (${payload.anneal_temp_k} K)` : 'Inactive (masked NaN sentinel)'}</strong></div>
          </div>
        </div>

        <div className="card">
          <h3 className="card-title" style={{ marginBottom: 4 }}>Constant Service Loading</h3>
          <p className="card-subtitle" style={{ marginBottom: 10 }}>
            Uniaxial material tensile stress (MPa) — not external pressure
          </p>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            <div>
              <label className="field-label" htmlFor="creep-stress">Applied Uniaxial Stress (MPa)</label>
              <input
                id="creep-stress"
                className="input num"
                type="number"
                min={1}
                step={5}
                value={payload.rupture_stress_mpa}
                onChange={(e) => {
                  setPayload({ ...payload, rupture_stress_mpa: Number(e.target.value) || 0 })
                  setIsModifiedFromPreset(true)
                  setIsStale(true)
                }}
              />
            </div>

            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 4 }}>
                <label className="field-label" style={{ margin: 0 }} htmlFor="creep-temp">Service Temperature ({tempUnit === 'C' ? '°C' : 'K'})</label>
                <div style={{ display: 'flex', gap: 4 }}>
                  <button type="button" className={`btn btn-sm ${tempUnit === 'C' ? 'btn-primary' : ''}`} onClick={() => setTempUnit('C')}>°C</button>
                  <button type="button" className={`btn btn-sm ${tempUnit === 'K' ? 'btn-primary' : ''}`} onClick={() => setTempUnit('K')}>K</button>
                </div>
              </div>
              <input
                id="creep-temp"
                className="input num"
                type="number"
                step={5}
                value={displayTempVal}
                onChange={(e) => {
                  const v = Number(e.target.value)
                  const tk = tempUnit === 'C' ? v + 273.15 : v
                  setPayload({ ...payload, temperature_k: Number(tk.toFixed(2)) })
                  setIsModifiedFromPreset(true)
                  setIsStale(true)
                }}
              />
            </div>

            <div>
              <label className="field-label" htmlFor="study-horizon">Hypothetical Study Horizon (hours, non-safety)</label>
              <input
                id="study-horizon"
                className="input num"
                type="number"
                min={0}
                value={studyHorizonHours}
                onChange={(e) => setStudyHorizonHours(e.target.value)}
              />
            </div>

            <button
              type="button"
              className="btn btn-primary"
              onClick={() => void runExplore(payload)}
              disabled={loading}
              data-testid="run-creep-btn"
            >
              <Play size={14} /> {loading ? 'Simulating Creep Curves...' : 'Run Creep Scenario'}
            </button>

            <button
              type="button"
              className="btn btn-sm"
              onClick={() => {
                const ood = { ...payload, Cr: 5.0 }
                setPayload(ood)
                setIsModifiedFromPreset(true)
                void runExplore(ood, null)
              }}
            >
              Test Blocked 5% Cr Subfamily
            </button>
          </div>
        </div>

        <div className="card">
          <details>
            <summary style={{ cursor: 'pointer', fontSize: 12.5, fontWeight: 600 }}>Bounded Custom Chemistry (wt.%)</summary>
            <div className="element-grid" style={{ marginTop: 8 }}>
              {CREEP_EDIT_ELEMENTS.map((el) => (
                <div className="element-cell" key={el}>
                  <label htmlFor={`creep-el-${el}`}>{el}</label>
                  <input
                    id={`creep-el-${el}`}
                    type="number"
                    step="0.05"
                    min={0}
                    value={Number(Number(payload[el] ?? 0).toFixed(4))}
                    onChange={(e) => {
                      setPayload({ ...payload, [el]: Number(e.target.value) || 0 })
                      setIsModifiedFromPreset(true)
                      setIsStale(true)
                    }}
                  />
                </div>
              ))}
            </div>
          </details>
        </div>
      </div>

      {/* RIGHT 70%: Results & Log Curves */}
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
            <span>Creep inputs changed — export, comparison, and scenario actions are locked until you click <strong>Run Creep Scenario</strong>.</span>
          </div>
        )}

        {submittedRun && basePred && result && (
          <>
            <div className="card">
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                  <Flame size={17} color="#087F85" aria-hidden="true" />
                  <ApplicabilityBadge status={basePred.applicability.status} />
                  <span className="status-pill status-neutral num">{basePred.inputs_normalized.subfamily}</span>
                  <span className="status-pill status-neutral num">
                    {basePred.inputs_normalized.temperature_c}°C ({basePred.inputs_normalized.temperature_k} K) | {basePred.inputs_normalized.rupture_stress_mpa} MPa
                  </span>
                </div>

                <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={isStale || loading}
                    onClick={() =>
                      onOpenEvidence({
                        title: `Creep Rupture — ${basePred.inputs_normalized.subfamily}`,
                        status: basePred.applicability.status,
                        reliable: basePred.reliable_inference_allowed,
                        provenanceLabel: 'Failure-Only Empirical Screening',
                        modelVersion: basePred.model_version,
                        reasons: basePred.applicability.reasons,
                        overallDistanceWtPct: basePred.applicability.chem_linf_wt_pct,
                        intervalPolicy: basePred.prediction.calibrated_interval_90?.note,
                        limitations: basePred.limitations,
                        disclaimer: basePred.disclaimer,
                      })
                    }
                  >
                    <BookOpen size={14} /> Evidence Drawer
                  </button>
                  {onAddToComparison && basePred.reliable_inference_allowed && (
                    <button
                      type="button"
                      className="btn btn-sm"
                      disabled={isStale || loading}
                      data-testid="creep-add-compare-btn"
                      onClick={() => {
                        const snap = submittedRun.payload
                        onAddToComparison({
                          id: `creep-${Date.now()}`,
                          domain: 'creep',
                          label: `${basePred.inputs_normalized.subfamily} @ ${basePred.inputs_normalized.rupture_stress_mpa} MPa`,
                          routeOrCondition: `${basePred.inputs_normalized.temperature_c}°C (${basePred.inputs_normalized.temperature_k} K), is_annealed=${basePred.inputs_normalized.is_annealed}`,
                          provenance: 'model_estimate',
                          modelVersion: basePred.model_version,
                          status: basePred.applicability.status,
                          reliable: basePred.reliable_inference_allowed,
                          composition: Object.fromEntries(CREEP_EDIT_ELEMENTS.map((el) => [el, Number(snap[el] ?? 0)])),
                          payload: { ...snap },
                          metrics: {
                            rupture_hours: {
                              value: basePred.prediction.estimated_rupture_hours,
                              lower: basePred.prediction.calibrated_interval_90?.lower_hours,
                              upper: basePred.prediction.calibrated_interval_90?.upper_hours,
                              unit: 'hours',
                            },
                          },
                          disclaimer: basePred.disclaimer,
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
                    data-testid="creep-export-btn"
                    onClick={() =>
                      void apiClient.exportSession('html', 'Creep Rupture Screening Export', [
                        {
                          label: `${basePred.inputs_normalized.subfamily} @ ${basePred.inputs_normalized.rupture_stress_mpa} MPa, ${basePred.inputs_normalized.temperature_k} K`,
                          engine: basePred.engine,
                          model_version: basePred.model_version,
                          status: basePred.status,
                          provenance: 'model_estimate',
                          inputs: submittedRun.payload,
                          units: { estimated_rupture_hours: 'hours', rupture_stress_mpa: 'MPa', temperature_k: 'K' },
                          outputs: basePred.prediction,
                          assumptions: basePred.limitations,
                          disclaimer: basePred.disclaimer,
                        },
                      ])
                    }
                  >
                    <Download size={14} /> Export
                  </button>
                </div>
              </div>

              {!basePred.reliable_inference_allowed ? (
                <div className="alert alert-danger" style={{ marginTop: 10 }}>
                  <AlertTriangle size={16} />
                  <div>
                    <strong>Condition Outside Creep Domain:</strong> {basePred.applicability.reasons.join(' ')} Calibrated intervals are suppressed.
                  </div>
                </div>
              ) : (
                <div style={{ marginTop: 14, display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))', gap: 12 }}>
                  <div className="prop-card">
                    <div className="prop-card-label">Estimated Rupture Life (Constant Conditions)</div>
                    <div className="prop-card-val">{formatHoursDuration(basePred.prediction.estimated_rupture_hours)}</div>
                    <div className="prop-card-ci">
                      log10(hours): {basePred.prediction.log10_rupture_hours.toFixed(3)}
                      {currentPreset && ` | Preset measured ref: ${currentPreset.observed_reference_targets.lifetime_h} h`}
                    </div>
                  </div>
                  <div className="prop-card">
                    <div className="prop-card-label">Transformed 90% Group-Weighted Interval</div>
                    <div className="prop-card-val" style={{ fontSize: 18 }}>
                      [{basePred.prediction.calibrated_interval_90?.lower_hours.toLocaleString()}, {basePred.prediction.calibrated_interval_90?.upper_hours.toLocaleString()}] h
                    </div>
                    <div className="prop-card-ci">
                      Multiplicative width: ÷/{basePred.prediction.calibrated_interval_90?.multiplicative_factor}× (±{basePred.prediction.calibrated_interval_90?.half_width_log10} log10 h)
                    </div>
                  </div>
                  <div className="prop-card">
                    <div className="prop-card-label">Comparable-Regime Trend Check</div>
                    <div className="prop-card-val" style={{ fontSize: 18, color: '#147A53' }}>
                      {result.trend_consistency.stress_monotonicity_violations + result.trend_consistency.temp_monotonicity_violations} violations
                    </div>
                    <div className="prop-card-ci">
                      Checked {result.trend_consistency.supported_stress_steps} stress steps &amp; {result.trend_consistency.supported_temp_steps} temp steps (non-global check)
                    </div>
                  </div>
                </div>
              )}

              {basePred.reliable_inference_allowed && horizonVal && basePred.prediction.calibrated_interval_90 && (
                <div className="alert alert-info" style={{ marginTop: 10 }}>
                  <span>
                    <strong>Hypothetical Study Horizon ({horizonVal.toLocaleString()} h, non-safety screening comparison):</strong>{' '}
                    {basePred.prediction.calibrated_interval_90.lower_hours >= horizonVal
                      ? 'Entire 90% prediction interval lies above the study horizon.'
                      : basePred.prediction.calibrated_interval_90.upper_hours <= horizonVal
                        ? 'Entire 90% prediction interval lies below the study horizon.'
                        : 'The 90% prediction interval spans across the study horizon (uncertain).'}
                    {' '}This is NOT an inspection schedule or safe operating threshold.
                  </span>
                </div>
              )}

              <div className="alert alert-warning" style={{ marginTop: 10 }}>
                <AlertTriangle size={15} />
                <span>{basePred.disclaimer}</span>
              </div>
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(360px, 1fr))', gap: 14 }}>
              <div className="card">
                <h3 className="card-title">Stress vs. Rupture Hours (Fixed {basePred.inputs_normalized.temperature_c}°C)</h3>
                <p className="card-subtitle">Log10 y-axis; unsupported stresses left as blank gaps (never interpolated across domain edge)</p>
                <PlotlyChart
                  height={305}
                  data={stressTraces}
                  layout={{
                    xaxis: { title: 'Applied Uniaxial Stress (MPa)' },
                    yaxis: { type: 'log', title: 'Rupture Life (hours, log10)' },
                    margin: { t: 28, r: 22, b: 88, l: 64 },
                    legend: { orientation: 'h', y: -0.34 },
                    shapes: horizonVal
                      ? [{ type: 'line', xref: 'paper', x0: 0, x1: 1, y0: horizonVal, y1: horizonVal, line: { dash: 'dash', color: '#8A4F08', width: 1.4 } }]
                      : [],
                  }}
                />
              </div>

              <div className="card">
                <h3 className="card-title">Temperature vs. Rupture Hours (Fixed {basePred.inputs_normalized.rupture_stress_mpa} MPa)</h3>
                <p className="card-subtitle">Log10 y-axis; shaded band omitted on unsupported gaps</p>
                <PlotlyChart
                  height={305}
                  data={tempTraces}
                  layout={{
                    xaxis: { title: `Service Temperature (${tempUnit === 'C' ? '°C' : 'K'})` },
                    yaxis: { type: 'log', title: 'Rupture Life (hours, log10)' },
                    margin: { t: 28, r: 22, b: 88, l: 64 },
                    legend: { orientation: 'h', y: -0.34 },
                    shapes: horizonVal
                      ? [{ type: 'line', xref: 'paper', x0: 0, x1: 1, y0: horizonVal, y1: horizonVal, line: { dash: 'dash', color: '#8A4F08', width: 1.4 } }]
                      : [],
                  }}
                />
              </div>
            </div>

            {/* Side-by-side Scenario Comparison A vs B */}
            <div className="card">
              <div className="card-header">
                <div>
                  <h3 className="card-title">Side-by-Side Scenario Comparison (Same Material State)</h3>
                  <p className="card-subtitle">Compare two constant stress/temperature operating points independently</p>
                </div>
                <button type="button" className="btn btn-primary btn-sm" onClick={() => submittedRun && void runCompareAB(submittedRun.payload)} disabled={compareLoading || isStale || loading}>
                  {compareLoading ? 'Comparing...' : 'Compare A vs B'}
                </button>
              </div>

              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 12, marginBottom: 12 }}>
                <div style={{ border: '1px solid var(--border-hairline)', borderRadius: 6, padding: 10 }}>
                  <div style={{ fontWeight: 700, marginBottom: 6 }}>Scenario A</div>
                  <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
                    <div>
                      <label className="field-label" htmlFor="scA-s">Stress (MPa)</label>
                      <input id="scA-s" className="input num" type="number" value={stressA} onChange={(e) => setStressA(Number(e.target.value) || 0)} />
                    </div>
                    <div>
                      <label className="field-label" htmlFor="scA-t">Temp (°C)</label>
                      <input id="scA-t" className="input num" type="number" value={tempCA} onChange={(e) => setTempCA(Number(e.target.value) || 0)} />
                    </div>
                  </div>
                </div>

                <div style={{ border: '1px solid var(--border-hairline)', borderRadius: 6, padding: 10 }}>
                  <div style={{ fontWeight: 700, marginBottom: 6 }}>Scenario B</div>
                  <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
                    <div>
                      <label className="field-label" htmlFor="scB-s">Stress (MPa)</label>
                      <input id="scB-s" className="input num" type="number" value={stressB} onChange={(e) => setStressB(Number(e.target.value) || 0)} />
                    </div>
                    <div>
                      <label className="field-label" htmlFor="scB-t">Temp (°C)</label>
                      <input id="scB-t" className="input num" type="number" value={tempCB} onChange={(e) => setTempCB(Number(e.target.value) || 0)} />
                    </div>
                  </div>
                </div>
              </div>

              {compareRes && (
                <div className="table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Scenario</th>
                        <th>Support</th>
                        <th className="num">Stress / Temp</th>
                        <th className="num">Estimate (hours)</th>
                        <th className="num">90% Interval (hours)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(
                        [
                          ['Scenario A', compareRes.a],
                          ['Scenario B', compareRes.b],
                        ] as const
                      ).map(([lbl, r]) => {
                        return (
                          <tr key={String(lbl)}>
                            <td style={{ fontWeight: 600 }}>{lbl}</td>
                            <td><ApplicabilityBadge status={r.applicability.status} /></td>
                            <td className="num">{r.inputs_normalized.rupture_stress_mpa} MPa | {r.inputs_normalized.temperature_c}°C</td>
                            <td className="num">{r.reliable_inference_allowed ? `${r.prediction.estimated_rupture_hours.toLocaleString()} h` : 'Blocked'}</td>
                            <td className="num">
                              {r.prediction.calibrated_interval_90
                                ? `[${r.prediction.calibrated_interval_90.lower_hours.toLocaleString()}, ${r.prediction.calibrated_interval_90.upper_hours.toLocaleString()}] h`
                                : 'Suppressed'}
                            </td>
                          </tr>
                        )
                      })}
                    </tbody>
                  </table>
                  {compareRes.a.reliable_inference_allowed && compareRes.b.reliable_inference_allowed && (
                    <div style={{ padding: '8px 10px', fontSize: 12, background: 'var(--bg-subtle)' }} className="num">
                      Model-based ratio (A / B):{' '}
                      <strong>
                        {(compareRes.a.prediction.estimated_rupture_hours / Math.max(compareRes.b.prediction.estimated_rupture_hours, 1e-6)).toFixed(2)}×
                      </strong>{' '}
                      (point-estimate comparison only; NOT a calibrated ratio interval)
                    </div>
                  )}
                </div>
              )}
            </div>

            {/* Nearest Experimental Tests */}
            <div className="card">
              <h3 className="card-title" style={{ marginBottom: 8 }}>Nearest Experimental Creep Rupture Tests</h3>
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Record ID</th>
                      <th>Subfamily</th>
                      <th className="num">Chem L_inf</th>
                      <th className="num">Test Stress (MPa)</th>
                      <th className="num">Test Temp (K)</th>
                      <th className="num">Measured Rupture Life (h)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {basePred.nearest_experimental_tests.map((t) => (
                      <tr key={t.record_id}>
                        <td className="num" style={{ fontWeight: 600 }}>{t.record_id}</td>
                        <td>{t.steel_subfamily}</td>
                        <td className="num">{t.chem_linf_wt_pct.toFixed(4)} wt.%</td>
                        <td className="num">{t.rupture_stress_mpa}</td>
                        <td className="num">{t.temperature_k}</td>
                        <td className="num">{t.measured_lifetime_h}</td>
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
