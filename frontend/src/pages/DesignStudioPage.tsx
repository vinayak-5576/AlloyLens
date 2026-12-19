import { AlertTriangle, BookOpen, Compass, Download, FlaskConical, GitCompare, Play, SlidersHorizontal } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { apiClient } from '../api/client'
import { PlotlyChart } from '../components/PlotlyChart'
import { ApplicabilityBadge, ProvenanceBadge } from '../components/StatusBadges'
import type {
  ComparisonTrayItem,
  DesignCandidate,
  EvidenceDrawerPayload,
  SteelDesignResponse,
  SteelPredictPayload,
  SteelRoute,
  SteelSchema,
} from '../types/api'

const LOCKABLE_ELEMENTS = ['C', 'Mn', 'Cr', 'Mo', 'Ni', 'Si', 'V', 'Nb', 'Fe'] as const

interface DesignStudioPageProps {
  onOpenEvidence: (ev: EvidenceDrawerPayload) => void
  onSendToPropertyLab: (payload: SteelPredictPayload, label: string) => void
  onSendToProcess: (comp: Record<string, number>, label: string) => void
  onAddToComparison?: (item: ComparisonTrayItem) => void
}

export function DesignStudioPage({
  onOpenEvidence,
  onSendToPropertyLab,
  onSendToProcess,
  onAddToComparison,
}: DesignStudioPageProps) {
  const [schema, setSchema] = useState<SteelSchema | null>(null)
  const [routes, setRoutes] = useState<SteelRoute[]>([])

  const [ysMin, setYsMin] = useState<string>('350')
  const [ysMax, setYsMax] = useState<string>('')
  const [utsMin, setUtsMin] = useState<string>('500')
  const [utsMax, setUtsMax] = useState<string>('')
  const [ducMin, setDucMin] = useState<string>('10')
  const [ducMax, setDucMax] = useState<string>('')
  const [budget, setBudget] = useState<number>(180)
  const [seed, setSeed] = useState<number>(42)
  const [selectedClusters, setSelectedClusters] = useState<number[]>([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
  const [lockedElements, setLockedElements] = useState<Record<string, string>>({})
  const [includeLowSupport, setIncludeLowSupport] = useState<boolean>(false)

  const [result, setResult] = useState<SteelDesignResponse | null>(null)
  const [isStale, setIsStale] = useState<boolean>(false)
  const [activeTab, setActiveTab] = useState<'interval' | 'nominal_only' | 'near_miss'>('interval')
  const [selectedCand, setSelectedCand] = useState<DesignCandidate | null>(null)
  const [loading, setLoading] = useState<boolean>(false)
  const [error, setError] = useState<string | null>(null)

  const abortRef = useRef<AbortController | null>(null)
  const requestIdRef = useRef<number>(0)

  useEffect(() => {
    const ctrl = new AbortController()
    Promise.all([apiClient.getSteelSchema(ctrl.signal), apiClient.getSteelRoutes(ctrl.signal)])
      .then(([sch, rt]) => {
        setSchema(sch)
        setRoutes(rt.routes)
      })
      .catch((err) => {
        if ((err as Error).name !== 'AbortError') setError((err as Error).message)
      })
    return () => {
      ctrl.abort()
      abortRef.current?.abort()
    }
  }, [])

  const applyPreset = (kind: 'q0' | 'q1' | 'q5') => {
    if (kind === 'q0') {
      setYsMin('350'); setYsMax(''); setUtsMin('500'); setUtsMax(''); setDucMin('10'); setDucMax('')
      setLockedElements({})
    } else if (kind === 'q1') {
      setYsMin('400'); setYsMax(''); setUtsMin('585'); setUtsMax(''); setDucMin('18'); setDucMax('')
      setLockedElements({})
    } else {
      setYsMin(''); setYsMax(''); setUtsMin('1600'); setUtsMax(''); setDucMin('35'); setDucMax('')
      setLockedElements({})
    }
    setIsStale(true)
  }

  const runDesign = async () => {
    abortRef.current?.abort()
    const ctrl = new AbortController()
    abortRef.current = ctrl
    const reqId = ++requestIdRef.current
    setLoading(true)
    setError(null)
    try {
      const locksClean: Record<string, number> = {}
      Object.entries(lockedElements).forEach(([k, v]) => {
        if (v.trim() !== '') {
          const num = Number(v)
          if (Number.isFinite(num)) locksClean[k] = num
        }
      })
      const req: Record<string, unknown> = {
        ys_min: ysMin.trim() ? Number(ysMin) : null,
        ys_max: ysMax.trim() ? Number(ysMax) : null,
        uts_min: utsMin.trim() ? Number(utsMin) : null,
        uts_max: utsMax.trim() ? Number(utsMax) : null,
        ductility_min: ducMin.trim() ? Number(ducMin) : null,
        ductility_max: ducMax.trim() ? Number(ducMax) : null,
        locked_elements: locksClean,
        allowed_clusters: selectedClusters,
        budget,
        top_k: 12,
        seed,
        include_low_support: includeLowSupport,
      }
      const res = await apiClient.designSteel(req, ctrl.signal)
      if (reqId !== requestIdRef.current) return
      setResult(res)
      setIsStale(false)
      const nomOnlyList = res.nominal_only_alternatives ?? res.nominal_alternatives.filter((c) => !c.interval_satisfied)
      if (res.search_summary.interval_feasible_count > 0) {
        setActiveTab('interval')
        setSelectedCand(res.recommendations[0] ?? null)
      } else if (nomOnlyList.length > 0 || res.search_summary.nominal_feasible_count > 0) {
        setActiveTab('nominal_only')
        setSelectedCand(nomOnlyList[0] ?? res.nominal_alternatives[0] ?? null)
      } else {
        setActiveTab('near_miss')
        setSelectedCand(res.near_misses[0] ?? null)
      }
    } catch (err) {
      if (reqId !== requestIdRef.current) return
      if ((err as Error).name !== 'AbortError') setError((err as Error).message)
    } finally {
      if (reqId === requestIdRef.current) setLoading(false)
    }
  }

  // Run initial moderate Q0 search on mount for immediate real workspace utility
  useEffect(() => {
    void runDesign()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const nominalOnlyList = useMemo<DesignCandidate[]>(() => {
    if (!result) return []
    return result.nominal_only_alternatives ?? result.nominal_alternatives.filter((c) => !c.interval_satisfied)
  }, [result])

  const nominalOnlyCount = useMemo(() => {
    if (!result) return 0
    return (
      result.search_summary.nominal_only_feasible_count ??
      Math.max(0, result.search_summary.nominal_feasible_count - result.search_summary.interval_feasible_count)
    )
  }, [result])

  const currentList = useMemo<DesignCandidate[]>(() => {
    if (!result) return []
    if (activeTab === 'interval') {
      return result.status === 'interval_matches_found' ? result.recommendations : []
    }
    if (activeTab === 'nominal_only') {
      return nominalOnlyList
    }
    return result.near_misses
  }, [result, activeTab, nominalOnlyList])

  const totalCountInActiveTier = useMemo(() => {
    if (!result) return 0
    if (activeTab === 'interval') return result.search_summary.interval_feasible_count
    if (activeTab === 'nominal_only') return nominalOnlyCount
    return result.search_summary.near_miss_count
  }, [result, activeTab, nominalOnlyCount])

  const paretoChartData = useMemo(() => {
    if (!result) return []
    const pool = currentList
    if (pool.length === 0) return []

    const observedPts = pool.filter((c) => c.candidate_source === 'observed_training_seed')
    const hypPts = pool.filter((c) => c.candidate_source !== 'observed_training_seed')
    const frontierPts =
      activeTab === 'interval' ? result.pareto_frontier_interval : activeTab === 'nominal_only' ? result.pareto_frontier_nominal : []

    const toTrace = (
      pts: DesignCandidate[],
      name: string,
      color: string,
      symbol: string,
      size: number
    ): Record<string, unknown> => ({
      type: 'scatter',
      mode: 'markers',
      name,
      x: pts.map((c) => c.ductility_pct),
      y: pts.map((c) => c.uts_mpa),
      customdata: pts,
      marker: { color, size, symbol, line: { width: 1, color: '#14283C' } },
      text: pts.map(
        (c) =>
          `${c.route_id} | YS=${c.ys_mpa.toFixed(0)} MPa | UTS=${c.uts_mpa.toFixed(0)} MPa | Duc=${c.ductility_pct.toFixed(1)}%`
      ),
      hovertemplate: '%{text}<extra>' + name + '</extra>',
    })

    const traces: Record<string, unknown>[] = []
    if (observedPts.length) traces.push(toTrace(observedPts, 'Observed Training Seeds', '#147A53', 'circle', 10))
    if (hypPts.length) traces.push(toTrace(hypPts, 'Hypothetical Perturbed Candidates', '#3568A8', 'diamond', 10))

    if (frontierPts.length > 1) {
      const sortedFront = [...frontierPts].sort((a, b) => a.ductility_pct - b.ductility_pct)
      traces.push({
        type: 'scatter',
        mode: 'lines',
        name: 'Pareto Frontier',
        x: sortedFront.map((c) => c.ductility_pct),
        y: sortedFront.map((c) => c.uts_mpa),
        line: { color: '#087F85', width: 2, dash: 'dot' },
        hoverinfo: 'skip',
      })
    }

    if (selectedCand) {
      traces.push({
        type: 'scatter',
        mode: 'markers',
        name: 'Selected Candidate',
        x: [selectedCand.ductility_pct],
        y: [selectedCand.uts_mpa],
        marker: { color: 'rgba(8,127,133,0.18)', size: 18, line: { color: '#087F85', width: 3 } },
        hoverinfo: 'skip',
      })
    }
    return traces
  }, [result, currentList, activeTab, selectedCand])

  const openCandidateInPropertyLab = (cand: DesignCandidate) => {
    const rt = routes.find((r) => r.route_id === cand.route_id)
    if (!rt) return
    const fullPayload: SteelPredictPayload = {
      ...(cand.composition_wt_pct as SteelPredictPayload),
      Al: cand.composition_wt_pct.Al ?? 0,
      Cu: cand.composition_wt_pct.Cu ?? 0,
      Mn: cand.composition_wt_pct.Mn ?? 0,
      N: cand.composition_wt_pct.N ?? 0,
      Ni: cand.composition_wt_pct.Ni ?? 0,
      Ti: cand.composition_wt_pct.Ti ?? 0,
      S: cand.composition_wt_pct.S ?? 0,
      Fe: cand.composition_wt_pct.Fe ?? 98,
      Zr: cand.composition_wt_pct.Zr ?? 0,
      P: cand.composition_wt_pct.P ?? 0,
      Si: cand.composition_wt_pct.Si ?? 0,
      V: cand.composition_wt_pct.V ?? 0,
      Mo: cand.composition_wt_pct.Mo ?? 0,
      Co: cand.composition_wt_pct.Co ?? 0,
      C: cand.composition_wt_pct.C ?? 0,
      Nb: cand.composition_wt_pct.Nb ?? 0,
      B: cand.composition_wt_pct.B ?? 0,
      Cr: cand.composition_wt_pct.Cr ?? 0,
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
    }
    onSendToPropertyLab(fullPayload, `${cand.route_id} (${cand.candidate_source === 'observed_training_seed' ? 'Seed' : 'Hypothetical'})`)
  }

  return (
    <div className="lab-grid">
      {/* LEFT 30%: Search Constraints */}
      <div className="lab-inputs">
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Query Presets &amp; Target Bounds</h2>
              <p className="card-subtitle">Never guarantees experimental synthesis</p>
            </div>
          </div>

          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginBottom: 12 }}>
            <button type="button" className="btn btn-sm" onClick={() => applyPreset('q0')}>
              Moderate Exploratory
            </button>
            <button type="button" className="btn btn-sm" onClick={() => applyPreset('q1')}>
              Challenging Balanced
            </button>
            <button type="button" className="btn btn-sm" onClick={() => applyPreset('q5')}>
              Extreme Feasibility Test
            </button>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
            <div>
              <label className="field-label" htmlFor="ys-min">YS Min (MPa)</label>
              <input id="ys-min" className="input num" type="number" value={ysMin} onChange={(e) => { setYsMin(e.target.value); setIsStale(true) }} />
            </div>
            <div>
              <label className="field-label" htmlFor="ys-max">YS Max (MPa)</label>
              <input id="ys-max" className="input num" type="number" placeholder="any" value={ysMax} onChange={(e) => { setYsMax(e.target.value); setIsStale(true) }} />
            </div>
            <div>
              <label className="field-label" htmlFor="uts-min">UTS Min (MPa)</label>
              <input id="uts-min" className="input num" type="number" value={utsMin} onChange={(e) => { setUtsMin(e.target.value); setIsStale(true) }} />
            </div>
            <div>
              <label className="field-label" htmlFor="uts-max">UTS Max (MPa)</label>
              <input id="uts-max" className="input num" type="number" placeholder="any" value={utsMax} onChange={(e) => { setUtsMax(e.target.value); setIsStale(true) }} />
            </div>
            <div>
              <label className="field-label" htmlFor="duc-min">Ductility Min (%)</label>
              <input id="duc-min" className="input num" type="number" value={ducMin} onChange={(e) => { setDucMin(e.target.value); setIsStale(true) }} />
            </div>
            <div>
              <label className="field-label" htmlFor="duc-max">Ductility Max (%)</label>
              <input id="duc-max" className="input num" type="number" placeholder="any" value={ducMax} onChange={(e) => { setDucMax(e.target.value); setIsStale(true) }} />
            </div>
          </div>

          <div style={{ marginTop: 12 }}>
            <button type="button" className="btn btn-primary" style={{ width: '100%' }} onClick={() => void runDesign()} disabled={loading} data-testid="run-design-btn">
              <Play size={14} /> {loading ? 'Searching Supported Manifold...' : 'Run Inverse Design Search'}
            </button>
          </div>
        </div>

        <div className="card">
          <h3 className="card-title" style={{ marginBottom: 6 }}>Locked Elements (wt.%, Optional)</h3>
          <p className="card-subtitle" style={{ marginBottom: 10 }}>Leave blank to allow search within supported training bounds</p>
          <div className="element-grid">
            {LOCKABLE_ELEMENTS.map((el) => {
              const b = schema?.element_bounds_train[el]
              return (
                <div className="element-cell" key={el}>
                  <label htmlFor={`lock-${el}`}>
                    <span>{el}</span>
                    {b && <span style={{ color: 'var(--ink-muted)' }}>{b.max}</span>}
                  </label>
                  <input
                    id={`lock-${el}`}
                    type="number"
                    step="0.01"
                    placeholder="free"
                    value={lockedElements[el] ?? ''}
                    onChange={(e) => { setLockedElements((prev) => ({ ...prev, [el]: e.target.value })); setIsStale(true) }}
                  />
                </div>
              )
            })}
          </div>
        </div>

        <div className="card">
          <details>
            <summary style={{ cursor: 'pointer', fontWeight: 600, fontSize: 13 }}>
              Allowed Clusters, Budget ({budget}) &amp; Seed ({seed})
            </summary>
            <div style={{ marginTop: 10, display: 'flex', flexDirection: 'column', gap: 10 }}>
              <div>
                <label className="field-label" htmlFor="design-budget">Candidate Budget (20–500, est. ~{(budget / 180).toFixed(1)}s)</label>
                <input id="design-budget" type="range" min={40} max={500} step={20} value={budget} onChange={(e) => { setBudget(Number(e.target.value)); setIsStale(true) }} style={{ width: '100%' }} />
              </div>
              <div>
                <label className="field-label" htmlFor="design-seed">Repeatable Seed</label>
                <input id="design-seed" className="input num" type="number" value={seed} onChange={(e) => { setSeed(Number(e.target.value) || 42); setIsStale(true) }} />
              </div>
              <label style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 12 }}>
                <input type="checkbox" checked={includeLowSupport} onChange={(e) => { setIncludeLowSupport(e.target.checked); setIsStale(true) }} />
                Include low-support candidates (exploratory)
              </label>
              <div>
                <div className="field-label">Supported Clusters (Cluster 11 excluded)</div>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4 }}>
                  {Array.from({ length: 11 }, (_, cid) => {
                    const checked = selectedClusters.includes(cid)
                    return (
                      <label key={cid} style={{ fontSize: 11.5, padding: '2px 6px', border: '1px solid var(--border-hairline)', borderRadius: 4, background: checked ? 'var(--accent-teal-soft)' : '#fff' }}>
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={(e) => {
                            setSelectedClusters((prev) => (e.target.checked ? [...prev, cid] : prev.filter((x) => x !== cid)))
                            setIsStale(true)
                          }}
                        />{' '}
                        C{cid}
                      </label>
                    )
                  })}
                </div>
              </div>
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
            <span>Design constraints or filters were modified — shown candidates are stale. Click <strong>Run Inverse Design Search</strong> to recompute.</span>
          </div>
        )}

        {result && (
          <>
            <div className="card">
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                  <Compass size={17} color="#087F85" aria-hidden="true" />
                  <span style={{ fontWeight: 700, fontSize: 14 }}>Search Outcome:</span>
                  <span
                    className={`status-pill ${
                      result.status === 'interval_matches_found'
                        ? 'status-supported'
                        : result.status === 'nominal_matches_only'
                          ? 'status-low_support'
                          : 'status-unsupported'
                    }`}
                    data-testid="design-status-pill"
                  >
                    {result.status.replace(/_/g, ' ')}
                  </span>
                </div>
                <span className="num" style={{ fontSize: 12, color: 'var(--ink-secondary)' }}>
                  Evaluated: {result.search_summary.candidates_evaluated} | Valid Supported: {result.search_summary.valid_supported_count} | Interval: <strong>{result.search_summary.interval_feasible_count}</strong> | Nominal-Only Exclusive: <strong>{nominalOnlyCount}</strong> (All Nominal: {result.search_summary.nominal_feasible_count}) | {result.runtime_seconds.toFixed(2)}s
                </span>
              </div>

              <p style={{ margin: '8px 0 0 0', fontSize: 12.5, color: 'var(--ink-secondary)' }}>{result.status_explanation}</p>

              {result.search_summary.interval_feasible_count === 0 && (
                <div className="alert alert-warning" style={{ marginTop: 10 }}>
                  <AlertTriangle size={16} />
                  <span>
                    Zero candidates clear the conservative 90% conformal bounds on all constrained targets simultaneously. Any nominal matches are shown separately below and are NOT relabeled as robust.
                  </span>
                </div>
              )}
            </div>

            <div className="card">
              <div className="tab-bar">
                <button type="button" className={`tab-btn ${activeTab === 'interval' ? 'active' : ''}`} onClick={() => { setActiveTab('interval'); setSelectedCand(result.recommendations[0] ?? null) }}>
                  Interval-Screened ({result.search_summary.interval_feasible_count})
                </button>
                <button type="button" className={`tab-btn ${activeTab === 'nominal_only' ? 'active' : ''}`} onClick={() => { setActiveTab('nominal_only'); setSelectedCand(nominalOnlyList[0] ?? null) }}>
                  Nominal-Only Exclusive ({nominalOnlyCount})
                </button>
                <button type="button" className={`tab-btn ${activeTab === 'near_miss' ? 'active' : ''}`} onClick={() => { setActiveTab('near_miss'); setSelectedCand(result.near_misses[0] ?? null) }}>
                  Near Misses ({result.search_summary.near_miss_count})
                </button>
              </div>

              {totalCountInActiveTier > currentList.length && currentList.length > 0 && (
                <div className="alert alert-info" style={{ marginBottom: 10 }}>
                  <span>
                    Showing truncated top-K: <strong>{currentList.length}</strong> of <strong>{totalCountInActiveTier}</strong> candidates in this tier (Pareto scatter &amp; table reflect top-{currentList.length} ranked results).
                  </span>
                </div>
              )}

              {currentList.length === 0 ? (
                <p style={{ color: 'var(--ink-secondary)', margin: '8px 0' }}>
                  No candidates in this tier. Inspect Nominal-Only or Near Misses tabs to see shortfalls.
                </p>
              ) : (
                <>
                  <PlotlyChart
                    height={300}
                    data={paretoChartData}
                    layout={{
                      xaxis: { title: 'Predicted Ductility (%)' },
                      yaxis: { title: 'Predicted UTS (MPa)' },
                      legend: { orientation: 'h', y: -0.24 },
                      shapes: [
                        ...(utsMin ? [{ type: 'line', xref: 'paper', x0: 0, x1: 1, y0: Number(utsMin), y1: Number(utsMin), line: { dash: 'dash', color: '#B76E11', width: 1.5 } }] : []),
                        ...(ducMin ? [{ type: 'line', yref: 'paper', y0: 0, y1: 1, x0: Number(ducMin), x1: Number(ducMin), line: { dash: 'dash', color: '#B76E11', width: 1.5 } }] : []),
                      ],
                    }}
                    onPointClick={(_idx, _curve, customdata) => {
                      if (customdata && typeof customdata === 'object') {
                        setSelectedCand(customdata as DesignCandidate)
                      }
                    }}
                  />

                  <div className="table-wrap" style={{ marginTop: 12 }}>
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Provenance</th>
                          <th>Route</th>
                          <th className="num">YS (MPa)</th>
                          <th className="num">UTS (MPa)</th>
                          <th className="num">Duc (%)</th>
                          <th>Pareto</th>
                          <th>Support</th>
                        </tr>
                      </thead>
                      <tbody>
                        {currentList.map((cand, idx) => {
                          const isSel = selectedCand === cand
                          return (
                            <tr
                              key={`${cand.route_id}-${idx}`}
                              className={isSel ? 'selected-row' : undefined}
                              style={{ cursor: 'pointer' }}
                              onClick={() => setSelectedCand(cand)}
                            >
                              <td><ProvenanceBadge source={cand.candidate_source} /></td>
                              <td style={{ fontSize: 12 }}>
                                <div className="num" style={{ fontWeight: 600 }}>{cand.route_id} (C{cand.cluster_id})</div>
                                <div style={{ color: 'var(--ink-muted)', fontSize: 11 }}>{cand.observed_seed_record_id ?? 'Perturbed'}</div>
                              </td>
                              <td className="num">{cand.ys_mpa.toFixed(0)}</td>
                              <td className="num">{cand.uts_mpa.toFixed(0)}</td>
                              <td className="num">{cand.ductility_pct.toFixed(1)}</td>
                              <td className="num">
                                {cand.is_pareto_optimal_interval || cand.is_pareto_optimal_nominal ? 'Rank 1' : '—'}
                              </td>
                              <td><ApplicabilityBadge status={cand.applicability_status} /></td>
                            </tr>
                          )
                        })}
                      </tbody>
                    </table>
                  </div>
                </>
              )}
            </div>

            {selectedCand && (
              <div className="card">
                <div className="card-header">
                  <div>
                    <h3 className="card-title">Selected Candidate Inspector — {selectedCand.route_summary}</h3>
                    <p className="card-subtitle">
                      {selectedCand.is_hypothetical_unvalidated
                        ? 'Unvalidated material-design hypothesis (requires experimental verification)'
                        : `Seeded directly from observed training record ${selectedCand.observed_seed_record_id}`}
                    </p>
                  </div>
                  <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                    <button type="button" className="btn btn-sm" disabled={isStale || loading} onClick={() => openCandidateInPropertyLab(selectedCand)}>
                      <FlaskConical size={13} /> Open in Property Lab
                    </button>
                    <button
                      type="button"
                      className="btn btn-sm"
                      disabled={isStale || loading}
                      onClick={() => onSendToProcess(selectedCand.composition_wt_pct, `${selectedCand.route_id} Candidate`)}
                    >
                      <SlidersHorizontal size={13} /> Compare Routes
                    </button>
                    {onAddToComparison && (
                      <button
                        type="button"
                        className="btn btn-sm"
                        disabled={isStale || loading}
                        onClick={() =>
                          onAddToComparison({
                            id: `design-${selectedCand.route_id}-${selectedCand.uts_mpa.toFixed(1)}-${selectedCand.composition_wt_pct.C.toFixed(3)}`,
                            domain: 'primary_steel',
                            label: `${selectedCand.route_id} (${selectedCand.observed_seed_record_id ?? 'Perturbed'})`,
                            routeOrCondition: selectedCand.route_summary,
                            provenance: selectedCand.candidate_source,
                            modelVersion: result.model_version,
                            status: selectedCand.applicability_status,
                            reliable: true,
                            composition: selectedCand.composition_wt_pct,
                            payload: { ...selectedCand.composition_wt_pct, route_id: selectedCand.route_id, cluster_id: selectedCand.cluster_id },
                            metrics: {
                              ys_mpa: {
                                value: selectedCand.ys_mpa,
                                lower: selectedCand.intervals_90.ys_mpa?.lower,
                                upper: selectedCand.intervals_90.ys_mpa?.upper,
                                unit: 'MPa',
                              },
                              uts_mpa: {
                                value: selectedCand.uts_mpa,
                                lower: selectedCand.intervals_90.uts_mpa?.lower,
                                upper: selectedCand.intervals_90.uts_mpa?.upper,
                                unit: 'MPa',
                              },
                              ductility_pct: {
                                value: selectedCand.ductility_pct,
                                lower: selectedCand.intervals_90.ductility_pct?.lower,
                                upper: selectedCand.intervals_90.ductility_pct?.upper,
                                unit: '%',
                              },
                            },
                            disclaimer: result.disclaimer,
                          })
                        }
                      >
                        <GitCompare size={13} /> Add to Comparison
                      </button>
                    )}
                    <button
                      type="button"
                      className="btn btn-sm"
                      disabled={isStale || loading}
                      onClick={() =>
                        onOpenEvidence({
                          title: `Design Candidate (${selectedCand.route_id})`,
                          status: selectedCand.applicability_status,
                          reliable: true,
                          provenanceLabel: selectedCand.is_hypothetical_unvalidated ? 'Hypothetical Candidate' : 'Observed Seed',
                          modelVersion: result.model_version,
                          reasons: [
                            selectedCand.is_hypothetical_unvalidated
                              ? 'Local constrained perturbation around observed training seed.'
                              : `Observed training composition seed ${selectedCand.observed_seed_record_id}.`,
                          ],
                          overallDistanceWtPct: selectedCand.overall_linf_wt_pct,
                          clusterDistanceWtPct: selectedCand.same_cluster_linf_wt_pct,
                          nearestReferences:
                            selectedCand.nearest_train_references ??
                            (selectedCand.nearest_train_reference ? [selectedCand.nearest_train_reference] : []),
                          disclaimer: result.disclaimer,
                          limitations: result.limitations,
                        })
                      }
                    >
                      <BookOpen size={13} /> Evidence
                    </button>
                    <button
                      type="button"
                      className="btn btn-sm"
                      disabled={isStale || loading}
                      onClick={() =>
                        void apiClient.exportSession('json', 'Inverse Design Candidate Export', [
                          {
                            label: `${selectedCand.route_id} (${selectedCand.candidate_source})`,
                            engine: result.engine,
                            model_version: result.model_version,
                            status: result.status,
                            provenance: selectedCand.candidate_source,
                            inputs: selectedCand.composition_wt_pct,
                            units: { ys_mpa: 'MPa', uts_mpa: 'MPa', ductility_pct: '%' },
                            outputs: { ys_mpa: selectedCand.ys_mpa, uts_mpa: selectedCand.uts_mpa, ductility_pct: selectedCand.ductility_pct },
                            assumptions: result.limitations,
                            disclaimer: result.disclaimer,
                          },
                        ])
                      }
                    >
                      <Download size={13} /> Export
                    </button>
                  </div>
                </div>

                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 10, fontSize: 12 }} className="num">
                  {Object.entries(selectedCand.composition_wt_pct)
                    .filter(([, val]) => val > 0.0005)
                    .sort((a, b) => b[1] - a[1])
                    .map(([el, val]) => (
                      <span key={el} style={{ background: 'var(--bg-subtle)', padding: '3px 8px', borderRadius: 4 }}>
                        <strong>{el}</strong>: {val.toFixed(3)} wt.%
                      </span>
                    ))}
                </div>
              </div>
            )}
          </>
        )}
      </div>
    </div>
  )
}
