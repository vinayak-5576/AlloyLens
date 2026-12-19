import { AlertTriangle, BookOpen, FlaskConical, Play } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { apiClient } from '../api/client'
import { PlotlyChart } from '../components/PlotlyChart'
import { ApplicabilityBadge } from '../components/StatusBadges'
import type {
  EvidenceDrawerPayload,
  ProcessRouteEntry,
  SteelPredictPayload,
  SteelPreset,
  SteelProcessExploreResponse,
  SteelRoute,
} from '../types/api'

const ELEM_KEYS = ['Al', 'Cu', 'Mn', 'N', 'Ni', 'Ti', 'S', 'Fe', 'Zr', 'P', 'Si', 'V', 'Mo', 'Co', 'C', 'Nb', 'B', 'Cr']

interface ProcessExplorerPageProps {
  externalComposition?: Record<string, number> | null
  externalLabel?: string | null
  onOpenEvidence: (ev: EvidenceDrawerPayload) => void
  onSendToPropertyLab: (payload: SteelPredictPayload, label: string) => void
}

export function ProcessExplorerPage({
  externalComposition,
  externalLabel,
  onOpenEvidence,
  onSendToPropertyLab,
}: ProcessExplorerPageProps) {
  const [presets, setPresets] = useState<SteelPreset[]>([])
  const [routesCatalog, setRoutesCatalog] = useState<SteelRoute[]>([])
  const [selectedPresetId, setSelectedPresetId] = useState<string>('')
  const [composition, setComposition] = useState<Record<string, number> | null>(null)
  const [compLabel, setCompLabel] = useState<string>('Preset Steel')

  const [submittedRun, setSubmittedRun] = useState<{
    result: SteelProcessExploreResponse
    composition: Record<string, number>
    label: string
  } | null>(null)
  const [baselineRouteId, setBaselineRouteId] = useState<string>('')
  const [showLowSupport, setShowLowSupport] = useState<boolean>(true)
  const [sortBy, setSortBy] = useState<'pareto' | 'uts' | 'ys' | 'duc'>('pareto')
  const [loading, setLoading] = useState<boolean>(false)
  const [error, setError] = useState<string | null>(null)

  const abortRef = useRef<AbortController | null>(null)
  const requestIdRef = useRef<number>(0)

  const runExplore = async (comp: Record<string, number>, lbl?: string) => {
    abortRef.current?.abort()
    const ctrl = new AbortController()
    abortRef.current = ctrl
    const reqId = ++requestIdRef.current
    const snapComp = structuredClone(comp)
    const snapLabel = lbl ?? compLabel
    setLoading(true)
    setError(null)
    try {
      const res = await apiClient.exploreProcess(snapComp, true, ctrl.signal)
      if (reqId !== requestIdRef.current) return
      setSubmittedRun({ result: res, composition: snapComp, label: snapLabel })
      const firstSup = res.supported_routes[0] ?? res.low_support_routes[0]
      if (firstSup) setBaselineRouteId(firstSup.route_id)
    } catch (err) {
      if (reqId !== requestIdRef.current) return
      if ((err as Error).name !== 'AbortError') setError((err as Error).message)
    } finally {
      if (reqId === requestIdRef.current) setLoading(false)
    }
  }

  const result = submittedRun?.result ?? null

  useEffect(() => {
    const ctrl = new AbortController()
    Promise.all([apiClient.getSteelPresets(ctrl.signal), apiClient.getSteelRoutes(ctrl.signal)])
      .then(([pr, rt]) => {
        setPresets(pr.presets)
        setRoutesCatalog(rt.routes)

        if (externalComposition) {
          setComposition(externalComposition)
          setCompLabel(externalLabel ?? 'Imported Alloy')
          setSelectedPresetId('')
          void runExplore(externalComposition, externalLabel ?? 'Imported Alloy')
        } else if (pr.presets.length > 0) {
          const p0 = pr.presets[0]
          const comp: Record<string, number> = {}
          ELEM_KEYS.forEach((el) => {
            comp[el] = Number(p0.payload[el] ?? 0)
          })
          setSelectedPresetId(p0.preset_id)
          setComposition(comp)
          setCompLabel(p0.label)
          void runExplore(comp, p0.label)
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
  }, [externalComposition])

  const handlePresetChange = (pid: string) => {
    const p = presets.find((x) => x.preset_id === pid)
    if (!p) return
    const comp: Record<string, number> = {}
    ELEM_KEYS.forEach((el) => {
      comp[el] = Number(p.payload[el] ?? 0)
    })
    setSelectedPresetId(pid)
    setComposition(comp)
    setCompLabel(p.label)
    void runExplore(comp, p.label)
  }

  const allDisplayRoutes = useMemo(() => {
    if (!result) return []
    const combined = showLowSupport
      ? [...result.supported_routes, ...result.low_support_routes]
      : [...result.supported_routes]
    return combined.sort((a, b) => {
      if (sortBy === 'uts') return b.uts_mpa - a.uts_mpa
      if (sortBy === 'ys') return b.ys_mpa - a.ys_mpa
      if (sortBy === 'duc') return b.ductility_pct - a.ductility_pct
      const ra = a.pareto_rank ?? 999
      const rb = b.pareto_rank ?? 999
      return ra !== rb ? ra - rb : b.uts_mpa - a.uts_mpa
    })
  }, [result, showLowSupport, sortBy])

  const baseline = useMemo(
    () => allDisplayRoutes.find((r) => r.route_id === baselineRouteId) ?? allDisplayRoutes[0] ?? null,
    [allDisplayRoutes, baselineRouteId]
  )

  const chartTraces = useMemo(() => {
    if (!result) return []
    const sup = result.supported_routes.filter((r) => !r.is_pareto_optimal)
    const pareto = result.supported_routes.filter((r) => r.is_pareto_optimal)
    const low = showLowSupport ? result.low_support_routes : []

    const mkTrace = (items: ProcessRouteEntry[], name: string, color: string, symbol: string, withErr: boolean) => ({
      type: 'scatter',
      mode: 'markers',
      name,
      x: items.map((r) => r.ductility_pct),
      y: items.map((r) => r.uts_mpa),
      error_y: withErr
        ? {
            type: 'data',
            array: items.map((r) => r.intervals_90.uts_mpa?.half_width ?? 0),
            visible: true,
            thickness: 1.2,
            color,
          }
        : undefined,
      marker: { color, size: 10, symbol },
      text: items.map(
        (r) => `${r.route_id} (C${r.cluster_id}): UTS=${r.uts_mpa.toFixed(0)} MPa, YS=${r.ys_mpa.toFixed(0)} MPa, Duc=${r.ductility_pct.toFixed(1)}%`
      ),
      hovertemplate: '%{text}<extra>' + name + '</extra>',
    })

    const out: Record<string, unknown>[] = []
    if (pareto.length) out.push(mkTrace(pareto, 'Pareto-Optimal Supported', '#087F85', 'star', true))
    if (sup.length) out.push(mkTrace(sup, 'Supported Routes', '#3568A8', 'circle', false))
    if (low.length) out.push(mkTrace(low, 'Low-Support Exploratory', '#B76E11', 'triangle-up', false))
    return out
  }, [result, showLowSupport])

  const openRouteInPropertyLab = (entry: ProcessRouteEntry) => {
    const snapComp = submittedRun?.composition ?? composition
    if (!snapComp) return
    const rt = routesCatalog.find((r) => r.route_id === entry.route_id)
    if (!rt) return
    const payload: SteelPredictPayload = {
      ...(snapComp as SteelPredictPayload),
      Al: snapComp.Al ?? 0,
      Cu: snapComp.Cu ?? 0,
      Mn: snapComp.Mn ?? 0,
      N: snapComp.N ?? 0,
      Ni: snapComp.Ni ?? 0,
      Ti: snapComp.Ti ?? 0,
      S: snapComp.S ?? 0,
      Fe: snapComp.Fe ?? 98,
      Zr: snapComp.Zr ?? 0,
      P: snapComp.P ?? 0,
      Si: snapComp.Si ?? 0,
      V: snapComp.V ?? 0,
      Mo: snapComp.Mo ?? 0,
      Co: snapComp.Co ?? 0,
      C: snapComp.C ?? 0,
      Nb: snapComp.Nb ?? 0,
      B: snapComp.B ?? 0,
      Cr: snapComp.Cr ?? 0,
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
    onSendToPropertyLab(payload, `${submittedRun?.label ?? compLabel} — ${rt.route_id}`)
  }

  return (
    <div className="lab-grid">
      {/* LEFT 30%: Fixed Chemistry & Comparison Controls */}
      <div className="lab-inputs">
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Fixed Steel Chemistry</h2>
              <p className="card-subtitle">Chemistry held constant across all coherent training routes</p>
            </div>
          </div>

          <label className="field-label" htmlFor="proc-preset-select">Select Steel Preset</label>
          <select
            id="proc-preset-select"
            className="select"
            value={selectedPresetId}
            onChange={(e) => handlePresetChange(e.target.value)}
          >
            <option value="">{externalComposition ? `Imported: ${compLabel}` : 'Choose preset...'}</option>
            {presets.map((p) => (
              <option key={p.preset_id} value={p.preset_id}>{p.label}</option>
            ))}
          </select>

          {composition && (
            <div style={{ marginTop: 10, display: 'flex', flexWrap: 'wrap', gap: 6, fontSize: 11.5 }} className="num">
              {Object.entries(composition)
                .filter(([, v]) => v > 0.0005)
                .sort((a, b) => b[1] - a[1])
                .map(([el, v]) => (
                  <span key={el} style={{ background: 'var(--bg-subtle)', padding: '2px 7px', borderRadius: 4 }}>
                    <strong>{el}</strong>: {v.toFixed(3)}%
                  </span>
                ))}
            </div>
          )}

          <button
            type="button"
            className="btn btn-primary"
            style={{ width: '100%', marginTop: 12 }}
            onClick={() => composition && void runExplore(composition)}
            disabled={loading || !composition}
          >
            <Play size={14} /> {loading ? 'Evaluating 37 Routes...' : 'Recompute Route Matrix'}
          </button>
        </div>

        <div className="card">
          <h3 className="card-title" style={{ marginBottom: 8 }}>Comparison Controls</h3>
          <label className="field-label" htmlFor="baseline-route-sel">Baseline Route for Deltas</label>
          <select
            id="baseline-route-sel"
            className="select"
            value={baselineRouteId}
            onChange={(e) => setBaselineRouteId(e.target.value)}
          >
            {allDisplayRoutes.map((r) => (
              <option key={r.route_id} value={r.route_id}>
                {r.route_id} (C{r.cluster_id}) — UTS {r.uts_mpa.toFixed(0)} MPa
              </option>
            ))}
          </select>

          <label style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 12, marginTop: 10 }}>
            <input type="checkbox" checked={showLowSupport} onChange={(e) => setShowLowSupport(e.target.checked)} />
            Show low-support exploratory routes
          </label>
        </div>
      </div>

      {/* RIGHT 70%: Trade-off Plot & Route Table */}
      <div className="lab-results">
        {error && (
          <div className="alert alert-danger" role="alert">
            <AlertTriangle size={16} />
            <span>{error}</span>
          </div>
        )}

        {result && (
          <>
            <div className="card">
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8 }}>
                <div>
                  <h2 className="card-title">Strength–Ductility Route Trade-Offs</h2>
                  <p className="card-subtitle">
                    Supported routes: <strong>{result.tradeoff_summary.n_supported_routes}</strong> ({result.tradeoff_summary.n_pareto_optimal_supported} Pareto-optimal) | Low-support exploratory: <strong>{result.tradeoff_summary.n_low_support_routes}</strong> | Unsupported/Disabled: <strong>{result.tradeoff_summary.n_unsupported_or_invalid_routes}</strong>
                  </p>
                </div>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() =>
                    onOpenEvidence({
                      title: `Process Explorer — ${compLabel}`,
                      status: result.supported_routes.length > 0 ? 'supported' : 'low_support',
                      reliable: result.supported_routes.length > 0,
                      provenanceLabel: 'Model Route Association',
                      modelVersion: result.model_version,
                      reasons: [result.disclaimer],
                      limitations: result.limitations,
                      disclaimer: result.disclaimer,
                    })
                  }
                >
                  <BookOpen size={14} /> Association Evidence
                </button>
              </div>

              <div className="alert alert-info" style={{ marginTop: 10 }}>
                <span>{result.disclaimer}</span>
              </div>

              <PlotlyChart
                height={300}
                data={chartTraces}
                layout={{
                  xaxis: { title: 'Predicted Ductility (%)' },
                  yaxis: { title: 'Predicted UTS (MPa)' },
                  legend: { orientation: 'h', y: -0.24 },
                }}
              />
            </div>

            <div className="card">
              <div className="card-header">
                <h3 className="card-title">Observed Training Routes Comparison (MPa &amp; % pts)</h3>
                <select aria-label="Sort routes" className="select" style={{ width: 'auto' }} value={sortBy} onChange={(e) => setSortBy(e.target.value as 'pareto' | 'uts' | 'ys' | 'duc')}>
                  <option value="pareto">Sort: Pareto Rank</option>
                  <option value="uts">Sort: UTS Descending</option>
                  <option value="ys">Sort: YS Descending</option>
                  <option value="duc">Sort: Ductility Descending</option>
                </select>
              </div>

              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Route</th>
                      <th>Support</th>
                      <th className="num">YS (MPa)</th>
                      <th className="num">UTS (MPa)</th>
                      <th className="num">Duc (%)</th>
                      <th className="num">Δ vs {baseline?.route_id ?? 'Base'}</th>
                      <th>Action</th>
                    </tr>
                  </thead>
                  <tbody>
                    {allDisplayRoutes.map((r) => {
                      const dUts = baseline ? r.uts_mpa - baseline.uts_mpa : 0
                      const dDuc = baseline ? r.ductility_pct - baseline.ductility_pct : 0
                      return (
                        <tr key={r.route_id} className={r.is_pareto_optimal ? 'selected-row' : undefined}>
                          <td>
                            <div style={{ fontWeight: 600 }} className="num">
                              {r.route_id} {r.is_pareto_optimal ? '★ Pareto' : ''}
                            </div>
                            <div style={{ fontSize: 11, color: 'var(--ink-muted)' }}>{r.route_summary} (n={r.train_route_count})</div>
                          </td>
                          <td><ApplicabilityBadge status={r.applicability_status} /></td>
                          <td className="num">{r.ys_mpa.toFixed(0)}</td>
                          <td className="num">{r.uts_mpa.toFixed(0)}</td>
                          <td className="num">{r.ductility_pct.toFixed(1)}</td>
                          <td className="num" style={{ fontSize: 11.5 }}>
                            {dUts >= 0 ? `+${dUts.toFixed(0)}` : dUts.toFixed(0)} MPa / {dDuc >= 0 ? `+${dDuc.toFixed(1)}` : dDuc.toFixed(1)} pp
                          </td>
                          <td>
                            <button type="button" className="btn btn-sm" onClick={() => openRouteInPropertyLab(r)}>
                              <FlaskConical size={12} /> Inspect
                            </button>
                          </td>
                        </tr>
                      )
                    })}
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
