import { AlertTriangle, ArrowDown, ArrowUp, Download, GitCompare, Trash2 } from 'lucide-react'
import { useMemo, useState } from 'react'
import { apiClient } from '../api/client'
import { PlotlyChart } from '../components/PlotlyChart'
import { ApplicabilityBadge } from '../components/StatusBadges'
import type { ComparisonDomain, ComparisonTrayItem } from '../types/api'

interface AlloyComparisonPageProps {
  items: ComparisonTrayItem[]
  onRemove: (id: string) => void
  onMove: (id: string, dir: -1 | 1) => void
  onClearDomain: (domain: ComparisonDomain) => void
}

const DOMAIN_LABELS: Record<ComparisonDomain, string> = {
  primary_steel: 'Primary Steel (YS / UTS / Ductility)',
  creep: 'Creep Rupture Life (Hours, Constant Stress/Temp)',
  fatigue: 'Fatigue Strength (10^7 Cycles Rotating-Bending, MPa)',
}

export function AlloyComparisonPage({ items, onRemove, onMove, onClearDomain }: AlloyComparisonPageProps) {
  const [activeDomain, setActiveDomain] = useState<ComparisonDomain>('primary_steel')

  const counts = useMemo(
    () => ({
      primary_steel: items.filter((i) => i.domain === 'primary_steel').length,
      creep: items.filter((i) => i.domain === 'creep').length,
      fatigue: items.filter((i) => i.domain === 'fatigue').length,
    }),
    [items]
  )

  const domainItems = useMemo(() => items.filter((i) => i.domain === activeDomain).slice(0, 4), [items, activeDomain])

  const allElements = useMemo(() => {
    const keys = new Set<string>()
    domainItems.forEach((it) => {
      Object.entries(it.composition).forEach(([el, val]) => {
        if (val > 0.0005) keys.add(el)
      })
    })
    return Array.from(keys).sort((a, b) => {
      if (a === 'Fe') return -1
      if (b === 'Fe') return 1
      return (domainItems[0]?.composition[b] ?? 0) - (domainItems[0]?.composition[a] ?? 0)
    })
  }, [domainItems])

  const chartData = useMemo(() => {
    if (domainItems.length === 0) return []
    if (activeDomain === 'primary_steel') {
      return (['ys_mpa', 'uts_mpa'] as const).map((metric, idx) => ({
        type: 'bar',
        name: metric === 'ys_mpa' ? 'Yield Strength (MPa)' : 'UTS (MPa)',
        x: domainItems.map((i) => i.label),
        y: domainItems.map((i) => i.metrics[metric]?.value ?? null),
        error_y: {
          type: 'data',
          symmetric: false,
          array: domainItems.map((i) => {
            const m = i.metrics[metric]
            return m && m.upper !== undefined && m.upper !== null && m.value !== null ? m.upper - m.value : 0
          }),
          arrayminus: domainItems.map((i) => {
            const m = i.metrics[metric]
            return m && m.lower !== undefined && m.lower !== null && m.value !== null ? m.value - m.lower : 0
          }),
          visible: true,
        },
        marker: { color: idx === 0 ? '#087F85' : '#3568A8' },
      }))
    }
    const mKey = activeDomain === 'creep' ? 'rupture_hours' : 'fatigue_strength_mpa'
    return [
      {
        type: 'bar',
        name: activeDomain === 'creep' ? 'Estimated Rupture Hours' : 'Fatigue Strength @ 10^7 (MPa)',
        x: domainItems.map((i) => i.label),
        y: domainItems.map((i) => i.metrics[mKey]?.value ?? null),
        error_y: {
          type: 'data',
          symmetric: false,
          array: domainItems.map((i) => {
            const m = i.metrics[mKey]
            return m && m.upper !== undefined && m.upper !== null && m.value !== null ? m.upper - m.value : 0
          }),
          arrayminus: domainItems.map((i) => {
            const m = i.metrics[mKey]
            return m && m.lower !== undefined && m.lower !== null && m.value !== null ? m.value - m.lower : 0
          }),
          visible: true,
        },
        marker: { color: '#3568A8' },
      },
    ]
  }, [domainItems, activeDomain])

  const handleExport = (fmt: 'json' | 'csv' | 'html') => {
    void apiClient.exportSession(
      fmt,
      `AlloyLens Comparison — ${DOMAIN_LABELS[activeDomain]}`,
      domainItems.map((it) => ({
        label: it.label,
        engine: it.domain,
        model_version: it.modelVersion,
        status: it.status,
        provenance: it.provenance,
        inputs: it.payload,
        units: Object.fromEntries(Object.entries(it.metrics).map(([k, v]) => [k, v.unit])),
        outputs: it.metrics,
        assumptions: [it.routeOrCondition],
        disclaimer: it.disclaimer,
      }))
    )
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      <div className="card">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10 }}>
          <div>
            <h2 className="card-title" style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <GitCompare size={18} color="#087F85" aria-hidden="true" />
              Same-Domain Alloy Comparison Tray (2–4 Cases)
            </h2>
            <p className="card-subtitle">
              Compares exact saved payloads, 90% prediction intervals, provenance, and chemistry deltas strictly within compatible scientific domains.
            </p>
          </div>
          {domainItems.length > 0 && (
            <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
              <button type="button" className="btn btn-sm" onClick={() => handleExport('json')}>
                <Download size={13} /> JSON
              </button>
              <button type="button" className="btn btn-sm" onClick={() => handleExport('csv')}>
                <Download size={13} /> CSV
              </button>
              <button type="button" className="btn btn-sm" onClick={() => handleExport('html')}>
                <Download size={13} /> Print HTML
              </button>
              <button type="button" className="btn btn-sm" onClick={() => onClearDomain(activeDomain)}>
                <Trash2 size={13} /> Clear Domain
              </button>
            </div>
          )}
        </div>

        <div className="tab-bar" style={{ marginTop: 12 }}>
          {(['primary_steel', 'creep', 'fatigue'] as ComparisonDomain[]).map((d) => (
            <button
              key={d}
              type="button"
              className={`tab-btn ${activeDomain === d ? 'active' : ''}`}
              onClick={() => setActiveDomain(d)}
            >
              {d === 'primary_steel' ? 'Primary Steel' : d === 'creep' ? 'Creep Rupture' : 'Fatigue Resistance'} ({counts[d]})
            </button>
          ))}
        </div>

        <div className="alert alert-info">
          <span>
            Domain isolation enforced: cross-domain comparison (e.g., Primary Tensile vs. Creep Rupture vs. Fatigue Endurance) is disabled because target definitions, specimen loadings, and alloy schemas are scientifically distinct.
          </span>
        </div>
      </div>

      {domainItems.length === 0 ? (
        <div className="card">
          <p style={{ margin: 0, color: 'var(--ink-secondary)' }}>
            No saved cases in <strong>{DOMAIN_LABELS[activeDomain]}</strong> yet. Use the <strong>Add to Comparison</strong> button inside{' '}
            {activeDomain === 'primary_steel'
              ? 'Property Lab or Design Studio'
              : activeDomain === 'creep'
                ? 'Creep Life Lab'
                : 'Fatigue Lab'}{' '}
            to add up to 4 cases here.
          </p>
        </div>
      ) : (
        <>
          {domainItems.length < 2 && (
            <div className="alert alert-warning">
              <AlertTriangle size={16} />
              <span>Add at least one more compatible case (2–4 recommended) to compare intervals and composition deltas side by side.</span>
            </div>
          )}

          <div className="card">
            <h3 className="card-title">{DOMAIN_LABELS[activeDomain]} — Property &amp; Interval Comparison</h3>
            <PlotlyChart
              height={300}
              data={chartData}
              layout={{
                barmode: 'group',
                yaxis: {
                  type: activeDomain === 'creep' ? 'log' : 'linear',
                  title:
                    activeDomain === 'primary_steel'
                      ? 'Strength (MPa)'
                      : activeDomain === 'creep'
                        ? 'Estimated Rupture Hours (log10)'
                        : '10^7-Cycle Fatigue Strength (MPa)',
                },
                legend: { orientation: 'h', y: -0.24 },
              }}
            />
          </div>

          <div className="card">
            <h3 className="card-title" style={{ marginBottom: 8 }}>Exact Cases, Provenance &amp; Process Differences</h3>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>#</th>
                    <th>Case Label &amp; Condition</th>
                    <th>Support &amp; Provenance</th>
                    <th className="num">Predictions &amp; 90% PI</th>
                    <th>Order / Remove</th>
                  </tr>
                </thead>
                <tbody>
                  {domainItems.map((it, idx) => (
                    <tr key={it.id}>
                      <td className="num" style={{ fontWeight: 700 }}>{idx + 1}</td>
                      <td>
                        <div style={{ fontWeight: 600 }}>{it.label}</div>
                        <div style={{ fontSize: 11.5, color: 'var(--ink-muted)' }}>{it.routeOrCondition}</div>
                        <div style={{ fontSize: 11, color: 'var(--ink-muted)' }} className="num">v{it.modelVersion}</div>
                      </td>
                      <td>
                        <div style={{ display: 'flex', flexDirection: 'column', gap: 4, alignItems: 'flex-start' }}>
                          <ApplicabilityBadge status={it.status} />
                          <span className="status-pill status-neutral">{it.provenance}</span>
                        </div>
                      </td>
                      <td className="num" style={{ fontSize: 12 }}>
                        {Object.entries(it.metrics).map(([mKey, m]) => (
                          <div key={mKey}>
                            <strong>{mKey}</strong>: {m.value !== null ? m.value.toLocaleString() : '—'} {m.unit}
                            {m.lower !== undefined && m.lower !== null && m.upper !== undefined && m.upper !== null
                              ? ` [${m.lower.toLocaleString()}, ${m.upper.toLocaleString()}]`
                              : ''}
                          </div>
                        ))}
                      </td>
                      <td>
                        <div style={{ display: 'flex', gap: 4 }}>
                          <button type="button" className="btn btn-sm" disabled={idx === 0} onClick={() => onMove(it.id, -1)} aria-label="Move up">
                            <ArrowUp size={12} />
                          </button>
                          <button type="button" className="btn btn-sm" disabled={idx === domainItems.length - 1} onClick={() => onMove(it.id, 1)} aria-label="Move down">
                            <ArrowDown size={12} />
                          </button>
                          <button type="button" className="btn btn-sm" onClick={() => onRemove(it.id)} aria-label="Remove item">
                            <Trash2 size={12} />
                          </button>
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="card">
            <h3 className="card-title" style={{ marginBottom: 8 }}>Composition Comparison &amp; Delta vs. Case #1 (wt.%)</h3>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Element</th>
                    {domainItems.map((it, idx) => (
                      <th key={it.id} className="num">Case #{idx + 1}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {allElements.map((el) => {
                    const baseV = domainItems[0]?.composition[el] ?? 0
                    return (
                      <tr key={el}>
                        <td style={{ fontWeight: 600 }}>{el}</td>
                        {domainItems.map((it, idx) => {
                          const val = it.composition[el] ?? 0
                          const delta = val - baseV
                          return (
                            <td key={it.id} className="num">
                              {val.toFixed(3)}
                              {idx > 0 && Math.abs(delta) > 0.0005 && (
                                <span style={{ fontSize: 11, color: delta > 0 ? '#087F85' : '#B76E11', marginLeft: 4 }}>
                                  ({delta > 0 ? `+${delta.toFixed(3)}` : delta.toFixed(3)})
                                </span>
                              )}
                            </td>
                          )
                        })}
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
  )
}
