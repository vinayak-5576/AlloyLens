import { Activity, ArrowRight, BarChart3, Compass, Flame, FlaskConical, GitCompare, ShieldCheck, SlidersHorizontal } from 'lucide-react'
import { useEffect, useState } from 'react'
import { apiClient } from '../api/client'
import type { DatasetManifestRecord, HealthResponse } from '../types/api'

interface Phase2Summary {
  split_integrity: {
    train_rows: number
    train_groups: number
    calibration_rows_preserved_untouched: number
    test_rows: number
    test_groups: number
  }
  selected_models: Record<
    string,
    {
      selected_model_family: string
      selected_feature_set: string
      test_overall: { mae: number; rmse: number; r2: number; n_rows: number; n_groups: number }
    }
  >
}

interface Phase3Summary {
  calibration_summary: {
    calibration_rows: number
    calibration_groups: number
    selected_method: string
    targets: Record<string, { selected_half_width: number }>
  }
  frozen_test_conformal_evaluation: {
    targets: Record<string, { group_weighted: { row_coverage: number; group_mean_coverage: number } }>
  }
}

export type ActivePage =
  | 'overview'
  | 'property'
  | 'design'
  | 'process'
  | 'creep'
  | 'fatigue'
  | 'comparison'
  | 'evidence'

interface OverviewPageProps {
  health: HealthResponse | null
  onNavigate: (page: ActivePage) => void
  comparisonCount?: number
}

export function OverviewPage({ health, onNavigate, comparisonCount = 0 }: OverviewPageProps) {
  const [datasets, setDatasets] = useState<DatasetManifestRecord[]>([])
  const [p2, setP2] = useState<Phase2Summary | null>(null)
  const [p3, setP3] = useState<Phase3Summary | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    const ctrl = new AbortController()
    Promise.all([
      apiClient.getDatasets(ctrl.signal),
      apiClient.getEvidenceReport<Phase2Summary>('phase2', ctrl.signal),
      apiClient.getEvidenceReport<Phase3Summary>('phase3', ctrl.signal),
    ])
      .then(([dsRes, p2Res, p3Res]) => {
        setDatasets(dsRes.datasets.filter((d) => !d.quarantined && d.usable_rows))
        setP2(p2Res)
        setP3(p3Res)
      })
      .catch((err) => {
        if ((err as Error).name !== 'AbortError') {
          setError((err as Error).message)
        }
      })
    return () => ctrl.abort()
  }, [])

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      <div className="card">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: 12, flexWrap: 'wrap' }}>
          <div>
            <h2 style={{ margin: '0 0 4px 0', fontSize: 18 }}>Materials Property Prediction, Inverse Alloy Design &amp; Durability Workbench</h2>
            <p style={{ margin: 0, color: 'var(--ink-secondary)', maxWidth: 840 }}>
              Empirical materials research workbench backed by leakage-resistant grouped splits, split-conformal prediction intervals,
              domain applicability gating, coherent processing routes, and independent creep &amp; fatigue validation.
            </p>
          </div>
          <span className="status-pill status-supported">
            <ShieldCheck size={14} aria-hidden="true" />
            <span>{health?.status === 'ok' ? 'All Registries SHA-256 Verified' : 'Checking Registry'}</span>
          </span>
        </div>

        <div
          style={{
            marginTop: 14,
            padding: '10px 14px',
            background: 'var(--bg-subtle)',
            borderRadius: 8,
            display: 'flex',
            alignItems: 'center',
            gap: 10,
            flexWrap: 'wrap',
            fontSize: 12.5,
            fontWeight: 600,
          }}
        >
          <span>Chemistry + Processing</span>
          <ArrowRight size={14} color="#087F85" aria-hidden="true" />
          <span>Property Estimate + 90% PI + OOD Gate</span>
          <ArrowRight size={14} color="#087F85" aria-hidden="true" />
          <span>Inverse Design &amp; Route Exploration</span>
          <ArrowRight size={14} color="#087F85" aria-hidden="true" />
          <span>Domain-Separated Creep &amp; Fatigue Labs</span>
        </div>
      </div>

      {error && (
        <div className="alert alert-danger">
          <span>Failed to load backend summary evidence: {error}</span>
        </div>
      )}

      {/* Workbench Modules */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(250px, 1fr))', gap: 14 }}>
        <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <FlaskConical size={18} color="#087F85" aria-hidden="true" />
            <h3 className="card-title">Mechanical Property Lab</h3>
          </div>
          <p className="card-subtitle">
            Predict YS (MPa), UTS (MPa), and Ductility (%) with 90% conformal bounds, feature explanations, and nearest training references.
          </p>
          <div style={{ marginTop: 'auto' }}>
            <button type="button" className="btn btn-primary" onClick={() => onNavigate('property')}>
              Open Property Lab <ArrowRight size={14} />
            </button>
          </div>
        </div>

        <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <Compass size={18} color="#087F85" aria-hidden="true" />
            <h3 className="card-title">Inverse Alloy Design Studio</h3>
          </div>
          <p className="card-subtitle">
            Set mechanical targets and element locks to rank observed and perturbed steel candidates across interval-screened, nominal-only, and near-miss tiers.
          </p>
          <div style={{ marginTop: 'auto' }}>
            <button type="button" className="btn btn-primary" onClick={() => onNavigate('design')}>
              Open Design Studio <ArrowRight size={14} />
            </button>
          </div>
        </div>

        <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <SlidersHorizontal size={18} color="#087F85" aria-hidden="true" />
            <h3 className="card-title">Process Route Explorer</h3>
          </div>
          <p className="card-subtitle">
            Hold composition constant and evaluate 37 coherent observed processing routes with strength–ductility trade-offs and baseline deltas.
          </p>
          <div style={{ marginTop: 'auto' }}>
            <button type="button" className="btn btn-primary" onClick={() => onNavigate('process')}>
              Open Process Explorer <ArrowRight size={14} />
            </button>
          </div>
        </div>

        <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <Flame size={18} color="#087F85" aria-hidden="true" />
            <h3 className="card-title">Creep Life Lab</h3>
          </div>
          <p className="card-subtitle">
            Explore constant uniaxial stress and temperature rupture curves (`hours`, log10 scale) across supported 2.25Cr and 9–12Cr ferritic steels.
          </p>
          <div style={{ marginTop: 'auto' }}>
            <button type="button" className="btn btn-primary" onClick={() => onNavigate('creep')}>
              Open Creep Lab <ArrowRight size={14} />
            </button>
          </div>
        </div>

        <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <Activity size={18} color="#087F85" aria-hidden="true" />
            <h3 className="card-title">Fatigue Endurance Lab</h3>
          </div>
          <p className="card-subtitle">
            Evaluate 10^7-cycle rotating-bending strength (MPa) across guarded NIMS treatment recipes with optional verified inclusion descriptors.
          </p>
          <div style={{ marginTop: 'auto' }}>
            <button type="button" className="btn btn-primary" disabled={health !== null && !health.engines.fatigue.available} onClick={() => onNavigate('fatigue')}>
              Open Fatigue Lab <ArrowRight size={14} />
            </button>
          </div>
        </div>

        <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <BarChart3 size={18} color="#087F85" aria-hidden="true" />
            <h3 className="card-title">Evidence &amp; Alloy Comparison</h3>
          </div>
          <p className="card-subtitle">
            Inspect grouped validation benchmarks and dataset histograms, or compare {comparisonCount} saved cases in your local session tray.
          </p>
          <div style={{ marginTop: 'auto', display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            <button type="button" className="btn" onClick={() => onNavigate('evidence')}>
              Data &amp; Evidence
            </button>
            <button type="button" className="btn" onClick={() => onNavigate('comparison')}>
              <GitCompare size={14} /> Tray ({comparisonCount})
            </button>
          </div>
        </div>
      </div>

      {/* Live Validation Evidence & Audited Dataset Counts */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(380px, 1fr))', gap: 16 }}>
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">Held-Out Steel Validation Summary</h3>
              <p className="card-subtitle">
                Evaluated once on frozen held-out test groups ({p2 ? `${p2.split_integrity.test_rows} rows across ${p2.split_integrity.test_groups} connected groups` : 'loading...'})
              </p>
            </div>
          </div>
          {p2 && p3 ? (
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Target</th>
                    <th>Model</th>
                    <th className="num">Test MAE</th>
                    <th className="num">Test R²</th>
                    <th className="num">90% PI Half-Width</th>
                    <th className="num">Test Cov.</th>
                  </tr>
                </thead>
                <tbody>
                  {[
                    ['ys_mpa', 'Yield Strength (MPa)'],
                    ['uts_mpa', 'UTS (MPa)'],
                    ['ductility_pct', 'Ductility (%)'],
                  ].map(([k, label]) => {
                    const m = p2.selected_models[k]
                    const hw = p3.calibration_summary.targets[k]?.selected_half_width
                    const cov = p3.frozen_test_conformal_evaluation.targets[k]?.group_weighted?.row_coverage
                    return (
                      <tr key={k}>
                        <td style={{ fontWeight: 600 }}>{label}</td>
                        <td className="num">{m.selected_model_family}</td>
                        <td className="num">{m.test_overall.mae.toFixed(2)}</td>
                        <td className="num">{m.test_overall.r2.toFixed(3)}</td>
                        <td className="num">±{hw?.toFixed(2)}</td>
                        <td className="num">{cov ? `${(cov * 100).toFixed(1)}%` : '—'}</td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          ) : (
            <p style={{ color: 'var(--ink-muted)' }}>Loading held-out evaluation metrics...</p>
          )}
        </div>

        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">Audited Dataset Coverage</h3>
              <p className="card-subtitle">Raw vs. deduplicated usable rows (quarantined sources excluded)</p>
            </div>
          </div>
          {datasets.length > 0 ? (
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Dataset</th>
                    <th>Domain</th>
                    <th className="num">Raw</th>
                    <th className="num">Usable</th>
                    <th>Role</th>
                  </tr>
                </thead>
                <tbody>
                  {datasets.map((d) => (
                    <tr key={d.dataset_id}>
                      <td className="num" style={{ fontWeight: 600 }}>{d.dataset_id}</td>
                      <td>{d.alloy_family}</td>
                      <td className="num">{d.raw_rows}</td>
                      <td className="num">{d.usable_rows}</td>
                      <td style={{ fontSize: 11.5 }}>{d.dataset_id === 'birbilis_steel_2025' ? 'Primary Tensile + Design' : d.dataset_id === 'cambridge_creep_taka' ? 'Creep Engine' : d.dataset_id === 'nims_fatigue_data' ? 'Fatigue Engine' : 'Aux Comp Check'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p style={{ color: 'var(--ink-muted)' }}>Loading dataset inventory...</p>
          )}
        </div>
      </div>
    </div>
  )
}
