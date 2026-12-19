import { AlertTriangle, BarChart3, Database } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { apiClient } from '../api/client'
import { PlotlyChart } from '../components/PlotlyChart'
import type { DatasetManifestRecord, DatasetSummaryResponse } from '../types/api'

interface Phase2Report {
  split_integrity: { train_rows: number; train_groups: number; calibration_rows_preserved_untouched: number; test_rows: number; test_groups: number }
  cv_results_table: Array<{ target: string; feature_set: string; model_family: string; cv_mae_mean: number; cv_rmse_mean: number; cv_r2_mean: number }>
  selected_models: Record<
    string,
    {
      selected_feature_set: string
      selected_model_family: string
      test_overall: { mae: number; rmse: number; r2: number; n_rows: number; n_groups: number }
      test_by_chemistry_distance: Record<string, { n_rows: number; n_groups: number; mae: number; r2: number }>
    }
  >
}

interface Phase3Report {
  calibration_summary: { calibration_rows: number; calibration_groups: number; selected_method: string; targets: Record<string, { selected_half_width: number }> }
  frozen_test_conformal_evaluation: {
    targets: Record<
      string,
      {
        group_weighted: {
          half_width: number
          row_coverage: number
          group_mean_coverage: number
          slices: Record<string, { n_rows: number; n_groups: number; row_coverage: number }>
        }
      }
    >
  }
}

interface Phase4Report {
  retrospective_heldout_benchmark: {
    queries: Array<{
      query_id: string
      measured_true_hits_in_pool: number
      random_baseline: { precision_at_5: number }
      nominal_ranking: { candidate_count: number; precision_at_5: number | null }
      interval_screened_ranking: { candidate_count: number; precision_at_5: number | null; abstained: boolean }
    }>
  }
  generative_design_benchmarks: Array<{
    query_id: string
    benchmark_role: string
    guided_search: { nominal_feasible_count: number; interval_feasible_count: number }
    supported_random_baseline: { nominal_feasible_count: number; interval_feasible_count: number }
    hypercube_ood_demo: { nominal_feasible_count: number }
  }>
}

interface CreepReport {
  metadata: { model_id: string; calibration: { selected_half_width_log10: number; selected_multiplicative_factor: number } }
  cv_comparison: Array<{
    model_family: string
    cv_log10_mae_mean: number
    cv_log10_rmse_mean: number
    cv_log10_r2_mean: number
    oof_median_multiplicative_error_factor: number
    oof_pct_within_factor_3: number
  }>
  test_overall: { n_rows: number; n_groups: number; log10_mae: number; log10_rmse: number; log10_r2: number; median_multiplicative_error_factor: number; pct_within_factor_3: number }
  test_by_subfamily: Record<string, { n_rows: number; n_groups: number; log10_mae: number; log10_r2: number; median_multiplicative_error_factor: number }>
  test_conformal_coverage: Record<string, { multiplicative_factor: number; row_coverage: number; group_mean_coverage: number }>
}

interface FatigueReport {
  target_verified_definition: string
  models: Record<
    string,
    {
      model_id: string
      model_family: string
      calibration: { selected_half_width_mpa: number }
      test_metrics: { n_rows: number; n_groups: number; mae_mpa: number; rmse_mpa: number; r2: number; group_weighted_row_coverage: number }
    }
  >
}

export function EvidencePage() {
  const [tab, setTab] = useState<'datasets' | 'models'>('datasets')

  // Datasets tab state
  const [datasets, setDatasets] = useState<DatasetManifestRecord[]>([])
  const [redistributionPolicy, setRedistributionPolicy] = useState<string>('')
  const [selectedDataset, setSelectedDataset] = useState<string>('birbilis_steel_2025')
  const [splitFilter, setSplitFilter] = useState<string>('')
  const [dsSummary, setDsSummary] = useState<DatasetSummaryResponse | null>(null)
  const [dsError, setDsError] = useState<string | null>(null)

  // Model evidence tab state
  const [p2, setP2] = useState<Phase2Report | null>(null)
  const [p3, setP3] = useState<Phase3Report | null>(null)
  const [p4, setP4] = useState<Phase4Report | null>(null)
  const [creepRep, setCreepRep] = useState<CreepReport | null>(null)
  const [fatRep, setFatRep] = useState<FatigueReport | null>(null)
  const [evError, setEvError] = useState<string | null>(null)

  useEffect(() => {
    const ctrl = new AbortController()
    Promise.all([
      apiClient.getDatasets(ctrl.signal),
      apiClient.getEvidenceReport<Phase2Report>('phase2', ctrl.signal),
      apiClient.getEvidenceReport<Phase3Report>('phase3', ctrl.signal),
      apiClient.getEvidenceReport<Phase4Report>('phase4', ctrl.signal),
      apiClient.getEvidenceReport<CreepReport>('phase5_creep', ctrl.signal),
      apiClient.getEvidenceReport<FatigueReport>('phase5_fatigue', ctrl.signal),
    ])
      .then(([dsRes, p2R, p3R, p4R, cR, fR]) => {
        setDatasets(dsRes.datasets)
        setRedistributionPolicy(dsRes.redistribution_policy)
        setP2(p2R)
        setP3(p3R)
        setP4(p4R)
        setCreepRep(cR)
        setFatRep(fR)
      })
      .catch((err) => {
        if ((err as Error).name !== 'AbortError') setEvError((err as Error).message)
      })
    return () => ctrl.abort()
  }, [])

  useEffect(() => {
    const ctrl = new AbortController()
    setDsError(null)
    apiClient
      .getDatasetSummary(selectedDataset, { split: splitFilter || undefined, limit: 12 }, ctrl.signal)
      .then(setDsSummary)
      .catch((err) => {
        if ((err as Error).name !== 'AbortError') {
          setDsSummary(null)
          setDsError((err as Error).message)
        }
      })
    return () => ctrl.abort()
  }, [selectedDataset, splitFilter])

  const histogramTraces = useMemo(() => {
    if (!dsSummary) return []
    const entries = Object.entries(dsSummary.histograms)
    if (entries.length === 0) return []
    const [metric, bins] = entries[0]
    return [
      {
        type: 'bar',
        name: metric,
        x: bins.map((b) => `${b.bin_start.toFixed(1)}–${b.bin_end.toFixed(1)}`),
        y: bins.map((b) => b.count),
        marker: { color: '#087F85' },
      },
    ]
  }, [dsSummary])

  const ablationChartTraces = useMemo(() => {
    if (!p2) return []
    const rows = p2.cv_results_table.filter((r) => r.target === 'uts_mpa' && r.model_family !== 'dummy')
    const sets = ['E1', 'E2', 'E3']
    const families = ['ridge', 'random_forest', 'extra_trees', 'xgboost']
    return families.map((fam) => ({
      type: 'bar',
      name: fam,
      x: sets,
      y: sets.map((s) => rows.find((r) => r.feature_set === s && r.model_family === fam)?.cv_r2_mean ?? null),
    }))
  }, [p2])

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      <div className="card">
        <div className="tab-bar" style={{ marginBottom: 4 }}>
          <button type="button" className={`tab-btn ${tab === 'datasets' ? 'active' : ''}`} onClick={() => setTab('datasets')}>
            <Database size={14} style={{ verticalAlign: 'text-bottom', marginRight: 5 }} /> Dataset Explorer
          </button>
          <button type="button" className={`tab-btn ${tab === 'models' ? 'active' : ''}`} onClick={() => setTab('models')}>
            <BarChart3 size={14} style={{ verticalAlign: 'text-bottom', marginRight: 5 }} /> Model Evidence &amp; Benchmarks
          </button>
        </div>
        <p className="card-subtitle" style={{ marginTop: 6 }}>
          {tab === 'datasets'
            ? redistributionPolicy || 'Aggregates, provenance, missingness, and bounded local references.'
            : 'All metrics, ablations, conformal coverages, and design benchmarks come directly from frozen evaluation reports.'}
        </p>
      </div>

      {evError && (
        <div className="alert alert-danger">
          <AlertTriangle size={16} />
          <span>{evError}</span>
        </div>
      )}

      {tab === 'datasets' && (
        <>
          <div className="card">
            <h2 className="card-title" style={{ marginBottom: 8 }}>Dataset Audit Inventory (Raw vs. Usable)</h2>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Dataset ID</th>
                    <th>Domain</th>
                    <th className="num">Raw</th>
                    <th className="num">Usable</th>
                    <th>License / Status</th>
                  </tr>
                </thead>
                <tbody>
                  {datasets.map((d) => (
                    <tr
                      key={d.dataset_id}
                      className={selectedDataset === d.dataset_id ? 'selected-row' : undefined}
                      style={{ cursor: 'pointer' }}
                      onClick={() => setSelectedDataset(d.dataset_id)}
                    >
                      <td className="num" style={{ fontWeight: 600 }}>{d.dataset_id}</td>
                      <td>{d.alloy_family}</td>
                      <td className="num">{d.raw_rows}</td>
                      <td className="num">{d.usable_rows ?? 0}</td>
                      <td>
                        {d.quarantined ? (
                          <span className="status-pill status-unsupported">Quarantined (Blocked)</span>
                        ) : (
                          <span style={{ fontSize: 11.5 }}>{d.license_reuse_status}</span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="card">
            <div className="card-header">
              <div>
                <h3 className="card-title">Aggregate Summary — {selectedDataset}</h3>
                <p className="card-subtitle">Filter split and inspect distributions + bounded reference rows</p>
              </div>
              <div style={{ display: 'flex', gap: 8 }}>
                <select aria-label="Dataset" className="select" style={{ width: 'auto' }} value={selectedDataset} onChange={(e) => setSelectedDataset(e.target.value)}>
                  {datasets.map((d) => (
                    <option key={d.dataset_id} value={d.dataset_id}>{d.dataset_id}</option>
                  ))}
                </select>
                <select aria-label="Split filter" className="select" style={{ width: 'auto' }} value={splitFilter} onChange={(e) => setSplitFilter(e.target.value)}>
                  <option value="">All splits</option>
                  <option value="train">train</option>
                  <option value="calibration">calibration</option>
                  <option value="test">test</option>
                </select>
              </div>
            </div>

            {dsError && (
              <div className="alert alert-danger">
                <AlertTriangle size={16} />
                <span>{dsError}</span>
              </div>
            )}

            {dsSummary && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
                <div className="num" style={{ fontSize: 12.5 }}>
                  Clean total: <strong>{dsSummary.total_clean_rows}</strong> | Filtered rows: <strong>{dsSummary.filtered_rows}</strong>
                  {dsSummary.group_count !== null && <> | Connected chemistry groups: <strong>{dsSummary.group_count}</strong></>}
                </div>

                {histogramTraces.length > 0 && (
                  <PlotlyChart
                    height={260}
                    data={histogramTraces}
                    layout={{
                      xaxis: { title: `${Object.keys(dsSummary.histograms)[0]} bins` },
                      yaxis: { title: 'Record count' },
                      margin: { t: 20, r: 16, b: 68, l: 55 },
                    }}
                  />
                )}

                {dsSummary.reference_sample.length > 0 && (
                  <div className="table-wrap">
                    <table className="data-table">
                      <thead>
                        <tr>
                          {Object.keys(dsSummary.reference_sample[0]).map((col) => (
                            <th key={col}>{col}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {dsSummary.reference_sample.map((row, idx) => (
                          <tr key={idx}>
                            {Object.values(row).map((v, cIdx) => (
                              <td key={cIdx} className="num">{v === null || v === undefined ? '—' : String(v)}</td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            )}
          </div>
        </>
      )}

      {tab === 'models' && (
        <>
          {p2 && p3 && (
            <div className="card">
              <h2 className="card-title">Primary Steel Models — Grouped Ablation (E1 → E2 → E3), OOD Error &amp; Calibration</h2>
              <p className="card-subtitle">
                Train {p2.split_integrity.train_rows} rows ({p2.split_integrity.train_groups} groups) | Calibration {p3.calibration_summary.calibration_rows} rows ({p3.calibration_summary.calibration_groups} groups) | Test {p2.split_integrity.test_rows} rows ({p2.split_integrity.test_groups} groups)
              </p>

              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(360px, 1fr))', gap: 14, marginTop: 10 }}>
                <div>
                  <h3 className="card-title" style={{ fontSize: 13 }}>UTS Grouped 5-Fold CV R² Across E1 / E2 / E3</h3>
                  <PlotlyChart
                    height={270}
                    data={ablationChartTraces}
                    layout={{ barmode: 'group', yaxis: { title: 'CV Mean R²', range: [0, 1] }, margin: { t: 28, r: 22, b: 74, l: 62 }, legend: { orientation: 'h', y: -0.32 } }}
                  />
                </div>
                <div className="table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Target</th>
                        <th className="num">Overall Test R²</th>
                        <th className="num">Near (≤0.05) MAE</th>
                        <th className="num">Distant (&gt;0.25) MAE</th>
                        <th className="num">90% PI Width &amp; Cov.</th>
                      </tr>
                    </thead>
                    <tbody>
                      {['ys_mpa', 'uts_mpa', 'ductility_pct'].map((t) => {
                        const m = p2.selected_models[t]
                        const c = p3.frozen_test_conformal_evaluation.targets[t]?.group_weighted
                        return (
                          <tr key={t}>
                            <td style={{ fontWeight: 600 }}>{t}</td>
                            <td className="num">{m.test_overall.r2.toFixed(3)}</td>
                            <td className="num">{m.test_by_chemistry_distance['near_le_0.05']?.mae.toFixed(2)}</td>
                            <td className="num">{m.test_by_chemistry_distance['distant_gt_0.25']?.mae.toFixed(2)}</td>
                            <td className="num">±{c?.half_width.toFixed(1)} ({((c?.row_coverage ?? 0) * 100).toFixed(1)}%)</td>
                          </tr>
                        )
                      })}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          )}

          {p4 && (
            <div className="card">
              <h2 className="card-title">Inverse Alloy Design Benchmark vs. Observed-Seed Random</h2>
              <p className="card-subtitle">Benchmark query Q0 (Moderate Exploratory) is post-hoc exploratory; query Q5 (Extreme Feasibility Test) is infeasible within the evaluated search space (not universally impossible).</p>
              <div className="table-wrap" style={{ marginTop: 8 }}>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Query (Train-Derived)</th>
                      <th className="num">Held-Out Hits / 274</th>
                      <th className="num">Random P@5 vs Guided P@5</th>
                      <th className="num">Gen. Guided (Nom / Int)</th>
                      <th className="num">Sup. Random (Nom / Int)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {p4.retrospective_heldout_benchmark.queries.map((q) => {
                      const gen = p4.generative_design_benchmarks.find((g) => g.query_id === q.query_id)
                      return (
                        <tr key={q.query_id}>
                          <td className="num" style={{ fontSize: 12 }}>{q.query_id}</td>
                          <td className="num">{q.measured_true_hits_in_pool}</td>
                          <td className="num">{q.random_baseline.precision_at_5.toFixed(2)} vs {q.nominal_ranking.precision_at_5 !== null ? q.nominal_ranking.precision_at_5.toFixed(2) : 'abstained'}</td>
                          <td className="num">{gen ? `${gen.guided_search.nominal_feasible_count} / ${gen.guided_search.interval_feasible_count}` : '—'}</td>
                          <td className="num">{gen ? `${gen.supported_random_baseline.nominal_feasible_count} / ${gen.supported_random_baseline.interval_feasible_count}` : '—'}</td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {creepRep && fatRep && (
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(380px, 1fr))', gap: 14 }}>
              <div className="card">
                <h3 className="card-title">Creep Rupture Life Benchmark (Test R² = {creepRep.test_overall.log10_r2.toFixed(3)}, {creepRep.test_overall.pct_within_factor_3}% within 3×)</h3>
                <div className="table-wrap" style={{ marginTop: 8 }}>
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Model Family</th>
                        <th className="num">CV log10 RMSE</th>
                        <th className="num">CV R²</th>
                        <th className="num">OOF MedMult</th>
                      </tr>
                    </thead>
                    <tbody>
                      {creepRep.cv_comparison.map((row) => (
                        <tr key={row.model_family}>
                          <td className="num">{row.model_family}</td>
                          <td className="num">{row.cv_log10_rmse_mean.toFixed(4)}</td>
                          <td className="num">{row.cv_log10_r2_mean.toFixed(3)}</td>
                          <td className="num">{row.oof_median_multiplicative_error_factor.toFixed(2)}×</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <img
                  src="/api/v1/evidence/figures/phase5_creep_evaluation.png"
                  alt="Creep Rupture Actual vs Predicted Evaluation Plot"
                  style={{ width: '100%', marginTop: 10, borderRadius: 6, border: '1px solid var(--border-hairline)' }}
                />
              </div>

              <div className="card">
                <h3 className="card-title">Fatigue Strength (10^7 Cycles, MPa) — F1 vs F2</h3>
                <div className="table-wrap" style={{ marginTop: 8 }}>
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Model Set</th>
                        <th className="num">Test MAE (MPa)</th>
                        <th className="num">Test R²</th>
                        <th className="num">90% PI (±MPa, Cov.)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(fatRep.models).map(([k, m]) => (
                        <tr key={k}>
                          <td className="num">{k}</td>
                          <td className="num">{m.test_metrics.mae_mpa.toFixed(2)}</td>
                          <td className="num">{m.test_metrics.r2.toFixed(4)}</td>
                          <td className="num">±{m.calibration.selected_half_width_mpa.toFixed(1)} ({(m.test_metrics.group_weighted_row_coverage * 100).toFixed(1)}%)</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <img
                  src="/api/v1/evidence/figures/phase5_fatigue_evaluation.png"
                  alt="Fatigue Endurance Actual vs Predicted Evaluation Plot"
                  style={{ width: '100%', marginTop: 10, borderRadius: 6, border: '1px solid var(--border-hairline)' }}
                />
              </div>
            </div>
          )}
        </>
      )}
    </div>
  )
}
