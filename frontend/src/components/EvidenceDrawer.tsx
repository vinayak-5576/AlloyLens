import { BookOpen, X } from 'lucide-react'
import type { EvidenceDrawerPayload } from '../types/api'
import { ApplicabilityBadge } from './StatusBadges'

interface EvidenceDrawerProps {
  open: boolean
  onClose: () => void
  evidence: EvidenceDrawerPayload | null
}

export function EvidenceDrawer({ open, onClose, evidence }: EvidenceDrawerProps) {
  if (!open) return null

  return (
    <div className="drawer-backdrop" role="dialog" aria-modal="true" aria-label="Scientific Evidence Drawer" onClick={onClose}>
      <aside className="drawer-panel" onClick={(e) => e.stopPropagation()}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <BookOpen size={18} color="#087F85" aria-hidden="true" />
            <h2 style={{ margin: 0, fontSize: 16 }}>Evidence & Applicability</h2>
          </div>
          <button type="button" className="btn btn-sm" onClick={onClose} aria-label="Close evidence drawer">
            <X size={15} />
          </button>
        </div>

        {!evidence ? (
          <p style={{ color: 'var(--ink-secondary)' }}>
            Run an evaluation or select a candidate/route to inspect support thresholds, nearest experimental cases, and model assumptions.
          </p>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
            <div>
              <div style={{ fontWeight: 700, fontSize: 14, marginBottom: 6 }}>{evidence.title}</div>
              <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
                <ApplicabilityBadge status={evidence.status} />
                <span className="status-pill status-neutral">{evidence.provenanceLabel}</span>
                <span className="status-pill status-neutral num">{evidence.modelVersion}</span>
              </div>
            </div>

            <div className="card" style={{ padding: 12 }}>
              <div className="card-title" style={{ marginBottom: 6 }}>Domain Support & Reasons</div>
              {evidence.overallDistanceWtPct !== undefined && evidence.overallDistanceWtPct !== null && (
                <div style={{ fontSize: 12, marginBottom: 6 }} className="num">
                  Chemistry L_inf: <strong>{evidence.overallDistanceWtPct.toFixed(4)} wt.%</strong>
                  {evidence.clusterDistanceWtPct !== undefined && evidence.clusterDistanceWtPct !== null && (
                    <> | Same-Cluster L_inf: <strong>{evidence.clusterDistanceWtPct.toFixed(4)} wt.%</strong></>
                  )}
                </div>
              )}
              <ul style={{ margin: 0, paddingLeft: 18, fontSize: 12.5, color: 'var(--ink-secondary)' }}>
                {evidence.reasons.map((r, i) => (
                  <li key={i} style={{ marginBottom: 3 }}>{r}</li>
                ))}
              </ul>
            </div>

            {evidence.physicalWarnings && evidence.physicalWarnings.length > 0 && (
              <div className="alert alert-danger">
                <div>
                  <strong>Physical Consistency Alert:</strong>
                  <ul style={{ margin: '4px 0 0', paddingLeft: 16 }}>
                    {evidence.physicalWarnings.map((w, i) => <li key={i}>{w}</li>)}
                  </ul>
                </div>
              </div>
            )}

            {evidence.nearestReferences && evidence.nearestReferences.length > 0 && (
              <div>
                <div className="card-title" style={{ marginBottom: 6 }}>Nearest Experimental Training References</div>
                <div className="table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>ID / Grade</th>
                        <th className="num">L_inf</th>
                        <th className="num">Measured YS/UTS/Duc</th>
                      </tr>
                    </thead>
                    <tbody>
                      {evidence.nearestReferences.map((ref, idx) => (
                        <tr key={`${ref.record_id}-${idx}`}>
                          <td>
                            <div className="num" style={{ fontWeight: 600 }}>{ref.record_id}</div>
                            <div style={{ fontSize: 11, color: 'var(--ink-muted)' }}>{ref.grade_name_raw ?? `Cluster ${ref.cluster_id}`}</div>
                          </td>
                          <td className="num">{ref.linf_wt_pct.toFixed(3)} wt.%</td>
                          <td className="num">
                            {ref.measured_ys_mpa} / {ref.measured_uts_mpa} MPa | {ref.measured_ductility_pct}%
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}

            {evidence.intervalPolicy && (
              <div className="card" style={{ padding: 12 }}>
                <div className="card-title" style={{ marginBottom: 4 }}>Uncertainty Policy</div>
                <p style={{ margin: 0, fontSize: 12, color: 'var(--ink-secondary)' }}>{evidence.intervalPolicy}</p>
              </div>
            )}

            {evidence.limitations && evidence.limitations.length > 0 && (
              <div className="card" style={{ padding: 12 }}>
                <div className="card-title" style={{ marginBottom: 4 }}>Known Limitations</div>
                <ul style={{ margin: 0, paddingLeft: 18, fontSize: 12, color: 'var(--ink-secondary)' }}>
                  {evidence.limitations.map((lim, i) => <li key={i}>{lim}</li>)}
                </ul>
              </div>
            )}

            <div className="alert alert-warning">
              <span>{evidence.disclaimer}</span>
            </div>
          </div>
        )}
      </aside>
    </div>
  )
}
