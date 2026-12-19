import { AlertTriangle, CheckCircle2, ShieldAlert } from 'lucide-react'
import type { ApplicabilityStatus } from '../types/api'

export function ApplicabilityBadge({ status }: { status: ApplicabilityStatus }) {
  if (status === 'supported') {
    return (
      <span className="status-pill status-supported" data-testid="applicability-badge">
        <CheckCircle2 size={14} aria-hidden="true" />
        <span>Supported</span>
      </span>
    )
  }
  if (status === 'low_support') {
    return (
      <span className="status-pill status-low_support" data-testid="applicability-badge">
        <AlertTriangle size={14} aria-hidden="true" />
        <span>Low support (exploratory)</span>
      </span>
    )
  }
  return (
    <span className="status-pill status-unsupported" data-testid="applicability-badge">
      <ShieldAlert size={14} aria-hidden="true" />
      <span>Unsupported / Blocked</span>
    </span>
  )
}

export function ProvenanceBadge({
  source,
}: {
  source: 'observed_training_seed' | 'local_perturbation' | 'observed_training_reference' | 'model_estimate'
}) {
  if (source === 'observed_training_seed' || source === 'observed_training_reference') {
    return <span className="status-pill status-supported">Observed Training Seed</span>
  }
  if (source === 'local_perturbation') {
    return <span className="status-pill status-low_support">Hypothetical (Perturbed)</span>
  }
  return <span className="status-pill status-neutral">Model Estimate</span>
}
