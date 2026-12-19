import type {
  CreepExploreResponse,
  CreepPredictPayload,
  CreepPredictResponse,
  CreepPreset,
  CreepSchema,
  DatasetManifestRecord,
  DatasetSummaryResponse,
  FatigueCompareResponse,
  FatiguePredictPayload,
  FatiguePredictResponse,
  FatiguePreset,
  FatigueSchema,
  HealthResponse,
  SteelDesignResponse,
  SteelPredictPayload,
  SteelPredictResponse,
  SteelPreset,
  SteelProcessExploreResponse,
  SteelRoute,
  SteelSchema,
} from '../types/api'

const API_BASE = '/api/v1'

export class ApiError extends Error {
  status: number
  constructor(message: string, status: number) {
    super(message)
    this.status = status
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      'Content-Type': 'application/json',
      ...(init?.headers ?? {}),
    },
  })
  const text = await resp.text()
  let parsed: unknown = null
  try {
    parsed = text ? JSON.parse(text) : null
  } catch {
    parsed = null
  }

  if (!resp.ok) {
    const obj = (parsed && typeof parsed === 'object' ? parsed : {}) as Record<string, unknown>
    let detailMsg = `Request failed (${resp.status})`
    if (typeof obj.detail === 'string') {
      detailMsg = obj.detail
    } else if (Array.isArray(obj.detail)) {
      detailMsg = obj.detail
        .map((d: Record<string, unknown>) => String(d.msg ?? JSON.stringify(d)))
        .join('; ')
    }
    throw new ApiError(detailMsg, resp.status)
  }
  return parsed as T
}

export const apiClient = {
  getHealth(signal?: AbortSignal): Promise<HealthResponse> {
    return requestJson<HealthResponse>('/health', { signal })
  },

  getSteelSchema(signal?: AbortSignal): Promise<SteelSchema> {
    return requestJson<SteelSchema>('/schema/steel', { signal })
  },

  getSteelPresets(signal?: AbortSignal): Promise<{ engine: string; presets: SteelPreset[] }> {
    return requestJson('/presets/steel', { signal })
  },

  getSteelRoutes(signal?: AbortSignal): Promise<{ count: number; blocked_clusters: number[]; routes: SteelRoute[] }> {
    return requestJson('/steel/routes', { signal })
  },

  predictSteel(payload: SteelPredictPayload, signal?: AbortSignal): Promise<SteelPredictResponse> {
    return requestJson<SteelPredictResponse>('/steel/predict', {
      method: 'POST',
      body: JSON.stringify(payload),
      signal,
    })
  },

  designSteel(request: Record<string, unknown>, signal?: AbortSignal): Promise<SteelDesignResponse> {
    return requestJson<SteelDesignResponse>('/steel/design', {
      method: 'POST',
      body: JSON.stringify(request),
      signal,
    })
  },

  exploreProcess(
    composition_wt_pct: Record<string, number>,
    include_low_support = true,
    signal?: AbortSignal
  ): Promise<SteelProcessExploreResponse> {
    return requestJson<SteelProcessExploreResponse>('/steel/process-explore', {
      method: 'POST',
      body: JSON.stringify({ composition_wt_pct, include_low_support }),
      signal,
    })
  },

  getDatasets(signal?: AbortSignal): Promise<{ datasets: DatasetManifestRecord[]; redistribution_policy: string }> {
    return requestJson('/datasets', { signal })
  },

  getDatasetSummary(
    datasetId: string,
    params: { split?: string; subfamily?: string; cluster_id?: number; limit?: number } = {},
    signal?: AbortSignal
  ): Promise<DatasetSummaryResponse> {
    const qs = new URLSearchParams()
    if (params.split) qs.set('split', params.split)
    if (params.subfamily) qs.set('subfamily', params.subfamily)
    if (params.cluster_id !== undefined) qs.set('cluster_id', String(params.cluster_id))
    if (params.limit !== undefined) qs.set('limit', String(params.limit))
    const q = qs.toString() ? `?${qs.toString()}` : ''
    return requestJson<DatasetSummaryResponse>(`/datasets/${datasetId}/summary${q}`, { signal })
  },

  getEvidenceReport<T = Record<string, unknown>>(report: string, signal?: AbortSignal): Promise<T> {
    return requestJson<T>(`/evidence/${report}`, { signal })
  },

  getCreepSchema(signal?: AbortSignal): Promise<CreepSchema> {
    return requestJson<CreepSchema>('/schema/creep', { signal })
  },

  getCreepPresets(signal?: AbortSignal): Promise<{ engine: string; presets: CreepPreset[] }> {
    return requestJson('/presets/creep', { signal })
  },

  predictCreep(payload: CreepPredictPayload, signal?: AbortSignal): Promise<CreepPredictResponse> {
    return requestJson<CreepPredictResponse>('/creep/predict', {
      method: 'POST',
      body: JSON.stringify(payload),
      signal,
    })
  },

  exploreCreep(
    base_state: CreepPredictPayload,
    opts: { stress_grid_mpa?: number[]; temp_grid_k?: number[]; temp_grid_c?: number[] } = {},
    signal?: AbortSignal
  ): Promise<CreepExploreResponse> {
    return requestJson<CreepExploreResponse>('/creep/explore', {
      method: 'POST',
      body: JSON.stringify({ base_state, ...opts }),
      signal,
    })
  },

  getFatigueSchema(signal?: AbortSignal): Promise<FatigueSchema> {
    return requestJson<FatigueSchema>('/schema/fatigue', { signal })
  },

  getFatiguePresets(signal?: AbortSignal): Promise<{ engine: string; presets: FatiguePreset[] }> {
    return requestJson('/presets/fatigue', { signal })
  },

  predictFatigue(payload: FatiguePredictPayload, signal?: AbortSignal): Promise<FatiguePredictResponse> {
    return requestJson<FatiguePredictResponse>('/fatigue/predict', {
      method: 'POST',
      body: JSON.stringify(payload),
      signal,
    })
  },

  compareFatigue(
    request: {
      composition_wt_pct: Record<string, number>
      RedRatio?: number
      recipe_ids?: string[]
      dA?: number | null
      dB?: number | null
      dC?: number | null
      feature_set?: 'F1_process_design' | 'F2_enhanced_inclusions'
    },
    signal?: AbortSignal
  ): Promise<FatigueCompareResponse> {
    return requestJson<FatigueCompareResponse>('/fatigue/compare', {
      method: 'POST',
      body: JSON.stringify(request),
      signal,
    })
  },

  async exportSession(format: 'json' | 'csv' | 'html', title: string, items: Record<string, unknown>[]): Promise<void> {
    const resp = await fetch(`${API_BASE}/export`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ format, report_title: title, items }),
    })
    if (!resp.ok) {
      throw new ApiError(`Export failed (${resp.status})`, resp.status)
    }
    const blob = await resp.blob()
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `alloylens_export.${format}`
    a.click()
    URL.revokeObjectURL(url)
  },
}
