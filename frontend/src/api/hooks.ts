import { useQuery } from '@tanstack/react-query'

import { apiGet } from './client'
import type {
  CampaignDetail,
  DemoAggregate,
  DemoManifest,
  DemoRun,
  CampaignList,
  CampaignQuery,
  CampaignVisibility,
  Health,
  Methodology,
  Phase4Results,
  Summary,
  VisibilityDistribution,
} from './types'

export function useHealth() {
  return useQuery({
    queryKey: ['health'],
    queryFn: () => apiGet<Health>('/api/health'),
    refetchInterval: 30_000,
    retry: false,
  })
}

export function useSummary() {
  return useQuery({
    queryKey: ['summary'],
    queryFn: () => apiGet<Summary>('/api/summary'),
  })
}

export function useCampaigns(query: CampaignQuery) {
  return useQuery({
    queryKey: ['campaigns', query],
    queryFn: () => apiGet<CampaignList>('/api/campaigns', { ...query }),
    placeholderData: (previous) => previous,
  })
}

export function useCampaign(campaignId: number | undefined) {
  return useQuery({
    queryKey: ['campaign', campaignId],
    queryFn: () => apiGet<CampaignDetail>(`/api/campaigns/${campaignId}`),
    enabled: campaignId !== undefined && Number.isFinite(campaignId),
  })
}

/** Per-account institutions for one campaign under one (seed, target). */
export function useCampaignVisibility(
  campaignId: number | undefined,
  seed: number,
  target: number | null,
) {
  return useQuery({
    queryKey: ['campaign-visibility', campaignId, seed, target],
    queryFn: () =>
      apiGet<CampaignVisibility>(`/api/campaigns/${campaignId}/visibility`, {
        seed,
        target,
      }),
    // target === null means "show the natural bank split", which needs no request
    enabled:
      campaignId !== undefined && Number.isFinite(campaignId) && target !== null,
  })
}

export function useVisibilityDistribution(seed: number) {
  return useQuery({
    queryKey: ['visibility-distribution', seed],
    queryFn: () =>
      apiGet<VisibilityDistribution>('/api/visibility/distribution', { seed }),
  })
}

export function useMethodology() {
  return useQuery({
    queryKey: ['methodology'],
    queryFn: () => apiGet<Methodology>('/api/methodology'),
    staleTime: Infinity,
  })
}

/**
 * Stage 4's figures, pooled once into a committed payload. 404s only when
 * `backend/scripts/results_page.py` has never been run, in which case the
 * page shows a labelled empty state rather than placeholder numbers.
 *
 * `staleTime: Infinity` because the payload is a committed file: it cannot
 * change while the server is up, since the server reads it at startup.
 */
export function usePhase4Results() {
  return useQuery({
    queryKey: ['results', 'phase4'],
    queryFn: () => apiGet<Phase4Results>('/api/results/phase4'),
    staleTime: Infinity,
    retry: false,
  })
}

/**
 * The per-run result tables specified for a Phase 5 that was folded into
 * Phase 4 as executed. Still 404s; kept so the endpoint has a caller and its
 * message is exercised.
 */
export function useResultsSummary() {
  return useQuery({
    queryKey: ['results-summary'],
    queryFn: () => apiGet<{ items: unknown[]; total: number }>('/api/results/summary'),
    retry: false,
  })
}

// --- the live demo panel ---------------------------------------------------

export function useDemoManifest() {
  return useQuery({
    queryKey: ['demo', 'manifest'],
    queryFn: () => apiGet<DemoManifest>('/api/demo/manifest'),
    retry: false,
  })
}

/**
 * One live run. Keyed by every input, so flipping the toggle issues a new
 * request and the backend recomputes - the panel never shows a stale answer
 * for a setting the viewer did not ask for.
 */
export function useDemoRun(params: {
  detection_time: string
  institution: number
  mode: string
  operating_point: string
  enabled: boolean
}) {
  const { enabled, ...query } = params
  return useQuery({
    queryKey: ['demo', 'run', query],
    queryFn: () => apiGet<DemoRun>('/api/demo/run', { ...query }),
    enabled,
    retry: false,
  })
}

export function useDemoAggregate() {
  return useQuery({
    queryKey: ['demo', 'aggregate'],
    queryFn: () => apiGet<DemoAggregate>('/api/demo/aggregate'),
    retry: false,
  })
}
