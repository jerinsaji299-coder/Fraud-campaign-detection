/**
 * The rebuilt Results page, 2026-12-10.
 *
 * The placeholder it replaced had one failure mode: promising figures that
 * did not exist. The rebuilt page has the opposite one, and these tests are
 * aimed at it - a page that shows a number no artifact supports, or that
 * states a finding as a hypothesis, or that renders a trend the resolution
 * cannot carry.
 *
 * So what is pinned here is not "the page renders". It is:
 *
 *  1. every number on screen comes from the payload - a page rendered
 *     against a payload with DIFFERENT figures must show those instead, so a
 *     hard-coded figure in the component cannot pass;
 *  2. the three corrections that were the point of the rebuild: no "Phase 5",
 *     no "main contribution" decomposition, and the control group reporting
 *     its finding rather than posing it;
 *  3. the evidence arms are named as not run, not listed as coming;
 *  4. lead time says what IS known as well as what is missing;
 *  5. an unbuilt payload is a labelled empty state with no figures at all.
 */

import { render, screen, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { MemoryRouter } from 'react-router-dom'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { ThemeProvider } from '../lib/ThemeProvider'
import { ResultsPage } from './ResultsPage'
import type { Phase4Results } from '../api/types'

/** The committed payload's real figures, as /api/results/phase4 serves them. */
const PAYLOAD: Phase4Results = {
  artifact: 'phase4_results_page',
  derived: true,
  built: '2026-12-10',
  seed: null,
  seed_note: 'no stochastic step: every figure is a mean or a count over rows',
  inputs: ['docs/reference/phase4_compare.csv'],
  scope: {
    lookback_h: 48,
    model_seed: 0,
    visibility_targets: [1.0, 0.75, 0.5, 0.25],
    assignment_seeds: [0, 1, 2],
    cells: 12,
    eval_split: 'test',
    test_subset: 'all',
    operating_points: ['total_10', 'f1'],
    primary_operating_point: 'total_10',
    floor_campaigns: 2,
    note: 'the visibility axis is the TARGET, not an achieved-visibility bin',
  },
  ladder: [
    {
      arm: 'isolated',
      reading: 'per_institution',
      label: 'One institution, alone',
      note: 'the level of a per-institution mean is not interpretable on its own',
      total_10: 0.172034,
      f1: 0.322115,
      cells: 12,
      alerts_per_day_low: null,
      alerts_per_day_high: null,
      source: 'docs/reference/phase4_isolated_pooled.csv',
      how: 'mean_over_all_institutions',
    },
    {
      arm: 'isolated',
      reading: 'union',
      label: 'The eight, separately (union)',
      note: 'a supervisory reading. No bank can compute it',
      total_10: 0.411667,
      f1: 0.63,
      cells: 12,
      alerts_per_day_low: 38.95,
      alerts_per_day_high: 2119.16,
      source: 'docs/reference/phase4_isolated_union.csv',
      how: 'mean over twelve cells',
    },
    {
      arm: 'fedavg',
      reading: 'union',
      label: 'The eight, score-averaged (union)',
      note: 'nothing is retrained',
      total_10: 0.37,
      f1: 0.675,
      cells: 12,
      alerts_per_day_low: 28.84,
      alerts_per_day_high: 334.95,
      source: 'docs/reference/phase4_fedavg_union.csv',
      how: 'mean over twelve cells',
    },
    {
      arm: 'centralized',
      reading: 'pooled_ledger',
      label: 'Centralized (pooled ledger)',
      note: 'its spread across them is zero BY CONSTRUCTION and is never dispersion',
      total_10: 0.72,
      f1: 0.78,
      cells: 12,
      alerts_per_day_low: 10.53,
      alerts_per_day_high: 10.53,
      source: 'docs/reference/phase4_centralized_summary.csv',
      how: 'mean over twelve cells',
    },
  ],
  fedavg_null: [
    {
      unit: 'per_institution',
      operating_point: 'total_10',
      mean_difference: -0.014529,
      cells: 12,
      n_positive: 4,
      n_zero: 0,
      n_negative: 8,
      cells_above_floor: 0,
      cells_above_floor_negative: 0,
      resolution_floor: 0.04,
      source: 'docs/reference/phase4_compare.csv',
      how: 'mean of twelve paired differences',
    },
    {
      unit: 'union',
      operating_point: 'total_10',
      mean_difference: -0.041667,
      cells: 12,
      n_positive: 3,
      n_zero: 2,
      n_negative: 7,
      cells_above_floor: 6,
      cells_above_floor_negative: 4,
      resolution_floor: 0.04,
      source: 'docs/reference/phase4_compare.csv',
      how: 'mean of twelve paired differences',
    },
  ],
  thresholds: {
    isolated: {
      defined: 94,
      below_0_4: 3,
      min_tau: 0.05,
      source: 'docs/reference/phase4_isolated_taus.csv',
    },
    fedavg: {
      defined: 94,
      below_0_4: 0,
      min_tau: 0.4,
      source: 'docs/reference/phase4_fedavg_taus.csv',
    },
    how: 'selected tau at the f1 point',
  },
  headline: [
    {
      contrast: 'centralized - isolated',
      operating_point: 'total_10',
      mean_difference: 0.308333,
      cells: 12,
      n_positive: 12,
      n_zero: 0,
      cells_above_floor: 12,
      range_low: 0.22,
      range_high: 0.42,
      resolution_floor: 0.04,
      pre_registered_low: 0.22,
      pre_registered_high: 0.42,
      source: 'docs/reference/phase4_compare.csv',
      how: 'mean of twelve paired differences',
    },
    {
      contrast: 'centralized - fedavg',
      operating_point: 'total_10',
      mean_difference: 0.35,
      cells: 12,
      n_positive: 12,
      n_zero: 0,
      cells_above_floor: 12,
      range_low: 0.26,
      range_high: 0.44,
      resolution_floor: 0.04,
      pre_registered_low: 0.22,
      pre_registered_high: 0.42,
      source: 'docs/reference/phase4_compare.csv',
      how: 'mean of twelve paired differences',
    },
    {
      contrast: 'centralized - isolated',
      operating_point: 'f1',
      mean_difference: 0.15,
      cells: 12,
      n_positive: 11,
      n_zero: 1,
      cells_above_floor: 11,
      range_low: 0,
      range_high: 0.28,
      resolution_floor: 0.04,
      pre_registered_low: null,
      pre_registered_high: null,
      source: 'docs/reference/phase4_compare.csv',
      how: 'mean of twelve paired differences',
    },
    {
      contrast: 'centralized - fedavg',
      operating_point: 'f1',
      mean_difference: 0.105,
      cells: 12,
      n_positive: 10,
      n_zero: 2,
      cells_above_floor: 8,
      range_low: 0,
      range_high: 0.32,
      resolution_floor: 0.04,
      pre_registered_low: null,
      pre_registered_high: null,
      source: 'docs/reference/phase4_compare.csv',
      how: 'mean of twelve paired differences',
    },
  ],
  headline_by_target: {
    points: [
      { contrast: 'centralized - isolated', operating_point: 'total_10', visibility_target: 1.0, mean: 0.273333, min: 0.22, max: 0.34, seeds: 3 },
      { contrast: 'centralized - isolated', operating_point: 'total_10', visibility_target: 0.75, mean: 0.26, min: 0.22, max: 0.28, seeds: 3 },
      { contrast: 'centralized - isolated', operating_point: 'total_10', visibility_target: 0.5, mean: 0.36, min: 0.26, max: 0.42, seeds: 3 },
      { contrast: 'centralized - isolated', operating_point: 'total_10', visibility_target: 0.25, mean: 0.34, min: 0.28, max: 0.4, seeds: 3 },
    ],
    spreads: {
      'centralized - isolated': {
        between_target_spread_of_means: 0.1,
        max_within_target_seed_spread: 0.16,
        resolution_floor: 0.04,
        gradient_resolvable: false,
      },
    },
    source: 'docs/reference/phase4_compare.csv',
    how: 'three assignment seeds per target',
  },
  control_group: {
    pre_registered: '2026-12-10',
    amended: '2026-12-10 (per-group ceilings)',
    groups: { treatment: ['fragmentable'], control: ['hub', 'unfragmentable'] },
    table: [
      { group: 'treatment', n_campaigns: 36, n_oracle_reachable: 30, group_ceiling: 0.833333, centralized: 0.5, union: 0.282407, gap_raw: 0.217593, gap_normalised: 0.261111, floor_raw: 0.055556 },
      { group: 'control', n_campaigns: 20, n_oracle_reachable: 20, group_ceiling: 1, centralized: 0.9, union: 0.520833, gap_raw: 0.379167, gap_normalised: 0.379167, floor_raw: 0.1 },
    ],
    headline_did: {
      eval_split: 'test',
      operating_point: 'total_10',
      metric: 'raw',
      gap_treatment: 0.217593,
      gap_control: 0.379167,
      did: -0.161574,
      did_floor: 0.1,
      did_clears_floor: true,
      outcome: 'D_REVERSED',
    },
    verdicts: Array.from({ length: 18 }, (_, index) => ({
      eval_split: ['test', 'stress', 'val'][index % 3],
      operating_point: 'total_10',
      metric: (index % 2 === 0 ? 'raw' : 'normalised') as 'raw' | 'normalised',
      gap_treatment: 0.2,
      gap_control: 0.3,
      did: -0.1,
      did_floor: 0.1,
      did_clears_floor: index < 8,
      outcome: index < 8 ? 'D_REVERSED' : index < 12 ? 'B_NOT_SPECIFIC_TO_VISIBILITY' : 'C_NOT_RESOLVABLE',
    })),
    verdict_counts: {
      D_REVERSED: 8,
      B_NOT_SPECIFIC_TO_VISIBILITY: 4,
      C_NOT_RESOLVABLE: 6,
    },
    outcome_a_met_anywhere: false,
    residual: [
      { operating_point: 'total_10', centralized: 0.9, panel: 0.520833, floor: 0.1 },
      { operating_point: 'f1', centralized: 0.95, panel: 0.7625, floor: 0.1 },
    ],
    multiplicity: [
      { eval_split: 'test', operating_point: 'f1', group: 'treatment', mean_finders: 1.53 },
      { eval_split: 'test', operating_point: 'f1', group: 'control', mean_finders: 1.57 },
    ],
    source: 'docs/reference/phase4_control_group.csv',
    how: 'difference of differences',
  },
  not_run: {
    conditions: ['evidence', 'fedavg_evidence'],
    contrasts: [
      { name: 'evidence - isolated', question: 'what does sharing BOUNDARY EVIDENCE buy, own model', reason: 'one arm not present', sample_rows: 896 },
      { name: 'fedavg_evidence - fedavg', question: 'what does boundary evidence buy UNDER federation', reason: 'one arm not present', sample_rows: 896 },
    ],
    conditions_present: ['isolated', 'fedavg', 'centralized'],
    sample_caveat: 'the 1% development sample thins the background 100x, so its figures do not transfer',
    source: 'docs/reference/phase4_compare.json',
    how: 'listed as skipped',
  },
  lead_time: {
    measured_centrally: {
      '24': { median_lead_time_h: 67.245, median_normalized_lead_time: 0.781, median_frac_observed_at_detection: 0.344, seeds: 5 },
      '48': { median_lead_time_h: 68.166667, median_normalized_lead_time: 0.775, median_frac_observed_at_detection: 0.327, seeds: 5 },
    },
    phase4_lookback: '48',
    metrics_in_the_phase4_comparison: ['campaign_recall', 'recall_relative_to_ceiling'],
    lead_time_in_the_comparison: false,
    why_not_added: 'it would need its own pre-registration, pairing rule and resolution floor',
    source: 'docs/reference/evaluate_baseline.csv',
    how: 'five-seed mean',
  },
  source: 'docs/reference/phase4_results_page.json',
}

function stub(payload: unknown, status = 200) {
  vi.stubGlobal(
    'fetch',
    vi.fn(() =>
      Promise.resolve({
        ok: status === 200,
        status,
        json: () =>
          Promise.resolve(
            status === 200 ? payload : { detail: 'run scripts/results_page.py' },
          ),
      } as Response),
    ),
  )
}

function renderResults() {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  })
  return render(
    <QueryClientProvider client={queryClient}>
      <ThemeProvider>
        <MemoryRouter>
          <ResultsPage />
        </MemoryRouter>
      </ThemeProvider>
    </QueryClientProvider>,
  )
}

beforeEach(() => {
  Object.defineProperty(HTMLElement.prototype, 'offsetWidth', {
    configurable: true,
    value: 800,
  })
  Object.defineProperty(HTMLElement.prototype, 'offsetHeight', {
    configurable: true,
    value: 400,
  })
})

afterEach(() => {
  vi.unstubAllGlobals()
})

// --- 1. the figures are the payload's, not the component's ----------------

describe('every figure comes from the payload', () => {
  it('renders the committed ladder, headline and reversal', async () => {
    stub(PAYLOAD)
    renderResults()
    expect(await screen.findByText('0.172')).toBeInTheDocument()
    expect(screen.getByText('0.412')).toBeInTheDocument()
    expect(screen.getByText('0.370')).toBeInTheDocument()
    expect(screen.getByText('0.720')).toBeInTheDocument()
    expect(screen.getByText('+0.308')).toBeInTheDocument()
    expect(screen.getByText('+0.350')).toBeInTheDocument()
    expect(screen.getByText('−0.162')).toBeInTheDocument()
  })

  it('shows a DIFFERENT payload\'s figures, so none can be hard-coded', async () => {
    const altered: Phase4Results = {
      ...PAYLOAD,
      ladder: PAYLOAD.ladder.map((row) =>
        row.arm === 'centralized' ? { ...row, total_10: 0.123456 } : row,
      ),
      headline: PAYLOAD.headline.map((row) =>
        row.contrast === 'centralized - isolated' && row.operating_point === 'total_10'
          ? { ...row, mean_difference: 0.999 }
          : row,
      ),
      control_group: {
        ...PAYLOAD.control_group,
        headline_did: { ...PAYLOAD.control_group.headline_did, did: -0.777 },
      },
    }
    stub(altered)
    renderResults()
    expect(await screen.findByText('0.123')).toBeInTheDocument()
    expect(screen.getByText('+0.999')).toBeInTheDocument()
    expect(screen.getByText('−0.777')).toBeInTheDocument()
    expect(screen.queryByText('0.720')).not.toBeInTheDocument()
    expect(screen.queryByText('+0.308')).not.toBeInTheDocument()
  })

  it('keeps isolated as two readings and marks the union supervisory', async () => {
    stub(PAYLOAD)
    renderResults()
    expect(await screen.findByText('One institution, alone')).toBeInTheDocument()
    expect(screen.getByText('The eight, separately (union)')).toBeInTheDocument()
    expect(screen.getByText(/No bank can compute it/)).toBeInTheDocument()
  })

  it('says the centralized spread is zero by construction', async () => {
    stub(PAYLOAD)
    renderResults()
    expect(
      await screen.findByText(/zero BY CONSTRUCTION and is never dispersion/),
    ).toBeInTheDocument()
  })

  // The payload's notes are clauses and carry no final stop, so without one
  // added here the scope note ran straight into the sentence after it.
  it('terminates the scope note instead of running it into the next sentence', async () => {
    stub(PAYLOAD)
    renderResults()
    expect(
      await screen.findByText(/achieved-visibility bin\. Campaign recall moves in steps/),
    ).toBeInTheDocument()
  })
})

// --- 2. the three corrections that were the point -------------------------

describe('the corrections the rebuild was for', () => {
  it('no longer says Phase 5, or that results do not exist', async () => {
    stub(PAYLOAD)
    renderResults()
    await screen.findByText('0.172')
    expect(screen.queryByText(/Phase 5/)).not.toBeInTheDocument()
    expect(screen.queryByText(/awaiting/i)).not.toBeInTheDocument()
    expect(screen.queryByText(/no numbers on this page yet/i)).not.toBeInTheDocument()
  })

  it('does not claim the advantage decomposition as the contribution', async () => {
    stub(PAYLOAD)
    renderResults()
    await screen.findByText('0.172')
    // The exact claim that was on the page until 2026-12-10.
    expect(
      screen.queryByText(/Separating the two is this project/),
    ).not.toBeInTheDocument()
    expect(
      screen.getByRole('heading', { name: /why it is this project.s contribution/i }),
    ).toBeInTheDocument()
    expect(
      screen.getByText(/It is not one any more/),
    ).toBeInTheDocument()
  })

  it('reports the control group as a finding, never as a hypothetical', async () => {
    stub(PAYLOAD)
    renderResults()
    expect(
      await screen.findByText(/The gap is larger where visibility is complete/),
    ).toBeInTheDocument()
    expect(screen.getByText(/cannot be attributed to visibility/)).toBeInTheDocument()
    // The placeholder's wording: an effect here "would be a sign that
    // something other than visibility is driving the result".
    expect(screen.queryByText(/would be a sign that/)).not.toBeInTheDocument()
    expect(screen.queryByText(/any apparent effect/)).not.toBeInTheDocument()
  })

  it('states the identifying assumption rather than leaving it to be found', async () => {
    stub(PAYLOAD)
    renderResults()
    expect(
      await screen.findByText(
        /everything other than the visibility deficit affects\s+both groups equally/,
      ),
    ).toBeInTheDocument()
  })

  it('carries the retracted asymmetry with its measured replacement', async () => {
    stub(PAYLOAD)
    renderResults()
    await screen.findByText('0.172')
    expect(
      screen.getAllByText(/was retracted/).length,
      'the retraction is stated at least once',
    ).toBeGreaterThan(0)
    expect(screen.getByText(/1.53 fragmentable against 1.57 hub/)).toBeInTheDocument()
  })

  it('counts the eighteen verdict slices as 8 / 4 / 6', async () => {
    stub(PAYLOAD)
    renderResults()
    await screen.findByText('0.172')
    expect(screen.getByText('Reversed')).toBeInTheDocument()
    expect(screen.getByText('8')).toBeInTheDocument()
    expect(screen.getByText('Undecidable')).toBeInTheDocument()
    expect(screen.getByText(/18 slices/)).toBeInTheDocument()
    expect(screen.getByText(/is met in none of them/)).toBeInTheDocument()
  })
})

// --- 3. the null, and the gradient that cannot be drawn -------------------

describe('the null and the per-target reading', () => {
  it('leads the null with the floor it does not clear', async () => {
    stub(PAYLOAD)
    renderResults()
    expect(await screen.findByText(/pre-registered null/i)).toBeInTheDocument()
    expect(screen.getByText('0 of 12')).toBeInTheDocument()
    expect(screen.getByText(/no selected threshold falls below 0.4/)).toBeInTheDocument()
  })

  it('refuses a visibility gradient and says why in numbers', async () => {
    stub(PAYLOAD)
    renderResults()
    expect(
      await screen.findByText(/There is no trend line here, and that is the finding/),
    ).toBeInTheDocument()
    expect(
      screen.getByText(/no ordering is claimable at three seeds per target/),
    ).toBeInTheDocument()
    expect(
      screen.getAllByText(/not\s+an achieved.visibility bin/).length,
      'the target-vs-bin distinction appears on the axis AND in the caption',
    ).toBeGreaterThanOrEqual(2)
  })
})

// --- 4. the arms that did not run, and lead time --------------------------

describe('what did not run, and what is absent', () => {
  it('names the evidence arms as never run rather than as coming', async () => {
    stub(PAYLOAD)
    renderResults()
    expect(
      await screen.findByText(/never run on the full ledger/i),
    ).toBeInTheDocument()
    expect(screen.getByText('evidence - isolated')).toBeInTheDocument()
    expect(screen.getAllByText(/896 rows on the sample, none on the full ledger/)).toHaveLength(2)
    expect(screen.queryByText(/will appear here/i)).not.toBeInTheDocument()
  })

  it('says lead time WAS measured centrally, and what is missing is the contrast', async () => {
    stub(PAYLOAD)
    renderResults()
    await screen.findByText('0.172')
    expect(
      screen.getAllByText(/was measured/).length,
    ).toBeGreaterThan(0)
    expect(screen.getByText(/68.2 hours/)).toBeInTheDocument()
    expect(screen.getByText(/no lead-time metric at all/)).toBeInTheDocument()
    expect(
      screen.getByText(/own pre-registration, pairing rule and resolution floor/),
    ).toBeInTheDocument()
  })
})

// --- 5. an unbuilt payload ------------------------------------------------

describe('when the payload has not been built', () => {
  it('shows a labelled empty state and NO figures', async () => {
    stub(null, 404)
    renderResults()
    await waitFor(() =>
      expect(
        screen.getByText(/The Phase 4 results payload has not been built/),
      ).toBeInTheDocument(),
    )
    expect(screen.getByText(/results_page.py/)).toBeInTheDocument()
    // Not one figure from the payload may appear.
    for (const figure of ['0.172', '0.720', '+0.308', '−0.162']) {
      expect(screen.queryByText(figure)).not.toBeInTheDocument()
    }
  })
})
