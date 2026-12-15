import {
  CartesianGrid,
  ErrorBar,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from 'recharts'

import { usePhase4Results } from '../api/hooks'
import { ConditionLegend } from '../components/ConditionLegend'
import { GlossaryTerm } from '../components/GlossaryTerm'
import { ChartCard, StatCard } from '../components/cards'
import { EmptyState, ErrorState, LoadingBlock } from '../components/states'
import { ApiError } from '../api/client'
import { CHROME, CONDITIONS_RUN, conditionColor } from '../theme'
import { useThemeMode } from '../lib/themeContext'
import type {
  ControlGroupRow,
  HeadlineRow,
  LadderRow,
  NullRow,
  Phase4Results,
} from '../api/types'

/**
 * Phase 4's results.
 *
 * Rebuilt 2026-12-10. Until then this page was the pre-experiment
 * placeholder: it outlined five planned figures, said "awaiting Phase 5",
 * and described separating a knowledge advantage from an evidence advantage
 * as the project's main contribution. Phase 4 finished and none of that was
 * still true - the knowledge advantage is a null that clears no floor at the
 * primary budget, no evidence arm ever ran on the full ledger, and the
 * contribution is the pre-registered control group that withdrew the
 * headline's own attribution.
 *
 * THE RULE THIS PAGE OBEYS. Every number comes from
 * `/api/results/phase4`, which serves one committed payload built by
 * `backend/scripts/results_page.py` from the artifacts in `docs/reference/`.
 * Nothing here is computed in the browser - not a mean, not a difference,
 * not a count - and every figure is re-derived from the underlying CSVs by
 * `verify_phase4_crosscheck.py` section `results_page`. Three figures the
 * placeholder promised are deliberately absent rather than approximated:
 * see "What is not on this page".
 */

const VERDICT_LABELS: Record<string, { short: string; meaning: string }> = {
  D_REVERSED: {
    short: 'Reversed',
    meaning:
      'the gap is LARGER on the control group, where visibility is complete by construction - the outcome pre-registered as the one that would undermine the headline',
  },
  B_NOT_SPECIFIC_TO_VISIBILITY: {
    short: 'Not specific',
    meaning:
      'the difference of differences does not clear its floor, so no visibility-specific component is expressible',
  },
  C_NOT_RESOLVABLE: {
    short: 'Undecidable',
    meaning:
      'the floor is as large as the quantity being measured, so this slice carries no verdict at all - a different statement from "no effect"',
  },
  A_VISIBILITY_SPECIFIC: {
    short: 'Confirmed',
    meaning: 'a visibility-specific cost, clearing its floor',
  },
}

const CONTRAST_LABELS: Record<string, string> = {
  'centralized - isolated': 'Centralized − isolated',
  'centralized - fedavg': 'Centralized − score-averaged',
}

const POINT_LABELS: Record<string, string> = {
  total_10: 'total_10',
  f1: 'f1',
  per_inst_10: 'per_inst_10',
}

function signed(value: number, digits = 3): string {
  return `${value >= 0 ? '+' : '−'}${Math.abs(value).toFixed(digits)}`
}

function plain(value: number, digits = 3): string {
  return value.toFixed(digits)
}

/**
 * Terminate a payload note so it does not run into the prose that follows it.
 * The notes are written as clauses in the artifact and carry no final stop;
 * adding one here keeps the punctuation a presentation concern and leaves the
 * committed figure text exactly as the cross-check re-derives it.
 */
function sentence(text: string): string {
  return /[.!?]$/.test(text.trim()) ? text : `${text}.`
}

function alertRange(row: LadderRow): string {
  if (row.alerts_per_day_low === null || row.alerts_per_day_high === null) return '—'
  const low = row.alerts_per_day_low
  const high = row.alerts_per_day_high
  const fmt = (n: number) => (n >= 100 ? Math.round(n).toLocaleString() : n.toFixed(1))
  return Math.abs(high - low) < 0.05 ? fmt(low) : `${fmt(low)} – ${fmt(high)}`
}

/** A caption's provenance line: which committed file the figure came from. */
function Source({ children }: { children: React.ReactNode }) {
  return (
    <span className="block pt-1 font-mono text-[10px] leading-snug text-muted">
      {children}
    </span>
  )
}

function Scope({ scope }: { scope: Phase4Results['scope'] }) {
  return (
    <dl className="grid grid-cols-2 gap-x-6 gap-y-1 text-xs sm:grid-cols-4">
      {[
        ['Cells', `${scope.cells} = ${scope.visibility_targets.length} targets × ${scope.assignment_seeds.length} seeds`],
        ['Lookback', `L = ${scope.lookback_h} h`],
        ['Model seed', `${scope.model_seed} in every arm`],
        ['Read on', `${scope.eval_split} / subset ${scope.test_subset}`],
        ['Primary point', scope.primary_operating_point],
        ['Resolution floor', `${scope.floor_campaigns} campaigns`],
      ].map(([label, value]) => (
        <div key={label}>
          <dt className="font-medium uppercase tracking-wide text-muted">{label}</dt>
          <dd className="text-ink2">{value}</dd>
        </div>
      ))}
    </dl>
  )
}

// --- 1. the ladder ---------------------------------------------------------

function Ladder({ rows }: { rows: LadderRow[] }) {
  return (
    <ChartCard
      title="What each arrangement recovers"
      howToRead={
        <>
          Share of each arm&rsquo;s <em>own</em> oracle ceiling, meaned over the twelve
          cells. <strong>Isolated appears twice on purpose.</strong> The first row is one
          institution&rsquo;s own reach, which is the floor every later arm is measured
          against and not a bank&rsquo;s expected performance. The second is the{' '}
          <strong>union</strong> &mdash; a supervisory reading, a regulator receiving all
          eight alert streams deduplicated, which no bank can compute. The centralized
          arm is one measurement replicated into twelve cells, so its spread across them
          is zero by construction and is never dispersion.
          <Source>
            phase4_isolated_pooled.csv · phase4_isolated_union.csv ·
            phase4_fedavg_union.csv · phase4_centralized_summary.csv
          </Source>
        </>
      }
    >
      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-sm">
          <caption className="sr-only">
            Recall relative to each arm&rsquo;s own ceiling, by arrangement
          </caption>
          <thead>
            <tr className="border-b border-grid text-left text-xs uppercase tracking-wide text-muted">
              <th scope="col" className="py-2 pr-3 font-medium">Arrangement</th>
              <th scope="col" className="py-2 px-3 text-right font-medium">total_10</th>
              <th scope="col" className="py-2 px-3 text-right font-medium">f1</th>
              <th scope="col" className="py-2 pl-3 text-right font-medium">
                Alerts/day at f1
              </th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => {
              const primary = row.arm === 'centralized'
              return (
                <tr key={`${row.arm}-${row.reading}`} className="border-b border-grid/60 align-top">
                  <th scope="row" className="py-2 pr-3 text-left font-normal">
                    <span className={primary ? 'font-semibold text-ink' : 'text-ink'}>
                      {row.label}
                    </span>
                    <span className="mt-0.5 block text-xs leading-snug text-muted">
                      {row.note}
                    </span>
                  </th>
                  <td
                    className={`py-2 px-3 text-right tabular-nums ${
                      primary ? 'font-semibold text-ink' : 'text-ink'
                    }`}
                  >
                    {plain(row.total_10)}
                  </td>
                  <td className="py-2 px-3 text-right tabular-nums text-ink2">
                    {plain(row.f1)}
                  </td>
                  <td className="py-2 pl-3 text-right tabular-nums text-ink2">
                    {alertRange(row)}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </ChartCard>
  )
}

// --- 2. the null -----------------------------------------------------------

function TheNull({
  rows,
  thresholds,
}: {
  rows: NullRow[]
  thresholds: Phase4Results['thresholds']
}) {
  return (
    <ChartCard
      title="Score averaging: the pre-registered null"
      howToRead={
        <>
          Paired per (target, seed, institution); nothing is retrained, so this is a pure
          scoring contrast. <strong>It clears the floor in none of the twelve cells at{' '}
          <code>total_10</code></strong>, the primary point. That was pre-registered on
          2026-11-14 <em>with its reason</em>: the union&rsquo;s ceiling already equals the
          centralized ceiling on these horizons, so there was never structural headroom
          for coordination to recover &mdash; only scoring headroom, and sharing scores
          does not reach it. A cell inside its floor is not an effect.
          <Source>phase4_compare.csv · phase4_{'{'}isolated,fedavg{'}'}_taus.csv</Source>
        </>
      }
    >
      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-sm">
          <caption className="sr-only">
            Score averaging minus isolated, by unit and operating point
          </caption>
          <thead>
            <tr className="border-b border-grid text-left text-xs uppercase tracking-wide text-muted">
              <th scope="col" className="py-2 pr-3 font-medium">Unit, point</th>
              <th scope="col" className="py-2 px-3 text-right font-medium">mean Δ</th>
              <th scope="col" className="py-2 px-3 text-right font-medium">Signs</th>
              <th scope="col" className="py-2 pl-3 text-right font-medium">
                Clearing the floor
              </th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => {
              const none = row.cells_above_floor === 0
              return (
                <tr
                  key={`${row.unit}-${row.operating_point}`}
                  className="border-b border-grid/60"
                >
                  <th scope="row" className="py-2 pr-3 text-left font-normal text-ink">
                    {row.unit === 'union' ? 'union' : 'per-institution'},{' '}
                    <code>{POINT_LABELS[row.operating_point] ?? row.operating_point}</code>
                  </th>
                  <td className="py-2 px-3 text-right tabular-nums text-ink">
                    {signed(row.mean_difference)}
                  </td>
                  <td className="py-2 px-3 text-right tabular-nums text-ink2">
                    {row.n_positive} + {row.n_zero > 0 ? `/ ${row.n_zero} = ` : '/ '}
                    {row.n_negative} −
                  </td>
                  <td
                    className={`py-2 pl-3 text-right tabular-nums ${
                      none ? 'font-semibold text-ink' : 'text-ink2'
                    }`}
                  >
                    {row.cells_above_floor} of {row.cells}
                    {row.cells_above_floor_negative > 0 && (
                      <span className="text-muted">
                        {' '}
                        ({row.cells_above_floor_negative} negative)
                      </span>
                    )}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>

      <p className="mt-3 rounded-lg border border-grid bg-canvas p-3 text-xs leading-relaxed text-ink2">
        <span className="font-semibold text-ink">One real change.</span> Averaging
        eliminates the floor thresholds. Across the institution-cells with a defined F1
        point, <strong>no selected threshold falls below 0.4</strong> (
        {thresholds.fedavg.below_0_4} of {thresholds.fedavg.defined}, lowest{' '}
        {thresholds.fedavg.min_tau}), against {thresholds.isolated.below_0_4} near-floor
        selections of {thresholds.isolated.defined} without it (lowest{' '}
        {thresholds.isolated.min_tau}). The union&rsquo;s alert cost at the F1 point falls
        with it. That is a change in operating behaviour, not in detection.
      </p>
    </ChartCard>
  )
}

// --- 3. the headline -------------------------------------------------------

function Headline({ rows }: { rows: HeadlineRow[] }) {
  const primary = rows.filter((row) => row.operating_point === 'total_10')
  const atF1 = rows.filter((row) => row.operating_point === 'f1')
  return (
    <ChartCard
      title="The headline: one pooled model against eight separate detectors"
      howToRead={
        <>
          Each figure is the mean of twelve <em>paired</em> differences, one per (target,
          seed) &mdash; never a difference of two pooled levels, which is not the same
          quantity. The centralized side is one measurement replicated, so every bit of
          the spread is the panel&rsquo;s.{' '}
          <strong>Federation does not close the gap</strong>: the gap to the
          score-averaged panel is <em>wider</em> than the gap to no federation at all. At
          the F1 point both narrow, to {signed(atF1[0]?.mean_difference ?? 0)} and{' '}
          {signed(atF1[1]?.mean_difference ?? 0)}, and averaging closes more of it there
          &mdash; an asymmetry that still has no mechanism.
          <Source>phase4_compare.csv, metric recall_relative_to_ceiling</Source>
        </>
      }
    >
      <div className="grid gap-3 sm:grid-cols-2">
        {primary.map((row) => (
          <StatCard
            key={row.contrast}
            emphasis
            label={CONTRAST_LABELS[row.contrast] ?? row.contrast}
            value={signed(row.mean_difference)}
            hint={
              <>
                {row.n_positive} of {row.cells} cells positive, range{' '}
                {signed(row.range_low, 2)} … {signed(row.range_high, 2)}; all{' '}
                {row.cells_above_floor} clear the floor of {plain(row.resolution_floor, 2)}.
                {row.pre_registered_low !== null && (
                  <>
                    {' '}
                    Pre-registered 2026-12-01 at {signed(row.pre_registered_low, 2)} to{' '}
                    {signed(row.pre_registered_high ?? 0, 2)}.
                  </>
                )}
              </>
            }
          />
        ))}
      </div>
    </ChartCard>
  )
}

// --- 3b. the per-target reading, with no trend line ------------------------

function ByTarget({ payload }: { payload: Phase4Results }) {
  const { mode } = useThemeMode()
  const chrome = CHROME[mode]
  const contrast = 'centralized - isolated'
  const spread = payload.headline_by_target.spreads[contrast]
  const data = payload.headline_by_target.points
    .filter((point) => point.contrast === contrast)
    .map((point) => ({
      target: point.visibility_target,
      mean: point.mean,
      // Recharts draws the range from the mean, so the arms are the
      // distances to the observed min and max, not the values themselves.
      lower: point.mean - point.min,
      upper: point.max - point.mean,
      seeds: point.seeds,
    }))

  return (
    <ChartCard
      title="The same gap, read per visibility target"
      howToRead={
        <>
          <strong>There is no trend line here, and that is the finding.</strong> The
          placeholder version of this page promised that the gap would widen as banks saw
          less. Measured, the spread across the three assignment seeds <em>at a single
          target</em> is {plain(spread.max_within_target_seed_spread, 2)}, against{' '}
          {plain(spread.between_target_spread_of_means, 2)} between the four target means.
          The noise within a target is wider than the whole range across targets, so{' '}
          <strong>no ordering is claimable at three seeds per target</strong> and none is
          drawn. The axis is the visibility <em>target</em> the seeded search aimed at, not
          an achieved-visibility bin.
          <Source>
            phase4_compare.csv · {contrast}, total_10, test / all · bars are the observed
            min&ndash;max over 3 seeds
          </Source>
        </>
      }
    >
      <div className="h-56" aria-hidden="true">
        <ResponsiveContainer width="100%" height="100%">
          <ScatterChart margin={{ top: 8, right: 12, bottom: 24, left: 4 }}>
            <CartesianGrid stroke={chrome.grid} strokeDasharray="3 3" vertical={false} />
            <XAxis
              type="number"
              dataKey="target"
              domain={[0.15, 1.1]}
              ticks={payload.scope.visibility_targets.slice().sort((a, b) => a - b)}
              tickFormatter={(value: number) => `${Math.round(value * 100)}%`}
              stroke={chrome.axis}
              tick={{ fill: chrome.muted, fontSize: 11 }}
              label={{
                value: 'Visibility target (not achieved bin)',
                position: 'insideBottom',
                offset: -12,
                fill: chrome.muted,
                fontSize: 11,
              }}
            />
            <YAxis
              type="number"
              dataKey="mean"
              domain={[0, 0.5]}
              stroke={chrome.axis}
              tick={{ fill: chrome.muted, fontSize: 11 }}
              width={44}
              label={{
                value: 'centralized − isolated',
                angle: -90,
                position: 'insideLeft',
                fill: chrome.muted,
                fontSize: 11,
              }}
            />
            <ZAxis range={[90, 90]} />
            <Tooltip
              contentStyle={{
                background: chrome.surface,
                border: `1px solid ${chrome.grid}`,
                borderRadius: 8,
                fontSize: 12,
                color: chrome.ink,
              }}
              formatter={(value) => plain(Number(value ?? 0))}
              labelFormatter={() => ''}
            />
            <Scatter
              data={data}
              fill={conditionColor('centralized', mode)}
              name="centralized − isolated"
            >
              <ErrorBar
                dataKey="upper"
                direction="y"
                width={6}
                stroke={chrome.axis}
                strokeWidth={1}
              />
              <ErrorBar
                dataKey="lower"
                direction="y"
                width={6}
                stroke={chrome.axis}
                strokeWidth={1}
              />
            </Scatter>
          </ScatterChart>
        </ResponsiveContainer>
      </div>

      <table className="mt-2 w-full border-collapse text-xs">
        <caption className="sr-only">
          Mean difference per visibility target, with the observed range over three seeds
        </caption>
        <thead>
          <tr className="border-b border-grid text-left uppercase tracking-wide text-muted">
            <th scope="col" className="py-1 pr-3 font-medium">Target</th>
            <th scope="col" className="py-1 px-3 text-right font-medium">mean Δ</th>
            <th scope="col" className="py-1 pl-3 text-right font-medium">
              Range over 3 seeds
            </th>
          </tr>
        </thead>
        <tbody>
          {data.map((row) => (
            <tr key={row.target} className="border-b border-grid/60">
              <th scope="row" className="py-1 pr-3 text-left font-normal text-ink">
                {Math.round(row.target * 100)}%
              </th>
              <td className="py-1 px-3 text-right tabular-nums text-ink">
                {signed(row.mean)}
              </td>
              <td className="py-1 pl-3 text-right tabular-nums text-ink2">
                {signed(row.mean - row.lower, 2)} … {signed(row.mean + row.upper, 2)}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </ChartCard>
  )
}

// --- 4. the control group --------------------------------------------------

const GROUP_ROW_LABELS: Record<ControlGroupRow['group'], string> = {
  treatment: 'Fragmentable (treatment)',
  control: 'Hub + unfragmentable (control)',
  control_hub_only: 'Hub only (sensitivity)',
}

function ControlGroup({ payload }: { payload: Phase4Results }) {
  const control = payload.control_group
  const did = control.headline_did
  const counts = control.verdict_counts
  return (
    <section
      aria-labelledby="control-group"
      className="rounded-xl border border-axis bg-surface p-4"
    >
      <h2 id="control-group" className="text-sm font-semibold text-ink">
        The control group &mdash; and why it is this project&rsquo;s contribution
      </h2>
      <p className="mt-1 max-w-3xl text-xs leading-relaxed text-ink2">
        The headline compares a model trained on the pooled ledger against institutions
        trained on an eighth of it. Equal ceilings establish that the arms are measured
        over the same reachable campaigns; they say nothing about training volume. So{' '}
        <GlossaryTerm term="hub pattern">hub</GlossaryTerm> campaigns are the instrument:
        every edge of one has the hub as an endpoint, and the frozen visibility rule is the
        sender&rsquo;s institution <em>or</em> the receiver&rsquo;s, so the institution
        holding the hub sees <strong>100% of that campaign at every target</strong> while
        still training on one eighth of the ledger. For those campaigns the visibility
        deficit is zero and the training-volume deficit is undiminished. This was
        pre-registered on {control.pre_registered}, before it was computed, including the
        outcome that would undermine the headline.
      </p>

      <div className="mt-4 overflow-x-auto">
        <table className="w-full border-collapse text-sm">
          <caption className="sr-only">
            Test split, raw recall, by topology group, at total_10
          </caption>
          <thead>
            <tr className="border-b border-grid text-left text-xs uppercase tracking-wide text-muted">
              <th scope="col" className="py-2 pr-3 font-medium">Group</th>
              <th scope="col" className="py-2 px-3 text-right font-medium">Campaigns</th>
              <th scope="col" className="py-2 px-3 text-right font-medium">Ceiling</th>
              <th scope="col" className="py-2 px-3 text-right font-medium">Centralized</th>
              <th scope="col" className="py-2 px-3 text-right font-medium">Panel</th>
              <th scope="col" className="py-2 px-3 text-right font-medium">Gap</th>
              <th scope="col" className="py-2 pl-3 text-right font-medium">Floor</th>
            </tr>
          </thead>
          <tbody>
            {control.table.map((row) => (
              <tr key={row.group} className="border-b border-grid/60">
                <th scope="row" className="py-2 pr-3 text-left font-normal text-ink">
                  {GROUP_ROW_LABELS[row.group]}
                </th>
                <td className="py-2 px-3 text-right tabular-nums text-ink2">
                  {row.n_campaigns}
                </td>
                <td className="py-2 px-3 text-right tabular-nums text-ink2">
                  {plain(row.group_ceiling)}
                </td>
                <td className="py-2 px-3 text-right tabular-nums text-ink2">
                  {plain(row.centralized)}
                </td>
                <td className="py-2 px-3 text-right tabular-nums text-ink2">
                  {plain(row.union)}
                </td>
                <td className="py-2 px-3 text-right font-semibold tabular-nums text-ink">
                  {signed(row.gap_raw)}
                </td>
                <td className="py-2 pl-3 text-right tabular-nums text-muted">
                  {plain(row.floor_raw)}
                </td>
              </tr>
            ))}
            <tr className="border-t-2 border-axis">
              <th scope="row" className="py-2 pr-3 text-left font-semibold text-ink">
                Difference of differences
              </th>
              <td colSpan={4} className="py-2 px-3 text-right text-xs text-muted">
                treatment gap {signed(did.gap_treatment)} − control gap{' '}
                {signed(did.gap_control)}
              </td>
              <td className="py-2 px-3 text-right text-base font-semibold tabular-nums text-ink">
                {signed(did.did)}
              </td>
              <td className="py-2 pl-3 text-right tabular-nums text-muted">
                {plain(did.did_floor)}
              </td>
            </tr>
          </tbody>
        </table>
      </div>

      <p className="mt-3 border-t border-grid pt-3 text-xs leading-relaxed text-muted">
        <span className="font-semibold text-ink">How to read this: </span>
        <strong className="text-ink">The gap is larger where visibility is complete</strong>{' '}
        &mdash; {signed(did.did)} against a floor of {plain(did.did_floor)}, which is
        pre-registered outcome (D) <strong>reversed</strong>. It reproduces at a
        per-institution budget of ten a day, and because the control group is more
        oracle-reachable than the fragmentable group the whole comparison was repeated with
        each group&rsquo;s gap divided by its own ceiling: the verdict is unchanged on every
        slice. The outcome that would have <em>confirmed</em> a visibility-specific cost is
        met at no operating point, on no split, under neither metric.{' '}
        <strong className="text-ink">
          So the {signed(
            payload.headline.find(
              (row) =>
                row.contrast === 'centralized - isolated' &&
                row.operating_point === 'total_10',
            )?.mean_difference ?? 0,
            2,
          )}{' '}
          cannot be attributed to visibility.
        </strong>{' '}
        This is not a hypothetical the design guards against; it is what was measured, and
        it is why the control group rather than any advantage decomposition is the
        contribution.
        <Source>
          phase4_control_group.csv · phase4_control_group.json · difference of differences
          over the twelve cells, each gap taken within its own group
        </Source>
      </p>

      <div className="mt-4 grid gap-3 sm:grid-cols-3">
        {Object.entries(counts)
          .sort((a, b) => b[1] - a[1])
          .map(([outcome, count]) => (
            <div key={outcome} className="rounded-lg border border-grid bg-canvas p-3">
              <div className="flex items-baseline justify-between gap-2">
                <span className="text-xs font-semibold uppercase tracking-wide text-ink">
                  {VERDICT_LABELS[outcome]?.short ?? outcome}
                </span>
                <span className="text-lg font-semibold tabular-nums text-ink">
                  {count}
                </span>
              </div>
              <p className="mt-1 text-[11px] leading-snug text-muted">
                {VERDICT_LABELS[outcome]?.meaning ?? outcome}
              </p>
            </div>
          ))}
      </div>
      <p className="mt-2 text-[11px] text-muted">
        {control.verdicts.length} slices: validation, test and stress × three operating
        points × raw and ceiling-normalised. Outcome (A), a visibility-specific cost, is
        met in {control.outcome_a_met_anywhere ? 'at least one' : 'none'} of them.
      </p>

      <div className="mt-4 rounded-lg border border-grid bg-canvas p-3">
        <h3 className="text-xs font-semibold uppercase tracking-wide text-ink">
          What remains, with visibility held at zero deficit
        </h3>
        <p className="mt-1 text-xs leading-relaxed text-ink2">
          Narrower than the headline and still substantial. On the control group alone
          &mdash; where no institution is missing any part of a campaign &mdash; the panel
          recovers{' '}
          {control.residual.map((row, index) => (
            <span key={row.operating_point}>
              {index > 0 && ', and '}
              <strong className="text-ink">{plain(row.panel)}</strong> where the
              centralized model recovers{' '}
              <strong className="text-ink">{plain(row.centralized)}</strong> at{' '}
              <code>{row.operating_point}</code>
            </span>
          ))}
          . Eight separate detectors recover materially less than one pooled model, and the
          cause lies in <strong>training volume</strong> and in{' '}
          <strong>each institution choosing its own threshold on its own validation curve</strong>
          . This design separates neither from the other, and neither is chosen.
        </p>
      </div>

      <details className="mt-3 rounded-lg border border-grid bg-canvas p-3">
        <summary className="cursor-pointer text-xs font-semibold text-ink">
          The identifying assumption, and the asymmetry that was retracted
        </summary>
        <p className="mt-2 text-xs leading-relaxed text-ink2">
          The difference of differences rests on an assumption stated here rather than left
          to be found: <strong>that everything other than the visibility deficit affects
          both groups equally.</strong> The groups differ by topology by construction
          &mdash; hub campaigns are stars, fragmentable ones are not &mdash; so if stars and
          non-stars degrade differently under eight separate detectors for reasons unrelated
          to visibility, the reversal has a second explanation and the contrast does not
          isolate what it claims to. Topology alone is unlikely to account for it: the
          reversal clears its floor, survives ceiling normalisation, and reproduces on two
          splits and at two of three operating points. But the assumption is not testable
          within this design.
        </p>
        <p className="mt-2 text-xs leading-relaxed text-ink2">
          Two asymmetries recorded before the analysis both <em>shrink</em> the measured
          reversal, so it is not an artefact of either. A third that was expected is{' '}
          <strong>not in the data and was retracted</strong>: a hub campaign does not have
          one possible finder, because an institution holding two spokes sees two edges that
          share the hub and can form a qualifying component. Measured, the mean number of
          distinct institutions discovering the same campaign is{' '}
          {control.multiplicity
            .filter((row) => row.group !== 'control_hub_only')
            .map((row) => `${plain(row.mean_finders, 2)} ${row.group === 'treatment' ? 'fragmentable' : 'hub'}`)
            .join(' against ')}{' '}
          at the F1 point.
        </p>
      </details>
    </section>
  )
}

// --- 5. the arms that did not run -----------------------------------------

function NotRun({ payload }: { payload: Phase4Results }) {
  const notRun = payload.not_run
  return (
    <section
      aria-labelledby="not-run"
      className="rounded-xl border border-dashed border-axis bg-surface p-4"
    >
      <h2 id="not-run" className="text-sm font-semibold text-ink">
        The two evidence conditions, which have never run on the full ledger
      </h2>
      <p className="mt-1 max-w-3xl text-xs leading-relaxed text-ink2">
        <code>evidence</code> and <code>fedavg_evidence</code> are specified, implemented
        and verified end to end on the 1% development sample &mdash; its comparison carries
        all four of their contrasts &mdash; and were{' '}
        <strong>never run on the full dataset</strong>. Stage 4.3 was sequenced last and
        declared droppable in advance. They are listed here, rather than shown as a legend
        entry alongside results that exist, because {notRun.sample_caveat}.
      </p>
      <ul className="mt-3 space-y-2">
        {notRun.contrasts.map((row) => (
          <li
            key={row.name}
            className="rounded-lg border border-grid bg-canvas px-3 py-2 text-xs"
          >
            <code className="font-semibold text-ink">{row.name}</code>
            <span className="ml-2 text-muted">
              {row.sample_rows.toLocaleString()} rows on the sample, none on the full ledger
            </span>
            <span className="mt-0.5 block leading-snug text-ink2">{row.question}</span>
          </li>
        ))}
      </ul>
      <p className="mt-3 text-[11px] text-muted">
        Every comparison in the output lists these as <strong>skipped</strong> rather than
        omitting them, so the gap is named in the artifact and not only on this page.
        <Source>phase4_compare.json (skipped) · phase4_compare_sample.csv</Source>
      </p>
    </section>
  )
}

// --- 6. what is not here, and why -----------------------------------------

function NotOnThisPage({ payload }: { payload: Phase4Results }) {
  const lead = payload.lead_time
  const horizon = lead.measured_centrally[payload.lead_time.phase4_lookback]
  return (
    <section
      aria-labelledby="absent"
      className="rounded-xl border border-grid bg-surface p-4"
    >
      <h2 id="absent" className="text-sm font-semibold text-ink">
        What is not on this page, and why
      </h2>
      <dl className="mt-2 space-y-3 text-xs leading-relaxed">
        <div>
          <dt className="font-semibold text-ink">
            A lead-time comparison across the arms
          </dt>
          <dd className="text-ink2">
            <GlossaryTerm term="lead time">Lead time</GlossaryTerm>{' '}
            <strong>was measured</strong>, centrally, in Phase 3: a median of{' '}
            <strong>{horizon.median_lead_time_h.toFixed(1)} hours</strong> before a
            campaign&rsquo;s true completion at L = {payload.scope.lookback_h}, five-seed
            mean, with detection when{' '}
            {Math.round(horizon.median_frac_observed_at_detection * 100)}% of a
            campaign&rsquo;s transactions had occurred. What does not exist is a{' '}
            <em>contrast</em> across the federated arms: the Phase 4 comparison carries{' '}
            {lead.metrics_in_the_phase4_comparison.map((metric) => (
              <code key={metric} className="mx-0.5">
                {metric}
              </code>
            ))}{' '}
            and no lead-time metric at all. The per-campaign hours are in every outcomes
            file, so one could be taken &mdash; but {lead.why_not_added}. It would be a new
            result rendered as though it were an old one.
            <Source>evaluate_baseline.csv · phase4_compare.csv (metric column)</Source>
          </dd>
        </div>
        <div>
          <dt className="font-semibold text-ink">
            A knowledge-advantage versus evidence-advantage decomposition
          </dt>
          <dd className="text-ink2">
            This page used to call that separation the project&rsquo;s main contribution.
            It is not one any more: there is no evidence advantage measured at all, and the
            knowledge advantage is a null that clears no floor at the primary budget. The
            contribution is the control group above.
          </dd>
        </div>
        <div>
          <dt className="font-semibold text-ink">
            A false-alarm figure of its own, and PNG export
          </dt>
          <dd className="text-ink2">
            The alert cost is a column of the ladder, beside the recall it bought, which is
            the only place it can be read honestly. Nothing implements figure export, so
            nothing promises it.
          </dd>
        </div>
      </dl>
    </section>
  )
}

// --- the page --------------------------------------------------------------

export function ResultsPage() {
  const { isLoading, error, data } = usePhase4Results()
  const notBuilt = error instanceof ApiError && error.status === 404

  return (
    <div className="mx-auto max-w-6xl space-y-6">
      <header>
        <h1 className="text-2xl font-semibold text-ink">Results</h1>
        <p className="mt-1 max-w-3xl text-sm leading-relaxed text-ink2">
          Phase 4 is complete. Three of the five designed conditions ran on the full
          ledger; the two evidence conditions did not. Score averaging is a null at the
          primary operating point, one pooled model is far ahead of eight separate
          detectors &mdash; and the pre-registered control group withdrew the attribution
          of that lead to visibility. Every figure below comes from a committed artifact;
          none is computed in this page.
        </p>
      </header>

      {isLoading && <LoadingBlock label="Loading Phase 4 results" />}

      {notBuilt && (
        <EmptyState
          title="The Phase 4 results payload has not been built"
          description="Run `python scripts/results_page.py` from backend/ to build it from the committed artifacts in docs/reference/. It runs no models and needs no dataset. Nothing is shown here in the meantime, because a figure that no artifact supports is worse than no figure."
        />
      )}

      {error && !notBuilt && <ErrorState error={error} />}

      {data && (
        <>
          <section
            aria-labelledby="scope"
            className="rounded-xl border border-grid bg-surface p-4"
          >
            <h2 id="scope" className="text-sm font-semibold text-ink">
              The scope every figure is read on
            </h2>
            <div className="mt-3">
              <Scope scope={data.scope} />
            </div>
            <p className="mt-3 border-t border-grid pt-2 text-xs leading-relaxed text-muted">
              {sentence(data.scope.note)} Campaign recall moves in steps of one campaign, so the
              smallest difference it can express is a step: the floor is{' '}
              <strong>{data.scope.floor_campaigns} campaigns</strong>, rendered per row
              from that row&rsquo;s own denominator. A difference inside its floor is not
              written up as an effect, and where a slice&rsquo;s floor equals its whole
              range the slice is <strong>undecidable</strong> and carries no verdict &mdash;
              a different statement from &ldquo;no effect&rdquo;.
            </p>
            <div className="mt-3 border-t border-grid pt-3">
              <h3 className="text-xs font-semibold uppercase tracking-wide text-muted">
                The three conditions that ran
              </h3>
              <div className="mt-2">
                <ConditionLegend
                  only={CONDITIONS_RUN}
                  label="Conditions that ran on the full ledger"
                />
              </div>
            </div>
          </section>

          <Ladder rows={data.ladder} />
          <Headline rows={data.headline} />
          <ControlGroup payload={data} />

          <div className="grid gap-4 lg:grid-cols-2">
            <TheNull rows={data.fedavg_null} thresholds={data.thresholds} />
            <ByTarget payload={data} />
          </div>

          <NotRun payload={data} />
          <NotOnThisPage payload={data} />

          <footer className="rounded-xl border border-grid bg-canvas p-3 text-[11px] leading-relaxed text-muted">
            Served from <code>{data.artifact}</code>, built {data.built} from{' '}
            {data.inputs.length} committed artifacts. It declares no seed:{' '}
            {data.seed_note}. Every figure on this page is re-derived from the underlying
            CSVs by <code>verify_phase4_crosscheck.py</code>, section{' '}
            <code>results_page</code> &mdash; if one of them drifts, that check fails
            before the page changes.
          </footer>
        </>
      )}
    </div>
  )
}
