"""D2e - the pre-registered signals and the COMPARISON SPECIFICATION, printed
before anything long runs. The presentation is fixed here so it
cannot be chosen once the direction of the difference is known.

Was a pasted notebook cell until 2026-11-30. The notebook now runs it
with one ``subprocess.run([...], check=True)`` line, so a failure stops
the session instead of printing a traceback and carrying on; see
``run_on_kaggle.md`` section 5p. The body below is the cell's own,
unchanged apart from the paths.
"""

import pandas as pd
from paths import REF

from fraudcamp.federation import compare, isolated

iso_taus = pd.read_csv(REF / "phase4_isolated_taus.csv")
f1 = iso_taus[iso_taus.operating_point == "f1"]
undef = f1[~f1.defined.astype(str).str.lower().eq("true")]
print("4.1's two exclusions over all twelve cells, which MUST recur in 4.2:")
print(undef[["visibility_target", "seed", "institution"]].to_string(index=False))
print("\n4.1's degenerate F1 curves by cell (4.2's MAY differ):")
for (t, s), g in f1.groupby(["visibility_target", "seed"]):
    n = int(g.f1_degenerate.astype(str).str.lower().eq("true").sum())
    if n:
        print("  t%03d_s%d: %d of %d" % (round(float(t) * 100), int(s), n, len(g)))

# Recomputed here rather than carried over from D2d, so this cell states the
# floor it is specifying even if it is re-run on its own.
headline_floor = compare.resolution_floor("campaign_recall", n_campaigns=56)
relative_floor = compare.resolution_floor(
    "recall_relative_to_ceiling", n_campaigns=56, oracle_recall=50 / 56)

print(f"""
THE COMPARISON, FIXED BEFORE THE NUMBERS EXIST
----------------------------------------------
`compare-conditions` emits four files, in this order:
  1. phase4_compare.csv          every summarised difference row
  2. phase4_compare_headline.csv the primary-point view
  3. phase4_compare.json         checks, provenance, skipped contrasts
  4. phase4_compare.md           the report

Row order in phase4_compare.csv is fixed by the code, not chosen:
  contrast (CONTRASTS order, "fedavg - isolated" FIRST)
    -> unit (per_institution, then union)
      -> metric {compare.METRICS}
        -> group (visibility_target, seed, operating_point, eval_split,
                  test_subset), ascending

With only 4.1 and 4.2 present, ONE contrast is computed - "fedavg - isolated"
- and the other four in CONTRASTS are listed under `skipped` with reason
"one arm not present". They are not silently absent.

PAIRING, per (visibility_target, seed, institution, operating_point,
eval_split, test_subset) for the per-institution unit, and the same without
`institution` for the union.

A cell ABSENT on one side raises NonIdenticalCells and the command exits 4.
That is a stop condition: an absent cell means a run did not cover it.

A cell PRESENT BUT UNDEFINED - the grid-edge policy, or no affordable budget
- is dropped on BOTH sides by the inner merge, never kept one-sided. Because
both arms exclude the same institutions (reason (D) is oracle-driven), the
drops are symmetric, so `pairs_dropped_undefined_on_one_side` should be 0 and
the exclusions show up instead as n_pairs = 7 rather than 8 in the affected
`f1` groups.

EXPECTED COUNTS, derivable now:
  cells_in_grid, per_institution = 12 x 8 x 7 x 12 = 8064
  pairs_compared, per_institution = 8064 - 2 x 12 = 8040
  cells_in_grid = pairs_compared, union = 12 x 7 x 12 = 1008
  pairs_dropped_undefined_on_one_side = 0 for both units

EACH DIFFERENCE IS SUMMARISED BY: n_pairs, mean, median, min, max,
n_positive / n_zero / n_negative, the degenerate counts on each side, both
arms' means, resolution_floor, max_expressible_difference, floor_decidable
and below_resolution_floor. NO standard error and NO t-statistic across
institutions - they are not exchangeable.

THE FLOOR IS {compare.FLOOR_CAMPAIGNS} CAMPAIGNS, computed from each row's
own denominator: 2/n_campaigns raw, 2/(n_campaigns x ceiling_i) relative. On
this session's headline slice that comes to {headline_floor:.7f} raw and
{relative_floor:.7f} relative - the two numbers the proposal named.

  A CORRECTION, NOT A RE-SPECIFICATION, made 2026-11-30 before any 4.2 number
  existed. The pre-registered quantity is "two campaigns, twice the metric's
  resolution". 0.0357 was that quantity computed at a denominator of 56 and
  then applied to slices whose denominators run 2 to 76. The definition is
  unchanged; its rendering outside test/all was wrong.
  THE HEADLINE SLICE IS NUMERICALLY UNCHANGED - test/all holds 56 campaigns,
    so the fix returns 2/56 there. Every number this session reports as its
    headline is judged against the same floor it would have been before.
  AND WHERE THE FLOOR IS THE WHOLE SLICE, THE ROW IS UNDECIDABLE, not below
    the floor: stress/fully_observed holds 2 campaigns, so 2 campaigns is the
    largest difference it can express and every difference there would be
    flagged whatever 4.2 did. Those rows carry floor_decidable false, a
    floor_undecidable_reason, and below_resolution_floor NULL - no verdict
    rather than one that cannot be wrong. EXPECT EXACTLY 168 OF THEM: 84
    per-institution groups and 84 union rows (12 cells x 7 points), all
    campaign_recall, all on stress/fully_observed; 0 for
    recall_relative_to_ceiling, which has no rows there at all because that
    slice's oracle ceiling is 0. Every below-floor count in the report is out
    of the DECIDABLE rows and says so in floor_decision_counts.denominator.
  DIRECTION ELSEWHERE: stricter in NINE of the twelve slices, LOOSER in TWO -
    stress/all and stress/no_shared_accounts, which hold 76 campaigns, where
    the old constant was worth 2.71 campaigns and the floor is now 2.00.
  WHAT IT CORRECTS: under the old constant a uniform ONE-campaign move cleared
    the bar in 588 of 1,008 per-institution groups, and a uniform 2.5-campaign
    move was flagged in 168. Both are now what they should be: over the 924
    DECIDABLE groups a one-campaign move is flagged in all 924 and a
    2.5-campaign move in none.
  WHERE IT CANNOT BE CLEARED the test is the floor against the slice's OWN
    range, not against 1.0. For campaign_recall the range is 1.0 on every row,
    so the floor is unclearable exactly where a slice holds <= 2 campaigns.
    For recall_relative_to_ceiling the range is 1 / oracle_recall, which is
    ABOVE 1 wherever the oracle misses something: 14 val/fully_observed groups
    carry a relative floor above 1.0 and are still decidable, that floor being
    2 campaigns of the 22 they hold. A floor above 1.0 means unclearable only
    on oracle_reachable, whose ceiling is 1.0 by construction. Measured on
    4.1's rows: 0 undecidable relative groups, 84 raw.

THE HEADLINE TABLE is phase4_compare_headline.csv, which `compare.headline()`
defines as: operating_point in {isolated.PRIMARY_POINTS}, eval_split "test",
test_subset "all", metric "recall_relative_to_ceiling", sorted by contrast,
unit, visibility_target DESCENDING, seed ascending.

A DEVIATION FROM THE PROPOSAL, recorded 2026-11-30 while D1 was still
running and therefore before any 4.2 number existed. The proposal named the
headline as campaign recall; the headline here is RELATIVE recall. Kept on
the merits, not because the code does it: each arm is measured against its
OWN oracle ceiling, and the ceilings differ across institutions BY
CONSTRUCTION of the visibility targets, so a raw difference is not
comparable between institutions in the way a relative one is.

CONSEQUENCE, which is why raw is quoted beside it: both arms share every
ceiling, so delta-relative = delta-raw / ceiling_i and a MEAN over
institutions of delta-relative is a ceiling-WEIGHTED mean of delta-raw,
up-weighting the lowest ceilings. The spread that bounds it is the
WITHIN-GROUP one, since the mean is over the eight institutions of one
(target, seed, point, split, subset) group: at most 2.67x at target 1.0,
falling to 1.27-1.67x at 0.25. It does not favour the hub - on the total_10
rows alone, where all eight have three rows and neither F1 exclusion
applies, institution 0's target-1.0 mean ceiling 0.1667 is BELOW the 0.1882
panel mean. ACROSS targets the factor is 2.28x, which is why nothing pooled
over targets is a headline. The union unit is immune, being one pooled
ratio.

So a POSITIVE result at target 1.0 reads conservatively from the RAW column,
and the pre-registered framing - "compensates for starvation", not "works" -
applies to both columns.
""")
