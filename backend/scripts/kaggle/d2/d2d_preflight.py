"""D2d - PRE-FLIGHT. D1d verbatim: the frozen scope, then 4.2's own three.
The floor block is D1d's, and D2 has not run, so unlike D1d it is
the only form this cell has ever had.

Was a pasted notebook cell until 2026-11-30. The notebook now runs it
with one ``subprocess.run([...], check=True)`` line, so a failure stops
the session instead of printing a traceback and carrying on; see
``run_on_kaggle.md`` section 5p. The body below is the cell's own,
unchanged apart from the paths.
"""

import pandas as pd
from paths import REF

from fraudcamp import constants, evaluation
from fraudcamp.federation import compare, fedavg, isolated

assert constants.PHASE4_SEEDS == [0, 1, 2]
assert constants.PHASE4_LOOKBACK_H == 48
assert constants.K_INSTITUTIONS == 8
assert constants.VISIBILITY_TARGETS == [1.0, 0.75, 0.5, 0.25]
grid = evaluation.MODEL_TAU_GRID
assert len(grid) == 22, len(grid)
assert grid[0] == 0.05, ("the grid FLOOR has moved; D1's six cells and 4.1's "
                         "twelve were selected on a 22-point grid", grid[0])
assert grid[1] == 0.1
assert grid[-1] == 0.9999999 and 1.0 not in grid
assert isolated.F1_DEGENERATE_EPSILON == 0.01, isolated.F1_DEGENERATE_EPSILON
points = [p["operating_point"] for p in isolated.operating_points()]
assert points == ["f1", "per_inst_10", "per_inst_50", "per_inst_100",
                  "total_10", "total_50", "total_100"], points
primary = [p["operating_point"] for p in isolated.operating_points() if p["primary"]]
assert primary == ["f1", "total_10"], primary

assert fedavg.CONDITION == "fedavg"
assert compare.PER_INSTITUTION_CONDITIONS[0] == isolated.CONDITION
# THE FLOOR IS TWO CAMPAIGNS, rendered from each row's own denominator.
# Corrected 2026-11-30: it was the constant 2/56, which is two campaigns on
# test/all and 0.07 to 2.71 campaigns on the other eleven (eval_split,
# test_subset) slices. Pin the QUANTITY and the FUNCTION, not a number.
assert compare.FLOOR_CAMPAIGNS == 2, (
    "the decision threshold moved. It is TWO CAMPAIGNS - twice the metric's "
    "resolution - and it is what 'works' is judged against",
    compare.FLOOR_CAMPAIGNS)
assert compare.FLOOR_DENOMINATOR == {
    "campaign_recall": ("n_campaigns",),
    "recall_relative_to_ceiling": ("n_campaigns", "oracle_recall"),
}, compare.FLOOR_DENOMINATOR
# on the headline slice it is still exactly the 0.0357 the proposal named
headline_floor = compare.resolution_floor("campaign_recall", n_campaigns=56)
assert abs(headline_floor - 2 / 56) < 1e-12, headline_floor
assert round(headline_floor * 56) == 2, (
    "the threshold is no longer two campaigns", headline_floor * 56)
# and two campaigns on EVERY slice. The denominators come from 4.1's
# committed rows, not from a table typed here - a table could carry the same
# mistake the constant did.
iso = pd.read_csv(REF / "phase4_isolated_summary.csv")
iso_defined = iso[iso.defined.astype(str).str.lower().eq("true")]
denominators = sorted({int(n) for n in iso_defined.n_campaigns.dropna() if n > 0})
assert len(denominators) >= 10, (
    "4.1 wrote fewer distinct campaign counts than the slices that exist, so "
    "this file is not the full grid and the floor is unverified", denominators)
for n in denominators:
    assert round(
        compare.resolution_floor("campaign_recall", n_campaigns=n) * n) == 2, n
# A floor that is not BELOW what the slice can express cannot be cleared, so
# such a row is UNDECIDABLE and carries no verdict - never "below the floor",
# which would be true whatever any arm did. Pin which denominators that is,
# again from the data: it is exactly those holding <= 2 campaigns.
assert compare.max_expressible_difference(
    "campaign_recall", n_campaigns=56) == 1.0, "raw recall spans 0 to 1"
undecidable = [
    n for n in denominators
    if not compare.resolution_floor("campaign_recall", n_campaigns=n)
    < compare.max_expressible_difference("campaign_recall", n_campaigns=n)
]
assert undecidable == [n for n in denominators if n <= 2], (
    "the undecidable denominators are no longer the slices holding two "
    "campaigns or fewer", undecidable)
# and the relative metric's range is NOT 1.0: it is 1 / oracle_recall, above
# 1 wherever the oracle misses something, because the ratio is not bounded by
# 1 off the oracle_reachable subset. So a relative floor above 1.0 is still
# clearable, and testing against a flat 1.0 would call it undecidable.
thin = dict(n_campaigns=22, oracle_recall=1.65 / 22)   # val/fully_observed
assert compare.resolution_floor("recall_relative_to_ceiling", **thin) > 1.0
assert abs(compare.max_expressible_difference(
    "recall_relative_to_ceiling", **thin) - 22 / 1.65) < 1e-9
assert compare.resolution_floor("recall_relative_to_ceiling", **thin) \
    < compare.max_expressible_difference("recall_relative_to_ceiling", **thin)
print(f"floor: {compare.FLOOR_CAMPAIGNS} campaigns, and two on each of "
      f"{len(denominators)} denominators {denominators[0]}-{denominators[-1]}"
      f"; {headline_floor:.7f} on test/all, which is what the proposal named")
print(f"undecidable denominators (floor is the whole slice): {undecidable}")
# the relative floor is two ORACLE-REACHABLE campaigns, and on the headline
# slice 4.1's own ceiling makes that exactly the 0.04 the proposal named
relative_floor = compare.resolution_floor(
    "recall_relative_to_ceiling", n_campaigns=56, oracle_recall=50 / 56)
assert abs(relative_floor - 0.04) < 1e-12, relative_floor
assert compare.CONTRASTS[0]["name"] == "fedavg - isolated", (
    "the primary contrast must be first in the report", compare.CONTRASTS[0])
assert compare.METRICS == ("campaign_recall", "recall_relative_to_ceiling")
print(f"scope OK. grid floor {grid[0]}, top {grid[-1]}, {len(grid)} points")
print("primary points:", primary, " primary contrast:", compare.CONTRASTS[0]["name"])
print(f"on test/all: raw floor {headline_floor:.7f}, relative floor "
      f"{relative_floor:.7f} - the two numbers the proposal pre-registered")
