"""Fe - the pre-registered signals and the COMPARISON SPECIFICATION.

Printed before the long cell, so the log says what to look for rather than
being read backwards. Everything here is from the proposal approved on
2026-12-01; nothing is computed from this session's own output.
"""
from __future__ import annotations

from paths import REF   # noqa: F401  - imported for the sys.path side effect

from fraudcamp.federation import centralized, compare, isolated

print(f"""
================================================================================
STAGE 4.4 - THE CENTRALIZED ARM, INSIDE THE PHASE 4 CELL GRID
================================================================================

WHAT THIS IS. The K = 1 case of a per-institution condition: one booster
trained on every transaction, scoring every transaction, clustering over the
whole graph, through a degenerate assignment in which every account belongs to
institution 0. visible_mask is all-true and oracle_view_scorer is the unmasked
oracle. No code path is specific to it.

WHAT IS CITED AND WHAT IS REFIT. The CONFIGURATION is Phase 3's - frozen
hyperparameters, model seed 0, L = 48, the same 22-point grid (a superset of
Phase 3's 16), the same ceiling, clustering and summariser. The BOOSTER is
refit here, because Phase 3's was written inside the stage 3.3 session and
never kept. The measurement is re-run because Phase 3's rows are keyed by
model seed, total_10 exists per subset nowhere in that record, and the floor
needs n_campaigns - none of which a cited number can supply.

EXPECTED COUNTS, derivable now:
  centralized rows            4 targets x 3 seeds x 7 points x 3 splits
                              x 4 subsets = 1,008
  independent detection runs  1. The run happens once and is REPLICATED
                              across the twelve cells with the cell's own
                              seed as the bootstrap seed; every row carries
                              replicated_from_model_seed and
                              n_independent_runs so twelve cells cannot be
                              read as twelve measurements
  new contrasts               centralized - isolated and centralized - fedavg,
                              at unit union_vs_centralized, paired per
                              (target, seed, point, split, subset) against
                              each arm's UNION - never the per-institution
                              mean, which is the average of a part
  raw difference rows         1,008 per condition, so 2,016 new
  relative difference rows    at most 1,008 per condition, and fewer wherever
                              one side has no relative value. REPORT the
                              count; do not predict it - centralized's
                              ceiling is the UNMASKED oracle, so it can be
                              non-zero where an institution's is zero, and
                              those pairs drop
  n_pairs per reported row    1. The summary group equals the pairing keys,
                              so median = mean, min = max, sign counts are
                              1/0/0, and the floor is two campaigns of THAT
                              cell's n_campaigns

THE CEILING. The centralized ceiling is the unmasked oracle: {centralized.PHASE3_L48_CEILING:.7f},
50 of 56, at L = 48 on test / subset all, identical at all five model seeds in
Phase 3's committed file. The union's ceiling equals it EXACTLY, because the
oracle's reach is a property of which accounts exist and not of who holds
them - 4.1 measured difference 0.0. That equality is what makes
centralized - union a pure DETECTION difference: both sides divide by the
same number, so there is no structural headroom in the contrast, only
scoring headroom.

THE FLOOR is {compare.FLOOR_CAMPAIGNS} campaigns, rendered from each row's own denominator.
On test / subset all that is {compare.resolution_floor("campaign_recall", n_campaigns=56):.7f} raw and
{compare.resolution_floor("recall_relative_to_ceiling", n_campaigns=56, oracle_recall=50 / 56):.7f} relative.

THE REPRODUCTION GATE, and it is a GATE because the booster is a refit:
  recall  {centralized.PHASE3_L48_TEST[0]["campaign_recall"]:.10f} at f1 / test / all, within {2 / 56:.7f} - TWO CAMPAIGNS
  ceiling {centralized.PHASE3_L48_CEILING:.7f} within 0.0005
  Two of the three explanations for a mismatch are pre-excluded: the tau
  cannot move (superset grid, and Phase 3's validation F1 falls monotonically
  above 0.99), and the code cannot have drifted (xgb_baseline.py, windows.py
  and features.py are hashed in b2). A third is excluded if Fd2 reported the
  xgboost version as a MATCH. What is left is the refit's own
  non-determinism, which is why the gate is the phase's floor and not a
  sub-campaign tolerance: a deviation under two campaigns is REPORTED, not
  attributed.

PRE-REGISTERED OUTCOMES, all at total_10 / test / all, per target, against
two campaigns:
  FRAGMENTATION COSTS RECALL   centralized - union(isolated) above +0.04 in a
                               majority of the twelve cells with a consistent
                               sign. EXPECTED +0.22 to +0.42 relative recall,
                               5.5-10.5x the floor, from centralized's
                               expected 0.72 against the union's measured
                               0.30-0.50. That 0.72 is an EXPECTATION, not the
                               comparator: it is Phase 3's own 10/day budget
                               point, and this session recomputes total_10
                               under the Phase 4 rule
  FEDERATION CLOSES THE GAP    centralized - union(fedavg) inside the floor
                               while centralized - union(isolated) is above
                               it. Note what 4.2 already reported: score
                               averaging did not clear the floor at this
                               point, so this outcome is not expected
  FRAGMENTATION IS FREE        inside the floor. Declared in advance: the
                               union spends only 1.7-4.0 alarms a day of its
                               10-a-day budget where centralized spends 7.58
  CENTRALIZED IS WORSE         below -0.04. Reportable: an OR over eight
                               under-spent budgets can beat one detector

MIS-SPECIFIED RATHER THAN INFORMATIVE - no difference of any sign is reported
until it is resolved:
  * the union ceiling differs from the centralized ceiling anywhere
  * the twelve centralized cells are not identical at the same point, split
    and subset - a centralized model cannot depend on a visibility assignment
  * total_B != per_inst_B at k = 1 (Fd checked the definition; Fg checks the
    output)
  * the reproduction gate fails
  * the report does not state that the booster was retrained
  * the selected f1 tau lands at a grid edge, 0.05 or 0.9999999. NOTE:
    evaluate-centralized does not exit 3 for this, unlike evaluate-isolated
    and evaluate-fedavg, so Fg checks it explicitly
  * the 17 compute-path hashes differ from D1's (b2, before anything ran)

NOT A DEFECT: recall_relative_to_ceiling above 1.0 on all, fully_observed or
no_shared_accounts. The oracle keeps exactly the laundering edges and a model
keeps whatever scores above tau, so a model can detect a campaign the oracle
declines. The ratio is bounded by 1 only on oracle_reachable.

WHAT 4.2 ALREADY SETTLED, so this session is not read as re-opening it: score
averaging does not clear the floor at total_10 - inside its own floor in all
twelve cells, 0 of 132 across every slice - and no mechanism was found. 4.4
supplies the LEVEL that difference is measured against, not a second attempt
at it.
""")

assert centralized.CONDITION == "centralized"
assert compare.METRICS == ("campaign_recall", "recall_relative_to_ceiling")
assert [p["operating_point"] for p in isolated.operating_points(1)][0] == "f1"
print("signals printed; nothing above was computed from this session's output")
