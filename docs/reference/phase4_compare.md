# Phase 4: isolated vs fedavg vs +evidence vs centralized

Every contrast is a **paired difference over identical cells** -
per `(target, seed, institution)` for a per-institution reading,
per `(target, seed)` for the union and for anything compared
against centralized. A cell undefined on one side removes the
pair, not just its own side.

**No standard error is taken across institutions.** They are not
exchangeable - institution 0 deterministically holds the
dataset's largest bank - so each difference carries its median,
its range and the number of cells of each sign instead.

**The resolution floor: two campaigns.** Campaign recall is
`k / n_campaigns`, so one campaign is the smallest difference it
can express and the floor is two of them. Every row carries
`resolution_floor`, two campaigns in that row's own units,
computed from that row's own `n_campaigns` and ceiling rather
than held as a constant - the denominator runs 2 to 76 across
the twelve (eval_split, test_subset) slices, so one constant
would mean a different number of campaigns in each. A difference
flagged `below_resolution_floor` must not be written up as an
effect. Corroboration, not the definition: Phase 3's five-model
seed spread at centralized is 0.661-0.696 recall, which on test
is exactly two campaigns of 56.

**Where the floor cannot be cleared, the row is UNDECIDABLE and
carries no verdict.** A slice holding two campaigns can express
a difference of at most two campaigns, so the floor is its whole
range: every difference in it would be flagged below the floor
whatever any arm did, and a column of such flags reads as *no
effect* when the true statement is *no effect of the required
size is expressible here*. Such rows carry `floor_decidable`
false, a `floor_undecidable_reason`, and
`below_resolution_floor` **null**. They are excluded from every
below-floor count below. `max_expressible_difference` is on
every row so the comparison can be checked: it is 1.0 for
`campaign_recall` and `1 / oracle_recall` for
`recall_relative_to_ceiling`, which is above 1 where the oracle
does not reach everything - that ratio is not bounded by 1 off
the `oracle_reachable` subset.

## The floor verdict, and what each count is out of

```json
{
  "campaign_recall": {
    "rows": 4032,
    "with_floor": 4032,
    "decidable": 3696,
    "undecidable": 336,
    "below_floor": 1686,
    "at_or_above_floor": 2010,
    "undecidable_slices": [
      "stress/fully_observed"
    ],
    "denominator": "below_floor and at_or_above_floor are out of `decidable` and sum to it; `undecidable` rows (floor >= the largest difference the slice can express) carry no below_resolution_floor verdict and are in neither; rows without a floor at all are in `rows` only"
  },
  "recall_relative_to_ceiling": {
    "rows": 3696,
    "with_floor": 3696,
    "decidable": 3696,
    "undecidable": 0,
    "below_floor": 1730,
    "at_or_above_floor": 1966,
    "undecidable_slices": [],
    "denominator": "below_floor and at_or_above_floor are out of `decidable` and sum to it; `undecidable` rows (floor >= the largest difference the slice can express) carry no below_resolution_floor verdict and are in neither; rows without a floor at all are in `rows` only"
  }
}
```

Per-row `n_positive` / `n_zero` / `n_negative` are a different
denominator: the institution-cells inside one group, all of them,
including groups that came out undecidable - a direction is
expressible where a size is not.

## Checks that must hold before any difference is read

```json
{
  "ceilings_agree_across_conditions": {
    "n_ceiling_cells": {
      "fedavg": 1152,
      "isolated": 1152
    },
    "columns_checked": [
      "oracle_recall",
      "n_campaigns"
    ],
    "max_disagreement": 0.0
  },
  "union_ceiling_equals_centralized": {
    "compared": 144,
    "max_difference": 0.013157894736842146,
    "agrees": false
  }
}
```

## Primary points: `f1` and `total_10`, test, subset `all`

| contrast | baseline_condition | treatment_condition | question | visibility_target | seed | operating_point | eval_split | test_subset | unit | metric | n_pairs | mean_difference | median_difference | min_difference | max_difference | n_positive | n_zero | n_negative | n_f1_degenerate_baseline | n_f1_degenerate_treatment | baseline_mean | treatment_mean | floor_campaigns | resolution_floor | max_expressible_difference | floor_decidable | floor_undecidable_reason | below_resolution_floor | primary |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| centralized - fedavg | fedavg | centralized | how much of the centralized result is still out of reach for fedavg | 1.0 | 0 | f1 | test | all | union_vs_centralized | recall_relative_to_ceiling | 1 | 0.32 | 0.32 | 0.32 | 0.32 | 1 | 0 | 0 | nan | nan | 0.4599999999999999 | 0.7799999999999999 | 2 | 0.04 | 1.12 | True | None | False | True |
| centralized - fedavg | fedavg | centralized | how much of the centralized result is still out of reach for fedavg | 1.0 | 0 | total_10 | test | all | union_vs_centralized | recall_relative_to_ceiling | 1 | 0.38000000000000006 | 0.38000000000000006 | 0.38000000000000006 | 0.38000000000000006 | 1 | 0 | 0 | nan | nan | 0.3399999999999999 | 0.72 | 2 | 0.04 | 1.12 | True | None | False | True |
| centralized - fedavg | fedavg | centralized | how much of the centralized result is still out of reach for fedavg | 1.0 | 1 | f1 | test | all | union_vs_centralized | recall_relative_to_ceiling | 1 | 0.14 | 0.14 | 0.14 | 0.14 | 1 | 0 | 0 | nan | nan | 0.6399999999999999 | 0.7799999999999999 | 2 | 0.04 | 1.12 | True | None | False | True |
| centralized - fedavg | fedavg | centralized | how much of the centralized result is still out of reach for fedavg | 1.0 | 1 | total_10 | test | all | union_vs_centralized | recall_relative_to_ceiling | 1 | 0.26000000000000006 | 0.26000000000000006 | 0.26000000000000006 | 0.26000000000000006 | 1 | 0 | 0 | nan | nan | 0.4599999999999999 | 0.72 | 2 | 0.04 | 1.12 | True | None | False | True |
| centralized - fedavg | fedavg | centralized | how much of the centralized result is still out of reach for fedavg | 1.0 | 2 | f1 | test | all | union_vs_centralized | recall_relative_to_ceiling | 1 | 0.2599999999999999 | 0.2599999999999999 | 0.2599999999999999 | 0.2599999999999999 | 1 | 0 | 0 | nan | nan | 0.52 | 0.7799999999999999 | 2 | 0.04 | 1.12 | True | None | False | True |
| centralized - fedavg | fedavg | centralized | how much of the centralized result is still out of reach for fedavg | 1.0 | 2 | total_10 | test | all | union_vs_centralized | recall_relative_to_ceiling | 1 | 0.26000000000000006 | 0.26000000000000006 | 0.26000000000000006 | 0.26000000000000006 | 1 | 0 | 0 | nan | nan | 0.4599999999999999 | 0.72 | 2 | 0.04 | 1.12 | True | None | False | True |
| centralized - fedavg | fedavg | centralized | how much of the centralized result is still out of reach for fedavg | 0.75 | 0 | f1 | test | all | union_vs_centralized | recall_relative_to_ceiling | 1 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 1 | 0 | nan | nan | 0.7799999999999999 | 0.7799999999999999 | 2 | 0.04 | 1.12 | True | None | True | True |
| centralized - fedavg | fedavg | centralized | how much of the centralized result is still out of reach for fedavg | 0.75 | 0 | total_10 | test | all | union_vs_centralized | recall_relative_to_ceiling | 1 | 0.36 | 0.36 | 0.36 | 0.36 | 1 | 0 | 0 | nan | nan | 0.36 | 0.72 | 2 | 0.04 | 1.12 | True | None | False | True |
| centralized - fedavg | fedavg | centralized | how much of the centralized result is still out of reach for fedavg | 0.75 | 1 | f1 | test | all | union_vs_centralized | recall_relative_to_ceiling | 1 | 0.11999999999999988 | 0.11999999999999988 | 0.11999999999999988 | 0.11999999999999988 | 1 | 0 | 0 | nan | nan | 0.66 | 0.7799999999999999 | 2 | 0.04 | 1.12 | True | None | False | True |
| centralized - fedavg | fedavg | centralized | how much of the centralized result is still out of reach for fedavg | 0.75 | 1 | total_10 | test | all | union_vs_centralized | recall_relative_to_ceiling | 1 | 0.32000000000000006 | 0.32000000000000006 | 0.32000000000000006 | 0.32000000000000006 | 1 | 0 | 0 | nan | nan | 0.3999999999999999 | 0.72 | 2 | 0.04 | 1.12 | True | None | False | True |
| centralized - fedavg | fedavg | centralized | how much of the centralized result is still out of reach for fedavg | 0.75 | 2 | f1 | test | all | union_vs_centralized | recall_relative_to_ceiling | 1 | 0.05999999999999994 | 0.05999999999999994 | 0.05999999999999994 | 0.05999999999999994 | 1 | 0 | 0 | nan | nan | 0.72 | 0.7799999999999999 | 2 | 0.04 | 1.12 | True | None | False | True |
| centralized - fedavg | fedavg | centralized | how much of the centralized result is still out of reach for fedavg | 0.75 | 2 | total_10 | test | all | union_vs_centralized | recall_relative_to_ceiling | 1 | 0.44000000000000006 | 0.44000000000000006 | 0.44000000000000006 | 0.44000000000000006 | 1 | 0 | 0 | nan | nan | 0.2799999999999999 | 0.72 | 2 | 0.04 | 1.12 | True | None | False | True |
| centralized - fedavg | fedavg | centralized | how much of the centralized result is still out of reach for fedavg | 0.5 | 0 | f1 | test | all | union_vs_centralized | recall_relative_to_ceiling | 1 | 0.039999999999999925 | 0.039999999999999925 | 0.039999999999999925 | 0.039999999999999925 | 1 | 0 | 0 | nan | nan | 0.74 | 0.7799999999999999 | 2 | 0.04 | 1.12 | True | None | True | True |
| centralized - fedavg | fedavg | centralized | how much of the centralized result is still out of reach for fedavg | 0.5 | 0 | total_10 | test | all | union_vs_centralized | recall_relative_to_ceiling | 1 | 0.2800000000000001 | 0.2800000000000001 | 0.2800000000000001 | 0.2800000000000001 | 1 | 0 | 0 | nan | nan | 0.4399999999999999 | 0.72 | 2 | 0.04 | 1.12 | True | None | False | True |
| centralized - fedavg | fedavg | centralized | how much of the centralized result is still out of reach for fedavg | 0.5 | 1 | f1 | test | all | union_vs_centralized | recall_relative_to_ceiling | 1 | 0.07999999999999996 | 0.07999999999999996 | 0.07999999999999996 | 0.07999999999999996 | 1 | 0 | 0 | nan | nan | 0.7 | 0.7799999999999999 | 2 | 0.04 | 1.12 | True | None | False | True |
| centralized - fedavg | fedavg | centralized | how much of the centralized result is still out of reach for fedavg | 0.5 | 1 | total_10 | test | all | union_vs_centralized | recall_relative_to_ceiling | 1 | 0.44000000000000006 | 0.44000000000000006 | 0.44000000000000006 | 0.44000000000000006 | 1 | 0 | 0 | nan | nan | 0.2799999999999999 | 0.72 | 2 | 0.04 | 1.12 | True | None | False | True |
| centralized - fedavg | fedavg | centralized | how much of the centralized result is still out of reach for fedavg | 0.5 | 2 | f1 | test | all | union_vs_centralized | recall_relative_to_ceiling | 1 | 0.09999999999999998 | 0.09999999999999998 | 0.09999999999999998 | 0.09999999999999998 | 1 | 0 | 0 | nan | nan | 0.6799999999999999 | 0.7799999999999999 | 2 | 0.04 | 1.12 | True | None | False | True |
| centralized - fedavg | fedavg | centralized | how much of the centralized result is still out of reach for fedavg | 0.5 | 2 | total_10 | test | all | union_vs_centralized | recall_relative_to_ceiling | 1 | 0.32000000000000006 | 0.32000000000000006 | 0.32000000000000006 | 0.32000000000000006 | 1 | 0 | 0 | nan | nan | 0.3999999999999999 | 0.72 | 2 | 0.04 | 1.12 | True | None | False | True |
| centralized - fedavg | fedavg | centralized | how much of the centralized result is still out of reach for fedavg | 0.25 | 0 | f1 | test | all | union_vs_centralized | recall_relative_to_ceiling | 1 | 0.039999999999999925 | 0.039999999999999925 | 0.039999999999999925 | 0.039999999999999925 | 1 | 0 | 0 | nan | nan | 0.74 | 0.7799999999999999 | 2 | 0.04 | 1.12 | True | None | True | True |
| centralized - fedavg | fedavg | centralized | how much of the centralized result is still out of reach for fedavg | 0.25 | 0 | total_10 | test | all | union_vs_centralized | recall_relative_to_ceiling | 1 | 0.33999999999999997 | 0.33999999999999997 | 0.33999999999999997 | 0.33999999999999997 | 1 | 0 | 0 | nan | nan | 0.38 | 0.72 | 2 | 0.04 | 1.12 | True | None | False | True |
| centralized - fedavg | fedavg | centralized | how much of the centralized result is still out of reach for fedavg | 0.25 | 1 | f1 | test | all | union_vs_centralized | recall_relative_to_ceiling | 1 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 1 | 0 | nan | nan | 0.7799999999999999 | 0.7799999999999999 | 2 | 0.04 | 1.12 | True | None | True | True |
| centralized - fedavg | fedavg | centralized | how much of the centralized result is still out of reach for fedavg | 0.25 | 1 | total_10 | test | all | union_vs_centralized | recall_relative_to_ceiling | 1 | 0.42 | 0.42 | 0.42 | 0.42 | 1 | 0 | 0 | nan | nan | 0.3 | 0.72 | 2 | 0.04 | 1.12 | True | None | False | True |
| centralized - fedavg | fedavg | centralized | how much of the centralized result is still out of reach for fedavg | 0.25 | 2 | f1 | test | all | union_vs_centralized | recall_relative_to_ceiling | 1 | 0.09999999999999998 | 0.09999999999999998 | 0.09999999999999998 | 0.09999999999999998 | 1 | 0 | 0 | nan | nan | 0.6799999999999999 | 0.7799999999999999 | 2 | 0.04 | 1.12 | True | None | False | True |
| centralized - fedavg | fedavg | centralized | how much of the centralized result is still out of reach for fedavg | 0.25 | 2 | total_10 | test | all | union_vs_centralized | recall_relative_to_ceiling | 1 | 0.38000000000000006 | 0.38000000000000006 | 0.38000000000000006 | 0.38000000000000006 | 1 | 0 | 0 | nan | nan | 0.3399999999999999 | 0.72 | 2 | 0.04 | 1.12 | True | None | False | True |
| centralized - isolated | isolated | centralized | how much of the centralized result is still out of reach for isolated | 1.0 | 0 | f1 | test | all | union_vs_centralized | recall_relative_to_ceiling | 1 | 0.2799999999999999 | 0.2799999999999999 | 0.2799999999999999 | 0.2799999999999999 | 1 | 0 | 0 | nan | nan | 0.5 | 0.7799999999999999 | 2 | 0.04 | 1.12 | True | None | False | True |
| centralized - isolated | isolated | centralized | how much of the centralized result is still out of reach for isolated | 1.0 | 0 | total_10 | test | all | union_vs_centralized | recall_relative_to_ceiling | 1 | 0.21999999999999997 | 0.21999999999999997 | 0.21999999999999997 | 0.21999999999999997 | 1 | 0 | 0 | nan | nan | 0.5 | 0.72 | 2 | 0.04 | 1.12 | True | None | False | True |
| centralized - isolated | isolated | centralized | how much of the centralized result is still out of reach for isolated | 1.0 | 1 | f1 | test | all | union_vs_centralized | recall_relative_to_ceiling | 1 | 0.17999999999999994 | 0.17999999999999994 | 0.17999999999999994 | 0.17999999999999994 | 1 | 0 | 0 | nan | nan | 0.6 | 0.7799999999999999 | 2 | 0.04 | 1.12 | True | None | False | True |
| centralized - isolated | isolated | centralized | how much of the centralized result is still out of reach for isolated | 1.0 | 1 | total_10 | test | all | union_vs_centralized | recall_relative_to_ceiling | 1 | 0.26000000000000006 | 0.26000000000000006 | 0.26000000000000006 | 0.26000000000000006 | 1 | 0 | 0 | nan | nan | 0.4599999999999999 | 0.72 | 2 | 0.04 | 1.12 | True | None | False | True |
| centralized - isolated | isolated | centralized | how much of the centralized result is still out of reach for isolated | 1.0 | 2 | f1 | test | all | union_vs_centralized | recall_relative_to_ceiling | 1 | 0.14 | 0.14 | 0.14 | 0.14 | 1 | 0 | 0 | nan | nan | 0.6399999999999999 | 0.7799999999999999 | 2 | 0.04 | 1.12 | True | None | False | True |
| centralized - isolated | isolated | centralized | how much of the centralized result is still out of reach for isolated | 1.0 | 2 | total_10 | test | all | union_vs_centralized | recall_relative_to_ceiling | 1 | 0.33999999999999997 | 0.33999999999999997 | 0.33999999999999997 | 0.33999999999999997 | 1 | 0 | 0 | nan | nan | 0.38 | 0.72 | 2 | 0.04 | 1.12 | True | None | False | True |
| centralized - isolated | isolated | centralized | how much of the centralized result is still out of reach for isolated | 0.75 | 0 | f1 | test | all | union_vs_centralized | recall_relative_to_ceiling | 1 | 0.11999999999999988 | 0.11999999999999988 | 0.11999999999999988 | 0.11999999999999988 | 1 | 0 | 0 | nan | nan | 0.66 | 0.7799999999999999 | 2 | 0.04 | 1.12 | True | None | False | True |
| centralized - isolated | isolated | centralized | how much of the centralized result is still out of reach for isolated | 0.75 | 0 | total_10 | test | all | union_vs_centralized | recall_relative_to_ceiling | 1 | 0.21999999999999997 | 0.21999999999999997 | 0.21999999999999997 | 0.21999999999999997 | 1 | 0 | 0 | nan | nan | 0.5 | 0.72 | 2 | 0.04 | 1.12 | True | None | False | True |
| centralized - isolated | isolated | centralized | how much of the centralized result is still out of reach for isolated | 0.75 | 1 | f1 | test | all | union_vs_centralized | recall_relative_to_ceiling | 1 | 0.21999999999999997 | 0.21999999999999997 | 0.21999999999999997 | 0.21999999999999997 | 1 | 0 | 0 | nan | nan | 0.5599999999999999 | 0.7799999999999999 | 2 | 0.04 | 1.12 | True | None | False | True |
| centralized - isolated | isolated | centralized | how much of the centralized result is still out of reach for isolated | 0.75 | 1 | total_10 | test | all | union_vs_centralized | recall_relative_to_ceiling | 1 | 0.2800000000000001 | 0.2800000000000001 | 0.2800000000000001 | 0.2800000000000001 | 1 | 0 | 0 | nan | nan | 0.4399999999999999 | 0.72 | 2 | 0.04 | 1.12 | True | None | False | True |
| centralized - isolated | isolated | centralized | how much of the centralized result is still out of reach for isolated | 0.75 | 2 | f1 | test | all | union_vs_centralized | recall_relative_to_ceiling | 1 | 0.07999999999999996 | 0.07999999999999996 | 0.07999999999999996 | 0.07999999999999996 | 1 | 0 | 0 | nan | nan | 0.7 | 0.7799999999999999 | 2 | 0.04 | 1.12 | True | None | False | True |
| centralized - isolated | isolated | centralized | how much of the centralized result is still out of reach for isolated | 0.75 | 2 | total_10 | test | all | union_vs_centralized | recall_relative_to_ceiling | 1 | 0.2800000000000001 | 0.2800000000000001 | 0.2800000000000001 | 0.2800000000000001 | 1 | 0 | 0 | nan | nan | 0.4399999999999999 | 0.72 | 2 | 0.04 | 1.12 | True | None | False | True |
| centralized - isolated | isolated | centralized | how much of the centralized result is still out of reach for isolated | 0.5 | 0 | f1 | test | all | union_vs_centralized | recall_relative_to_ceiling | 1 | 0.15999999999999992 | 0.15999999999999992 | 0.15999999999999992 | 0.15999999999999992 | 1 | 0 | 0 | nan | nan | 0.62 | 0.7799999999999999 | 2 | 0.04 | 1.12 | True | None | False | True |
| centralized - isolated | isolated | centralized | how much of the centralized result is still out of reach for isolated | 0.5 | 0 | total_10 | test | all | union_vs_centralized | recall_relative_to_ceiling | 1 | 0.26000000000000006 | 0.26000000000000006 | 0.26000000000000006 | 0.26000000000000006 | 1 | 0 | 0 | nan | nan | 0.4599999999999999 | 0.72 | 2 | 0.04 | 1.12 | True | None | False | True |
| centralized - isolated | isolated | centralized | how much of the centralized result is still out of reach for isolated | 0.5 | 1 | f1 | test | all | union_vs_centralized | recall_relative_to_ceiling | 1 | 0.09999999999999998 | 0.09999999999999998 | 0.09999999999999998 | 0.09999999999999998 | 1 | 0 | 0 | nan | nan | 0.6799999999999999 | 0.7799999999999999 | 2 | 0.04 | 1.12 | True | None | False | True |
| centralized - isolated | isolated | centralized | how much of the centralized result is still out of reach for isolated | 0.5 | 1 | total_10 | test | all | union_vs_centralized | recall_relative_to_ceiling | 1 | 0.4000000000000001 | 0.4000000000000001 | 0.4000000000000001 | 0.4000000000000001 | 1 | 0 | 0 | nan | nan | 0.3199999999999999 | 0.72 | 2 | 0.04 | 1.12 | True | None | False | True |
| centralized - isolated | isolated | centralized | how much of the centralized result is still out of reach for isolated | 0.5 | 2 | f1 | test | all | union_vs_centralized | recall_relative_to_ceiling | 1 | 0.19999999999999984 | 0.19999999999999984 | 0.19999999999999984 | 0.19999999999999984 | 1 | 0 | 0 | nan | nan | 0.5800000000000001 | 0.7799999999999999 | 2 | 0.04 | 1.12 | True | None | False | True |
| centralized - isolated | isolated | centralized | how much of the centralized result is still out of reach for isolated | 0.5 | 2 | total_10 | test | all | union_vs_centralized | recall_relative_to_ceiling | 1 | 0.42 | 0.42 | 0.42 | 0.42 | 1 | 0 | 0 | nan | nan | 0.3 | 0.72 | 2 | 0.04 | 1.12 | True | None | False | True |
| centralized - isolated | isolated | centralized | how much of the centralized result is still out of reach for isolated | 0.25 | 0 | f1 | test | all | union_vs_centralized | recall_relative_to_ceiling | 1 | 0.11999999999999988 | 0.11999999999999988 | 0.11999999999999988 | 0.11999999999999988 | 1 | 0 | 0 | nan | nan | 0.66 | 0.7799999999999999 | 2 | 0.04 | 1.12 | True | None | False | True |
| centralized - isolated | isolated | centralized | how much of the centralized result is still out of reach for isolated | 0.25 | 0 | total_10 | test | all | union_vs_centralized | recall_relative_to_ceiling | 1 | 0.33999999999999997 | 0.33999999999999997 | 0.33999999999999997 | 0.33999999999999997 | 1 | 0 | 0 | nan | nan | 0.38 | 0.72 | 2 | 0.04 | 1.12 | True | None | False | True |
| centralized - isolated | isolated | centralized | how much of the centralized result is still out of reach for isolated | 0.25 | 1 | f1 | test | all | union_vs_centralized | recall_relative_to_ceiling | 1 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 1 | 0 | nan | nan | 0.7799999999999999 | 0.7799999999999999 | 2 | 0.04 | 1.12 | True | None | True | True |
| centralized - isolated | isolated | centralized | how much of the centralized result is still out of reach for isolated | 0.25 | 1 | total_10 | test | all | union_vs_centralized | recall_relative_to_ceiling | 1 | 0.2800000000000001 | 0.2800000000000001 | 0.2800000000000001 | 0.2800000000000001 | 1 | 0 | 0 | nan | nan | 0.4399999999999999 | 0.72 | 2 | 0.04 | 1.12 | True | None | False | True |
| centralized - isolated | isolated | centralized | how much of the centralized result is still out of reach for isolated | 0.25 | 2 | f1 | test | all | union_vs_centralized | recall_relative_to_ceiling | 1 | 0.19999999999999984 | 0.19999999999999984 | 0.19999999999999984 | 0.19999999999999984 | 1 | 0 | 0 | nan | nan | 0.5800000000000001 | 0.7799999999999999 | 2 | 0.04 | 1.12 | True | None | False | True |
| centralized - isolated | isolated | centralized | how much of the centralized result is still out of reach for isolated | 0.25 | 2 | total_10 | test | all | union_vs_centralized | recall_relative_to_ceiling | 1 | 0.4000000000000001 | 0.4000000000000001 | 0.4000000000000001 | 0.4000000000000001 | 1 | 0 | 0 | nan | nan | 0.3199999999999999 | 0.72 | 2 | 0.04 | 1.12 | True | None | False | True |
| fedavg - isolated | isolated | fedavg | what does sharing MODEL KNOWLEDGE buy, at unchanged visibility | 1.0 | 0 | f1 | test | all | per_institution | recall_relative_to_ceiling | 7 | 0.027182539682539666 | 0.111111111111111 | -0.5 | 0.3333333333333333 | 4 | 1 | 2 | 1.0 | 0.0 | 0.3055194805194805 | 0.33270202020202017 | 2 | 0.1946248196248197 | 5.449494949494951 | True | None | True | True |
| fedavg - isolated | isolated | fedavg | what does sharing MODEL KNOWLEDGE buy, at unchanged visibility | 1.0 | 0 | total_10 | test | all | per_institution | recall_relative_to_ceiling | 8 | -0.04162157287157287 | -0.04545454545454545 | -0.40000000000000013 | 0.2857142857142857 | 2 | 2 | 4 | 2.0 | 1.0 | 0.26382350288600287 | 0.22220193001443 | 2 | 0.20601100288600294 | 5.768308080808082 | True | None | True | True |
| fedavg - isolated | isolated | fedavg | what does sharing MODEL KNOWLEDGE buy, at unchanged visibility | 1.0 | 1 | f1 | test | all | per_institution | recall_relative_to_ceiling | 8 | 0.06304390054390055 | 0.10555555555555561 | -0.4666666666666668 | 0.3333333333333333 | 5 | 2 | 1 | 1.0 | 1.0 | 0.3692696192696192 | 0.43231351981351973 | 2 | 0.20306915306915313 | 5.685936285936288 | True | None | True | True |
| fedavg - isolated | isolated | fedavg | what does sharing MODEL KNOWLEDGE buy, at unchanged visibility | 1.0 | 1 | total_10 | test | all | per_institution | recall_relative_to_ceiling | 8 | 0.034615384615384596 | 0.03846153846153845 | -0.4666666666666668 | 0.30000000000000004 | 4 | 3 | 1 | 1.0 | 1.0 | 0.2603729603729603 | 0.2949883449883449 | 2 | 0.20306915306915313 | 5.685936285936288 | True | None | True | True |
| fedavg - isolated | isolated | fedavg | what does sharing MODEL KNOWLEDGE buy, at unchanged visibility | 1.0 | 2 | f1 | test | all | per_institution | recall_relative_to_ceiling | 7 | -0.08780743066457355 | -0.13333333333333341 | -0.3076923076923077 | 0.1999999999999999 | 1 | 2 | 4 | 1.0 | 1.0 | 0.45191950906236616 | 0.3641120783977926 | 2 | 0.19918177061034203 | 5.577089577089579 | True | None | True | True |
| fedavg - isolated | isolated | fedavg | what does sharing MODEL KNOWLEDGE buy, at unchanged visibility | 1.0 | 2 | total_10 | test | all | per_institution | recall_relative_to_ceiling | 8 | 0.006893106893106876 | 0.0 | -0.5714285714285714 | 0.3846153846153846 | 3 | 3 | 2 | 2.0 | 2.0 | 0.23828671328671325 | 0.24517982017982012 | 2 | 0.20999833499833503 | 5.879953379953381 | True | None | True | True |
| fedavg - isolated | isolated | fedavg | what does sharing MODEL KNOWLEDGE buy, at unchanged visibility | 0.75 | 0 | f1 | test | all | per_institution | recall_relative_to_ceiling | 8 | 0.046459307600611933 | 0.06818181818181815 | -0.24999999999999994 | 0.34782608695652184 | 5 | 0 | 3 | 0.0 | 0.0 | 0.3877891130608522 | 0.4342484206614641 | 2 | 0.10362125796908407 | 2.9013952231343545 | True | None | True | True |
| fedavg - isolated | isolated | fedavg | what does sharing MODEL KNOWLEDGE buy, at unchanged visibility | 0.75 | 0 | total_10 | test | all | per_institution | recall_relative_to_ceiling | 8 | -0.08583726056552142 | -0.050000000000000044 | -0.35000000000000003 | 0.1304347826086957 | 2 | 2 | 4 | 0.0 | 0.0 | 0.21998406183188787 | 0.13414680126636644 | 2 | 0.10362125796908407 | 2.9013952231343545 | True | None | True | True |
| fedavg - isolated | isolated | fedavg | what does sharing MODEL KNOWLEDGE buy, at unchanged visibility | 0.75 | 1 | f1 | test | all | per_institution | recall_relative_to_ceiling | 8 | 0.06600686411541672 | 0.044642857142857095 | -0.10526315789473689 | 0.2692307692307693 | 5 | 1 | 2 | 0.0 | 0.0 | 0.3011633651436283 | 0.36717022925904497 | 2 | 0.09901335871730609 | 2.7723740440845708 | True | None | True | True |
| fedavg - isolated | isolated | fedavg | what does sharing MODEL KNOWLEDGE buy, at unchanged visibility | 0.75 | 1 | total_10 | test | all | per_institution | recall_relative_to_ceiling | 8 | -0.003477343197737952 | 0.019230769230769197 | -0.21052631578947373 | 0.1428571428571428 | 4 | 1 | 3 | 0.0 | 0.0 | 0.16405095270226847 | 0.1605736095045305 | 2 | 0.09901335871730609 | 2.7723740440845708 | True | None | True | True |
| fedavg - isolated | isolated | fedavg | what does sharing MODEL KNOWLEDGE buy, at unchanged visibility | 0.75 | 2 | f1 | test | all | per_institution | recall_relative_to_ceiling | 8 | -0.02573023293131989 | 0.0 | -0.18181818181818182 | 0.1111111111111111 | 3 | 2 | 3 | 0.0 | 0.0 | 0.334718514825612 | 0.3089882818942921 | 2 | 0.10608729683218175 | 2.9704443113010894 | True | None | True | True |
| fedavg - isolated | isolated | fedavg | what does sharing MODEL KNOWLEDGE buy, at unchanged visibility | 0.75 | 2 | total_10 | test | all | per_institution | recall_relative_to_ceiling | 8 | -0.05247899390322665 | -0.05 | -0.2083333333333333 | 0.08695652173913039 | 2 | 2 | 4 | 0.0 | 0.0 | 0.14422326128688018 | 0.09174426738365353 | 2 | 0.10608729683218175 | 2.9704443113010894 | True | None | True | True |
| fedavg - isolated | isolated | fedavg | what does sharing MODEL KNOWLEDGE buy, at unchanged visibility | 0.5 | 0 | f1 | test | all | per_institution | recall_relative_to_ceiling | 8 | 0.07715722495894911 | 0.09339080459770116 | -0.25 | 0.24999999999999992 | 6 | 1 | 1 | 0.0 | 0.0 | 0.28571291735084836 | 0.3628701423097974 | 2 | 0.08774767378215655 | 2.4569348659003833 | True | None | True | True |
| fedavg - isolated | isolated | fedavg | what does sharing MODEL KNOWLEDGE buy, at unchanged visibility | 0.5 | 0 | total_10 | test | all | per_institution | recall_relative_to_ceiling | 8 | -0.013958333333333347 | 0.0 | -0.2916666666666667 | 0.25 | 2 | 4 | 2 | 0.0 | 0.0 | 0.17305487137383688 | 0.15909653804050353 | 2 | 0.08774767378215655 | 2.4569348659003833 | True | None | True | True |
| fedavg - isolated | isolated | fedavg | what does sharing MODEL KNOWLEDGE buy, at unchanged visibility | 0.5 | 1 | f1 | test | all | per_institution | recall_relative_to_ceiling | 8 | 0.08118367766924642 | 0.054985337243401766 | -0.1666666666666667 | 0.4166666666666667 | 5 | 0 | 3 | 0.0 | 0.0 | 0.28925627852622754 | 0.370439956195474 | 2 | 0.09442136468982819 | 2.643798211315189 | True | None | True | True |
| fedavg - isolated | isolated | fedavg | what does sharing MODEL KNOWLEDGE buy, at unchanged visibility | 0.5 | 1 | total_10 | test | all | per_institution | recall_relative_to_ceiling | 8 | -0.006027294837778722 | 0.0 | -0.1111111111111111 | 0.064516129032258 | 3 | 3 | 2 | 0.0 | 0.0 | 0.12082564365459098 | 0.11479834881681227 | 2 | 0.09442136468982819 | 2.643798211315189 | True | None | True | True |
| fedavg - isolated | isolated | fedavg | what does sharing MODEL KNOWLEDGE buy, at unchanged visibility | 0.5 | 2 | f1 | test | all | per_institution | recall_relative_to_ceiling | 8 | 0.041492238586060104 | 0.02631578947368425 | -0.17391304347826086 | 0.33333333333333337 | 4 | 2 | 2 | 0.0 | 0.0 | 0.2677837227079217 | 0.3092759612939818 | 2 | 0.08831877049554396 | 2.472925573875231 | True | None | True | True |
| fedavg - isolated | isolated | fedavg | what does sharing MODEL KNOWLEDGE buy, at unchanged visibility | 0.5 | 2 | total_10 | test | all | per_institution | recall_relative_to_ceiling | 8 | 0.035404511953425 | 0.019230769230769253 | -0.0500000000000001 | 0.2083333333333334 | 4 | 2 | 2 | 0.0 | 0.0 | 0.09526949399232003 | 0.13067400594574502 | 2 | 0.08831877049554396 | 2.472925573875231 | True | None | True | True |
| fedavg - isolated | isolated | fedavg | what does sharing MODEL KNOWLEDGE buy, at unchanged visibility | 0.25 | 0 | f1 | test | all | per_institution | recall_relative_to_ceiling | 8 | 0.0497564935064935 | 0.0617391304347826 | -0.08000000000000013 | 0.2400000000000001 | 5 | 0 | 3 | 0.0 | 0.0 | 0.30923630717108974 | 0.3589928006775832 | 2 | 0.08203133822699041 | 2.2968774703557315 | True | None | True | True |
| fedavg - isolated | isolated | fedavg | what does sharing MODEL KNOWLEDGE buy, at unchanged visibility | 0.25 | 0 | total_10 | test | all | per_institution | recall_relative_to_ceiling | 8 | -0.01208356860530774 | -0.0017391304347825973 | -0.24000000000000002 | 0.16 | 4 | 0 | 4 | 0.0 | 0.0 | 0.14120341614906826 | 0.12911984754376055 | 2 | 0.08203133822699041 | 2.2968774703557315 | True | None | True | True |
| fedavg - isolated | isolated | fedavg | what does sharing MODEL KNOWLEDGE buy, at unchanged visibility | 0.25 | 1 | f1 | test | all | per_institution | recall_relative_to_ceiling | 8 | 0.07598454785954784 | -0.018518518518518517 | -0.06666666666666668 | 0.33333333333333326 | 3 | 1 | 4 | 0.0 | 0.0 | 0.31710407647907646 | 0.39308862433862435 | 2 | 0.08599987974987976 | 2.4079966329966327 | True | None | True | True |
| fedavg - isolated | isolated | fedavg | what does sharing MODEL KNOWLEDGE buy, at unchanged visibility | 0.25 | 1 | total_10 | test | all | per_institution | recall_relative_to_ceiling | 8 | -0.042784992784992794 | -0.02272727272727275 | -0.22222222222222227 | 0.1111111111111111 | 3 | 1 | 4 | 0.0 | 0.0 | 0.1504389129389129 | 0.1076539201539201 | 2 | 0.08599987974987976 | 2.4079966329966327 | True | None | True | True |
| fedavg - isolated | isolated | fedavg | what does sharing MODEL KNOWLEDGE buy, at unchanged visibility | 0.25 | 2 | f1 | test | all | per_institution | recall_relative_to_ceiling | 8 | 0.07050526819923372 | 0.05555555555555558 | -0.125 | 0.28 | 4 | 3 | 1 | 0.0 | 0.0 | 0.24604709955628246 | 0.3165523677555161 | 2 | 0.08139938237951733 | 2.279182706626485 | True | None | True | True |
| fedavg - isolated | isolated | fedavg | what does sharing MODEL KNOWLEDGE buy, at unchanged visibility | 0.25 | 2 | total_10 | test | all | per_institution | recall_relative_to_ceiling | 8 | 0.007061469265367323 | 0.0 | -0.0869565217391304 | 0.10344827586206899 | 2 | 5 | 1 | 0.0 | 0.0 | 0.09287607458896809 | 0.09993754385433541 | 2 | 0.08139938237951733 | 2.279182706626485 | True | None | True | True |
| fedavg - isolated | isolated | fedavg | what does sharing MODEL KNOWLEDGE buy, at unchanged visibility | 1.0 | 0 | f1 | test | all | union | recall_relative_to_ceiling | 1 | -0.04000000000000009 | -0.04000000000000009 | -0.04000000000000009 | -0.04000000000000009 | 0 | 0 | 1 | nan | nan | 0.5 | 0.4599999999999999 | 2 | 0.04 | 1.12 | True | None | False | True |
| fedavg - isolated | isolated | fedavg | what does sharing MODEL KNOWLEDGE buy, at unchanged visibility | 1.0 | 0 | total_10 | test | all | union | recall_relative_to_ceiling | 1 | -0.1600000000000001 | -0.1600000000000001 | -0.1600000000000001 | -0.1600000000000001 | 0 | 0 | 1 | nan | nan | 0.5 | 0.3399999999999999 | 2 | 0.04 | 1.12 | True | None | False | True |
| fedavg - isolated | isolated | fedavg | what does sharing MODEL KNOWLEDGE buy, at unchanged visibility | 1.0 | 1 | f1 | test | all | union | recall_relative_to_ceiling | 1 | 0.039999999999999925 | 0.039999999999999925 | 0.039999999999999925 | 0.039999999999999925 | 1 | 0 | 0 | nan | nan | 0.6 | 0.6399999999999999 | 2 | 0.04 | 1.12 | True | None | True | True |
| fedavg - isolated | isolated | fedavg | what does sharing MODEL KNOWLEDGE buy, at unchanged visibility | 1.0 | 1 | total_10 | test | all | union | recall_relative_to_ceiling | 1 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 1 | 0 | nan | nan | 0.4599999999999999 | 0.4599999999999999 | 2 | 0.04 | 1.12 | True | None | True | True |
| fedavg - isolated | isolated | fedavg | what does sharing MODEL KNOWLEDGE buy, at unchanged visibility | 1.0 | 2 | f1 | test | all | union | recall_relative_to_ceiling | 1 | -0.11999999999999988 | -0.11999999999999988 | -0.11999999999999988 | -0.11999999999999988 | 0 | 0 | 1 | nan | nan | 0.6399999999999999 | 0.52 | 2 | 0.04 | 1.12 | True | None | False | True |
| fedavg - isolated | isolated | fedavg | what does sharing MODEL KNOWLEDGE buy, at unchanged visibility | 1.0 | 2 | total_10 | test | all | union | recall_relative_to_ceiling | 1 | 0.0799999999999999 | 0.0799999999999999 | 0.0799999999999999 | 0.0799999999999999 | 1 | 0 | 0 | nan | nan | 0.38 | 0.4599999999999999 | 2 | 0.04 | 1.12 | True | None | False | True |
| fedavg - isolated | isolated | fedavg | what does sharing MODEL KNOWLEDGE buy, at unchanged visibility | 0.75 | 0 | f1 | test | all | union | recall_relative_to_ceiling | 1 | 0.11999999999999988 | 0.11999999999999988 | 0.11999999999999988 | 0.11999999999999988 | 1 | 0 | 0 | nan | nan | 0.66 | 0.7799999999999999 | 2 | 0.04 | 1.12 | True | None | False | True |
| fedavg - isolated | isolated | fedavg | what does sharing MODEL KNOWLEDGE buy, at unchanged visibility | 0.75 | 0 | total_10 | test | all | union | recall_relative_to_ceiling | 1 | -0.14 | -0.14 | -0.14 | -0.14 | 0 | 0 | 1 | nan | nan | 0.5 | 0.36 | 2 | 0.04 | 1.12 | True | None | False | True |
| fedavg - isolated | isolated | fedavg | what does sharing MODEL KNOWLEDGE buy, at unchanged visibility | 0.75 | 1 | f1 | test | all | union | recall_relative_to_ceiling | 1 | 0.10000000000000009 | 0.10000000000000009 | 0.10000000000000009 | 0.10000000000000009 | 1 | 0 | 0 | nan | nan | 0.5599999999999999 | 0.66 | 2 | 0.04 | 1.12 | True | None | False | True |
| fedavg - isolated | isolated | fedavg | what does sharing MODEL KNOWLEDGE buy, at unchanged visibility | 0.75 | 1 | total_10 | test | all | union | recall_relative_to_ceiling | 1 | -0.03999999999999998 | -0.03999999999999998 | -0.03999999999999998 | -0.03999999999999998 | 0 | 0 | 1 | nan | nan | 0.4399999999999999 | 0.3999999999999999 | 2 | 0.04 | 1.12 | True | None | True | True |
| fedavg - isolated | isolated | fedavg | what does sharing MODEL KNOWLEDGE buy, at unchanged visibility | 0.75 | 2 | f1 | test | all | union | recall_relative_to_ceiling | 1 | 0.020000000000000018 | 0.020000000000000018 | 0.020000000000000018 | 0.020000000000000018 | 1 | 0 | 0 | nan | nan | 0.7 | 0.72 | 2 | 0.04 | 1.12 | True | None | True | True |
| fedavg - isolated | isolated | fedavg | what does sharing MODEL KNOWLEDGE buy, at unchanged visibility | 0.75 | 2 | total_10 | test | all | union | recall_relative_to_ceiling | 1 | -0.15999999999999998 | -0.15999999999999998 | -0.15999999999999998 | -0.15999999999999998 | 0 | 0 | 1 | nan | nan | 0.4399999999999999 | 0.2799999999999999 | 2 | 0.04 | 1.12 | True | None | False | True |
| fedavg - isolated | isolated | fedavg | what does sharing MODEL KNOWLEDGE buy, at unchanged visibility | 0.5 | 0 | f1 | test | all | union | recall_relative_to_ceiling | 1 | 0.12 | 0.12 | 0.12 | 0.12 | 1 | 0 | 0 | nan | nan | 0.62 | 0.74 | 2 | 0.04 | 1.12 | True | None | False | True |
| fedavg - isolated | isolated | fedavg | what does sharing MODEL KNOWLEDGE buy, at unchanged visibility | 0.5 | 0 | total_10 | test | all | union | recall_relative_to_ceiling | 1 | -0.020000000000000018 | -0.020000000000000018 | -0.020000000000000018 | -0.020000000000000018 | 0 | 0 | 1 | nan | nan | 0.4599999999999999 | 0.4399999999999999 | 2 | 0.04 | 1.12 | True | None | True | True |
| fedavg - isolated | isolated | fedavg | what does sharing MODEL KNOWLEDGE buy, at unchanged visibility | 0.5 | 1 | f1 | test | all | union | recall_relative_to_ceiling | 1 | 0.020000000000000018 | 0.020000000000000018 | 0.020000000000000018 | 0.020000000000000018 | 1 | 0 | 0 | nan | nan | 0.6799999999999999 | 0.7 | 2 | 0.04 | 1.12 | True | None | True | True |
| fedavg - isolated | isolated | fedavg | what does sharing MODEL KNOWLEDGE buy, at unchanged visibility | 0.5 | 1 | total_10 | test | all | union | recall_relative_to_ceiling | 1 | -0.03999999999999998 | -0.03999999999999998 | -0.03999999999999998 | -0.03999999999999998 | 0 | 0 | 1 | nan | nan | 0.3199999999999999 | 0.2799999999999999 | 2 | 0.04 | 1.12 | True | None | True | True |
| fedavg - isolated | isolated | fedavg | what does sharing MODEL KNOWLEDGE buy, at unchanged visibility | 0.5 | 2 | f1 | test | all | union | recall_relative_to_ceiling | 1 | 0.09999999999999987 | 0.09999999999999987 | 0.09999999999999987 | 0.09999999999999987 | 1 | 0 | 0 | nan | nan | 0.5800000000000001 | 0.6799999999999999 | 2 | 0.04 | 1.12 | True | None | False | True |
| fedavg - isolated | isolated | fedavg | what does sharing MODEL KNOWLEDGE buy, at unchanged visibility | 0.5 | 2 | total_10 | test | all | union | recall_relative_to_ceiling | 1 | 0.09999999999999992 | 0.09999999999999992 | 0.09999999999999992 | 0.09999999999999992 | 1 | 0 | 0 | nan | nan | 0.3 | 0.3999999999999999 | 2 | 0.04 | 1.12 | True | None | False | True |
| fedavg - isolated | isolated | fedavg | what does sharing MODEL KNOWLEDGE buy, at unchanged visibility | 0.25 | 0 | f1 | test | all | union | recall_relative_to_ceiling | 1 | 0.07999999999999996 | 0.07999999999999996 | 0.07999999999999996 | 0.07999999999999996 | 1 | 0 | 0 | nan | nan | 0.66 | 0.74 | 2 | 0.04 | 1.12 | True | None | False | True |
| fedavg - isolated | isolated | fedavg | what does sharing MODEL KNOWLEDGE buy, at unchanged visibility | 0.25 | 0 | total_10 | test | all | union | recall_relative_to_ceiling | 1 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 1 | 0 | nan | nan | 0.38 | 0.38 | 2 | 0.04 | 1.12 | True | None | True | True |
| fedavg - isolated | isolated | fedavg | what does sharing MODEL KNOWLEDGE buy, at unchanged visibility | 0.25 | 1 | f1 | test | all | union | recall_relative_to_ceiling | 1 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 1 | 0 | nan | nan | 0.7799999999999999 | 0.7799999999999999 | 2 | 0.04 | 1.12 | True | None | True | True |
| fedavg - isolated | isolated | fedavg | what does sharing MODEL KNOWLEDGE buy, at unchanged visibility | 0.25 | 1 | total_10 | test | all | union | recall_relative_to_ceiling | 1 | -0.1399999999999999 | -0.1399999999999999 | -0.1399999999999999 | -0.1399999999999999 | 0 | 0 | 1 | nan | nan | 0.4399999999999999 | 0.3 | 2 | 0.04 | 1.12 | True | None | False | True |
| fedavg - isolated | isolated | fedavg | what does sharing MODEL KNOWLEDGE buy, at unchanged visibility | 0.25 | 2 | f1 | test | all | union | recall_relative_to_ceiling | 1 | 0.09999999999999987 | 0.09999999999999987 | 0.09999999999999987 | 0.09999999999999987 | 1 | 0 | 0 | nan | nan | 0.5800000000000001 | 0.6799999999999999 | 2 | 0.04 | 1.12 | True | None | False | True |
| fedavg - isolated | isolated | fedavg | what does sharing MODEL KNOWLEDGE buy, at unchanged visibility | 0.25 | 2 | total_10 | test | all | union | recall_relative_to_ceiling | 1 | 0.020000000000000018 | 0.020000000000000018 | 0.020000000000000018 | 0.020000000000000018 | 1 | 0 | 0 | nan | nan | 0.3199999999999999 | 0.3399999999999999 | 2 | 0.04 | 1.12 | True | None | True | True |

## Contrasts skipped, and why

```json
[
  {
    "name": "evidence - isolated",
    "baseline": "isolated",
    "treatment": "evidence",
    "question": "what does sharing BOUNDARY EVIDENCE buy, own model (4.3a vs 4.1)",
    "reason": "one arm not present"
  },
  {
    "name": "fedavg_evidence - fedavg",
    "baseline": "fedavg",
    "treatment": "fedavg_evidence",
    "question": "what does boundary evidence buy UNDER federation (4.3b vs 4.2)",
    "reason": "one arm not present"
  },
  {
    "name": "fedavg_evidence - isolated",
    "baseline": "isolated",
    "treatment": "fedavg_evidence",
    "question": "both mechanisms together, against the floor",
    "reason": "one arm not present"
  },
  {
    "name": "fedavg_evidence - evidence",
    "baseline": "evidence",
    "treatment": "fedavg_evidence",
    "question": "does score averaging still add anything once evidence is shared",
    "reason": "one arm not present"
  }
]
```

## Timing

| Step | Seconds | Memory | True peak |
|---|---:|---:|---|
| compare conditions | 9.3 | 151 MB | yes |
