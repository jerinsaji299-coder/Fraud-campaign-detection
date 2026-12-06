# Stage 4.4: centralized, inside the Phase 4 cell grid

Model-seed policy **matched_seed0** -> model seed(s) [0].

**THIS IS A RETRAIN.** Phase 3's centralized booster was not available, so it was refit here from the same configuration and model seed. The reproduction check below is what decides whether the refit reproduces Phase 3's number; a deviation under two campaigns cannot be attributed, because no record of Phase 3's thread count exists.

```json
{
  "0": "RETRAINED in this session: phase 3's booster was not available"
}
```

**Phase 4 studies fragmentation, not model seed.** Every
federated booster is model seed 0, so the comparator must be
model seed 0 or the contrast carries a model-seed difference
inside it. Phase 3's headline 0.679 / 0.760 is the mean over its
FIVE model seeds and is a different summary of the same
experiment, not a disagreement with this one.

Evaluated as the `K = 1` case through a degenerate assignment,
so `total_B` and `per_inst_B` coincide by definition and every
other rule is the one the federated arms were measured by. One
detection run per model seed, replicated across the cells, with
`replicated_from_model_seed` and `n_independent_runs` on every
row so twelve cells cannot be read as twelve measurements.

## Reproduction check against Phase 3

```json
{
  "per_seed": [
    {
      "model_seed": 0,
      "measured": {
        "campaign_recall": 0.6964285714285714,
        "relative": 0.7799999999999999,
        "oracle_recall": 0.8928571428571429,
        "tau": 0.99
      },
      "phase3_recorded": {
        "campaign_recall": 0.6964285714285714,
        "relative": 0.78,
        "n_detected": 39
      },
      "recall_matches": true,
      "ceiling_matches": true
    }
  ],
  "measured_mean_recall": 0.6964285714285714,
  "phase3_mean_over_these_seeds": {
    "model_seeds": [
      0
    ],
    "campaign_recall": 0.6964285714285714,
    "relative": 0.78,
    "oracle_recall": 0.8928571428571429
  },
  "phase3_headline": {
    "campaign_recall": 0.6785714285714286,
    "relative": 0.76
  },
  "headline_is_five_seed_mean": true
}
```

## Timing

| Step | Seconds | Memory | True peak |
|---|---:|---:|---|
| build pipeline | 31.0 | 3,172 MB | yes |
| train centralized L48 s0 | 351.4 | 12,548 MB | yes |
| evaluate centralized | 489.9 | 12,548 MB | yes |
