"""Fi - the headline, the provenance, and what the new contrasts say.

Two things this cell is careful about. The `fedavg - isolated` contrasts must
come back UNCHANGED - this run recomputed them, and if they moved, the
comparison is not a function of its inputs. And the centralized rows are
single cells, `n_pairs = 1`, so their spread columns are degenerate by
construction and must not be read as dispersion.
"""
from __future__ import annotations

import json

import pandas as pd

from paths import OUT, REF

pd.set_option("display.width", 220)

prov = json.loads((OUT / "phase4_compare.json").read_text(encoding="utf-8"))
rows = pd.read_csv(OUT / "phase4_compare.csv")

print("=" * 78)
print("1. THE 4.2 CONTRASTS MUST NOT HAVE MOVED")
print("=" * 78)
old_path = REF / "phase4_compare.csv"
if old_path.exists():
    old = pd.read_csv(old_path)
    keys = ["contrast", "unit", "metric", "visibility_target", "seed",
            "operating_point", "eval_split", "test_subset"]
    old_fed = old[old.contrast == "fedavg - isolated"]
    new_fed = rows[rows.contrast == "fedavg - isolated"]
    merged = old_fed.merge(new_fed, on=keys, suffixes=("_old", "_new"))
    moved = int((merged.mean_difference_old.round(12)
                 != merged.mean_difference_new.round(12)).sum())
    print(f"  committed rows {len(old_fed)}, this run {len(new_fed)}, "
          f"paired {len(merged)}, moved {moved}")
    if len(merged) != len(old_fed) or moved:
        raise SystemExit(
            "STOP - re-running compare-conditions changed the 4.2 - 4.1 "
            f"differences in {moved} rows (and paired {len(merged)} of "
            f"{len(old_fed)}). The same inputs must give the same contrasts; "
            "if they do not, the comparison is not a function of its inputs "
            "and neither the old numbers nor the new ones can be trusted."
        )
    print("  identical - the centralized arm was ADDED, nothing was changed")
else:
    print("  (no committed comparison in the clone to compare against)")

print()
print("=" * 78)
print("2. PROVENANCE, against what Fe pre-registered")
print("=" * 78)
for row in prov.get("provenance", []):
    print(f"  {row['contrast']} [{row['unit']}]: grid {row['cells_in_grid']}, "
          f"compared {row['pairs_compared']}, dropped "
          f"{row['pairs_dropped_undefined_on_one_side']}, "
          f"denominators {row.get('denominator_disagreement')}")
print("\n  checks:")
print(json.dumps(prov.get("checks", {}), indent=2, default=str)[:1500])
print("\n  skipped:", [r["name"] for r in prov.get("skipped", [])])
print("  floor verdicts:")
print(json.dumps(prov.get("floor_decision_counts", {}), indent=2,
                 default=str)[:1200])

print()
print("=" * 78)
print("3. THE NEW CONTRASTS - centralized against each arm's UNION")
print("=" * 78)
new = rows[rows.contrast.str.startswith("centralized")]
print(f"  rows: {len(new)}")
print(new.groupby(["contrast", "unit", "metric"]).size().to_string())
cols = ["contrast", "visibility_target", "seed", "mean_difference", "n_pairs",
        "resolution_floor", "floor_decidable", "below_resolution_floor"]
for point in ("total_10", "f1"):
    k = new[(new.operating_point == point) & (new.eval_split == "test")
            & (new.test_subset == "all")
            & (new.metric == "recall_relative_to_ceiling")]
    print(f"\n  --- {point}, test / subset all, relative recall "
          f"(PRIMARY)" if point == "total_10" else
          f"\n  --- {point}, test / subset all, relative recall")
    print(k[[c for c in cols if c in k.columns]].to_string(index=False))
    for contrast, g in k.groupby("contrast"):
        above = int(g.below_resolution_floor.eq(False).sum())
        print(f"      {contrast}: mean {g.mean_difference.mean():+.4f}, "
              f"{int((g.mean_difference > 0).sum())} of {len(g)} positive, "
              f"{above} clearing the floor")

print("""
READ IT THE WAY THE PROPOSAL SAYS:
  * n_pairs is 1 on every centralized row - the summary group IS the pairing
    key - so median = mean, min = max and the sign counts are 1/0/0. Those
    columns are degenerate by construction and are not dispersion;
  * the centralized side carries n_independent_runs = 1, so its spread across
    the twelve cells is zero BY CONSTRUCTION and every bit of variation in a
    difference is the union side's. Twelve cells are twelve readings of one
    centralized measurement against twelve fragmentations;
  * per target, never pooled over targets;
  * total_10 is the primary point and it is budget-matched on both sides -
    10 a day for the panel, 10 a day for the centralized model. The f1 point
    is read within a target only;
  * a difference inside its floor is not an effect, and a row with
    floor_decidable false is UNDECIDABLE rather than either.
""")
