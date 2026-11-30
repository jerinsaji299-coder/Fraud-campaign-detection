"""D2i - the headline, and the provenance that says how much it rests on.

Was a pasted notebook cell until 2026-11-30. The notebook now runs it
with one ``subprocess.run([...], check=True)`` line, so a failure stops
the session instead of printing a traceback and carrying on; see
``run_on_kaggle.md`` section 5p. The body below is the cell's own,
unchanged apart from the paths.
"""

import json, pandas as pd
from paths import OUT

pd.set_option("display.width", 200)

prov = json.loads((OUT / "phase4_compare.json").read_text(encoding="utf-8"))
print("=== provenance, against the counts D2e pre-registered ===")
for row in prov.get("provenance", []):
    print(f"  {row['contrast']} [{row['unit']}]: cells_in_grid "
          f"{row['cells_in_grid']}, pairs_compared {row['pairs_compared']}, "
          f"dropped_undefined_one_side "
          f"{row['pairs_dropped_undefined_on_one_side']}")
print("\n=== checks that must hold before any difference is read ===")
print(json.dumps(prov.get("checks", {}), indent=2)[:1200])
print("\n=== contrasts skipped, listed rather than absent ===")
for row in prov.get("skipped", []):
    print(f"  {row['name']}: {row['reason']}")

head = pd.read_csv(OUT / "phase4_compare_headline.csv")
cols = ["contrast", "unit", "visibility_target", "seed", "operating_point",
        "n_pairs", "mean_difference", "median_difference", "min_difference",
        "max_difference", "n_positive", "n_zero", "n_negative",
        "baseline_mean", "treatment_mean", "resolution_floor",
        "max_expressible_difference", "floor_decidable",
        "below_resolution_floor"]
print("\n=== THE HEADLINE: relative recall, test, subset all, primary points ===")
print(head[[c for c in cols if c in head.columns]].to_string(index=False))

full = pd.read_csv(OUT / "phase4_compare.csv")
raw = full[(full.metric == "campaign_recall")
           & (full.eval_split == "test") & (full.test_subset == "all")
           & (full.operating_point.isin(["f1", "total_10"]))]
print("\n=== BESIDE IT: raw campaign recall, same points, 2-campaign floor "
      "which is 2/56 on this slice ===")
print(raw[[c for c in cols if c in raw.columns]].to_string(index=False))

print("""
READ IT THE WAY THE PROPOSAL SAYS, NOT THE WAY THE NUMBERS SUGGEST:
  * per target, never pooled over targets;
  * total_10 is the volume-matched point; f1 carries a price that moves
    5.2-54.4x across targets, so f1 is read within a target only;
  * a difference flagged below_resolution_floor is not an effect - the floor
    is two campaigns, and resolution_floor on the row says what two came to;
  * a row with floor_decidable false is UNDECIDABLE, not an effect and not an
    absence of one: its slice cannot express a two-campaign difference at all,
    so it belongs in neither count. Read floor_undecidable_reason, and do not
    report "no effect on stress/fully_observed";
  * if the benefit concentrates at target 1.0, the claim is "score averaging
    compensates for starvation", not "score averaging works".
""")
