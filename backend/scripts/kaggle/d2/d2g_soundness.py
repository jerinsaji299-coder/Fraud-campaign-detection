"""D2g - soundness of the twelve-cell fedavg report, before any difference is
computed. The ceiling comparison comes first because it is the one
that can invalidate everything.

Was a pasted notebook cell until 2026-11-30. The notebook now runs it
with one ``subprocess.run([...], check=True)`` line, so a failure stops
the session instead of printing a traceback and carrying on; see
``run_on_kaggle.md`` section 5p. The body below is the cell's own,
unchanged apart from the paths.
"""

import pandas as pd
from paths import OUT, REF

fed_ceil = pd.read_csv(OUT / "phase4_fedavg_ceilings.csv")
iso_ceil = pd.read_csv(REF / "phase4_isolated_ceilings.csv")
KEY = ["visibility_target", "seed", "institution", "eval_split", "test_subset"]
merged = iso_ceil.merge(fed_ceil, on=KEY, suffixes=("_iso", "_fed"))
moved = merged[(merged.oracle_recall_iso - merged.oracle_recall_fed).abs() > 1e-12]
print(f"ceiling rows compared: {len(merged)}   moved: {len(moved)}")
# all twelve cells: 12 x 8 institutions x 12 (split, subset) pairs
assert len(merged) == 1152, (
    "the ceiling join did not cover all twelve cells exactly", len(merged))
assert len(moved) == 0, (
    "A CEILING MOVED between 4.1 and 4.2. Averaging scores cannot change what "
    "an institution can see, so this is a mis-specification: do not run the "
    "comparison and do not report any difference.\n"
    + moved[KEY + ["oracle_recall_iso", "oracle_recall_fed"]].to_string()
)
print("every ceiling identical to 4.1's, over all twelve cells")

# this session's own six, isolated from the reloaded ones
mine = merged[merged.visibility_target.isin([0.5, 0.25])]
print(f"of which D2 evaluated: {len(mine)} rows (expect 576)")
assert len(mine) == 576, len(mine)

fed_taus = pd.read_csv(OUT / "phase4_fedavg_taus.csv")
assert len(fed_taus) == 672, ("expected 96 institution-cells x 7 points",
                              len(fed_taus))
f1 = fed_taus[fed_taus.operating_point == "f1"]
assert len(f1) == 96, len(f1)
undef = f1[~f1.defined.astype(str).str.lower().eq("true")]
got = sorted("t%03d_s%d/%d" % (round(float(t) * 100), int(s), int(i))
             for t, s, i in zip(undef.visibility_target, undef.seed,
                                undef.institution))
print("\nexclusions over all twelve:", got)
assert got == ["t100_s0/0", "t100_s2/2"], (
    "the exclusion set changed. Reason (D) VAL_UNREACHABLE is oracle-driven, "
    "so it must be exactly 4.1's two", got)
reasons = sorted(set(undef.undefined_reason.astype(object).fillna("").astype(str)))
assert len(reasons) == 1 and "reachable on validation" in reasons[0], reasons
print("both exclusions recurred, worded as the validation-ceiling case")

print("\ndegenerate F1 curves, 4.2 against 4.1's (2, 1, 2 at target 1.0; 0 "
      "elsewhere):")
iso_f1 = pd.read_csv(REF / "phase4_isolated_taus.csv")
iso_f1 = iso_f1[iso_f1.operating_point == "f1"]
for (t, s), g in f1.groupby(["visibility_target", "seed"]):
    o = iso_f1[(iso_f1.visibility_target == t) & (iso_f1.seed == s)]
    n_fed = int(g.f1_degenerate.astype(str).str.lower().eq("true").sum())
    n_iso = int(o.f1_degenerate.astype(str).str.lower().eq("true").sum())
    mark = "  <-- changed" if n_fed != n_iso else ""
    print("  t%03d_s%d: 4.2 %d of %d, 4.1 %d of %d%s" % (
        round(float(t) * 100), int(s), n_fed, len(g), n_iso, len(o), mark))

assert int(f1.f1_best_value.isna().sum()) == 0, (
    "an institution-cell has no f1_best_value", int(f1.f1_best_value.isna().sum()))
print("\nno f1_best_value gaps in the 96")
