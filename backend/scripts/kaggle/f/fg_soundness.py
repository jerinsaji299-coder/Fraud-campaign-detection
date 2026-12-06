"""Fg - soundness of the centralized arm, before any difference is computed.

Six of the proposal's seven mis-specification stops are checked here; the
seventh (the compute-path hashes) was `b2`, before anything ran. The
reproduction gate is first because it is the one that decides whether the
comparator is Phase 3's comparator at all.

**Section 5 was added after F's first run, 2026-12-06.** That run passed every
check in this file and then stopped `compare-conditions` at exit 4: the
replicated rows carried the MODEL seed in the `seed` column, so the twelve
cells collapsed onto four and every pairing key appeared three times. Two
checks here looked straight past it. Invariance (section 4) counts distinct
*values* per (point, split, subset) and passed, because the values were
right - it cannot see a wrong label. The row count passed, because 1,008 rows
on 336 keys is still 1,008 rows. Nothing asserted the pairing key was unique,
and nothing asserted it was complete. Section 5 asserts both, on the written
CSV, so the next occurrence fails seconds after the run rather than one cell
later.
"""
from __future__ import annotations

import json

import pandas as pd

from paths import OUT, REF

from fraudcamp.federation import centralized, isolated
from fraudcamp import constants, evaluation

RECALL_TARGET = centralized.PHASE3_L48_TEST[0]["campaign_recall"]
CEILING_TARGET = centralized.PHASE3_L48_CEILING
RECALL_GATE = 2 / 56                      # two campaigns: the phase's floor
CEILING_GATE = 5e-4

report = json.loads((OUT / "phase4_centralized.json").read_text(
    encoding="utf-8"))
summary = pd.read_csv(OUT / "phase4_centralized_summary.csv")
taus = pd.read_csv(OUT / "phase4_centralized_taus.csv")
ceilings = pd.read_csv(OUT / "phase4_centralized_ceilings.csv")

# --- 1. the provenance, which the 2026-12-01 fix made the report state ---
print("=" * 78)
print("1. PROVENANCE: which booster this report is about")
print("=" * 78)
print(json.dumps(report["booster_sources"], indent=2))
if "retrained" not in report:
    raise SystemExit(
        "the report carries no `retrained` field. Before 2026-12-01 it did "
        "not and the rows claimed 'not retrained' whatever happened; a report "
        "without it is reporting a comparator it may not have used."
    )
sources = set(summary.get("training_source", pd.Series(dtype=str)).dropna())
print(f"  any_retrained: {report['any_retrained']}")
if report["any_retrained"]:
    print("  -> this IS a retrain, and the report's first paragraph says so.")
    print("     The reproduction gate below is what decides whether the refit")
    print("     reproduces Phase 3's number.")

# --- 2. THE REPRODUCTION GATE -------------------------------------------
print()
print("=" * 78)
print("2. THE REPRODUCTION GATE - two campaigns, not a sub-campaign tolerance")
print("=" * 78)
per_seed = {row["model_seed"]: row for row in report["reproduction"]["per_seed"]}
measured = per_seed[0]["measured"]
if measured is None:
    raise SystemExit("no f1 / test measurement to compare against Phase 3")
recall_delta = measured["campaign_recall"] - RECALL_TARGET
ceiling_delta = measured["oracle_recall"] - CEILING_TARGET
print(f"  recall   measured {measured['campaign_recall']:.10f}  "
      f"Phase 3 {RECALL_TARGET:.10f}  delta {recall_delta:+.7f} "
      f"= {recall_delta * 56:+.2f} campaigns of 56")
print(f"  ceiling  measured {measured['oracle_recall']:.7f}  "
      f"Phase 3 {CEILING_TARGET:.7f}  delta {ceiling_delta:+.2e}")
print(f"  tau      measured {measured['tau']}  Phase 3 0.99 "
      f"(and Phase 3's validation F1 falls monotonically above it, so the "
      f"wider grid cannot move it)")

if abs(ceiling_delta) > CEILING_GATE:
    raise SystemExit(
        f"STOP - the centralized CEILING moved by {ceiling_delta:+.2e}, past "
        f"{CEILING_GATE}. The ceiling is a deterministic set operation over "
        "the oracle's edges: no fit, no threads, no reduction order. If it "
        "moved, something real moved, and no difference may be reported."
    )
if abs(recall_delta) >= RECALL_GATE:
    raise SystemExit(
        f"STOP - the refit does not reproduce Phase 3's recall: "
        f"{recall_delta:+.7f} = {recall_delta * 56:+.2f} campaigns, at or past "
        f"the two-campaign gate of {RECALL_GATE:.7f}.\\n"
        "Two explanations were pre-excluded before the fit - the tau cannot "
        "move, and the hashed compute path cannot have drifted - and Fd2 "
        "reported whether the xgboost version excluded a third. Read Fd2's "
        "output: if the version DIFFERED, this deviation is attributable to "
        "it and is not a finding about the arm. If it MATCHED, what is left "
        "is the refit's own non-determinism at an unrecorded thread count, "
        "and that is a finding to report rather than a thing to tune.\\n"
        "Either way: do NOT run the comparison on this comparator."
    )
if recall_delta == 0:
    print("  -> EXACT. The refit reproduces Phase 3's number to the digit.")
else:
    print(f"  -> within the gate: {abs(recall_delta) * 56:.2f} campaigns, "
          "under two. REPORTED, not attributed - it cannot be separated from "
          "the refit's own non-determinism, and it is 5-10% of the effect "
          "being measured either way.")

# --- 3. the tau, which this command's exit code would not have told us ---
print()
print("=" * 78)
print("3. THE SELECTED TAU, checked here because exit 0 says nothing about it")
print("=" * 78)
grid = list(evaluation.MODEL_TAU_GRID)
f1_taus = taus[taus.operating_point == "f1"]
chosen = sorted({float(t) for t in f1_taus.tau.dropna()})
print(f"  f1 taus chosen: {chosen}")
at_edge = [t for t in chosen if t in (grid[0], grid[-1])]
if at_edge:
    raise SystemExit(
        f"STOP - the centralized f1 tau is at a grid edge: {at_edge}. The "
        "comparator would then be an edge artifact, and the 2026-11-16 "
        "policy applies to it before it is differenced from anything."
    )
print(f"  interior to the grid ({grid[0]} to {grid[-1]}), so the comparator "
      "is not an edge artifact")

# --- 4. invariance: one measurement replicated, not twelve --------------
print()
print("=" * 78)
print("4. INVARIANCE - a centralized model cannot depend on a visibility "
      "assignment")
print("=" * 78)
keys = ["operating_point", "eval_split", "test_subset"]
metrics = [c for c in ("campaign_recall", "recall_relative_to_ceiling")
           if c in summary.columns]
spread = (summary.groupby(keys)[metrics]
          .agg(lambda s: s.dropna().nunique()))
worst = int(spread.max().max()) if len(spread) else 0
print(f"  distinct values per (point, split, subset), over the twelve cells: "
      f"max {worst}")
if worst > 1:
    offenders = spread[(spread > 1).any(axis=1)]
    raise SystemExit(
        "STOP - the twelve centralized cells are NOT identical:\\n"
        f"{offenders.head(10).to_string()}\\n"
        "The assignment moves accounts between institutions without touching "
        "a row, so a centralized model must be invariant to it. A difference "
        "means an assignment has leaked into an arm that cannot depend on one."
    )
print(f"  n_independent_runs on every row: "
      f"{sorted(set(summary.get('n_independent_runs', pd.Series([1]))))} - "
      "one run, replicated; twelve cells are not twelve measurements")

# --- 5. the pairing key: unique, and complete --------------------------
print()
print("=" * 78)
print("5. THE PAIRING KEY - one row per cell, and every cell there")
print("=" * 78)
points = [p["operating_point"] for p in isolated.operating_points(1)]
splits = sorted(set(summary.eval_split.dropna()))
expected_keys = {
    (float(target), int(seed), point, split, subset)
    for target in report["targets"] for seed in report["seeds"]
    for point in points for split in splits
    for subset in constants.TEST_SUBSETS
}
counts = summary.groupby(list(centralized.CELL_KEY), dropna=False).size()
seen_keys = {
    (float(t), int(sd), p, sp, sub) for t, sd, p, sp, sub in counts.index
}
repeated = counts[counts > 1]
missing = sorted(expected_keys - seen_keys)
unexpected = sorted(seen_keys - expected_keys)
print(f"  key: {list(centralized.CELL_KEY)}")
print(f"  {len(summary)} rows on {len(counts)} distinct keys; "
      f"{len(expected_keys)} expected "
      f"({len(report['targets'])} targets x {len(report['seeds'])} seeds x "
      f"{len(points)} points x {len(splits)} splits x "
      f"{len(constants.TEST_SUBSETS)} subsets)")
print(f"  max multiplicity {int(counts.max()) if len(counts) else 0}, "
      f"{len(repeated)} duplicated, {len(missing)} missing, "
      f"{len(unexpected)} unexpected")
if len(repeated) or missing or unexpected:
    raise SystemExit(
        "STOP - the replicated rows are not one per cell.\n"
        f"  duplicated, up to five: {list(repeated.index[:5])}\n"
        f"  missing, up to five:    {missing[:5]}\n"
        f"  unexpected, up to five: {unexpected[:5]}\n"
        "A condition-level contrast merges on this key, so a duplicated key "
        "is a cross product - every n_pairs downstream inflated - and a "
        "missing one is a cell this run did not cover.\n"
        "On F's first run the cause was the seed COLUMN, not the row count: "
        "`summarize` reports the detection run's seed, the run happens once "
        "per model seed here, and the splat overwrote the cell's seed with "
        "it. Fix the label at the write site. Do NOT deduplicate - 1,008 "
        "rows is the right number of rows, and dropping two thirds of a "
        "correctly sized output would hide the defect instead of removing it."
    )
print("  unique and complete, so the merge downstream is a pairing and not "
      "a cross product")
audit = report.get("pairing_key_audit")
if audit is None:
    raise SystemExit(
        "the report carries no `pairing_key_audit`. The library gained that "
        "guard on 2026-12-06 and raises before writing a file that fails it, "
        "so a report without the field was produced by code that could not "
        "have checked - and this section is then the only thing standing "
        "between a cross product and the comparison."
    )
print(f"  the library's own audit agrees: {audit['summary']}")
if not audit["ok"]:
    raise SystemExit(f"the library's audit says not ok: {audit}")
# the taus and outcomes carry the same label and were wrong in the same way -
# the taus were not, which is how the two files disagreed about which cell a
# row belonged to
tau_keys = taus.groupby(["visibility_target", "seed", "operating_point"],
                        dropna=False).size()
print(f"  taus: {len(taus)} rows on {len(tau_keys)} keys, max multiplicity "
      f"{int(tau_keys.max()) if len(tau_keys) else 0}")
if len(tau_keys) and int(tau_keys.max()) > 1:
    raise SystemExit(
        "STOP - the tau rows repeat a (target, seed, point) key. On F's "
        "first run these were the CORRECT ones, which is how the summary and "
        "the taus came to disagree about which cell a row belonged to; if "
        "they are wrong now, the label has moved in the other direction."
    )

# --- 6. total_B = per_inst_B in the OUTPUT, not just the definition -----
print()
print("=" * 78)
print("6. total_B = per_inst_B at k = 1, in the rows themselves")
print("=" * 78)
# The expected number of PAIRS, pre-registered rather than printed. On F's
# first run this section printed "0 of 432 differing" and read as a clean
# pass; 432 was the cross product of the duplicated seed label - 48 keys at
# 3 x 3 - where the right answer is 144. A sign count whose denominator is
# not stated cannot be read, which is the rule this phase applies everywhere
# else. 144 = 4 targets x 3 seeds x 3 splits x 4 subsets.
EXPECTED_PAIRS = (len(report["targets"]) * len(report["seeds"])
                  * len(splits) * len(constants.TEST_SUBSETS))
print(f"  expected pairs per budget: {EXPECTED_PAIRS}")
for budget in (10, 50, 100):
    a = summary[summary.operating_point == f"total_{budget}"]
    b = summary[summary.operating_point == f"per_inst_{budget}"]
    merged = a.merge(b, on=["visibility_target", "seed", "eval_split",
                            "test_subset"], suffixes=("_t", "_p"))
    differing = int((merged.campaign_recall_t.fillna(-1)
                     != merged.campaign_recall_p.fillna(-1)).sum())
    print(f"  B = {budget:3d}: {len(merged)} of {EXPECTED_PAIRS} paired rows, "
          f"{differing} differ")
    if len(merged) != EXPECTED_PAIRS:
        raise SystemExit(
            f"STOP - total_{budget} against per_inst_{budget} paired "
            f"{len(merged)} rows where {EXPECTED_PAIRS} were pre-registered. "
            "More than expected is a cross product on a repeated key and "
            "every count in this section is then inflated; fewer is a cell "
            "one of the two points does not cover. Section 5 names the cause "
            "to look for first."
        )
    if differing:
        raise SystemExit(
            f"STOP - total_{budget} and per_inst_{budget} disagree in "
            f"{differing} rows at k = 1, where they are the same budget. "
            "operating_points(1) is then not the K = 1 case and D4's "
            "requirement is not met by construction."
        )

# --- 7. the ceiling, against the union's -------------------------------
print()
print("=" * 78)
print("7. THE CEILING - centralized against 4.1's union")
print("=" * 78)
iso_union = pd.read_csv(REF / "phase4_isolated_union.csv")
cen = ceilings[(ceilings.eval_split == "test")
               & (ceilings.test_subset == "all")]
uni = iso_union[(iso_union.eval_split == "test")
                & (iso_union.test_subset == "all")]
c_vals = sorted({round(float(v), 10) for v in cen.oracle_recall.dropna()})
u_vals = sorted({round(float(v), 10) for v in uni.oracle_recall.dropna()})
print(f"  centralized ceiling on test/all: {c_vals}")
print(f"  4.1 union's:                     {u_vals}")
if c_vals != u_vals:
    raise SystemExit(
        "STOP - the centralized ceiling does not equal the union's on "
        f"test/all: {c_vals} against {u_vals}. The oracle's reach is a "
        "property of which accounts exist, not of who holds them, so these "
        "must be the same number. If they are not, the two arms are not over "
        "the same accounts and the denominators of the contrast are not the "
        "same denominator. compare-conditions REPORTS this rather than "
        "raising, which is why it is a stop here."
    )
print("  equal, so centralized - union is a pure DETECTION difference")
print("\nall seven soundness checks passed; the comparison may be run")
