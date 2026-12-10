"""The Results page's payload, built from the committed Phase 4 evidence.

Written 2026-12-10, when `/results` was rebuilt from the pre-experiment
placeholder it had been since Phase 2.

WHY THIS FILE EXISTS. The API reads `backend/artifacts/`, which is
gitignored and does not hold the full-scale Phase 4 output; every Phase 4
figure lives in `docs/reference/`, which is committed. So "every figure on
the page comes from a committed artifact" and "the page is served by the
API" could not both hold. This script closes that: it reads the committed
files, pools them, and writes ONE committed payload the API serves and the
frontend renders without arithmetic of its own.

It is a DERIVED artifact, in the same sense `phase4_control_group.json` is:
no model runs, no dataset, no randomness - every number is a mean or a
count over rows that a Kaggle session already wrote. It declares its inputs
and `seed: None` for the same reason that file does.

WHAT IT IS NOT. It is not a second source of truth. Every number it writes
is re-derived from the underlying CSVs - not from this payload - by
`verify_phase4_crosscheck.py` section `results_page`, so the payload cannot
drift from the evidence without that failing.

THE POOLING RULES, which are the only judgement in the file:

  * the isolated arm's own level is the mean over institutions per cell,
    averaged over the twelve cells (`mean_over_all_institutions`), NOT a
    flat mean over the 96 institution rows. The two differ, and the flat
    one is not the arm's statistic.
  * a union row is one cell, so a union level is a flat mean over twelve.
  * the centralized arm is ONE measurement replicated into twelve cells, so
    its spread is zero by construction and is never reported as dispersion.
  * every contrast is already paired per `(target, seed)` in the comparison
    file; pooling means averaging those twelve differences, never
    recomputing a difference of two pooled levels.

Usage:
    python scripts/results_page.py              # write the payload
    python scripts/results_page.py --check      # rebuild and diff, write nothing
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import pandas as pd

BACKEND = Path(__file__).resolve().parents[1]
ROOT = BACKEND.parent
REFERENCE = ROOT / "docs" / "reference"
OUT = REFERENCE / "phase4_results_page.json"

#: Everything is read on the test split, subset `all`, at L = 48, model seed
#: 0, over the twelve (visibility target, assignment seed) cells. These are
#: the frozen Phase 4 scope, not choices this script makes.
SPLIT = "test"
SUBSET = "all"
POINTS = ("total_10", "f1")
PRIMARY_POINT = "total_10"
FLOOR_CAMPAIGNS = 2

INPUTS = (
    "docs/reference/phase4_isolated_pooled.csv",
    "docs/reference/phase4_isolated_union.csv",
    "docs/reference/phase4_isolated_taus.csv",
    "docs/reference/phase4_fedavg_union.csv",
    "docs/reference/phase4_fedavg_taus.csv",
    "docs/reference/phase4_centralized_summary.csv",
    "docs/reference/phase4_compare.csv",
    "docs/reference/phase4_compare.json",
    "docs/reference/phase4_compare_sample.csv",
    "docs/reference/phase4_control_group.csv",
    "docs/reference/phase4_control_group.json",
    "docs/reference/evaluate_baseline.csv",
)

SEED_NOTE = (
    "no stochastic step: every figure is a mean or a count over rows a "
    "Kaggle session already wrote, so there is nothing here for a seed to "
    "control"
)


def _f(value) -> float:
    return round(float(value), 6)


def _slice(frame: pd.DataFrame, point: str) -> pd.DataFrame:
    out = frame[(frame.operating_point == point)
                & (frame.eval_split == SPLIT)
                & (frame.test_subset == SUBSET)]
    if "defined" in out.columns:
        out = out[out.defined.astype(str).str.lower() == "true"]
    return out


# --------------------------------------------------------------------------
# 1. the ladder
# --------------------------------------------------------------------------

def ladder() -> list[dict]:
    """What each arrangement recovers, relative to its OWN ceiling.

    Four rows for three arms: `isolated` appears twice because the
    per-institution level and the union are different readings of it, and
    collapsing them would hide that the union is a supervisory number no
    bank can compute.
    """
    rows: list[dict] = []

    pooled = pd.read_csv(REFERENCE / "phase4_isolated_pooled.csv")
    own = pooled[pooled.metric == "recall_relative_to_own_ceiling"]
    per_point = {}
    for point in POINTS:
        k = _slice(own, point)
        per_point[point] = (_f(k.mean_over_all_institutions.mean()), len(k))
    rows.append({
        "arm": "isolated",
        "reading": "per_institution",
        "label": "One institution, alone",
        "note": ("the level of a per-institution mean is not interpretable "
                 "on its own - it is the floor every later arm is measured "
                 "against, not a bank's expected performance"),
        "total_10": per_point["total_10"][0],
        "f1": per_point["f1"][0],
        "cells": per_point["total_10"][1],
        "alerts_per_day_low": None,
        "alerts_per_day_high": None,
        "source": "docs/reference/phase4_isolated_pooled.csv",
        "how": ("mean_over_all_institutions for metric "
                "recall_relative_to_own_ceiling, averaged over the twelve "
                "cells - the arm's own pooled statistic, not a flat mean "
                "over the 96 institution rows, which differs"),
    })

    UNIONS = (
        ("isolated", "union", "The eight, separately (union)",
         "phase4_isolated_union.csv",
         "a supervisory reading: a regulator or FIU receiving all eight "
         "alert streams, deduplicated. No bank can compute it"),
        ("fedavg", "union", "The eight, score-averaged (union)",
         "phase4_fedavg_union.csv",
         "all eight boosters score every edge of every view and the scores "
         "are averaged before thresholding; nothing is retrained"),
        ("centralized", "pooled_ledger", "Centralized (pooled ledger)",
         "phase4_centralized_summary.csv",
         "one booster on the pooled ledger - one measurement replicated "
         "into twelve cells, so its spread across them is zero BY "
         "CONSTRUCTION and is never dispersion"),
    )
    for arm, reading, label, filename, note in UNIONS:
        frame = pd.read_csv(REFERENCE / filename)
        values = {}
        for point in POINTS:
            k = _slice(frame, point)
            values[point] = (_f(k.recall_relative_to_ceiling.mean()), len(k))
        at_f1 = _slice(frame, "f1")
        column = ("false_alarms_per_day" if "false_alarms_per_day"
                  in at_f1.columns else None)
        low = high = None
        if column is not None and len(at_f1):
            low, high = _f(at_f1[column].min()), _f(at_f1[column].max())
        rows.append({
            "arm": arm,
            "reading": reading,
            "label": label,
            "note": note,
            "total_10": values["total_10"][0],
            "f1": values["f1"][0],
            "cells": values["total_10"][1],
            "alerts_per_day_low": low,
            "alerts_per_day_high": high,
            "source": f"docs/reference/{filename}",
            "how": ("mean recall_relative_to_ceiling over the twelve cells, "
                    "test / all; the alert range is min-max of "
                    "false_alarms_per_day at the f1 point"),
        })
    return rows


# --------------------------------------------------------------------------
# 2. score averaging, the pre-registered null
# --------------------------------------------------------------------------

def fedavg_null(compare: pd.DataFrame) -> list[dict]:
    rel = compare[(compare.metric == "recall_relative_to_ceiling")
                  & (compare.eval_split == SPLIT)
                  & (compare.test_subset == SUBSET)
                  & (compare.contrast == "fedavg - isolated")]
    rows = []
    for unit in ("per_institution", "union"):
        for point in POINTS:
            k = rel[(rel.unit == unit) & (rel.operating_point == point)]
            diffs = k.mean_difference
            above = k[~k.below_resolution_floor.astype(bool)]
            rows.append({
                "unit": unit,
                "operating_point": point,
                "mean_difference": _f(diffs.mean()),
                "cells": int(len(k)),
                "n_positive": int((diffs > 0).sum()),
                "n_zero": int((diffs == 0).sum()),
                "n_negative": int((diffs < 0).sum()),
                "cells_above_floor": int(len(above)),
                "cells_above_floor_negative": int(
                    (above.mean_difference < 0).sum()),
                "resolution_floor": _f(k.resolution_floor.max()),
                "source": "docs/reference/phase4_compare.csv",
                "how": ("mean of the twelve paired differences, one per "
                        "(target, seed); a cell is above the floor when "
                        "below_resolution_floor is false"),
            })
    return rows


def thresholds() -> dict:
    """The one real change score averaging bought: no floor thresholds."""
    out = {}
    for arm, filename in (("isolated", "phase4_isolated_taus.csv"),
                          ("fedavg", "phase4_fedavg_taus.csv")):
        frame = pd.read_csv(REFERENCE / filename)
        taus = frame[frame.operating_point == "f1"].tau.dropna()
        out[arm] = {
            "defined": int(len(taus)),
            "below_0_4": int((taus < 0.4).sum()),
            "min_tau": _f(taus.min()),
            "source": f"docs/reference/{filename}",
        }
    out["how"] = ("selected tau at the f1 point over all 96 "
                  "institution-cells; two per arm are undefined because the "
                  "point was rejected at the grid top, which is why the "
                  "denominator is 94 and not 96")
    return out


# --------------------------------------------------------------------------
# 3. the headline, and what it looks like per target
# --------------------------------------------------------------------------

HEADLINE_CONTRASTS = ("centralized - isolated", "centralized - fedavg")

#: Pre-registered on 2026-12-01, before the measurement, for `total_10`.
PRE_REGISTERED_RANGE = (0.22, 0.42)


def headline(compare: pd.DataFrame) -> list[dict]:
    rel = compare[(compare.metric == "recall_relative_to_ceiling")
                  & (compare.eval_split == SPLIT)
                  & (compare.test_subset == SUBSET)]
    rows = []
    for contrast in HEADLINE_CONTRASTS:
        for point in POINTS:
            k = rel[(rel.contrast == contrast)
                    & (rel.operating_point == point)]
            diffs = k.mean_difference
            rows.append({
                "contrast": contrast,
                "operating_point": point,
                "mean_difference": _f(diffs.mean()),
                "cells": int(len(k)),
                "n_positive": int((diffs > 0).sum()),
                "n_zero": int((diffs == 0).sum()),
                "cells_above_floor": int(
                    (~k.below_resolution_floor.astype(bool)).sum()),
                "range_low": _f(diffs.min()),
                "range_high": _f(diffs.max()),
                "resolution_floor": _f(k.resolution_floor.max()),
                "pre_registered_low": (PRE_REGISTERED_RANGE[0]
                                       if point == PRIMARY_POINT else None),
                "pre_registered_high": (PRE_REGISTERED_RANGE[1]
                                        if point == PRIMARY_POINT else None),
                "source": "docs/reference/phase4_compare.csv",
                "how": ("mean of the twelve paired differences; the "
                        "centralized side is one measurement replicated, so "
                        "every bit of the spread is the union side's"),
            })
    return rows


def headline_by_target(compare: pd.DataFrame) -> dict:
    """The per-target reading, and the arithmetic that forbids a trend line.

    The placeholder page promised that the gap would widen as visibility
    falls. Measured, the spread across the three assignment seeds AT ONE
    TARGET is wider than the spread between the four target means, so the
    ordering is not resolvable at three seeds per target and the page draws
    four points with their ranges rather than a line.
    """
    rel = compare[(compare.metric == "recall_relative_to_ceiling")
                  & (compare.eval_split == SPLIT)
                  & (compare.test_subset == SUBSET)
                  & (compare.operating_point == PRIMARY_POINT)]
    points, spreads = [], {}
    for contrast in HEADLINE_CONTRASTS:
        k = rel[rel.contrast == contrast]
        by_target = k.groupby("visibility_target").mean_difference
        for target, group in k.groupby("visibility_target"):
            points.append({
                "contrast": contrast,
                "operating_point": PRIMARY_POINT,
                "visibility_target": _f(target),
                "mean": _f(group.mean_difference.mean()),
                "min": _f(group.mean_difference.min()),
                "max": _f(group.mean_difference.max()),
                "seeds": int(len(group)),
            })
        between = float(by_target.mean().max() - by_target.mean().min())
        within = float((by_target.max() - by_target.min()).max())
        spreads[contrast] = {
            "between_target_spread_of_means": _f(between),
            "max_within_target_seed_spread": _f(within),
            "resolution_floor": _f(k.resolution_floor.max()),
            "gradient_resolvable": bool(between > within),
        }
    return {
        "points": sorted(points, key=lambda row: (
            row["contrast"], -row["visibility_target"])),
        "spreads": spreads,
        "source": "docs/reference/phase4_compare.csv",
        "how": ("each target's mean is over three assignment seeds only; "
                "`gradient_resolvable` is false when the seed spread at one "
                "target exceeds the spread between the target means, which "
                "is the condition under which no ordering may be claimed"),
    }


# --------------------------------------------------------------------------
# 4. the control group
# --------------------------------------------------------------------------

def control_group() -> dict:
    frame = pd.read_csv(REFERENCE / "phase4_control_group.csv")
    payload = json.loads(
        (REFERENCE / "phase4_control_group.json").read_text(encoding="utf-8"))

    #: `control_hub_only` is the sensitivity arm - the control group without
    #: the 2 structurally unfragmentable campaigns. It is carried so the page
    #: can show that dropping them does not change the verdict.
    groups = ("treatment", "control", "control_hub_only")
    table = []
    for _, row in frame[(frame.eval_split == SPLIT)
                        & (frame.operating_point == PRIMARY_POINT)].iterrows():
        if row.group not in groups:
            continue
        table.append({
            "group": row.group,
            "n_campaigns": int(row.n_campaigns),
            "n_oracle_reachable": int(row.n_oracle_reachable),
            "group_ceiling": _f(row.group_ceiling),
            "centralized": _f(row.centralized),
            "union": _f(row.union),
            "gap_raw": _f(row.gap_raw),
            "gap_normalised": _f(row.gap_normalised),
            "floor_raw": _f(row.floor_raw),
        })

    verdicts = [{
        "eval_split": row["eval_split"],
        "operating_point": row["operating_point"],
        "metric": row["metric"],
        "gap_treatment": _f(row["gap_treatment"]),
        "gap_control": _f(row["gap_control"]),
        "did": _f(row["did"]),
        "did_floor": _f(row["did_floor"]),
        "did_clears_floor": bool(row["did_clears_floor"]),
        "outcome": row["outcome"],
    } for row in payload["verdicts"]]

    counts: dict[str, int] = {}
    for row in verdicts:
        counts[row["outcome"]] = counts.get(row["outcome"], 0) + 1

    #: The residual that survives the withdrawal: with the visibility
    #: deficit held at zero by construction, what the panel recovers against
    #: what the centralized model recovers, on the control group alone.
    residual = []
    for point in POINTS:
        k = frame[(frame.eval_split == SPLIT)
                  & (frame.operating_point == point)
                  & (frame.group == "control")]
        if not len(k):
            continue
        residual.append({
            "operating_point": point,
            "centralized": _f(k.centralized.iloc[0]),
            "panel": _f(k.union.iloc[0]),
            "floor": _f(k.floor_raw.iloc[0]),
        })

    headline_did = next(
        row for row in verdicts
        if row["eval_split"] == SPLIT
        and row["operating_point"] == PRIMARY_POINT
        and row["metric"] == "raw")

    return {
        "pre_registered": payload["pre_registered"],
        "amended": payload.get("amended"),
        "groups": payload["groups"],
        "table": table,
        "headline_did": headline_did,
        "verdicts": verdicts,
        "verdict_counts": counts,
        #: Outcome (A) is the pre-registered result that would have CONFIRMED
        #: a visibility-specific cost. Stated as "met anywhere" and not
        #: "met nowhere" so the field cannot be read the wrong way round.
        "outcome_a_met_anywhere": any(
            row["outcome"].startswith("A") for row in verdicts),
        "residual": residual,
        "multiplicity": [{
            "eval_split": row["eval_split"],
            "operating_point": row["operating_point"],
            "group": row["group"],
            "mean_finders": _f(row["mean_finders"]),
        } for row in payload["multiplicity"]
            if row["eval_split"] == SPLIT and row["operating_point"] == "f1"],
        "source": ("docs/reference/phase4_control_group.csv and "
                   "docs/reference/phase4_control_group.json"),
        "how": ("the difference of differences is treatment gap minus "
                "control gap, each gap taken within its own group over the "
                "twelve cells; `normalised` divides each group's gap by its "
                "own ceiling"),
    }


# --------------------------------------------------------------------------
# 5. the two conditions that did not run
# --------------------------------------------------------------------------

def not_run() -> dict:
    provenance = json.loads(
        (REFERENCE / "phase4_compare.json").read_text(encoding="utf-8"))
    sample = pd.read_csv(REFERENCE / "phase4_compare_sample.csv",
                         usecols=["contrast"])
    sample_counts = sample.contrast.value_counts().to_dict()
    return {
        "conditions": ["evidence", "fedavg_evidence"],
        "contrasts": [{
            "name": row["name"],
            "question": row["question"],
            "reason": row["reason"],
            "sample_rows": int(sample_counts.get(row["name"], 0)),
        } for row in provenance.get("skipped", [])],
        "conditions_present": provenance.get("conditions_present"),
        "sample_caveat": (
            "the 1% development sample thins the background 100x, so its "
            "precision and false-alarm figures do not transfer; it is "
            "evidence that the code runs end to end, not a result"),
        "source": ("docs/reference/phase4_compare.json (skipped) and "
                   "docs/reference/phase4_compare_sample.csv"),
        "how": ("every contrast the comparison could not take is listed in "
                "its own provenance with the question it would have "
                "answered, rather than omitted"),
    }


# --------------------------------------------------------------------------
# 6. lead time: measured centrally, never contrasted
# --------------------------------------------------------------------------

def lead_time() -> dict:
    """What IS known about lead time, so "no figure" is not read as "never
    measured".

    Phase 3 measured it on the centralized arm. Phase 4 never contrasted it
    across arms: the comparison file carries `campaign_recall` and
    `recall_relative_to_ceiling` and no lead-time metric at all. The
    per-campaign `lead_time_h` exists in every outcomes file, so a contrast
    is possible - it is simply not a thing this project has measured, and
    adding it now would be a new result, not a rendering of an old one.
    """
    base = pd.read_csv(REFERENCE / "evaluate_baseline.csv")
    rows = base[(base.split == SPLIT)
                & (base.variant == "xgboost_centralized")
                & (base.test_subset == SUBSET)]
    compare = pd.read_csv(REFERENCE / "phase4_compare.csv", nrows=1)
    by_lookback = {}
    for lookback in (24, 48):
        k = rows[rows.lookback_h == lookback]
        by_lookback[str(lookback)] = {
            "median_lead_time_h": _f(k.median_lead_time_h.mean()),
            "median_normalized_lead_time": _f(
                k.median_normalized_lead_time.mean()),
            "median_frac_observed_at_detection": _f(
                k.median_frac_observed_at_detection.mean()),
            "seeds": int(len(k)),
        }
    return {
        "measured_centrally": by_lookback,
        "phase4_lookback": "48",
        "metrics_in_the_phase4_comparison": sorted(
            pd.read_csv(REFERENCE / "phase4_compare.csv",
                        usecols=["metric"]).metric.unique().tolist()),
        "lead_time_in_the_comparison": bool(
            any("lead" in column for column in compare.columns)),
        "why_not_added": (
            "a lead-time contrast across arms would need its own "
            "pre-registration, its own pairing rule and its own resolution "
            "floor - earliness is compared only on campaigns both detectors "
            "find, with coverage reported separately, and that rule has "
            "never been written for a federated contrast. Computing one now "
            "would be a new result presented as a rendering of an old one"),
        "source": ("docs/reference/evaluate_baseline.csv and "
                   "docs/reference/phase4_compare.csv"),
        "how": ("five-seed mean of median_lead_time_h on test / all for "
                "xgboost_centralized at each lookback; the metric list is "
                "the distinct `metric` column of the Phase 4 comparison, "
                "which contains no lead-time metric"),
    }


# --------------------------------------------------------------------------

def build() -> dict:
    compare = pd.read_csv(REFERENCE / "phase4_compare.csv")
    return {
        "artifact": "phase4_results_page",
        "purpose": ("the figures the dashboard's /results page renders, "
                    "pooled once here so the frontend computes nothing"),
        "derived": True,
        "built": dt.date.today().isoformat(),
        "seed": None,
        "seed_note": SEED_NOTE,
        "inputs": list(INPUTS),
        "scope": {
            "lookback_h": 48,
            "model_seed": 0,
            "visibility_targets": [1.0, 0.75, 0.5, 0.25],
            "assignment_seeds": [0, 1, 2],
            "cells": 12,
            "eval_split": SPLIT,
            "test_subset": SUBSET,
            "operating_points": list(POINTS),
            "primary_operating_point": PRIMARY_POINT,
            "floor_campaigns": FLOOR_CAMPAIGNS,
            "note": ("every figure is read on the test split at subset all; "
                     "the visibility axis is the TARGET the local search "
                     "aimed at, not an achieved-visibility bin"),
        },
        "ladder": ladder(),
        "fedavg_null": fedavg_null(compare),
        "thresholds": thresholds(),
        "headline": headline(compare),
        "headline_by_target": headline_by_target(compare),
        "control_group": control_group(),
        "not_run": not_run(),
        "lead_time": lead_time(),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true",
                    help="rebuild and report whether the committed payload "
                         "still matches; write nothing")
    args = ap.parse_args()

    payload = build()
    text = json.dumps(payload, indent=2) + "\n"

    if args.check:
        if not OUT.exists():
            print(f"MISSING: {OUT.relative_to(ROOT)} has never been written")
            return 1
        current = OUT.read_text(encoding="utf-8")
        #: `built` is a date, so it differs on any later day without any
        #: figure having moved. Compare everything else.
        def strip(blob: str) -> dict:
            data = json.loads(blob)
            data.pop("built", None)
            return data
        if strip(current) == strip(text):
            print(f"{OUT.relative_to(ROOT)} is up to date "
                  f"(every figure identical; `built` not compared)")
            return 0
        print(f"STALE: {OUT.relative_to(ROOT)} no longer matches the "
              "artifacts it was built from. Re-run without --check and read "
              "the diff.")
        return 1

    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}, {len(text):,} bytes")
    print(f"  ladder {len(payload['ladder'])} rows, "
          f"4.2 null {len(payload['fedavg_null'])}, "
          f"headline {len(payload['headline'])}, "
          f"per-target {len(payload['headline_by_target']['points'])}, "
          f"verdicts {len(payload['control_group']['verdicts'])}, "
          f"not-run {len(payload['not_run']['contrasts'])}")
    print(f"  verdict counts {payload['control_group']['verdict_counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
