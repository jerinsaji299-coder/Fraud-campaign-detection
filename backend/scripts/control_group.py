"""Stage 4.5: the topology control group, pre-registered 2026-12-10.

Reads committed artifacts only - no model, no fit, no run, and **no
stochastic step, so no seed** (every number here is a count or a mean of
counts). Writes `docs/reference/phase4_control_group.{csv,json}`, which the
cross-check's `control_group` section re-derives from.

**What it measures.** `G = centralized - union(isolated)` on each topology
group, per `(target, seed, operating_point, split)` cell, and the difference
of differences `G_treatment - G_control`. The control group is
`hub + unfragmentable` by the frozen definition, with `hub` alone reported
beside it so no verdict turns on one campaign.

**Why the control group is the instrument.** Every edge of a hub campaign has
the hub account as an endpoint, and the frozen visibility rule is *sender's
institution or receiver's* - so the institution holding the hub sees 100 % of
that campaign at every visibility target while training on one eighth of the
data. Visibility is held at zero deficit by construction; training volume and
threshold selection are not.

Three metrics, because each answers a different objection:

* **raw** - the gap in campaigns, over the group's own denominator;
* **ceiling-normalised** - the gap over that group's own oracle ceiling, which
  removes the headroom asymmetry (the control group is more reachable on every
  split: 1.0000 against 0.8333 on test);
* **proportional loss** - `1 - union/centralized`, which is NOT pre-registered
  and carries no floor. It is a description, reported because it is what the
  rows turned out to show, and marked as formed after seeing them.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

BACKEND = Path(__file__).resolve().parents[1]
REFERENCE = BACKEND.parent / "docs" / "reference"

#: The frozen grouping. `hub` base types are always fully visible to one
#: institution; `unfragmentable` is fragmentable in shape but never pushed
#: below 90 % visibility, and the design puts it in the control group.
GROUPS = {
    "treatment": ("fragmentable",),
    "control": ("hub", "unfragmentable"),
    "control_hub_only": ("hub",),
}

POINTS = ("total_10", "per_inst_10", "f1")
SPLITS = ("test", "stress", "val")
CELL = ["visibility_target", "seed", "operating_point", "eval_split"]

#: Two campaigns, the phase's frozen floor, rendered per group.
FLOOR_CAMPAIGNS = 2


def per_group_ceilings() -> dict:
    """The oracle's reach per group, from Phase 3's committed breakdown.

    `evaluate_scorers.json` carries an `oracle_breakdown` with an explicit
    `group` attribute at L = 48. This is the same oracle every other figure in
    the phase is measured against - asserted by reconciling each split's
    per-group counts against `evaluate_scorers.csv`'s overall ceiling.
    """
    report = json.loads(
        (REFERENCE / "evaluate_scorers.json").read_text(encoding="utf-8"))
    breakdown = pd.DataFrame(report["oracle_breakdown"])
    rows = breakdown[(breakdown.lookback_h == 48)
                     & (breakdown.attribute == "group")]
    overall = pd.read_csv(REFERENCE / "evaluate_scorers.csv")
    out = {}
    for split in SPLITS:
        table = rows[rows.split == split].set_index("value")
        for label, members in GROUPS.items():
            n = sum(float(table.n_campaigns.get(m, 0)) for m in members)
            d = sum(float(table.n_detected.get(m, 0)) for m in members)
            out[(split, label)] = {"n_campaigns": n, "n_reachable": d,
                                   "ceiling": d / n if n else None}
        # the reconciliation, which is what makes this the phase's oracle
        total_n = sum(float(table.n_campaigns.get(m, 0))
                      for m in ("fragmentable", "hub", "unfragmentable"))
        total_d = sum(float(table.n_detected.get(m, 0))
                      for m in ("fragmentable", "hub", "unfragmentable"))
        committed = overall[(overall.scorer == "oracle")
                            & (overall.lookback_h == 48)
                            & (overall.split == split)
                            & (overall.test_subset == "all")]
        out[(split, "_reconciles")] = {
            "per_group": [total_d, total_n],
            "committed": [float(committed.n_detected.iloc[0]),
                          float(committed.n_campaigns.iloc[0])],
        }
    return out


def load_outcomes() -> tuple[pd.DataFrame, pd.DataFrame]:
    columns = ["visibility_target", "seed", "operating_point", "eval_split",
               "campaign_id", "group", "detected", "institution"]
    centralized = pd.read_csv(
        REFERENCE / "phase4_centralized_outcomes.csv", usecols=columns)
    isolated = pd.read_csv(
        REFERENCE / "phase4_isolated_outcomes.csv", low_memory=False,
        usecols=columns + ["tier"])
    return centralized, isolated[isolated.tier == "union"]


def group_rows(centralized, union, ceilings) -> list[dict]:
    rows = []
    for split in SPLITS:
        for point in POINTS:
            for label, members in GROUPS.items():
                def recall(frame):
                    k = frame[(frame.eval_split == split)
                              & (frame.operating_point == point)
                              & (frame.group.isin(members))]
                    return k.groupby(CELL).detected.agg(["mean", "size"])
                left, right = recall(centralized), recall(union)
                paired = left.join(right, lsuffix="_cen", rsuffix="_uni",
                                   how="inner")
                if not len(paired):
                    continue
                gap = paired["mean_cen"] - paired["mean_uni"]
                info = ceilings[(split, label)]
                n, ceiling = info["n_campaigns"], info["ceiling"]
                # the two arms must be over the SAME campaigns in a group, or
                # the difference is between populations
                same_cells = int((paired["size_cen"]
                                  != paired["size_uni"]).sum())
                rows.append({
                    "eval_split": split, "operating_point": point,
                    "group": label,
                    "n_campaigns": int(n),
                    "n_oracle_reachable": int(info["n_reachable"]),
                    "group_ceiling": ceiling,
                    "cells": int(len(paired)),
                    "cells_with_mismatched_campaign_sets": same_cells,
                    "centralized": float(paired["mean_cen"].mean()),
                    "union": float(paired["mean_uni"].mean()),
                    "gap_raw": float(gap.mean()),
                    "gap_normalised": float((gap / ceiling).mean()),
                    "cells_positive": int((gap > 0).sum()),
                    "cells_negative": int((gap < 0).sum()),
                    "cells_zero": int((gap == 0).sum()),
                    "floor_raw": FLOOR_CAMPAIGNS / n,
                    "floor_normalised": FLOOR_CAMPAIGNS / (n * ceiling),
                    "proportional_loss": float(
                        1 - paired["mean_uni"].mean() / paired["mean_cen"].mean()
                    ) if paired["mean_cen"].mean() else None,
                })
    return rows


def verdicts(rows) -> list[dict]:
    """The pre-registered outcome per (split, point).

    The DiD's floor is **two campaigns of the control group**, because a
    difference of differences cannot be resolved finer than its coarsest
    term. (A) needs the treatment gap above its floor, the control gap at or
    below its own, and the DiD above the DiD floor; (D) is the control gap
    exceeding the treatment gap beyond that floor; (B) is a control gap above
    its floor with the DiD at or below it; (C) is everything else.
    """
    frame = pd.DataFrame(rows)
    out = []
    for (split, point), chunk in frame.groupby(["eval_split",
                                               "operating_point"]):
        get = {r.group: r for r in chunk.itertuples()}
        if "treatment" not in get or "control" not in get:
            continue
        t, c = get["treatment"], get["control"]
        did_floor = c.floor_raw
        did_floor_norm = c.floor_normalised
        for metric, did, floor in (
            ("raw", t.gap_raw - c.gap_raw, did_floor),
            ("normalised", t.gap_normalised - c.gap_normalised, did_floor_norm),
        ):
            t_gap = t.gap_raw if metric == "raw" else t.gap_normalised
            c_gap = c.gap_raw if metric == "raw" else c.gap_normalised
            t_floor = t.floor_raw if metric == "raw" else t.floor_normalised
            c_floor = c.floor_raw if metric == "raw" else c.floor_normalised
            if c_gap - t_gap > floor:
                outcome = "D_REVERSED"
            elif (t_gap > t_floor and abs(c_gap) <= c_floor
                  and did > floor):
                outcome = "A_VISIBILITY_SPECIFIC"
            elif abs(c_gap) > c_floor and did <= floor:
                outcome = "B_NOT_SPECIFIC_TO_VISIBILITY"
            else:
                outcome = "C_NOT_RESOLVABLE"
            out.append({
                "eval_split": split, "operating_point": point,
                "metric": metric,
                "gap_treatment": t_gap, "gap_control": c_gap,
                "did": did, "did_floor": floor,
                "floor_treatment": t_floor, "floor_control": c_floor,
                "did_clears_floor": bool(abs(did) > floor),
                "outcome": outcome,
            })
    return out


def multiplicity(isolated_all) -> list[dict]:
    """How many institutions actually find the same campaign, per group.

    The pre-registration asserted that a fragmented campaign gets more
    independent shots in a union than a hub campaign does, which has "exactly
    one possible finder". That is measured here rather than assumed, because
    it is one of the three asymmetries the design claimed were conservative.
    """
    per = isolated_all[isolated_all.tier == "normal"]
    rows = []
    for split in SPLITS:
        for point in POINTS:
            k = per[(per.eval_split == split)
                    & (per.operating_point == point)
                    & (per.detected == True)]  # noqa: E712
            counts = k.groupby(
                ["visibility_target", "seed", "campaign_id", "group"]
            ).institution.nunique()
            for grp in ("fragmentable", "hub"):
                sub = counts[counts.index.get_level_values("group") == grp]
                if not len(sub):
                    continue
                rows.append({
                    "eval_split": split, "operating_point": point,
                    "group": grp,
                    "detected_campaign_cells": int(len(sub)),
                    "max_finders": int(sub.max()),
                    "mean_finders": float(sub.mean()),
                    "cells_with_more_than_one_finder": int((sub > 1).sum()),
                })
    return rows


def main() -> int:
    ceilings = per_group_ceilings()
    centralized, union = load_outcomes()
    rows = group_rows(centralized, union, ceilings)
    isolated_all = pd.read_csv(
        REFERENCE / "phase4_isolated_outcomes.csv", low_memory=False,
        usecols=["visibility_target", "seed", "operating_point", "eval_split",
                 "campaign_id", "group", "detected", "institution", "tier"])

    frame = pd.DataFrame(rows)
    frame.to_csv(REFERENCE / "phase4_control_group.csv", index=False)
    report = {
        "stage": "4.5",
        "pre_registered": "2026-12-10",
        "amended": "2026-12-10 (per-group ceilings; three conservative biases)",
        "inputs": [
            "docs/reference/phase4_centralized_outcomes.csv",
            "docs/reference/phase4_isolated_outcomes.csv",
            "docs/reference/evaluate_scorers.json (oracle_breakdown)",
            "docs/reference/evaluate_scorers.csv",
        ],
        "seed": None,
        "seed_note": "no stochastic step: every figure is a count or a mean "
                     "of counts over committed per-campaign rows",
        "floor_campaigns": FLOOR_CAMPAIGNS,
        "groups": {k: list(v) for k, v in GROUPS.items()},
        "ceilings": {
            f"{split}/{label}": value
            for (split, label), value in ceilings.items()
            if label != "_reconciles"
        },
        "ceiling_reconciliation": {
            split: ceilings[(split, "_reconciles")] for split in SPLITS
        },
        "verdicts": verdicts(rows),
        "multiplicity": multiplicity(isolated_all),
    }
    (REFERENCE / "phase4_control_group.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"wrote {REFERENCE / 'phase4_control_group.csv'} ({len(frame)} rows) "
          "and .json")
    for v in report["verdicts"]:
        if v["metric"] == "raw":
            print(f"  {v['eval_split']:7s} {v['operating_point']:12s} "
                  f"raw DiD {v['did']:+.4f} against floor {v['did_floor']:.4f} "
                  f"-> {v['outcome']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
