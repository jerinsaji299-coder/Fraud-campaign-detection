"""The Phase 4 comparison: isolated vs fedavg vs +evidence vs centralized.

**Rule 1, enforced rather than assumed.** Every contrast is a **paired
difference over identical cells**: per ``(target, seed, institution,
operating_point, eval_split, test_subset)`` for a per-institution reading, and
per ``(target, seed, operating_point, eval_split, test_subset)`` for the union
and for anything compared against centralized. If the two sides do not cover
exactly the same cells, :func:`paired` raises and names the difference. That
is a stop condition for the phase, so it must stop the code too - a comparison
over nearly-identical cells is the failure mode that looks like a result.

**Three things the pairing has to get right, and does.**

1. **An undefined cell removes the pair, not just its own side.** Stage 4.1's
   grid-edge policy leaves some ``(institution, operating point)`` cells
   undefined. If one arm is undefined there and the other is not, keeping the
   defined side would compare arm A over 8 institutions against arm B over 7.
   Both sides are dropped together and the count is reported.
2. **The ceilings must agree between arms.** 4.2 and 4.3 change scoring, never
   visibility, so every per-institution oracle ceiling must be identical
   across the four per-institution conditions. This is the measurable form of
   the stage 4.3 result that evidence cannot raise a ceiling, so it is checked
   on real data and raises if it ever fails.
3. **The per-institution mean is never a standard error.** The eight
   institutions are not exchangeable, so a difference is summarised by its
   mean over institutions together with its median, range and the number of
   institutions in which it has each sign - never by a t-statistic across
   them. Intervals come from the per-seed bootstrap already in the summary
   rows.

**The resolution floor: two campaigns, rendered per slice.** Campaign recall
is ``k / n_campaigns``, so the smallest difference it can express is one
campaign and the floor a difference must clear is **two of them** - twice the
metric's resolution. Every difference this module reports carries
``below_resolution_floor``, true when its absolute value is under that, so a
difference smaller than something the design cannot see is never presented as
an effect. The quantity corroborates independently: Phase 3 measures
model-seed noise at centralized as 0.661-0.696 recall and 0.74-0.78 relative
over five model seeds, which on test is a spread of exactly two campaigns of
56. Phase 4 holds the model seed fixed and varies the visibility assignment
instead, so that spread is not a noise estimate here - the resolution reading
is the primary one and needs no estimation at all.

**Corrected 2026-11-30: the floor is computed per row, not held as a
constant.** Until then the quantity was rendered as the two constants 0.0357
and 0.04, which is what two campaigns comes to *on the test / subset ``all``
slice alone*. ``n_campaigns`` is constant within an ``(eval_split,
test_subset)`` slice and runs from 2 to 76 across the twelve of them, so the
same constant was worth 0.07 to 2.71 campaigns and sat below **one** campaign
in 4,648 of the 8,040 defined rows - and on ``stress``/``fully_observed``,
which holds two campaigns in total, 14x below anything a real change could
express. :func:`resolution_floor` now renders two campaigns in each metric's
own units from the row's own denominator, and a group's floor is the mean of
its rows', which is the exact rendering of *two campaigns per institution*.
On the headline slice that returns 2/56 and nothing changes. The definition
did not move; its rendering outside that one slice was wrong.

**Where the floor cannot be cleared, the row is UNDECIDABLE, not below the
floor.** A slice holding two campaigns can express a difference of at most
two campaigns, so two campaigns is its whole range: every difference in it is
under the floor, and always will be, whatever any arm does.
``below_resolution_floor`` would then read as *"no effect"* across a whole
column of the table when the true statement is *"no effect of the required
size is expressible here"*. Those are different claims, and this project
separates them elsewhere - a campaign the oracle cannot reach is not a
campaign a model failed on, and the `f1` point's degenerate cells are
reported as undefined rather than as zero. So
:func:`max_expressible_difference` is computed beside the floor, and a row
whose floor is not below it carries ``floor_decidable`` false,
``floor_undecidable_reason`` saying why, and ``below_resolution_floor``
**null** - no verdict, rather than a verdict that cannot be wrong. Per row
the test reduces to ``n_campaigns <= 2`` in both metrics; a count of
below-floor rows therefore has a denominator, and every count this module
reports names it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import constants
from . import centralized as centralized_mod, evidence, fedavg, isolated

#: The four per-institution conditions, floor first.
PER_INSTITUTION_CONDITIONS = (
    isolated.CONDITION,
    fedavg.CONDITION,
    evidence.CONDITION_EVIDENCE,
    evidence.CONDITION_FEDAVG_EVIDENCE,
)

#: **Two campaigns**: twice the resolution of every metric here, and the
#: quantity a Phase 4 difference must clear before it is written up as an
#: effect. It is a *count*, not a recall - :func:`resolution_floor` renders it
#: in a metric's own units from the row's own denominator. See the module
#: docstring for what holding it as a constant got wrong, and README 4a for
#: the Phase 3 model-seed spread that independently equals it on test.
FLOOR_CAMPAIGNS = 2

#: What each metric's resolution is formed from, as column names multiplied
#: together. ``campaign_recall`` is ``k / n_campaigns``, so one campaign is
#: ``1 / n_campaigns``. ``recall_relative_to_ceiling`` is that over
#: ``oracle_recall`` on the same denominator, so its step is one
#: *oracle-reachable* campaign, ``1 / (n_campaigns x oracle_recall)``.
#:
#: A metric absent from here has no floor, and its rows carry
#: ``resolution_floor`` **None** - never 0, which would flag nothing, and
#: never a constant borrowed from a metric whose units it does not share.
FLOOR_DENOMINATOR = {
    "campaign_recall": ("n_campaigns",),
    "recall_relative_to_ceiling": ("n_campaigns", "oracle_recall"),
}

#: The contrasts, in the order the report presents them. Each one answers a
#: question that the other arms cannot, which is why all of them are reported
#: rather than only the headline.
CONTRASTS = (
    {
        "name": "fedavg - isolated",
        "baseline": isolated.CONDITION,
        "treatment": fedavg.CONDITION,
        "question": "what does sharing MODEL KNOWLEDGE buy, at unchanged visibility",
    },
    {
        "name": "evidence - isolated",
        "baseline": isolated.CONDITION,
        "treatment": evidence.CONDITION_EVIDENCE,
        "question": "what does sharing BOUNDARY EVIDENCE buy, own model (4.3a vs 4.1)",
    },
    {
        "name": "fedavg_evidence - fedavg",
        "baseline": fedavg.CONDITION,
        "treatment": evidence.CONDITION_FEDAVG_EVIDENCE,
        "question": "what does boundary evidence buy UNDER federation (4.3b vs 4.2)",
    },
    {
        "name": "fedavg_evidence - isolated",
        "baseline": isolated.CONDITION,
        "treatment": evidence.CONDITION_FEDAVG_EVIDENCE,
        "question": "both mechanisms together, against the floor",
    },
    {
        "name": "fedavg_evidence - evidence",
        "baseline": evidence.CONDITION_EVIDENCE,
        "treatment": evidence.CONDITION_FEDAVG_EVIDENCE,
        "question": "does score averaging still add anything once evidence is shared",
    },
)

#: Cell keys for the two pairing granularities.
PER_INSTITUTION_KEYS = (
    "visibility_target", "seed", "institution", "operating_point",
    "eval_split", "test_subset",
)
CELL_KEYS = (
    "visibility_target", "seed", "operating_point", "eval_split", "test_subset",
)

#: The metrics a contrast is taken on. Relative recall is the one the phase
#: argues about, because each arm is measured against its own ceiling; raw
#: recall is carried beside it so a reader can see both.
METRICS = ("campaign_recall", "recall_relative_to_ceiling")


# ---------------------------------------------------------------------------
# the resolution floor
# ---------------------------------------------------------------------------


class NoResolution(RuntimeError):
    """A difference exists on a row whose metric has no resolution.

    ``2 / n_campaigns`` needs a campaign to count, and
    ``2 / (n_campaigns x oracle_recall)`` needs an oracle-reachable one. Both
    denominators are positive wherever the metric itself is defined:
    :func:`evaluation.evaluate.recall_relative_to_ceiling` returns ``None`` at
    a zero ceiling, and a slice holding no campaigns has no recall to report.
    Measured over 4.1's 8,040 defined rows, no row carries a value for either
    metric alongside a non-positive denominator for it.

    So this is **asserted, not guarded**. A guard would have to invent a floor
    for such a row - ``inf`` flags everything, ``nan`` and 0 flag nothing -
    and each of those is a claim about a difference nobody measured. If it
    ever raises, something upstream produced a number out of an empty
    denominator, and that is the finding.
    """


def _resolution_denominator(metric: str, values: dict, *, where: str):
    """The product of ``metric``'s :data:`FLOOR_DENOMINATOR` columns.

    ``None`` for a metric with no entry, which is how a difference on a metric
    whose resolution is undefined comes to carry no floor rather than a
    borrowed one. Raises :class:`NoResolution` on a denominator that is not
    positive, rather than returning ``inf`` or ``nan``.
    """
    columns = FLOOR_DENOMINATOR.get(metric)
    if columns is None:
        return None
    denominator = 1.0
    for column in columns:
        value = values[column]
        denominator *= float("nan") if value is None else float(value)
    if not denominator > 0:
        shown = " x ".join(f"{c}={values[c]!r}" for c in columns)
        raise NoResolution(
            f"{metric} has a difference at {where or 'an unnamed cell'} but no "
            f"resolution there: {shown} gives a denominator of {denominator!r}, "
            f"so {FLOOR_CAMPAIGNS} campaigns cannot be expressed in this "
            "metric's units. Every row that carries a value for this metric "
            "has a positive denominator for it, so a difference here means a "
            "number was produced out of an empty denominator upstream. That is "
            "the finding; do not relax this into a guard, which would have to "
            "invent a floor for a difference nobody measured."
        )
    return denominator


def resolution_floor(
    metric: str,
    n_campaigns=None,
    oracle_recall=None,
    *,
    where: str = "",
) -> float | None:
    """:data:`FLOOR_CAMPAIGNS` campaigns, in ``metric``'s own units.

    ``None`` for a metric with no entry in :data:`FLOOR_DENOMINATOR`. Raises
    :class:`NoResolution` on a denominator that is not positive.
    """
    denominator = _resolution_denominator(
        metric,
        {"n_campaigns": n_campaigns, "oracle_recall": oracle_recall},
        where=where,
    )
    return None if denominator is None else FLOOR_CAMPAIGNS / denominator


def max_expressible_difference(
    metric: str,
    n_campaigns=None,
    oracle_recall=None,
    *,
    where: str = "",
) -> float | None:
    """The largest difference ``metric`` can take on this row, in its units.

    Every metric here is ``k / D`` for an integer count of campaigns ``k`` in
    ``0 .. n_campaigns`` over a denominator fixed by the slice, so the whole
    range it can express is ``n_campaigns`` steps of ``1 / D`` - that is,
    ``n_campaigns / D``. For ``campaign_recall`` that is 1.0 on every row. For
    ``recall_relative_to_ceiling`` it is ``1 / oracle_recall``, which is
    **above 1 wherever the oracle does not reach everything**, and it has to
    be: the ratio is not bounded by 1 off the ``oracle_reachable`` subset,
    because the oracle keeps exactly the laundering edges and a model keeps
    whatever scores above tau, so a model can detect a campaign the oracle
    declines (:func:`evaluation.evaluate.recall_relative_to_ceiling` records
    the measured case). Assuming 1.0 for both metrics would therefore have
    called slices undecidable that are not.

    Compared against :func:`resolution_floor` the row-level test reduces to
    ``n_campaigns <= FLOOR_CAMPAIGNS`` in both metrics, since the floor is
    :data:`FLOOR_CAMPAIGNS` steps and the range is ``n_campaigns`` of them.
    The denominator cancels, which is why the reduction is the same for a
    metric measured against a ceiling as for one measured against the slice.
    """
    columns = FLOOR_DENOMINATOR.get(metric)
    if columns is None:
        return None
    if "n_campaigns" not in columns:
        raise NoResolution(
            f"{metric}'s resolution is not formed from n_campaigns at "
            f"{where or 'an unnamed cell'}, so how many steps of it the metric "
            "can express is unknown and the largest expressible difference "
            "cannot be stated. Give the step count explicitly rather than "
            "assuming a range of 1.0, which is only true of a metric measured "
            "against its own slice."
        )
    denominator = _resolution_denominator(
        metric,
        {"n_campaigns": n_campaigns, "oracle_recall": oracle_recall},
        where=where,
    )
    return float(n_campaigns) / denominator


# ---------------------------------------------------------------------------
# pairing
# ---------------------------------------------------------------------------


class NonIdenticalCells(RuntimeError):
    """Raised when a contrast would compare over cells that do not match.

    A stop condition for the phase, and therefore for the code. The message
    names what is missing from which side, because the useful next action is
    always to find the run that did not finish rather than to relax the rule.
    """


def usable(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows with a defined operating point and a value to compare.

    ``defined`` is false where the grid-edge policy or an unaffordable budget
    left a cell with no operating point. Such a cell was not measured, so it
    cannot enter a difference - and neither can its partner.
    """
    out = frame
    if "defined" in out.columns:
        out = out[out["defined"].astype(str).str.lower().isin({"true", "1"})]
    return out


#: Columns carried through a pairing that are **not** metrics and are never
#: differenced: they describe how each side's number was produced. A paired
#: difference whose cells were chosen out of flat F1 curves on one side and
#: real maxima on the other is not the same comparison as one where both were
#: real, so the count travels with the difference the way the binding-budget
#: count travels with a pooled budget number.
CONTEXT_COLUMNS = ("f1_degenerate",)

#: Columns a pairing carries because the floors are computed from them, and
#: for no other reason. They describe **visibility** - how many campaigns a
#: slice holds, and how much of that the oracle reaches - which 4.2 and 4.3
#: must leave untouched, so :func:`check_ceilings_agree` raises if either
#: moves between the per-institution arms. :func:`paired` records how far
#: apart the two sides were instead of asserting it a second time, because
#: the union-against-centralized pairing compares two differently built
#: oracles and :func:`check_union_ceiling_matches_centralized` deliberately
#: *reports* that disagreement rather than stopping on it.
#:
#: The floor is read off the **baseline** side, so the quantity a difference
#: is judged against is the one it was measured *from*.
DENOMINATOR_COLUMNS = ("n_campaigns", "oracle_recall")

#: The splits where the union ceiling is REQUIRED to equal the centralized
#: ceiling, and where a disagreement is a stop rather than a record.
#:
#: **Narrowed from "anywhere" on 2026-12-07, after session F measured the
#: exception.** The claim is that the oracle's reach is a property of which
#: accounts exist and not of who holds them. That is not a theorem about the
#: two objects actually compared here: the centralized side is the reach of
#: the UNMASKED oracle, while the union side is the union over institutions
#: of each MASKED oracle's reach (``isolated.union_outcomes`` over
#: ``ev.oracle_results``). Masking removes rows, the oracle's clusters are
#: connected components of laundering transactions only, and the frozen
#: matching rule needs purity >= 0.5 **and** >= 3 of the campaign's accounts
#: - so a component that is too impure to match in the whole graph can split
#: into one that matches inside a restricted view. The union can therefore
#: reach a campaign the centralized oracle cannot. It is the oracle's own
#: version of "a model can detect a campaign the oracle declines", which the
#: stage 4.4 pre-registration already names as not a defect.
#:
#: **What the equality had actually been measured on**: the 1% sample's 32
#: comparisons are 4 targets x 1 seed x **val and test** x 4 subsets - the
#: sample never evaluated ``stress``. Session F's full run reproduces the
#: equality exactly on those two splits at three seeds (**0 of 96**
#: comparisons differ, on the ceiling or on the subset membership) and finds
#: the disagreement confined to ``stress``: 57 of 76 campaigns for the union
#: against 56 of 76 for centralized, a difference of 1/76 = 0.0131579.
#:
#: So the stop keeps the scope it had evidence for. ``stress`` is recorded,
#: with the slices, rather than swept into a condition that was never
#: claimed there.
CEILING_EQUALITY_SPLITS = ("val", "test")


def paired(
    baseline: pd.DataFrame,
    treatment: pd.DataFrame,
    keys,
    metrics=METRICS,
    label: str = "",
) -> tuple[pd.DataFrame, dict]:
    """Treatment minus baseline, over exactly the cells both sides define.

    Returns the paired frame and a provenance dict recording how many cells
    each side had, how many pairs survived, and which cells were dropped
    because one side was undefined. Nothing is silently discarded.

    Raises :class:`NonIdenticalCells` when the two sides' cell *grids* differ
    - i.e. when a cell is absent altogether rather than present-but-undefined.
    An absent cell means a run did not cover it, which is a different problem
    from a cell the policy excluded, and it must not be papered over.
    """
    keys = list(keys)
    missing_cols = [
        c for c in keys if c not in baseline.columns or c not in treatment.columns
    ]
    if missing_cols:
        raise NonIdenticalCells(
            f"{label or 'contrast'}: missing key column(s) {missing_cols}"
        )

    # Duplicate keys would make the merge below a cross product and inflate
    # `n_pairs` - the one number a reader uses to judge how much the
    # difference rests on. Caught here rather than discovered from a
    # suspiciously round denominator.
    for side, frame in (("baseline", baseline), ("treatment", treatment)):
        counts = frame.groupby(keys, dropna=False).size()
        repeated = counts[counts > 1]
        if len(repeated):
            raise NonIdenticalCells(
                f"{label or 'contrast'}: the {side} has {len(repeated)} "
                f"duplicated cell key(s), e.g. {repeated.index[0]} appearing "
                f"{int(repeated.iloc[0])} times. A merge on a duplicated key "
                "is a cross product, so every pair count downstream would be "
                "inflated. Deduplicate the input or widen the key."
            )

    left_all = set(map(tuple, baseline[keys].to_numpy().tolist()))
    right_all = set(map(tuple, treatment[keys].to_numpy().tolist()))
    only_left = left_all - right_all
    only_right = right_all - left_all
    if only_left or only_right:
        raise NonIdenticalCells(
            f"{label or 'contrast'}: the two arms do not cover the same cells. "
            f"{len(only_left)} cell(s) only in the baseline "
            f"(e.g. {sorted(only_left)[:3]}), "
            f"{len(only_right)} only in the treatment "
            f"(e.g. {sorted(only_right)[:3]}). A paired comparison over "
            "non-identical cells is not a paired comparison; find the run that "
            "did not finish."
        )

    left = usable(baseline)
    right = usable(treatment)
    left_defined = set(map(tuple, left[keys].to_numpy().tolist()))
    right_defined = set(map(tuple, right[keys].to_numpy().tolist()))
    both = left_defined & right_defined
    dropped = sorted((left_defined | right_defined) - both)

    cols = keys + [m for m in metrics if m in left.columns and m in right.columns]
    cols += [
        c for c in CONTEXT_COLUMNS + DENOMINATOR_COLUMNS
        if c in left.columns and c in right.columns
    ]
    merged = left[cols].merge(
        right[cols], on=keys, suffixes=("_baseline", "_treatment"), how="inner"
    )
    for metric in metrics:
        a, b = f"{metric}_baseline", f"{metric}_treatment"
        if a in merged.columns and b in merged.columns:
            merged[f"d_{metric}"] = (
                pd.to_numeric(merged[b], errors="coerce")
                - pd.to_numeric(merged[a], errors="coerce")
            )

    # How far apart the two sides' floor denominators were. Reported, not
    # raised: `check_ceilings_agree` stops the per-institution arms if either
    # moves, and the union-against-centralized pairing is deliberately
    # allowed to report its ceiling disagreement instead of stopping on it.
    # 0.0 means they agreed on every paired row; None means the pairing did
    # not carry that column, which is also what makes the floor unavailable.
    disagreement = {}
    for column in DENOMINATOR_COLUMNS:
        a, b = f"{column}_baseline", f"{column}_treatment"
        if a not in merged.columns or b not in merged.columns:
            disagreement[column] = None
            continue
        delta = (
            pd.to_numeric(merged[b], errors="coerce")
            - pd.to_numeric(merged[a], errors="coerce")
        ).abs()
        disagreement[column] = (
            float(delta.max()) if delta.notna().any() else 0.0
        )

    provenance = {
        "label": label,
        "cells_in_grid": len(left_all),
        "pairs_compared": int(len(merged)),
        "pairs_dropped_undefined_on_one_side": len(dropped),
        "dropped_cells": [list(c) for c in dropped[:20]],
        "denominator_disagreement": disagreement,
    }
    return merged, provenance


# ---------------------------------------------------------------------------
# checks that must hold before any difference is reported
# ---------------------------------------------------------------------------


def check_ceilings_agree(
    frames: dict[str, pd.DataFrame], keys=PER_INSTITUTION_KEYS
) -> dict:
    """Every per-institution condition must share every oracle ceiling - and
    every campaign count.

    The measurable form of the stage 4.3 result: 4.2 and 4.3 change what a
    model knows, never which rows it has, so the visibility mask - and hence
    the oracle through it - is identical across all four arms. If this ever
    fails, a condition has moved visibility and no contrast built on it means
    anything, so it raises.

    ``n_campaigns`` is checked alongside the ceiling, added 2026-11-30 with
    the per-slice resolution floor. It is the denominator of
    ``campaign_recall`` and of that metric's floor, and it is a property of
    the split and subset rather than of scoring, so it has to agree for the
    same reason the ceiling does. It was **not** checked before, which was a
    gap independent of the floor: two arms counting different campaigns would
    have produced a difference between two recalls taken over different
    denominators, and nothing would have said so. It is verified constant
    within a ceiling cell over 4.1's rows, so it adds no duplicate rows to the
    de-duplicated frame this merges.

    NaN is checked as a *pattern* rather than a value, because ``max()`` skips
    it: one side missing a ceiling where the other has one is a disagreement
    that a difference of NaN would otherwise hide.
    """
    keys = [k for k in keys if k != "operating_point"]
    frames = {
        condition: frame for condition, frame in sorted(frames.items())
        if "oracle_recall" in frame.columns
    }
    columns = ["oracle_recall"] + (
        ["n_campaigns"]
        if frames and all("n_campaigns" in f.columns for f in frames.values())
        else []
    )
    #: What each column is, for a message a reader acts on. The column name
    #: travels with the words so the reader knows where to look.
    called = {
        "oracle_recall": "oracle ceiling",
        "n_campaigns": "campaign count",
    }
    reference = None
    report = {}
    for condition, frame in frames.items():
        ceiling = (
            usable(frame)[keys + columns]
            .drop_duplicates()
            .sort_values(keys)
            .reset_index(drop=True)
        )
        report[condition] = int(len(ceiling))
        if reference is None:
            reference, reference_name = ceiling, condition
            continue
        merged = reference.merge(
            ceiling, on=keys, suffixes=("_ref", "_this"), how="inner"
        )
        for column in columns:
            here, there = f"{column}_this", f"{column}_ref"
            absent = merged[here].isna() != merged[there].isna()
            if bool(absent.any()):
                offending = merged.loc[absent.idxmax(), keys].to_dict()
                raise NonIdenticalCells(
                    f"condition {condition!r} has a {called[column]} "
                    f"({column}) on cells where {reference_name!r} does not, "
                    f"or the reverse "
                    f"({int(absent.sum())} cell(s), e.g. {offending}). A "
                    "present-against-absent denominator is a disagreement "
                    "that a numeric difference would report as NaN and skip."
                )
            delta = (
                pd.to_numeric(merged[here], errors="coerce")
                - pd.to_numeric(merged[there], errors="coerce")
            ).abs()
            worst = float(delta.max()) if delta.notna().any() else 0.0
            if worst > 1e-9:
                offending = merged.loc[delta.idxmax(), keys].to_dict()
                raise NonIdenticalCells(
                    f"condition {condition!r} has a different "
                    f"{called[column]} ({column}) from "
                    f"{reference_name!r} (max difference {worst:.6g} at "
                    f"{offending}). 4.2 and 4.3 must not change what an "
                    "institution can see; a moved ceiling or campaign count "
                    "means the visibility mask moved and every contrast built "
                    "on it is invalid."
                )
    return {
        "n_ceiling_cells": report,
        "columns_checked": columns,
        "max_disagreement": 0.0,
    }


def check_union_ceiling_matches_centralized(
    union: pd.DataFrame, centralized: pd.DataFrame
) -> dict:
    """The stage 4.1 claim, re-checked where it is claimed and recorded where
    it is not.

    The union's oracle and the centralized oracle must reach the same
    campaigns on the splits in :data:`CEILING_EQUALITY_SPLITS`, so both the
    ceiling and the **subset membership** must agree there: equal ceilings
    are what make ``centralized - union`` a pure detection difference, and
    equal ``n_campaigns`` is what makes the two sides an average over the
    same campaigns. ``agrees_in_scope`` is the pre-registered stop. Outside
    that scope the disagreement is reported per slice, with the reason the
    scope is what it is in :data:`CEILING_EQUALITY_SPLITS`.

    ``compared``, ``max_difference`` and ``agrees`` keep the meaning they had
    before 2026-12-07 - the whole grid, on the ceiling only - so an older
    report's fields still mean what they said.
    """
    keys = ["visibility_target", "seed", "eval_split", "test_subset"]
    # `n_campaigns` is the subset MEMBERSHIP check and is treated as optional:
    # a frame written before it was carried must report None for it rather
    # than claim agreement it never measured.
    columns = [
        c for c in ("oracle_recall", "n_campaigns")
        if c in union.columns and c in centralized.columns
    ]
    left = usable(union)[keys + columns].drop_duplicates()
    right = usable(centralized)[keys + columns].drop_duplicates()
    merged = left.merge(right, on=keys, suffixes=("_union", "_centralized"))
    if not len(merged):
        return {
            "scope": list(CEILING_EQUALITY_SPLITS),
            "compared": 0, "max_difference": None, "agrees": None,
            "agrees_in_scope": None, "in_scope": None, "out_of_scope": None,
            "by_slice": [],
        }

    for column in columns:
        merged[f"d_{column}"] = (
            pd.to_numeric(merged[f"{column}_centralized"], errors="coerce")
            - pd.to_numeric(merged[f"{column}_union"], errors="coerce")
        ).abs()
    has_campaigns = "n_campaigns" in columns

    def verdict(chunk: pd.DataFrame) -> dict:
        if not len(chunk):
            return {"compared": 0, "max_ceiling_difference": None,
                    "max_n_campaigns_difference": None, "agrees": None}
        ceiling = float(chunk["d_oracle_recall"].max())
        campaigns = (
            float(chunk["d_n_campaigns"].max()) if has_campaigns else None
        )
        return {
            "compared": int(len(chunk)),
            "max_ceiling_difference": ceiling,
            "max_n_campaigns_difference": campaigns,
            "agrees": bool(
                ceiling <= 1e-9 and (campaigns is None or campaigns <= 1e-9)
            ),
        }

    in_scope = merged[merged["eval_split"].isin(CEILING_EQUALITY_SPLITS)]
    out_scope = merged[~merged["eval_split"].isin(CEILING_EQUALITY_SPLITS)]

    by_slice = []
    for (split, subset), chunk in merged.groupby(
        ["eval_split", "test_subset"], dropna=False, sort=True
    ):
        row = verdict(chunk)
        if row["agrees"]:
            continue
        by_slice.append({
            "eval_split": split, "test_subset": subset,
            "in_scope": split in CEILING_EQUALITY_SPLITS,
            "cells": row["compared"],
            "ceiling_union": float(
                pd.to_numeric(chunk["oracle_recall_union"]).iloc[0]
            ),
            "ceiling_centralized": float(
                pd.to_numeric(chunk["oracle_recall_centralized"]).iloc[0]
            ),
            "n_campaigns_union": (
                float(pd.to_numeric(chunk["n_campaigns_union"]).iloc[0])
                if has_campaigns else None
            ),
            "n_campaigns_centralized": (
                float(pd.to_numeric(chunk["n_campaigns_centralized"]).iloc[0])
                if has_campaigns else None
            ),
            "max_ceiling_difference": row["max_ceiling_difference"],
            "max_n_campaigns_difference": row["max_n_campaigns_difference"],
        })

    worst = float(merged["d_oracle_recall"].max())
    scoped = verdict(in_scope)
    return {
        "scope": list(CEILING_EQUALITY_SPLITS),
        "scope_reason": (
            "the equality's only evidence was val and test - the 1% sample's "
            "32 comparisons are 4 targets x 1 seed x (val, test) x 4 subsets "
            "- and the two objects compared are the unmasked oracle's reach "
            "against the union of the MASKED oracles' reach, which masking "
            "can enlarge by splitting an impure cluster. See "
            "CEILING_EQUALITY_SPLITS"
        ),
        "compared": int(len(merged)),
        "max_difference": worst,
        "agrees": bool(worst <= 1e-9),
        "agrees_in_scope": scoped["agrees"],
        "in_scope": scoped,
        "out_of_scope": verdict(out_scope),
        "by_slice": by_slice,
    }


def ceiling_stop_required(check: dict | None) -> bool:
    """Does this ceiling verdict forbid reporting any difference?

    The decision itself, so a runner reads it rather than re-deriving it and
    a test can exercise every case. Added 2026-12-07: stage 4.4 pre-registered
    the disagreement as a stop in the README, the code wrote a `checks` field,
    and session F exited 0 with ``agrees: false`` and printed the headline.
    The stop is ``agrees_in_scope`` - :data:`CEILING_EQUALITY_SPLITS` says why
    the scope is what it is - and a *missing* verdict is NOT a stop, because
    an absent centralized arm is the ordinary case for 4.1 and 4.2.
    """
    return bool(check) and check.get("agrees_in_scope") is False


# ---------------------------------------------------------------------------
# summarising a difference
# ---------------------------------------------------------------------------


def _degenerate_counts(chunk: pd.DataFrame) -> dict:
    """How many rows on each side were flagged `f1_degenerate`.

    ``None`` when the column is absent, which means the arm was produced
    before the flag existed - it must not be read as zero, so the
    `compare-conditions` command refuses a frame that is missing it rather
    than reporting a quietly undercounted figure.
    """
    out = {}
    for side in ("baseline", "treatment"):
        column = f"f1_degenerate_{side}"
        if column not in chunk.columns:
            out[f"n_f1_degenerate_{side}"] = None
            continue
        values = chunk[column]
        out[f"n_f1_degenerate_{side}"] = int(
            values.map(lambda v: v is True or str(v).strip().lower() == "true").sum()
        )
    return out


def _denominator(chunk: pd.DataFrame, column: str):
    """The **baseline** side's floor denominator, or ``None`` if absent.

    :func:`paired` records how far the two sides were apart; the floor is
    taken from the baseline so the quantity a difference is judged against is
    the one it was measured *from*. The unsuffixed name is accepted too, for a
    frame that was never paired.
    """
    for name in (f"{column}_baseline", column):
        if name in chunk.columns:
            return pd.to_numeric(chunk[name], errors="coerce")
    return None


def summarise_difference(
    frame: pd.DataFrame, metric: str, group, unit: str
) -> list[dict]:
    """Mean, median and range of a paired difference, with its denominator.

    No standard error is taken across institutions: they are not exchangeable
    (institution 0 deterministically holds the dataset's largest bank), so a
    spread across them is a description of this fixed panel and not an
    estimate. ``n_positive`` / ``n_negative`` say in how many cells the
    difference had each sign, which is the honest robustness statement
    available here.
    """
    column = f"d_{metric}"
    if column not in frame.columns:
        return []
    # The floor is two campaigns in this metric's units, so it is read off the
    # same rows the mean is taken over and averaged with them: the mean of
    # per-row floors is exactly "two campaigns per institution", and it
    # reduces to 2/56 wherever every row in the group has 56 campaigns, which
    # is the whole of the test / subset `all` headline slice.
    needed = FLOOR_DENOMINATOR.get(metric, ())
    rows = []

    for key, chunk in frame.groupby(list(group), dropna=False, sort=True):
        values = pd.to_numeric(chunk[column], errors="coerce").dropna()
        if not len(values):
            continue
        mean = float(values.mean())
        row = dict(zip(group, key if isinstance(key, tuple) else (key,)))
        denominators = {c: _denominator(chunk, c) for c in needed}
        if needed and all(d is not None for d in denominators.values()):
            where = f"{unit} / {metric} at {dict(row)}"
            per_row = [
                {c: denominators[c].loc[i] for c in needed}
                for i in values.index
            ]
            floor = float(np.mean([
                resolution_floor(metric, **d, where=where) for d in per_row
            ]))
            # The largest difference these cells could express, averaged the
            # same way, so the two numbers are comparable term by term.
            span = float(np.mean([
                max_expressible_difference(metric, **d, where=where)
                for d in per_row
            ]))
            mean_campaigns = float(np.mean(
                [d["n_campaigns"] for d in per_row]
            ))
        else:
            floor = span = mean_campaigns = None
        # A floor that is not below what the slice can express cannot be
        # cleared by any difference, so "below the floor" would be a label
        # that is true whatever happens - it says nothing about an effect.
        undecidable = floor is not None and not floor < span
        reason = None
        if undecidable:
            reason = (
                f"UNDECIDABLE: {FLOOR_CAMPAIGNS} campaigns is {floor:.6g} "
                f"here, and these cells hold {mean_campaigns:.6g} campaigns on "
                f"average, so the largest difference they can express is "
                f"{span:.6g} - not above the floor. No difference of the "
                "required size can exist in this slice, whatever any arm does. "
                "This is not evidence of no effect, and it is not counted as "
                "below the floor."
            )
        # Is this difference a PURE DETECTION difference? Both sides must
        # divide by the same ceiling and average over the same campaigns.
        # On the row, not in a paragraph: session F reported 24 stress rows
        # whose two arms divided by 57/76 and 56/76, and the only place that
        # said so was a `checks` field in the report's json.
        purity = {}
        # `denom`, not `column`: `column` is the metric's difference column in
        # the enclosing scope, and rebinding it here made the SECOND group of
        # every call read `chunk["n_campaigns"]` as its values. Caught by
        # test_the_primary_points_sort_first the moment this was written.
        for denom, name in (("oracle_recall", "denominators_identical"),
                            ("n_campaigns", "subset_membership_identical")):
            a, b = f"{denom}_baseline", f"{denom}_treatment"
            if a not in chunk.columns or b not in chunk.columns:
                purity[name] = None
                purity[f"max_{denom}_difference"] = None
                continue
            delta = (
                pd.to_numeric(chunk.loc[values.index, b], errors="coerce")
                - pd.to_numeric(chunk.loc[values.index, a], errors="coerce")
            ).abs()
            worst_gap = float(delta.max()) if delta.notna().any() else 0.0
            purity[name] = bool(worst_gap <= 1e-9)
            purity[f"max_{denom}_difference"] = worst_gap
        both_known = (purity["denominators_identical"] is not None
                      and purity["subset_membership_identical"] is not None)
        purity["pure_detection_difference"] = (
            bool(purity["denominators_identical"]
                 and purity["subset_membership_identical"])
            if both_known else None
        )

        row.update({
            "unit": unit,
            "metric": metric,
            "n_pairs": int(len(values)),
            **purity,
            "mean_difference": mean,
            "median_difference": float(values.median()),
            "min_difference": float(values.min()),
            "max_difference": float(values.max()),
            "n_positive": int((values > 0).sum()),
            "n_zero": int((values == 0).sum()),
            "n_negative": int((values < 0).sum()),
            # how many of THESE pairs had a degenerate F1 curve on each side.
            # Counted over the same rows the mean is taken over, and reported
            # for every operating point: at a budget point it describes the
            # detector rather than the threshold's selection, which the
            # `degenerate_summary` docstring sets out. It informs
            # interpretation only - `f1` and `total_10` stay primary.
            **_degenerate_counts(chunk),
            "baseline_mean": float(
                pd.to_numeric(chunk[f"{metric}_baseline"], errors="coerce").mean()
            ),
            "treatment_mean": float(
                pd.to_numeric(chunk[f"{metric}_treatment"], errors="coerce").mean()
            ),
            # Two campaigns, and what two campaigns comes to on these rows.
            # `floor_campaigns` travels with it so a reader of one row can see
            # the quantity as well as its rendering, the way the degenerate
            # counts travel with a mean.
            "floor_campaigns": FLOOR_CAMPAIGNS,
            "resolution_floor": floor,
            "max_expressible_difference": span,
            # Null where there is no floor to decide against; false where
            # there is one and it cannot be cleared.
            "floor_decidable": None if floor is None else not undecidable,
            "floor_undecidable_reason": reason,
            # Null in BOTH of the cases above, which is why neither is read
            # off this column alone: `resolution_floor` null means the metric
            # has no floor, `floor_decidable` false means it has one that no
            # difference could clear.
            "below_resolution_floor": (
                None if floor is None or undecidable
                else bool(abs(mean) < floor)
            ),
        })
        rows.append(row)
    return rows


def compare(
    summaries: dict[str, pd.DataFrame],
    unions: dict[str, pd.DataFrame],
    centralized_rows: pd.DataFrame | None = None,
    progress=None,
) -> dict:
    """The whole Phase 4 comparison.

    ``summaries`` maps condition -> that condition's per-institution summary
    rows; ``unions`` maps condition -> its union rows; ``centralized_rows`` is
    stage 4.4's output. Any arm may be absent - the report then covers the
    contrasts it can form and lists the ones it skipped, which is what lets
    stage 4.3 be dropped without invalidating 4.1 / 4.2 / 4.4.
    """
    say = progress or (lambda *_: None)
    rows: list[dict] = []
    provenance: list[dict] = []
    skipped: list[dict] = []

    present = [c for c in PER_INSTITUTION_CONDITIONS if c in summaries]
    say("  conditions present: %s" % ", ".join(present) or "(none)")

    checks = {
        "ceilings_agree_across_conditions": check_ceilings_agree(
            {c: summaries[c] for c in present}
        ) if len(present) > 1 else {"n_ceiling_cells": {}, "max_disagreement": None},
    }

    # --- condition against condition ---------------------------------
    for contrast in CONTRASTS:
        base, treat = contrast["baseline"], contrast["treatment"]
        if base not in summaries or treat not in summaries:
            skipped.append({**contrast, "reason": "one arm not present"})
            continue
        for unit, keys, group, source in (
            ("per_institution", PER_INSTITUTION_KEYS,
             ("visibility_target", "seed", "operating_point", "eval_split",
              "test_subset"), summaries),
            ("union", CELL_KEYS,
             ("visibility_target", "seed", "operating_point", "eval_split",
              "test_subset"), unions),
        ):
            if base not in source or treat not in source:
                continue
            merged, prov = paired(
                source[base], source[treat], keys,
                label=f"{contrast['name']} [{unit}]",
            )
            provenance.append({**prov, "contrast": contrast["name"], "unit": unit})
            for metric in METRICS:
                for row in summarise_difference(merged, metric, group, unit):
                    rows.append({
                        "contrast": contrast["name"],
                        "baseline_condition": base,
                        "treatment_condition": treat,
                        "question": contrast["question"],
                        **row,
                    })

    # --- each arm against centralized --------------------------------
    if centralized_rows is not None and len(centralized_rows):
        checks["union_ceiling_equals_centralized"] = (
            check_union_ceiling_matches_centralized(
                pd.concat([unions[c] for c in unions], ignore_index=True),
                centralized_rows,
            ) if unions else {"compared": 0, "agrees": None}
        )
        for condition in present:
            for unit, source in (("union_vs_centralized", unions),):
                if condition not in source:
                    continue
                merged, prov = paired(
                    source[condition], centralized_rows, CELL_KEYS,
                    label=f"centralized - {condition} [{unit}]",
                )
                provenance.append({
                    **prov, "contrast": f"centralized - {condition}", "unit": unit,
                })
                for metric in METRICS:
                    for row in summarise_difference(
                        merged, metric,
                        ("visibility_target", "seed", "operating_point",
                         "eval_split", "test_subset"),
                        unit,
                    ):
                        rows.append({
                            "contrast": f"centralized - {condition}",
                            "baseline_condition": condition,
                            "treatment_condition": centralized_mod.CONDITION,
                            "question": (
                                "how much of the centralized result is still "
                                f"out of reach for {condition}"
                            ),
                            **row,
                        })
    else:
        skipped.append({
            "name": "centralized contrasts", "reason": "no centralized rows",
        })

    frame = pd.DataFrame(rows)
    if len(frame):
        frame["primary"] = frame["operating_point"].isin(isolated.PRIMARY_POINTS)
        frame = frame.sort_values(
            ["primary", "contrast", "visibility_target", "seed", "metric", "unit"],
            ascending=[False, True, False, True, True, True],
        ).reset_index(drop=True)

    return {
        "rows": frame.to_dict("records") if len(frame) else [],
        "checks": checks,
        "provenance": provenance,
        "skipped": skipped,
        "conditions_present": present,
        "centralized_present": bool(
            centralized_rows is not None and len(centralized_rows)
        ),
        "primary_points": list(isolated.PRIMARY_POINTS),
        "floor_campaigns": FLOOR_CAMPAIGNS,
        # Every count here names what it is out of. `below_floor` is over
        # DECIDABLE rows only: an undecidable row carries no verdict, so
        # including it would inflate "below the floor" with rows where that
        # label is unfalsifiable. The per-row sign counts (`n_positive` /
        # `n_zero` / `n_negative`) are a different denominator again - the
        # institution-cells inside one group - and they include undecidable
        # groups, because a direction is expressible where a size is not.
        "floor_decision_counts": _floor_decision_counts(frame),
        # Measured off the rows just produced rather than restated from a
        # table, because the whole point of the 2026-11-30 correction is that
        # the floor is not one number. A min equal to a max means every row
        # this run compared came from one slice.
        "resolution_floor_observed": {
            metric: (
                {
                    "min": float(
                        frame.loc[frame.metric == metric, "resolution_floor"].min()
                    ),
                    "max": float(
                        frame.loc[frame.metric == metric, "resolution_floor"].max()
                    ),
                }
                if len(frame)
                and "resolution_floor" in frame.columns
                and frame.loc[frame.metric == metric, "resolution_floor"].notna().any()
                else None
            )
            for metric in METRICS
        },
    }


def _floor_decision_counts(frame: pd.DataFrame) -> dict:
    """Per metric: how many rows got each floor verdict, and out of what.

    `undecidable` rows are excluded from `below_floor` and `at_or_above_floor`
    both, so those two sum to `decidable` and not to `rows`. The slices that
    came out undecidable are named, because that is a property of the slice
    and not of any arm - it will be the same list in every later stage.
    """
    out = {}
    for metric in METRICS:
        if not len(frame) or "metric" not in frame.columns:
            out[metric] = None
            continue
        chunk = frame[frame.metric == metric]
        if not len(chunk):
            out[metric] = None
            continue
        decidable = chunk.get("floor_decidable")
        below = chunk.get("below_resolution_floor")
        undecidable_rows = (
            chunk[decidable.eq(False)] if decidable is not None
            else chunk.iloc[:0]
        )
        slices = (
            sorted({
                f"{a}/{b}" for a, b in zip(
                    undecidable_rows.get("eval_split", []),
                    undecidable_rows.get("test_subset", []),
                )
            })
            if len(undecidable_rows) else []
        )
        out[metric] = {
            "rows": int(len(chunk)),
            "with_floor": int(chunk.resolution_floor.notna().sum())
            if "resolution_floor" in chunk.columns else 0,
            "decidable": int(decidable.eq(True).sum())
            if decidable is not None else 0,
            "undecidable": int(len(undecidable_rows)),
            "below_floor": int(below.eq(True).sum())
            if below is not None else 0,
            "at_or_above_floor": int(below.eq(False).sum())
            if below is not None else 0,
            "undecidable_slices": slices,
            "denominator": (
                "below_floor and at_or_above_floor are out of `decidable` and "
                "sum to it; `undecidable` rows (floor >= the largest "
                "difference the slice can express) carry no "
                "below_resolution_floor verdict and are in neither; rows "
                "without a floor at all are in `rows` only"
            ),
        }
    return out


def headline(rows, split: str = "test", subset: str = "all") -> pd.DataFrame:
    """The primary-point view: `f1` and `total_10`, test, subset `all`."""
    frame = pd.DataFrame(rows)
    if not len(frame):
        return frame
    keep = (
        frame["operating_point"].isin(isolated.PRIMARY_POINTS)
        & (frame["eval_split"] == split)
        & (frame["test_subset"] == subset)
        & (frame["metric"] == "recall_relative_to_ceiling")
    )
    return frame[keep].sort_values(
        ["contrast", "unit", "visibility_target", "seed"],
        ascending=[True, True, False, True],
    ).reset_index(drop=True)


__all__ = [
    "CELL_KEYS",
    "CONTRASTS",
    "DENOMINATOR_COLUMNS",
    "FLOOR_CAMPAIGNS",
    "FLOOR_DENOMINATOR",
    "METRICS",
    "NoResolution",
    "NonIdenticalCells",
    "PER_INSTITUTION_CONDITIONS",
    "PER_INSTITUTION_KEYS",
    "check_ceilings_agree",
    "check_union_ceiling_matches_centralized",
    "ceiling_stop_required",
    "compare",
    "headline",
    "max_expressible_difference",
    "paired",
    "resolution_floor",
    "summarise_difference",
    "usable",
]
