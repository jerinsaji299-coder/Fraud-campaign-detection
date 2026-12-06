"""The Phase 4 comparison: rule 1, enforced rather than assumed.

This module is the one place a Phase 4 claim becomes a number, so the tests
are about the ways a difference could look fine and mean nothing:

1. **comparing over cells that are not the same cells** - a stop condition for
   the phase, so it must stop the code;
2. **a cell undefined on one side** - keeping the defined side would compare
   8 institutions against 7;
3. **a duplicated cell key** - the merge becomes a cross product and `n_pairs`,
   the one number a reader judges weight by, silently inflates;
4. **a ceiling that moved** - then a condition changed visibility and no
   contrast built on it means anything;
5. **a difference under two campaigns** - reported, but flagged, because one
   campaign is the smallest difference these metrics can express;
6. **a floor that means a different number of campaigns in each slice** - the
   2026-11-30 correction, and the one defect in this list that was shipped;
7. **a floor a slice could never clear** - then "below the floor" is true
   whatever any arm does, so it is not a finding about an arm, and reading a
   column of those flags as *no effect* is the mislabel the UNDECIDABLE mark
   exists to prevent.
"""

from __future__ import annotations

import pandas as pd
import pytest

from fraudcamp.federation import compare as compare_mod


def row(condition, target, seed, institution, point, recall, relative,
        split="test", subset="all", defined=True, ceiling=0.8928571428571429,
        n_campaigns=56):
    """One summary row, on the test / subset `all` headline slice by default.

    `n_campaigns=56` and `ceiling=50/56` are that slice's own numbers, which
    makes the floors here 2/56 raw and 2/(56 x 50/56) = 2/50 = **0.04 exactly**
    relative - the two constants the 2026-11-30 correction replaced. The tests
    below therefore pin the same values they pinned before the floor became
    per-row, which is the point: on this slice nothing changed.
    """
    return {
        "condition": condition, "visibility_target": target, "seed": seed,
        "institution": institution, "operating_point": point,
        "eval_split": split, "test_subset": subset, "defined": defined,
        "campaign_recall": recall, "recall_relative_to_ceiling": relative,
        "oracle_recall": ceiling, "n_campaigns": n_campaigns,
    }


def frame(condition, *, n_institutions=2, recall=0.4, relative=0.5,
          point="total_10", defined=True, ceiling=0.8928571428571429,
          n_campaigns=56, split="test", subset="all"):
    return pd.DataFrame([
        row(condition, 1.0, 0, i, point, recall, relative, defined=defined,
            ceiling=ceiling, n_campaigns=n_campaigns, split=split,
            subset=subset)
        for i in range(n_institutions)
    ])


GROUP = ("visibility_target", "seed", "operating_point", "eval_split",
         "test_subset")


# ---------------------------------------------------------------------------
# 1. non-identical cells stop the code
# ---------------------------------------------------------------------------


def test_cells_that_do_not_match_raise_and_name_the_difference():
    baseline = frame("isolated", n_institutions=3)
    treatment = frame("fedavg", n_institutions=2)
    with pytest.raises(compare_mod.NonIdenticalCells) as caught:
        compare_mod.paired(
            baseline, treatment, compare_mod.PER_INSTITUTION_KEYS,
            label="fedavg - isolated",
        )
    message = str(caught.value)
    assert "fedavg - isolated" in message
    assert "do not cover the same cells" in message
    assert "1 cell(s) only in the baseline" in message
    assert "did not finish" in message, "the message must say what to do"


def test_a_missing_key_column_raises_rather_than_producing_a_partial_pairing():
    baseline = frame("isolated")
    treatment = frame("fedavg").drop(columns=["institution"])
    with pytest.raises(compare_mod.NonIdenticalCells, match="missing key column"):
        compare_mod.paired(
            baseline, treatment, compare_mod.PER_INSTITUTION_KEYS,
        )


# ---------------------------------------------------------------------------
# 2. an undefined cell removes the pair, not just its own side
# ---------------------------------------------------------------------------


def test_an_undefined_cell_on_one_side_removes_the_pair():
    """POLICY: otherwise arm A is averaged over 8 and arm B over 7."""
    baseline = pd.DataFrame([
        row("isolated", 1.0, 0, 0, "f1", 0.4, 0.5),
        row("isolated", 1.0, 0, 1, "f1", None, None, defined=False),
    ])
    treatment = pd.DataFrame([
        row("fedavg", 1.0, 0, 0, "f1", 0.6, 0.7),
        row("fedavg", 1.0, 0, 1, "f1", 0.5, 0.6),
    ])
    merged, provenance = compare_mod.paired(
        baseline, treatment, compare_mod.PER_INSTITUTION_KEYS, label="x",
    )
    assert provenance["cells_in_grid"] == 2
    assert provenance["pairs_compared"] == 1, (
        "the pair whose baseline was undefined must be dropped entirely"
    )
    assert provenance["pairs_dropped_undefined_on_one_side"] == 1
    assert len(merged) == 1
    assert merged["d_campaign_recall"].iloc[0] == pytest.approx(0.2)


# ---------------------------------------------------------------------------
# 3. a duplicated key would inflate n_pairs
# ---------------------------------------------------------------------------


def test_a_duplicated_cell_key_raises_instead_of_inflating_n_pairs():
    """A merge on a duplicated key is a cross product.

    `n_pairs` is the number a reader uses to judge how much a difference
    rests on, so an inflated one is worse than a missing one.
    """
    baseline = frame("isolated")
    doubled = pd.concat([frame("fedavg"), frame("fedavg")], ignore_index=True)
    with pytest.raises(compare_mod.NonIdenticalCells) as caught:
        compare_mod.paired(
            baseline, doubled, compare_mod.PER_INSTITUTION_KEYS, label="x",
        )
    message = str(caught.value)
    assert "duplicated cell key" in message
    assert "cross product" in message


# ---------------------------------------------------------------------------
# 4. the ceilings must agree across conditions
# ---------------------------------------------------------------------------


def test_the_ceilings_must_agree_across_every_per_institution_condition():
    """The measurable form of the stage 4.3 result.

    4.2 and 4.3 change what a model knows, never which rows it has, so every
    per-institution oracle ceiling must be identical across the four arms. A
    moved ceiling means the visibility mask moved.
    """
    agreeing = {
        "isolated": frame("isolated"),
        "fedavg": frame("fedavg"),
        "evidence": frame("evidence"),
    }
    report = compare_mod.check_ceilings_agree(agreeing)
    assert report["max_disagreement"] == 0.0
    assert set(report["n_ceiling_cells"]) == set(agreeing)

    moved = dict(agreeing)
    moved["evidence"] = frame("evidence", ceiling=0.75)
    with pytest.raises(compare_mod.NonIdenticalCells) as caught:
        compare_mod.check_ceilings_agree(moved)
    message = str(caught.value)
    assert "different oracle ceiling" in message
    assert "visibility mask moved" in message


def test_the_union_ceiling_is_checked_against_the_centralized_one():
    union = pd.DataFrame([
        {"visibility_target": 1.0, "seed": 0, "eval_split": "test",
         "test_subset": "all", "oracle_recall": 50 / 56, "defined": True},
    ])
    centralized = pd.DataFrame([
        {"visibility_target": 1.0, "seed": 0, "eval_split": "test",
         "test_subset": "all", "oracle_recall": 50 / 56, "defined": True},
    ])
    agrees = compare_mod.check_union_ceiling_matches_centralized(
        union, centralized
    )
    assert agrees["compared"] == 1
    assert agrees["agrees"] is True
    assert agrees["max_difference"] == pytest.approx(0.0)

    centralized.loc[0, "oracle_recall"] = 0.95
    disagrees = compare_mod.check_union_ceiling_matches_centralized(
        union, centralized
    )
    assert disagrees["agrees"] is False
    assert disagrees["max_difference"] > 0


def _ceiling_frames(stress_union_ceiling=0.75, stress_union_n=57):
    """A union arm and a centralized arm over three splits and one subset.

    Defaults are session F's measured numbers: agreeing on val and test,
    disagreeing on stress at 57 of 76 against 56 of 76.
    """
    rows_union, rows_cen = [], []
    for split, ceiling, n in (("val", 0.7692307692, 26),
                              ("test", 50 / 56, 56),
                              ("stress", stress_union_ceiling,
                               stress_union_n)):
        rows_union.append({
            "visibility_target": 1.0, "seed": 0, "eval_split": split,
            "test_subset": "all", "oracle_recall": ceiling,
            "n_campaigns": n, "defined": True,
        })
    for split, ceiling, n in (("val", 0.7692307692, 26),
                              ("test", 50 / 56, 56),
                              ("stress", 56 / 76, 56)):
        rows_cen.append({
            "visibility_target": 1.0, "seed": 0, "eval_split": split,
            "test_subset": "all", "oracle_recall": ceiling,
            "n_campaigns": n, "defined": True,
        })
    return pd.DataFrame(rows_union), pd.DataFrame(rows_cen)


def test_the_ceiling_stop_is_scoped_to_the_splits_the_equality_was_shown_on():
    """Session F, 2026-12-06: the claim held on val and test and failed on
    stress, and the 1% sample that was its only evidence never ran stress.

    The scope is frozen in `CEILING_EQUALITY_SPLITS` with its reason, and
    `agrees_in_scope` - not `agrees` - is the pre-registered stop.
    """
    assert compare_mod.CEILING_EQUALITY_SPLITS == ("val", "test")
    union, centralized = _ceiling_frames()
    out = compare_mod.check_union_ceiling_matches_centralized(
        union, centralized)

    # the whole-grid fields keep the meaning they had before the narrowing,
    # so an older report's numbers still mean what they said
    assert out["compared"] == 3
    assert out["agrees"] is False
    assert out["max_difference"] == pytest.approx(1 / 76)

    # the stop
    assert out["agrees_in_scope"] is True
    assert out["in_scope"]["compared"] == 2
    assert out["in_scope"]["max_ceiling_difference"] == pytest.approx(0.0)
    assert out["in_scope"]["max_n_campaigns_difference"] == pytest.approx(0.0)
    assert out["scope"] == ["val", "test"]
    assert "never evaluated" in out["scope_reason"] or \
        "val and test" in out["scope_reason"]

    # and the exception is RECORDED, per slice, with both sides' numbers
    assert out["out_of_scope"]["compared"] == 1
    assert out["out_of_scope"]["agrees"] is False
    assert [(r["eval_split"], r["test_subset"]) for r in out["by_slice"]] == [
        ("stress", "all")]
    slice_ = out["by_slice"][0]
    assert slice_["in_scope"] is False
    assert slice_["ceiling_union"] == pytest.approx(57 / 76)
    assert slice_["ceiling_centralized"] == pytest.approx(56 / 76)


def test_a_disagreement_inside_the_scope_is_still_a_stop():
    """Narrowing is not weakening: val and test must still agree exactly."""
    union, centralized = _ceiling_frames()
    centralized.loc[centralized.eval_split == "test", "oracle_recall"] = 0.95
    out = compare_mod.check_union_ceiling_matches_centralized(
        union, centralized)
    assert out["agrees_in_scope"] is False
    assert out["in_scope"]["max_ceiling_difference"] > 0
    assert [(r["eval_split"], r["in_scope"]) for r in out["by_slice"]] == [
        ("stress", False), ("test", True)]


def test_the_subset_membership_is_checked_and_not_only_the_ceiling():
    """`stress/oracle_reachable` has ceiling 1.0 on both sides and 57
    campaigns against 56: equal denominators, different campaign SETS.

    A check on the ceiling alone reports that slice as agreeing, which is how
    the one n_campaigns disagreement in session F's provenance could have been
    missed.
    """
    union, centralized = _ceiling_frames(stress_union_ceiling=56 / 76)
    out = compare_mod.check_union_ceiling_matches_centralized(
        union, centralized)
    assert out["max_difference"] == pytest.approx(0.0)   # the ceilings agree
    assert out["out_of_scope"]["max_n_campaigns_difference"] == 1.0
    assert out["out_of_scope"]["agrees"] is False        # the membership does not
    assert out["by_slice"][0]["n_campaigns_union"] == 57
    assert out["by_slice"][0]["n_campaigns_centralized"] == 56


def test_a_frame_without_n_campaigns_reports_none_rather_than_agreement():
    union, centralized = _ceiling_frames()
    out = compare_mod.check_union_ceiling_matches_centralized(
        union.drop(columns=["n_campaigns"]), centralized)
    assert out["in_scope"]["max_n_campaigns_difference"] is None
    assert out["in_scope"]["agrees"] is True          # on the ceiling alone
    assert out["by_slice"][0]["n_campaigns_union"] is None


def test_the_stop_decision_is_a_function_and_a_missing_verdict_is_not_a_stop():
    """`compare-conditions` returns 5 on this, so the decision is testable.

    A missing verdict must NOT stop: no centralized arm is the ordinary case
    for a 4.1-only or 4.2-only comparison, and a stop there would make the
    stages that do not involve 4.4 unreportable.
    """
    assert compare_mod.ceiling_stop_required(
        {"agrees_in_scope": False}) is True
    assert compare_mod.ceiling_stop_required(
        {"agrees_in_scope": True}) is False
    # an out-of-scope disagreement alone is not a stop
    assert compare_mod.ceiling_stop_required(
        {"agrees": False, "agrees_in_scope": True}) is False
    # and nothing to judge is not a stop
    for empty in ({}, None, {"agrees_in_scope": None}, {"compared": 0}):
        assert compare_mod.ceiling_stop_required(empty) is False, empty


def test_a_difference_says_on_the_row_whether_it_is_a_pure_detection_one():
    """The flags that put session F's 24 stress rows on the row itself.

    The ceiling disagreement lived in a `checks` field in the report's json;
    a reader of a stress row had no way to see that its two arms divided by
    different numbers.
    """
    def side(ceiling, n, recall):
        return pd.DataFrame([{
            "visibility_target": 1.0, "seed": 0, "institution": 0,
            "operating_point": "total_10", "eval_split": "stress",
            "test_subset": "all", "defined": True,
            "campaign_recall": recall, "recall_relative_to_ceiling": recall / ceiling,
            "oracle_recall": ceiling, "n_campaigns": n,
        }])

    keys = list(compare_mod.CELL_KEYS)
    same, _ = compare_mod.paired(side(0.75, 76, 0.3), side(0.75, 76, 0.4), keys)
    out = compare_mod.summarise_difference(
        same, "recall_relative_to_ceiling", keys, "union_vs_centralized")[0]
    assert out["denominators_identical"] is True
    assert out["subset_membership_identical"] is True
    assert out["pure_detection_difference"] is True
    assert out["max_oracle_recall_difference"] == pytest.approx(0.0)

    moved, _ = compare_mod.paired(
        side(57 / 76, 76, 0.3), side(56 / 76, 76, 0.4), keys)
    out = compare_mod.summarise_difference(
        moved, "recall_relative_to_ceiling", keys, "union_vs_centralized")[0]
    assert out["denominators_identical"] is False
    assert out["subset_membership_identical"] is True
    assert out["pure_detection_difference"] is False
    assert out["max_oracle_recall_difference"] == pytest.approx(1 / 76)

    members, _ = compare_mod.paired(
        side(1.0, 57, 0.3), side(1.0, 56, 0.4), keys)
    out = compare_mod.summarise_difference(
        members, "recall_relative_to_ceiling", keys, "union_vs_centralized")[0]
    assert out["denominators_identical"] is True
    assert out["subset_membership_identical"] is False
    assert out["pure_detection_difference"] is False


# ---------------------------------------------------------------------------
# 5. the resolution floor: two campaigns, rendered per row
# ---------------------------------------------------------------------------


def test_a_difference_under_two_campaigns_is_flagged_not_hidden():
    """It is still reported - with `below_resolution_floor` true."""
    baseline = frame("isolated", relative=0.50)
    treatment = frame("fedavg", relative=0.52)      # +0.02, under the floor
    merged, _ = compare_mod.paired(
        baseline, treatment, compare_mod.PER_INSTITUTION_KEYS,
    )
    rows = compare_mod.summarise_difference(
        merged, "recall_relative_to_ceiling", GROUP, "per_institution",
    )
    assert len(rows) == 1
    assert rows[0]["mean_difference"] == pytest.approx(0.02)
    assert rows[0]["resolution_floor"] == pytest.approx(0.04)
    assert rows[0]["floor_campaigns"] == 2
    assert rows[0]["below_resolution_floor"] is True

    big = frame("fedavg", relative=0.62)            # +0.12, above the floor
    merged_big, _ = compare_mod.paired(
        baseline, big, compare_mod.PER_INSTITUTION_KEYS,
    )
    rows_big = compare_mod.summarise_difference(
        merged_big, "recall_relative_to_ceiling", GROUP, "per_institution",
    )
    assert rows_big[0]["below_resolution_floor"] is False


def test_the_floor_is_two_campaigns_of_this_rows_denominator_not_a_constant():
    """The 2026-11-30 correction, and the defect it corrects.

    `n_campaigns` is constant within an `(eval_split, test_subset)` slice and
    runs 2 to 76 across the twelve of them, so a constant 2/56 means two
    campaigns on `test`/`all` and something else on every other slice. On
    `stress`/`fully_observed`, which holds two campaigns in total, it means
    0.07 of one - a floor no real change can reach.
    """
    for subset, n_campaigns, campaigns_at_the_old_constant in (
        ("all", 56, 2.0),                      # the headline slice: unchanged
        ("no_shared_accounts", 76, 2.714),     # looser now, not stricter
        ("fully_observed", 2, 0.0714),         # 14x below its own resolution
    ):
        baseline = frame("isolated", recall=0.40, n_campaigns=n_campaigns,
                         split="stress", subset=subset)
        treatment = frame("fedavg", recall=0.45, n_campaigns=n_campaigns,
                          split="stress", subset=subset)
        merged, _ = compare_mod.paired(
            baseline, treatment, compare_mod.PER_INSTITUTION_KEYS,
        )
        out = compare_mod.summarise_difference(
            merged, "campaign_recall", GROUP, "per_institution",
        )[0]
        assert out["resolution_floor"] == pytest.approx(2.0 / n_campaigns), subset
        # what the old constant was worth on this slice, for the record
        assert (2.0 / 56.0) * n_campaigns == pytest.approx(
            campaigns_at_the_old_constant, abs=1e-3), subset

    # and on the headline slice it is still exactly the two old constants
    assert compare_mod.resolution_floor(
        "campaign_recall", n_campaigns=56) == pytest.approx(2 / 56)
    assert compare_mod.resolution_floor(
        "recall_relative_to_ceiling", n_campaigns=56,
        oracle_recall=50 / 56) == pytest.approx(0.04)


def test_a_floor_that_is_the_whole_slice_is_undecidable_not_below_it():
    """`stress`/`fully_observed` holds two campaigns, so two campaigns is
    everything it can express.

    Every difference there is under the floor, and always will be - so
    `below_resolution_floor` would be a label that no result could ever
    contradict, and a column of them reads as *no effect* where the true
    statement is *no effect of the required size is expressible here*. The
    row carries no verdict instead.
    """
    baseline = frame("isolated", recall=0.0, n_campaigns=2,
                     split="stress", subset="fully_observed")
    treatment = frame("fedavg", recall=0.5, n_campaigns=2,
                      split="stress", subset="fully_observed")
    merged, _ = compare_mod.paired(
        baseline, treatment, compare_mod.PER_INSTITUTION_KEYS,
    )
    out = compare_mod.summarise_difference(
        merged, "campaign_recall", GROUP, "per_institution",
    )[0]
    # the boundary case, and deliberately undecidable: the floor EQUALS the
    # range, so the only difference that could clear it is the maximum one.
    assert out["resolution_floor"] == pytest.approx(1.0)
    assert out["max_expressible_difference"] == pytest.approx(1.0)
    assert out["floor_decidable"] is False
    assert out["below_resolution_floor"] is None, (
        "an undecidable row must carry NO verdict. False would read as "
        "'cleared the floor' and True as 'no effect', and neither is a "
        "statement this slice can support"
    )
    assert "UNDECIDABLE" in out["floor_undecidable_reason"]
    assert "2 campaigns" in out["floor_undecidable_reason"]
    # the mean difference is a real 0.5, half the slice, and still undecided
    assert out["mean_difference"] == pytest.approx(0.5)

    # the same difference on the headline slice is decided, both ways
    decided = compare_mod.summarise_difference(
        compare_mod.paired(
            frame("isolated", recall=0.0), frame("fedavg", recall=0.5),
            compare_mod.PER_INSTITUTION_KEYS,
        )[0],
        "campaign_recall", GROUP, "per_institution",
    )[0]
    assert decided["floor_decidable"] is True
    assert decided["floor_undecidable_reason"] is None
    assert decided["below_resolution_floor"] is False


def test_the_relative_range_is_not_1_so_a_floor_above_1_can_still_be_cleared():
    """The largest expressible difference is derived, not assumed to be 1.0.

    `recall_relative_to_ceiling` is `k / c` for an oracle-reachable count `c`,
    so its range is `n_campaigns / c` - above 1 wherever the oracle does not
    reach everything, and it must be: the ratio is not bounded by 1 off the
    `oracle_reachable` subset, because a model can detect a campaign the
    oracle declines. Measured on 4.1's rows, 14 `val`/`fully_observed` groups
    carry a relative floor above 1.0 while their slice can express up to
    13.29, so a test of `floor >= 1.0` would call them undecidable when the
    floor is 2 campaigns of the 22 they hold.
    """
    ceiling = 1.65 / 22          # the oracle reaches 1.65 of 22 campaigns
    baseline = frame("isolated", relative=0.0, n_campaigns=22,
                     ceiling=ceiling, split="val", subset="fully_observed")
    treatment = frame("fedavg", relative=2.0, n_campaigns=22,
                      ceiling=ceiling, split="val", subset="fully_observed")
    merged, _ = compare_mod.paired(
        baseline, treatment, compare_mod.PER_INSTITUTION_KEYS,
    )
    out = compare_mod.summarise_difference(
        merged, "recall_relative_to_ceiling", GROUP, "per_institution",
    )[0]
    assert out["resolution_floor"] == pytest.approx(2 / 1.65)
    assert out["resolution_floor"] > 1.0
    assert out["max_expressible_difference"] == pytest.approx(22 / 1.65)
    assert out["floor_decidable"] is True, (
        "a floor above 1.0 is not unclearable: this metric's range is "
        "1 / oracle_recall, not 1"
    )
    assert out["below_resolution_floor"] is False
    # the ratio of the two is FLOOR_CAMPAIGNS / n_campaigns in every metric,
    # which is why the row-level test reduces to a campaign count
    assert out["resolution_floor"] / out["max_expressible_difference"] == (
        pytest.approx(compare_mod.FLOOR_CAMPAIGNS / 22)
    )


def test_a_metric_not_measured_in_campaigns_refuses_to_state_a_range(monkeypatch):
    """Assuming a range of 1.0 for a new metric would be a silent guess."""
    monkeypatch.setitem(
        compare_mod.FLOOR_DENOMINATOR, "some_future_rate", ("oracle_recall",),
    )
    with pytest.raises(compare_mod.NoResolution) as exc:
        compare_mod.max_expressible_difference(
            "some_future_rate", n_campaigns=56, oracle_recall=0.5,
            where="a new metric",
        )
    assert "not formed from n_campaigns" in str(exc.value)
    # the floor itself is still computable - it is the RANGE that is unknown
    assert compare_mod.resolution_floor(
        "some_future_rate", oracle_recall=0.5) == pytest.approx(4.0)


def test_an_undecidable_row_is_counted_in_neither_direction():
    """Every count names what it is out of, and undecidable rows are in
    `rows` and `undecidable` only."""
    rows = []
    for subset, n_campaigns in (("all", 56), ("fully_observed", 2)):
        merged, _ = compare_mod.paired(
            frame("isolated", recall=0.0, n_campaigns=n_campaigns,
                  split="stress", subset=subset),
            frame("fedavg", recall=0.5, n_campaigns=n_campaigns,
                  split="stress", subset=subset),
            compare_mod.PER_INSTITUTION_KEYS,
        )
        rows += compare_mod.summarise_difference(
            merged, "campaign_recall", GROUP, "per_institution",
        )
    counts = compare_mod._floor_decision_counts(pd.DataFrame(rows))
    raw = counts["campaign_recall"]
    assert raw["rows"] == 2
    assert raw["decidable"] == 1
    assert raw["undecidable"] == 1
    assert raw["below_floor"] + raw["at_or_above_floor"] == raw["decidable"], (
        "the two verdict counts must sum to the decidable rows, not to all "
        "of them - otherwise an undecidable row lands in one of them"
    )
    assert raw["at_or_above_floor"] == 1 and raw["below_floor"] == 0
    assert raw["undecidable_slices"] == ["stress/fully_observed"]
    assert "undecidable" in raw["denominator"]


def test_a_group_floor_is_the_mean_of_its_rows_floors():
    """Two campaigns PER INSTITUTION, which is what the mean is over.

    `oracle_reachable` is the one subset whose campaign count varies between
    institution-cells, so the group the mean is taken over can hold several
    denominators. The floor the mean is judged against is then the mean of
    the per-row floors: if every institution moved by exactly two campaigns,
    the mean difference would equal it.
    """
    baseline = pd.DataFrame([
        row("isolated", 1.0, 0, 0, "total_10", 0.0, 0.0, subset="oracle_reachable",
            n_campaigns=10),
        row("isolated", 1.0, 0, 1, "total_10", 0.0, 0.0, subset="oracle_reachable",
            n_campaigns=40),
    ])
    treatment = pd.DataFrame([
        row("fedavg", 1.0, 0, 0, "total_10", 2 / 10, 0.0, subset="oracle_reachable",
            n_campaigns=10),
        row("fedavg", 1.0, 0, 1, "total_10", 2 / 40, 0.0, subset="oracle_reachable",
            n_campaigns=40),
    ])
    merged, _ = compare_mod.paired(
        baseline, treatment, compare_mod.PER_INSTITUTION_KEYS,
    )
    out = compare_mod.summarise_difference(
        merged, "campaign_recall", GROUP, "per_institution",
    )[0]
    assert out["resolution_floor"] == pytest.approx((2 / 10 + 2 / 40) / 2)
    # both institutions moved by exactly two campaigns, so the mean sits ON
    # the floor and `abs(mean) < floor` is false by a hair, not by accident
    assert out["mean_difference"] == pytest.approx(out["resolution_floor"])
    assert out["below_resolution_floor"] is False


def test_a_difference_with_no_resolution_raises_rather_than_inventing_a_floor():
    """`stress`/`fully_observed` has a zero ceiling, so relative is undefined.

    Wherever the metric has no value there is no difference to flag, so this
    cannot arise from real rows - measured over 4.1's 8,040 defined rows, no
    row carries a value for a metric and a non-positive denominator for it.
    The point of raising is that a guard would have to invent a floor: `inf`
    flags everything, `nan` and 0 flag nothing, and each is a claim about a
    difference nobody measured.
    """
    baseline = frame("isolated", relative=0.5, ceiling=0.0, n_campaigns=2,
                     split="stress", subset="fully_observed")
    treatment = frame("fedavg", relative=0.9, ceiling=0.0, n_campaigns=2,
                      split="stress", subset="fully_observed")
    merged, _ = compare_mod.paired(
        baseline, treatment, compare_mod.PER_INSTITUTION_KEYS,
    )
    with pytest.raises(compare_mod.NoResolution) as caught:
        compare_mod.summarise_difference(
            merged, "recall_relative_to_ceiling", GROUP, "per_institution",
        )
    message = str(caught.value)
    assert "oracle_recall" in message
    assert "stress" in message and "fully_observed" in message
    assert "do not relax this into a guard" in message

    # the raw floor on the same rows is fine, because 2 campaigns is 1.0
    raw = compare_mod.summarise_difference(
        merged, "campaign_recall", GROUP, "per_institution",
    )[0]
    assert raw["resolution_floor"] == pytest.approx(1.0)


def test_a_pairing_without_the_denominators_carries_no_floor_rather_than_a_borrowed_one():
    """None, never 0 - which would flag nothing and read as "nothing was under"."""
    baseline = frame("isolated", relative=0.50).drop(columns=["n_campaigns"])
    treatment = frame("fedavg", relative=0.52).drop(columns=["n_campaigns"])
    merged, provenance = compare_mod.paired(
        baseline, treatment, compare_mod.PER_INSTITUTION_KEYS,
    )
    assert provenance["denominator_disagreement"]["n_campaigns"] is None
    out = compare_mod.summarise_difference(
        merged, "recall_relative_to_ceiling", GROUP, "per_institution",
    )[0]
    assert out["resolution_floor"] is None
    assert out["below_resolution_floor"] is None


def test_a_campaign_count_that_moved_between_arms_stops_the_code():
    """It never should: `n_campaigns` is a property of the slice, not of
    scoring. Unchecked until 2026-11-30, and a gap independent of the floor -
    two arms counting different campaigns would have produced a difference
    between two recalls taken over different denominators.
    """
    baseline = frame("isolated")
    treatment = frame("fedavg", n_campaigns=55)
    with pytest.raises(compare_mod.NonIdenticalCells) as caught:
        compare_mod.check_ceilings_agree(
            {"isolated": baseline, "fedavg": treatment}
        )
    assert "n_campaigns" in str(caught.value)

    agreeing = compare_mod.check_ceilings_agree(
        {"isolated": baseline, "fedavg": frame("fedavg")}
    )
    assert agreeing["columns_checked"] == ["oracle_recall", "n_campaigns"]


def test_a_difference_carries_its_spread_and_sign_counts_not_a_standard_error():
    """The institutions are not exchangeable, so no interval is taken over them."""
    baseline = pd.DataFrame([
        row("isolated", 1.0, 0, 0, "total_10", 0.4, 0.5),
        row("isolated", 1.0, 0, 1, "total_10", 0.4, 0.5),
        row("isolated", 1.0, 0, 2, "total_10", 0.4, 0.5),
    ])
    treatment = pd.DataFrame([
        row("fedavg", 1.0, 0, 0, "total_10", 0.9, 0.9),   # +0.4
        row("fedavg", 1.0, 0, 1, "total_10", 0.4, 0.5),   #  0.0
        row("fedavg", 1.0, 0, 2, "total_10", 0.1, 0.2),   # -0.3
    ])
    merged, _ = compare_mod.paired(
        baseline, treatment, compare_mod.PER_INSTITUTION_KEYS,
    )
    out = compare_mod.summarise_difference(
        merged, "recall_relative_to_ceiling",
        ("visibility_target", "seed", "operating_point", "eval_split",
         "test_subset"),
        "per_institution",
    )[0]
    assert out["n_pairs"] == 3
    assert out["mean_difference"] == pytest.approx((0.4 + 0.0 - 0.3) / 3)
    assert out["median_difference"] == pytest.approx(0.0)
    assert out["min_difference"] == pytest.approx(-0.3)
    assert out["max_difference"] == pytest.approx(0.4)
    assert (out["n_positive"], out["n_zero"], out["n_negative"]) == (1, 1, 1)
    # No interval across institutions, under any name. Asserted as an exact
    # key set rather than a substring scan, so adding one later fails here.
    assert set(out) == {
        "visibility_target", "seed", "operating_point", "eval_split",
        "test_subset", "unit", "metric", "n_pairs", "mean_difference",
        "median_difference", "min_difference", "max_difference",
        "n_positive", "n_zero", "n_negative", "baseline_mean",
        "treatment_mean", "floor_campaigns", "resolution_floor",
        "max_expressible_difference", "floor_decidable",
        "floor_undecidable_reason", "below_resolution_floor",
        "n_f1_degenerate_baseline", "n_f1_degenerate_treatment",
        # Added 2026-12-07, deliberately: whether the two sides divided by the
        # same ceiling and averaged over the same campaigns. Session F found
        # 24 rows where they did not, and the only record of it was a `checks`
        # field in the report's json rather than anything on the row.
        "denominators_identical", "max_oracle_recall_difference",
        "subset_membership_identical", "max_n_campaigns_difference",
        "pure_detection_difference",
    }, (
        "the per-institution summary gained or lost a field. The eight "
        "institutions are not exchangeable, so nothing resembling a standard "
        "error, confidence interval or t-statistic across them may be added "
        "here - update this list deliberately if the change is intended."
    )


# ---------------------------------------------------------------------------
# dropping 4.3 leaves a complete result with the gaps NAMED
# ---------------------------------------------------------------------------


def test_dropping_the_evidence_arms_names_the_contrasts_it_cannot_form():
    summaries = {"isolated": frame("isolated"), "fedavg": frame("fedavg")}
    unions = {}
    out = compare_mod.compare(summaries, unions, None)
    assert out["conditions_present"] == ["isolated", "fedavg"]
    produced = {r["contrast"] for r in out["rows"]}
    assert "fedavg - isolated" in produced
    skipped = {s.get("name") for s in out["skipped"]}
    for missing in ("evidence - isolated", "fedavg_evidence - fedavg",
                    "fedavg_evidence - isolated", "fedavg_evidence - evidence"):
        assert missing in skipped, f"{missing} must be NAMED, not absent"
    assert all(
        s["reason"] for s in out["skipped"]
    ), "every skipped contrast must carry a reason"
    assert out["centralized_present"] is False


def test_the_primary_points_sort_first():
    summaries = {
        "isolated": pd.concat([
            frame("isolated", point="f1"),
            frame("isolated", point="per_inst_50"),
        ], ignore_index=True),
        "fedavg": pd.concat([
            frame("fedavg", point="f1", relative=0.6),
            frame("fedavg", point="per_inst_50", relative=0.6),
        ], ignore_index=True),
    }
    out = compare_mod.compare(summaries, {}, None)
    rows = out["rows"]
    assert rows, "expected some rows"
    assert rows[0]["primary"] is True
    primaries = [r["primary"] for r in rows]
    assert primaries == sorted(primaries, reverse=True), (
        "primary points must come first in the report"
    )


# ---------------------------------------------------------------------------
# the degenerate-F1 count travels with the difference
# ---------------------------------------------------------------------------


def test_the_degenerate_f1_count_travels_with_a_paired_difference():
    """A difference whose cells had flat F1 curves is not the same comparison.

    So the count is carried per side, counted over the pairs the mean is
    taken over - the same contract as the binding-budget count on a pooled
    budget number.
    """
    base = [row("isolated", 1.0, 0, i, "f1", 0.3, 0.3) for i in range(3)]
    treat = [row("fedavg", 1.0, 0, i, "f1", 0.4, 0.4) for i in range(3)]
    for i, flag in enumerate([True, True, False]):
        base[i]["f1_degenerate"] = flag
    for i, flag in enumerate([True, False, False]):
        treat[i]["f1_degenerate"] = flag

    merged, _ = compare_mod.paired(
        pd.DataFrame(base), pd.DataFrame(treat),
        compare_mod.PER_INSTITUTION_KEYS, label="t",
    )
    out = compare_mod.summarise_difference(
        merged, "recall_relative_to_ceiling",
        ("visibility_target", "seed", "operating_point", "eval_split",
         "test_subset"),
        "per_institution",
    )[0]
    assert out["n_pairs"] == 3
    assert out["n_f1_degenerate_baseline"] == 2
    assert out["n_f1_degenerate_treatment"] == 1


def test_a_missing_degenerate_column_is_none_and_never_zero():
    """Absent is not the same claim as "none were degenerate"."""
    merged, _ = compare_mod.paired(
        pd.DataFrame([row("isolated", 1.0, 0, 0, "f1", 0.3, 0.3)]),
        pd.DataFrame([row("fedavg", 1.0, 0, 0, "f1", 0.4, 0.4)]),
        compare_mod.PER_INSTITUTION_KEYS, label="t",
    )
    out = compare_mod.summarise_difference(
        merged, "recall_relative_to_ceiling",
        ("visibility_target", "seed", "operating_point", "eval_split",
         "test_subset"),
        "per_institution",
    )[0]
    assert out["n_f1_degenerate_baseline"] is None
    assert out["n_f1_degenerate_treatment"] is None
