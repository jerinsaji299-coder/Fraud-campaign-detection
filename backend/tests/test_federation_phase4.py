"""Stages 4.2, 4.3 and 4.4: score averaging, boundary evidence, centralized.

These tests are about the claims the three stages rest on, and about the two
places where an optimisation could silently become a different answer:

1. **score averaging is an average of the same scores** — the shared
   featurisation in 4.2 must be bit-identical to featurising once per booster,
   and an institution with no booster must be left out of the mean rather than
   entered at 0;
2. **the evidence is what D3 says it is** — node features over the union of
   the views that hold an account equal node features over the whole window,
   which is why the implementation is one pass; substituting boundary accounts
   is the same as substituting every account in a view; and an account its
   owner holds is unaffected;
3. **evidence moves knowledge, not rows** — the augmented view has exactly the
   rows the un-augmented one had, so the ceiling cannot move, which is what
   keeps 4.3 - 4.1 paired against one denominator;
4. **centralized is the K = 1 case** — the mask is all-true, `total_B` and
   `per_inst_B` coincide by definition rather than by special case, and the
   model-seed policy has to be named because the three readings disagree;
5. **a replicated row is labelled with the cell it stands for** - the one arm
   whose detection run happens once and is copied across the grid is the one
   arm where a row can carry the wrong cell, and it did: see
   `test_a_replicated_row_carries_the_cells_seed_not_the_runs`.

`test_the_phase4_guards_can_fail` at the bottom reproduces the bugs these
guard against.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fraudcamp import constants, evaluation, features, windows
from fraudcamp.federation import centralized, evidence, fedavg, isolated
from fraudcamp.federation import views as fv
from fraudcamp.models import xgb_baseline

pytest.importorskip(
    "xgboost",
    reason=(
        "declared in requirements.txt; absence fails the run unless "
        "--allow-missing-deps was passed - see conftest's dependency guard"
    ),
)

from test_federation_isolated import _build_trainable_world  # noqa: E402

K = constants.K_INSTITUTIONS
L = 48


@pytest.fixture(scope="module")
def world():
    return _build_trainable_world()


@pytest.fixture(scope="module")
def trained(world):
    """The 4.1 boosters: what 4.2 shares and what 4.3 is compared against."""
    result, assignment = world
    return isolated.train_all_isolated(result.full_df, assignment, lookback_h=L)


@pytest.fixture(scope="module")
def centralized_run(world):
    """One real `centralized.run` over a small grid, for the label tests.

    Small on purpose - two targets, one split - because what is under test is
    the LABEL on a row, which does not depend on how many rows there are.
    """
    result, _ = world
    booster = xgb_baseline.train_baseline(
        result.full_df, lookback_h=L,
        params=xgb_baseline.XGBParams(seed=0),
        variant="xgboost_centralized",
    )
    return centralized.run(
        result, {0: booster}, "matched_seed0",
        targets=(0.25, 0.5), seeds=(0, 1, 2), lookback_h=L,
        splits=("test",), retrained=True,
    )


def _a_window(result, split="test"):
    """A non-empty detection window of `split`, as a `Window`."""
    built = [
        windows.build_window(result.full_df, t, L)
        for t in windows.detection_times_for_split(split, L)
    ]
    non_empty = [w for w in built if w.n_transactions > 0]
    assert non_empty, f"no non-empty {split} window in the fixture"
    return non_empty[0]


# ---------------------------------------------------------------------------
# 4.2: the average is an average
# ---------------------------------------------------------------------------


def test_shared_featurisation_is_bit_identical_to_one_spec_at_a_time(world, trained):
    """The optimisation that makes 4.2 affordable must not change a score.

    `build_window_features_multi` builds the raw features once and applies
    each spec's scaler. That is only sound because the raw features depend on
    a spec through the one-hot vocabularies alone. If that ever stops being
    true this test fails rather than the numbers quietly drifting.
    """
    result, _ = world
    window = _a_window(result)
    specs = [m.model.spec for m in trained.values() if m.trained]
    assert len(specs) >= 2, "need at least two boosters to share anything"

    shared = features.build_window_features_multi(window, specs)
    assert len(shared) == len(specs)
    for spec, built in zip(specs, shared):
        alone = features.build_window_features(window, spec)
        np.testing.assert_array_equal(built.edge_features, alone.edge_features)
        np.testing.assert_array_equal(built.node_features, alone.node_features)
        np.testing.assert_array_equal(built.edge_index, alone.edge_index)
        assert built.accounts == alone.accounts
        assert built.edge_feature_names == alone.edge_feature_names


def test_the_fast_and_naive_averaged_scorers_agree_exactly(world, trained):
    """4.2's scorer against the obvious implementation of 4.2's definition."""
    result, assignment = world
    window = _a_window(result)
    for institution in range(K):
        fast = fedavg.averaged_scorer(trained, institution, assignment)
        naive = fedavg.naive_averaged_scorer(trained, institution, assignment)
        a = fast(window.transactions, window.t)
        b = naive(window.transactions, window.t)
        np.testing.assert_array_equal(a, b)
        assert a.shape == (len(window.transactions),)


def test_averaging_identical_models_returns_one_models_scores(world, trained):
    """Equal weights, stated as a property: mean of K copies is the original.

    Catches a weighting bug that a comparison against the naive path cannot,
    because both paths would carry the same wrong weights.
    """
    result, assignment = world
    window = _a_window(result)
    one = next(m for m in trained.values() if m.trained)
    copies = {i: one for i in range(K)}

    averaged = fedavg.averaged_scorer(copies, 0, assignment)
    single = isolated.masked_scorer(
        one.model.scorer(), 0, assignment
    )
    np.testing.assert_allclose(
        averaged(window.transactions, window.t),
        single(window.transactions, window.t),
        rtol=0, atol=1e-12,
    )


def test_an_institution_without_a_booster_is_left_out_of_the_mean(world, trained):
    """POLICY: a missing model contributes nothing; it is not a score of 0.

    Entering 0 would claim the institution predicted "not laundering", and
    would pull every averaged score down by 1/K per missing model - changing
    the scores of the institutions that did train.
    """
    result, assignment = world
    window = _a_window(result)
    full = {i: m for i, m in trained.items()}
    assert all(m.trained for m in full.values()), "fixture should train all K"

    starved = dict(full)
    starved[3] = isolated.IsolatedModel(
        institution=3, lookback_h=L, tier=isolated.TIER_UNTRAINED,
        n_rows=0, n_positive=0,
    )
    assert fedavg.participating(starved) == [i for i in range(K) if i != 3]

    with_seven = fedavg.averaged_scorer(starved, 0, assignment)(
        window.transactions, window.t
    )
    # the mean of the seven that remain, computed independently
    boosters = [full[i].model for i in range(K) if i != 3]
    mask = fv.visible_mask(window.transactions, 0, assignment)
    expected = np.zeros(len(window.transactions))
    if mask.any():
        stacked = np.vstack([
            b.predict_window(window.transactions[mask], window.t).reshape(1, -1)
            for b in boosters
        ])
        expected[mask] = stacked.mean(axis=0)
    np.testing.assert_allclose(with_seven, expected, rtol=0, atol=1e-12)

    # and an all-untrained panel scores nothing rather than raising
    none_trained = {
        i: isolated.IsolatedModel(
            institution=i, lookback_h=L, tier=isolated.TIER_UNTRAINED,
            n_rows=0, n_positive=0,
        )
        for i in range(K)
    }
    zeros = fedavg.averaged_scorer(none_trained, 0, assignment)(
        window.transactions, window.t
    )
    assert not zeros.any()


def test_averaged_scores_stay_inside_the_view(world, trained):
    """Models moved; rows did not. Everything outside the view is still 0."""
    result, assignment = world
    window = _a_window(result)
    for institution in (0, 1):
        scores = fedavg.averaged_scorer(trained, institution, assignment)(
            window.transactions, window.t
        )
        mask = fv.visible_mask(window.transactions, institution, assignment)
        assert not scores[~mask].any(), "scored a row the institution cannot see"
        assert ((scores >= 0) & (scores <= 1)).all()


# ---------------------------------------------------------------------------
# 4.3: the evidence is what D3 defines
# ---------------------------------------------------------------------------


def test_union_of_views_node_features_equal_whole_window_node_features(world):
    """D3's "union of the views that contain that account", the long way.

    The implementation computes the shared features in one pass over the
    window. That is only the same thing because an account's owner sees every
    edge the account is an endpoint of, so the union of the views holding it
    already contains all of them. Checked here for every boundary account in a
    window rather than argued.
    """
    result, assignment = world
    window = _a_window(result)
    boundary = fv.boundary_accounts(result.full_df, assignment)
    in_window = sorted(
        set(window.transactions["src"]) | set(window.transactions["dst"])
    )
    checked = [a for a in in_window if a in boundary]
    assert checked, "no boundary account in this window: fixture too simple"

    for account in checked:
        over_union, over_window = evidence.union_node_features_match_global(
            result.full_df, assignment, window, account
        )
        np.testing.assert_array_equal(over_union, over_window)


def test_substituting_boundary_accounts_equals_substituting_every_account(world):
    """Why the implementation may touch only boundary accounts.

    For an account its institution OWNS, the view already holds every incident
    edge, so the shared features equal the view-local ones and substituting is
    a no-op. The two augmentations are therefore the same matrix - which is
    also the statement that no non-boundary account's features were shared.
    """
    result, assignment = world
    window = _a_window(result)
    provider = evidence.BoundaryEvidence(result.full_df, assignment, L)

    for institution in range(K):
        view = fv.institution_view(window, institution, assignment)
        if len(view.transactions) == 0:
            continue
        accounts, raw, names = features._raw_node_features(view.transactions)

        boundary_only = provider.override_for(institution)(
            view, accounts, raw, names
        )
        index, shared, _ = provider.global_nodes(view.t, view.lookback_h)
        everything = shared[index.get_indexer(accounts)].astype(raw.dtype)

        np.testing.assert_allclose(boundary_only, everything, rtol=0, atol=0)


def test_an_owned_accounts_features_are_unchanged(world):
    """Stated separately because it is the privacy-relevant half.

    An institution learns nothing new about an account it holds - it already
    saw every edge. What it learns is the profile of an account held
    elsewhere that transacts with it.
    """
    result, assignment = world
    window = _a_window(result)
    provider = evidence.BoundaryEvidence(result.full_df, assignment, L)

    changed_any = False
    for institution in range(K):
        view = fv.institution_view(window, institution, assignment)
        if len(view.transactions) == 0:
            continue
        accounts, raw, names = features._raw_node_features(view.transactions)
        augmented = provider.override_for(institution)(view, accounts, raw, names)
        for k, account in enumerate(accounts):
            owned = assignment.institution_of(account) == institution
            same = np.array_equal(raw[k], augmented[k])
            if owned:
                assert same, (
                    f"institution {institution} already saw every edge of the "
                    f"account it owns ({account}), so nothing should change"
                )
            elif not same:
                changed_any = True
    assert changed_any, (
        "no non-owned account's features changed: the fixture is not "
        "exercising the evidence at all"
    )


def test_evidence_moves_knowledge_not_rows_so_the_ceiling_cannot_move(world):
    """4.3's view holds exactly 4.1's rows, hence exactly 4.1's ceiling.

    This is what makes 4.3a - 4.1 a measurement of scoring against one
    denominator, and it is a property of D3's definition: node features are
    shared, transactions are not.
    """
    result, assignment = world
    window = _a_window(result)
    for institution in range(K):
        view = fv.institution_view(window, institution, assignment)
        augmented_rows = fv.visible_transactions(
            window.transactions, institution, assignment
        )
        pd.testing.assert_frame_equal(view.transactions, augmented_rows)

    # and the oracle through the mask is the same object of study either way
    oracle = isolated.oracle_view_scorer(0, assignment)
    np.testing.assert_array_equal(
        oracle(window.transactions, window.t),
        oracle(window.transactions, window.t),
    )


def test_the_override_reaches_fit_feature_spec_and_build_training_data(world):
    """D3: "the feature spec is refitted per institution on its augmented view".

    If the spec were fitted on un-augmented values and applied to augmented
    ones, every node column would be shifted by the difference between a
    partial and a complete neighbourhood - which is the quantity 4.3 exists to
    measure. So the override has to reach the scaler statistics, not only the
    matrix that is scored.

    Tested with a synthetic override rather than the real evidence, because
    this fixture's TRAINING period is entirely within-institution: no boundary
    account's features change there, so the real override is a no-op on
    training windows and could not distinguish a working hook from a missing
    one. The real evidence is exercised on evaluation windows by the tests
    above. What is pinned here is the plumbing, exactly where a silent failure
    would otherwise hide.
    """
    result, assignment = world
    institution = 0
    view = fv.visible_transactions(result.full_df, institution, assignment)
    times = windows.training_detection_times(L)
    train_windows = list(windows.iter_windows(view, times, L))
    assert train_windows

    def plus_one(window, accounts, matrix, names):
        return matrix + 1.0

    plain = features.fit_feature_spec(train_windows, L)
    shifted = features.fit_feature_spec(train_windows, L, node_override=plus_one)

    assert plain.node_feature_names == shifted.node_feature_names
    np.testing.assert_allclose(
        np.array(shifted.node_mean), np.array(plain.node_mean) + 1.0,
        rtol=0, atol=1e-9,
    )
    # a shift does not change a standard deviation, and the EDGE half is
    # untouched: the evidence is node-level only
    np.testing.assert_allclose(shifted.node_std, plain.node_std, rtol=0, atol=1e-9)
    assert plain.edge_mean == shifted.edge_mean
    assert plain.edge_std == shifted.edge_std

    # and build_training_data must hand it to BOTH the spec and the matrix
    plain_data = xgb_baseline.build_training_data(view, L)
    shifted_data = xgb_baseline.build_training_data(view, L, node_override=plus_one)
    np.testing.assert_allclose(
        np.array(shifted_data.spec.node_mean),
        np.array(plain_data.spec.node_mean) + 1.0,
        rtol=0, atol=1e-9,
    )
    # fitted and applied consistently, so the standardised matrix is unchanged
    assert plain_data.matrix.shape == shifted_data.matrix.shape
    np.testing.assert_allclose(
        plain_data.matrix, shifted_data.matrix, rtol=0, atol=1e-5
    )


def test_a_spec_fitted_unaugmented_and_scored_augmented_really_differs(world):
    """The failure mode the test above prevents, shown to be a real one."""
    result, assignment = world
    institution = 0
    view = fv.visible_transactions(result.full_df, institution, assignment)
    times = windows.training_detection_times(L)
    train_windows = list(windows.iter_windows(view, times, L))

    def plus_one(window, accounts, matrix, names):
        return matrix + 1.0

    plain = features.fit_feature_spec(train_windows, L)
    consistent = xgb_baseline.build_training_data(
        view, L, node_override=plus_one
    ).matrix
    mismatched_rows = []
    for window in train_windows:
        mismatched_rows.append(
            features.build_window_features(window, plain, plus_one)
            .xgboost_matrix()[0]
        )
    mismatched = np.vstack(mismatched_rows)
    assert mismatched.shape == consistent.shape
    assert not np.allclose(mismatched, consistent, atol=1e-3), (
        "fitting the spec on un-augmented values and scoring augmented ones "
        "should shift every node column; if it does not, the test above is "
        "guarding nothing"
    )


def test_evidence_shares_no_labels(world):
    """The override writes node feature columns and nothing else.

    The spec's node features are the six aggregates in
    `features.CONTINUOUS_NODE_FEATURES`; none of them is derived from
    `Is Laundering`, and the override only ever replaces rows of that matrix.
    """
    result, assignment = world
    window = _a_window(result)
    provider = evidence.BoundaryEvidence(result.full_df, assignment, L)
    view = fv.institution_view(window, 0, assignment)
    accounts, raw, names = features._raw_node_features(view.transactions)
    augmented = provider.override_for(0)(view, accounts, raw, names)

    assert list(names) == list(features.CONTINUOUS_NODE_FEATURES)
    assert augmented.shape == raw.shape
    # a label-carrying column would have to be constant within a campaign's
    # accounts and separable; the cheapest real check is that the shared
    # values are reproducible from the unlabelled frame alone
    unlabelled = window.transactions.drop(columns=["Is Laundering", "campaign_id"])
    unlabelled = unlabelled.assign(**{"Is Laundering": 0, "campaign_id": -1})
    accounts2, raw2, _ = features._raw_node_features(unlabelled)
    assert accounts2 == sorted(
        set(window.transactions["src"]) | set(window.transactions["dst"])
    )
    index, shared, _ = provider.global_nodes(view.t, view.lookback_h)
    np.testing.assert_allclose(
        shared[index.get_indexer(accounts2)].astype(np.float64), raw2,
        rtol=0, atol=1e-6,
    )


def test_evidence_runner_accepts_an_equal_assignment_for_the_same_cell(world):
    """The guard must compare cells by VALUE, not by object identity.

    `run_cell` rebuilds the assignment from the pipeline, so the trainer and
    the two scorers are handed equal-but-distinct objects for the same cell.
    An identity check rejected the normal path, which is how this was found:
    4.3a could not be evaluated at all after 4.3 had trained.
    """
    result, assignment = world
    runner = evidence_mod_runner = evidence.EvidenceRunner(result.full_df, L)
    first = runner.provider(assignment)
    rebuilt = fv.VisibilityAssignment(
        seed=assignment.seed,
        target=assignment.target,
        global_assignment=dict(assignment.global_assignment),
        bank2inst=dict(assignment.bank2inst),
        k=assignment.k,
    )
    assert rebuilt is not assignment
    assert evidence_mod_runner.provider(rebuilt) is first, (
        "an equal assignment for the same cell must reuse the same evidence"
    )


def test_evidence_runner_refuses_to_mix_two_cells(world):
    """One runner is one cell: a second assignment would be another cell's
    evidence, and the cache would silently serve it."""
    result, assignment = world
    runner = evidence.EvidenceRunner(result.full_df, L)
    runner.provider(assignment)
    other = fv.VisibilityAssignment(
        seed=assignment.seed + 1, target=assignment.target,
        global_assignment={}, bank2inst=assignment.bank2inst, k=assignment.k,
    )
    with pytest.raises(RuntimeError, match="already holds evidence"):
        runner.provider(other)


# ---------------------------------------------------------------------------
# 4.4: centralized as the K = 1 case
# ---------------------------------------------------------------------------


def test_the_single_institution_assignment_sees_everything(world):
    result, _ = world
    assignment = centralized.single_institution_assignment(result)
    assert assignment.k == 1
    mask = fv.visible_mask(result.full_df, 0, assignment)
    assert mask.all(), "the centralized view must be the whole dataset"
    src, dst = fv.endpoint_institutions(result.full_df, assignment)
    assert not src.any() and not dst.any()


def test_total_and_per_institution_budgets_coincide_for_one_institution():
    """D4's "for centralized, total_B = per_inst_B = B", from the existing
    definition rather than a special case: `budget_share(B, 1) == B`."""
    points = {p["operating_point"]: p for p in isolated.operating_points(1)}
    for budget in evaluation.FALSE_ALARM_BUDGETS:
        per_inst = points[f"per_inst_{budget}"]
        total = points[f"total_{budget}"]
        assert per_inst["per_institution_budget"] == float(budget)
        assert total["per_institution_budget"] == float(budget)
        assert per_inst["per_institution_budget"] == total["per_institution_budget"]
    # and that is NOT true for K = 8, which is the whole reason both exist
    eight = {p["operating_point"]: p for p in isolated.operating_points(8)}
    assert eight["total_10"]["per_institution_budget"] == 1.25
    assert eight["per_inst_10"]["per_institution_budget"] == 10.0


def test_a_replicated_row_carries_the_cells_seed_not_the_runs(centralized_run):
    """Session F's first run, 2026-12-06, reproduced as a test.

    `evaluation.summarize` and `evaluation.outcome_records` both report
    `result.seed`, the seed of the detection run. For every other condition
    that *is* the cell's seed, because the run happens once per cell. For this
    one the run happens once per MODEL seed and is replicated, so splatting
    the summary last stamped model seed 0 into all twelve cells: 1,008 rows on
    336 keys, each three times, and `compare-conditions` stopped at exit 4 on
    a duplicated pairing key. It was right to stop - a merge on that key is a
    cross product.

    The tau rows were CORRECT throughout, because they never splat a summary,
    which is how the two files came to disagree about which cell a row
    belonged to. All three are checked here.
    """
    rows = pd.DataFrame(centralized_run["rows"])
    taus = pd.DataFrame(centralized_run["tau_rows"])
    outcomes = pd.DataFrame(centralized_run["outcome_rows"])

    for name, frame in (("summary", rows), ("taus", taus),
                        ("outcomes", outcomes)):
        assert sorted(frame.seed.unique()) == [0, 1, 2], (
            f"the {name} rows carry seeds {sorted(frame.seed.unique())}, not "
            "the three cell seeds. A replicated row must be labelled with the "
            "cell it stands for"
        )
    # and the run's own seed is still there, under the name that cannot be
    # mistaken for the cell's
    assert sorted(rows.replicated_from_model_seed.unique()) == [0]
    assert (rows[rows.seed != 0].replicated_from_model_seed == 0).all(), (
        "a row in cell seed 1 or 2 must still say which run it came from"
    )


def test_the_replicated_rows_are_one_per_cell_and_every_cell_is_there(
    centralized_run,
):
    """Unique AND complete, on the key a condition contrast merges on.

    Neither half was asserted anywhere before 2026-12-06, and the two checks
    that ran on the same rows each looked just past the defect: invariance
    counts distinct *values* per (point, split, subset) and so cannot see a
    wrong label, and the row count was right - 1,008 rows on 336 keys is
    still 1,008 rows.
    """
    rows = pd.DataFrame(centralized_run["rows"])
    points = [p["operating_point"] for p in isolated.operating_points(1)]
    expected = {
        (target, seed, point, "test", subset)
        for target in (0.25, 0.5) for seed in (0, 1, 2)
        for point in points for subset in constants.TEST_SUBSETS
    }
    counts = rows.groupby(list(centralized.CELL_KEY), dropna=False).size()
    assert set(counts.index) == expected, (
        f"{sorted(expected - set(counts.index))[:3]} missing, "
        f"{sorted(set(counts.index) - expected)[:3]} unexpected"
    )
    assert counts.max() == 1, counts[counts > 1].head()
    assert len(rows) == len(expected)

    audit = centralized_run["pairing_key_audit"]
    assert audit["ok"], audit
    assert audit["n_distinct_keys"] == audit["n_expected_keys"] == len(expected)
    assert audit["max_multiplicity"] == 1
    assert audit["cell_key"] == list(centralized.CELL_KEY)


def test_the_pairing_key_audit_fails_on_the_bug_it_was_written_for():
    """The guard, shown failing - on the defect and on its opposite.

    A guard that has only ever been seen passing is not known to be able to
    fail, and this one was added in response to a defect that two passing
    checks had already looked past.
    """
    points = [{"operating_point": "f1"}, {"operating_point": "total_10"}]
    targets, seeds, splits = (0.25, 0.5), (0, 1, 2), ("test",)

    def grid(seed_of):
        return [
            {"visibility_target": target, "seed": seed_of(seed),
             "operating_point": point["operating_point"],
             "eval_split": split, "test_subset": subset}
            for target in targets for seed in seeds for point in points
            for split in splits for subset in constants.TEST_SUBSETS
        ]

    def taus_for(rows):
        return [
            {"visibility_target": r["visibility_target"], "seed": r["seed"],
             "operating_point": r["operating_point"]}
            for r in rows if r["test_subset"] == constants.TEST_SUBSETS[0]
        ]

    good = grid(lambda seed: seed)
    ok = centralized.pairing_key_audit(
        good, taus_for(good), targets, seeds, points, splits)
    assert ok["ok"], ok
    assert ok["n_rows"] == ok["n_distinct_keys"] == len(good)

    # 1. the defect itself: the model seed in the seed column
    collapsed = grid(lambda _seed: 0)
    bad = centralized.pairing_key_audit(
        collapsed, taus_for(good), targets, seeds, points, splits)
    assert not bad["ok"]
    assert bad["n_rows"] == len(collapsed)        # the row count is NOT wrong
    assert bad["max_multiplicity"] == len(seeds)  # three cells on one key
    assert len(bad["duplicated"]) == len(collapsed) // len(seeds)
    assert len(bad["missing"]) == len(collapsed) - len(collapsed) // len(seeds)

    # 2. and the opposite failure, a cell simply not run
    short = centralized.pairing_key_audit(
        good[:-1], taus_for(good), targets, seeds, points, splits)
    assert not short["ok"] and len(short["missing"]) == 1

    # 3. a tau row repeated, which is the same defect in the other file
    tau_dupe = taus_for(good)
    tau_dupe.append(dict(tau_dupe[0]))
    assert not centralized.pairing_key_audit(
        good, tau_dupe, targets, seeds, points, splits)["ok"]


def test_a_centralized_booster_cannot_claim_a_provenance_nobody_stated():
    """The 2026-12-01 fix: the rows say which booster they came from.

    `as_model` used to hardcode `{"source": "phase 3 centralized booster, not
    retrained"}`, which was false in every row whenever the runner took its
    own `--retrain` path - the path that prints "this is a retrain and the
    report says so" while nothing made the report say it. Phase 3's booster
    was never saved, so that path is now the ordinary one.
    """
    import inspect

    signature = inspect.signature(centralized.as_model)
    flag = signature.parameters["retrained"]
    assert flag.kind is inspect.Parameter.KEYWORD_ONLY
    assert flag.default is inspect.Parameter.empty, (
        "a default would let a caller assert a provenance by saying nothing, "
        "which is the defect this parameter replaced"
    )
    with pytest.raises(TypeError):
        centralized.as_model(object())

    refit = centralized.as_model(object(), retrained=True)
    loaded = centralized.as_model(object(), retrained=False)
    assert refit.training["retrained"] is True
    assert loaded.training["retrained"] is False
    assert "RETRAINED" in refit.training["source"]
    assert "not retrained" in loaded.training["source"]
    assert refit.training["source"] != loaded.training["source"]
    # and `run` has no default either, for the same reason
    assert signature.parameters["retrained"].default is inspect.Parameter.empty
    run_flag = inspect.signature(centralized.run).parameters["retrained"]
    assert run_flag.kind is inspect.Parameter.KEYWORD_ONLY
    assert run_flag.default is inspect.Parameter.empty


def test_the_retrain_flag_is_per_model_seed_and_a_gap_raises():
    """A policy can load some boosters and refit others, so it is per seed."""
    seeds = (0, 1, 2)
    assert centralized.booster_provenance(True, seeds) == {
        0: True, 1: True, 2: True,
    }
    assert centralized.booster_provenance(False, (0,)) == {0: False}
    assert centralized.booster_provenance(
        {0: False, 1: True, 2: True}, seeds
    ) == {0: False, 1: True, 2: True}

    with pytest.raises(ValueError, match="no retrain flag for model seed"):
        centralized.booster_provenance({0: True}, seeds)

    assert set(centralized.BOOSTER_SOURCES) == {True, False}


def test_the_model_seed_policy_must_be_named_and_the_three_disagree():
    """The choice D4 does not settle, pinned so it cannot be made silently."""
    with pytest.raises(ValueError, match="must be named explicitly"):
        centralized.model_seed_policy("whatever")

    matched = centralized.phase3_reference(
        centralized.model_seed_policy("matched_seed0")
    )
    three = centralized.phase3_reference(
        centralized.model_seed_policy("phase4_seeds_as_model_seeds")
    )
    five = centralized.phase3_reference(
        centralized.model_seed_policy("phase3_five_seeds")
    )
    assert matched["relative"] == pytest.approx(0.78)
    assert three["relative"] == pytest.approx(0.7667, abs=5e-4)
    assert five["relative"] == pytest.approx(0.76)
    assert len({matched["relative"], three["relative"], five["relative"]}) == 3


def test_the_phase3_headline_is_the_five_seed_mean():
    """0.679 / 0.760 is a mean over FIVE model seeds, and Phase 4's scope is
    three. Recorded here because the reproduction check in D4 depends on it."""
    five = centralized.phase3_reference([0, 1, 2, 3, 4])
    assert five["campaign_recall"] == pytest.approx(
        centralized.PHASE3_HEADLINE["campaign_recall"]
    )
    assert five["relative"] == pytest.approx(centralized.PHASE3_HEADLINE["relative"])
    assert five["oracle_recall"] == pytest.approx(0.8928571428571429)
    # no single seed equals the headline recall except seed 4
    equal = [
        s for s, row in centralized.PHASE3_L48_TEST.items()
        if abs(row["campaign_recall"] - five["campaign_recall"]) < 1e-9
    ]
    assert equal == [4]


def test_the_phase3_ceiling_is_the_union_ceiling_stage_41_predicts():
    """Confirmed against a committed Phase 3 file, not only against session B:
    50 of 56 campaigns, identical at every model seed."""
    assert centralized.PHASE3_L48_CEILING == pytest.approx(50 / 56)


# ---------------------------------------------------------------------------
# the guards can fail
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# the F1 value behind the chosen tau, and the degeneracy flag
#
# The low-edge policy records a cell whose F1 tau sits at the floor. That is
# only honest if the report also says whether the curve had a maximum at all:
# at a per-institution ceiling of 0.139 campaign F1 is ~0 at every tau, the
# argmax is settled by the tie-break, and the floor tau is not an optimum.
# ---------------------------------------------------------------------------


def test_the_degeneracy_epsilon_is_fixed_and_its_boundary_is_inclusive():
    """Fixed 2026-11-16, before any cell ran under the recording policy.

    Pinned by a test so it cannot drift after someone sees which cells it
    would catch - the whole point of fixing it in advance.
    """
    assert isolated.F1_DEGENERATE_EPSILON == 0.01
    assert isolated.f1_is_degenerate(0.0) is True
    assert isolated.f1_is_degenerate(0.01) is True, "the boundary is inclusive"
    assert isolated.f1_is_degenerate(0.0100001) is False
    assert isolated.f1_is_degenerate(0.5) is False
    # no curve at all is not the same as a flat curve
    assert isolated.f1_is_degenerate(None) is None


def test_degenerate_summary_excludes_cells_with_no_curve():
    """Mirrors `binding_summary`: `None` is out of both terms, not a 0."""
    out = isolated.degenerate_summary({0: True, 1: False, 2: None})
    assert out["n_cells_with_an_f1_curve"] == 2
    assert out["n_f1_degenerate"] == 1
    assert out["f1_degenerate_fraction"] == pytest.approx(0.5)
    assert out["f1_degenerate_epsilon"] == 0.01
    empty = isolated.degenerate_summary({0: None})
    assert empty["n_cells_with_an_f1_curve"] == 0
    assert empty["n_f1_degenerate"] == 0
    assert empty["f1_degenerate_fraction"] is None


def test_f1_best_value_is_the_value_at_the_chosen_tau(world, trained):
    """The recorded value must be the one at `tau_f1`, not a nearby maximum.

    `best_tau` maximises campaign F1 over the curve, and the recorded value
    is the maximum over that same curve, so the two must agree exactly - and
    the row AT the chosen tau must carry it. If they ever diverged, a cell
    would be flagged degenerate (or not) on a different threshold from the
    one it operates at.
    """
    result, assignment = world
    institution = sorted(i for i, m in trained.items() if m.trained)[0]
    ev = isolated.evaluate_institution(
        result.full_df, result.camp, result.pattern_df,
        result.accounts_by_campaign, trained[institution], assignment,
        lookback_h=L, splits=("val",),
    )
    assert ev.tau_curve, "the fixture produced no tau curve"
    # exact equality, not `approx`: both are values from the same grid, and
    # its top six points are within 1e-6 of each other, so a relative
    # tolerance would match several rows at once
    at_chosen = [row for row in ev.tau_curve if row["tau"] == ev.tau_f1]
    assert len(at_chosen) == 1
    assert ev.f1_best_value == max(r["campaign_f1"] for r in ev.tau_curve)
    assert ev.f1_best_value == at_chosen[0]["campaign_f1"]
    assert ev.f1_degenerate is isolated.f1_is_degenerate(ev.f1_best_value)


def _f1_outcome(campaign_id: int, detected: bool):
    return evaluation.CampaignOutcome(
        campaign_id=campaign_id, split="val", base_type="FAN-OUT",
        group="treatment", detected=detected,
        detection_time=pd.Timestamp("2022-09-10") if detected else None,
        lead_time_h=6.0 if detected else None,
        normalized_lead_time=None, frac_observed=None,
        crosses_cutoff=False, shares_train_account=False,
        deadline=pd.Timestamp("2022-09-20"), end=pd.Timestamp("2022-09-15"),
        duration_h=48.0, n_txn=5,
    )


def test_the_backfill_identity_holds_for_the_f1_point_on_validation():
    """`2PR / (P + R)` of the validation F1 row reconstructs the curve maximum.

    This is what makes a cell written before the column existed backfillable
    instead of re-runnable: the validation row at the `f1` point was evaluated
    at the chosen tau, so its precision and recall ARE the precision and
    recall at the argmax, and campaign F1 is their harmonic mean.
    `summarize` and `campaign_f1` compute both from the same filtered outcome
    list with the same denominators, which is the step this pins - if either
    changed its definition of precision, the backfill would silently drift.
    """
    outcomes = [
        _f1_outcome(i, detected=i % 3 != 0) for i in range(9)
    ]
    result = evaluation.EvaluationResult(
        split="val", scorer="t", tau=0.5, lookback_h=L, seed=0,
        outcomes=outcomes, n_clusters=10, n_hits_clusters=6,
        n_false_alarms=4, horizon_days=10.0,
    )
    curve = evaluation.campaign_f1(result)
    summary = evaluation.summarize(result, "all", n_resamples=1)
    precision, recall = summary["campaign_precision"], summary["campaign_recall"]
    reconstructed = 2 * precision * recall / (precision + recall)
    assert reconstructed == pytest.approx(curve["campaign_f1"], abs=1e-15)


def test_the_phase4_guards_can_fail(world, trained):
    """Each guard above, shown failing on the bug it is there to catch."""
    result, assignment = world
    window = _a_window(result)

    # 1. a weighted average is not the unweighted one these tests pin
    boosters = [m.model for m in trained.values() if m.trained]
    mask = fv.visible_mask(window.transactions, 0, assignment)
    visible = window.transactions[mask]
    stacked = xgb_baseline.predict_window_multi(boosters, visible, window.t)
    weights = np.linspace(0.5, 1.5, len(boosters))
    weights = weights / weights.sum()
    weighted = (stacked * weights[:, None]).sum(axis=0)
    assert not np.allclose(weighted, stacked.mean(axis=0)), (
        "a weighted mean should differ from the equal-weight mean"
    )

    # 2. entering a missing model as 0 really does move the average
    with_zero = np.vstack([stacked, np.zeros((1, stacked.shape[1]))]).mean(axis=0)
    assert not np.allclose(with_zero, stacked.mean(axis=0))

    # 3. fitting the spec un-augmented and scoring augmented really differs
    provider = evidence.BoundaryEvidence(result.full_df, assignment, L)
    view = fv.institution_view(window, 0, assignment)
    accounts, raw, names = features._raw_node_features(view.transactions)
    augmented = provider.override_for(0)(view, accounts, raw, names)
    assert not np.array_equal(raw, augmented), (
        "the evidence changed nothing at all, so no test of it means anything"
    )
