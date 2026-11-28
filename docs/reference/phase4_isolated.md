# Stage 4.1: the isolated condition

Each institution alone: trained on its own visible transactions,
scoring its own visible transactions, forming clusters inside its
own view. No model averaging, no boundary-account sharing. This is
the floor `fedavg` and `fedavg_exchange` have to beat.

**An institution is restricted by its scorer, not by its data.**
The transactions, campaigns, deadlines, detection grid and horizons
are the global ones Phase 3 used; the scorer returns 0 outside the
institution's view. Visibility restricts what can be scored, never
what is true.

**Each institution has its own ceiling**, the oracle through the
same mask. The centralized ceiling is never reused for an
institution's number: an institution that sees a quarter of a
campaign's edges could not reach it.

**Two pooled numbers, never averaged together.** The
per-institution mean is reported twice - over all institutions and
over trained institutions only - because one mean conflates 'cannot
see the campaign' with 'had no labels to learn from'. The union is a
**supervisory** number: a regulator or FIU receiving all K alert
streams, not a bank. No bank can compute it or benefit from the
deduplication.

**The LEVEL of the per-institution mean is not interpretable on
its own - only differences against 4.2 and 4.3, paired per
institution, are.** K = 8 is a construction, not a sample of
banks, so no number here may be quoted as what a bank achieves
alone. In a paired difference the hub institution sits on both
sides and cancels; in a level it does not. No standard error is
ever taken across the eight institutions.

**The eight institutions are not exchangeable, so neither mean is
an estimate of what a typical bank achieves.** Banks are walked
into institutions largest-volume-first, into the least loaded, with
ties going to the lowest index - so the dataset's single largest
bank lands in institution 0 every time. Total volume is balanced to
within 3%, but institution 0 is one hub bank plus small ones while
the other seven are many small ones, and a hub is an endpoint of
disproportionately many edges. On the full data institution 0 held
the most training positives in 12 of 12 cells, 44% above the
cross-institution mean, on 2% more rows. Each pooled mean therefore
carries its median, min and max with the institutions that produced
them: the mean is the mean over this fixed panel, and the spread is
what stops it being read as a typical bank.

A booster loaded from disk carries no training detail, so the row
counts, positive counts and class weights are in
`train_isolated.csv` rather than here. The taus are identical
either way: a booster trained in process and the same booster
saved and reloaded choose the same threshold.

## The two pooled numbers (test, campaign recall)

**The F1 point and the budget points are means over DIFFERENT
institution sets, and must not be compared across a row.** The F1
objective needs a campaign that is reachable on validation; a
budget constraint does not. An institution whose own oracle reaches
no campaign on validation has campaign F1 of 0 at every tau, so no
threshold is selectable for it and its F1 point is undefined - while
its budget points are selected from the alarm rate and are perfectly
well defined. On the full data `t100_s2` institution 2 is exactly
this: out of the F1 mean, in all six budget means, and at
`total_10` on test the second best of the eight. **`total_10` is
therefore the primary point with complete membership**, and a
reader comparing an F1 mean against a budget mean within one cell
is comparing over two different panels. `n_institutions_in_mean`
and `undefined_institutions` beside each row say which.

**Those exclusions raise the isolated arm's F1 mean, and the
direction is stated rather than left implicit.** There are TWO,
both at target 1.0, and each raises its cell's F1 mean by the
same 7/8 scaling, since adding a zero to seven values is a 7/8
scaling whatever the values are:

* on `t100_s2`, institution 2 is out and the F1 mean is over 7
  of 8; entering it at recall 0 would move the mean from 0.0944
  to 0.0826 on test, 0.0824 to 0.0721 on validation and 0.0583
  to 0.0510 on stress;
* on `t100_s0`, institution 0 is out on the same rule; entering
  it at recall 0 would move the mean from 0.0663 to 0.0580 on
  test, 0.0659 to 0.0577 on validation and 0.0395 to 0.0345 on
  stress.

Both are **12.5% relative on every split**. The published
isolated floor at target 1.0 is therefore overstated in two of
its three cells, by a known and identical factor.

**`t100_s0`'s excluded institution is the hub, which is why this
is not a data-poverty case.** Institution 0 holds the dataset's
single largest bank by construction and the most training
positives in 12 of 12 cells, 44% above the cross-institution
mean. It is the best-resourced institution in the panel, and its
validation oracle still reached no campaign at all - so no
threshold was selectable for it by any rule. What target 1.0
concentrates is not volume but a campaign's edges: a campaign
landing wholly inside one institution is unreachable from every
other, and the hub is not exempt from being one of the others. A
reader who assumes the excluded institution was the starved one
has the mechanism backwards.

Both exclusions are kept anyway, because the alternative is to
publish a number produced by `best_tau`'s tie-break rather than
by the data: the only tau the F1 rule could hand either cell is
the top of the grid, where it raises no alarms at all. An
overstated floor makes federation look *less* useful than it is,
which is the safer way to be wrong here - but it is an
overstatement and is reported as one.

| condition | model | variant | visibility_target | lookback_h | seed | operating_point | eval_split | test_subset | metric | mean_over_all_institutions | n_institutions_in_mean | mean_over_trained_institutions | n_trained_in_mean | median_over_institutions | min_over_institutions | min_institution | max_over_institutions | max_institution | untrained_institutions | undefined_institutions | n_cells_with_a_budget | n_binding_budgets | binding_fraction | non_binding_institutions | n_institutions | n_cells_with_an_f1_curve | n_f1_degenerate | f1_degenerate_fraction | f1_degenerate_epsilon |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| isolated | xgboost | xgboost_centralized | 1.0 | 48 | 0 | f1 | test | all | campaign_recall | 0.0663265306122449 | 7 | 0.0663265306122449 | 7 | 0.0714285714285714 | 0.0 | 2 | 0.1785714285714285 | 3 | nan | 0.0 | 0 | 0 | nan | nan | 8 | 8 | 2 | 0.25 | 0.01 |
| isolated | xgboost | xgboost_centralized | 1.0 | 48 | 0 | per_inst_10 | test | all | campaign_recall | 0.078125 | 8 | 0.078125 | 8 | 0.0714285714285714 | 0.0 | 2 | 0.1964285714285714 | 4 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 2 | 0.25 | 0.01 |
| isolated | xgboost | xgboost_centralized | 1.0 | 48 | 0 | per_inst_50 | test | all | campaign_recall | 0.09375 | 8 | 0.09375 | 8 | 0.0982142857142857 | 0.0 | 2 | 0.1964285714285714 | 4 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 2 | 0.25 | 0.01 |
| isolated | xgboost | xgboost_centralized | 1.0 | 48 | 0 | per_inst_100 | test | all | campaign_recall | 0.1049107142857142 | 8 | 0.1049107142857142 | 8 | 0.0982142857142857 | 0.0178571428571428 | 2 | 0.2142857142857142 | 4 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 2 | 0.25 | 0.01 |
| isolated | xgboost | xgboost_centralized | 1.0 | 48 | 0 | total_10 | test | all | campaign_recall | 0.0558035714285714 | 8 | 0.0558035714285714 | 8 | 0.0357142857142857 | 0.0 | 2 | 0.1785714285714285 | 4 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 2 | 0.25 | 0.01 |
| isolated | xgboost | xgboost_centralized | 1.0 | 48 | 0 | total_50 | test | all | campaign_recall | 0.0625 | 8 | 0.0625 | 8 | 0.0446428571428571 | 0.0 | 2 | 0.1785714285714285 | 4 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 2 | 0.25 | 0.01 |
| isolated | xgboost | xgboost_centralized | 1.0 | 48 | 0 | total_100 | test | all | campaign_recall | 0.0848214285714285 | 8 | 0.0848214285714285 | 8 | 0.0803571428571428 | 0.0 | 2 | 0.1964285714285714 | 4 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 2 | 0.25 | 0.01 |
| isolated | xgboost | xgboost_centralized | 1.0 | 48 | 1 | f1 | test | all | campaign_recall | 0.0714285714285714 | 8 | 0.0714285714285714 | 8 | 0.0535714285714285 | 0.0178571428571428 | 1 | 0.1607142857142857 | 7 | nan | nan | 0 | 0 | nan | nan | 8 | 8 | 1 | 0.125 | 0.01 |
| isolated | xgboost | xgboost_centralized | 1.0 | 48 | 1 | per_inst_10 | test | all | campaign_recall | 0.0758928571428571 | 8 | 0.0758928571428571 | 8 | 0.0625 | 0.0178571428571428 | 2 | 0.2142857142857142 | 7 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 1 | 0.125 | 0.01 |
| isolated | xgboost | xgboost_centralized | 1.0 | 48 | 1 | per_inst_50 | test | all | campaign_recall | 0.109375 | 8 | 0.109375 | 8 | 0.0892857142857142 | 0.0714285714285714 | 0 | 0.2142857142857142 | 7 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 1 | 0.125 | 0.01 |
| isolated | xgboost | xgboost_centralized | 1.0 | 48 | 1 | per_inst_100 | test | all | campaign_recall | 0.1138392857142857 | 8 | 0.1138392857142857 | 8 | 0.1071428571428571 | 0.0714285714285714 | 0 | 0.2142857142857142 | 7 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 1 | 0.125 | 0.01 |
| isolated | xgboost | xgboost_centralized | 1.0 | 48 | 1 | total_10 | test | all | campaign_recall | 0.0513392857142857 | 8 | 0.0513392857142857 | 8 | 0.0357142857142857 | 0.0 | 2 | 0.1607142857142857 | 7 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 1 | 0.125 | 0.01 |
| isolated | xgboost | xgboost_centralized | 1.0 | 48 | 1 | total_50 | test | all | campaign_recall | 0.0580357142857142 | 8 | 0.0580357142857142 | 8 | 0.0357142857142857 | 0.0178571428571428 | 2 | 0.1607142857142857 | 7 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 1 | 0.125 | 0.01 |
| isolated | xgboost | xgboost_centralized | 1.0 | 48 | 1 | total_100 | test | all | campaign_recall | 0.0758928571428571 | 8 | 0.0758928571428571 | 8 | 0.0625 | 0.0178571428571428 | 2 | 0.2142857142857142 | 7 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 1 | 0.125 | 0.01 |
| isolated | xgboost | xgboost_centralized | 1.0 | 48 | 2 | f1 | test | all | campaign_recall | 0.0943877551020408 | 7 | 0.0943877551020408 | 7 | 0.0714285714285714 | 0.0 | 6 | 0.2321428571428571 | 1 | nan | 2.0 | 0 | 0 | nan | nan | 8 | 8 | 2 | 0.25 | 0.01 |
| isolated | xgboost | xgboost_centralized | 1.0 | 48 | 2 | per_inst_10 | test | all | campaign_recall | 0.0580357142857142 | 8 | 0.0580357142857142 | 8 | 0.0535714285714285 | 0.0 | 7 | 0.1428571428571428 | 4 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 2 | 0.25 | 0.01 |
| isolated | xgboost | xgboost_centralized | 1.0 | 48 | 2 | per_inst_50 | test | all | campaign_recall | 0.0825892857142857 | 8 | 0.0825892857142857 | 8 | 0.0803571428571428 | 0.0178571428571428 | 6 | 0.1607142857142857 | 0 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 2 | 0.25 | 0.01 |
| isolated | xgboost | xgboost_centralized | 1.0 | 48 | 2 | per_inst_100 | test | all | campaign_recall | 0.0959821428571428 | 8 | 0.0959821428571428 | 8 | 0.0803571428571428 | 0.0357142857142857 | 7 | 0.1964285714285714 | 0 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 2 | 0.25 | 0.01 |
| isolated | xgboost | xgboost_centralized | 1.0 | 48 | 2 | total_10 | test | all | campaign_recall | 0.0424107142857142 | 8 | 0.0424107142857142 | 8 | 0.0357142857142857 | 0.0 | 6 | 0.125 | 4 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 2 | 0.25 | 0.01 |
| isolated | xgboost | xgboost_centralized | 1.0 | 48 | 2 | total_50 | test | all | campaign_recall | 0.0513392857142857 | 8 | 0.0513392857142857 | 8 | 0.0535714285714285 | 0.0 | 6 | 0.125 | 4 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 2 | 0.25 | 0.01 |
| isolated | xgboost | xgboost_centralized | 1.0 | 48 | 2 | total_100 | test | all | campaign_recall | 0.0580357142857142 | 8 | 0.0580357142857142 | 8 | 0.0535714285714285 | 0.0 | 7 | 0.1428571428571428 | 4 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 2 | 0.25 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.75 | 48 | 0 | f1 | test | all | campaign_recall | 0.1339285714285714 | 8 | 0.1339285714285714 | 8 | 0.1517857142857143 | 0.0535714285714285 | 3 | 0.1964285714285714 | 4 | nan | nan | 0 | 0 | nan | nan | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.75 | 48 | 0 | per_inst_10 | test | all | campaign_recall | 0.1272321428571428 | 8 | 0.1272321428571428 | 8 | 0.125 | 0.0535714285714285 | 3 | 0.1964285714285714 | 4 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.75 | 48 | 0 | per_inst_50 | test | all | campaign_recall | 0.1473214285714285 | 8 | 0.1473214285714285 | 8 | 0.1607142857142857 | 0.0535714285714285 | 3 | 0.2321428571428571 | 0 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.75 | 48 | 0 | per_inst_100 | test | all | campaign_recall | 0.171875 | 8 | 0.171875 | 8 | 0.1875 | 0.1071428571428571 | 3 | 0.2321428571428571 | 0 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.75 | 48 | 0 | total_10 | test | all | campaign_recall | 0.0758928571428571 | 8 | 0.0758928571428571 | 8 | 0.0625 | 0.0357142857142857 | 3 | 0.1964285714285714 | 4 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.75 | 48 | 0 | total_50 | test | all | campaign_recall | 0.1026785714285714 | 8 | 0.1026785714285714 | 8 | 0.0892857142857142 | 0.0357142857142857 | 6 | 0.1964285714285714 | 4 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.75 | 48 | 0 | total_100 | test | all | campaign_recall | 0.1339285714285714 | 8 | 0.1339285714285714 | 8 | 0.1517857142857143 | 0.0535714285714285 | 3 | 0.1964285714285714 | 4 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.75 | 48 | 1 | f1 | test | all | campaign_recall | 0.109375 | 8 | 0.109375 | 8 | 0.1071428571428571 | 0.0535714285714285 | 1 | 0.1964285714285714 | 2 | nan | nan | 0 | 0 | nan | nan | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.75 | 48 | 1 | per_inst_10 | test | all | campaign_recall | 0.1071428571428571 | 8 | 0.1071428571428571 | 8 | 0.0892857142857142 | 0.0535714285714285 | 3 | 0.1964285714285714 | 2 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.75 | 48 | 1 | per_inst_50 | test | all | campaign_recall | 0.1361607142857143 | 8 | 0.1361607142857143 | 8 | 0.125 | 0.0714285714285714 | 3 | 0.2321428571428571 | 2 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.75 | 48 | 1 | per_inst_100 | test | all | campaign_recall | 0.1629464285714285 | 8 | 0.1629464285714285 | 8 | 0.1607142857142857 | 0.1071428571428571 | 3 | 0.2678571428571428 | 2 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.75 | 48 | 1 | total_10 | test | all | campaign_recall | 0.0580357142857142 | 8 | 0.0580357142857142 | 8 | 0.0535714285714285 | 0.0 | 2 | 0.125 | 5 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.75 | 48 | 1 | total_50 | test | all | campaign_recall | 0.0892857142857142 | 8 | 0.0892857142857142 | 8 | 0.0803571428571428 | 0.0357142857142857 | 7 | 0.1607142857142857 | 5 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.75 | 48 | 1 | total_100 | test | all | campaign_recall | 0.1227678571428571 | 8 | 0.1227678571428571 | 8 | 0.125 | 0.0714285714285714 | 0 | 0.1964285714285714 | 2 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.75 | 48 | 2 | f1 | test | all | campaign_recall | 0.125 | 8 | 0.125 | 8 | 0.1428571428571428 | 0.0357142857142857 | 2 | 0.1785714285714285 | 0 | nan | nan | 0 | 0 | nan | nan | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.75 | 48 | 2 | per_inst_10 | test | all | campaign_recall | 0.109375 | 8 | 0.109375 | 8 | 0.125 | 0.0357142857142857 | 2 | 0.1785714285714285 | 0 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.75 | 48 | 2 | per_inst_50 | test | all | campaign_recall | 0.1383928571428571 | 8 | 0.1383928571428571 | 8 | 0.1517857142857143 | 0.0357142857142857 | 3 | 0.1964285714285714 | 7 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.75 | 48 | 2 | per_inst_100 | test | all | campaign_recall | 0.1607142857142857 | 8 | 0.1607142857142857 | 8 | 0.1875 | 0.0357142857142857 | 3 | 0.2321428571428571 | 7 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.75 | 48 | 2 | total_10 | test | all | campaign_recall | 0.0535714285714285 | 8 | 0.0535714285714285 | 8 | 0.0625 | 0.0 | 2 | 0.125 | 4 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.75 | 48 | 2 | total_50 | test | all | campaign_recall | 0.1004464285714285 | 8 | 0.1004464285714285 | 8 | 0.1071428571428571 | 0.0357142857142857 | 2 | 0.1785714285714285 | 0 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.75 | 48 | 2 | total_100 | test | all | campaign_recall | 0.1205357142857142 | 8 | 0.1205357142857142 | 8 | 0.1339285714285714 | 0.0357142857142857 | 2 | 0.1785714285714285 | 0 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.5 | 48 | 0 | f1 | test | all | campaign_recall | 0.1227678571428571 | 8 | 0.1227678571428571 | 8 | 0.125 | 0.0178571428571428 | 0 | 0.2142857142857142 | 6 | nan | nan | 0 | 0 | nan | nan | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.5 | 48 | 0 | per_inst_10 | test | all | campaign_recall | 0.1183035714285714 | 8 | 0.1183035714285714 | 8 | 0.125 | 0.0178571428571428 | 2 | 0.25 | 4 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.5 | 48 | 0 | per_inst_50 | test | all | campaign_recall | 0.1696428571428571 | 8 | 0.1696428571428571 | 8 | 0.2053571428571428 | 0.0535714285714285 | 2 | 0.2857142857142857 | 4 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.5 | 48 | 0 | per_inst_100 | test | all | campaign_recall | 0.1808035714285714 | 8 | 0.1808035714285714 | 8 | 0.2053571428571428 | 0.0714285714285714 | 2 | 0.2857142857142857 | 4 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.5 | 48 | 0 | total_10 | test | all | campaign_recall | 0.0758928571428571 | 8 | 0.0758928571428571 | 8 | 0.0446428571428571 | 0.0 | 2 | 0.25 | 4 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.5 | 48 | 0 | total_50 | test | all | campaign_recall | 0.0982142857142857 | 8 | 0.0982142857142857 | 8 | 0.0803571428571428 | 0.0178571428571428 | 2 | 0.25 | 4 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.5 | 48 | 0 | total_100 | test | all | campaign_recall | 0.125 | 8 | 0.125 | 8 | 0.125 | 0.0178571428571428 | 2 | 0.25 | 4 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.5 | 48 | 1 | f1 | test | all | campaign_recall | 0.1116071428571428 | 8 | 0.1116071428571428 | 8 | 0.0982142857142857 | 0.0178571428571428 | 6 | 0.2142857142857142 | 5 | nan | nan | 0 | 0 | nan | nan | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.5 | 48 | 1 | per_inst_10 | test | all | campaign_recall | 0.1205357142857142 | 8 | 0.1205357142857142 | 8 | 0.1160714285714285 | 0.0535714285714285 | 3 | 0.2142857142857142 | 5 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.5 | 48 | 1 | per_inst_50 | test | all | campaign_recall | 0.1450892857142857 | 8 | 0.1450892857142857 | 8 | 0.1517857142857143 | 0.0714285714285714 | 0 | 0.2321428571428571 | 2 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.5 | 48 | 1 | per_inst_100 | test | all | campaign_recall | 0.171875 | 8 | 0.171875 | 8 | 0.1785714285714285 | 0.0892857142857142 | 0 | 0.2321428571428571 | 2 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.5 | 48 | 1 | total_10 | test | all | campaign_recall | 0.0424107142857142 | 8 | 0.0424107142857142 | 8 | 0.0535714285714285 | 0.0 | 1 | 0.0714285714285714 | 0 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.5 | 48 | 1 | total_50 | test | all | campaign_recall | 0.1026785714285714 | 8 | 0.1026785714285714 | 8 | 0.1071428571428571 | 0.0535714285714285 | 3 | 0.1607142857142857 | 1 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.5 | 48 | 1 | total_100 | test | all | campaign_recall | 0.125 | 8 | 0.125 | 8 | 0.1160714285714285 | 0.0535714285714285 | 3 | 0.2142857142857142 | 2 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.5 | 48 | 2 | f1 | test | all | campaign_recall | 0.1116071428571428 | 8 | 0.1116071428571428 | 8 | 0.1160714285714285 | 0.0178571428571428 | 1 | 0.2321428571428571 | 7 | nan | nan | 0 | 0 | nan | nan | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.5 | 48 | 2 | per_inst_10 | test | all | campaign_recall | 0.0982142857142857 | 8 | 0.0982142857142857 | 8 | 0.0982142857142857 | 0.0178571428571428 | 1 | 0.1785714285714285 | 7 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.5 | 48 | 2 | per_inst_50 | test | all | campaign_recall | 0.1361607142857143 | 8 | 0.1361607142857143 | 8 | 0.1339285714285714 | 0.0535714285714285 | 2 | 0.2321428571428571 | 7 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.5 | 48 | 2 | per_inst_100 | test | all | campaign_recall | 0.1696428571428571 | 8 | 0.1696428571428571 | 8 | 0.1696428571428571 | 0.1071428571428571 | 3 | 0.2857142857142857 | 7 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.5 | 48 | 2 | total_10 | test | all | campaign_recall | 0.0401785714285714 | 8 | 0.0401785714285714 | 8 | 0.0446428571428571 | 0.0 | 3 | 0.0714285714285714 | 7 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.5 | 48 | 2 | total_50 | test | all | campaign_recall | 0.0870535714285714 | 8 | 0.0870535714285714 | 8 | 0.0803571428571428 | 0.0178571428571428 | 1 | 0.1785714285714285 | 7 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.5 | 48 | 2 | total_100 | test | all | campaign_recall | 0.1049107142857142 | 8 | 0.1049107142857142 | 8 | 0.0982142857142857 | 0.0357142857142857 | 2 | 0.1785714285714285 | 7 | nan | nan | 8 | 8 | 1.0 | nan | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.25 | 48 | 0 | f1 | test | all | campaign_recall | 0.13616071428571427 | 8 | 0.13616071428571427 | 8 | 0.13392857142857142 | 0.03571428571428571 | 3 | 0.23214285714285715 | 1 |  |  | 0 | 0 | nan |  | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.25 | 48 | 0 | per_inst_10 | test | all | campaign_recall | 0.12276785714285714 | 8 | 0.12276785714285714 | 8 | 0.13392857142857142 | 0.017857142857142856 | 3 | 0.25 | 4 |  |  | 8 | 8 | 1.0 |  | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.25 | 48 | 0 | per_inst_50 | test | all | campaign_recall | 0.14732142857142855 | 8 | 0.14732142857142855 | 8 | 0.1517857142857143 | 0.05357142857142857 | 3 | 0.26785714285714285 | 4 |  |  | 8 | 8 | 1.0 |  | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.25 | 48 | 0 | per_inst_100 | test | all | campaign_recall | 0.1674107142857143 | 8 | 0.1674107142857143 | 8 | 0.16964285714285715 | 0.08928571428571429 | 3 | 0.26785714285714285 | 4 |  |  | 8 | 8 | 1.0 |  | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.25 | 48 | 0 | total_10 | test | all | campaign_recall | 0.0625 | 8 | 0.0625 | 8 | 0.03571428571428571 | 0.0 | 3 | 0.21428571428571427 | 4 |  |  | 8 | 8 | 1.0 |  | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.25 | 48 | 0 | total_50 | test | all | campaign_recall | 0.10491071428571427 | 8 | 0.10491071428571427 | 8 | 0.11607142857142858 | 0.017857142857142856 | 3 | 0.25 | 4 |  |  | 8 | 8 | 1.0 |  | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.25 | 48 | 0 | total_100 | test | all | campaign_recall | 0.125 | 8 | 0.125 | 8 | 0.13392857142857142 | 0.017857142857142856 | 6 | 0.25 | 4 |  |  | 8 | 8 | 1.0 |  | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.25 | 48 | 1 | f1 | test | all | campaign_recall | 0.1361607142857143 | 8 | 0.1361607142857143 | 8 | 0.14285714285714285 | 0.08928571428571429 | 0 | 0.21428571428571427 | 2 |  |  | 0 | 0 | nan |  | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.25 | 48 | 1 | per_inst_10 | test | all | campaign_recall | 0.125 | 8 | 0.125 | 8 | 0.14285714285714285 | 0.03571428571428571 | 3 | 0.21428571428571427 | 2 |  |  | 8 | 8 | 1.0 |  | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.25 | 48 | 1 | per_inst_50 | test | all | campaign_recall | 0.15401785714285715 | 8 | 0.15401785714285715 | 8 | 0.16964285714285715 | 0.08928571428571429 | 0 | 0.21428571428571427 | 2 |  |  | 8 | 8 | 1.0 |  | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.25 | 48 | 1 | per_inst_100 | test | all | campaign_recall | 0.18526785714285715 | 8 | 0.18526785714285715 | 8 | 0.1875 | 0.125 | 3 | 0.23214285714285715 | 1 |  |  | 8 | 8 | 1.0 |  | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.25 | 48 | 1 | total_10 | test | all | campaign_recall | 0.06249999999999999 | 8 | 0.06249999999999999 | 8 | 0.05357142857142857 | 0.0 | 1 | 0.14285714285714285 | 2 |  |  | 8 | 8 | 1.0 |  | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.25 | 48 | 1 | total_50 | test | all | campaign_recall | 0.125 | 8 | 0.125 | 8 | 0.14285714285714285 | 0.03571428571428571 | 3 | 0.21428571428571427 | 2 |  |  | 8 | 8 | 1.0 |  | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.25 | 48 | 1 | total_100 | test | all | campaign_recall | 0.12723214285714285 | 8 | 0.12723214285714285 | 8 | 0.14285714285714285 | 0.03571428571428571 | 3 | 0.21428571428571427 | 2 |  |  | 8 | 8 | 1.0 |  | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.25 | 48 | 2 | f1 | test | all | campaign_recall | 0.109375 | 8 | 0.109375 | 8 | 0.09821428571428571 | 0.0 | 3 | 0.21428571428571427 | 7 |  |  | 0 | 0 | nan |  | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.25 | 48 | 2 | per_inst_10 | test | all | campaign_recall | 0.10714285714285715 | 8 | 0.10714285714285715 | 8 | 0.09821428571428571 | 0.0 | 3 | 0.19642857142857142 | 5 |  |  | 8 | 8 | 1.0 |  | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.25 | 48 | 2 | per_inst_50 | test | all | campaign_recall | 0.16294642857142858 | 8 | 0.16294642857142858 | 8 | 0.1517857142857143 | 0.10714285714285714 | 3 | 0.21428571428571427 | 5 |  |  | 8 | 8 | 1.0 |  | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.25 | 48 | 2 | per_inst_100 | test | all | campaign_recall | 0.18973214285714285 | 8 | 0.18973214285714285 | 8 | 0.1875 | 0.10714285714285714 | 3 | 0.2857142857142857 | 7 |  |  | 8 | 8 | 1.0 |  | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.25 | 48 | 2 | total_10 | test | all | campaign_recall | 0.040178571428571425 | 8 | 0.040178571428571425 | 8 | 0.04464285714285714 | 0.0 | 3 | 0.07142857142857142 | 0 |  |  | 8 | 8 | 1.0 |  | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.25 | 48 | 2 | total_50 | test | all | campaign_recall | 0.09151785714285714 | 8 | 0.09151785714285714 | 8 | 0.09821428571428571 | 0.0 | 3 | 0.19642857142857142 | 5 |  |  | 8 | 8 | 1.0 |  | 8 | 8 | 0 | 0.0 | 0.01 |
| isolated | xgboost | xgboost_centralized | 0.25 | 48 | 2 | total_100 | test | all | campaign_recall | 0.12053571428571429 | 8 | 0.12053571428571429 | 8 | 0.09821428571428571 | 0.07142857142857142 | 2 | 0.19642857142857142 | 5 |  |  | 8 | 8 | 1.0 |  | 8 | 8 | 0 | 0.0 | 0.01 |

## The union (test, subset all)

`total_*` points give each institution B / K so the summed volume
meets B; `per_inst_*` points give each institution the full B, and
their summed volume is printed beside them. `per_inst_*` is not a
budgeted point for an isolated institution - the binding count
beside it says how often the budget set the threshold at all.

**The union's F1 point is not comparable across visibility
targets, because its cost is not.** Measured over all twelve
cells, as summed false alarms a day at the F1 point:

| target | cheapest cell | dearest cell | union recall |
|---:|---:|---:|---|
| 1.00 | **1,321.5** | **2,119.4** | 0.446-0.571 |
| 0.75 | 39.0 | 74.5 | 0.500-0.625 |
| 0.50 | 61.1 | 86.7 | 0.518-0.607 |
| 0.25 | 53.3 | 252.6 | 0.518-0.696 |

The factor between target 1.0 and the rest runs from **5.2** -
its cheapest cell against the dearest cell elsewhere - to
**54.4**, its dearest against the cheapest elsewhere. Union
recall sits in the same 0.45-0.70 band at every target, so the
recall column looks comparable and is not.

**The price is not stable within a target either.** Target 0.25
spans 53.3 to 252.6 a day across its three seeds, a 4.7x range
at one visibility level - `t025_s0` is the outlier, and it is why
no single number can stand for a target's cost. Target 0.75
spans 1.9x and target 1.0 itself 1.6x.

The cause is in the taus, and it is the same starvation the
degenerate flag marks: at target 1.0 one institution holds a
whole campaign and the rest see almost nothing, their validation
F1 curves are nearly flat, and the F1 rule hands them a very
permissive threshold - 0.05 at `t100_s2` institution 1, 0.1 at
`t100_s0` institution 3 and `t100_s1` institution 4. The union
inherits the flood: on `t100_s2`, institution 1 alone raises
**1,956.0 of the 2,119.4** summed false alarms a day, 92% of the
total.

Two consequences, in this order. **A union F1 number is never
quoted without its realised false-alarm rate** - that is what
`false_alarms_per_day` and `summed_false_alarms_per_day` are doing
in the table below, and a quotation that drops them is reporting a
recall at an unstated and wildly varying price. And **a
cross-target reading of union recall at the F1 point is confounded
by cost** and must not be made; `total_10` holds alert volume
fixed by construction and is the point that supports it.

**Which points are primary does not change.** `f1` and `total_10`
were designated in advance, and re-designating them now, on the
strength of a result, would be the post-hoc move this stage is
built to avoid. The F1 point stays, reported with its price.

| visibility_target | seed | operating_point | campaign_recall | oracle_recall | recall_relative_to_ceiling | false_alarms_per_day | summed_false_alarms_per_day | duplicate_clusters | n_institutions_operating |
|---|---|---|---|---|---|---|---|---|---|
| 1.0 | 0 | f1 | 0.4464285714285714 | 0.8928571428571429 | 0.5 | 1476.63 | 1476.63 | 0 | 7 |
| 1.0 | 0 | per_inst_10 | 0.5535714285714286 | 0.8928571428571429 | 0.62 | 37.47 | 37.47 | 0 | 8 |
| 1.0 | 0 | per_inst_50 | 0.625 | 0.8928571428571429 | 0.7 | 167.79 | 167.79 | 4 | 8 |
| 1.0 | 0 | per_inst_100 | 0.6964285714285714 | 0.8928571428571429 | 0.7799999999999999 | 440.63 | 440.63 | 4 | 8 |
| 1.0 | 0 | total_10 | 0.4464285714285714 | 0.8928571428571429 | 0.5 | 2.11 | 2.11 | 0 | 8 |
| 1.0 | 0 | total_50 | 0.4642857142857143 | 0.8928571428571429 | 0.52 | 13.68 | 13.68 | 0 | 8 |
| 1.0 | 0 | total_100 | 0.5714285714285714 | 0.8928571428571429 | 0.6399999999999999 | 50.32 | 50.32 | 0 | 8 |
| 1.0 | 1 | f1 | 0.5357142857142857 | 0.8928571428571429 | 0.6 | 1321.47 | 1321.47 | 0 | 8 |
| 1.0 | 1 | per_inst_10 | 0.5178571428571429 | 0.8928571428571429 | 0.5800000000000001 | 43.58 | 45.05 | 7 | 8 |
| 1.0 | 1 | per_inst_50 | 0.7142857142857143 | 0.8928571428571429 | 0.7999999999999999 | 214.53 | 216.0 | 7 | 8 |
| 1.0 | 1 | per_inst_100 | 0.7142857142857143 | 0.8928571428571429 | 0.7999999999999999 | 465.05 | 465.05 | 1 | 8 |
| 1.0 | 1 | total_10 | 0.4107142857142857 | 0.8928571428571429 | 0.4599999999999999 | 2.11 | 2.11 | 0 | 8 |
| 1.0 | 1 | total_50 | 0.4642857142857143 | 0.8928571428571429 | 0.52 | 8.84 | 8.84 | 0 | 8 |
| 1.0 | 1 | total_100 | 0.5178571428571429 | 0.8928571428571429 | 0.5800000000000001 | 43.58 | 45.05 | 7 | 8 |
| 1.0 | 2 | f1 | 0.5714285714285714 | 0.8928571428571429 | 0.6399999999999999 | 2119.16 | 2119.37 | 1 | 7 |
| 1.0 | 2 | per_inst_10 | 0.4285714285714285 | 0.8928571428571429 | 0.4799999999999999 | 29.47 | 29.47 | 1 | 8 |
| 1.0 | 2 | per_inst_50 | 0.5714285714285714 | 0.8928571428571429 | 0.6399999999999999 | 162.11 | 162.11 | 6 | 8 |
| 1.0 | 2 | per_inst_100 | 0.625 | 0.8928571428571429 | 0.7 | 499.58 | 500.21 | 12 | 8 |
| 1.0 | 2 | total_10 | 0.3392857142857143 | 0.8928571428571429 | 0.38 | 2.95 | 2.95 | 0 | 8 |
| 1.0 | 2 | total_50 | 0.4107142857142857 | 0.8928571428571429 | 0.4599999999999999 | 10.32 | 10.32 | 0 | 8 |
| 1.0 | 2 | total_100 | 0.4285714285714285 | 0.8928571428571429 | 0.4799999999999999 | 29.47 | 29.47 | 1 | 8 |
| 0.75 | 0 | f1 | 0.5892857142857143 | 0.8928571428571429 | 0.66 | 57.47 | 58.32 | 28 | 8 |
| 0.75 | 0 | per_inst_10 | 0.5714285714285714 | 0.8928571428571429 | 0.6399999999999999 | 36.21 | 37.05 | 28 | 8 |
| 0.75 | 0 | per_inst_50 | 0.6428571428571429 | 0.8928571428571429 | 0.72 | 213.47 | 213.47 | 45 | 8 |
| 0.75 | 0 | per_inst_100 | 0.6785714285714286 | 0.8928571428571429 | 0.76 | 422.11 | 422.11 | 51 | 8 |
| 0.75 | 0 | total_10 | 0.4464285714285714 | 0.8928571428571429 | 0.5 | 3.58 | 3.58 | 12 | 8 |
| 0.75 | 0 | total_50 | 0.5178571428571429 | 0.8928571428571429 | 0.5800000000000001 | 20.84 | 20.84 | 21 | 8 |
| 0.75 | 0 | total_100 | 0.5892857142857143 | 0.8928571428571429 | 0.66 | 64.63 | 65.47 | 38 | 8 |
| 0.75 | 1 | f1 | 0.5 | 0.8928571428571429 | 0.5599999999999999 | 38.95 | 38.95 | 12 | 8 |
| 0.75 | 1 | per_inst_10 | 0.5178571428571429 | 0.8928571428571429 | 0.5800000000000001 | 31.16 | 31.16 | 11 | 8 |
| 0.75 | 1 | per_inst_50 | 0.5714285714285714 | 0.8928571428571429 | 0.6399999999999999 | 169.89 | 169.89 | 23 | 8 |
| 0.75 | 1 | per_inst_100 | 0.6785714285714286 | 0.8928571428571429 | 0.76 | 438.95 | 438.95 | 31 | 8 |
| 0.75 | 1 | total_10 | 0.3928571428571428 | 0.8928571428571429 | 0.4399999999999999 | 3.37 | 3.37 | 1 | 8 |
| 0.75 | 1 | total_50 | 0.4821428571428571 | 0.8928571428571429 | 0.54 | 17.89 | 17.89 | 8 | 8 |
| 0.75 | 1 | total_100 | 0.5178571428571429 | 0.8928571428571429 | 0.5800000000000001 | 55.79 | 55.79 | 9 | 8 |
| 0.75 | 2 | f1 | 0.625 | 0.8928571428571429 | 0.7 | 74.53 | 74.53 | 15 | 8 |
| 0.75 | 2 | per_inst_10 | 0.6071428571428571 | 0.8928571428571429 | 0.6799999999999999 | 38.74 | 38.74 | 10 | 8 |
| 0.75 | 2 | per_inst_50 | 0.625 | 0.8928571428571429 | 0.7 | 196.0 | 196.42 | 18 | 8 |
| 0.75 | 2 | per_inst_100 | 0.6785714285714286 | 0.8928571428571429 | 0.76 | 500.63 | 501.89 | 33 | 8 |
| 0.75 | 2 | total_10 | 0.3928571428571428 | 0.8928571428571429 | 0.4399999999999999 | 1.89 | 1.89 | 4 | 8 |
| 0.75 | 2 | total_50 | 0.5892857142857143 | 0.8928571428571429 | 0.66 | 26.11 | 26.11 | 11 | 8 |
| 0.75 | 2 | total_100 | 0.6071428571428571 | 0.8928571428571429 | 0.6799999999999999 | 45.68 | 45.68 | 13 | 8 |
| 0.5 | 0 | f1 | 0.5535714285714286 | 0.8928571428571429 | 0.62 | 86.74 | 86.74 | 10 | 8 |
| 0.5 | 0 | per_inst_10 | 0.5 | 0.8928571428571429 | 0.5599999999999999 | 45.89 | 45.89 | 12 | 8 |
| 0.5 | 0 | per_inst_50 | 0.6071428571428571 | 0.8928571428571429 | 0.6799999999999999 | 218.32 | 218.32 | 30 | 8 |
| 0.5 | 0 | per_inst_100 | 0.6785714285714286 | 0.8928571428571429 | 0.76 | 438.95 | 438.95 | 36 | 8 |
| 0.5 | 0 | total_10 | 0.4107142857142857 | 0.8928571428571429 | 0.4599999999999999 | 2.32 | 2.32 | 5 | 8 |
| 0.5 | 0 | total_50 | 0.4642857142857143 | 0.8928571428571429 | 0.52 | 26.53 | 26.53 | 7 | 8 |
| 0.5 | 0 | total_100 | 0.5178571428571429 | 0.8928571428571429 | 0.5800000000000001 | 53.05 | 53.05 | 14 | 8 |
| 0.5 | 1 | f1 | 0.6071428571428571 | 0.8928571428571429 | 0.6799999999999999 | 61.05 | 61.05 | 1 | 8 |
| 0.5 | 1 | per_inst_10 | 0.5714285714285714 | 0.8928571428571429 | 0.6399999999999999 | 27.58 | 27.79 | 3 | 8 |
| 0.5 | 1 | per_inst_50 | 0.6428571428571429 | 0.8928571428571429 | 0.72 | 131.37 | 131.79 | 4 | 8 |
| 0.5 | 1 | per_inst_100 | 0.7321428571428571 | 0.8928571428571429 | 0.82 | 506.95 | 508.21 | 15 | 8 |
| 0.5 | 1 | total_10 | 0.2857142857142857 | 0.8928571428571429 | 0.3199999999999999 | 1.89 | 1.89 | 0 | 8 |
| 0.5 | 1 | total_50 | 0.5 | 0.8928571428571429 | 0.5599999999999999 | 20.84 | 20.84 | 0 | 8 |
| 0.5 | 1 | total_100 | 0.5892857142857143 | 0.8928571428571429 | 0.66 | 35.37 | 35.58 | 3 | 8 |
| 0.5 | 2 | f1 | 0.5178571428571429 | 0.8928571428571429 | 0.5800000000000001 | 76.42 | 76.42 | 15 | 8 |
| 0.5 | 2 | per_inst_10 | 0.4821428571428571 | 0.8928571428571429 | 0.54 | 27.37 | 27.37 | 13 | 8 |
| 0.5 | 2 | per_inst_50 | 0.5714285714285714 | 0.8928571428571429 | 0.6399999999999999 | 148.21 | 148.42 | 17 | 8 |
| 0.5 | 2 | per_inst_100 | 0.6607142857142857 | 0.8928571428571429 | 0.74 | 471.37 | 473.05 | 29 | 8 |
| 0.5 | 2 | total_10 | 0.2678571428571428 | 0.8928571428571429 | 0.3 | 4.0 | 4.0 | 0 | 8 |
| 0.5 | 2 | total_50 | 0.4821428571428571 | 0.8928571428571429 | 0.54 | 22.74 | 22.74 | 8 | 8 |
| 0.5 | 2 | total_100 | 0.5 | 0.8928571428571429 | 0.5599999999999999 | 43.58 | 43.79 | 14 | 8 |
| 0.25 | 0 | f1 | 0.5892857142857143 | 0.8928571428571429 | 0.66 | 252.63 | 252.63 | 12 | 8 |
| 0.25 | 0 | per_inst_10 | 0.5892857142857143 | 0.8928571428571429 | 0.66 | 43.79 | 43.79 | 8 | 8 |
| 0.25 | 0 | per_inst_50 | 0.6428571428571429 | 0.8928571428571429 | 0.72 | 177.68 | 177.68 | 24 | 8 |
| 0.25 | 0 | per_inst_100 | 0.6428571428571429 | 0.8928571428571429 | 0.72 | 454.95 | 458.32 | 53 | 8 |
| 0.25 | 0 | total_10 | 0.3392857142857143 | 0.8928571428571429 | 0.38 | 1.68 | 1.68 | 1 | 8 |
| 0.25 | 0 | total_50 | 0.5178571428571429 | 0.8928571428571429 | 0.5800000000000001 | 28.42 | 28.42 | 7 | 8 |
| 0.25 | 0 | total_100 | 0.5892857142857143 | 0.8928571428571429 | 0.66 | 48.84 | 48.84 | 10 | 8 |
| 0.25 | 1 | f1 | 0.6964285714285714 | 0.8928571428571429 | 0.7799999999999999 | 69.68 | 69.89 | 4 | 8 |
| 0.25 | 1 | per_inst_10 | 0.5892857142857143 | 0.8928571428571429 | 0.66 | 39.16 | 39.16 | 4 | 8 |
| 0.25 | 1 | per_inst_50 | 0.7142857142857143 | 0.8928571428571429 | 0.7999999999999999 | 196.84 | 197.26 | 12 | 8 |
| 0.25 | 1 | per_inst_100 | 0.7321428571428571 | 0.8928571428571429 | 0.82 | 542.95 | 545.68 | 34 | 8 |
| 0.25 | 1 | total_10 | 0.39285714285714285 | 0.8928571428571429 | 0.43999999999999995 | 3.16 | 3.16 | 1 | 8 |
| 0.25 | 1 | total_50 | 0.5892857142857143 | 0.8928571428571429 | 0.66 | 39.16 | 39.16 | 4 | 8 |
| 0.25 | 1 | total_100 | 0.6071428571428571 | 0.8928571428571429 | 0.6799999999999999 | 45.26 | 45.26 | 3 | 8 |
| 0.25 | 2 | f1 | 0.5178571428571429 | 0.8928571428571429 | 0.5800000000000001 | 53.26 | 53.26 | 18 | 8 |
| 0.25 | 2 | per_inst_10 | 0.5 | 0.8928571428571429 | 0.5599999999999999 | 33.68 | 33.68 | 13 | 8 |
| 0.25 | 2 | per_inst_50 | 0.6785714285714286 | 0.8928571428571429 | 0.76 | 189.47 | 189.47 | 25 | 8 |
| 0.25 | 2 | per_inst_100 | 0.75 | 0.8928571428571429 | 0.84 | 451.16 | 454.11 | 51 | 8 |
| 0.25 | 2 | total_10 | 0.2857142857142857 | 0.8928571428571429 | 0.31999999999999995 | 2.11 | 2.11 | 1 | 8 |
| 0.25 | 2 | total_50 | 0.4642857142857143 | 0.8928571428571429 | 0.52 | 15.79 | 15.79 | 11 | 8 |
| 0.25 | 2 | total_100 | 0.5535714285714286 | 0.8928571428571429 | 0.62 | 43.37 | 43.37 | 14 | 8 |

## Timing

| Step | Seconds | Memory | True peak |
|---|---:|---:|---|
| build pipeline | 31.6 | 3,173 MB | yes |
| assignment t025_s0 | 1.1 | 3,173 MB | yes |
| evaluate t025_s0 | 2,720.0 | 4,460 MB | yes |
| assignment t025_s1 | 1.1 | 4,460 MB | yes |
| evaluate t025_s1 | 2,634.4 | 4,510 MB | yes |
| assignment t025_s2 | 1.1 | 4,510 MB | yes |
| evaluate t025_s2 | 2,634.7 | 4,510 MB | yes |
