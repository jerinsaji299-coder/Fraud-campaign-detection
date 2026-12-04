# Phase 4 cross-check: every README figure, its source, and the command

One table. Every figure the README states for Phase 4, the file and row it
comes from, and the command that reproduces it.

**The one command is:**

```
cd backend
python scripts/verify_phase4_crosscheck.py
```

It re-derives every **committed** figure from its source file and prints PASS
or FAIL per figure with the value it recomputed. Exit 0 if all match. Add
`--json` for the machine-readable form.

**Current state: 621 passed, 0 failed, 0 skipped.** **Nothing is skipped for
the first time.** The ten that were — all session B's, reported before any
CSV was committed — became derivable when C3's twelve-cell report landed on
2026-11-28, and §6 now records what each one re-derived to instead of listing
it as unchecked. A skipped figure is one the README asserts on trust, and
that list is empty.

**The script also checks what it is supposed to check.**
`backend/scripts/verify_phase4_crosscheck_manifest.txt` lists every expected
check name by section, and each run compares the names it produced against
that list, failing on a manifested name that did not run and on a name that
ran unmanifested. Two defects on 2026-11-28 are why: a section that raises
used to abort the run with a traceback and no summary, and a commit that
deleted four checks while adding 87 raised the total so that nothing said
anything had gone. Verified by deleting a check (1 FAIL, named) and by making
a section raise (2 FAILs, one naming the section, one naming all 128 checks
lost from that point on).

Last updated 2026-11-28.

---

## 1. The centralized comparator and the seed-noise floor (O1)

Source for all of these: **`docs/reference/evaluate_baseline.csv`**, rows with
`split=test`, `variant=xgboost_centralized`, `lookback_h=48`,
`test_subset=all`. Phase 3's seeds are **model** seeds.

| Figure | Value | How to locate it |
|---|---:|---|
| centralized recall, per model seed | 0.696 / 0.661 / 0.696 / 0.661 / 0.679 | `campaign_recall`, sorted by `seed` |
| centralized relative, per model seed | 0.78 / 0.74 / 0.78 / 0.74 / 0.76 | `recall_relative_to_ceiling`, sorted by `seed` |
| **Phase 3 headline** (five-seed mean) | **0.679 / 0.760** | mean of the five rows |
| **Phase 4 comparator** (`matched_seed0`) | **0.696 / 0.780** | the `seed == 0` row alone |
| rejected: three seeds as model seeds | 0.6845 / 0.7667 | mean of `seed <= 2` |
| centralized ceiling at L = 48 | 0.8928571 (= 50/56) | `oracle_recall`; `nunique() == 1` across seeds |
| tau chosen | 0.99 | `tau`, identical at every seed |
| **model-seed spread** | 0.0357 recall, 0.040 relative | `max - min` of the two columns |
| the spread as campaigns | **2.00 of 56** | `0.0357 × n_campaigns` |
| spread ÷ (union → centralized gap) | 1/7 to 1/4.5 | `0.040 / (0.780 − 0.600)` and `/ (0.780 − 0.500)` |
| spread ÷ (lone institution → centralized gap) | ~1/11 to ~1/10 | `0.040 / (0.780 − 0.369)` and `/ (0.780 − 0.306)` |
| room for 4.2 against the matched comparator | **0.18 – 0.28** | `0.780 − 0.600` and `0.780 − 0.500` |

**The two centralized numbers are both correct and measure different things.**
0.679 / 0.760 is the five-model-seed mean and remains the Phase 3 baseline
headline. 0.696 / 0.780 is model seed 0, the Phase 4 comparator, because every
federated booster is model seed 0 and Phase 4 studies fragmentation rather
than model seed. See the README section "The two centralized numbers, and why
both are right".

## 2. Stage 4.1 session A — the 96 boosters

Source: **`docs/reference/train_isolated.csv`** (96 rows), with
`docs/reference/train_isolated.{md,json}` beside it.

| Figure | Value | How to locate it |
|---|---:|---|
| institution-cells | 96 | `len(frame)` |
| cells at `tier == normal` | 96 of 96 | `(tier == "normal").sum()` |
| untrained cells | 0 | `(~trained).sum()` |
| thinnest cell | 1,003 positives | `n_positive.min()` |
| thinnest cell identity | target 1.0, seed 1, institution 2 | the row at `n_positive.idxmin()` |
| mean positives per cell | 1,598.1 | `n_positive.mean()` |
| mean rows per cell | 1,999,169 | `n_rows.mean()` |
| class weights | 435.23 – 4,014.69 | `class_weight_min.min()`, `class_weight_max.max()` |
| windows per cell | 9 | `n_windows`, every row |
| booster time | 83.8s mean, 79.1 – 111.1s | `train_seconds` mean/min/max |
| cross-institution spread, full data | 2.42 / 1.93 / 1.89 / 1.91 | `max/min` of `n_positive` within each `visibility_target` |
| the three fragmented targets' span | 2.12% | `max/min` of those last three ratios |
| target 1.0 above the three | 25.1% and 27.8% (quoted as "25-28%") | `2.42/1.93 − 1`, `2.42/1.89 − 1` |
| institution 0 vs the cross-institution mean | **1.442× positives on 1.020× rows** | `groupby("institution").sum()`, index 0 ÷ mean |
| institution 0 tops the positives in | **12 of 12 cells** | per `(target, seed)`, `argmax` of `n_positive` |

Timing figures quoted in prose and not in the CSV — 2.25 h total, 8,094.0s
instrumented against 8,130s in the log, 5,353 MB peak — come from
`docs/reference/train_isolated.json`'s timing block and the session log.

## 3. The tau grid's top, and why it cannot be extended

Source: **`fraudcamp.evaluation.MODEL_TAU_GRID`** plus IEEE 754 binary32.

| Figure | Value | How |
|---|---:|---|
| grid points | 22 | `len(MODEL_TAU_GRID)` |
| grid top | 0.9999999 | `grid[-1]` |
| 1.0 excluded | yes | `1.0 not in grid` |
| float32 values strictly between the top and 1.0 | **exactly 1** | `np.nextafter` walk from `grid[-1]` to 1.0 |
| that value | 1 − 6.0e-8 | the first `nextafter` step |
| 1 − 1e-8 in float32 | **is 1.0** | `np.float32(1 - 1e-8)` |

So the one excluded cell in session B is a **representability** limit, not a
short grid.

## 4. The 1% sample figures — development only

These are regenerable but **not committed**, because artifacts are not
committed. The verifier checks them when the artifacts are present locally and
reports them as skipped otherwise.

| Figure | Value | Source (uncommitted) | Command |
|---|---:|---|---|
| stage 4.0 spread at L = 48 | 3.13 / 2.03 / 1.76 / 1.60 | `backend/artifacts/federation_dev/institution_split.csv` | `python scripts/run_institution_split.py --config configs/local.yaml` |
| stage 4.1 spread, seed 0 | 2.01 / 1.86 / 1.44 / 1.53 | `backend/artifacts/isolated_dev/phase4_isolated_institutions.csv` | `python scripts/run_isolated.py --config configs/local.yaml` |
| institution composition, bank 70 at 33.6% of institution 0's load | — | `backend/artifacts/federation_dev/institution_composition.csv` | `python scripts/run_institution_composition.py --config configs/local.yaml` |
| chain ratios: fedavg **1.21×**, evidence **0.85×**, fedavg_evidence **1.06×**, evidence training **1.46×** | — | **`docs/reference/phase4_chain_sample.json`** (committed) | `python scripts/run_phase4_chain.py --config configs/local.yaml` |
| ceilings agree across all four conditions, 256 ceiling cells each | max disagreement **0.0** | same | same |
| union ceiling equals centralized ceiling, 32 comparisons | difference **0.0** | same | same |
| whole chain, 4 targets, seed 0 | 2,609s, exit 3 (12 low-edge taus) | same | same |

| backfill reconstructs the measured F1 value to | **≤ 2.22e-16** over 32 (cell, institution) pairs | `artifacts/isolated_dev/phase4_isolated.json` + its combined CSVs | `python scripts/verify_f1_backfill.py` |

That last row has its **own** command because it is the evidence for a
decision not to spend ~1.5 h re-running session B's two cells. It needs a run
where both the tau curve and the summary row are on disk, which is a local
isolated run: the JSON carries `tau_curves`, the Kaggle per-cell CSVs do not.
The script stages the run's cells with the new columns stripped, runs the real
`backfill-f1-value`, and compares. It is **one ULP, not bit-exact** - the
per-cell CSV stores precision and recall at 16 significant digits, so `1/26`
round-trips as `0.0384615384615384`.

The dry run's own figures **are** committed, as
`docs/reference/phase4_chain_sample.{md,json}` and
`phase4_compare_sample{,_headline}.csv`, fenced as development-only. The
verifier checks the ratios and both ceiling checks against them.

> **The ratios above replaced a first set taken from one cell** — 1.41 / 1.15
> / 0.44 / 4.2 — every one of which was wrong. The one-cell `train-evidence`
> had the cold boundary-account pass inside it; the one-cell `fedavg` was
> measured under different load. Fixing the verifier's own baseline matcher
> was what surfaced it: matching `" isolated"` also matched
> `"train isolated"`, so it first reported a fedavg ratio of **20.45** by
> dividing an evaluation by a training time.

**A caution the README repeats and this table restates:** the sample thins the
background to 1%, so its positive rate is ~3.3% against the full data's
0.102%. Precision, false alarms per day, every budget-chosen tau and every
binding count are properties of the thinned sample. Two figures already
reversed between the sample and the full data — the budget binding (0 of 8 →
all) and the near-ceiling reading (0.62-0.89 → 0.306-0.369).

## 5. Stage 4.1 session C1 — the gate evidence (2026-11-18)

Source for all of these: **`docs/reference/phase4_isolated_c1_t100_s2*`**,
the nine artifacts of the one cell C1 evaluated. **One cell of the full data,
not a pooled Phase 4 result** — `t100_s2` alone, target 1.0, seed 2.

| Figure | Claimed | Source row |
|---|---|---|
| low-edge F1 taus in the cell | 1, institution 1 | `_taus.csv`, `operating_point == f1`, `tau_edge == low` |
| institution 1 `f1_best_value` | 0.0027, degenerate | the same row |
| institution 1 curve maximum, and 0 from tau 0.3 up | 0.0027, then 0.0 | `tau_curves["1"]` in the cell JSON |
| high-edge F1 taus in the cell | 1, institution 2 | `_taus.csv`, `tau_edge == high` |
| institution 2 `f1_best_value`, curve maximum, campaigns ever detected on validation | 0.0, 0.0, 0 over all 22 points | `_taus.csv` and `tau_curves["2"]` |
| institution 2 budget points **defined** | 6 of 6 | `_taus.csv`, its six non-`f1` rows |
| institution 2 validation oracle recall and reachable campaigns | 0.0 and 0 — the only such institution in the cell | `_ceilings.csv`, `eval_split == val`, `test_subset == all` |
| F1 pooled mean over the 7 remaining, per split | val 0.082418, test 0.094388, stress 0.058271 | `_summary.csv`, the `f1` / subset-`all` rows |
| the same with institution 2 entered at recall 0 | val 0.072115, test 0.082589, stress 0.050987 | the same rows plus one zero |
| the relative change that would be | **−12.5% on every split** | arithmetic on the two above: adding a zero to seven values is a 7/8 scaling |
| institution 1 test recall at `f1` — the highest of the seven | 0.2321 | `_summary.csv`, test / `f1` |
| the F1 mean if institution 1 were dropped too (rejected option C) | 0.0714 | the same rows without institution 1 |
| institution 2 test recall at `total_10`, and institutions beating it | 0.0714, and 1 — so second of the eight | `_summary.csv`, test / `total_10` |
| degenerate curves in the cell, and the panel | **2 of 8** | `_taus.csv`, the eight `f1` rows |
| the same count **as C1 shipped it** | 1 of 7 | `_pooled.csv` — the figure the 2026-11-18 denominator fix changes, pinned here so the change is visible rather than silent |

The last two rows are the only place this script checks a figure **and** the
superseded version of it. C1's artifacts were written before the denominator
fix, so they still say 1 of 7; every cell from C2 onward says 2 of 8 for a
cell shaped like this one. Both are correct for what they are, and keeping
both checkable is what stops the change looking like a drift.

*Added 2026-11-18, after the fix was found not to reach them:* a cell written
before the fix is reloaded verbatim, so the count is re-taken at assembly by
`_recount_degenerate_on_reload`. Run against these artifacts it moves C1's 12
pooled and 12 union rows from `1 of 7` to `2 of 8` and leaves C2's alone.

## 5b. Stage 4.1 session C2 — targets 0.75 and 0.50 (2026-11-18)

Source for all of these: **`docs/reference/phase4_isolated_c2*`**, the nine
artifacts of the six cells C2 evaluated.

| Figure | Claimed | Source row |
|---|---|---|
| cells, and institution-cells | 6 and 48, targets 0.5 and 0.75 | `_taus.csv`, distinct `(visibility_target, seed)` and the `f1` rows |
| degenerate F1 curves | **0** — and 0 rows with no flag at all | `_taus.csv`, the 48 `f1` rows |
| undefined F1 points, and tau rows at a grid edge | 0 and 0 | `_taus.csv`, `defined` and `tau_edge` |
| the exit code, from the artifacts rather than the expectation | 0 edge taus over 6 cells, so **exit 0** | `tau_at_grid_edge` and `cells` in `phase4_isolated_c2.json` |
| the F1 tau range | 0.9 to 0.995 — the interior of the grid | `_taus.csv`, the 48 `f1` rows |
| the `f1_best_value` range | 0.0317 to 0.3226 | the same rows |
| budget points, and how many bind | 288 of 288 | `_taus.csv`, the non-`f1` rows |
| union recall at `f1`, and what it costs | 0.500-0.625 at **39.0-86.7 /day** | `_union.csv`, test / subset `all` |
| union recall at `total_10`, and what it costs | 0.268-0.446 at **1.9-4.0 /day** | the same rows |
| the same at target 1.0 | 0.571 at **2,119.2 /day** | `phase4_isolated_c1_t100_s2_union.csv`, test / `all` |
| the factor between them | **24.4x** against C2's dearest cell, **54.4x** against its cheapest | arithmetic on the two above |
| the mechanism: institution 1's tau and its own volume | 0.05, and **1,956.0 /day** — 92.3% of the union's summed total | `phase4_isolated_c1_t100_s2_summary.csv`, test / `f1` |
| union oracle recall at 0.75 and 0.50 | **0.8928571** at every cell — the centralized ceiling | `_union.csv`, test / `all` |
| the counterfactual behind the proposal: union F1 without institution 1 | 32 campaigns to **23 of 56**, 0.571 to **0.411**, at a cost of **≤163.4 /day** | recomputed from `phase4_isolated_c1_t100_s2_outcomes.csv`, the per-institution `f1` / test rows |
| the rule the README states about quoting any of this | *"Cross-target comparison at the F1 point is confounded by cost"* | `README.md` — a form of words, checked as one |

The last row is checked because the cost figures only mean something
alongside the rule they were recorded for. The counterfactual row is checked
because a recommendation nobody can re-derive is a recommendation taken on
trust.

## 5c. The ASSEMBLY path — what a reloaded cell becomes (2026-11-18)

Every other section here checks a figure **as some session wrote it**. This
one checks it **as the report over all twelve cells will carry it**, which is
a different number: a cell evaluated earlier is reloaded from its own CSVs and
then corrected at assembly, and only the corrected value is published.

Added after a fix that was committed, unit-tested and still absent from the
report. `degenerate_summary` began counting over the panel, nine of the twelve
cells were already on disk, their rows reload verbatim, and **nothing here
looked at the assembled value** — so this script passed 111 of 111 with the
published count still at the old denominator, and pinned C1's
`n_f1_degenerate` at 1 as correct, which it is for that file.

Source: the runner's own reload helpers, imported and run over
**`docs/reference/phase4_isolated_c1_t100_s2*`** and
**`docs/reference/phase4_isolated_c2*`**.

| Figure | Claimed | How |
|---|---|---|
| reasons re-derived on C1, and which | 1, institution 2 | `_reclassify_high_edge_reasons` over C1's reloaded rows |
| the reason before and after | `TAU_BEYOND_GRID` → `VAL_UNREACHABLE` | the one moved row |
| row families whose count moves | `pooled` and `union` | `_recount_degenerate_on_reload` |
| rows re-counted, per family | 12 pooled, 12 union | the same |
| the count before and after | **1 of 7** → **2 of 8**, panel **8** | the value C1 shipped, and the value the twelve-cell report will carry |
| one denominator across every row of the cell | 1 distinct pair over 42 pooled and 84 union rows | the published state, not the diff |
| `n_institutions` present on every row | 0 missing | the column old rows did not carry at all |
| idempotence | nothing further on a second pass | both helpers, run twice — C3 may reload a cell more than once |
| a clean cell comes through untouched | 0 reasons moved, 0 counts re-taken on C2 | the same helpers over C2's six cells |
| and still gains the panel size | 0 pooled rows missing `n_institutions` | added even where the count does not move |

**Why this is here and not only in the unit tests.** The unit tests drive
these helpers with hand-built dictionaries, which is exactly how the fix
passed its own test while missing the cells it was written for. The committed
rows have NaNs where a column did not exist yet, strings where a bool is
expected, and a float32 tau round-tripped through CSV.

**Checked by putting the bug back.** Reinstating the pre-fix behaviour turns
six of these checks red, including *"C1 pooled_rows all at one denominator:
claimed 1, recomputed 2"*. Before this section existed, the same reinstatement
changed nothing in this script's output.

**Not covered, stated rather than implied:** the D6 `uncapped_*` →
`per_inst_*` rename lives in a C3 notebook cell rather than in code, so
nothing tested it; and no figure of the twelve-cell report was checked,
because that report did not exist. **Both were closed on 2026-11-28**, when
C3 wrote the report: §5d covers the rename and the report's figures over the
nine committed files. What is left uncovered is named at the end of §5d.

## 5d. The twelve-cell report — 81 checks, added 2026-11-28

Source: **`docs/reference/phase4_isolated_*`**, the nine files session C3
wrote. Section `twelve_cell_report` in the script. This is the section the
2026-11-18 entry below said would become possible "when C3 writes it".

Four things are covered here that nothing covered before.

**Every figure the report's own prose quotes.** A figure that appears only in
the generated report is still a figure a reader acts on, so the derivation
behind each one is re-run: the hub institution's share of the training
positives (most in **12 of 12** cells, **1.44×** the panel mean on **1.02×**
the rows, from `train_isolated.csv`); the exclusion-direction derivation on
`t100_s2` (**0.0944 → 0.0826** test, **0.0824 → 0.0721** validation,
**0.0583 → 0.0510** stress, one drop of **12.5%** across all three, by the
7/8 scaling the prose names); the excluded institution's standing at the
budget points (defined at all **six**, and **second of eight** at `total_10`
on test); the three permissive taus (**0.05** at `t100_s2` institution 1,
**0.1** at `t100_s0` institution 3 and `t100_s1` institution 4); the union's
price per target; the flood (**1,956.0 of 2,119.4** a day, **92%**, from one
institution); and the **2.22 h** of evaluation C3 did itself.

**The union's false-alarm range at every target**, since the claim that the
F1 point is not comparable across targets is a claim about these twelve
numbers: **1,321.47-2,119.37** a day at target 1.0 against **38.95-74.53** at
0.75, **61.05-86.74** at 0.50 and **53.26-252.63** at 0.25. The factor is
pinned twice — as the prose states it (24-54, against the one target-1.0
cell) and over all four targets (**5.23-54.41**). Beside it, `total_10`'s
range over all twelve cells, **1.7-4.0** a day, which is what makes it the
point a cross-target reading may be taken at. The union's summed rate is also
checked to BE the sum of its members' rates, so a price printed beside a
recall cannot drift from the alarms the members actually raised.

**The D6 `uncapped_* → per_inst_*` rename**, which until now lived in a
notebook cell with nothing testing it. Eight checks: no `uncapped` string in
any of the nine committed files, exactly the seven designated operating
points, all **288** `per_inst_*` tau rows present with a tau, all **48** of
them in session B's two cells populated and defined, and all **576** of B's
`per_inst_*` summary rows carrying a metric wherever a campaign was
reachable. The last one is the shape that matters: an unrenamed column leaves
an empty metric *beside a reachable campaign*, which is different from the
six rows that are legitimately empty — the validation `oracle_reachable`
subset of the two starved institutions, where `n_campaigns` is 0 and a recall
would be 0/0. Those six are checked to be exactly that, and to belong to
exactly the two excluded institutions.

**The two exclusions and the degeneracy counts.** Both exclusions are checked
to be the zero-validation-ceiling case and to say so: the set of
institution-cells with `n_oracle_reachable == 0` on validation is checked to
**equal** the excluded set over all 96, so an exclusion arising from anything
else is a failure rather than a silence, and no `undefined_reason` in the
8,064 summary rows may claim the optimum lies beyond the grid. The three edge
taus are checked as two high and one low, with the low-edge institution
**kept**. Each cell is checked to publish exactly **one**
`(n_f1_degenerate, n_institutions)` pair across all 1,512 pooled and union
rows, with `t100_s2` at **2 of 8** — the value the 2026-11-18 near-miss would
have published as `1 of 7`. This is the first check of the **published**
count rather than of the helper that computes it.

**Checked by putting each bug back.** Twelve defects were reinstated one at a
time against a copy of `docs/reference/`, and every one turns at least one
check red:

| Bug reinstated | Checks that go red |
|---|---:|
| the degeneracy count not re-taken on reload (`t100_s2` at 1 of 7) | 2 |
| the panel-size column absent on reloaded rows | 2 |
| the exclusion reason not re-derived (`TAU_BEYOND_GRID` wording) | 2 |
| the D6 rename skipped on session B's two cells | 8 |
| the per-**cell** backfill gate (`t100_s0` institution 0 left empty) | 2 |
| an exclusion whose validation oracle *did* reach a campaign | 1 |
| a low-edge F1 tau excluded instead of recorded and flagged | 5 |
| a union F1 number quoted with its price removed from the report | 1 |
| the pooled F1 mean moved under the prose's derivation | 6 |
| the excluded institution silently entered at recall 0 | 2 |
| the union's summed rate no longer the sum of its members | 7 |
| session B's `eval_seconds` rewritten to the mislabelled wall time | 3 |

**What this section found on its first run.** Two figures the README and the
run sheet had carried since 2026-11-16 were mislabelled: `t100_s0`'s per-cell
wall time read **2,568.5s (46.2 min)**, but 2,568.5s is the *unscaled* sum of
`eval_seconds` while 46.2 min is a *scaled* figure. And 1.08 itself was a
point estimate above the maximum of the range it summarised — the ratio is
measured at **1.058-1.074** — so the two cells are now published as
**calibrated estimates** of 45.3-46.0 and 43.5-44.1 min.
The minutes were right, the conclusion drawn from them is unchanged, and the
seconds were a different quantity wearing the same label. Both are corrected,
and both numbers are now pinned separately along with the minutes. A figure
becoming re-derivable is exactly when this kind of thing surfaces, which is
the argument for the section existing.

**Still not covered, stated rather than implied.** Nothing here reads
`phase4_isolated_outcomes.csv`: the per-campaign rows are committed and
nothing yet re-derives a figure from them, because no figure in the README or
the report is taken from them directly. The `--force` path of the backfill and
the notebook cells themselves remain untested by anything.

## 5e. `relative_floor_and_weighting` — the headline deviation, the floor correction, and the undecidable mark (added 2026-11-30, 117 checks)

The headline table is **relative** recall where the 4.2 proposal
pre-registered campaign recall. That deviation is defended on two claims
about numbers, neither checkable by reading code, because both are properties
of the committed 4.1 rows:

1. **the ceiling weighting the choice implies is bounded.** Delta-relative =
   delta-raw / ceiling_i, so a mean over institutions is a ceiling-weighted
   mean of delta-raw. The spread that bounds it is the **within-group** one,
   since the mean is over the eight institutions of one
   `(target, seed, operating_point, eval_split, test_subset)` group — at most
   **2.67x**, and it does not favour the hub.
2. **both decision floors were constants where the metric's resolution is
   not.** `n_campaigns` is constant within a (split, subset) slice and differs
   across them, 2 to 76, so the 0.0357 constant was two campaigns on the
   headline slice and 0.07 to 2.71 elsewhere — under one campaign in **4,648
   of 8,040** defined rows. **Corrected the same day**, and the correction is
   re-derived here too: `resolution_floor` returns exactly 2/56 and 0.04 on
   the headline slice, two campaigns at every one of the **35** denominators
   4.1's rows contain, and the direction per slice is **9 stricter, 1
   unchanged, 2 looser** with no slice pulling both ways. What it corrects is
   measured over the real rows: a uniform one-campaign move is now flagged in
   all **924 decidable** per-institution groups where the constant flagged
   **420 of 1,008**, and a uniform 2.5-campaign move is flagged in **0**
   where the constant flagged **168**.
3. **a floor that is a slice's whole range was labelled "below the floor".**
   `stress`/`fully_observed` holds two campaigns, so two campaigns is the
   largest difference it can express and every difference there is under the
   floor whatever any arm does — which reads as *no effect* rather than *no
   effect of the required size is expressible here*. Marked **undecidable**
   the same day, and re-derived here: **84** of the 1,008 per-institution
   groups and 84 union rows, all on that one slice, carrying no
   `below_resolution_floor` verdict; **924** decidable, which is the
   denominator every below-floor count uses, and `below_floor +
   at_or_above_floor` is checked to equal it rather than 1,008. The range
   itself is checked as a derived quantity, not 1.0: **13.29** at its widest
   on the relative metric, where a flat 1.0 would have marked **14**
   `val`/`fully_observed` groups undecidable whose floor is **9.1%** of what
   they can express.

**The second claim is here because the first version of it was false.** The
README said every row has `n_campaigns = 56`; the check written to pin that
sentence went red immediately. That is the strongest form this verification
takes — a check catching a live error in the prose it was written for, rather
than a bug reinstated afterwards to prove it bites.

The row set is the other thing this section is careful about. The `f1` point
is undefined in the two excluded institution-cells, so a target-1.0 mean that
includes it is over 46 rows rather than 48 and is no longer balanced across
institutions. Everything institution-level reads `total_10` alone and says so
in the check's own text.

A fourth error was caught live, in the correction's own checks: the per-slice
direction was first taken from each slice's **minimum** `n_campaigns`, and
`val`/`oracle_reachable` contains cells where the oracle reaches nothing, so
that minimum is 0 and `compare.NoResolution` refused it — the assertion firing
inside the suite that was written to pin it. The direction is now measured per
row over the **8,028** rows with a positive denominator, with a check that no
slice's rows pull both ways.

Verified by reinstating six bugs — the 56-everywhere claim, the mixed row
set, a spread pooled over seeds instead of taken within a group, the floor
reverted to a constant, which turns **11** checks red while the headline-slice
checks stay green because 2/56 is genuinely unchanged there, the undecidable
category removed so every row gets a verdict (**13** red, the headline again
green), and the expressible range flattened to 1.0 for both metrics (**5**
red, and 14 real relative groups wrongly marked undecidable) — and by a
deliberate crash at the top of the section, which was reported as a FAIL with
its full traceback while the manifest audit named all **90** checks lost with
it (this section's 60 and the 30 in the section after it).

## 5f. `session_d1` — stage 4.2's first six cells, and the runtime that did not transfer (added 2026-11-30, 53 checks)

Source for all of these: **`docs/reference/phase4_fedavg_d1*`**, the nine
artifacts of the six cells D1 evaluated, read against 4.1's committed files
where a figure is a comparison. Every one of them was reported by the session
log first; this section is what re-derives them from the files.

**No 4.2 - 4.1 difference is computed here, and none exists yet.** The
ceiling comparison is not a difference in a metric: it is the check that both
arms saw the same thing, which is a precondition for the differences
`compare-conditions` will compute in D2.

| Figure | Claimed | Source row |
|---|---|---|
| cells, targets, seeds, lookback | 6; 1.0 and 0.75; 0,1,2; 48 | `cells`, `targets`, `seeds`, `lookback_h` in `phase4_fedavg_d1.json` |
| institution-cells, and boosters retrained | 48, and **0.0 s of training** | `_institutions.csv`, row count and `train_seconds` |
| ceiling rows, and how many pair 1:1 with 4.1's | 576 and **576** | `_ceilings.csv` merged on (target, seed, institution, split, subset) |
| ceiling rows where anything moved | **0** across `oracle_recall`, `n_oracle_reachable`, `tier` | the merge above; `condition` is the only column that differs |
| grid-edge taus, and which cells | 2: `t100_s0`/0 and `t100_s2`/2 | `tau_at_grid_edge` in the JSON, cross-read against `_institutions.csv` |
| their edge, tau and `f1_best_value` | all **high**, **0.9999999**, **0.0** | the same rows — a zero validation ceiling, the exclusion *reason* |
| degenerate F1 curves at target 1.0, per seed | **1 / 1 / 2** of eight | `_institutions.csv`, `f1_degenerate` |
| 4.1's, for the same cells | **2 / 1 / 2** | `phase4_isolated_institutions.csv` |
| at target 0.75, both arms | 0 / 0 / 0 | both files |
| the one that cleared: `t100_s0` institution 3 | tau **0.1 → 0.6**, `f1_best_value` **0.0025 → 0.0451** | the two institutions files |
| the lowest selected tau over 48 institution-cells | **0.4**, and 0 cells below it | `_institutions.csv`, `tau_f1` |
| budget rows of raw campaign recall, and how many are over fewer than eight institutions | 108 and **0** | `_pooled.csv`, `n_institutions_in_mean` |
| budget rows of RELATIVE recall over seven | **12** | the same file |
| which cells and split those are | `t100_s0` and `t100_s2`, **val only** | the same rows |
| 4.1's identical rows | **12** | `phase4_isolated_pooled.csv` |

**The runtime, which is the other half of this section.** D1 is the first
session to record full-data per-cell **wall** clocks beside its own
`eval_seconds`, so it settles two cross-scale borrows from the 2026-11-16 dry
run at once — one failed, one held.

| Figure | Claimed | Source row |
|---|---|---|
| D1's six cells, summed eval and wall | **21,639.6 s** and **23,017.0 s = 6.394 h** | `_institutions.csv` `eval_seconds`; `cells[].seconds` in the JSON |
| 4.1's same six | 15,090.1 s = 4.192 h | `phase4_isolated_institutions.csv` |
| `fedavg / isolated` per cell | **1.302** to **1.528**, aggregate **1.434** | the two files, per (target, seed) |
| how far the sample's 1.09 understated it | **1.32x** | arithmetic on the above |
| wall / eval at full scale | **1.0626-1.0651**, aggregate **1.0636** | `cells[].seconds` over the summed `eval_seconds` |
| and whether it sits inside the sample's range | **True** — 1.058-1.074 | `phase4_chain_sample_wall_calibration.csv` |
| 4.1's eval sums for D2's six cells, and how much cheaper | **14,448.6 s**, **4.3%** | `phase4_isolated_institutions.csv`, targets 0.50 and 0.25 |
| D2's six cells, ratio-based | **5.559-6.521 h** of wall clock | the three measured quantities above |
| D2's six cells, direct cross-check | **6.296-6.474 h** | D1's own per-cell wall x6 |
| why the direct one is usable | fedavg's spread **±1.5%** against 4.1's **±7.2%** | both institutions files, rounded as the README quotes them |
| D2's margin on the 12 h limit | **≥4.98 h** | the high end plus 0.5 h of overhead |
| the fallback, as an indication only | **9.25 h** for six cells | D1's measured wall x the sample's ~1.45x |
| what bounds the assembly step | C3's three cells **7,989.1 s** of a ~2.25 h session | `phase4_isolated.json` |

The fallback row is checked as an *indication* and labelled as one in both
the README and the run sheet: it borrows the sample's own fast → fallback
multiplier, which is the same kind of cross-scale borrow that just failed, so
it is not a figure to plan against.

The last four rows of the first table are the correction this section exists for. *"Eight
institutions in every budget mean"* is true of `campaign_recall` on every
split, and false of `recall_relative_to_own_ceiling` on **val**, where two
institutions have a zero own-ceiling and the ratio is undefined rather than
zero. 4.1's pooled file carries the same twelve rows, so the shortfall is
inherited from the visibility assignment rather than introduced by score
averaging — which is also why it cannot bias a 4.2 - 4.1 difference: the two
arms' panel denominators agree row for row.

## 5g. `centralized_proposal` — stage 4.4's run, before it is run (added 2026-12-01, 52 checks)

Source: Phase 3's committed centralized record — `evaluate_baseline.csv`, its
budget table and its validation tau curve — plus 4.1's committed union rows
and the sample chain's timings. The comparator itself (0.696 / 0.780, the
0.8928571 ceiling, the model-seed spread) is re-derived in **§1** and is not
repeated; this section covers what the *proposal* adds.

| Figure | Claimed | Source row |
|---|---|---|
| the centralized F1 point's tau, and its cost | **0.99** at **10.53** /day | `evaluate_baseline.csv`, L=48 s0 test `all` |
| centralized at its own 10/day budget | **36 of 56**, 0.642857 raw, **0.72** of the ceiling, 7.58 /day | `evaluate_baseline_budgets.csv` |
| budget rows in the Phase 3 record carrying a `test_subset` | **0** | the same file's columns — why the measurement is re-run, not cited |
| the tau maximising validation F1, and that F1 | **0.99**, **0.5886** | `evaluate_baseline_tau_curve.csv` |
| validation F1 at the top of Phase 3's grid | **0.0741** at 0.9999 | the same curve |
| taus above the peak with higher validation F1 | **0** | the same curve — the wider grid cannot move the choice |
| Phase 3's grid, Phase 4's extra points | **16**, and **6** above 0.9999 | the curve against `evaluation.MODEL_TAU_GRID` |
| Phase 3 taus absent from Phase 4's grid | **0** — a superset | the same |
| the isolated union at `total_10`, test `all` | **0.30-0.50** of the ceiling | `phase4_isolated_union.csv` |
| the expected difference, and in floors | **+0.22 to +0.42**, **5.5-10.5x** | arithmetic on the two above |
| what each side spends at `total_10` | union **1.68-4.00** /day against centralized's 7.58 | both files — why "fragmentation is free" is a declared outcome |
| what the union's F1 point costs at target 1.0 | **1,321.47-2,119.16** /day against 10.53 | `phase4_isolated_union.csv` |
| the sample's centralized evaluation, and its isolated cells | **24.3 s** against **112.7-173.6 s**, 0.14-0.22 of a cell | `phase4_chain_sample.json` — DEVELOPMENT ONLY, quoted as an indication |
| rows the arm produces | **1,008** | the frozen grid |

**The train leg, added the same day the proposal was revised.** 4.4 turned
out to need a `train`: Phase 3's centralized booster was written inside the
stage 3.3 session and never kept, so the comparator is a **refit**. Both
halves of that are pinned, because the second is what makes the first
irrelevant.

| Figure | Claimed | Source row |
|---|---|---|
| where Phase 3 **wrote** the booster | `/kaggle/working/models/xgboost_centralized_L48_s0` | `train_baseline.csv`, L=48 s0 — written, not kept |
| rows in the L=48 training matrix | **9,111,385** | the same row — what the refit featurises again |
| build pipeline / build matrix / fit, **measured on full data** | **35.7 s** / **114.0 s** / **234.5 s** | `train_baseline.md`'s timing table |
| the whole train leg | **6.4 min** | the three above — the scope grew by a booster, the runtime by six minutes |
| the matrix's true peak memory | **15,907 MB** of a 30 GB session | the same table — the largest single step in F |
| boosters committed to this repository | **0** | `docs/reference/` — nothing consumed it, so nothing kept it |
| §5g runs `train` and `evaluate` in **one session** | the sentence, verbatim | `run_on_kaggle.md` — pinned as words |
| §5g's what-to-send-back list | the sentence, verbatim | the same — the **absence** of the models from it is the evidence |
| the GNN sections **do** ask for their output to be saved | the sentence, verbatim | the same — the contrast that makes §5g's silence meaningful |

The last three are prose checks on the **run sheet** rather than the README,
and the middle one is pinned for an unusual reason: what matters is what the
list does *not* contain, so the check holds the list's wording still, and
adding the models to it later cannot happen silently.

Ten of the 50 are **prose** checks, because a pre-registration is a form of
words before it is a number: what is cited and what is refit; that the
difference is taken from the **union** and never from the per-institution
mean; that the centralized side carries **no variation**; that
*"fragmentation is free"* is declared in advance rather than retrofitted;
that the proposal was **revised to a train plus an evaluate** and why; that
the provenance defect it found was **fixed**, and that this was the first of
the three caught before publication; that the reproduction gate is **two
campaigns** rather than a sub-campaign tolerance; and that the thread count
**cannot be pre-excluded** because nothing recorded it.

A check that can fail for an innocent reason is not a check — which is why
two of the three innocent reasons are ruled out from committed files, and the
third, having no record to rule it out with, moved the gate instead: 5e-3 sat
below one campaign of 1/56, so it could only ever have fired on the smallest
move the unexcluded mechanism produces.

## 5h. `twelve_cell_fedavg` — stage 4.2's report, and its runtime (added 2026-12-04, 46 checks)

Source: **`docs/reference/phase4_fedavg*`**, the nine artifacts session D2
filed, read against 4.1's committed files where a figure is a comparison.
**No 4.2 − 4.1 difference in a metric is computed here** — that is §5i's job.
This section is the soundness that has to hold before any difference may be
read.

| Figure | Claimed | Source row |
|---|---|---|
| cells, targets, seeds | **12**; 1.0, 0.75, 0.50, 0.25; 0,1,2 | `phase4_fedavg.json` |
| cells reloaded from D1 / evaluated by D2 | **6** and **6** | the same, `reloaded_from` against `seconds` |
| rows per file | institutions **96**, ceilings **1,152**, taus **672**, summary **8,064**, pooled **504**, union **1,008**, outcomes **119,132** | the seven CSVs |
| boosters retrained | **0.0 s** | `_institutions.csv` — session A's 96 are reused |
| lowest selected tau over 96 institution-cells, and cells below 0.4 | **0.4** and **0** | `_institutions.csv` — 4.1 chose 0.1 and 0.05 in two cells |
| grid-edge taus, and which cells | **2**: `t100_s0`/0 and `t100_s2`/2 | `tau_at_grid_edge` — both arrive by **reload**; D2's own six contributed none |
| undefined f1 points, and gaps in `f1_best_value` | the same two, and **0** | `_taus.csv` |
| ceiling rows pairing 1:1 with 4.1's, and how many moved | **1,152** and **0** | the merge on (target, seed, institution, split, subset) |
| D1's summary rows, how many pair into the twelve, and columns that changed | **4,032**, **4,032**, **none** | against `phase4_fedavg_d1_summary.csv` |
| degenerate curves at target 1.0, per seed | **1 / 1 / 2** against 4.1's **2 / 1 / 2** | both institutions files |
| degenerate curves at every other target | **0** | `_institutions.csv` |
| budget rows of raw recall not over eight institutions | **0** of 216 | `_pooled.csv` |
| budget rows of relative recall over seven, and where | **12**, `t100_s0` and `t100_s2`, **val only** | the same file |

The superset row is why D1's session-scoped files are **superseded rather
than merely older**: its 4,032 rows pair 1:1 into the twelve-cell report and
**no column differs anywhere** — cleaner than 4.1's equivalent check, which
found a 1-ULP `duration_h` drift on its reload path.

One thing recorded here that this section **cannot** re-derive: the
`phase4_isolated_{summary,union}.csv` that came back inside D2's archive were
**byte-identical** to the committed ones, so the comparison ran against
exactly the published 4.1 arm. That was checked at filing time and the
duplicate was then deleted rather than committed, so the measurement lives in
the Decision log and not in a check.

## 5i. `comparison` — the 4.2 − 4.1 difference, and the verdict (added 2026-12-04, 63 checks)

Source: **`docs/reference/phase4_compare.*`**. The first and only place a
difference between the arms exists. This section covers what the comparison
**is**; the verdict read off it is quoted only once these checks cover it.

| Figure | Claimed | Source row |
|---|---|---|
| arms present, and the centralized arm | `fedavg`, `isolated`; **absent** | `conditions_present`, `centralized_present` |
| contrasts skipped, and computed | **5** skipped; **`fedavg - isolated`** alone | `skipped`; the CSV's `contrast` |
| per-institution: grid, compared, dropped | **8,064**, **8,040**, **0** | `provenance` — pre-registered 2026-11-28 and met exactly |
| union: grid, compared, dropped | **1,008**, **1,008**, **0** | the same |
| denominator disagreement, both units, both columns | **0.0** | `denominator_disagreement` |
| ceiling cells per arm, and max disagreement | **1,152 / 1,152**, **0.0** | `checks.ceilings_agree_across_conditions` |
| columns agreement was checked on | `n_campaigns`, `oracle_recall` | the same — `n_campaigns` was added 2026-11-30 |
| comparison rows, and per unit and metric | **3,864**; **1,008** raw and **924** relative in each unit | the CSV |
| headline rows | **48** — 2 points x 2 units x 12 cells | `phase4_compare_headline.csv` |
| `floor_campaigns` | **2** | the JSON |
| UNDECIDABLE rows, raw and relative | **168** and **0**, on `stress/fully_observed` | `floor_decision_counts` |
| below_floor + at_or_above_floor, both metrics | equals **decidable**, not `rows` | the same |
| rows with no floor verdict, counted off the CSV | **168** | `below_resolution_floor` nulls |
| smallest and largest raw floor; largest relative floor | **0.0263**, **1.0**; **1.2083** | `resolution_floor_observed` |

**The 168 is a pre-registration met.** It was derived on 2026-11-30 — 84
per-institution groups and 84 union rows, all on the one slice holding two
campaigns, and 0 for the relative metric because that slice has no relative
rows — **before the comparison existed**. It came back exactly.

**Verified by reinstating seven bugs, in the DATA rather than in the code.**
These sections read committed artifacts, so editing the code proves nothing
about them: each case copies `docs/reference`, perturbs one thing, points
`REFERENCE` at the copy and runs the one section. Every one was caught, by
the check meant to catch it:

| Reinstated | Caught by |
|---|---|
| a ceiling moved between the arms | *ceiling rows where anything moved* |
| the reload changed one of D1's rows | *columns where D1's rows changed on the reload path* |
| a tau at the grid floor came back | *lowest selected tau* and *cells with a tau below 0.4* |
| the two excluded cells were paired anyway (8,064) | *per_institution: pairs compared* |
| an undecidable row was given a verdict | *rows with a floor verdict of neither kind* |
| the zero-ceiling slice produced relative rows | *comparison rows*, both *relative-recall difference rows*, and the verdict count |
| a denominator disagreed between the arms | the `n_campaigns` disagreement check, both units |

## 6. Nothing is skipped — closed 2026-11-28

This section used to list the ten Phase 4 figures in the README that no
committed file could reproduce. All ten were **session B's**, reported on
2026-11-15 from CSVs that were never committed. C3's report carries B's two
cells among its twelve, so on 2026-11-28 every one of them became derivable
from a committed file, and `uncommitted_session_b` now checks them instead of
listing them:

| Figure | Reported | Re-derived from the twelve-cell report |
|---|---:|---|
| union test oracle recall | 0.8928571 | 0.8928571428571429 ✓ |
| lone institution relative, seed 0 / 1 | 0.306 / 0.369 | 0.30552 / 0.36927 ✓ |
| union relative, seed 0 / 1 | 0.500 / 0.600 | 0.5 / 0.6 ✓ |
| union raw recall, seed 0 / 1 | 0.446 / 0.536 | 0.44643 / 0.53571 ✓ |
| `binding_fraction` at `per_inst_*` | 1.0 | 1.0, the only value in all twelve cells ✓ |
| `t100_s0` sum(`eval_seconds`) | 2,568.5s | 2,568.51s ✓ → × 1.08 = 2,774.0s = 46.2 min ✓ |
| `t100_s1` sum(`eval_seconds`) | 2,465.0s | 2,464.99s ✓ → × 1.08 = 2,662.2s = 44.4 min ✓ |

Two of them also fixed the label on themselves: see the correction at the end
of §5d. The operating point those recall figures were read at went unnamed in
B's hand-off and is now pinned — the **`f1`** point, test split, subset `all`
— and **seed 2** is still absent from them because B stopped before reaching
it; C1 evaluated that cell instead.

The two timings are the figures that settled **why** B stopped. Only the eval
sums are measured; B's true per-cell wall clock was never recorded. The
calibration factor comes from the 1% sample dry run of **2026-11-16**, the
one run that recorded both the isolated step's wall clock and the summed
per-institution `eval_seconds` for the same cell — four pairs, ratios
**1.0575-1.0740**, mean **1.0687**, committed as
`phase4_chain_sample_wall_calibration.csv` and checked here as an interval
rather than a point. The previously quoted 1.08 is above that maximum and the
previously quoted range of 1.05-1.11 is not reproducible from any artifact;
both are retired.

**The conclusion is stated across the range, because it survives all of it**:
two cells plus one in flight is **2.10 h at the unscaled sums** and **2.25 h
at the top of the calibration**, so the 12 h session limit is excluded at
every point in between and the low-edge F1 tau rule remains the only cause
that fits. Three checks pin exactly that.

Note the provenance trap the helper now documents: the committed
`phase4_chain_sample.json` is the **2026-11-15** run and carries the wall
times but not the `eval_seconds`, so pairing it with the later run's CSV gives
ratios of 1.7-2.8. A ratio is only a ratio within one run.

**The committed twelve-cell files are an exact superset of C1's and C2's.**
Established 2026-11-28 by merging on the natural key: every legacy row matched
1:1 across all seven file kinds, nothing unmatched either way, and the only
field that disagrees anywhere is `duration_h`, at 1 ULP in 880 outcome rows —
a campaign property no metric reads, moved by `pd.read_csv` on the reload path
rather than by any computation. So §5c's checks could be repointed at the
twelve-cell file. They are **not**, deliberately: C1's and C2's files are what
the sessions that evaluated those cells actually wrote, and that is the
property §5c tests the reload path against.

## 7. Figures that are definitions, not measurements

Stated here so they are not looked for in a CSV. Each is checked by a test
rather than by this script.

| Claim | Where it is pinned |
|---|---|
| `total_B = per_inst_B = B` for centralized | `test_total_and_per_institution_budgets_coincide_for_one_institution` — it follows from `budget_share(B, 1)` |
| boundary evidence cannot raise a ceiling | `test_evidence_moves_knowledge_not_rows_so_the_ceiling_cannot_move`, and empirically by the chain's ceiling check |
| the union of views holding an account = the whole window, for that account | `test_union_of_views_node_features_equal_whole_window_node_features` |
| substituting boundary accounts = substituting every account in a view | `test_substituting_boundary_accounts_equals_substituting_every_account` |
| score averaging's fast path is bit-identical to the naive one | `test_shared_featurisation_is_bit_identical_to_one_spec_at_a_time`, `test_the_fast_and_naive_averaged_scorers_agree_exactly` |
| the three model-seed policies give different numbers | `test_the_model_seed_policy_must_be_named_and_the_three_disagree` |
| 0.679 / 0.760 is the five-seed mean | `test_the_phase3_headline_is_the_five_seed_mean` |
| the degeneracy epsilon is **0.01**, with an inclusive boundary | `test_the_degeneracy_epsilon_is_fixed_and_its_boundary_is_inclusive` — fixed 2026-11-16, before any cell ran under the recording policy |
| `f1_best_value` is the value **at** the chosen tau | `test_f1_best_value_is_the_value_at_the_chosen_tau` |
| a cell with no F1 curve is out of both terms of the degenerate count | `test_degenerate_summary_excludes_cells_with_no_curve` |
| `2PR/(P+R)` of the validation `f1` row is the curve maximum | `test_the_backfill_identity_holds_for_the_f1_point_on_validation`, and empirically by `scripts/verify_f1_backfill.py` |
| a low-edge F1 tau is recorded, not a stop | `test_a_low_edge_f1_tau_is_recorded_under_the_2026_11_16_policy` |
| a high-edge F1 tau gets one of three reasons, ceiling first | `test_the_three_reasons_a_high_edge_f1_tau_can_happen` — and `test_a_high_edge_on_a_budget_point_keeps_the_original_reason` for the scope |
| the degenerate count is over all institutions, not the survivors | `test_a_degenerate_count_is_over_all_institutions_not_the_survivors`, end to end in `test_a_cell_excluded_for_degeneracy_is_still_counted_in_its_own_cell` |
| a reloaded cell's high-edge reason is re-derived at assembly | `test_a_reloaded_cells_high_edge_reason_is_re_derived_at_assembly` |
| a zero validation ceiling makes `f1_best_value` derivable as exactly 0.0 | `test_a_zero_validation_ceiling_backfills_f1_best_value_as_zero` |
