# Early Discovery of Emerging Fraud Campaigns from Fragmented Cross-Institution Evidence

**Jerin Saji** · URK23AI1099 · B.Tech Artificial Intelligence and Data Science
Karunya Institute of Technology and Sciences

> A readable account of the whole project for someone coming to it fresh.
> It is a **summary**, not the specification: [`README.md`](../README.md) at
> the repository root is the authoritative living document — every frozen
> definition, decision, verified number and API contract lives there, and
> where the two ever disagree, **the README is right**. Every figure here is
> re-derived from a committed artifact by the `project_document` section of
> the cross-check, which is what keeps that disagreement from happening
> silently.
>
> This file replaces the overview written on **2026-10-11** (commit
> `127cf90`), which predates every result. What is still true was carried
> forward; the roadmap it carried has been executed and is not restored.

---

## 1. What the project asks

Money-laundering campaigns are not single transactions. They are groups of
accounts moving value together, and the evidence for any one campaign is
split across the banks that hold those accounts. No bank sees the whole of
it.

Two questions follow, and this project answers both as measurements rather
than as claims:

1. **How early can a campaign be discovered**, when detection is scored at
   the level of the campaign rather than the transaction?
2. **How much is lost to the split**, and can federation — sharing models
   rather than data — recover it?

### Positioning against related work

| Work | What it does | What this project adds |
|---|---|---|
| Ceydeli et al. 2026 | federated cross-client subgraph pattern detection with embedding exchange | campaign-level evaluation and lead time, rather than pattern or transaction accuracy |
| Zheng et al. 2025, *Networked Markets, Fragmented Data* | federated GNN on bank-partitioned IBM AML | a **graded** visibility dose-response, not a single partitioning |
| FedGraph-VASP 2026 | federated graph learning for VASPs | a topology split: fragmentable campaigns against a hub control group |

**The contribution, stated plainly:** campaign-level evaluation, discovery
lead time as a first-class metric, and a graded visibility dose-response
measured at four targets — with a control group of campaigns that
*cannot* be fragmented and should therefore show no effect.

> **The control group was computed on 2026-12-10, and it withdrew the
> attribution of the headline.** The gap between one pooled model and eight
> pooled detectors is **larger** on hub campaigns — where one
> institution sees everything by construction — than on fragmentable
> ones: **+0.3792 against +0.2176** at the primary point, against a floor of
> 0.1000. So the cost measured in §7 is **not** attributable to
> visibility. What it is attributable to is training volume and
> per-institution threshold choice, which the design separates from
> visibility but not from each other. See §7's closing subsection.

---

## 2. Dataset

IBM *Transactions for Anti-Money Laundering* (HI-Small).

| | |
|---|---|
| Transactions | 5,078,345 |
| Banks | 30,470 |
| Labelled campaigns | 370 |
| Lookback horizons | L = 24 h and L = 48 h |

Campaigns are split chronologically into three evaluation sets. The
counts below are the denominators every score in this document is taken
over, and they differ per split — which is why no single constant is used
as a decision threshold anywhere in the project.

| Split | Campaigns | Oracle reaches | Ceiling (L = 48) |
|---|---:|---:|---:|
| validation | 26 | 20 | 0.769 |
| **test** | **56** | **50** | **0.893** |
| stress | 76 | 56 | 0.737 |

---

## 3. How detection is measured

Three decisions define the measurement, and all three were frozen before
any model was fitted.

**Campaign-level scoring.** A transaction-level AUC answers the wrong
question. Here the unit is the campaign: a detection counts only if a
cluster of alerted accounts matches a labelled campaign at **purity ≥ 0.5
and coverage ≥ 3 accounts**, on a connected component of at least three
accounts.

**Causal windows.** Every window scores only `[t − L, t)`. Nothing after
the decision point is visible to the model, so the lead time the system
reports is lead time it actually had.

**An oracle ceiling, never clamped.** The oracle is the same clustering
and matching rule applied to the true laundering edges. It is the most any
scorer could achieve under this pipeline:

- **0.821** at L = 24 — 17.9 % of campaigns structurally undetectable
- **0.893** at L = 48 — 10.7 % structurally undetectable

Every recall figure in this project is reported both raw and **relative to
the ceiling of its own arm**, because an arm that can see less has a lower
ceiling and must not be judged against someone else's.

**Alert budgets.** Recall at an unconstrained threshold is not a usable
number for a compliance team, so detection is also reported at fixed alert
volumes: **10, 50 and 100 false-alert clusters per day**. `total_10` —
ten a day across the whole federation — is the primary operating point,
designated in advance.

**The resolution floor.** Campaign recall moves in steps of
`1 / n_campaigns`, so the smallest difference it can express is one
campaign. The floor is **two campaigns**, rendered per row from that row's
own denominator (which runs 2 to 76 across the twelve
split × subset slices). A difference below its floor is not written up as
an effect. Where a slice's floor equals its whole range, rows are marked
**undecidable** and carry no verdict at all — "no effect of the required
size is expressible here" is a different statement from "no effect".

---

## 4. System architecture

```
                 IBM AML HI-Small  (5.08 M transactions)
                              │
                    ┌─────────▼─────────┐
                    │   pipeline.build  │  load → campaigns → splits
                    └─────────┬─────────┘  → causal windows (L = 24/48)
                              │
         ┌────────────────────┼────────────────────┐
         │                    │                    │
   ┌─────▼─────┐      ┌───────▼───────┐    ┌───────▼───────┐
   │ features  │      │  institutions │    │    oracle     │
   │    66     │      │  K = 8 views  │    │ true-edge     │
   │ per edge  │      │  visibility   │    │ clustering    │
   └─────┬─────┘      │  targets      │    └───────┬───────┘
         │            └───────┬───────┘            │
   ┌─────▼─────┐              │                    │
   │  scorer   │◄─── mask ────┘                    │
   │ XGBoost   │                                   │
   │ or GNN    │                                   │
   └─────┬─────┘                                   │
         │ per-edge score                          │
   ┌─────▼─────┐                                   │
   │ threshold │  tau chosen on VALIDATION only    │
   └─────┬─────┘  (F1 rule, or the alert budget)   │
         │                                         │
   ┌─────▼─────┐                                   │
   │ connected │  components, ≥ 3 accounts         │
   │components │                                   │
   └─────┬─────┘                                   │
         │                                         │
   ┌─────▼─────────────────────────────────────────▼───┐
   │  campaign match: purity ≥ 0.5 AND coverage ≥ 3    │
   │  → recall, precision, lead time, false alarms/day │
   │  → recall relative to THAT arm's own ceiling      │
   └───────────────────────────────────────────────────┘
```

**The mask is applied before the scorer**, not after. An institution
scores and clusters only inside its own view, against its own ceiling.
Visibility restricts what can be scored; it never changes what is true.

### Repository layout

```
backend/
  src/fraudcamp/
    pipeline.py            build the whole chain from one config
    load_data.py           IBM AML ingestion
    campaigns.py           campaign labels and membership
    splits.py              chronological train / val / test / stress
    windows.py             causal window construction
    features.py            54 edge + 6 node features -> a 66-column matrix
    visibility.py          what an institution can see
    institutions.py        the K = 8 assignment
    models/
      xgb_baseline.py      the gradient-boosted scorer
      gnn.py               the GINEConv graph scorer
    evaluation/
      evaluate.py          windows → scores → clusters → campaigns
      clusters.py          connected components
      scorers.py           scorer protocol, masked and oracle scorers
    federation/
      isolated.py          4.1  each institution alone
      fedavg.py            4.2  score averaging over K boosters
      evidence.py          4.3  boundary-account evidence (not run)
      centralized.py       4.4  the K = 1 case
      views.py             assignment → per-institution masks
      compare.py           the paired contrasts
  scripts/kaggle/          one runnable file per notebook cell
  tests/                   560 unit tests (25 skipped off Kaggle: they need the full data)
docs/reference/            every committed result artifact
frontend/                  FastAPI + Vite demonstration dashboard
```

### The demonstration dashboard

A FastAPI backend and a Vite front end that load the committed artifacts
and show, side by side, what one institution sees and what the federation
sees for the same detection window — including the campaigns that are
missed by one mode and found by the other. It reads committed results; it
does not recompute them.

---

## 5. Models

### XGBoost baseline — the production-shaped scorer

| Parameter | Value |
|---|---|
| Trees | 300 |
| Max depth | 6 |
| Learning rate | 0.1 |
| Subsample / colsample | 0.8 / 0.8 |
| Tree method | `hist`, 256 bins |
| Features | **66 at both lookbacks** (54 edge + 6 node × 2 endpoints); the 58-column variant is the `no_format` **ablation**, 8 payment-format columns dropped |
| Class weighting | balanced, per fit |

Chosen because it is what an AML team would actually deploy: fast to fit,
fast to score 5 M rows, and interpretable at the feature level.

### GINEConv graph neural network — the structural scorer

| Parameter | Value |
|---|---|
| Layers | 3 × GINEConv |
| Hidden width | 64 |
| Normalisation | LayerNorm |
| Edges | bidirectional, with a direction flag |
| Readout | MLP over the edge representation |
| Loss | balanced mean |
| Optimiser | Adam, lr 1e-3, early stopping patience 10 |

Chosen because campaigns *are* graph structure, so a model that reads the
graph should in principle beat one that reads engineered edge features.

### What happened — Phase 3

> **Confirmed against `docs/reference/` on 2026-12-07**, and three figures
> were corrected in the process: the L = 48 GNN deficit is **0.043** and not
> 0.044, the median lead time spans **67–68 h** across the two horizons
> rather than sitting at 67, and the feature count is **66 at both
> lookbacks** — the 58-column matrix is the `no_format` ablation, not
> L = 24. Every figure in this document, Phase 3 and Phase 4 alike, is
> re-derived by the `project_document` section of
> `backend/scripts/verify_phase4_crosscheck.py`.

The graph model did **not** win. At L = 24 the GNN is ahead by **0.007**
(0.6607 against 0.6536) — but at **20.3 false-alert clusters a day
against the baseline's 3.8**, and well inside its own seed spread (sd 0.046
against 0.009). At L = 48 it is behind by **0.043** (0.6357 against 0.6786)
*and* three times more expensive. At a matched budget of ten alert clusters a
day the gap is unambiguous at both horizons: **0.654 against 0.525** at
L = 24, **0.479 against 0.475** at L = 48. Recall at an unconstrained
threshold is the number §3 says not to read, and this is why.

The reason is not ranking — it is grouping. The GNN's scores are
correlated across neighbouring edges, which is exactly what a graph model
is for. But correlated errors turn scattered false positives into
*connected* false positives, and connected false positives survive the
clustering step and become false alert clusters. Scattered ones do not.

That is the project's first real finding: **at the campaign level, the
property that makes a graph model attractive is the property that costs
it.** It is recorded as a finding about *this* extraction rule, not as a
defect in the GNN: the shortfall was located at cluster extraction rather
than at edge ranking, and neither model nor rule was retuned afterwards.

The gradient-boosted baseline recovers **76–80 % of what is reachable**
(0.796 at L = 24, 0.760 at L = 48) at **3.8–10.5 dead-end alert clusters
a day**, with a median lead time of **67–68 hours** (67.2 h and 68.2 h,
each the five-seed mean of that row's own median).

---

## 6. Phase 4 — fragmentation

### Design

Accounts are divided over **K = 8 institutions**. Banks are walked into
institutions largest-volume-first, into the least loaded, ties to the lowest
index — so each institution carries **12.50 %** of pre-cutoff volume,
equal to within **one endpoint-slot in 106,602**, and **institution 0
deterministically holds the dataset's single largest bank**. It held the most
training positives in **12 of 12** cells, **44.2 %** above the
cross-institution mean, on **2.0 %** more rows.

Equal volume is not equal shape: on the sample, bank 70 alone is **4.20 %**
of all pre-cutoff volume, **3.4×** the next largest, so institution 0 is
one hub bank plus 462 small ones while institutions 1–7 are many small
ones.

That is why **no standard error is ever taken across the eight
institutions**: they are a construction, not a sample of banks. Every
pooled mean carries its median, range, and the institutions that produced
the extremes.

**Not every campaign can be fragmented, and that is the point.** The hub
patterns — `FAN-IN`, `FAN-OUT`, `GATHER-SCATTER` — have one central
account, so the institution holding it necessarily sees the whole campaign:
they are a **control group**, not a treatment group. Everything else is
`fragmentable`, and a fragmentable campaign the search cannot push below 90 %
visibility is relabelled `unfragmentable` and joins the control. On the test
split that is **36 fragmentable, 19 hub and 1 unfragmentable** of the 56.

If the control group showed the same dose-response as the fragmentable one,
the effect would not be about visibility at all — which is why the split
is the part of the design most worth not skipping, and why its absence from
the measured contrasts is stated above rather than left to be noticed.

A seeded local search produces assignments at four **visibility targets** —
the fraction of a campaign's edges a single institution can see:
**1.00, 0.75, 0.50, 0.25** — at three assignment seeds each. Twelve cells,
L = 48, model seed 0 throughout, so no contrast carries a model-seed
difference inside it.

### The four conditions

| Stage | Condition | What is shared |
|---|---|---|
| 4.1 | **isolated** | nothing — each institution alone |
| 4.2 | **fedavg** | models travel, data does not: all 8 boosters score every edge in a view, averaged before thresholding |
| 4.3 | **+evidence** | boundary-account evidence *(not run — sequenced last, droppable)* |
| 4.4 | **centralized** | everything — the K = 1 case, one booster on the whole graph |

A **union** reading is also reported: a regulator or FIU receiving all
eight alert streams, deduplicated. No bank can compute it; it is a
supervisory number, not a bank's number.

### A result that can be proved, not only measured

> **Theorem.** Any connected component of three or more accounts contains
> an account of degree ≥ 2 whose own institution sees both of its campaign
> edges.
>
> **Consequence.** No campaign that the centralized oracle reaches is hidden
> from **every** institution at once. Splitting accounts between banks
> cannot make a group invisible to all of them — so the union of the
> eight institutions' oracles reaches **at least** what the centralized
> oracle reaches.

**Equality is a stronger claim than the theorem, and it is empirical.** On
`val` and `test` the two are equal exactly: the union ceiling is
**0.8928571 (50 of 56)** on test, identical to the centralized ceiling, with
**0 of 96** comparisons differing at full scale — three seeds, four
subsets, on the ceiling and on the subset membership alike.

That is what makes the headline contrast interpretable. Both sides of
`centralized − union` divide by the same number, so the difference is a
**pure detection difference** — no structural headroom in it, only
scoring headroom.

**On the stress split equality fails, in the direction the theorem permits.**
The union's oracle reaches **57 of 76** and the centralized oracle **56**:
the union reaches *more*, not less, so nothing is hidden and the theorem is
untouched. The mechanism is the matching rule. The oracle's clusters are
connected components of **laundering transactions only**, and a match needs
purity ≥ 0.5 **and** ≥ 3 of the campaign's accounts — so a
component too impure to match in the whole graph can **split** into one that
matches inside a restricted view. It is the oracle's own version of *a model
can detect a campaign the oracle declines*.

Three of twelve stress slices disagree and the other nine agree to the digit.
`stress`/`oracle_reachable` carries the same campaign as a **membership**
difference — 57 against 56 campaigns at a ceiling of 1.0 on both sides
— because that subset *is* the arm's own reach set. The counts force the
direction but cannot say whether the two reach sets are nested: nothing
records oracle reach per campaign, and that is not claimed.

**What it costs the reading: 0.0054 at `total_10` and 0.0080 at `f1`**, which
is the denominator's share of those slices' difference, re-derived over one
ceiling. Both are below that slice's own floor of 0.0357, so the stress
numbers do not rest on it — but they are of the same order, so those
rows carry `pure_detection_difference = False` rather than being quietly
reported. The equality is required on `val` and `test` only, in code, and a
disagreement there stops the comparison at exit 5.

---

## 7. Results

All figures: **test split, subset `all`, recall relative to each arm's own
ceiling**, twelve cells (4 targets × 3 seeds).

### The ladder

| Arm | `total_10` | `f1` | alerts/day at `f1` |
|---|---:|---:|---|
| **One institution, alone** | **0.172** | 0.322 | — |
| **The eight, separately (union)** | **0.412** | 0.630 | 39 – 2,119 |
| The eight, score-averaged (union) | 0.370 | 0.675 | 29 – 335 |
| **Centralized (pooled ledger)** | **0.720** | 0.780 | 10.5 |

At ten false-alert clusters a day, a single bank recovers about **17 %** of
what it could reach. Eight banks' streams pooled by a regulator reach
**41 %**. One pooled ledger reaches **72 %**.

### 4.1 — isolated: what fragmentation costs

Every pathology in the whole stage sits at visibility target 1.0 and
nowhere else:

| Target | Degenerate F1 curves | Undefined F1 points |
|---|---|---|
| 1.00 | 2 / 1 / 2 of 8 | **2** |
| 0.75 | 0 | 0 |
| 0.50 | 0 | 0 |
| 0.25 | 0 | 0 |

The mechanism: pushing the assignment toward full campaign visibility
*concentrates* each campaign in one institution and starves the other
seven. Their validation F1 curves go flat, the threshold rule has nothing
to choose on, and it slides to the floor of the grid. The union inherits
the flood — at `t100_s2`, institution 1 alone raises 1,956 of the 2,119
summed false alarms a day.

**Worth stating plainly: the hardest condition for an isolated institution
is not the one where it sees least, it is the one where its neighbours see
everything.**

Two institutions were excluded from the F1 mean because their validation
oracle reaches no campaign at all, so no threshold is selectable. One of
them is institution 0 — the hub, with the most training positives in every
cell. The exclusion is not a data-poverty story. It raises the isolated
arm's F1 mean by 12.5 % relative, and that direction is reported rather
than left implicit.

### 4.2 — score averaging: no effect at the primary point

Paired per `(target, seed, institution)`, 8,040 pairs, 0 dropped,
denominators agreeing to 0.0.

| Unit, point | mean Δ | sign | cells clearing the floor |
|---|---:|---|---|
| per-institution, `total_10` | −0.015 | 4 + / 8 − | **0 of 12** |
| per-institution, `f1` | +0.040 | 10 + / 2 − | 0 of 12 |
| union, `total_10` | −0.042 | 3 + / 7 − / 2 = 0 | 6 (four negative) |
| union, `f1` | +0.045 | 9 + / 2 − / 1 = 0 | 8 (six positive) |

**Score averaging does not clear the resolution floor at `total_10` in any
of the twelve cells.** This was pre-registered on 2026-11-14 as an expected
outcome, with its reason: the union's ceiling already equals the
centralized ceiling, so there was never structural headroom here.

One real change: averaging eliminated the floor thresholds. Across all 96
institution-cells **no selected tau falls below 0.4**, against three
near-floor selections in 4.1, and the union's F1-point cost drops from
1,321–2,119 alerts a day to 29–335.

A mechanism was proposed for the gap between the F1 point and `total_10` —
that averaging bought threshold stability rather than detection — tested
against the full comparison, and **discarded** because the rows did not
support it. The pieces a future explanation must account for are on the
record: the budget gradient, the universal tau compression, the union's
negative at the tightest budget, and one reversing slice
(`test`/`no_shared_accounts`).

### 4.4 — centralized: the level everything is measured against

The booster was **refit**, because Phase 3's was written inside its session
and never saved. Seven independent records in the repository establish
that, and the report says so in its first paragraph and in every row.

The refit reproduces Phase 3 **exactly**:

| | measured | Phase 3 | Δ |
|---|---|---|---|
| campaign recall | 0.6964285714 | 0.6964285714 | **0.0000000** |
| ceiling | 0.8928571 | 0.8928571 | 0 |
| selected tau | 0.99 | 0.99 | — |

Confirmed twice, on two runs with different wall clocks (231.9 s and
351.4 s) and identical numbers — so the refit is deterministic, measured
rather than assumed. xgboost 3.4.1 on both sides.

### The headline: what fragmentation costs

`centralized − union`, `total_10`, test/`all`, relative to ceiling.

| Contrast | mean Δ | cells positive | range | above floor |
|---|---:|---|---|---|
| **centralized − isolated** | **+0.308** | **12 of 12** | 0.22 – 0.42 | all |
| **centralized − fedavg** | **+0.350** | **12 of 12** | 0.26 – 0.44 | all |

The pre-registered expectation, written before the measurement, was
**+0.22 to +0.42**. The observed range is exactly 0.22 to 0.42.

**The pooled panel recovers about 31 points of relative recall less than
one pooled model — roughly 15 campaigns of 50 — at a matched alert
budget, in every cell. It is NOT established that fragmentation is the
reason**, and the next subsection is why.

**Federation does not close it.** The gap to the score-averaged federation
is slightly *wider* than the gap to no federation at all. At the F1 point
both gaps narrow (+0.15 and +0.105) and averaging closes more of it — the
same F1-versus-budget asymmetry 4.2 found and could not explain. It recurs
here, and it still has no mechanism.

### The control group withdraws the attribution

Stage 4.5, pre-registered and computed on 2026-12-10 from committed
artifacts. Hub campaigns — `FAN-IN`, `FAN-OUT`, `GATHER-SCATTER` —
have one central account that every edge touches, and the frozen visibility
rule is *sender's institution **or** receiver's*, so the institution holding
the hub sees **100 %** of that campaign at every visibility target while
training on an eighth of the data. Visibility is held at zero deficit by
construction; training volume is not. The difference of the two groups' gaps
therefore isolates what is specific to visibility.

| test split, raw recall | centralized | pooled panel | gap | floor |
|---|---:|---:|---:|---:|
| `total_10`, fragmentable (36 campaigns) | 0.5000 | 0.2824 | **+0.2176** | 0.0556 |
| `total_10`, control (20) | 0.9000 | 0.5208 | **+0.3792** | 0.1000 |
| **difference of differences** | | | **−0.1616** | 0.1000 |

**The gap is larger where visibility is complete.** That is pre-registered
outcome **(D) REVERSED**, it reproduces at `per_inst_10`, it falls inside the
floor only at `f1`, and the ceiling-normalised metric agrees on every slice.
**(A) — the cost is visibility-specific — is not met at any point,
on any split, in either metric.**

**What survives is the half that does not need the attribution.** On the
control group the panel still falls from **0.9000 to 0.5208** at `total_10`
and **0.9500 to 0.7625** at `f1`, 12 of 12 cells, above the floor, on both
test and stress. With visibility at zero deficit that leaves **training
volume** — 9,111,385 rows and 7,070 positives against 1,003–2,526
positives per institution — and **each institution choosing its own
threshold on its own validation curve**. The design separates both from
visibility; it does not separate them from each other.

So the project's claim is **not** that fragmentation costs 31 points. It is
that **eight separate detectors recover far less than one pooled model, at
every operating point and in every cell, and that the reason is not that
they see less.**

---

## 8. What the project claims, and what it does not

**Claims**

- Campaign-level evaluation with a ceiling and an alert budget changes
  which method looks better than transaction-level AUC does.
- The graph model loses for a nameable reason: correlated scores produce
  connected false positives, and those survive clustering.
- Fragmentation does not hide campaigns — the theorem gives the union
  **at least** what centralized reaches, and on `val` and `test` the two are
  measured **equal**, at all four targets and three seeds. What it costs is
  **scoring**, not structure. On `stress` the union reaches **more**
  (57 of 76 against 56), which is the direction the theorem permits and the
  reason equality is stated as a measurement rather than as a consequence.
- At a matched alert budget, eight separate detectors recover about 0.31 of
  relative recall less than one pooled model, and score averaging does not
  recover any of it.

**Does not claim**

- That any number here is what a real bank would achieve. K = 8 is a
  construction, not a sample; the *level* of a per-institution mean is not
  interpretable on its own, only paired differences against the same panel
  are.
- That the union is achievable by a bank. It is a supervisory number — a
  regulator receiving all K streams — and no bank can compute it.
- That score averaging is useless in general. It did not clear the floor
  **in this setting**, where the ceiling was already shared.
- Any mechanism for the F1-versus-budget asymmetry. One was proposed,
  tested, and dropped.
- **That the 0.31 is the cost of fragmentation.** Its own control group
  withdrew that attribution on 2026-12-10: the gap is **larger** where
  visibility is complete. Training volume and per-institution threshold
  choice are the live explanations, and this design cannot separate them
  from each other.

---

## 9. How the results are kept honest

This is the part the project spent the most effort on.

| Practice | What it prevents |
|---|---|
| **Pre-registration** — every outcome, including "it doesn't work" and "it's mis-specified", declared with a date before the run | choosing the framing after seeing the number |
| **Resolution floors per row** | reading a sub-campaign difference as an effect |
| **Undecidable marking** | reading "no effect expressible here" as "no effect" |
| **Named denominators** | a count that looks clean because nobody asked what it was out of |
| **Compute-path hash pinning** (17 files, sha256) | two arms produced by different versions of the scoring code |
| **Behaviour-based clone checks** | a session running older code than the result claims |
| **Hard stops in the pre-flight** | discovering in hour five what could be known in minute one |
| **A check-name manifest** | coverage falling while the pass count rises |
| **A cross-check suite** (815 checks, 64 of them this document's) that re-derives every published figure from a committed file | a figure asserted on trust |
| **Bug reinstatement** — every new check verified by putting the defect back and confirming it goes red | a check that passes because it tests nothing |

A recurring defect class was identified and logged by name: **an intention
written as a fact** — prose asserting a behaviour that was never
implemented. Found **four times**, the last of them in stage 4.4, where a
pre-registered mis-specification stop lived in the prose while the code
wrote a report field and carried on. The countermeasure is the distinction
itself: a sentence is pinned by `checker.text`, but only a value check or a
test pins the behaviour.

A second class was named beside it: **two checks passing on the same rows
that hold the defect, each looking just past it.** Stage 4.4's first run
collapsed twelve cells onto four, and an invariance check passed because it
counts distinct *values* and not labels, a row count passed because the
count was never wrong, and a budget identity printed a clean *"0 of 432
differing"* when 432 was itself the cross product of the collapsed key. The
countermeasure is that a count states its denominator **before** it is
taken.

### Reproduction

Every result was produced in a Kaggle commit-mode session that clones this
repository at a named SHA. The run sheet carries each session verbatim.

| Session | Notebook | Produces |
|---|---|---|
| A | `4-1-a-train-isolated` | 96 isolated boosters |
| B, C1, C2, C3 | the stage 4.1 cells and their assembly | the twelve isolated cells + report |
| D1 | `4-2-d1-fedavg-t100-t075` | six fedavg cells |
| D2 | `4-2-d2-fedavg-t050-t025` | the other six, the twelve-cell report, and the 4.2 − 4.1 comparison |
| F | `4-4-f-centralized` | the centralized arm, refit, and the full comparison |

Session F is the one that ran **twice**: the first attempt stopped at exit 4
on a cell label, which is also why the refit's determinism could be measured
rather than assumed.

---

## 10. Known weaknesses and open questions

Stated plainly, because a project that lists its own weaknesses is easier to
trust than one that does not. Carried forward from the October overview and
brought up to date.

| Weakness | Status |
|---|---|
| **Training volume is confounded with visibility in the headline contrast** — centralized trains on 9,111,385 rows, each institution on its own view | stage 4.5 established the confound is **live**: its control group withdrew the attribution rather than confirming it. Separating training volume from threshold choice needs a run this project has not done |
| Institution assignment is volume-balanced but otherwise unrealistic — no geography, no correspondent-banking structure, no real bank behaviour | inherent to the design, and named rather than hidden: `K = 8` is a construction, not a sample |
| The visibility search is a heuristic, not an optimiser | why every analysis is per achieved target, and why targets are reported rather than assumed met |
| Only one dataset | `HI-Medium` replication is optional and unstarted |
| `L = 72` was dropped | 5 training windows, ~18.6 GB full-batch memory, and a 3-day window on a 10-day dataset |
| Stage 4.3 (boundary-account evidence) is implemented and never run | sequenced last and droppable; the two arms it would add are listed as skipped in every comparison rather than silently absent |
| No mechanism for the F1-versus-budget asymmetry | one was proposed, tested against the full comparison, and dropped |
| The union is not a bank's number | a supervisory reading, stated as such wherever it appears |
| The frontend has never had a visual inspection pass | needs a browser pass |

---

## 11. Glossary

| Term | Meaning |
|---|---|
| **Campaign** | One laundering attempt from the dataset's ground truth: a set of transactions belonging to the same scheme. |
| **Visibility** | The largest share of a campaign's transactions any single institution can see. The study's independent variable. |
| **Lead time** | How far ahead of a campaign's completion it was discovered — in hours, as a share of its duration, and as the share of its transactions seen. |
| **Hub pattern** | A campaign built around one central account (fan-in, fan-out, gather-scatter). Always fully visible to one bank, so it acts as a control. |
| **Fragmentable** | A campaign whose accounts can be spread so that no single institution sees most of it. |
| **Unfragmentable** | Fragmentable in shape but never pushed below 90 % visibility in practice — usually too small. Joins the control group. |
| **eval_ok** | A campaign large enough to evaluate: at least 3 transactions and 3 accounts. |
| **Detection time (t)** | A 6-hourly moment at which a model is asked whether a campaign is forming. |
| **Lookback (L)** | How far back from `t` a model may look: 24 or 48 hours. |
| **τ (tau)** | The score threshold above which an edge enters the clustering. Chosen on validation only. |
| **Other-split hit** | A cluster that correctly found a real campaign from a different split than the one being scored. Neither success nor false alarm. |
| **Ambiguous cluster** | A cluster made mostly of accounts doing laundering that belongs to no campaign. Neither success nor false alarm. |
| **Oracle ceiling** | The most any scorer could achieve under this pipeline: the same clustering and matching rule applied to the true laundering edges. |
| **FedAvg** | Federated averaging. Here it is **score** averaging: the eight boosters each score every edge of a view and the scores are averaged before thresholding. Nothing is retrained. |
| **Union** | A regulator or FIU receiving all eight alert streams, deduplicated. No bank can compute it. |
| **Resolution floor** | Two campaigns, rendered in each row's own units. A difference below it is not written up as an effect. |

---

## 12. Status

| Stage | State |
|---|---|
| Phase 3 — centralized baselines, XGBoost and GNN | complete |
| Phase 4.1 — isolated | complete, 12 cells |
| Phase 4.2 — score-averaged federation | complete, 12 cells |
| Phase 4.4 — centralized inside the Phase 4 grid | complete |
| Phase 4.3 — boundary-account evidence | not run; sequenced last and droppable |
| Documents — paper §VI-K, report §4.4, deck status slide | regeneration pending against the final numbers |

---

## Provenance of the figures in this document

Every number in this document is re-derived from a committed artifact by the
**`project_document`** section of
[`backend/scripts/verify_phase4_crosscheck.py`](../backend/scripts/verify_phase4_crosscheck.py),
which runs with the rest of the suite and fails on any figure that no longer
follows from its file. The sources are `docs/reference/evaluate_baseline.csv`
and `evaluate_gnn.csv` for Phase 3, `phase4_isolated_*`, `phase4_fedavg_*`,
`phase4_centralized_*` and `phase4_compare*` for Phase 4,
`train_baseline.csv` for the training geometry, and the read-only
`01_data_verification.ipynb` for the dataset counts.

**Where this document sits.** It is a standalone project document, not a
replacement for the repository's own `README.md`. That file is the working
record — the frozen research definitions, the decision log, the
changelog and the run sheets — and the project's rule is that every
change updates it in the same step. This document is written for a reader who
wants the result and the reasoning, and it quotes the same figures from the
same files rather than restating them from memory: the cross-check is what
keeps the two from drifting.

**The stress-split ceiling exception, open when this document was first
drafted, is closed**: the condition it fired is narrowed to `val` and `test`
with its reason and its measurement, in code and in §6.
