# Early Discovery of Emerging Fraud Campaigns from Fragmented Cross-Institution Evidence

**Repository:** https://github.com/jerinsaji299-coder/Fraud-campaign-detection

> **Looking for the project rather than the working record?**
> [`docs/project_overview.md`](docs/project_overview.md) is the standalone
> project document: what the project asks, how detection is measured, the
> four conditions, the results, the theorem, and what is and is not claimed.
> Every figure in it is re-derived by the cross-check's `project_document`
> section. **This file stays the authoritative working record** — frozen
> definitions, decision log, changelog, run sheets — and the two are kept
> from drifting by that section rather than by care.

A final-year B.Tech (AI & Data Science) major project (journal paper also
planned) studying how the benefit of cross-bank collaboration for early
money-laundering-campaign discovery changes as each bank's visibility of a
campaign shrinks, and whether that depends on the campaign's topology. The
repository has two parts: a Python research pipeline that is the single
source of truth for every number, and a React frontend that presents the
dataset, campaigns, visibility, and (later) experiment results — the
frontend never invents or computes research results itself.

```bash
git clone https://github.com/jerinsaji299-coder/Fraud-campaign-detection.git
```

## Table of contents

1. [Research question, hypothesis, and contribution](#research-question-hypothesis-and-contribution)
2. [Project status](#project-status)
3. [Dataset](#dataset)
4. [Frozen research definitions](#frozen-research-definitions)
5. [Decision log](#decision-log)
6. [Verified numbers](#verified-numbers)
7. [Repository structure](#repository-structure)
8. [Setup](#setup)
9. [How to run](#how-to-run)
10. [Backend: modules](#backend-modules)
11. [Artifacts](#artifacts)
12. [API reference](#api-reference)
13. [Frontend](#frontend)
14. [Results schema](#results-schema)
15. [Testing](#testing)
16. [Known limitations and open questions](#known-limitations-and-open-questions)
17. [Future phases](#future-phases)
18. [Phase 3 definitions](#phase-3-definitions-centralized-baselines)
    - [Oracle ceiling](#oracle-ceiling)
    - [Stage 3.3: the XGBoost baseline](#stage-33-the-xgboost-baseline)
    - [Stage 3.4: the centralized GNN](#stage-34-the-centralized-gnn)
    - [3.4.1 design](#341-design--approved-2026-11-10-with-four-additions)
    - [3.4.4 the full run](#344-the-full-run--done)
    - [3.4.5 the gate report: why the GNN loses](#345-the-gate-report--why-the-gnn-loses-at-extraction-not-at-ranking)
    - [Comparing two configurations: the paired method](#comparing-two-configurations-the-paired-method)
    - [Recall against the ceiling](#recall-against-the-ceiling)
19. [Phase 4 definitions](#phase-4-definitions-the-federated-conditions)
    - [Frozen scope](#phase-4-frozen-scope)
    - [The four conditions](#the-four-conditions)
    - [Stage 4.0: institution-split data](#stage-40-institution-split-data--done)
    - [Stage 4.1: the isolated condition](#stage-41-the-isolated-condition--approved-and-implemented-2026-11-14)
    - [Stage 4.2: the FedAvg analogue — score averaging](#stage-42-the-fedavg-analogue-for-a-tree-ensemble--implemented-2026-11-15)
        - [Its full-data run: proposed, and RUN](#stage-42s-full-data-run--proposed-2026-11-28-run-2026-12-04)
            - [The result: it does not clear the floor, and we have no mechanism](#9-the-result--run-2026-12-04)
    - [Stage 4.3: boundary-account evidence](#stage-43-boundary-account-evidence--implemented-2026-11-15)
        - [Result: evidence cannot raise a ceiling](#result-boundary-account-evidence-cannot-raise-an-institutions-ceiling)
    - [Stage 4.4: centralized in the Phase 4 grid](#stage-44-the-centralized-arm-inside-the-phase-4-cell-grid--implemented-2026-11-15)
    - [The Phase 4 dry run on the 1% sample](#the-phase-4-dry-run-on-the-1-sample--done-2026-11-15)
    - [The live detection panel](#the-live-detection-panel--implemented-2026-11-15)
        - [The two centralized numbers, and why both are right](#the-two-centralized-numbers-and-why-both-are-right)
        - [O1: which model seeds centralized uses — decided](#o1-which-model-seeds-the-centralized-arm-uses)
        - [Grid-edge policy](#12-grid-edge-policy-and-the-extension-of-model_tau_grid)
        - [What was built](#what-was-built)
        - [Measured on the 1% sample — development only](#measured-on-the-1-sample--development-only-not-for-quotation)
        - [Session A: the 96 boosters](#the-full-data-run-session-a-the-96-boosters--done-2026-11-15)
        - [Session B: the ceiling holds, the recall does not](#the-full-data-run-session-b-the-ceiling-holds-the-recall-does-not--done-2026-11-15)
        - [Session C2: the degenerate regime is target 1.0 only](#the-full-data-run-session-c2-the-degenerate-regime-is-target-10-only-and-the-unions-f1-point-is-not-comparable-across-targets--done-2026-11-18)
        - [Session C3: the twelve-cell report](#the-twelve-cell-report-session-c3--done-2026-11-28)
        - [All five sessions: the plan and what each returned](#the-full-data-run-sessions-a-to-c3-the-plan-and-what-each-returned)
        - [What the 96 boosters say](#what-the-96-boosters-say-before-any-detection-is-run)
        - [The institutions are not exchangeable](#the-institutions-are-not-exchangeable-institution-0-holds-the-hub-bank)
20. [Version history](#version-history)
21. [Changelog](#changelog)

## Research question, hypothesis, and contribution

**Research question:** How does the benefit of collaboration between banks
for early laundering-campaign discovery change as each bank's visibility of
a campaign decreases, and does this depend on campaign topology?

**Experimental conditions** (models and experiments are a later phase, not
built yet):

1. **Isolated** — each institution trains and detects alone.
2. **FedAvg-only** — institutions share model weights (the "knowledge
   advantage").
3. **FedAvg + boundary embedding exchange** — institutions additionally
   share embeddings of boundary accounts at detection time (the "evidence
   advantage").
4. **Centralized** — full-visibility upper bound.

**Related work this project positions against:**

- Ceydeli et al. 2026 — federated cross-client subgraph pattern detection
  with embedding exchange.
- Zheng et al. 2025, "Networked Markets, Fragmented Data" — federated GNN
  on bank-partitioned IBM AML data.
- FedGraph-VASP 2026.

**Our distinct contribution:** campaign-level evaluation (not transaction-
level), discovery lead time as a first-class metric, and a graded
visibility dose-response curve, split by campaign topology (fragmentable
campaigns vs. a hub control group that is always fully visible to one
bank).

## Project status

**Phase 3 is COMPLETE** (2026-11-14, tag `v0.3-phase3`). The gate question is
answered: a centralized model **can** discover campaigns early — the XGBoost
baseline reaches **0.679 test recall at L = 48, 0.760 of the oracle
ceiling** — and **the graph model does not beat it**. Over five seeds the GNN
matches XGBoost's recall at the F1 operating point while raising ~5× the
alerts, and at a matched budget of 10 false alarms a day it reaches **0.525
against XGBoost's 0.654**. The *reason* is measured rather than guessed: the
shortfall is at **cluster extraction, not edge ranking** — see
§[why the GNN loses](#345-the-gate-report--why-the-gnn-loses-at-extraction-not-at-ranking).
The stage 3.3 retrain reproduced every recorded stage 3.3 number exactly,
so the baseline is a confirmed regression check rather than a one-off.

**Current stage:** **Phase 4**, stage **4.0 done** — the institution-split
data layer is built and tested, and the per-institution training loads are
measured on the 1% sample, and stage **4.1 — the `isolated` condition — is
approved, built and tested** (2026-11-14). Each institution alone is the floor
the federated conditions must beat, and it is measured on the sample as a
development check; the full-data run is a Kaggle session via `train-isolated`
and `evaluate-isolated`. The frozen scope stands: **3 seeds, L = 48**, 96
institution-cells.

**The stage 4.1 full-data run is COMPLETE** (2026-11-28, sessions A, B, C1, C2
and C3). All **twelve cells** — 4 targets x 3 seeds, 96 institution-cells —
are assembled into one report at `docs/reference/phase4_isolated.*`. It exited
**3**, the documented code for *report written, and some chosen tau sits at a
grid edge*: three edge taus, of which the two at the high edge are the
pre-registered exclusions and the one at the low edge is kept. **Next: stage
4.2**, which has to define what "FedAvg" means for a tree model. See
§[stage 4.1](#stage-41-the-isolated-condition--approved-and-implemented-2026-11-14).

Phase 4 is unaffected by the Phase 3 result: it uses XGBoost only, a decision
taken before the five-seed run and now reinforced by it (see the Decision
log, 2026-11-14).

**How Phase 3 finished.** The 3.4.4 full run went through as planned — two
GPU sessions (one per lookback, 20 GNN models) and one CPU session in commit
mode that retrained the 20 XGBoost boosters, evaluated everything, and ran
the direct model-versus-model comparison. Evidence is committed under
`docs/reference/`. The 3.4.3 quick check's one-seed reading held up under
five seeds: the GNN is behind at a comparable alert volume, it was **not
tuned** in response (equal tuning effort stands), and 3.4.5 diagnoses *where*
it loses. See §[stage 3.3 results](#stage-33-results-full-data-five-seeds--complete),
§[the 3.4.4 results](#344-the-full-run--done) and
§[the gate report](#345-the-gate-report--why-the-gnn-loses-at-extraction-not-at-ranking).

**Phase 2 — pipeline, artifacts, API, frontend (complete)**

| Stage | Description | Status |
|---|---|---|
| 0 | Notebook relocation, CLAUDE.md, README, repo skeleton, plan | done |
| 1 | Research pipeline (loading, campaigns, splits, institutions, visibility), unit tests, `make_sample.py`, `run_pipeline.py` | done |
| 2 | Artifact export | done |
| 3 | FastAPI server + API tests | done |
| 4 | Frontend scaffold, theme, layout, API client, types, Home, Dataset, Campaign Explorer | done |
| 5 | Campaign Detail, Visibility Lab, Results Dashboard (empty-state), Methodology page, frontend tests | done |

**Phase 3 — baselines and campaign-level evaluation (COMPLETE, 2026-11-14)**

Gate question: can a **centralized** model (full visibility, natural data, no
reassignment) discover campaigns early, and does a graph model beat a
non-graph baseline at it? Nothing federated, no institutions in training, and
no visibility reassignment is used in this phase.

| Stage | Description | Status |
|---|---|---|
| 3.0 | Kaggle runner + Phase 2 full-data verification | done — all 24 numbers PASS, determinism confirmed |
| 3.1 | Window builder + features + leakage tests | done |
| 3.2 | Evaluation module (extraction, matching, lead time, bootstrap CIs) + oracle and random scorers | done, **validated on full data**; ceiling, miss diagnosis and the paired lookback comparison all measured and recorded |
| 3.3 | XGBoost baseline: train, select tau on validation, evaluate on test | **done** — 20 boosters on the full data at commit `de48b35`, exit 0, no edge taus. Selected: the full model at L = 48 (validation recall 0.531 vs 0.385); test recall **0.679, the mean over five model seeds, per-seed range 0.661-0.696** (a seed range, *not* a confidence interval); 0.760 of the ceiling. Phase 4 compares against the model-seed-0 value, **0.696 / 0.780** — see [the two centralized numbers](#the-two-centralized-numbers-and-why-both-are-right). Format ablation settled; one campaign beats the ceiling |
| 3.4 | GNN centralized (GINEConv edge classification) | **done** — all six sub-stages. 20 models on the full data (2 variants × 2 lookbacks × 5 seeds), both GPU sessions and the CPU session exit 0. **The GNN does not beat the baseline**: at a matched 10 FA/day budget it reaches 0.525 test recall against XGBoost's 0.654, and the gate report locates the shortfall at **cluster extraction, not edge ranking** |
| 3.5 | Gate report | **done** as §3.4.5. The results files and the frontend Results page stay **deferred to Phase 5**, which is what populates `artifacts/results/` — Phase 3 produces no `runs.parquet`/`detections.parquet` |

**Phase 4 — federated conditions (in progress)**

Scope deliberately cut to fit a two-week finish: **XGBoost only, the full
feature set only, three seeds, one lookback**. See
§[Phase 4 frozen scope](#phase-4-frozen-scope).

| Stage | Description | Status |
|---|---|---|
| 4.0 | Institution-split data: per-institution views of every window, and the account features each institution can compute from its own view alone | **done** — `federation/views.py`, 31 tests, per-institution training loads measured on the sample, visibility cross-check exact on all 370 campaigns |
| 4.1 | **The `isolated` condition**: each institution trained and scoring on its own view alone, with its **own** oracle ceiling per target, and the two pooled numbers (per-institution mean, and the union over institutions) | **built and tested** — `federation/isolated.py`, 63 tests, backend 471 passed / 25 skipped; `train-isolated` and `evaluate-isolated` runner subcommands, resumable. Full-data **session A done 2026-11-15** (96 boosters, exit 0) and **session B 2 of 12 cells**: B wrote `t100_s0` and `t100_s1` — one cell excluded at the grid top — then **stopped on the low-edge F1 tau rule at `t100_s2`**, a pre-registered stop condition now [changed to record and flag](#decided-a-low-edge-f1-tau-is-recorded-and-flagged--2026-11-16). **B's result: the union's ceiling equals the centralized ceiling exactly, and the union still recovers 0.16-0.26 less of it — the deficit is scoring, not visibility** ([session B](#the-full-data-run-session-b-the-ceiling-holds-the-recall-does-not--done-2026-11-15)). **C1 done 2026-11-18** (`t100_s2`, outcome (a)) and **C2 done 2026-11-18** (6 cells, 4.4 h, exit 0): zero degeneracy and zero grid edges at targets 0.75 and 0.50, so the degenerate regime is target 1.0 only — and the union's F1 point is **not comparable across targets**, costing 1,321-2,119 false alarms a day at target 1.0 against 39-87 at the others ([session C2](#the-full-data-run-session-c2-the-degenerate-regime-is-target-10-only-and-the-unions-f1-point-is-not-comparable-across-targets--done-2026-11-18)). **C3**, the three target-0.25 cells and the report over all twelve, is next. §[stage 4.1](#stage-41-the-isolated-condition--approved-and-implemented-2026-11-14) |
| 4.2 | **The `fedavg` condition**: the FedAvg analogue for a tree ensemble is **score averaging** — each institution scores its own view with all K boosters, equal weights, nothing retrained | **built and tested** 2026-11-15 — `federation/fedavg.py`; the design question that moved here from 4.1 is answered in [stage 4.2](#stage-42-the-fedavg-analogue-for-a-tree-ensemble--implemented-2026-11-15). **No numbers yet.** Its full-data run is [proposed and not started](#stage-42s-full-data-run--proposed-2026-11-28-run-2026-12-04) as of 2026-11-28: 12 cells, 8.5-10.3 h over two sessions, no training, outcomes pre-registered |
| 4.3 | **The `evidence` and `fedavg_evidence` conditions**: boundary accounts receive the window node features computed across the views that hold them; boosters retrained on augmented views; evaluated with own-model scoring (4.3a) and score averaging (4.3b) | **built and tested** 2026-11-15 — `federation/evidence.py`. Under this definition the ceiling cannot move, which is what keeps every comparison paired; see [stage 4.3](#stage-43-boundary-account-evidence--implemented-2026-11-15). No numbers yet |
| 4.4 | **The `centralized` arm re-reported in the Phase 4 cell grid**, as the `K = 1` case of a per-institution condition | **built and tested** 2026-11-15 — `federation/centralized.py`. **One open decision blocks its number**: which model seed(s) it uses. See [O1](#o1-which-model-seeds-the-centralized-arm-uses) |
| 4.5 | **The Phase 4 comparison report and the Kaggle runner subcommands**: `evaluate-fedavg`, `train-evidence`, `evaluate-evidence`, `evaluate-centralized`, `compare-conditions`, resumable per (condition, target, seed) | **built and tested** 2026-11-15 — `federation/compare.py` enforces rule 1 rather than assuming it: cells that do not match raise, a cell undefined on one side removes the pair, and the ceilings must agree across all four per-institution conditions. Dry run on the sample passed end to end. Sessions D-J are in [`run_on_kaggle.md` §5m](backend/scripts/kaggle/run_on_kaggle.md) |
| 4.5b | **The Phase 4 dry run**: the whole chain on the 1% sample, from scratch | **done** 2026-11-15 — 2,609s, exit 3 (12 low-edge taus, expected on the sample). Both checks held across all four targets: ceilings agree across every condition (max disagreement **0.0**, 256 cells each) and the union ceiling equals the centralized one (**0.0**, 32 comparisons). [Committed](docs/reference/phase4_chain_sample.md), fenced development-only |
| 4.6 | **The live detection panel** at `/live`: one window, one toggle, recomputed on the spot, with the aggregate figures beneath it | **built and tested** 2026-11-15 — see [the live detection panel](#the-live-detection-panel--implemented-2026-11-15) |

**Later phases (not started)**

| Phase | Description |
|---|---|
| 5 | Core experiment: all four conditions across visibility bins and seeds |
| 6 | Extensions: imperfect alignment, adversarial fragmentation, DP noise |
| 7 | Analysis and paper |

## Dataset

- **Source:** Kaggle — `ealtman2019/ibm-transactions-for-anti-money-laundering-aml`.
- **Files used:** `HI-Small_Trans.csv` (5,078,345 transactions) and
  `HI-Small_Patterns.txt` (laundering-campaign ground truth). The larger
  `HI-Medium`/`HI-Large`/`LI-*` files exist in the same dataset but are not
  used now; `HI-Medium` is kept as an optional later replication (see
  Decision log).
- **Date range used:** September 1–10, 2022 (`2022/09/01 00:00` through
  the cutoff `2022/09/11 00:00`). The raw file actually spans through
  2022/09/18, but only 1,108 rows (0.02% of the file) fall on or after
  September 11, and 59.1% of those are laundering — far above the ~0.1%
  overall laundering rate — so including that tail would let a model
  cheat by learning "late in the file = laundering". See the Decision log
  and `CUTOFF` in Frozen research definitions.

## Frozen research definitions

These definitions must not change without explicit user approval (see
`CLAUDE.md`). Each includes why it is defined this way.

**Columns:** `Timestamp, From Bank, Account, To Bank, Account.1, Amount
Received, Receiving Currency, Amount Paid, Payment Currency, Payment
Format, Is Laundering`. Account columns are loaded as strings (not ints)
because leading zeros are meaningful in some IDs. Bank IDs are loaded as
integers because the pattern file writes some banks with leading zeros
(e.g. `"021174"`) that must compare equal to the integer bank IDs in the
transaction file.

**Account ID:** `f"{bank_int}_{account_str}"`, computed separately for the
sender (`src`) and receiver (`dst`) of each transaction. *Why:* raw
account strings are reused across banks, so the ID must be scoped to a
bank to be globally unique.

**Timestamp format:** `"%Y/%m/%d %H:%M"`.

**CUTOFF:** `2022-09-11 00:00`. Model input = transactions with
`timestamp < CUTOFF`. The uncut data is still used to compute true
campaign completion time (ground truth), since a campaign's real end may
fall after the cutoff. *Why:* see Dataset section above — the post-cutoff
tail is a label leak.

**Campaign parsing:** `HI-Small_Patterns.txt` blocks start with `BEGIN
LAUNDERING ATTEMPT - <TYPE...>` and end with `END LAUNDERING ATTEMPT`;
interior lines are transactions in the same columns as the CSV, without a
header. `campaign_id` is the 0-indexed order of appearance in the file
(370 campaigns, IDs 0–369). `base_type` is the text after `"- "` and
before any `":"`, stripped — one of `FAN-OUT, FAN-IN, CYCLE,
SCATTER-GATHER, GATHER-SCATTER, BIPARTITE, STACK, RANDOM` (the raw `type`
field also carries a free-text suffix like `"Max 16-degree Fan-Out"`,
which is dropped for `base_type`).

**Matching pattern transactions to the full transaction table:** join on
`[Timestamp, From Bank, src account, To Bank, dst account, Amount Paid]`.
All 3,209 pattern-file transactions must match (asserted); 0 are
unmatched.

**`campaign_id` on the main transaction table:** `-1` for rows that are not
part of any campaign. Rows with `Is Laundering == 1` and `campaign_id ==
-1` are "unassigned laundering" — used as training labels, excluded from
campaign-level evaluation (1,968 of 5,177 laundering rows; see Decision
log).

**Campaign table columns:** `campaign_id, base_type, n_txn, n_accounts,
n_banks, start, end` (true completion time, from the *uncut* data),
`duration_h`, `crosses_cutoff` (`end >= CUTOFF`), `deadline = min(end,
CUTOFF)`, `eval_ok = (n_txn >= 3 and n_accounts >= 3)`. *Why `eval_ok`:*
about a quarter of campaigns have only 1–2 transactions, where "lead time"
is not a meaningful concept.

**Splits, by campaign start date:**
- `train`: Sept 1–4
- `val`: Sept 5
- `test`: Sept 6–7
- `stress`: Sept 8–10

*Why Sept 6–7 for test, not Sept 8–10:* with test = Sept 8–10, 74 of 76
eval_ok test campaigns were truncated by the cutoff before completing —
Sept 6–7 keeps most test campaigns fully observed while Sept 8–10 becomes
a deliberate "stress" split of heavily-censored campaigns.

Later-phase time boundaries derived from the same splits: training data is
everything before `2022-09-05 00:00`; validation windows cover Sept 5;
test windows cover Sept 6 up to `CUTOFF`.

**Groups:** `hub = {FAN-IN, FAN-OUT, GATHER-SCATTER}`; all other base
types = `fragmentable`. *Why:* in every hub-type campaign, one hub account
funnels or gathers all transactions, and that account's own bank
necessarily sees 100% of the campaign — hub campaigns are always at
visibility 1.0 under any institution assignment, so they can't be used to
study the visibility dose-response and instead serve as a control group.

Fragmentable campaigns whose lowest achievable visibility (the
local-search run at target 0.25, seed 42) is `>= 0.9` are relabeled
**"unfragmentable"**. The **control group** = `hub` + `unfragmentable`.
*Why:* a handful of small fragmentable campaigns can't be pulled below
~0.9 visibility no matter how their accounts are assigned (e.g. too few
distinct accounts to spread across institutions), so they behave like hub
campaigns for this study and should not be analyzed as if visibility could
be manipulated.

**Shared accounts:** a test campaign is flagged `shares_train_account` if
it shares any account with any train-split campaign. *Why:* an account
reused across splits could let a model "remember" it from training rather
than generalize, so results must be reportable with and without these
campaigns.

**Institutions:** `K = 8`. Bank volume = count of pre-cutoff transactions
where the bank is sender or receiver. Banks are sorted by volume
descending and assigned greedily, each to the institution with the
currently smallest total load — deterministic, no randomness, and the
mapping is saved. Two clarifications added when this was implemented
(2026-10-06, see Decision log): ties in volume are broken by ascending
bank id so the ordering is fully reproducible, and banks with **zero**
pre-cutoff volume are still assigned (sorted last) so that every bank in
the dataset has an institution — a campaign crossing the cutoff can
otherwise reference a bank that never appears before it. *Why K = 8, not 3:* every transaction is visible to
*both* of its endpoint banks' institutions, so under random assignment the
lowest visibility any campaign can structurally reach is about `2/K`; with
`K=3` that floor is ~67%, far above the lowest intended target of 25%.
`K=8` lowers the floor enough to probe the 25% target, which matters
because median eval_ok campaigns only touch 8 accounts.

An institution **sees** a transaction if the sender's or the receiver's
bank belongs to that institution.

**Visibility:** `campaign visibility = max over institutions of (fraction
of the campaign's transactions that institution sees)`. Targets `[1.0,
0.75, 0.5, 0.25]`.

For each `(seed, target)`, **only** the accounts belonging to `eval_ok`
**fragmentable** campaigns are reassigned to institutions; every other
account keeps its bank-based (natural) institution. Reassigning an account
moves **all** of its transactions (not just the ones in a given campaign).

"Fragmentable" here is a test on **topology only** — `eval_ok` and a
non-hub `base_type` — recorded as the `reassignable` column. Campaigns
later relabelled `"unfragmentable"` (below) stay in this set and keep
receiving exactly the same treatment; that relabel is an analysis
grouping, not an exemption (decided 2026-10-06, see Decision log).

- **Target 1.0:** all of a campaign's accounts are sent to one randomly
  chosen institution.
- **Other targets:** local search — random start, then repeatedly pick one
  random account, move it to a random institution, and keep the move only
  if `|visibility - target|` does not get worse; 400 iterations.

**Conflict resolution:** an account that belongs to several campaigns is
assigned according to its **earliest** campaign (by start time). After all
assignments for a given `(seed, target)` are finalized, every campaign's
**achieved** visibility is **recomputed** from the final global
assignment (it may differ from the value found during that campaign's own
local search, because a shared account may have been moved again by a
later-processed campaign).

**Visibility bins** (analysis uses bins, not raw targets, because achieved
visibility often misses its target): `"100"` if `>= 0.9`; `"75"` if in
`[0.65, 0.9)`; `"50"` if in `[0.45, 0.65)`; `"low"` if `< 0.45`.

**Seeds:** `[0, 1, 2, 3, 4]`; the reassignment seed equals the experiment
seed. The `"unfragmentable"` floor run is a separate, fixed run at seed
`42`, target `0.25`, and is **not** one of the five experiment seeds.

A function must be provided that, given an assignment, returns each
institution's visible transaction subset
(`visibility.visible_transactions`).

**Planned evaluation rules** (documented now, **implemented in Phase 3**,
not this session):

- Detection windows: 6-hour steps, 24–72 hour lookback, causal (a detector
  never sees future transactions relative to its window's end).
- Matching: a detected cluster "hits" a campaign if at least 50% of the
  cluster's accounts belong to the campaign **and** the cluster covers at
  least 3 of the campaign's accounts.
- Lead time vs. true completion time, reported three ways: absolute hours,
  normalized by campaign duration, and fraction of campaign transactions
  observed at detection time. A campaign not detected by its `deadline` is
  "missed".
- Test results reported on four subsets: `all`, `fully_observed`
  (`crosses_cutoff == False`), `no_shared_accounts`
  (`shares_train_account == False`), and `oracle_reachable` (the campaigns
  the oracle detects at that lookback and split — see
  §[recall against the ceiling](#recall-against-the-ceiling)). The first
  three are predicates on a campaign; the fourth depends on an oracle run,
  so `constants.STATIC_TEST_SUBSETS` names the three that do not.

## Phase 3 definitions (centralized baselines)

Additive to the frozen Phase 2 definitions above; nothing there changed.
Phase 3 answers one gate question: **can a centralized model, with full
visibility and no reassignment, discover campaigns early — and does a graph
model beat a non-graph baseline at it?** Nothing federated, no institutions
in training, no visibility sweep.

**Detection times.** Every 6 hours, aligned to 00:00 / 06:00 / 12:00 /
18:00, over `(2022-09-01 00:00, CUTOFF]` — 40 times. Sept 1 00:00 is
excluded because its window is empty by construction.

**Causal windows.** At detection time `t` a model sees only transactions
with `t - L <= timestamp < t`. The upper bound is strict: a transaction
stamped exactly `t` is already the future. Lookback `L ∈ {24, 48}` hours,
chosen on validation; development uses 24. **L = 72 was dropped** on
2026-10-10 (see Decision log); `features-smoke` still measures it once and
labels it `[EXCLUDED]`, so the evidence for dropping it stays on the
record.

**Detection-time splits** (distinct from the campaign splits, which are
about when a campaign *starts*): train `t <= 2022-09-05 00:00`, val
`(2022-09-05, 2022-09-06]`, test `(2022-09-06, CUTOFF]`. With any lookback,
the last training window therefore ends exactly at Sept 5 00:00, so no
training transaction is from Sept 5 or later.

**Labels.** Edge label = `Is Laundering`, including laundering transactions
that belong to no campaign. The positive rate is ~0.1%, so training uses a
class-weighted loss with weight `n_negative / n_positive` per window — about
**1,000** at that rate (measured: 1,014 on a 400k-transaction window at a
0.098% positive rate).

**Edge features** (32 dims): `log1p` of amount paid and amount received, a
same-currency flag, hour-of-day as sin/cos, a self-transfer flag
(`src == dst`), a cross-bank flag (`From Bank != To Bank`), day-of-week
one-hot (7), and one-hot payment currency, receiving currency and payment
format against vocabularies fitted on training windows, each with a
trailing `__other__` column for categories unseen in training.

**Node features** (6 dims), computed from the current window only:
in-degree, out-degree, `log1p` total in-amount (sum of amount received when
the account is the receiver), `log1p` total out-amount (amount paid when it
is the sender), distinct counterparties, and distinct currencies — both
pooled over incoming and outgoing transactions.

**What is never a feature:** account identity, bank identity, institution,
anything label-derived, and anything from at or after `t`. Banks enter only
as the equality `From Bank != To Bank` and accounts only as `src == dst`;
nothing identifies *which* bank or account is involved. Each of these is a
property test, not a convention — see Testing.

**Expected GPU constraint (estimated, pending the `features-smoke` run).**
From tensor shapes, a 3-layer GINEConv with hidden 64 trained **full-batch**
needs roughly: ~2.3 GB on a quiet 24h window (210k edges), ~10 GB on a busy
24h window (1.1M edges), ~16.6 GB at L = 48 on the busiest days (1.9M
edges), and ~18.6 GB at L = 72 (2.1M edges). Kaggle offers 16 GB GPUs
(T4 ×2, or P100), so **full-batch training is feasible at L = 24 and
marginal at L = 48 on the busiest windows**; L = 48 will likely need the
neighbour sampling the design already permits ("train with
LinkNeighborLoader-style sampling if full windows do not fit in GPU
memory"). The L = 72 figure is one of the reasons that lookback was dropped.
These are estimates, not measurements — `features-smoke` on the full data
replaces them with real figures, reporting the largest **candidate** window
separately from the excluded one.

### Oracle ceiling

The oracle scorer (score = true label) is the best achievable under the
frozen matching rule **using only the laundering edges**: a cluster cannot
hit a campaign until three of its accounts are visible, and the oracle sees
every laundering edge the moment it appears. Its median lead time and
median `frac_observed` are the ceiling every later result is read
against — a model at 60% of the oracle's lead time is doing well, whereas
60% of a theoretical 100% would be meaningless.

> **The ceiling is a reference, not a strict upper bound** (corrected
> 2026-11-09). The README previously said no detector could beat it. That
> is wrong, and the stage 3.3 run found the counterexample. The oracle
> keeps *exactly* the laundering edges; a model keeps whatever scores above
> tau, which is **neither a subset nor a superset** of them. Keeping every
> laundering edge is not always best: it can merge a campaign into a
> cluster too impure for the 50% rule, where a sparser edge set would have
> matched.
>
> **Measured.** At L = 48 on stress, `xgboost_centralized` detects
> **campaign 295** — a 7-transaction, 7-account CYCLE — in **all five
> seeds**, and the oracle does not. The oracle's own diagnosis says why:
> 295 is the single `purity_failure` in the entire full-data run. Its own
> laundering edges do connect 5 accounts, comfortably past the 3 the rule
> needs, but at L = 48 the full laundering edge set merges it with **9
> other campaigns** into a 13-account cluster at purity **0.4615**, just
> under the 0.5 required. The oracle detects it at L = 24, where the
> shorter window does not reach the bridging edges.
>
> The model, thresholded at tau ≈ 0.99, keeps only the edges it scores
> most confidently, drops part of that bridge, and is left with a cluster
> that clears both conditions. That the campaign is won back by keeping
> *fewer* edges is what the evidence supports: a cluster can only lose
> purity by gaining accounts, so a model firing on background edges could
> not have rescued this one. (The run does not export the model's cluster
> membership, so the selectivity step is an inference from the oracle's
> diagnosis rather than a direct observation; exporting the cluster for 295
> at its detection time would settle it.)
>
> A second route exists in principle and has **not** been observed here: a
> campaign whose own laundering edges never connect 3 accounts
> (`structurally_disconnected`) could in theory be bridged into a matchable
> cluster by background edges a model scores above tau. Nothing in this run
> shows it.
>
> Consequences, all now implemented: `recall_relative_to_ceiling` **can
> exceed 1** and is never clamped; on the `oracle_reachable` subset it is
> bounded by 1 only because that subset counts reachable campaigns alone; a
> detection outside the reachable set shows up as `all` detections
> exceeding `oracle_reachable` detections, which is how this was found.
> `tests/test_evaluation.py` pins the case and fails if the ratio is
> clamped. In the stage 3.3 run the ratio never actually exceeded 1 — the
> model misses 17–18 reachable stress campaigns for the one it adds — but
> the measure must not assume it cannot.

**Measured on the full data, 2026-10-15** (subset `all`):

| L | Split | Oracle recall | Median lead time | Median `frac_observed` |
|---|---|---:|---:|---:|
| 24 | val | 0.731 | 68.5h | — |
| 24 | test | 0.821 | 74.7h | **0.25** |
| 24 | stress | 0.724 | 81.7h | — |
| 48 | val | 0.769 | 67.3h | — |
| 48 | test | **0.893** | 72.1h | **0.25** |
| 48 | stress | 0.737 | 81.5h | — |

Each median lead time in this table is taken **over that row's own detected
campaigns**, so the medians in different rows are not comparable with each
other. A row's median is a description of that configuration, not a term in a
subtraction. Comparisons between rows use the paired method below.

Read these as the budget every later result is spent against. Two things
stand out:

- **A detector should not aim for 100% recall.** The oracle itself reaches
  only 0.82 (L = 24) / 0.89 (L = 48) on test, so roughly 11–18% of evaluable
  test campaigns are out of reach *of the laundering edges* under the frozen
  matching rule. Reporting a model's recall as a fraction of 1.0 would
  understate it; the honest denominator is the oracle — bearing in mind that
  a model keeping a different edge set can occasionally exceed it, as one
  does on stress. §[Why the oracle misses](#why-the-oracle-misses-campaigns)
  explains where that gap comes from.
- **L = 48 buys recall and costs no earliness. Tested, 2026-10-17.** The
  paired comparison settles what the two medians could not: on the
  campaigns both lookbacks detect, the per-campaign lead-time difference is
  **0.0h with a 95% CI of [0.0, 0.0] on every split**, and the same for
  normalized lead time and `frac_observed`. There was no earliness
  trade-off; the apparent 74.7h → 72.1h drop was entirely the changed
  composition of the detected set. Coverage moves one way only on test:
  L = 48 detects **4 campaigns L = 24 misses** (187, 194, 238, 245) and
  misses none that L = 24 finds. On stress it gains 2 (261, 282) and loses
  1 (295); on val it gains 1 (173) and loses none.

| Split | Campaigns both detect | Paired difference (L48 − L24) | 95% CI | Only L = 48 | Only L = 24 |
|---|---:|---:|---|---|---|
| val | 19 | 0.0h | [0.0, 0.0] | 1 (173) | 0 |
| test | 46 | 0.0h | [0.0, 0.0] | 4 (187, 194, 238, 245) | 0 |
| stress | 54 | 0.0h | [0.0, 0.0] | 2 (261, 282) | 1 (295) |

  Evidence: `docs/reference/oracle_diagnose.{md,json}`, Kaggle, commit
  `eacb6d3`. Of the 46 paired test campaigns 40 tied exactly, 5 were
  earlier under L = 48 and 1 under L = 24 — so even the sign counts carry
  no useful direction, and the median difference of 0.0h is not an artefact
  of a tie-heavy distribution being summarised away.

Median `frac_observed` of 0.25 on test means the oracle fires when about a
quarter of a campaign's transactions have happened — earlier than the
matching rule's three-account floor might suggest, because campaigns tend to
front-load their account activity.

Synthetic development figures, kept only as a code check: median lead 32.9h
(val) / 25.0h (test) / 27.1h (stress), `frac_observed` 0.40 / 0.33 / 0.33.

### Comparing two configurations: the paired method

**Frozen.** Whenever two configurations are compared — lookbacks here, and
the four conditions in Phase 4–5 — earliness and coverage are reported as two
separate things, and neither is allowed to stand in for the other.

1. **Earliness, paired.** Restrict to the campaigns **both** configurations
   detect, take the per-campaign difference in lead time, and report its
   median with a seeded bootstrap CI over campaigns, plus the counts of
   campaigns where each side was earlier and where they tied. The sign
   convention is `b − a`, so **positive means `b` detected earlier**. The
   same pairing is applied to `normalized_lead_time` and `frac_observed`.
2. **Coverage, separately.** Report how many campaigns each configuration
   detects that the other misses, **by campaign id**, so the discordant sets
   can be inspected rather than assumed to be random.
3. **Directly, against each other.** To compare A and B, pair **A against
   B**. Never infer an A-versus-B difference from `A vs C` and `B vs C`,
   however natural the common reference C is — the oracle ceiling, the
   centralized condition, anything. Each of those comparisons is taken over
   *its own* shared set, so the two numbers are not on a common scale and
   their difference means nothing. Pairing fixes the denominator for one
   comparison; it does not make two comparisons subtractable.

Comparing two medians of `median_lead_time_h` is invalid and is not done
anywhere in this project. Each median is over a different set of campaigns,
so a configuration that detects strictly more campaigns usually shows a
*lower* median lead time — the extra campaigns it reaches are the slow ones
detected late. A real improvement then reads as a regression. What changed is
the composition of the set, not the earliness.

Implemented once, in `evaluation.paired_lead_time_comparison`, and reported
by `oracle-diagnose` as `oracle_diagnose_paired.csv` plus a section in
`oracle_diagnose.{md,json}`. `evaluation.describe_paired_comparison` writes
the sentence, and refuses to state a direction when the CI includes zero.
`tests/test_paired_comparison.py` pins it, including the two cases where
the shortcuts mislead: unpaired medians saying the better detector got
worse by 45 hours while the paired difference is zero with one extra
campaign detected, and two comparisons against a common reference implying
a 25-hour difference where the direct comparison is a tie with one side
simply covering more.

Both failures have happened here, which is why rule 3 is written down. The
first produced the withdrawn claim that L = 48 lost earliness
(2026-10-17); the second produced the withdrawn claim that dropping payment
format cost 15 hours of earliness (2026-10-18, corrected 2026-10-19). The
same shape twice: a difference read off two numbers that were never on the
same scale.

### Stage 3.3: the XGBoost baseline

The non-graph control for the gate question. Same windows, same causal
bounds, same features; one transaction per row, so no message passing and
no neighbourhood beyond the two endpoints.

**Two variants, frozen 2026-10-17.** Identical in every respect except the
columns the second drops:

| Variant | Features | Dropped |
|---|---|---|
| `xgboost_centralized` | all | — |
| `xgboost_centralized_no_format` | all but the payment-format one-hots | every `fmt_*`, including `fmt___other__` |

**Why the ablation exists.** In the IBM synthetic data, laundering is
strongly linked to payment format — on the 1% sample `fmt_ACH` alone
carries 46% of the model's gain and the format columns together carry ~87%.
Payment format is an **allowed** input under the frozen design: it is a
property of the transaction, not an identity or a label. But a feature that
dominant in *synthetic* data is a shortcut a model can take instead of
learning transactional structure, and a result resting on it would say more
about the data generator than about campaign discovery. So **every model
from here on — the GNN and the federated conditions included — is reported
with and without it**, and the gap between the two is part of the result.
The variants are built from one matrix (the ablated one is a column slice),
so the two see byte-identical windows, labels and weights.

**Five seeds.** Every configuration is trained at seeds 0–4, and results
are reported per seed and as mean [min, max] across seeds, so a difference
is read against seed noise rather than taken from a single run.

**Hyperparameters, frozen and identical for every variant, lookback and
seed** (tuning per configuration would make a comparison a comparison of
tuning effort):

| Parameter | Value |
|---|---|
| `n_estimators` | 300 |
| `max_depth` | 6 |
| `learning_rate` | 0.1 |
| `subsample` | 0.8 |
| `colsample_bytree` | 0.8 |
| `min_child_weight` | 1.0 |
| `reg_lambda` | 1.0 |
| `tree_method` | `hist` |
| `max_bin` | 256 |
| `objective` / `eval_metric` | `binary:logistic` / `aucpr` |
| `seed` | 0–4 (the only source of randomness) |

**Training.** One model per (variant, lookback, seed), over every
rule-3-valid training detection time pooled into a single matrix — 13
windows at L = 24, 9 at L = 48. Pooling is what makes one scorer usable at
every detection time; rule 3 keeps a silently clamped short window out of
the training distribution. The class weight `n_negative / n_positive` is
applied **per window**, as a per-row weight: a positive carries its own
window's weight and a negative carries 1.0. Pooling the weight instead
would let a busy window's balance set the weight for a quiet one.

**What the model does not have.** No tau — it emits probabilities, and the
threshold is chosen on validation only by `evaluation.select_tau`. No
campaign knowledge: labels are per-transaction `Is Laundering`, including
laundering that belongs to no campaign. No features of its own: they come
from `features.py` unchanged, so the leakage properties already tested
there apply without a second implementation to keep honest.

#### The model tau grid (frozen 2026-10-18)

Model scorers — XGBoost now, the GNN and the federated conditions later —
all use **one** grid:

```
0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99,
0.995, 0.999, 0.9995, 0.9999
```

The oracle and random scorers keep `DEFAULT_TAU_GRID`
(`0.5, 0.75, 0.9, 0.95, 0.99`). The split exists because the two kinds of
scorer are genuinely different: a sanity scorer's scores are exactly 0 or
1, so every threshold in (0, 1] keeps the same edges and the choice is
vacuous. A class-weighted model's scores are not merely spread over the
unit interval — they **pile up against 1**.

Both ends of this grid were found by running into them, which is why it has
an odd shape:

- **The low end**, added 2026-10-17: on the 1% sample validation F1 peaked
  at 0.3, below `DEFAULT_TAU_GRID`'s floor of 0.5, so that grid was
  truncating the optimum rather than finding it (0.821 against 0.803).
- **The near-1 tail**, added 2026-10-18: on the full data (L = 24, seed 0)
  F1 then rose from **0.128 at tau 0.95 to 0.543 at 0.99** and the sweep
  chose 0.99, the top of the grid. A jump that large across the final
  interval means the optimum lies beyond it. With per-window class weights
  of **495–3,461**, scores concentrate so close to 1 that a linear grid
  cannot resolve the region where the decision actually happens. The tail
  halves the remaining distance to 1 at each step, so the resolution is in
  `1 − tau` rather than in tau.

One grid for every model and condition means a comparison between them is
never a comparison of how far each was allowed to search.

Cost is asymmetric. Clustering scales with the edges kept, so the low
thresholds are the expensive ones and the tail is nearly free — almost
nothing survives 0.999. `select_tau` records **the seconds each tau took**
and the reports carry them. The score cache is warmed before the sweep, so
those seconds are clustering alone and comparable across taus; without it
the first tau would silently absorb every window's featurisation. Caching
cannot change the curve, since a scorer's output does not depend on tau,
and `tests/test_tau_and_budgets.py` pins the cached and uncached curves
equal.

**If a chosen tau lands on an edge of the grid, `evaluate` writes every
report and then exits 3 with a STOP message.** An edge tau is a boundary,
not a maximum; that is how the tail came to be added. The grid is frozen
for every model and condition, so widening it is a decision to take
deliberately, not something to do mid-run. If a chosen tau ever reaches
**0.9999**, more nines are not the answer: that would mean the scores are
saturated, and the thing to examine is the class weighting itself — a
design decision, not a grid detail.

#### Stage 3.3 results (full data, five seeds) — complete

**Run:** Kaggle CPU notebook at commit `de48b35`, 20 boosters (2 variants ×
2 lookbacks × 5 seeds), **exit 0 with no tau at a grid edge**. Evidence:
`docs/reference/train_baseline.*` and `evaluate_baseline.*`.

Test split, `all` subset, mean [min, max] over seeds 0–4:

| Variant | L | Recall | vs ceiling | FA/day | Median lead | Seed sd |
|---|---:|---:|---:|---:|---:|---:|
| `xgboost_centralized` | 24 | 0.654 [0.643, 0.661] | 0.796 | 3.8 | 67.2h | 0.009 |
| `xgboost_centralized` | **48** | **0.679** (5-seed mean; per-seed range 0.661-0.696) | 0.760 | 10.5 | 68.2h | 0.016 |
| `xgboost_centralized_no_format` | 24 | 0.479 [0.393, 0.554] | 0.583 | 4.2 | 62.6h | 0.052 |
| `xgboost_centralized_no_format` | 48 | 0.532 [0.500, 0.571] | 0.596 | 8.6 | 64.7h | 0.026 |

**Selected configuration: the full model at L = 48**, chosen by the frozen
protocol — on **validation**, recall 0.531 against 0.385 for L = 24. Both
lookbacks are reported, because the validation margin did not survive to
test:

- On validation the gap is large: 0.531 against 0.385, about **3.8 of 26**
  campaigns.
- On test it is about **1.4 of 56** — paired per seed, L = 48 adds 1–3
  campaigns and loses 0–1, at **0.0h earliness on the campaigns both
  detect** (CI [0.0, 0.0] in every seed).
- And it costs roughly **3× the false alarms**, 10.5 a day against 3.8.

So the selection follows the protocol, but the honest summary is that the
longer lookback buys one or two extra campaigns for three times the alarm
load, and the validation estimate of its benefit was optimistic. Stage 3.4
should carry both lookbacks rather than treat L = 48 as settled on this
margin.

**The format ablation is settled: format buys coverage, not earliness.**

- **Earliness:** the direct paired ablation's CI includes zero in **all ten
  test cells** (2 lookbacks × 5 seeds). Nothing is demonstrated, which
  retires the withdrawn 15-hour claim for good.
- **Coverage:** the full model detects **6–14 test campaigns per seed** that
  the no-format variant misses; the reverse is **0–1**. On the ceiling
  scale that is 0.760–0.796 against 0.583–0.596.
- **Stability:** no-format is markedly noisier across seeds — sd **0.052**
  at L = 24 against **0.009** for the full model, a five-fold difference.
  Without the format columns the model is leaning on weaker, more
  seed-sensitive signal.

Read together: payment format is doing a large share of the work, and what
it contributes is *finding* campaigns rather than finding them *sooner*.
Since the link between format and laundering is an artefact of the IBM
generator, the no-format column is the one that should be believed to
transfer, and stage 3.4's GNN has to be read with both in view.

**One campaign beats the ceiling.** At L = 48 on stress the full model
detects campaign 295 in all five seeds, which the oracle declines — see
§[Oracle ceiling](#oracle-ceiling) for the mechanism and what it changes.

**Cost, measured against the estimate** (CPU notebook, 30 GB):

| | Estimated | Measured |
|---|---:|---:|
| `train`, 20 boosters | ~1.5 h | **1.45 h** |
| `evaluate`, 20 models | ~2 h | **1.59 h** |
| Per booster, L = 24 / L = 48 | 215s / ~290s | 207–217s / 282–289s |
| Peak memory, L = 24 | 9.9 GB | **9.9 GB** |
| Peak memory, L = 48 | 12–13 GB | **15.9 GB** |

About **3 hours** end to end. The L = 48 memory estimate was ~3 GB low —
scaling the L = 24 peak by row count under-counts, because the pooled
matrix and the per-window matrices coexist during `np.vstack` and both
grow. 15.9 GB fits a 30 GB CPU notebook comfortably. *(Corrected 2026-11-10:
this previously said 15.9 GB would not fit a GPU notebook's "13–16 GB".
That was wrong — it confused the GPU's **device** memory with the
notebook's **system** RAM. `gpu-check` measured the Kaggle GPU notebook at
**33.7 GB of system RAM**, so XGBoost's matrix would fit there too. Stage
3.3 still belongs on CPU, for the reason that always applied: its
bottleneck is pandas and scipy, and 3.4 needs the GPU quota.)*

*(Two earlier single-seed quick checks are superseded by this run. The
first, at commit `5664a6b`, chose tau at the top of the grid and exited 3,
which is what prompted the near-1 tail; the second, at `6a6d1be`, exited 0
with interior taus. Their numbers — 0.661 and 0.464 test recall at L = 24,
seed 0 — are consistent with the five-seed means above.)*

### Stage 3.4: the centralized GNN

Not trained yet. The design was frozen on 2026-10-10 and nothing here
changes it: GINEConv edge classification, 2–3 layers, hidden 64, message
passing **in both directions** (every edge also inserted reversed, with a
direction flag), and an edge readout MLP on `[h_src, h_dst, edge_features]`.
**Full-batch training at both lookbacks** — one whole window per step —
decided 2026-11-10 on the measurement below, replacing the neighbour
sampling frozen on 2026-10-10 when the memory estimate was twice the truth.
One regime for both lookbacks either way, so the L comparison is never
confounded by the training method. Inference scores full windows
**unchunked**: the largest evaluation window needs 4.75 GB of a 15.6 GB
card.

Everything around the model is shared with stage 3.3 rather than
reimplemented — the same window features, labels, rule-3 training times,
class-weighting principle, campaign extraction, matching rule, model tau
grid, alert budgets, subsets and paired comparisons. **No account identity
and no learned per-account embeddings**: a node's only inputs are its six
window features. Graphs are built per window `[t − L, t)` and nothing
else. Seeds 0–4, both variants (full and no-format), both lookbacks.

It runs in sub-stages, each stopping for approval:

| | Sub-stage | Status |
|---|---|---|
| 3.4.0 | GPU environment check — no model, no data | **done** (Kaggle, `2755139`, exit 0) |
| 3.4.1 | Design | **approved 2026-11-10** with four additions — see §[the design](#341-design--approved-2026-11-10-with-four-additions) |
| 3.4.2 | Implementation, tests, resumability, local CPU smoke run | **done** — `models/gnn.py`, 25 tests, `train-gnn` / `evaluate-gnn`, smoke run on the real sample |
| 3.4.3 | Kaggle quick check: 1 seed, L = 24, full variant — GPU training then CPU evaluation | **done** (Kaggle, `8d8929c`, both sessions exit 0) — see §[the quick check](#343-quick-check--done-provisional-one-seed) |
| 3.4.4 | The full run: 20 GNN models, the XGBoost retrain, the direct comparison | **done** (2026-11-14) — three sessions, all exit 0; the retrain reproduced every stage 3.3 number. See §[the results](#344-the-full-run--done) |
| 3.4.5 | Phase 3 gate report: GNN vs XGBoost, paired comparisons only | **done** — and it locates the shortfall. See §[why the GNN loses](#345-the-gate-report--why-the-gnn-loses-at-extraction-not-at-ranking) |

#### 3.4.0: what the check does

`kaggle_runner.py gpu-check` reports what a GPU notebook actually is,
before any design is sized against guesses. It reports the accelerator
(name, total and free memory, compute capability, count), the host (Python
version, CPU count, total and available RAM), and the torch / CUDA / cuDNN
/ PyG versions.

It then installs `torch_geometric` and attempts each optional extension —
`pyg-lib`, `torch-scatter`, `torch-sparse`, `torch-cluster` — from the PyG
wheel index matching the image's torch and CUDA, reporting each as
installed or failed **without aborting**. The install itself lives in
`ensure_torch_geometric`, which **every** GPU subcommand calls, so none of
them depends on another having run first in the session; only `gpu-check`
asks it for the optional extensions, since a command that needs to train
should not spend minutes installing wheels it can run without. None is required: GINEConv and
neighbour sampling work without them, they are only faster, and their
wheels often lag the newest Python. Which of them lands is worth knowing
before a training session rather than during one.

Finally it runs a GINEConv forward and backward **at the real feature
widths** — 3 layers, hidden 64, 54 edge features plus the direction flag,
6 node features, every edge also reversed — at 50k, 200k and 500k edges,
reporting seconds and peak GPU memory for each. An out-of-memory is caught
and reported as a result rather than a crash, and the probe stops at the
first size that fails. Those numbers are the input to 3.4.1.

Writes `gpu_check.{md,json}`; **exits 2** if there is no usable CUDA device
or the smoke test fails, after reporting everything it could still
determine. `--no-install` skips the pip steps and `--probe-edges` changes
the sizes.

**Stage 3.3's 15.9 GB does not constrain the GNN.** That figure is
XGBoost's pooled **host** training matrix — 9.1M rows × 66 features held at
once in system RAM. The GNN processes one window at a time and never
materialises that pool, and its constraint is **device** memory on a 15.6
GB card, which is a different quantity in a different place. Measured in
3.4.0 and `gpu-probe-windows`, never inherited from 3.3.

**torch and torch_geometric are still not in `requirements.txt`.** The
check installs PyG itself on Kaggle, and local development does not need
the CUDA stack until the model exists in 3.4.2. They land with that
sub-stage, the same rule every other dependency has followed.

#### 3.4.0: measured environment (Kaggle, commit `2755139`, exit 0)

| | Measured |
|---|---|
| Python | 3.13.16 |
| torch / CUDA | 2.11.0+cu130 |
| torch_geometric | 2.8.1 |
| PyG extensions | **all four installed** — `pyg-lib`, `torch-scatter`, `torch-sparse`, `torch-cluster` |
| GPU | **2 × Tesla T4, 15.6 GB each** |
| System RAM | **33.7 GB** |

GINEConv 3×64 forward+backward on synthetic graphs at the real feature
widths:

| Edges | Peak GPU | Seconds |
|---:|---:|---:|
| 50,000 | 251 MB | 0.07–0.16 |
| 200,000 | 936 MB | 0.07–0.16 |
| 500,000 | 2,302 MB | 0.07–0.16 |

**That is ~4.6 MB per 1,000 edges, and it changes the stage 3.4 design
question.** Projected onto the real largest training windows:

| | Edges | Projected | Earlier shape-based estimate |
|---|---:|---:|---:|
| Largest L = 24 training window | 1,114,921 | **~5.1 GB** | — |
| Largest L = 48 training window | 1,869,370 | **~8.6 GB** | ~16.6 GB |

The shape-based estimate that justified neighbour sampling was roughly
**twice** the measured scaling. If the projection holds, **full-batch
training fits both lookbacks on one T4**, and the sampling decision of
2026-10-10 was taken on a number that no longer stands. It is therefore
reopened, and 3.4.1 decides it on a measurement rather than a projection —
`gpu-probe-windows` below runs the real windows, because a synthetic graph
with random edges has a different account-degree distribution from a real
window and the projection is only linear until something is not.

#### 3.4.1 evidence: `gpu-probe-windows`

Before any design is proposed, this runs **the real thing**: the largest
rule-3 training window at each lookback (L = 24: 2022-09-02 00:00,
1,114,921 edges; L = 48: 2022-09-03 00:00, 1,869,370 edges) and the largest
evaluation window (2022-09-10 00:00 at L = 48, 1,137,240 edges), with real
features from a spec fitted on **every** rule-3 training window exactly as
training fits it — a spec fitted on one window would have narrower
vocabularies, fewer edge features, and would understate the memory this
exists to measure.

Each training window goes through GINE 3×64 + the edge readout MLP + the
class-weighted loss + an Adam step, forward and backward, on **one** T4 —
one card, because a window has to fit on a single device and using both
would measure something no training step reproduces. Three steps are
timed, with the first reported separately since it pays for allocator
warm-up. The evaluation window is scored unchunked, to find out whether
chunking is needed at all.

It reports peak GPU memory **allocated and reserved** — reserved is what
the allocator holds and therefore what runs out — plus MB per 1,000 edges,
step time, and the time to build and featurise each window. The largest
windows are *found* by a full scan of every usable detection time rather
than remembered, and checked against what `features-smoke` recorded, so a
mismatch is visible instead of silent. An out-of-memory is caught and
reported as a measurement; the command exits 3 if any probe failed.

**The decision rule, fixed in advance:** full-batch is proposed only if the
largest L = 48 window peaks below **12 GB reserved**, leaving headroom on a
15.6 GB card for real-data variation and allocator fragmentation.
Whichever regime is chosen applies to **both** lookbacks, so the lookback
comparison is never confounded by the training method.

`--allow-cpu` runs the whole path off a GPU. It **measures nothing** — host
and device memory are different quantities and no CPU timing resembles a
T4's — and says so in its output; it exists so the code can be verified
before a GPU session is spent on it, which is how the unconditional
`torch.cuda.reset_peak_memory_stats()` call was found, and how the
self-install path above was tested (by uninstalling PyG locally and
watching the probe put it back).

#### 3.4.1 evidence: measured (Kaggle, one T4, 2026-11-10)

All four probes completed, and every window matched what `features-smoke`
recorded. Peaks are **reserved** — what the allocator holds, so what runs
out:

| | Edges | Accounts | Positives | Class weight | Peak reserved | MB/1k edges | Step |
|---|---:|---:|---:|---:|---:|---:|---:|
| L = 24 train | 1,114,921 | 437,073 | 322 | 3,461 | **6.39 GB** | 5.73 | 0.28s |
| L = 48 train | 1,869,370 | 509,993 | 730 | 2,560 | **10.70 GB** | 5.73 | 0.45s |
| L = 24 eval | 654,467 | 346,684 | 514 | 1,272 | 2.71 GB | 4.13 | 0.12s |
| L = 48 eval | 1,137,240 | 354,229 | 1,053 | 1,079 | 4.75 GB | 4.18 | 0.18s |

**Full-batch training fits both lookbacks.** The largest L = 48 window
peaks at 10.70 GB against the 12 GB rule fixed before the run, with 4.9 GB
left on a 15.6 GB card. The 2026-10-10 sampling decision was taken on an
estimate of ~16.6 GB; the measurement is 10.70.

**The real windows are ~25% heavier than the synthetic ones**: 5.73 MB per
1,000 edges against 4.6 from `gpu-check`, which projected 8.6 GB for L = 48
where the truth is 10.70 GB. Still inside the budget, but with
meaningfully less headroom than the projection implied — which is why the
projection was not treated as the answer.

**Inference needs no chunking.** The largest evaluation window scores
unchunked in 0.18s at 4.75 GB, less than half the card.

**Host memory peaked at 14.1 GB**, during the L = 48 feature-spec fit — the
same pooling cost stage 3.3 pays — against 33.7 GB available. The GPU is
not the binding constraint; fitting the spec over 9 or 13 training windows
is the heaviest host step.

**One result needs explaining before training, and changes what 3.4.1 must
decide.** The reported losses are **10,615 at L = 24 and 356,394 at
L = 48** after a single step from random initialisation. A class-weighted
BCE on these windows should start near 1–2. Numbers that size mean the
logits are enormous, and the likely cause is structural rather than a bug
in the probe, which ran the frozen architecture faithfully: **GINEConv
aggregates by sum**, and these windows contain accounts of very high
degree. Summing hundreds or thousands of 64-dimensional messages, three
layers deep, with no normalisation between them, compounds into activations
far outside the range a linear readout can map to sensible logits — and the
largest window, which has the most extreme hub degrees, is 34× worse than
the smaller one, which is the pattern that explanation predicts.

The frozen design specifies GINEConv, 2–3 layers and hidden 64, and says
nothing about normalisation. **3.4.1 therefore has to propose one** — layer
normalisation between convolutions, degree-normalised aggregation, or
another remedy — with the reasoning, as a change to be approved rather than
assumed. Nothing is trained until that is settled: a model whose activations
explode on the busiest windows would train, report numbers, and mean
nothing.

#### 3.4.1 design — **approved 2026-11-10, with four additions**

Approved as proposed: the balanced-mean loss, layer normalisation after
each convolution, sequential training on one GPU with parallelism as a
contingency, one feature spec per lookback fitted once and shared, and
window-major evaluation in a CPU session. Four additions came with the
approval and are part of the design:

1. **`log1p` on the heavy-tailed node counts, inside the GNN only** — the
   root cause of the extreme logits, below.
2. **Early stopping on validation edge-level average precision**, not
   campaign-F1.
3. **One frozen hyperparameter configuration**, as XGBoost had.
4. The parameters below are stated explicitly so nothing is implicit.

Every number is measured unless it says otherwise.

##### 1. The loss scale, and why it was 34× worse at L = 48

The probe reported initial losses of **10,615 (L = 24)** and **356,394
(L = 48)** from random initialisation. Three candidate causes, two of which
the arithmetic rules out:

- **Not the reduction.** It is already `mean`. A `sum` reduction would have
  given ~6.7 × 10¹¹, not 3.6 × 10⁵.
- **Not the class weight.** With `pos_weight = n_neg / n_pos`, the positive
  block's weights sum to `n_pos × pos_weight = n_neg ≈ N`, so after mean
  reduction it contributes ≈ 1, whatever the window. Measured: 322 × 3,461
  = 1,114,600 against N = 1,114,921 (ratio **0.9997**), and 730 × 2,560 =
  1,868,639 against 1,869,370 (**0.9996**). The weighting is self-normalising
  and is not the cause.
- **The logits.** With both of the above neutral, the loss is close to the
  mean |logit| of the mis-signed side, so **logits are of order 10⁴–10⁵**.

Why they get that large: **GINEConv aggregates by sum**, and the inputs are
already extreme. Measured on the 1% sample's largest windows, *after* the
feature spec's standardisation, node features reach **|x| = 110 (L = 24)
and 159 (L = 48)** — hub accounts sit a hundred-plus standard deviations
out, because degree and amount are heavy-tailed and standardising a
heavy-tailed column does not make it bounded. Edge features are well
behaved (max 4.6). Three layers of summing 64-dimensional messages over
high-degree accounts then compound that, with nothing in between to rescale
it. The ratio between the two windows follows: the sample's maximum degree
is 231 at L = 24 and 463 at L = 48, and a cube of that ratio is ~8, in the
same direction as the measured 34× on full data, where the degrees are far
larger.

**Proposed fix, two parts.**

*(a) A balanced-mean loss*, so every window contributes comparably by
construction rather than approximately:

```
L = ½ · mean over positives of BCE  +  ½ · mean over negatives of BCE
```

**How the class weight enters:** each positive carries weight
`1 / (2 · n_pos)` and each negative `1 / (2 · n_neg)`, so the ratio of
per-positive to per-negative weight is exactly **`n_neg / n_pos`** — the
frozen class-weighting principle, unchanged. This is the same objective as
`pos_weight = n_neg/n_pos` under mean reduction, up to the factor
`n_neg / N` measured above at 0.9996–0.9997 and a constant 2 that the
learning rate absorbs. It is adopted not to change the objective but to
make window-invariance exact and the number readable: at initialisation it
is **ln 2 ≈ 0.693** for any window, so a loss that is not ≈ 0.69 on the
first step is a bug rather than a mystery.

*(b) `log1p` on the heavy-tailed node counts, inside the GNN only* —
added on approval, and the root cause rather than a mitigation. The shared
spec standardises **raw** counts, and standardising a heavy-tailed column
does not bound it. The GNN therefore applies `log1p` to `in_degree`,
`out_degree`, `n_counterparties` and `n_currencies` **before** standardising,
with its own statistics fitted on training windows only (the shared spec's
were computed on raw counts and do not describe a transformed column).
`log_in_amount` and `log_out_amount` are already `log1p` in the shared
features and are left alone.

**The shared feature spec is untouched, and so is XGBoost.** A tree splits
identically under any monotone transform of an input, so this changes
nothing for stage 3.3 even in principle, and the stage 3.3 results stand.

Measured on the 1% sample's largest training windows, maximum |x| per
column, shared spec against GNN:

| | Raw max | Shared spec | GNN | |
|---|---:|---:|---:|---|
| `in_degree` | 5 / 7 | 8.4 / 11.6 | **4.0 / 4.7** | log1p |
| `out_degree` | 231 / 457 | 108.4 / 156.6 | **13.7 / 15.3** | log1p |
| `log_in_amount` | 23 / 23 | 4.1 / 4.1 | 4.1 / 4.1 | — |
| `log_out_amount` | 22 / 23 | 3.9 / 4.2 | 3.9 / 4.2 | — |
| `n_counterparties` | 228 / 455 | 109.9 / 158.5 | **40.4 / 42.2** | log1p |
| `n_currencies` | 3 / 7 | 18.0 / 48.3 | **16.1 / 29.8** | log1p |
| **overall** | | **109.9 / 158.5** | **40.4 / 42.2** | |

(L = 24 / L = 48.) Degree improves ~8–10×, and the overall maximum falls
~3–4×. It does **not** bound the inputs: `n_counterparties` still reaches
40, because standardising divides by a standard deviation that a tightly
concentrated bulk makes small, and `n_currencies` barely moves at all since
it takes only a handful of values and standardisation normalises away any
monotone transform of a near-binary column. **That is why LayerNorm is kept
as well rather than instead.**

*(c) Layer normalisation after each GINEConv.* Alternatives considered:

| Option | Why not |
|---|---|
| **LayerNorm per node, after each conv** (recommended) | Degree- and size-independent, no train/test statistics, keeps sum aggregation and so keeps GINEConv's expressiveness. Smallest change that removes the compounding. |
| BatchNorm over nodes (as the original GIN paper) | Its running statistics are fitted on training windows and applied to evaluation windows whose size and degree distribution differ by up to 3×. A train/test mismatch introduced by the fix. |
| Mean instead of sum aggregation | Fixes the scale but discards the injectivity that makes GIN a GIN; a different model, not a normalisation. |
| Clamping logits or shrinking the init | Treats the symptom; the activations still compound. |

The training loop will log **max |logit| and the per-layer activation norm
on the first step of each epoch**, so if the explanation is wrong that is
visible immediately rather than inferred from a loss curve.

##### 2. Memory safety

10.70 GB of 15.6 is a 4.9 GB margin, held across many epochs rather than
one step, so:

- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, set by the runner
  before torch is imported, so the allocator grows a segment instead of
  fragmenting into unusable blocks over hundreds of differently-sized
  windows.
- `torch.cuda.empty_cache()` between windows, and `reset_peak_memory_stats()`
  at each epoch boundary.
- **Peak allocated and reserved logged per epoch**, written into the
  training report, so drift is visible rather than discovered by an OOM in
  hour three.
- **On OOM: fail loudly.** Report the window, its edge count, the epoch and
  the peak, write the partial report, exit non-zero. **Never fall back to
  sampling, smaller batches or chunking silently** — a run that quietly
  changed training regime partway would produce numbers that cannot be
  compared with anything, including themselves.

##### 3. Two GPUs: stagger the expensive part, then parallelise safely

The 14.1 GB host peak is **the feature-spec fit**, not training: it pools
every rule-3 training window's transactions to build vocabularies and
scaler statistics. Two concurrent processes doing that would need ~28 GB of
33.7 before counting the dataframes, which is why naive two-process
parallelism is the risk here.

**Recommended:** fit each lookback's spec **once** in a short step, save it
to disk (it is a small JSON of vocabularies and scaler statistics — the
format `FeatureSpec.save` already writes), and have every training process
**load** it. A training process then holds the dataframe (~3.9 GB) plus one
window's features (~0.25 GB) rather than a 14.1 GB pool, so two processes
fit comfortably and `CUDA_VISIBLE_DEVICES=0` / `=1` can run two seeds at
once.

**But it is probably unnecessary**, which is the more useful finding. At
the measured step times, an epoch is 13 × 0.28s = **3.6s** at L = 24 and
9 × 0.45s = **4.1s** at L = 48. Even at 100 epochs that is under 7 minutes
of compute per model, and the whole 20-model matrix is ~2 hours on **one**
GPU — inside a single 9-hour session. The proposal is therefore: **run
sequentially on one GPU, with the spec pre-fitted and shared**, and keep
two-process parallelism as a contingency if the epoch count turns out much
larger. Parallelism that is not needed is a host-RAM risk taken for
nothing.

##### 4. Train on GPU, evaluate on CPU — and featurise once

Training needs the GPU; evaluation does not. Measured on this laptop (not
Kaggle, so the absolute number will differ), full-window CPU inference runs
at **~1.7 µs per edge** — 0.51s for 300k edges — which puts the largest
evaluation window (1,137,240 edges) at roughly **2 seconds** and all 44
evaluation windows at L = 48 (41.0M edges) at **~70 seconds per model**.
GPU inference is 0.18s for that window, so the GPU buys nothing here worth
a session's quota.

**Evaluation runs window-major, not model-major.** Stage 3.3 re-featurised
every evaluation window for every model, which — at the measured 7s per
million edges — cost roughly **1.2 of its 1.59 hours**. Instead: for each
(lookback, detection time), featurise the window **once**, score it with
**all ten models** at that lookback, and keep only the scores. Scores are
one float per edge per model: 41.0M × 10 × 4 B = **1.6 GB** for L = 48,
against ~14 GB to cache the features themselves. The existing per-model tau
sweep, budgets and paired comparisons then run from cached scores exactly
as they do now.

Estimated evaluation cost: ~5 minutes of featurisation per lookback,
~20 minutes of GNN inference across all 20 models, and the clustering the
tau sweep already pays — call it **under an hour on CPU**, against 1.59
hours for stage 3.3's XGBoost.

##### 5. Everything else

| | Proposed | Why |
|---|---|---|
| **Architecture** | Linear 6→64 + LayerNorm + ReLU, then 3 × GINEConv at 64 each followed by LayerNorm + ReLU, then readout MLP `[h_src, h_dst, edge_features]` → 64 → 1. Dropout 0.0 | The input projection is an implementation choice worth stating: PyG's `GINEConv(edge_dim=…)` projects edge features down to the *node* width to add them to messages, so a first layer at the raw node width would squeeze 55 edge features into 6 dimensions and discard most of the edge information before it was used. Dropout is zero because the model is ~50k parameters and regularisation comes from early stopping. |
| **Optimizer** | Adam, lr 1e-3, **weight decay 0.0**, no schedule | Frozen across variants, lookbacks and seeds for the same reason stage 3.3's hyperparameters were: otherwise a comparison becomes a comparison of tuning effort. With the balanced loss starting at 0.69, 1e-3 is a conventional starting point. Weight decay is zero: at ~50k parameters with early stopping already regularising, a decay term would be one more knob nobody tuned. |
| **Epochs** | Max 100, patience 10, both fixed in advance | At ~4s an epoch the ceiling costs minutes, so it is set by patience, not by budget. Fixed before any full-data training, like everything else here. |
| **Tuning** | **One configuration, never tuned on validation or test** | The condition that makes the GNN-versus-XGBoost comparison a comparison of models. XGBoost got one fixed configuration; so does this. Any later tuning would have to be declared and would change what the comparison means. |
| **Early-stopping metric** | **Validation edge-level average precision (AUPRC)**, computed every epoch | Threshold-free, so it does not depend on a tau that has not been chosen yet, and it is the right summary when positives are rare — at a 0.1% positive rate ROC-AUC flatters almost anything. Campaign-F1 was considered and **rejected**: it needs cluster extraction at several thresholds every epoch, and over 26 validation campaigns it moves in steps of 1/26, so it would stop on noise. Validation *loss* is also rejected: under a 2,500× class weight it is dominated by a few hundred positives and can fall while campaign-level recall does not move. Tau is still chosen **once at the end** on validation campaign-F1 from the model grid, exactly as for XGBoost. |
| **Windows early stopping may see** | The **validation detection split** only, `(Sept 5, Sept 6]` — four times at either lookback | The leakage trap in this sub-stage. Edge-level average precision reads *every* label in a window, and the validation **evaluation horizon** that tau selection uses runs to Sept 8, so it contains detection times inside the test detection split. Selecting epochs on it would be selecting on test-period edges. Tau selection can use that horizon because only validation campaigns' outcomes enter it (rule 2); this cannot. Pinned in `tests/test_gnn.py`. |
| **Checkpoint kept** | The epoch with the best validation campaign-F1, not the last | Standard, and it makes early stopping a selection rather than just a stop. |
| **Window order** | Shuffled each epoch by `numpy.random.default_rng(seed * 1000 + epoch)` | Full-batch means one window per step, so order is the only stochasticity besides initialisation; seeding it per (seed, epoch) keeps a run reproducible and the shuffle independent across seeds. |
| **Seed control** | `torch.manual_seed`, `torch.cuda.manual_seed_all`, `numpy` and Python seeds, all from the run seed; `CUBLAS_WORKSPACE_CONFIG=:4096:8` and `torch.use_deterministic_algorithms(True)` **attempted** and the result recorded | Honest limit: GPU scatter accumulates in nondeterministic order and floating-point addition is not associative, so if PyG's kernel has no deterministic variant the call raises and determinism is reported as unavailable rather than claimed. Two mitigations make this acceptable: the five seeds' spread is reported and will dwarf last-bit drift, and **evaluation is exactly reproducible regardless**, because it runs from saved weights. |
| **Resumability** | Each finished (variant, lookback, seed) saved to `/kaggle/working/models/gnn/<variant>_L<L>_s<seed>/` immediately; on restart, existing models are skipped. `evaluate` writes a partial report per configuration | An interrupted session loses at most the model in flight. Evaluation runs in a later CPU session from the saved models, so the two halves never have to fit in one session. |

##### Estimated cost of the full run

| | Estimate | Basis |
|---|---|---|
| Training, 20 models | **~2 h GPU**, one session | 3.6s/epoch (L = 24) and 4.1s (L = 48) measured × up to 100 epochs, + ~1 min per model of setup |
| Featurising training windows | ~2 min per lookback, cached in ~2 GB host RAM and reused across all epochs and seeds | 7s per million edges measured; without the cache, re-featurising each epoch would cost 70s against 4s of compute and would dominate training by ~20× |
| Evaluation, 20 models | **< 1 h CPU**, separate session | ~1.7 µs/edge inference + window-major featurisation, against stage 3.3's 1.59 h |

Both halves fit single sessions with room, and the GPU session is the only
one spending quota.

#### 3.4.2 implementation — done

`models/gnn.py`, `tests/test_gnn.py` (25 tests), and the
`train-gnn` / `evaluate-gnn` subcommands. `torch` and `torch_geometric` are
in `requirements.txt`, unpinned, because the Kaggle GPU image ships its own
CUDA-matched torch and the GPU subcommands install PyG themselves.

**The scorer has the same interface as the XGBoost scorer** —
`scorer(window_transactions, t) → one probability per transaction in row
order` — so `evaluation.evaluate_split`, `select_tau`, the budgets and the
paired comparisons are the *same code* for both models, with no
model-specific path. `score_graph` exists beside it so a caller evaluating
several models can build each window once; the five seeds of a variant
consume byte-identical graphs.

**Resumability.** Each finished model is saved immediately under
`models/gnn/<variant>_L<L>_s<seed>/` and skipped on a restart;
`is_trained` requires **all four** files, so a run interrupted mid-save is
retrained rather than skipped and then loaded broken. The feature spec and
node preprocessor are fitted once per lookback into `models/gnn/spec_L<L>/`
and reused. `evaluate-gnn` writes a partial report after every
configuration and can run in a later session from the saved models.

**Tests** cover the things that would quietly invalidate a result: that a
window graph contains no edge at or after `t` (a transaction stamped
exactly `t` is added to the data and the graph does not grow); that early
stopping never sees a test detection time; that no account, bank or
campaign name reaches the inputs and no parameter is account-vocabulary
sized; that scores line up positionally with the window's rows and number
`E` rather than the doubled `2E`; that the balanced loss is `ln 2` at
initialisation for a 100-edge and a 100,000-edge window alike and that its
per-sample weight ratio is exactly `n_neg / n_pos`, checked through the
gradients; that average precision matches hand-computed values; that the
no-format variant drops exactly the `fmt_*` columns including
`fmt___other__` and changes nothing else; and that a saved model reloads to
identical scores.

**Local CPU smoke run on the real 1% sample — development numbers only.**
The 1% background makes separation artificially easy; nothing here is a
result. L = 24, full variant, seed 0: the loss starts near `ln 2` and falls
to 0.06, validation average precision reaches **0.94**, early stopping fires
at epoch 31 having peaked at 21, and **`max |logit|` stays around 10** —
against the 10⁴–10⁵ the unnormalised probe implied, which is the `log1p`
and LayerNorm working. Evaluation then gives test recall 0.786 at tau 0.99
(interior), 0.957 of the oracle, and 0.0h paired against the ceiling.
Training took 94s and evaluation 25s on a laptop CPU.

Two measurements worth carrying into 3.4.3: featurisation costs ~40 µs per
edge and a forward pass ~9 µs on these small windows, so **featurising
dominates** — which is what window-major evaluation exists to amortise, and
why the graph is built once per (window, variant) rather than once per
model. On the full data's far larger windows both per-edge costs fall
sharply.

#### 3.4.3 quick check — done, provisional, one seed

One model on the full data: L = 24, the full variant, seed 0. GPU training
in one session, CPU evaluation in another, both exit 0 (Kaggle, commit
`8d8929c`). Evidence: `docs/reference/train_gnn.{md,csv,json}`,
`evaluate_gnn.{md,csv,json}` and the four companion CSVs.

**Training behaved as designed.**

| | Measured | Expected, and what it tells us |
|---|---|---|
| First epoch's loss | ~0.69 | `ln 2`, which the balanced-mean loss gives for any window whatever its class ratio. The loss scale is right. |
| `max \|logit\|` | 1.2 → 14 over training | Single and low double digits, against the 10⁴–10⁵ the unnormalised probe implied. `log1p` on the node counts plus LayerNorm hold on the full data, not only on the sample. |
| Peak GPU memory | **7.43 GB, flat across epochs** | One window at a time: the graphs are cached on the **host** (5.92 GB there) and moved to the device per step. The probe measured 6.39 GB for the largest L = 24 window forward+backward, and training adds the optimizer state and the fragmentation of cycling windows of different sizes, so 16% above it is the expected direction and size. Flat is the part that matters: no epoch-over-epoch climb, so nothing leaks. Half of one 15.6 GB card. |
| Epoch time | ~7s | 13 full-batch steps. |
| Early stopping | best epoch 45 (val AP 0.4189), 56 epochs run | Patience 10, fired as designed. |
| Whole model | **463.4s** | ~95s to featurise and cache the 17 window graphs on the host, then ~7s an epoch. This, not the epoch time, is what sizes the full run. |
| Feature-spec + node-preprocessor fit | 54.4s, host peak 10.6 GB | Once per lookback, shared by every variant and seed. The probe measured 14.1 GB for the L = 48 fit; both are far inside the notebook's 33.7 GB. |
| Determinism | `deterministic: true` | `use_deterministic_algorithms` took effect, so the run is reproducible from the seed. |

**Validation average precision is 0.419 on the full data against 0.94 on
the 1% sample.** That is not a regression — it is the positive rate. The
sample keeps every laundering edge and 1% of the background, so positives
are ~6% of its edges against 0.102% on the full data, and average precision
is bounded below by the positive rate. The sample's 0.94 was never
comparable to anything, which is why no sample number is a bar.

##### The result, and what it does and does not say

L = 24, seed 0, test split, against the stage 3.3 XGBoost at the same
lookback and seed. **Provisional: one seed, one lookback, one variant.**

| | GNN | XGBoost | |
|---|---:|---:|---|
| Chosen tau (validation campaign-F1) | 0.995 | 0.99 | both interior to the grid |
| Test recall (`all`) | 0.661 (37/56) | 0.661 | identical |
| Share of the oracle ceiling | 0.804 | 0.804 | identical |
| **Test false alarms per day** | **33.3** | **3.4** | **~10× apart** |
| Best validation campaign-F1 | 0.418 | 0.543 | the quantity tau selection maximises |
| Validation recall at ~4 FA/day | 0.231 (tau 0.999) | 0.423 (tau 0.99) | at a comparable alert volume |
| Paired earliness vs the oracle | 0.0h, CI includes zero | 0.0h, CI includes zero | on every split |

**"Equal recall" is not the finding.** The two models reach the same test
recall at alert volumes an order of magnitude apart, and matching a
detector's recall while raising ten times as many alerts is worse, not
equal. The comparable readings all favour XGBoost: the validation
campaign-F1 that tau selection actually maximises (0.418 against 0.543),
and validation recall at a matched ~4 alerts a day (0.231 against 0.423).
On this one configuration the GNN is **behind**, and the honest summary is
that it is behind by roughly a factor of two in recall at a comparable
alert volume.

Three limits on even that statement:

1. **One seed, one lookback, one variant.** Stage 3.3 found no-format
   recall varying 5× more across seeds than the full variant's, so a single
   seed is not a measurement of a model.
2. **The alert volumes were not matched by the evaluation.** Both numbers
   above come from tau chosen by validation campaign-F1, which optimises F1
   and not a budget. The budget comparison is the fair one and did not
   exist in `evaluate-gnn` until now — see below.
3. **There is still no direct GNN-versus-XGBoost paired comparison.** Both
   "0.0h" rows above are each model against *the oracle*, and rule 3
   forbids inferring an A-versus-B difference from `A vs C` and `B vs C`.
   The earliness question between these two models is, as of this run,
   **untested** — not answered, and not answered either way.

##### The GNN is not being tuned to close this gap

**Equal tuning effort stands.** The GNN has one hyperparameter
configuration, frozen before any full-data training, exactly as XGBoost
does. A result that reflects how much search each model received is not a
result about models, and the asymmetry would be invisible in the final
table. So nothing here is widened, deepened, re-weighted or
re-scheduled because the number came out low.

The only thing that justifies changing the model is a **demonstrated bug**:
a specific, named defect with evidence that it is wrong, not an
underwhelming metric. "It could probably do better with more layers" is not
a bug. The diagnostics added below exist to *find* such a defect if there is
one, and to characterise the gap honestly if there is not.

#### 3.4.3 follow-up: four evaluation gaps closed

The quick check exposed four gaps in what the evaluation reported, not in
what the models do. No model changed, nothing was tuned, and no frozen
definition moved.

**1. Alert budgets, which the frozen design requires.** `evaluate-gnn` now
evaluates every model at 10, 50 and 100 false alarms a day, with the tau for
each budget chosen on **validation** from the same curve the F1 tau comes
from, so no test information enters the operating point. This is the fair
head-to-head: two models' F1-chosen points need not alert at comparable
rates, and at 33 against 3 alerts a day they do not.

**2. A direct model-versus-model paired comparison — and the records it
needs.** Rule 3 requires A and B be compared to each other. That needs both
models' per-campaign detection times at a matched seed, lookback and
operating point, and **stage 3.3 saved none of them**: its files hold
summaries, tau curves, budget rows and its own paired comparisons against
the oracle, but not one row per campaign. The campaign-level records existed
only inside the running process.

So from now on **every evaluation writes them** — `evaluate_outcomes.csv`
and `evaluate_gnn_outcomes.csv`, one row per campaign per operating point —
and a new `compare-models` subcommand reads two such files and nothing else:
no model, no features, no transactions. It pairs on evaluation split,
lookback, seed, operating point and ablation arm, reports earliness over
the campaigns both detect with a bootstrap CI, reports coverage each way by
campaign id, and refuses to run if two detectors ever collapse into one key.
Because it reads files, the comparison can run in a cheap CPU session long
after the runs, and the same command serves every Phase 4+
federated-versus-centralized comparison.

Stage 3.3's records are **regenerated by re-running `evaluate`, not by
retraining**: CPU only, 1.59 hours measured, and the 20 boosters are
unchanged. If the stage 3.3 training output no longer exists, retraining
them is a further 1.44 measured CPU hours — still no GPU.

**3. Two diagnostics that select nothing.** Both answer "where does the
difference live", and neither chooses a tau, stops a model or appears in a
headline.

- **Edge-level average precision**, over the raw scores before any
  threshold or clustering, computed for both models on the **same four
  validation-detection-split windows** the GNN early-stops on, and on each
  evaluation horizon. If the campaign-level gap shows up here, the
  difference is in how the edges are ranked; if it does not, the difference
  is in how the scores survive thresholding and connected-component
  extraction. The GNN's early stopping and this diagnostic call **one**
  function, so the two numbers cannot drift apart.
- **The size distribution of false-alarm clusters**, in accounts, at each
  operating point. A hundred three-account components is not the same alert
  load as a hundred forty-account ones, so "the same false alarms per day"
  is not necessarily the same work.

**4. The quick-check numbers are recorded as provisional**, which is the
section above.

What this cost in code: `evaluation/edge_metrics.py` and
`evaluation/compare.py` (both model-agnostic), per-campaign records and
cluster-size rows in `evaluate.py`, the budget loop and the two diagnostics
in both `evaluate` and `evaluate-gnn`, and the `compare-models` subcommand.
`tests/test_compare_models.py` adds 22 tests. The three that matter are the
ones whose failure would be invisible: that a record survives a CSV round
trip with `detected` intact (the string `"False"` is truthy, so a careless
parse reports every campaign detected and a recall of 1.0 — checked through
a file read as text, because pandas usually infers a real boolean column and
would hide it); that a comparison run from two files is identical to the
same comparison in process, so rule 3 holds across sessions; and that two
variants tagged into one key are **refused** rather than silently mixed into
one paired set. Each was confirmed to fail when the guard is removed.

Verified end to end on the real 1% sample — development numbers only: train
and evaluate both models at L = 24 seed 0, then `compare-models`, which
pairs all four operating points on both splits, reports coverage each way
(the GNN finds 2 campaigns XGBoost misses at the 50/day budget, and
1-for-1 at the F1 point), and produces the edge-AP and cluster-shape tables.
On the sample the GNN's `val_detection` edge AP is 0.9406 — **the same
number training reported as its best epoch's validation AP**, which is the
check that the diagnostic computes the quantity early stopping used.

#### 3.4.4 the full-run plan — executed as written

*(The plan as approved, kept for the record; the measured outcome is in
§[the full run](#344-the-full-run--done) below. The three sessions ran as
described and all exited 0.)*

Two variants × two lookbacks × five seeds = **20 GNN models**, plus the
XGBoost baseline, which has to be **retrained**: stage 3.3 ran in an
interactive session, so its `/kaggle/working` was discarded and the 20
boosters no longer exist. Three sessions — two GPU, one CPU. The cells are
§5k of `backend/scripts/kaggle/run_on_kaggle.md`.

**GPU, training.** Measured on the 3.4.3 quick check: pipeline build 30.6s,
feature-spec and node-preprocessor fit 54.4s, then **463.4s for one model
of 56 epochs** — which decomposes into ~95s to featurise and cache the 17
window graphs on the host plus ~7s an epoch. Peak reserved GPU memory
7,432 MB, flat. L = 48 has 9 training windows against 13, each about twice
the edges, so ~1.4× the edges an epoch.

| | Per model | Ten models | At the 100-epoch cap |
|---|---:|---:|---:|
| L = 24 | ~8.1 min (measured) | **~1.4 h** | ~2.2 h |
| L = 48 | ~11.4 min (×1.4) | **~1.9 h** | ~3.1 h |

Both fit a 9-hour session with hours to spare. The feature spec is fitted
**once per lookback** and shared by all ten models, because that is the
expensive step — 14.1 GB of host RAM at L = 48, 10.6 GB measured at L = 24,
against the notebook's 33.7 GB. The window graphs are rebuilt per model,
which costs ~16 minutes across ten models and is the one thing here worth
optimising later.

**One GPU session per lookback**, not one for both. Both would fit the 9
hours on these numbers, but a finished model is skipped on restart, so
splitting means a lost session costs at most the model in flight rather than
the lookback — and it does not spend the whole estimate in one place against
a weekly quota. The only thing the single session saves is one pipeline
build.

**The tightest point of the stage is L = 48's GPU memory.** The probe
measured 10.70 GB reserved for the largest L = 48 window; training added
1.16× at L = 24 (7.43 against the probe's 6.39), so expect **~12.4 GB of a
15.6 GB card**, about 80%. It is expected to fit, it is extrapolated rather
than measured, and the failure mode is explicit: on out-of-memory
`train-gnn` reports the window, epoch and peak, writes a partial report and
exits 4, with no silent fall back to sampling or chunking.

**CPU, everything else — one 12-hour session, in commit mode.** Measured on
the quick check at L = 24 over 24 windows and 11.17M edges: 92.6s to
featurise them once (8.28 µs/edge) and 56.4s for one model's forward passes
(5.08 µs/edge), with tau selection over the 16-value grid at 37.3s a model.

| Step | L = 24 | L = 48 (≈2× the edges) | Basis |
|---|---:|---:|---|
| Featurise, once per variant | ~3 min | ~6 min | measured |
| Forward passes, 10 models | ~9 min | ~19 min | measured |
| Tau selection, 10 models | ~6 min | ~12 min | measured |
| Evaluate: 3 splits × 4 operating points × 10 models | ~15–60 min | ~30–120 min | measured at the F1 tau; the range is the risk below |
| **`evaluate-gnn`** | **~35–80 min** | **~70–160 min** | |
| `train` (XGBoost, 20 boosters) | — | — | **1.44 h measured** |
| `evaluate` (XGBoost, writes the records) | — | — | **1.59 h measured** |
| `compare-models` | — | — | under a minute; it reads two CSVs |

**~4.8–7.1 hours in total**, inside a 12-hour session, so 5–7 hours of
margin. It runs in **commit mode** ("Save & Run All") rather than
interactively, which is also what cost stage 3.3 its models.

**The retrain doubles as a regression check.** Same seeds, same code, same
data, so the re-evaluated numbers must reproduce the recorded stage 3.3
results — the full model at L = 48 with test recall **0.679** and **0.760**
of the ceiling, and no tau at a grid edge. If they do not, something changed
that should not have, and that is worth more than the comparison it was run
for.

**The one real risk, named.** Clustering cost scales with the edges kept, so
a *low* budget tau is the expensive case: at L = 24 on test, stage 3.3 spent
194s on a single model at its 10/day tau against 3.7s at its F1 tau, a 50×
spread. The GNN alerts more freely at its F1 tau, so its 10/day tau will be
*higher* and cheaper — but its 50 and 100/day taus will be lower and dearer,
and they are new work no measurement covers. The upper end of each range
above assumes every budget behaves like stage 3.3's worst case. Nothing
silently degrades if it is slow: `evaluate-gnn` writes a partial report
after every configuration, and because the session saves its own output, a
later CPU session can attach it and finish from the saved models — no GPU,
no retraining.

**Sequence.**

1. **GPU session A1:** `train-gnn --lookbacks 24` — ten models. Save the
   output.
2. **GPU session A2:** `train-gnn --lookbacks 48` — ten models. Save the
   output.
3. **CPU session B, commit mode**, with A1's and A2's outputs attached as
   inputs. In order: locate both `models/gnn` trees under `/kaggle/input`
   with `find` and copy them into one directory, asserting 20 models and
   both specs are present — a one-minute check that fails before hours are
   spent; then `train`; then `evaluate`; then `evaluate-gnn`; then
   `compare-models`. XGBoost goes first because its cost is known to within
   a percent, which leaves the whole remaining margin for the one uncertain
   step.
4. **Stage 3.4.5**, the Phase 3 gate report, is written from session B's
   output — by paired comparisons only, per lookback, per seed, at the
   F1-chosen taus and at every budget, with coverage reported separately. It
   needs no further session.

#### 3.4.4 the full run — done

**Run:** three Kaggle sessions as planned — two GPU (one per lookback, ten
models each) and one CPU session in commit mode that retrained the 20
XGBoost boosters, evaluated all 40 models and ran `compare-models`. All exit
0, no tau at a grid edge (the chosen taus span 0.95–0.999 against a grid top
of 0.9999). The `models/` trees were not kept; every number below comes from
the committed reports in `docs/reference/`.

**The stage 3.3 retrain is a clean regression pass.** This was the point of
retraining rather than the comparison it was run for, so it is reported
first. Test split, `all` subset, mean [min, max] over seeds 0–4:

| Variant | L | Recorded in stage 3.3 | Re-run 2026-11-14 | Seed sd |
|---|---:|---|---|---:|
| `xgboost_centralized` | 24 | 0.654 [0.643, 0.661], 0.796 of ceiling, 3.8 FA/day | **0.654 [0.643, 0.661], 0.796, 3.79** | 0.009 |
| `xgboost_centralized` | 48 | 0.679 (5-seed mean; range 0.661-0.696), 0.760 of ceiling, 10.5 FA/day | **0.679 (5-seed mean; range 0.661-0.696), 0.760, 10.53** | 0.016 |
| `xgboost_centralized_no_format` | 24 | 0.479 [0.393, 0.554], 0.583, 4.2 FA/day | **0.479 [0.393, 0.554], 0.583, 4.17** | 0.052 |
| `xgboost_centralized_no_format` | 48 | 0.532 [0.500, 0.571], 0.596, 8.6 FA/day | **0.532 [0.500, 0.571], 0.596, 8.55** | 0.026 |

Every figure reproduces to three decimal places, including the min and max
across seeds and the five-fold seed-noise difference between the variants.
The boosters are a deterministic function of the seeds, the code and the
data, and that is now demonstrated rather than assumed.

**The GNN, five seeds, at the F1 operating point.** Test split, `all`
subset:

| Model | L | Recall | vs ceiling | FA/day | Median lead | Seed sd |
|---|---:|---:|---:|---:|---:|---:|
| `xgboost_centralized` | 24 | 0.654 | 0.796 | **3.8** | 67.2h | 0.009 |
| `gnn_centralized` | 24 | **0.661** | 0.804 | **20.3** | 69.1h | 0.046 |
| `xgboost_centralized` | 48 | **0.679** | 0.760 | **10.5** | 68.2h | 0.016 |
| `gnn_centralized` | 48 | 0.636 | 0.712 | **34.2** | 61.7h | 0.065 |
| `gnn_centralized_no_format` | 24 | 0.386 | 0.470 | 20.6 | 61.3h | 0.045 |
| `gnn_centralized_no_format` | 48 | 0.418 | 0.468 | 74.4 | 56.8h | **0.181** |

The one-seed quick check's reading survives five seeds: at L = 24 the GNN's
recall is statistically indistinguishable from XGBoost's (0.661 against
0.654, well inside the seed spread) **at more than five times the alert
volume**, and at L = 48 it is behind on both. It is also markedly noisier —
seed sd 0.046–0.065 against the baseline's 0.009–0.016, and **0.181** for
no-format at L = 48, where one seed collapses to 0.143 recall.

**At a matched alert budget, the gap is unambiguous.** Recall at 10 false
alarms a day, tau chosen on validation, test split, mean over five seeds:

| Model | L = 24 | L = 48 |
|---|---:|---:|
| `xgboost_centralized` | **0.654** | 0.479 |
| `gnn_centralized` | **0.525** | 0.475 |
| `xgboost_centralized_no_format` | 0.511 | 0.443 |
| `gnn_centralized_no_format` | **0.032** | 0.082 |

**The no-format GNN effectively cannot operate at 10 alarms a day.** At
L = 24 it produces **zero clusters in all five seeds** at that budget — there
is no threshold on the frozen grid at which it alerts inside the budget and
still detects anything. At L = 48 two of five seeds are likewise zero and a
third yields one or two clusters. Its 0.032 mean recall is not a weak
detector; it is mostly a detector that has been switched off by its own
threshold. The XGBoost ablation at the same budget reaches 0.511.

**Earliness is not where the two differ.** The direct paired comparison
(rule 3: GNN against XGBoost, never each against the oracle) gives a median
difference of **0.0h with a CI containing zero in every seed** at the F1
point, and at the 10/day budget every CI also touches or contains zero. No
earliness difference is demonstrated in either direction. What differs is
**coverage**: at 10/day on test at L = 24, seed 0, XGBoost detects 13
campaigns the GNN misses while the GNN detects 1 that XGBoost misses.

#### 3.4.5 the gate report — why the GNN loses at extraction, not at ranking

The campaign-level number is the product of two stages — rank the edges,
then threshold and extract connected components — and a single recall figure
cannot say which one costs the GNN its performance. The two diagnostics added
after the quick check answer it, and they point the same way.

**The edge ranking is near-equal at L = 24.** Edge-level average precision
over the raw scores, before any threshold or clustering, full variant, mean
over five seeds:

| Window set | L | XGBoost | GNN | Difference |
|---|---:|---:|---:|---:|
| test | 24 | **0.394** | 0.392 | −0.002 |
| `val_detection` (the 4 windows the GNN early-stops on) | 24 | 0.425 | **0.435** | **+0.010** |
| test | 48 | **0.387** | 0.350 | −0.037 |
| `val_detection` | 48 | **0.501** | 0.439 | −0.062 |

At L = 24 the two models rank edges equally well, and on the four
validation-detection windows the GNN early-stops on it ranks **slightly
better**. Yet its campaign recall at 10 FA/day there is 0.525 against 0.654.
**The ranking is not the problem at L = 24; what happens after the threshold
is.** (At L = 48 the GNN is genuinely behind on ranking too, −0.037, which is
a separate and simpler deficit.)

**The mechanism is the shape of the false alarms.** From
`false_alarm_cluster_shape` in `compare_models.json`, at the F1 operating
point on test, L = 24, seed 0:

| | Clusters | Median accounts | Mean | Max | Size distribution |
|---|---:|---:|---:|---:|---|
| XGBoost | **16** | 3 | **3.00** | **3** | 16 × 3 accounts, nothing larger |
| GNN | **158** | 3 | **3.20** | **6** | 132 × 3, 22 × 4, 3 × 5, 1 × 6–10 |

XGBoost's false alarms are *all exactly three accounts* — the smallest
component the extraction rule will emit, i.e. the minimum accident. The
GNN's are ten times as numerous and systematically larger.

**Why:** message passing **correlates the scores of adjacent edges**. A
GNN's high scores therefore arrive in connected neighbourhoods and readily
form spurious connected components, while XGBoost scores each transaction
independently, so its high scores are scattered and rarely form a connected
triple by chance. Under connected-component extraction, the very property
that is supposed to help a graph model — neighbourhood information flowing
along edges — works against it. The model pays for each false neighbourhood
in alert volume, which forces its budget tau higher, which costs it the
campaigns it would otherwise have found.

**This is a finding, not a defect to fix.** The GNN is **not** tuned in
response and the extraction rule is **not** changed: both were frozen before
any full-data training, and altering either now would make the comparison a
record of which model received more attention. The result stands as measured.
See §[future phases](#future-phases) for the follow-up this suggests — an
extraction rule less sensitive to score correlation, or per-neighbourhood
score calibration — which is further work, not a correction to this result.

Evidence: `docs/reference/compare_models.{md,json}`,
`compare_models_edge_ap.csv`, `compare_models_clusters.csv`,
`compare_models_paired.csv`, `compare_models_coverage.csv`, and the
per-campaign records in `evaluate_outcomes.csv` / `evaluate_gnn_outcomes.csv`.

#### Development checks on the 1% sample

**These are development checks, not results.** They exist to show the code
runs end to end and produces coherent numbers; none of them is evidence
about the method. The sample keeps every campaign transaction and thins the
background to 1%, which leaves a **5.99% laundering rate against the full
data's 0.102%** — separation is artificially easy, false alarms are
artificially scarce, and any threshold chosen against them is meaningless
at full scale. **No number here is a bar for stage 3.4 and none should be
quoted as a finding.** The real numbers come from the Kaggle run.

L = 24, test split, seeds 0–1, for illustration of the shape only:

| Variant | Recall (`all`) | vs ceiling | Median lead | FA/day |
|---|---:|---:|---:|---:|
| `xgboost_centralized` | 0.777 [0.768, 0.786] | 0.946 | 74.8h | 5.3 |
| `xgboost_centralized_no_format` | 0.714 [0.714, 0.714] | 0.870 | 73.8h | 5.0 |
| oracle (the ceiling) | 0.821 | 1.000 | 74.7h | 1.3 |

What these checks confirm about the *implementation*, with no claim about
the method:

- The pipeline runs: tau is chosen on validation from the model grid (0.3
  and 0.7 at the two seeds — interior, so no stop), all four subsets are
  reported, and the budgets, the ablation and the paired comparisons all
  produce output.
- The paired machinery behaves as designed: against the ceiling and across
  the ablation, the lead-time difference is 0.0h with CI [0.0, 0.0], and
  neither model ever detects a campaign its comparator misses. On a
  6-hourly grid that is the expected shape — the first detection time at
  which a campaign is matchable is the same for any detector that scores
  those edges above tau, so what differs between detectors is *whether*
  they fire, not *when*. Whether that holds on the full data is an open
  question.
- The ablation bites: dropping the format columns costs recall on the
  sample and redistributes importance across structural features
  (`self_transfer`, node degrees, counterparty and currency counts) instead
  of one dominant column. Both effects need the full data to mean anything.

### Recall against the ceiling

**Frozen 2026-10-17.** The oracle reaches 0.821 (L = 24) / 0.893 (L = 48)
on test, so a model's recall measured against 1.0 is measured against a
denominator that includes campaigns the laundering edges alone cannot
yield. Every scorer and model is therefore reported two extra ways:

- **`oracle_reachable`**, a fourth test subset: the campaigns the oracle
  detects at that lookback and split. Reported alongside `all`,
  `fully_observed` and `no_shared_accounts`, never instead of them.
- **`recall_relative_to_ceiling`**, the recall as a fraction of the
  oracle's recall on the same subset. A model at 0.60 against an 0.80
  ceiling is at 0.75 of what was achievable, and saying 0.60 understates
  it. **It is never clamped and can exceed 1**, because the ceiling is not
  strict — see §[Oracle ceiling](#oracle-ceiling). On `oracle_reachable` it
  is bounded by 1, but only because that subset counts reachable campaigns
  alone; a detection outside the reachable set appears as `all` detections
  exceeding `oracle_reachable` detections.

Both are reported; neither replaces absolute recall, because the absolute
number is what says how much of the problem remains unsolved. The subset is
not a property of a campaign, so `evaluation.summarize` requires the
oracle's detected ids to compute it and **raises rather than silently
falling back to every campaign** — a quiet fallback would divide by the
wrong denominator and overstate a model.

**Phase 5 will report both.** The visibility sweep's headline numbers are
given on `all` *and* on `oracle_reachable`. The reason is specific to that
experiment: the structurally disconnected campaigns below are concentrated
in the fragmentable group, and their own laundering edges cannot form a
matchable cluster in any condition at any visibility level. Left in the denominator they add the same dead
weight to all four conditions, compressing the differences the experiment
exists to measure; removed, the dose-response curve is read over campaigns
that could actually respond. Both are reported because the `all` number is
the one an institution would experience.

### Why the oracle misses campaigns

The oracle has perfect information, so a miss is never a scoring failure.
`kaggle_runner.py oracle-diagnose` classifies every missed `eval_ok`
campaign into one of four reasons, and changes nothing about the matching
rule:

| Reason | Meaning | What it implies |
|---|---|---|
| `structurally_disconnected` | pool **every** one of its own edges before the deadline, with no window at all, and its largest connected set of accounts is still under 3 | **no lookback can ever detect it.** The evidence does not exist in the graph; this is a property of the campaign, and the hard floor under the ceiling |
| `slow` | pooled, its own edges do connect 3+ accounts, but never inside a single window before the deadline | reachable in principle: a longer L may find it, and the reported largest transaction gap says whether it could |
| `purity_failure` | a 3+ fragment did form, but the cluster it sat in was under half the campaign's own accounts | the campaign was merged into something bigger — the report names whether that was other campaigns, unassigned laundering, or both |
| `late_only` | a matching cluster existed, but only after the deadline | censoring, not sparsity. A campaign whose transactions are an hour apart can still land here if its deadline precedes the first window that can see it |
| `unexplained` | none of the above | would mean the diagnosis and the evaluation disagree, and is reported loudly rather than bucketed away |

Precedence is deliberate and frozen: **`purity_failure` → `late_only` →
`structurally_disconnected` → `slow`**, so the most specific explanation
wins. A censored campaign is never mislabelled as sparse, which would send a
reader hunting for a longer lookback when the problem is the deadline; and a
campaign whose evidence never connects at all is never mislabelled as slow,
which would suggest a longer lookback could rescue it when nothing can.

`structurally_disconnected` and `slow` were a single reason,
`temporal_sparsity`, until 2026-10-17. They were separated because they
imply opposite actions, and pooling them hid which of the two the ceiling
was actually made of.

**Measured on the full data, Kaggle, commit `eacb6d3`** (before the split
was implemented, so these are the pooled counts):

| L | `structurally_disconnected` + `slow` | `late_only` | `purity_failure` | Total misses |
|---|---:|---:|---:|---:|
| 24 | 36 | 2 | 0 | 38 |
| 48 | 30 | 1 | 1 | 32 |

Per split at L = 24: val 7, test 8, stress 21 pooled-sparsity misses; at
L = 48: val 6, test 5, stress 19. **Purity failures are negligible** — one
case in 70 misses across both lookbacks — which is why the matching rule
stays frozen; there is no evidence that the 50% condition is costing
anything.

**The split itself, measured on the real 1% sample** (test split; the
full-data split awaits the next Kaggle run):

| L | `structurally_disconnected` | `slow` | `late_only` | Total |
|---|---:|---:|---:|---:|
| 24 | 5 | 3 | 2 | 10 |
| 48 | 5 | 0 | 1 | 6 |

All 10 structurally disconnected cases across both lookbacks are
**BIPARTITE** and all are in the `fragmentable` group. Two things follow.
First, the count does not move with L — 5 at both lookbacks — exactly as the
definition requires, since no lookback can help. Second, the 4 campaigns
L = 48 rescues are precisely the 3 `slow` ones plus 1 `late_only`, which is
the mechanism behind its higher recall, now named rather than inferred.

The sample is trustworthy for this one comparison because `make_sample`
keeps **every** campaign transaction and thins only the background, and the
sample reproduces the full-data test outcomes exactly: 56 campaigns, 46
detected at L = 24 and 50 at L = 48, the same 4 rescued ids, and the same
pooled sparsity totals (5 + 3 = 8, 5 + 0 = 5). It is **not** trustworthy for
false-alarm rates or anything involving the background, which is 1% of it.

The command also characterises the oracle's **false alarms** (1–6 per day on
the full data). Since the oracle keeps only laundering edges, every cluster
it forms is real laundering; a false alarm is therefore laundering that the
matching rule could not attribute to a campaign of the split being scored
and that was not majority-unassigned either.

**Which of the rule's two conditions failed is now reported separately**,
with counts. The rule requires *purity* (≥ 50% of the **cluster's** accounts
belong to one campaign) **and** *coverage* (≥ 3 of that **campaign's**
accounts are in the cluster), and a single "best overlap" number cannot say
which bound was binding. The earlier summary line read "best overlap 0.667
(below the 0.5 the rule requires)", which contradicts itself: 0.667 is above
0.5. Those clusters had passed purity and failed coverage. Each condition is
now checked against its own threshold and the binding one named:

| `fails` | Meaning |
|---|---|
| `coverage` | pure enough, but holds under 3 of the campaign's accounts |
| `purity` | holds 3+ of the campaign's accounts, but is too diluted by others |
| `both` | neither condition met by any campaign it touches |
| `no_campaign_accounts` | touches no campaign account at all: unattributable laundering |

**On the real 1% sample** (test, L = 24; the background is thinned, so the
*rate* is not full-data, but the mix is informative): of 22 sampled
clusters, **21 fail coverage and 1 fails purity**, median best purity 0.667
against a 0.50 threshold and median best coverage 2 accounts against a
threshold of 3. The oracle's false alarms are therefore almost entirely
*fragments of real campaigns that are too small to claim*, not clusters
polluted by unrelated traffic — a different problem from the one the old
wording implied, and one the three-account floor creates by design.

### Alert-budget metrics (frozen 2026-10-15)

Recall alone can be bought by alerting more. On the full data the random
scorer reached **0.27 recall at L = 48 while raising about 47,000 false
alarms per day** — a detector no analyst could use, scoring a recall a
reader might mistake for signal. So alongside the primary metrics, every
scorer and model also reports:

- **campaign recall and median lead time at false-alarm budgets of 10, 50
  and 100 per day**, taking the *lowest* tau whose validation alarm rate
  stays inside the budget — within a fixed budget the most sensitive
  detector is the one worth having;
- the **full recall vs false-alarms-per-day curve**, saved for plotting.

A budget unreachable on the tau grid is reported as unreachable, with the
cheapest rate the grid achieves, rather than silently falling back to a
threshold that breaks it. Campaign-F1 on validation remains the **primary**
tau rule; the budget figures are reported alongside it, not instead of it.

### Sanity scorer results (stage 3.2, synthetic data)

The oracle and random scorers exist to validate the evaluation code before
any model is built. Run on a **seeded synthetic dataset** (120 campaigns,
300k transactions, 0.37% laundering) because the 1% research sample has not
been downloaded locally — so these numbers check the code, and are **not
results**. `scripts/run_sanity_scorers.py` reproduces them; the full-data
version runs on Kaggle in stage 3.3.

| Split | Scorer | Campaigns | Recall | Precision | False alarms/day | Other-split hits | Ambiguous | Median lead | Frac observed |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| val | oracle | 14 | 1.00 | 1.00 | 0 | 160 | 1 | 32.9h | 0.40 |
| val | random | 14 | 0.00 | 0.00 | 971 | 0 | 9 | — | — |
| test | oracle | 18 | 1.00 | 1.00 | 0 | 300 | 3 | 25.0h | 0.33 |
| test | random | 18 | 0.00 | 0.00 | 947 | 0 | 18 | — | — |
| stress | oracle | 46 | 0.87 | 1.00 | 0 | 86 | 3 | 27.1h | 0.33 |
| stress | random | 46 | 0.00 | 0.00 | 988 | 0 | 13 | — | — |

This is the behaviour the design predicts. The oracle finds everything it
can, with no false alarms, at a median `frac_observed` of 0.33 — i.e. about
when the campaign's third account appears, which is exactly what the
matching rule requires. Random finds nothing and raises ~950 false alarms a
day. Stress oracle recall is 0.87 rather than 1.00 because campaigns
censored by the cutoff can complete after their deadline, and a detection
after the deadline counts as missed.

The large other-split-hit counts are rule 1 doing its job: a test window
contains campaigns from every split, and the oracle finds those too. Without
rule 1 they would have been charged as false alarms and test precision would
have read ~0.06 instead of 1.00.

> **A note on how these numbers were reached.** The first synthetic dataset
> gave random a recall of 0.57–0.71, which the design says means the
> matching rule is too generous. It was not: that generator gave campaign
> accounts no background traffic at all, so randomly keeping half the edges
> left a small *pure* fragment of each campaign, which the matching rule
> correctly called a hit. The fix was to the test data — campaign accounts
> now also transact in the background (770 of 770), and the laundering rate
> dropped from 1.8% to 0.37% — not to the frozen rule. Random recall then
> went to 0.00. The real check is still the full-data run.

### Evaluation rules (frozen 2026-10-10, implemented in stage 3.2)

**Rule 1 — other-split hits.** A detected cluster that hits a real campaign
belonging to a **different** split than the one being evaluated is an
*other-split hit*: neither a hit nor a false alarm, counted and reported
separately, and excluded from both precision terms. It is a correct
detection of something not currently being measured, so counting it either
way would be wrong. Applies to val, test and stress evaluation. A cluster
hitting a campaign that falls outside every split (one starting on/after the
cutoff) is also an other-split hit. The outcome vocabulary is therefore
`hit`, `other_split_hit`, `ambiguous`, `false_alarm`.

**Rule 2 — evaluation horizons.** Which detection times a split's campaigns
are scored over, each `(exclusive start, inclusive end]` and additionally
capped per campaign by its own `deadline`:

| Split | Horizon | Detection times |
|---|---|---|
| val | `(2022-09-05 00:00, 2022-09-08 00:00]` | 12 |
| test | `(2022-09-06 00:00, CUTOFF]` | 20 |
| stress | `(2022-09-08 00:00, CUTOFF]` | 12 |

Validation campaigns start on Sept 5 but need until Sept 8 to run their
course, so the validation horizon is deliberately longer than the Sept 5–6
*training-data* split and overlaps the test horizon (8 shared times, Sept 6
06:00 → Sept 8 00:00). Only **validation-campaign labels** inform tau
selection, so the overlap leaks nothing into test. The stress horizon
(frozen 2026-10-10) begins exactly where validation's ends, so those two
abut without overlapping, and sits strictly inside the test horizon — which
is precisely why rule 1 matters there: at a shared detection time a cluster
can hit a test campaign while stress is being scored, and that must count as
an other-split hit rather than a false alarm. Training has no evaluation
horizon; it is scored on validation, and asking for one raises.

**Rule 3 — full-history training windows.** A training detection time is
used only when `t - L >= DATA_START`, so no training window is silently
short (a "24h" feature computed over 6 hours would train the model on a
distribution it never sees again). Evaluation horizons are unaffected — they
all begin days after the data starts. The cost is training windows:

| Lookback | Usable training times | Dropped (of 16 on the grid) | First usable |
|---|---:|---:|---|
| 24h | 13 | 3 | 2022-09-02 00:00 |
| 48h | 9 | 7 | 2022-09-03 00:00 |
| 72h (excluded) | **5** | 11 | 2022-09-04 00:00 |

L = 72 leaving only five training detection times was one of the three
reasons it was dropped as a candidate (see Decision log).
`features-smoke` reports these counts on every run, for the excluded
lookback too.

**Scaling.** Mean/std standardisation of the continuous columns only
(one-hot, cyclical and binary features are left alone), fitted on training
windows **only** and saved as JSON so validation, test and every later
condition replay exactly the training transformation. Fitting is *refused*
if any non-training window is passed in. Arithmetic is float64; matrices are
stored float32, which matters because a busy 24h window holds ~1M
transactions.

## Phase 4 definitions (the federated conditions)

Additive to the frozen Phase 2 and Phase 3 definitions; nothing in either
changed. Phase 4 answers the research question itself: **how does the benefit
of collaboration change as each bank's visibility of a campaign shrinks, and
does that depend on topology?**

### Phase 4 frozen scope

Cut deliberately to fit a two-week finish, and **frozen on 2026-11-14**. Each
cut is a stated limitation, not an oversight:

| | Phase 4 uses | Not used, and why |
|---|---|---|
| **Model** | **XGBoost only** | No GNN in any federated condition. On the full data at L = 24, seed 0, the GNN matched XGBoost's test recall (0.661) while raising **33.3 false alarms a day against 3.4** — ten times the alert volume for the same recall, and at a matched ~4 alarms a day it reached 0.231 validation recall against XGBoost's 0.423. The federated comparison therefore uses the baseline model; the GNN stays as the Phase 3 **centralized** comparison only |
| **Variant** | **the full feature set only** | No `no_format` arm in federated conditions. The payment-format ablation stands as a **centralized** result (format buys coverage, not earliness); re-running it four times over would double the matrix for a question already answered |
| **Seeds** | **0, 1, 2** | Not 0-4. Three seeds give **wider confidence intervals** than Phase 3's five, and that is recorded as a limitation rather than hidden |
| **Lookback** | **one, L = 48** | Chosen by the frozen Phase 3 protocol, which selects on **validation**: recall 0.531 at L = 48 against 0.385 at L = 24. Carrying both lookbacks would double a matrix that is already 4 conditions × 4 bins × 3 seeds. **Stated honestly:** that validation margin shrank to ~1.4 of 56 campaigns on test and cost 3× the false alarms, so L = 48 is the protocol's answer rather than a comfortable one |
| **Institutions** | **K = 8, unchanged** | Reducing K would raise the structural visibility floor from ~`2/8` to ~`2/4` — about 25% to 50% — and flatten the very dose-response the experiment measures |

Everything else is frozen exactly as Phase 2 and Phase 3 left it: campaign
definition, splits, detection horizons, windows, features, cluster
extraction, the matching rule, the model tau grid, alert budgets, the four
test subsets, paired-comparison rules 1-3, and equal tuning effort.

**The table above is final; an amendment was proposed and declined.** Stage
4.1's instruction first asked for five seeds and both lookbacks, and it was
**withdrawn** on 2026-11-14 — the cost is in
§[stage 4.1](#stage-41-the-isolated-condition--approved-and-implemented-2026-11-14) (96 cells
against 320, and ~25-35 CPU hours against ~90-110 for the rest of Phase 4).
The standing rule it produced: if resolution is ever needed, **seeds widen
and lookbacks do not**, because L was settled by the Phase 3 selection rule
on validation and re-opening a decided rule inside a later phase is drift.
Any widening also binds 4.2 and 4.3, because two conditions are only pairable
over identical cells.

### The four conditions

| | Condition | Training | At detection time | What its difference measures |
|---|---|---|---|---|
| 1 | `isolated` | each institution on its own visible transactions only | each institution scores only its **own** visible edges; a cluster can only form inside one institution's view | the baseline every advantage is measured against |
| 2 | `fedavg` | institutions train locally, model state combined each round | each institution still scores only its **own** visible edges | the **knowledge** advantage: `fedavg − isolated` |
| 3 | `fedavg_exchange` | as `fedavg` | plus boundary-account information shared at detection time, so a cluster can **span** institutions | the **evidence** advantage: `exchange − fedavg` |
| 4 | `centralized` | the existing Phase 3 model, full visibility | scores everything | the upper bound |

XGBoost is not a neural network, so conditions 2 and 3 need concrete
definitions for a tree model — "averaging the weights" of a forest is not a
meaningful operation. **Stages 4.2 and 4.3 propose them and stop for
approval** — the design question moved there when 4.1 became the `isolated`
condition.
Whatever is approved, the **same** extraction, matching and evaluation code
runs for all four conditions, so a difference between them can only come
from the scores.

### Stage 4.0: institution-split data — done

The substrate every condition stands on. Given a `(seed, target)` assignment
from Phase 2, `federation/views.py` produces each institution's **view**: the
transactions it can see, and the account features it can compute from that
view alone.

**One definition of "sees", implemented once.** An institution sees a
transaction if the sender's **or** the receiver's account belongs to it —
the frozen Phase 2 rule, in `views.visible_mask`, and nothing else in Phase 4
decides visibility. A test requires it to agree row for row with Phase 2's
own `visibility.visible_transactions`, so Phase 4 cannot drift into a second
notion of visibility.

**A view is a `Window`, so no feature code is duplicated.**
`institution_view` returns the same `windows.Window` type the central
pipeline uses, which means `features.build_window_features(view, spec)`
works on it **unchanged** and computes that institution's node features from
its own view alone. There is no second featuriser to keep honest, and the
Phase 3 leakage properties carry over untouched. A view is a *row subset*:
which institution produced it is never written into the data, so a model
trained on a view cannot learn "I am institution 3".

**Both endpoints see a cross-institution transaction**, which is why the
achievable visibility floor is ~`2/K` and not `1/K`. A transaction is
therefore seen by exactly **two** institutions when its endpoints sit in
different ones and exactly **one** when they do not — pinned as a test, and
the reason the per-institution row counts below sum to ~188% of the central
count rather than 100%.

**The three properties the stage is defined by**, each checked over the whole
fixture rather than a hand-picked row, and each **proven able to fail** by
mutating the real source and watching the suite break:

| Property | Mutation injected | Result |
|---|---|---|
| A view holds exactly the rows that institution is an endpoint of | `visible_mask` reduced to sender-only | **4 tests fail** |
| The union of all views covers every transaction | `all_views` loops `range(k - 1)` | **2 tests fail** |
| A campaign's visibility computed from the views equals the recorded achieved visibility | `max` over institutions replaced by `mean` | **13 tests fail** |

The third is a genuine cross-check rather than a restatement: the pipeline
computes achieved visibility from each campaign's **pattern edge list**,
while the test counts rows of the **tagged transaction table** that land in
each institution's view. Two independent paths to the same number, required
to agree to within floating point for every campaign at every
`(seed, target)`. Measured: **0 mismatches across all 370 campaigns in all
26 runs** (3 seeds × 4 targets × 2 lookbacks, plus the natural split).

#### What each institution has to train on

**Measured on the real 1% sample, 2026-11-14 — a development check, not a
result.** The sample keeps every campaign transaction and thins the
background (and with it the unassigned laundering) to 1%, so its positive
rate is **3.55%** against the full data's **0.102%**. Absolute row counts and
class weights therefore do **not** transfer; the *relative* distribution
across institutions does, because it is a property of the assignment rather
than of the background density.

Pooled over the 9 rule-3 training windows at L = 48, per institution:

| Target | Rows per institution | Positives per institution (min / median / max) | Spread | Class weight | Starved institutions |
|---|---|---|---:|---|---:|
| natural (no reassignment) | 19,984-21,397 | 603 / — / 1,048 | 1.74× | 19-32 | 0 |
| 1.00 | 19,763-21,424 | **274** / 536 / 857 | **3.13×** | 24-71 | 0 |
| 0.75 | 20,041-21,514 | 538 / 761 / 1,095 | 2.04× | 18-37 | 0 |
| 0.50 | 20,119-21,533 | 589 / 793 / 1,039 | 1.76× | 19-33 | 0 |
| 0.25 | 20,120-21,494 | 599 / 762 / 959 | 1.60× | 20-33 | 0 |

**No institution is starved of positives at any target, on the sample.** The
thinnest cell is institution 2 at seed 1, target 1.0: **274 positives in
19,803 rows**. Every institution has at least one positive in every training
window, at every target and seed.

**The finding worth carrying into 4.1: target 1.0 is the *most* imbalanced
condition, not the easiest.** The positive spread across institutions is
**3.1× at target 1.0 against 1.6× at target 0.25**, and each institution's
share of the central positives falls to 0.082-0.256 from 0.179-0.287. The
mechanism follows from the frozen definition: at target 1.0 all of a
campaign's accounts are sent to **one** randomly chosen institution, so its
laundering edges become intra-institution and are seen by that institution
alone; at low targets the campaign is deliberately scattered, its edges
cross institutions, and **more** institutions see each positive. So the
isolated condition's weakest institution is weakest at the **100 bin** — the
end of the sweep where collaboration is supposed to matter least. 4.1 has to
say what the isolated condition does about that, and the effect is a
candidate explanation for any flattening at the top of the dose-response
curve.

**Full-data figures are not yet measured.** Scaling the sample's positives by
~1.6× (it retains all 3,209 campaign transactions but ~1% of the 1,968
unassigned laundering rows) and its rows by ~97× puts each institution's
pooled L = 48 training matrix at roughly 2M rows with several hundred to a
couple of thousand positives, i.e. a class weight in the same 495-3,461 band
stage 3.3 measured per window. That is an **extrapolation**; the real numbers
land with the first Kaggle run in stage 4.4.

Reproduce with:

```
cd backend
python scripts/run_institution_split.py --config configs/local.yaml
```

It writes `artifacts/federation_dev/institution_split.csv` and
`institution_split_checks.csv` (gitignored, development only) and takes about
two minutes on the sample.

### Stage 4.1: the isolated condition — approved and implemented 2026-11-14

**Approved on 2026-11-14 with six decisions and implemented the same day.**
The design below is what was built — §1-11 are the approved design, and
"What was built" at the end records the code, the tests and what the sample
run shows. The six decisions, folded into the subsections below: the frozen scope is **kept** (3 seeds,
L = 48) and the earlier five-seed/two-lookback instruction is **withdrawn**;
the thin-positive tiers are accepted **plus a second pooled mean over trained
institutions only**; the recall-0-versus-undefined split is accepted
unchanged; the union's matched-total budget is accepted, with **whose number
the union is** now stated explicitly; the structural ceiling is recorded as a
**result**; and a **null result for 4.2/4.3 is declared an expected possible
outcome** in advance.

**What 4.1 is.** Each institution alone: trained on its own visible
transactions, scoring its own visible transactions, forming clusters inside
its own view. No model averaging, no boundary-account sharing, no
coordination of any kind. Its purpose is to produce **the floor the later
conditions must beat.**

**Renumbering.** 4.1 was previously "define FedAvg and embedding exchange
for a tree model". Those definitions move to **4.2** (`fedavg`) and **4.3**
(`fedavg_exchange`, with the gate), and the Kaggle runner work stays at
**4.4**. The sub-stage table above is updated accordingly. The reservations
already recorded about calling probability-averaging "FedAvg" are unaffected
and are raised when 4.2 is designed.

#### 1. Scope: the frozen scope is kept, and the wider instruction is withdrawn

**Decided: 3 seeds (0, 1, 2) and L = 48 only.** The stage 4.1 instruction
first asked for five seeds and both lookbacks; it was withdrawn as written
"from Phase 3 habit", and the frozen Phase 4 scope stands unchanged. If
resolution is ever needed, **seeds** widen and **lookbacks do not**: L was
settled by the Phase 3 selection rule on validation, and re-opening a decided
rule inside a later phase is drift.

The argument that settled it is recorded because it applies again to any
later widening — the choice was never local to 4.1:

> **Whatever is chosen binds 4.2 and 4.3 as well.** Rule 1 pairs two
> conditions only over identical cells. A floor measured at five seeds and
> two lookbacks cannot be compared against a `fedavg` arm measured at three
> seeds and one lookback: the paired comparison would have no matching
> keys, and the cross-condition difference, which is the entire research
> result, would be unavailable.

The cost, from the stage 3.3 measurements (207-217s per booster at L = 24
and 282-289s at L = 48; `evaluate` 1.59h for 20 models across 3 splits and
4 operating points), scaled by the measured per-institution view size of
~23.5% of the central row count:

| | Cells (institution × target × seed × L) | Estimated CPU | 12h sessions |
|---|---:|---:|---:|
| **Chosen: frozen scope** — 3 seeds, L = 48 | 8 × 4 × 3 × 1 = **96** | **7-12 h** | 1-2 |
| Withdrawn — 5 seeds, both lookbacks | 8 × 4 × 5 × 2 = **320** | **20-34 h** | 3-4 |

Per cell that is one booster (~70-110s on a view of ~2.1M rows), one
evaluation across 3 splits and 4 operating points (~120-200s), and one
oracle pass for that institution's own ceiling (~40-90s). The same
multiplier then applies to `fedavg` and `fedavg_exchange`, so the real
decision is **~25-35 CPU hours for the rest of Phase 4 against ~90-110** —
and `fedavg_exchange` is the more expensive of the two, because its clusters
span institutions.

The reason to prefer the frozen scope was never that five seeds are worse —
they are better — but that the remaining three conditions, the gate, the
runner and the write-up have to fit the same two weeks, and a floor is only
useful if the conditions it floors actually get measured. The limitation this
leaves is the one already stated: three seeds give wider CIs than Phase 3's
five, and any Phase 4 difference smaller than the seed spread is reported as
undemonstrated rather than claimed.

#### 2. Model: the XGBoost baseline, frozen configuration, full feature set

Already a recorded Phase 4 research decision (Decision log, 2026-11-14) and
unchanged here: 300 trees, depth 6, eta 0.1, subsample and colsample 0.8,
`hist`, `binary:logistic` with `aucpr`, the per-window class weight
`n_negative / n_positive`, and the full 66-feature variant. The reason
specific to the federated conditions is recorded with it: federating the
weaker model would confound a federation result with a model result, so the
model is held fixed and only visibility and coordination vary.

#### 3. How an institution is restricted: the scorer, not the data

There are two ways to make `evaluate_split` see only one institution's
edges. The proposal takes the second.

**Rejected: pass the institution's view as `full_df`.** It restricts the
right thing for the wrong reason, and it silently moves the ground truth.
`evaluate_split` derives the unassigned-laundering account set — the set
that makes a cluster `ambiguous` rather than a `false_alarm` — from its
`full_df` argument. Hand it a view and laundering the institution cannot
see stops counting as laundering, so an alert landing on it is recorded as
a false alarm instead. The institution's false-alarm rate, and with it every
tau chosen against a budget, would then depend on which rows were filtered
out.

**Proposed: a masking scorer.** `full_df`, `camp`, `pattern_df`,
`accounts_by_campaign`, the detection grid, the horizons and the deadlines
all stay **global and identical to Phase 3**. Institution *i*'s scorer
receives the global window, computes `views.visible_mask` over its rows,
builds features from `institution_view(window, i, assignment)` alone, and
returns

```
scores = zeros(len(window))
scores[mask] = booster.predict(view_features)
```

Because a view is a row subset in the window's own order, the alignment is
positional and needs no join. Because the smallest tau on `MODEL_TAU_GRID`
is 0.05 > 0, an invisible edge can never be kept, so a cluster can only form
inside the view — which is the definition of the isolated condition. **No
line of the Phase 3 evaluation code changes**, so the extraction, the purity
≥ 0.5 and coverage ≥ 3 matching rule, the false-alarm-clusters-per-day
accounting and the four test subsets are the same code that produced the
centralized numbers, and a difference between conditions can only come from
the scores.

*Visibility restricts what can be scored. It never restricts what is true.*

#### 4. The ceiling, per institution per target — and a measured surprise

The centralized ceiling (0.821 at L = 24, 0.893 at L = 48) is a property of
the centralized view and is **not** reused for an institution's number.
Instead, for every `(institution, target, seed, L, split)` the oracle runs
**through the same masking scorer**: `oracle_scores` on the visible rows, 0
elsewhere. That institution's own oracle recall is its ceiling, and
`recall_relative_to_ceiling` is taken against it, **never clamped** — a
model detecting a campaign its own oracle misses is a real event at the
institution level for the same reason it is centrally.

Two consequences for the comparison rules:

- The `oracle_reachable` subset is defined by **that institution's own**
  oracle, so its campaign set differs per institution. **Two institutions
  are therefore never paired on `oracle_reachable`** — that would pair over
  different sets, which rule 1 forbids. All pairing happens on `all`, and
  `oracle_reachable` carries the ratio only.
- An institution whose own ceiling is 0 on a subset has an **undefined**
  ratio, not 0 and not infinity. `recall_relative_to_ceiling` already
  returns `None` when the oracle recall is 0; those cells are counted and
  listed, never averaged in as zeros.

**Measured now, on the 1% sample, as evidence for this design** — a
*structural* proxy for the per-institution ceiling: does institution *i*'s
view contain a connected component of ≥ 3 of a campaign's accounts, over
that campaign's own laundering edges? It ignores the 6-hour detection grid
and the deadline, so it is an **upper bound** on the real per-institution
ceiling. Over all 258 `eval_ok` campaigns, seeds 0-2:

| Target | Per-institution **mean** | Weakest | Strongest | Union of all 8 | Institutions reaching a campaign |
|---|---:|---:|---:|---:|---:|
| 1.00 | **0.255** | 0.182 | 0.353 | = centralized | 2.04 |
| 0.75 | 0.445 | 0.353 | 0.519 | = centralized | 3.56 |
| 0.50 | 0.502 | 0.411 | 0.574 | = centralized | 4.01 |
| 0.25 | **0.546** | 0.461 | 0.609 | = centralized | 4.37 |

**The per-institution column is a mean over the 8 institutions, not a max.**
Stated because it changes how the reversal is read: the mean is dragged down
by every institution that sees nothing, so a low value is a statement about
*concentration* as much as about reach. The strongest-institution column is
given beside it, and the reversal survives there too — 0.353 at target 1.0
against 0.609 at 0.25 — so it is not an artefact of averaging.

Two things in that table matter more than their size.

**(a) The per-institution mean runs backwards.** A single bank's structural
reach is *worst* at the 100 bin (0.255) and *best* at the 25 bin (0.546) —
the opposite of the intuition the sweep is built on. The mechanism is
concentration, and it is **measured** rather than assumed (seed 0, the
`reached by` line the script prints):

| At target | Campaigns reached by exactly 1 institution | by 2+ | by none | Campaigns with **all accounts** in one institution |
|---|---:|---:|---:|---:|
| 1.00 | **128-134** | 94-100 | 30 | **144-147** of 258 |
| 0.75 | 14-21 | 207-214 | 30 | **0** of 258 |
| 0.50 | 14-21 | 207-214 | 30 | **0** of 258 |
| 0.25 | 13-21 | 207-215 | 30 | **0** of 258 |

(Ranges are the three seeds; 30 unreached is identical in all twelve runs.)

So at target 1.0 roughly half the campaigns are concentrated into a single
holder (144-147 of 258), that holder is usually the only institution that can
see a connected triple (128-134 campaigns reached by exactly one), and the
other seven contribute zeros to the mean. At the lower
targets no campaign sits wholly inside one institution at all, every
cross-institution edge is seen by **both** endpoints, and ~4.4 institutions
each hold a connected fragment. Fragmenting a campaign spreads partial
evidence more widely than it hides it.

*One detail worth keeping straight:* 145 campaigns have all their accounts in
one institution at target 1.0 (seed 0), yet 256 of 258 reach visibility 1.0
exactly.
The two are not the same condition. Visibility needs **one institution to be
an endpoint of every campaign edge**, which for a hub topology means holding
the hub, not the whole campaign — so the search reaches full visibility for
113 campaigns whose accounts are still spread across institutions. The 30
campaigns reached by nobody are exactly the 30 that are not structurally
reachable centrally either (258 − 228), not a fragmentation loss.

**(b) The union's structural ceiling equals the centralized one — exactly,
at every target.** This is an **argument from the frozen visibility rule**,
not a measurement, and it carries **no figure**: a 3-account connected
component contains a vertex with ≥ 2 distinct neighbours, and that vertex's
institution is an endpoint of both of its edges, so it sees that component
**whatever the assignment does with the other accounts**. The sample run is
cited only as a **consistency check** — the two agreed exactly in all twelve
`(target, seed)` runs, and the campaigns reachable at all were exactly those
holding such a vertex — and no number is attached to the claim until the
full-data run confirms one.

So the isolated-**union** condition is **not structurally handicapped at
all**. Whatever the federation buys in 4.2 and 4.3, it cannot be "the
cluster cannot be assembled from one view", because structurally it always
can. It has to come from one of three places, and 4.1 is what separates
them: the two edges of that degree-2 vertex must fall in the **same lookback
window** before the deadline; the institution must hold enough positives to
**learn** (stage 4.0: thinnest at the 100 bin); and the features an
institution computes from a partial view are **weaker inputs** than the
central ones. This sharpens what the stage is for, and it is a reason to
expect the union floor to be **high** — which makes 4.2's job harder and the
result more interesting either way.

*Caveat, stated plainly:* the 1% sample thins the background and not the
campaign edges, and these numbers use only campaign edges and the
assignment, so they should transfer — but they are a proxy measured on the
sample, they ignore time entirely, and the real per-institution ceilings are
whatever 4.1 measures on the full data.

Reproduce with:

```
cd backend
python scripts/run_structural_ceiling.py --config configs/local.yaml
```

Under 10 seconds on the sample; it prints the centralized value and the
degree-2 count beside the union so the identity can be seen rather than
taken on trust.

#### 5. The two pooled numbers, and the alert budget they are read at

Both are reported, kept separate, and never averaged into one figure.

**(a) The per-institution mean** — the mean over the 8 institutions of that
institution's recall, each against **its own** ceiling. A bank operating alone
has its own analysts, so each institution is operated at the **full** budget B
(10, 50, 100 false-alarm clusters a day), exactly as the centralized model is.

> **This is not "what a typical bank achieves alone", and an earlier draft of
> this section was wrong to call it that.** `K = 8` is a construction rather
> than a sample of banks, and institution 0 is a deterministic hub —
> `assign_institutions` gives it the dataset's largest bank every time, and on
> the full data it carried **44.2%** more training positives than the
> cross-institution mean. **The LEVEL of this mean is therefore not
> interpretable on its own; only differences against 4.2 and 4.3, paired per
> institution, are.** In a paired difference institution 0 sits on both sides
> and its atypicality cancels; in a level it does not. Every pooled mean is
> printed with its median, min and max and the institutions that produced
> them, for this reason. Full reasoning: [the institutions are not
> exchangeable](#the-institutions-are-not-exchangeable-institution-0-holds-the-hub-bank).

**It is reported twice: over all 8 institutions, and over trained
institutions only.** An `untrained` institution entered at recall 0 is
honest, but a single mean conflates **"cannot see the campaign"** with **"had
no labels to learn from"**, and those are different claims about federation:
the first says fragmentation hides evidence, the second says it starves
learning, and 4.2 addresses them by different mechanisms. Both means carry
their denominators, and when no institution is `untrained` the two are
identical and are still both printed, so a reader never has to infer which
one a number is.

**(b) The union** — "8 banks each reporting separately, nobody
coordinating". A campaign counts as discovered if **any** institution
discovers it alone, and the union's detection time is the **earliest** across
institutions, so earliness is reported for it too. Its ceiling is the union
of the per-institution oracle detections, which by (4b) is expected to sit at
or near the centralized ceiling.

**Whose number this is, stated explicitly: a reader who receives all eight
alert streams — a regulator or FIU — and not a bank.** No individual bank can
compute it, sees the other seven streams, or benefits from the deduplication,
and the total alert volume it is budgeted at is the one that lands on that
single recipient's desk. Deduplication only means anything for an entity that
sees everything. The union is therefore the honest floor for 4.2 at the
**supervisory** level: it is what fragmented evidence already achieves with
no coordination beyond mandatory reporting.

**The budget problem, which is the substantive objection to reading the
union naively.** Eight institutions each at 10 false alarms a day put up to
80 a day in front of whoever receives the reports. Against a centralized
model at 10 a day, that union is not a floor — it has bought its coverage
with eight times the alert volume, and 4.2 would then be measured against a
floor that outspends it. The proposal:

- **The union's primary operating point matches total volume.** Each
  institution's tau is chosen on validation so the **summed** false-alarm
  rate meets B, instantiated as the equal split **B / K** per institution.
  Equal rather than proportional to volume, and **equal specifically because
  it is untuned**: allocating the budget across institutions by anything
  data-dependent would be a tuning step, and the equal-effort constraint that
  makes conditions comparable does not cover tuning the *allocation*. An
  optimised allocation would also hand the floor an advantage the federated
  conditions were never given.
- **Duplicate alerts are deduplicated.** Two institutions raising the same
  account set at the same detection time is one case on a desk, so the union
  counts a cluster identity (the sorted account tuple at a detection time)
  once, for hits and false alarms alike.
- **A second union row is reported, clearly labelled**, at per-institution
  budget B, with its **measured total** false-alarm rate printed beside it.
  That is the honest "eight banks with eight sets of analysts" reading, and
  printing its volume is what stops it being quoted as if it were matched.

**Was the budget binding?** Every `(institution, operating point)` cell
carries a `budget_binding` flag, false when the budget tau sits at the bottom
of the grid — the most sensitive threshold on the grid already fits inside
the budget, so the budget is not what set the operating point. **Every pooled
budget number prints how many of its cells had a binding budget**, with the
non-binding institutions listed.

This is not bookkeeping. An isolated institution sees a fraction of the
traffic, so a nominal 100 alarms a day is often more than it could raise at
its loosest setting, while the centralized model at the same nominal budget
is in the opposite position. A pooled "recall at 100 FA/day" that hides the
difference compares a **budgeted** operating point against an **unbudgeted**
one. The standing rule that follows: **if the binding fraction differs
materially between two conditions, the README says so rather than averaging
over it**, and the difference is reported beside the recall it explains. The
F1 point has no budget, so its rows report no binding fraction rather than a
misleading zero.

**The per-institution mean is a statistic, not a detector.** It has no
per-campaign outcome records, so it **cannot** be the subject of a paired
comparison against the centralized model or against `fedavg`. The union
**is** a detector — it has a per-campaign detected flag and an earliest
detection time — so it is what rule-1 pairing uses. Recorded here so that a
later session cannot mistake the mean for something pairable.

#### 6. Tau, per institution, on validation

Tau is chosen per `(institution, target, seed, L)` by the frozen rule:
validation only, campaign-level F1, `MODEL_TAU_GRID` with its near-1 tail,
ties broken by `best_tau`. Eight institutions therefore hold eight different
thresholds, which is correct — each bank calibrates its own detector on what
it can see — and **equal tuning effort is preserved**, because every
institution gets the identical protocol, not identical attention.

A tau at the edge of the grid is recorded per cell (`tau_at_grid_edge`) and
**does not abort the run**: all cells finish, every report is written, and
the runner returns **exit 3** at the end if any cell selected at an edge.
That is the pattern `evaluate` and `evaluate-gnn` already use — reports
complete, then stop loudly — and with 96 cells, aborting on the first edge
tau would throw away hours of finished work.

#### 7. Class weights

No new rule: the frozen per-window weight `n_negative / n_positive`,
computed **within the institution's own view window**, positives carrying
their window's weight and negatives 1.0. Stage 4.0 measured the consequence
on the sample — the weight band widens to 24-71 at target 1.0 against 18-37
at the other targets — and that is reported per cell, not corrected.

#### 8. First decision requested: institutions with too few positives

**The premise needs one correction first.** The instruction asks about "too
few positive edges to train on at the 25% target". Stage 4.0 measured the
opposite ordering: on the 1% sample the positives-per-institution spread is
**3.13× at target 1.0 and 1.60× at target 0.25**, the thinnest cell of all is
at target 1.0 (institution 2, seed 1: 274 positives), and **no institution is
starved at any target**. Scarcity of *training* positives is a **100-bin**
risk, for the reason in (4a). What is genuinely thin at the 25 bin is not
training data but **window-level reachability** — the institution has
positives to learn from, but the three accounts it needs may not be connected
inside any one window — and that is measured as its ceiling, not patched as a
training problem.

**Proposed rule — three tiers, nothing silently dropped:**

| Positives in the pooled training matrix | What happens | How it is reported |
|---|---|---|
| **0** | Cannot train: XGBoost needs both classes | cell recorded `untrained`, recall **0**, contributes nothing to the union, listed by `(institution, target, seed)` |
| **1-9** | **Trains**, flagged `thin` | a normal cell, carrying the flag and its positive count |
| **≥ 10** | Trains | a normal cell |

`MIN_POSITIVES_TO_TRAIN = 10` therefore stays what stage 4.0 made it — a
**reporting threshold, not a gate**. Refusing to train at 9 positives and
training at 10 would delete a real outcome on an arbitrary boundary, and what
matters about a thin institution is what it achieves, which is measurable.

An `untrained` cell is recall **0 and not undefined**, because "this bank has
nothing to learn from and therefore catches nothing" is the honest answer to
"what does a bank achieve alone" — an outcome of the condition, not missing
data. **Measured on the full data, 2026-11-15: the tiers never fired** — 96 of
96 cells are `normal` and the thinnest carries 1,003 positives, a hundred
times the threshold. The scheme is kept as decided; see
[what the 96 boosters say](#what-the-96-boosters-say-before-any-detection-is-run).

The count of `untrained` cells is printed beside every pooled number
that includes them, and per (5a) the per-institution mean is reported **both**
over all 8 institutions and over trained institutions only, so that
"cannot see it" and "had nothing to learn from" are never read as one
number.

**And no institution is ever rescued by another's data.** Pooling to fix a
thin institution is federation, which is exactly what 4.2 measures; doing it
inside the floor would destroy the comparison.

#### 9. Second decision requested: zero qualifying clusters at a budget

**Recall 0 and undefined are both needed, for two different events** — a
detector that found nothing, and a detector that cannot be operated there at
all:

| Event | Recorded as | Why |
|---|---|---|
| A tau exists at the budget; clusters form; none matches a campaign | **recall 0** | A real outcome. Phase 3 precedent: the no-format GNN produces **zero qualifying clusters at 10 FA/day in all five seeds at L = 24**, and that is reported as a finding, not as missing data |
| A tau exists at the budget; **no cluster forms at all** | **recall 0** | Same reason: the detector was operable and detected nothing |
| **No tau on the grid meets the budget** — even the highest exceeds B false alarms a day | **undefined (empty)** | The operating point does not exist. `select_tau_for_budget` already returns `None` for exactly this case, deliberately, rather than silently falling back. Recording 0 would conflate "detects nothing" with "cannot be run at this volume", and would drag the pooled mean down with a cell that was never measured |
| The institution's **own ceiling is 0** on a subset | ratio **undefined**, recall still reported | Existing behaviour of `recall_relative_to_ceiling` |

**The reporting rule that makes this safe:** every pooled number is printed
with its denominator — how many cells it averages, out of 8 institutions ×
the seed count, so 24 under the frozen scope — and every excluded cell is
listed by `(institution, target, seed, budget)` with its reason. A mean over
21 cells is never allowed to look like a mean over 24. This matters most at the
union's matched-total budget, where B / K is **1.25 false alarms a day per
institution** at the 10/day budget — the likeliest place on the whole matrix
for the grid to hold no affordable tau.

#### 10. Outputs

| File | Contents |
|---|---|
| `phase4_isolated_outcomes.csv` | Per-campaign records, the **same columns** as `evaluate_outcomes.csv` plus `condition`, `institution`, `visibility_target` and `visibility_bin`, so `compare-models` can pair 4.2 and 4.3 against it. The **union** is written as its own detector rows (`institution = "union"`), since it has genuine per-campaign outcomes |
| `phase4_isolated.json` / `.md` | The evidence report: per-institution summaries, per-institution ceilings, the two pooled numbers with their denominators, the `untrained` / `thin` / no-affordable-tau lists, tau curves, timings |
| `phase4_isolated_ceilings.csv` | The oracle ceiling per `(institution, target, seed, L, split, subset)` — the thing that must never be confused with the centralized ceiling |
| `phase4_isolated_summary.csv` | One row per `(target, seed, L, split, operating_point, institution)`, plus the two pooled rows |
| `phase4_isolated_pooled.csv` | The two pooled means per `(target, seed, L, split, operating_point, metric)`, each with its denominators, its binding count, and — added 2026-11-15 — its **median, min and max with the institutions that produced them**, because the eight institutions are [not exchangeable](#the-institutions-are-not-exchangeable-institution-0-holds-the-hub-bank) |

All five go to `docs/reference/`. One integration point to settle in 4.2
rather than now: `compare-models` refuses to run when two detectors collapse
into one pairing key, so it needs `institution` and `visibility_target` in
its key before it can read these files — a small additive change to a command
that already exists, and no change to what it computes.

New runner subcommands, `train-isolated` and `evaluate-isolated`, resumable
per `(target, seed, institution)` so a lost session costs one cell.

#### 11. What 4.1 will not do

No model averaging, no boundary-account sharing, no cross-institution
clusters — those are 4.2 and 4.3. No tuning of anything in response to a weak
institution, and no change to the extraction rule, the matching rule or the
budget accounting. If the floor comes out higher than expected, that is the
result.

#### 12. Grid-edge policy, and the extension of `MODEL_TAU_GRID`

Decided **before** the full-data run, on 2026-11-14, so that no cell's
treatment depends on having seen which cells hit an edge.

**The two edges mean opposite things, and only one of them invalidates a
cell.** `isolated.tau_grid_edge` names the direction, and the asymmetry is
the point:

| The chosen tau sits at | What it means | What happens |
|---|---|---|
| the **top** of the grid | **one of three things, and the report now says which** ([2026-11-18](#decided-a-high-edge-f1-tau-has-three-reasons-and-only-one-of-them-is-a-grid-problem--2026-11-18)): the optimum lies beyond the grid; or the curve is flat so the tie-break returned the top and no optimum exists; or no campaign is reachable on validation at all, so no threshold was selectable by any rule | the cell is **undefined**: excluded from both pooled means, listed by `(institution, operating point)` with its **rejected tau** and the reason, and **never scored 0**. The run finishes and exits 3. The treatment is the same for all three; only the sentence differs |
| the **bottom**, for the **F1** point | the most sensitive threshold on the grid is still the best one, so the optimum may lie **below** it | **recorded at that tau, flagged `tau_at_low_edge`, and kept in both pooled means**, with `f1_best_value` and `f1_degenerate` beside it ([policy changed 2026-11-16](#decided-a-low-edge-f1-tau-is-recorded-and-flagged--2026-11-16); it previously stopped the run unrecorded, and `--stop-on-low-edge-tau` restores that). The run finishes and exits 3 for the edge |
| the **bottom**, for a **budget** point | the most sensitive threshold on the grid already fits the budget | **nothing.** This is a loose budget, not a missing optimum, and it is neither flagged nor excluded |

> *The F1 row changed on 2026-11-16, with explicit approval, and it changed a
> pre-registered stop condition.* It used to read: on the full data this
> **should not happen** at 0.102% prevalence, so the runner stops and does not
> record that cell. It happened — on session B's `t100_s2` — and [the
> mechanism](#if-it-is-the-low-edge-rule-why-when-it-was-supposed-to-be-impossible)
> is not the bug the rule was written against. The high-edge row is unchanged.

That last row is a refinement of the rule as first stated, and it is not a
small one: on the sample **166 of 224** `(institution, operating point)` cells
chose tau = 0.05, of which **163 are budget points** and only **3 are F1
points**. Treating every low edge alike would have excluded or stopped on
three quarters of the matrix for the uninteresting reason that `per_inst_100`
is easy to satisfy. *On the full data that row fires far less: session B
reports every per-institution budget binding, so those taus are no longer at
the floor. The refinement was still the right call — it was made to avoid
stopping on a property of the thinned sample, and that is what it did.*

A high-edge cell is excluded for exactly the reason an unaffordable budget is,
and is reported the same way: *a detector that could not be operated at a
point was not measured at that point, and a mean that silently absorbs it as
0 is reporting a measurement that was never made.*

*That reasoning survives the 2026-11-18 split of the reason into three, but
one of the three — a **degenerate** curve whose tie-break happened to return
the grid top — is the same phenomenon as a low-edge degenerate tau, which is
**recorded**. The asymmetry is left standing and [named](#decided-a-high-edge-f1-tau-has-three-reasons-and-only-one-of-them-is-a-grid-problem--2026-11-18)
rather than resolved, because resolving it either way would move a published
number.*

**Six more points at the top of the grid — approved 2026-11-14 and applied,
before the full-data run and not in response to any result.** The extension
continues the existing tail's construction exactly — each step halves the
remaining distance to 1, in the alternating 5/1 pattern the tail already
used:

```
was (16): 0.05 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 0.95
          0.99 0.995 0.999 0.9995 0.9999
now (22): ... 0.9999 | 0.99995 0.99999 0.999995 0.999999 0.9999995 0.9999999
1 - tau:  ... 1e-4   | 5e-5    1e-5    5e-6     1e-6     5e-7      1e-7
```

Three measured reasons, none of them a response to a result:

1. **The current headroom is one grid point.** On the full data the highest
   tau ever chosen was **0.9995** (the GNN at a budget) and **0.999** for
   XGBoost; the F1-chosen taus were **0.99-0.995**. The top of the grid,
   0.9999, was never reached — by one step. Stage 4.1 trains each institution
   on ~23.5% of the rows at a similar prevalence, and 96 institution-cells ×
   7 operating points is 672 chances to need the step that is not there.
2. **It is nearly free, measured.** On the full data a validation sweep step
   costs 9.1s at tau 0.05 and **2.6s (max 3.4s)** at every point from 0.99
   upward, because almost nothing survives those thresholds and clustering
   cost scales with the edges kept. Six more points is **~16s per
   institution-cell**, about **26 minutes** across the whole 96-cell run.
3. **It stops where float32 does.** XGBoost returns float32 probabilities, and
   the largest float32 below 1.0 is **0.99999994**, i.e. `1 - 6.0e-8`. So
   `1 - 1e-7` is the last threshold still comfortably distinguishable from
   1.0, while `1 - 1e-8` **is** 1.0 in float32. Beyond that a finer grid
   cannot separate anything.

**A finer tail gives threshold selection slightly more freedom**, and that
is acceptable for one reason: the selection rule is **fixed in advance** —
validation only, campaign F1, ties broken by `best_tau` — and applied
**identically to every model and every condition**. More resolution is
therefore available to all arms on the same terms and is not a tuning
advantage for any of them, which is the same argument that lets one grid
serve XGBoost, the GNN and the four federated conditions at all.

**And 1.0 itself is deliberately not in the grid.** Because the rule is
`score >= tau`, a tau of 1.0 would keep whichever scores happen to round to
exactly 1.0 in float32 — which depends on the arithmetic, the library build
and the hardware, and so is not reproducible. Stopping at `1 - 1e-7` keeps
every threshold meaningful *and* reproducible, so that when a chosen tau does
sit at the top of the grid, "beyond what can be resolved" is a real
possibility rather than an artefact of a grid that stopped early. It is not
the **only** possibility — on the full data it has so far not been the actual
one in either observed case — which is why the reason is
[now derived rather than assumed](#decided-a-high-edge-f1-tau-has-three-reasons-and-only-one-of-them-is-a-grid-problem--2026-11-18).

#### What was built

| | |
|---|---|
| `federation/isolated.py` | the condition: the masking scorer, per-institution training, the per-institution oracle ceiling, the union (outcomes, and the deduplicating cluster pass), the two pooled means, the seven operating points, and `run_cell`, which both runners call so the local and Kaggle reports come from one code path |
| `constants.PHASE4_SEEDS`, `constants.PHASE4_LOOKBACK_H` | the frozen scope **in code** — `[0, 1, 2]` and `48` — so a runner cannot drift from this README. `evaluate-isolated` refuses more than one lookback outright |
| `tests/test_federation_isolated.py` | **63 tests**, including the grid-edge policy at both one-of-eight and eight-of-eight, the 2026-11-16 low-edge recording policy, the 2026-11-18 three-reason split and its re-derivation on a reloaded cell, the degeneracy count over the whole panel and its re-taking on a reloaded cell, the reload path's carry-over of a cell's exclusions, the budget-binding audit, the primary-point designation, the per-row backfill gate and the pooled spread's denominator and tie-breaking; backend suite **560 passed, 25 skipped** |
| `tests/test_session_facts.py` | **16 tests** that pin a session's FACTS across the two documents that state them, rather than a list of strings: for every run-sheet section with a settings table, the notebook title, the Add Input rows, the cell order and the pre-registered exit codes are **parsed out of the sheet** and the README is required to carry them. Two checks are internal to the sheet and need no second document - the order line against the cells actually present, which is what the 2026-11-30 slip would have failed, and the settings table against the rows-to-tick table. Adding a session extends the suite with no edit |
| `tests/test_session_cells.py` | **42 tests** over the two sessions whose cells are committed files, `d2/` (2026-11-30) and `f/` (2026-12-04): each notebook cell is **one** `subprocess.run([...], check=True)` of one file and nothing more, no cell uses IPython's `!python` (which does not raise on a nonzero exit), the files and the cells agree one-to-one, every file opens with the cell id it came from, `a` / `b` / `b2` / `j` are still pasted on purpose — and the cells whose every input is committed are **executed against this checkout**, which is the thing a pasted cell could never offer |
| `tests/test_crosscheck_injections.py` | **10 tests** that verify the two cross-check sections which **read committed artifacts instead of recomputing them**, `twelve_cell_fedavg` and `comparison`. Editing the code proves nothing about those two, so each case builds a hard-linked shadow of `docs/reference`, replaces **exactly one** file with a perturbed copy, points the cross-check at the shadow and runs the one section — asserting that the **named** check goes red, because a suite that fails for the wrong reason is not evidence. A scratchpad harness on 2026-12-04, a test since: verification that lives in a scratchpad is unverified the moment the machine is cleaned |
| `scripts/run_isolated.py` | the condition on the 1% sample, for development |
| `scripts/run_phase4_chain.py` | the whole Phase 4 chain on the 1% sample: 4.1 → 4.2 → 4.3a/b → 4.4 → compare-conditions, from scratch. The dry run that has to pass before anything is run on Kaggle |
| `scripts/make_demo_bundle.py` | exports the live panel's bundle: the offered windows, the ground truth, the account → institution map and the 8 boosters of one `(target, seed)`. Picks the demo campaign by the stated rule and records the audit trail |
| `scripts/verify_phase4_crosscheck.py` | re-derives **every committed Phase 4 figure in this README, in the stage 4.1 report and in [`docs/project_overview.md`](docs/project_overview.md)** from its source file and prints PASS/FAIL. **746 passed, 0 failed, 0 skipped** — nothing is asserted on trust since 2026-11-28. The one command [`phase4_crosscheck.md`](docs/reference/phase4_crosscheck.md) points at |
| `scripts/verify_phase4_crosscheck_manifest.txt` | the **expected check names**, by section, that the script above compares every run against. A check that disappears is a FAIL, not a smaller total; a check that appears unmanifested is a FAIL too. `--write-manifest` regenerates it, and that diff is the record of what the suite stopped checking |
| `scripts/verify_f1_backfill.py` | the evidence that session B's two cells need no re-run: stages a local run's cells with `f1_best_value` stripped, runs the real `backfill-f1-value`, and compares every reconstructed value with the measured curve maximum. **≤2.22e-16** over 32 pairs |
| `scripts/run_institution_composition.py` | why institution 0 is not like the other seven: bank composition per institution, and campaign accounts owned against campaign accounts visible. The reproducible evidence for [not exchangeable](#the-institutions-are-not-exchangeable-institution-0-holds-the-hub-bank) |
| `train-isolated` | one booster per institution per `(target, seed)`, saved as it finishes, **resumable per institution** |
| `evaluate-isolated` | tau, ceilings, the per-institution and union reports, **resumable per `(target, seed)`**; it **never trains**, so a lost evaluation session cannot silently retrain on different boosters; exit 3 on an edge tau after every report is written. A **low**-edge F1 tau is recorded and flagged, not a stop ([policy, 2026-11-16](#decided-a-low-edge-f1-tau-is-recorded-and-flagged--2026-11-16)); `--stop-on-low-edge-tau` restores the pre-registered behaviour |
| `backfill-f1-value` | adds `f1_best_value` / `f1_degenerate` to cells written before those columns existed, as `2PR/(P+R)` of each cell's validation `f1` row, and derives `0.0` where the validation ceiling is 0. **Re-evaluates nothing**, idempotent, gates **per row** so a cell with one gap among seven values is filled rather than skipped, never overwrites a value a cell measured itself (only `--force` does), and refuses a cell whose files are incomplete |

Eight files come out of a run: `phase4_isolated_outcomes.csv` (per campaign,
the `evaluate_outcomes.csv` columns plus `condition`, `institution`,
`visibility_target`, `operating_point` and `tier`, with the union written as
its own detector rows), then `_summary`, `_pooled`, `_union`, `_ceilings`,
`_taus`, `_institutions`, and `phase4_isolated.json` / `.md`.

**Seven operating points, not four — and two of them are PRIMARY.**
`f1` and `per_inst_10/50/100` give each
institution its own full budget — a bank alone has its own analysts — and
`total_10/50/100` give each institution `B / K` so the union's summed volume
is the one being budgeted. The sample run shows why both are needed: at
target 0.25 the union's deduplicated volume is **39.8** false alarms a day at
`per_inst_10` and **18.3** at `total_10`. Eight institutions each inside 10 a
day are not together inside 10 a day.

*A budget is a **validation-chosen** operating point, as in Phase 3, so the
realized test volume is not the budget: at `total_10` the union realizes
12.4-18.3 a day across the four targets. That is reported, not corrected.*

**Why they are called `per_inst_*` — D6, resolved 2026-11-15.** The name has
been through all three candidates, and keeping the reasoning is worth more
than the name itself, because two of them were wrong for opposite reasons.

| Name | Used | Why it was rejected |
|---|---|---|
| `budget_10/50/100` | until 2026-11-14 | invites comparison against a centralized model's genuinely budgeted 10/day, which lets the union outspend it **8 × B**. Still rejected: the point comparable to a centralized `budget_10` is `total_10`, which is why that is PRIMARY |
| `uncapped_10/50/100` | 2026-11-14 to 2026-11-15 | said these were not budgeted points **at all**. True on the 1% sample — the budget bound in **0 of 8** institutions at every target, against 5-7 of 8 at `total_10` — and **false on the full data**, where every one of them binds at `binding_fraction = 1.0` |
| **`per_inst_10/50/100`** | **from 2026-11-15** | carries the **structure**: whose budget it is. Each institution at its own full B, so the union spends up to `K × B` |

**Why the sample misled, stated as a mechanism rather than an accident:**
whether a budget binds is a property of **data density**, not of being an
isolated institution. On the 1% sample an institution could not raise even 10
alarms a day at the grid's most sensitive threshold, so the grid floor set the
threshold; on the full data, ~100× denser, the floor raises far more than 100
a day and the budget sets it. Thinning the background is exactly the operation
that changes the quantity being measured, which is why no binding claim
transfers from sample to full data in either direction.

**And the lesson, which is the part that generalizes:** a column name must not
encode a finding. Findings reverse; names in reports already written cannot be
renamed retroactively. `per_inst_*` says who is being budgeted and nothing
about the outcome, and `budget_binding` — a per-cell measurement — remains the
authoritative answer to whether any particular cell was budgeted. Read the
flag, not the name.

**The two PRIMARY points, designated 2026-11-14 before any federated arm
existed:** **`f1`** and **`total_10`**. `f1` is set by the frozen selection
rule on validation; `total_10` is the only budget point at which the
**union's summed** alarm volume is held to the same B a centralized model is
held to, so it is the only one where a condition comparison is not also a
spending comparison. That justification is structural and did not move when
the sample's binding result did — an earlier draft of this line called them
"the only two where the threshold is determined by *something*", `total_10`
being the one with a budget that actually binds, which on the full data would
now pick out four points rather than two. Every Phase 4 comparison
between conditions is made at these two; the other five are reported and are
not comparison points. Fixing this in advance is the same discipline as equal
tuning effort: a comparison point chosen after seeing which arm it favoured
is not a comparison point. The designation travels in the data as a
`primary` column on the tau and union rows, so 4.2 and 4.3 cannot quietly
compare somewhere else.

**Verified across processes.** Training and evaluation are separate Kaggle
sessions, so the two paths have to agree. For target 1.0 seed 0 they do
exactly: the eight taus chosen in one process (0.9995, 0.7, 0.7, 0.3, 0.995,
0.95, 0.995, 0.2) are the same eight chosen from the saved boosters by
`evaluate-isolated`.

**The guards were shown able to fail.** Three bugs are reproduced in the suite
against the same fixtures the tests use: a masked scorer that fills positions
instead of rows (the classic misalignment), a union that sums per-institution
false alarms instead of deduplicating cluster identities, and an untrained
institution recorded as undefined instead of 0 — which silently lifts the
pooled mean from 0.40 to 0.80 in the fixture.

**One cross-check worth naming.** The union's alert volume comes from a second
loop over the detection grid, because `EvaluationResult` keeps cluster *sizes*
and not account sets, so there is nothing in it to deduplicate by. That loop
calls the same frozen `extract_clusters` and `classify_cluster`, and a test
requires its **per-institution** counts to equal `evaluate_split`'s
`n_false_alarms` and `n_hits_clusters` for every institution at two taus. If
they ever disagree, the union's volume is being measured by a different rule
from every per-institution number beside it, and the suite fails.

#### Measured on the 1% sample — DEVELOPMENT ONLY, not for quotation

> **The LEVEL of the isolated per-institution mean is not interpretable on its
> own — only differences against 4.2 and 4.3, paired per institution, are.**
> `K = 8` is a construction, not a sample of banks, and institution 0 is a
> deterministic hub: `assign_institutions` hands it the dataset's largest bank
> every time, and it carried 44.2% more training positives than the
> cross-institution mean on the full data. So "the isolated mean is 0.62" never
> means "a bank achieves 0.62 alone". It means "this panel of eight, one of
> which is the hub, averaged 0.62" — and the quantity the research question
> asks about is what that same panel does differently under `fedavg` and
> `fedavg_exchange`, institution by institution. Read the mean only as the
> baseline of a paired difference, always with its range beside it. Full
> reasoning: [the institutions are not
> exchangeable](#the-institutions-are-not-exchangeable-institution-0-holds-the-hub-bank).

> **Every figure in this subsection is a development check on the 1% sample
> and none of them may be quoted in the report, the deck or the paper.** They
> exist to show the code runs and behaves as designed, not to say what the
> system achieves. The tau behaviour diagnosed in Reading 4 is exactly what
> will not transfer: the sample's positive rate is **3.3%** against the full
> data's **0.102%**, which moves the class weights by an order of magnitude
> and with them every chosen threshold, and therefore every recall, precision
> and alert rate downstream of one. The quotable numbers come from
> `train-isolated` / `evaluate-isolated` on the full data, and do not exist
> yet.
>
> One claim here is **not** a sample measurement: that the isolated union's
> oracle ceiling equals the centralized one rests on an argument about the
> frozen visibility rule, not on this run. Its *figures* below are still
> sample figures, and its confirmation on the full data is still pending.

The sample thins the background to 1%, so **precision, false alarms per day
and every budget-chosen tau do not transfer**. The **ceilings** do, because
they are a property of the campaign edges and the assignment, which the
sample preserves exactly. Seed 0, L = 48, `--splits val test`.

**The argument: the isolated union's oracle ceiling must equal the
centralized oracle ceiling — with the 6-hour detection grid, the lookback and
the deadlines in force.**

This is a claim about the **frozen visibility rule**, not a measurement, and
**no figure is attached to it** until the full-data run confirms one. The
sample run is cited only as a **consistency check**: on both splits and at
all four targets the union's oracle recall and the centralized oracle's
agreed **exactly**, in every cell, which is what the argument requires and
would have broken it had they differed.

The 4.1 proposal made the same claim structurally, ignoring time. The
mechanism says why it holds *with* time too: if the centralized oracle detects a
campaign at time `t`, some window-local component held three of its accounts;
that component contains an account with two campaign counterparties; and
**that account's institution is an endpoint of both of those edges**, so it
sees the same component, in the same window, at the same `t`. Not merely the
same campaign — the same detection time, hence the same lead time and the
same side of the deadline.

*(The sample's centralized ceiling also lands on the full data's recorded
value at L = 48. That is expected rather than lucky — the sample keeps every
campaign transaction and thins only the background, and the oracle scores
laundering edges alone — but it is still a sample figure, so it is not
quoted here and the full-data ceiling stands on its own record in
§[stage 3.3](#stage-33-the-xgboost-baseline).)*

**Reading 1: an individual institution's ceiling is far lower, and it moves
the opposite way.** Mean over the 8 institutions of each institution's own
oracle recall, subset `all`:

| Target | val | test |
|---|---:|---:|
| 1.00 | **0.139** (0.038-0.192) | **0.194** (0.143-0.232) |
| 0.75 | 0.303 (0.192-0.385) | 0.350 (0.268-0.411) |
| 0.50 | 0.327 (0.269-0.462) | 0.413 (0.357-0.589) |
| 0.25 | **0.346** (0.231-0.500) | **0.442** (0.411-0.518) |

The same reversal as the structural proxy, now with time in force: a single
bank's reach is **worst** where the campaign is concentrated and **best**
where it is scattered, while the union's is flat. The dose-response the sweep
exists to measure therefore runs in **opposite directions** for the two
pooled numbers, which is exactly why they are reported separately and never
averaged into one figure.

**Reading 2 — WITHDRAWN on full data. On the sample, each institution
already achieves most of its *own* ceiling.** Test split, pooled
per-institution:

> **This reading does not survive the full data, and its prediction about 4.2
> is withdrawn.** On the full data an institution reaches **0.306-0.369** of
> its own ceiling, not 0.62-0.89, and the union reaches 0.500-0.600 of a
> ceiling *identical* to the centralized model's 0.760. The premise below —
> that an institution is already a strong detector on what it can see, so only
> evidence sharing has room — is a sample artefact of the ~3.3% positive rate.
> The table is kept because the prediction was made in advance and this is
> where it was made. Read it with [session
> B](#the-full-data-run-session-b-the-ceiling-holds-the-recall-does-not--done-2026-11-15).

| Target | recall | relative to its **own** ceiling | union recall | union, relative to ceiling |
|---|---:|---:|---:|---:|
| 1.00 | 0.125-0.170 | **0.62-0.87** | 0.679-0.804 | 0.76-0.90 |
| 0.75 | 0.230-0.313 | **0.66-0.89** | 0.786-0.857 | 0.88-0.96 |
| 0.50 | 0.286-0.368 | **0.70-0.89** | 0.804-0.839 | 0.90-0.94 |
| 0.25 | 0.328-0.404 | **0.74-0.91** | 0.839-0.857 | 0.94-0.96 |

(Ranges are across the seven operating points.) An institution's problem is
**not** that it is a weak detector on what it can see — it reaches 0.6-0.9 of
its own ceiling. It is that it cannot see. That is a prediction about 4.2 and
4.3 worth writing down before either runs: sharing **model knowledge**
(`fedavg`) addresses the part that is already near its ceiling, while sharing
**evidence** (`fedavg_exchange`) addresses the part that is actually missing.
If the two conditions separate anywhere, that is where.

**Reading 3: the approved reporting rules fire on real data, and the grid
extension earned itself on the first run.** Before the extension, institution
6 at target 0.75 had **no affordable tau** at `total_10` — no threshold on
the 16-point grid met 1.25 false alarms a day — and that cell was undefined,
leaving the pooled mean over 7 institutions. With the six new points it has
one, and **no cell on the sample is undefined any more**. That is the
clearest evidence the headroom was real: the missing operating point was
missing because the grid stopped too early, not because the detector could
not be operated.

**And on the sample the budgets mostly do not bind — which did NOT hold on
full data.** At the per-institution budgets, `per_inst_10/50/100`, the budget
binds in **0 of 8** institutions at every target: an institution that sees a
fraction of the traffic cannot raise 10 alarms a day even at the most
sensitive threshold on the grid, so "recall at 10 FA/day" is not a budgeted
operating point for it at all. Only the matched-total points bind, and only at
the tightest: **5-7 of 8** at `total_10`, **0-2** at `total_50`, **0** at
`total_100`.

> **Reversed on full data, and the name changed because of it.** Session B
> reports every per-institution budget point binding, `binding_fraction = 1.0`.
> A ~100× denser background puts the grid floor well above 100 alarms a day, so
> the budget sets the threshold rather than the floor. Whether a budget binds
> is a property of **data density**, not of being an isolated institution —
> which is exactly why `binding_fraction` is measured per cell and reported
> rather than assumed, and why these points are now called `per_inst_*` and
> not `uncapped_*` ([D6](#decision-log)).
> See [session B](#the-full-data-run-session-b-the-ceiling-holds-the-recall-does-not--done-2026-11-15).

This is what the `budget_binding` count exists to make visible: a binding cell
and a non-binding one must not be averaged into one "recall at B a day",
whichever way round the two conditions fall.

Deduplication is not cosmetic either: the union sheds **80-138** duplicate
clusters per cell at targets 0.75 and below, against **3-8** at target 1.0 —
as the mechanism predicts, since a fragmented campaign is seen by more
institutions at once and a concentrated one by about two.

**Reading 4: the sample run exits 3, at the LOW edge of the tau grid.**
Three of the 32 institution-cells chose **tau = 0.05**, the most sensitive
threshold on the grid — target 0.50 institution 2, and target 0.25
institutions 0 and 3; the same three before and after the grid extension,
which only added thresholds at the other end. That is the **opposite** direction from stage 3.3's
problem, which was taus pinned near 1 and prompted the near-1 tail, and the
mechanism is the sample itself: a 3.3% positive rate against the full data's
0.102% puts the per-window class weights around 30 instead of 495-3,461, so
scores are not crushed against 1 and campaign F1 is maximised by keeping
almost everything. On the sample this is expected and is one more reason its
taus cannot transfer. On the full data **either** edge has to be explained
before the numbers are used, and both runners now print **which** edge each
cell hit rather than only that it hit one.

*(No institution is `untrained` anywhere on the sample, so the two
per-institution means are identical here. Both are still printed, so a reader
never has to work out which one a number is. A fixture in the test suite
builds the case where they differ — and in it the only institution that can
see the campaign is one that had no positives to train on, which is the
conflation the second mean exists to prevent.)*

#### What stage 4.1 means for 4.2 and 4.3 — recorded before either is designed

Two findings of this stage combine into a constraint on what the federated
conditions can possibly buy, and it is written down **now**, before `fedavg`
is defined, so that it cannot be adjusted afterwards to fit a result.

**One: the isolated union already reaches the centralized ceiling.** Not
approximately — by the argument from the frozen visibility rule, exactly, and
with the detection grid and deadlines in force. Whatever a campaign's
structure, some institution holds an account with two of its counterparties
and therefore sees a qualifying component in the same window at the same
detection time. There is **no structural headroom**: federation cannot buy
"the cluster could not be assembled from one view", because it always can be.

**Two: isolated institutions are evidence-limited, not alert-limited.** Each
reaches **0.6-0.9 of its own ceiling** on the sample while its recall is a
fraction of the union's, and at the per-institution budgets the alert budget
binds in **0 of 8** institutions. An institution is not straining against an
alert cap and it is not a poor detector on what it holds. It simply holds
little.

**Therefore any benefit in 4.2 or 4.3 must come from improving the scorer** —
better features or better learning on the same visible edges — and **not**
from assembling clusters that could not otherwise be assembled, and **not**
from relieving alert pressure. That narrows what each condition is even
testing: `fedavg` shares learning, which is the mechanism still available;
`fedavg_exchange` shares evidence, which is the one the structural result
says has nowhere obvious to go unless partial evidence improves the *scores*
rather than the clusters.

**A null result for either is an expected possible outcome and is reported as
a finding**, not treated as a failure to tune — the same rule Phase 3 applied
to the GNN, declared here in advance for the same reason.

#### The full-data run, session A: the 96 boosters — done 2026-11-15

Ran in Kaggle commit mode on CPU, the IBM dataset as the only input. The
pre-flight passed (`scope and grid OK: 22 taus, top 0.9999999`, `cells: 96`),
`train-isolated` exited **0**, and `find`ing the model tree printed **97** —
the 96 institution-cells plus their parent. Evidence committed:
[`docs/reference/train_isolated.{md,csv,json}`](docs/reference/train_isolated.md).

| | Estimated | Measured |
|---|---:|---:|
| wall time | 2.5-4 h | **2.25 h** — 8,094s over the instrumented steps, 8,130s in the session log |
| per booster | 60-110s | **83.8s** mean, 79.1-111.1s |
| peak memory | 1.5-4 GB | **5,353 MB** |
| boosters written | 96 | **96**, none skipped |

Training came in **below** the optimistic end of its estimate. That does not
license merging sessions B and C: training was the half of the estimate
anchored on a measured Phase 3 number (~235s per central booster, scaled by
the measured 23.5% view), while evaluation is the half that is not, and it now
runs over seven operating points rather than four. The memory figure is not an
overrun either — the 1.5-4 GB estimate was for the training matrix alone, and
the pipeline already holds 3,168 MB before the first booster starts; 5.35 GB
of a 30 GB notebook is the two together.

The 96 boosters are **~170 MB and stay out of the repo**, per the standing
constraint. They live in session A's Kaggle version output and are attached as
an input to sessions B and C — which is why B3/C3 assert all 96 are present in
the first minute, before the scope and grid pre-flight.

#### What the 96 boosters say, before any detection is run

**1. The thin-positive machinery never fired, and was still the right
decision.** All 96 cells are `normal`: **0 untrained**, **0 thin**, and the
thinnest cell carries **1,003 positives** — a hundred times
`MIN_POSITIVES_TO_TRAIN`. Mean positives per cell is 1,598 on a mean 1,999,169
rows, a positive rate of 0.080%, with per-window class weights spanning
**435-4,015**. The tiering decided in §8 is therefore recorded as **taken in
advance and not binding on the full data**. It stays in the code: it cost
nothing, it is what distinguishes "this bank caught nothing" from "this bank
had nothing to learn from" if 4.2 or 4.3 ever produces such a cell, and the
alternative was finding out at evaluation time that a booster had never seen a
positive.

**2. Full visibility is the outlier; below it, the spread is flat.**

The thinnest per-institution positive count appears at target **1.0**, not at
0.25 — as stage 4.0 predicted, and for the reason it gave: at full visibility
one institution must be an endpoint of every edge of a campaign, which
concentrates that campaign in one view and starves the other seven, while at
0.25 every campaign is spread across many views and no view is starved. The
thinnest cell of all 96 is **target 1.0, seed 1, institution 2** at 1,003
positives.

Spread, as max/min of training positives within a target across all eight
institutions and all seeds, at **L = 48** — the widest definition, and the one
used for every row here:

| Target | Full data (3 seeds) | 1% sample, stage 4.0 (3 seeds) | 1% sample, stage 4.1 (seed 0) |
|---:|---:|---:|---:|
| 1.00 | **2.42** | 3.13 | 2.01 |
| 0.75 | 1.93 | 2.03 | 1.86 |
| 0.50 | 1.89 | 1.76 | 1.44 |
| 0.25 | 1.91 | 1.60 | 1.53 |

**The result: full visibility concentrates campaigns and starves some views,
and below full visibility the degree of fragmentation does not measurably
change how unevenly positives are spread.** On the full data target 1.0 stands
apart at 2.42, and 0.75 / 0.50 / 0.25 come out at 1.93 / 1.89 / 1.91 — flat,
with the three fragmented targets inside 2.2% of each other while target 1.0
sits 25-28% above all three. The sample's apparent monotone decline across all four
targets (3.13 → 2.03 → 1.76 → 1.60) is **not** what the full data shows: only
the first step of it survives.

So the sweep's four targets behave as two regimes, not four points on a slope.
That matters for how 4.2 and 4.3 are read: a difference between the 0.75, 0.50
and 0.25 arms cannot be attributed to "more fragmentation" via how thinly the
positives are spread, because on the full data they are spread equally thinly.
Whatever separates those three arms, if anything does, has to be something else.

*Why the stage 4.0 column differs from the figures quoted during the 4.1
proposal (3.13× at 1.0 against 1.60× at 0.25):* it does not — those are these,
and the reconciliation is recorded because an earlier draft of this table got
it wrong. That draft pooled **both** lookbacks, which is not Phase 4's scope
(L = 48 only) and inflated every stage 4.0 row — target 1.0 read 4.22× instead
of 3.13×, and the resulting claim that the full data was "roughly half the
sample's magnitude" was an artefact of mixing L = 24 into the sample column.
At L = 48 the two spreads are 2.42 against 3.13 at target 1.0, and at target
0.25 the **full data is higher than the sample**, 1.91 against 1.60 — so there
is no uniform attenuation to claim in either direction. Within a lookback,
max/min of `positives` and of `share_of_central_positives` are the same ratio,
so the column is definition-stable; the lookback filter was the whole of the
error.

#### The institutions are not exchangeable: institution 0 holds the hub bank

Institution 0 has the most training positives in **12 of 12** cells — every
target, every seed, no exception. That is not sampling noise and not an
artefact of the visibility search. It is a deterministic consequence of the
bank-to-institution assignment, and it has to be stated before any pooled
number is built on it.

**The mechanism.** `institutions.assign_institutions` sorts banks by
pre-cutoff endpoint volume descending and walks each into the institution with
the smallest current load, choosing `load.index(min(load))` — the **lowest
index** on a tie. At the first step every load is 0, so **the single largest
bank in the dataset goes to institution 0, always.** The assignment is also
seed-independent: it is computed from pre-cutoff volume alone, and only
campaign accounts are ever moved by the visibility search. That is exactly why
the row counts wobble with the seed while the ranking does not.

The objective is volume balance and it is met. What it does not equalize is
structure. Measured on the sample, where the whole bank table is in reach:

| Institution | Banks held | Load share | Largest bank | Its share of that institution's load |
|---:|---:|---:|---:|---:|
| **0** | 463 | 12.50% | **bank 70** | **33.6%** |
| 1 | 475 | 12.50% | bank 12 | 9.9% |
| 2 | 474 | 12.50% | bank 10 | 9.6% |
| 3 | 474 | 12.50% | bank 1 | 7.8% |
| 4 | 475 | 12.50% | bank 15 | 6.9% |
| 5 | 476 | 12.50% | bank 220 | 6.2% |
| 6 | 476 | 12.50% | bank 20 | 5.2% |
| 7 | 476 | 12.50% | bank 3 | 4.7% |

Loads are equal to within **one endpoint-slot** in 106,602. But bank 70 alone
is 4.20% of all pre-cutoff volume — 3.4× the next largest bank — so
institution 0 is *one hub bank plus 462 small ones*, while institutions 1-7
are *many small ones*. Equal volume, different shape.

**Why it surfaces in positives and not in rows.** On the full data institution
0 holds **2.0%** more training rows than the cross-institution mean, and
**44.2%** more positives:

| Institution | Mean rows | vs mean | Mean positives | vs mean |
|---:|---:|---:|---:|---:|
| **0** | 2,039,593 | **1.020** | **2,304.8** | **1.442** |
| 1 | 1,988,608 | 0.995 | 1,620.8 | 1.014 |
| 2 | 1,994,870 | 0.998 | 1,368.8 | 0.857 |
| 3 | 2,001,509 | 1.001 | 1,427.1 | 0.893 |
| 4 | 1,987,610 | 0.994 | 1,467.4 | 0.918 |
| 5 | 1,987,138 | 0.994 | 1,433.1 | 0.897 |
| 6 | 1,998,644 | 1.000 | 1,611.1 | 1.008 |
| 7 | 1,995,383 | 0.998 | 1,551.5 | 0.971 |

The row spread across all 12 cells is only 1.026-1.030×; the positive spread
is 1.89-2.42×. The asymmetry is the whole point: **reach, not ownership.**
Measured on the sample, campaign-account *ownership* is not biased toward
institution 0 at all — it owns 260 / 371 / 330 / 326 of the 3,114 campaign
accounts in the four cells checked, mid-pack or below, because at target 1.0 a
campaign's free accounts go to one uniformly drawn institution and at 0.25 the
local search spreads them, and neither favours index 0. What is biased is
*visible* campaign accounts per owned one — institution 0 against the other
seven, in the four cells measured:

| Cell | Institution 0 | The other seven |
|---|---:|---:|
| target 0.25, seed 1 | **2.80** | 2.36-2.63 |
| target 0.25, seed 0 | **2.73** | 2.37-2.57 |
| target 1.00, seed 0 | **2.03** | 1.51-1.85 |
| target 1.00, seed 1 | 1.75 | 1.67-**1.90** |

A hub bank is an endpoint of disproportionately many edges, so it sees campaign
accounts that other institutions own. Visibility here is an endpoint rule, so
**connectivity** — not volume, and not ownership — is what sets how much of the
fraud an institution can see.

The fourth row is the exception, and it is kept in view rather than dropped: at
target 1.0, seed 1, institution 0 is **mid-pack** at 1.75 against institution
2's 1.90. That is the expected interaction rather than a contradiction. At
target 1.0 a whole campaign lands in one uniformly drawn institution, which adds
seed-to-seed noise large enough to swamp the hub effect in a 1% sample; at 0.25
every campaign is spread and the hub effect reads cleanly. On the **full** data,
where the background is a hundred times denser, institution 0 is top in all
three target-1.0 seeds as well as the other nine cells — 12 of 12. The sample
shows the mechanism and the full data shows it dominating; neither on its own
would have been enough.

Reproduce both tables with `python scripts/run_institution_composition.py
--config configs/local.yaml` (~4s), which writes
`institution_composition.csv` and `institution_reach.csv` to
`artifacts/federation_dev/`.

**What this does and does not do to the per-institution mean.**

- It **rules out one reading**: neither pooled mean is an estimate of "what a
  typical bank achieves". There is no population of banks being sampled here
  — K = 8 is a construction, and one of the eight is structurally unlike the
  other seven. A mean over this panel is a mean over *this panel*.
- It does **not** invalidate the mean as the floor, for one reason that
  survives non-exchangeability: **the 4.2 and 4.3 comparisons are paired per
  institution.** Institution 0 appears on both sides of every contrast, so its
  atypicality cancels in the difference — which is the quantity the research
  question asks about. Non-exchangeability biases the *level* of the floor, not
  the *contrast* that is the result.
- It does not corrupt an interval either, because nothing in Phase 4 treats
  institutions as a random sample: the CIs are **per-seed bootstrap over
  campaigns**, never over the eight institutions. No standard error is
  computed across institutions anywhere, and none should be.
- What it **requires**, added before sessions B and C so the CSVs carry it:
  every pooled mean now prints its **median, min and max with the institutions
  that produced them**, over exactly the institutions the mean averages (the
  same denominator `n_institutions_in_mean` counts; undefined cells excluded
  from the spread as they are from the mean, never read as 0). Institution 0 is
  named as the hub holder in the report preamble, so the mean cannot be quoted
  as a typical bank without its range beside it.

A weighted mean was considered and rejected. Weighting by rows would move the
figure by about 2% and would answer a question nobody asked ("what does the
average *transaction* get?"); weighting by positives would weight each
institution by how much fraud it already sees, which is the very thing the
condition is measuring. The unweighted mean over a named, fixed panel,
reported with its spread, is the honest estimator — and the union is reported
beside it precisely because it does not average institutions at all.

#### The full-data run, session B: the ceiling holds, the recall does not — done 2026-11-15

Six cells, targets **1.00** and **0.75** at all three seeds, reloaded by
session C rather than re-run. Exit **3**, for one excluded cell — a reportable
outcome of the grid-edge policy, not a failure.

> **Provenance.** The figures in this subsection are read off session B's CSVs
> and were reported into this README before those CSVs were committed; B's
> reports cover two of four targets, so the complete set lands in
> `docs/reference/` after session C and these numbers are to be re-checked
> against it then. Every other figure in this README cites a committed file.

**1. The union's ceiling equals the centralized ceiling, exactly. The stage's
structural argument survives full data.** The union's test oracle recall is
**0.8928571** — 50 of 56 campaigns — at target 1.00 in both reported seeds,
against the centralized L = 48 ceiling of **0.893**. Not close: the same
number. This is the first confirmation on full data of the claim §5 rests on —
that eight institutions, between them, can in principle reach every campaign a
centralized model can reach, because a campaign's detectable component always
has an account whose institution is an endpoint of both of its edges. The
sample showed it; the full data shows it with 100× the background.

**2. And the union recovers far less of that ceiling than the centralized
model does. That is the result.** Test split, target 1.00, relative to the
relevant ceiling:

| Detector | seed 0 | seed 1 | raw campaign recall |
|---|---:|---:|---|
| one institution alone, against **its own** ceiling | 0.306 | 0.369 | — |
| the **union**, against the union ceiling | **0.500** | **0.600** | 0.446 / 0.536 |
| **centralized**, against the same ceiling | **0.760** | **0.760** | 0.679 |

**The union reaches the same ceiling and converts it into 0.16-0.26 less
relative recall.** Those two facts together localize the deficit: it is *not*
a visibility deficit, because the ceilings are identical and a ceiling is
exactly what visibility determines. What differs is how much of the reachable
set each arm's **scorer** actually finds. The gap is scoring, not structure.

*The reported figures are internally consistent, which is the only check
available before the CSVs land: 0.446 / 0.8928571 = 0.4995 and
0.536 / 0.8928571 = 0.6003 and 0.679 / 0.8928571 = 0.7605, reproducing the
three relative values to rounding.*

**3. This CONTRADICTS the prediction this stage wrote down, and the
contradiction is the useful part.** [Reading 2 on the
sample](#measured-on-the-1-sample--development-only-not-for-quotation) found
each institution already reaching **0.62-0.89** of its own ceiling and
concluded: an institution's problem is not that it is a weak detector on what
it can see, it is that it cannot see — so sharing **model knowledge**
(`fedavg`) addresses a part that is already near saturation, and only sharing
**evidence** (`fedavg_exchange`) addresses what is missing.

On the full data an institution reaches **0.306-0.369** of its own ceiling,
roughly **half** the sample's fraction, and the union reaches 0.500-0.600 of a
ceiling that is *identical* to the centralized one. So the premise is wrong on
full data: an institution is *also* a weak detector on what it can see, and
the union's shortfall sits entirely in scoring. Consequence for 4.2 and 4.3,
stated before either runs:

* **`fedavg` now has measured room.** There is **0.16-0.26 of relative
  recall** between the union and the centralized model at unchanged
  visibility. Sharing model knowledge is exactly the mechanism that could
  close a scoring gap, and the sample's reading said this room did not exist.
* The earlier expectation that a high union floor would leave 4.2 **little to
  do** is withdrawn. It was a sample artefact of the same kind as the
  positive-rate and spread artefacts already recorded: at a ~3.3% positive
  rate a crude detector looks near-ceiling, and at 0.102% it does not.
* It does **not** follow that `fedavg_exchange` has less room. Evidence
  sharing raises a view's ceiling, which these numbers do not bear on. The
  two conditions now have distinct, separately measurable targets rather than
  one being pre-emptively explained away.

*Not yet pinned:* the hand-off did not name the operating point these recall
figures were read at, and it matters — at `total_10` the union is volume-matched
to the centralized model, while at a per-institution budget point the union
spends up to 8 × B and a shortfall would be a stronger result still. The
figures above are therefore recorded as a localization of the deficit, and the
comparison is not quoted at a named operating point until the CSVs are
committed. Seed 2's figures were also not in the hand-off.

**4. The per-institution budgets DO bind on full data — the opposite of the
sample. This is what D6 resolved, and the points are now `per_inst_*`.** Every
per-institution budget point in every reported cell came back
`budget_binding = True` with `binding_fraction = 1.0`, against **0 of 8 at
every target** on the 1% sample. The mechanism is the one that has explained
every other sample/full-data reversal here: the full background is ~100×
denser, so the grid's most sensitive threshold now raises far more than 100
alarms a day, and the budget is what sets the threshold rather than the grid
floor. The flag is sound — `select_tau_for_budget` returns the *lowest
affordable* tau, so a chosen tau above the floor means the floor was
unaffordable — and `budget_binding` was built to be the authoritative per-cell
answer precisely so the name would not have to be. The name
`uncapped_*` asserted the opposite of the full data and was replaced; see
[D6 in the decision log](#decision-log)
for all three candidates and the reason the sample misled.

**5. One cell was excluded, and the grid cannot be extended to rescue it.**
Seed 0, institution 0, the **F1** point: the chosen tau was rejected at
**0.9999999**, the top of the grid. Policy applied as fixed in advance —
undefined, **excluded from both pooled means**, listed with its rejected tau,
never scored 0 — leaving that one pooled mean over seven institutions and
naming institution 0 in `undefined_institutions`.

This is a **representability** limit, not a short grid. The grid's tail is the
decimal ladder `1 - 1e-k`, and `1 - 1e-7` is its last rung that float32 keeps
distinct from 1.0: the next rung down, `1 - 1e-8`, *is* 1.0 in float32. Exactly
one float32 value lies between the grid top and 1.0 — `1 - 6.0e-8` — and the
grid stops short of it deliberately, because a threshold that close to 1.0
would keep whichever scores happen to round to exactly 1.0, which depends on
the build and the hardware. So the F1-optimal threshold for that cell is not
representable, and `MODEL_TAU_GRID` is already at its useful maximum. What
this points at is the one thing the grid's own docstring says to look at when
the top edge is hit: the **class weighting** — 435-4,015 on the full data —
which crushes scores against 1. That is a design decision, recorded here and
not changed mid-stage.

**6. A low-edge F1 tau is now a live risk, and it is concentrated at target
1.0.** Two cells chose an F1 tau of **0.1**, one grid step above the bottom:
seed 0 institution 3, and seed 1 institution 4 — **both at target 1.0**.

> *Corrected 2026-11-16.* An earlier version of this paragraph said the risk
> grows at targets 0.50 and 0.25 because "each institution sees more of each
> campaign, which pushes the optimum lower still". That has the direction
> backwards. Seeing **more** of a campaign moves the F1 optimum **up**, away
> from the floor: an institution's own ceiling *rises* as the target falls
> (0.139 → 0.346 on validation, [Reading
> 1](#measured-on-the-1-sample--development-only-not-for-quotation)), so the
> starved regime is target **1.0**, where one institution holds a whole
> campaign and the other seven see almost nothing. Both observed near-floor
> taus being at target 1.0 is the mechanism, not a coincidence, and it means
> the remaining risk is concentrated in the target-1.0 cells and decreasing
> as the target falls.

> *Superseded 2026-11-16.* This reading used to end by saying that if a cell
> did land on the floor the cell is **not** recorded and the session exits 3.
> That was the pre-registered rule, and it fired on `t100_s2`. It has since
> been changed, with explicit approval, to record and flag the cell: see
> [DECIDED: a low-edge F1 tau is recorded and
> flagged](#decided-a-low-edge-f1-tau-is-recorded-and-flagged--2026-11-16).

#### Session B produced 2 of 6 cells, and what that means — 2026-11-16

Session C's input check failed in 44 seconds, correctly: it asserted six of
session B's cells and found **two**. B wrote `t100_s0` and `t100_s1`.
`t100_s2`, `t075_s0`, `t075_s1` and `t075_s2` do not exist.

**What was known and what was inferred, separated.** The §5l session table
recorded B as *"done 2026-11-15: exit 3, one cell excluded at the grid top"*.
"Done" came from the hand-off. **"Exit 3" did not — it was inferred** from the
reported high-edge tau, because a high edge exits 3 after the reports are
written. The inference was reasonable and it was presented as a measured
outcome in a table of measured outcomes, which was wrong. It is withdrawn:
**B's exit code and wall time are unknown.**

Worse, two signals that B was incomplete were in the hand-off and were read as
reporting gaps rather than run gaps: the figures covered **seeds 0 and 1
only**, and the binding count was described as holding in *"both seeds"*. Both
were recorded at the time as things to pin down later. They were in fact the
evidence that B stopped after two cells.

**Why B stopped: what the runner's own logic allows.** A high-edge tau cannot
explain it — a high edge is recorded and the loop continues. The candidates
that *can* stop a run after two cells are:

| Cause | Signature |
|---|---|
| **the low-edge F1 tau rule** firing on `t100_s2` | `return 3` **before** the cell's CSVs and before any combined report, with `STOPPING, and NOT recording t100_s2` in the log |
| **the 12 h session limit** | identical on disk — 2 cells, no combined report — with a log that ends mid-cell and no message |
| an exception, or the kernel killed for memory | same on disk, with a traceback or nothing |
| a missing booster | ruled out: C3 loaded all 96 at L = 48 with 66 features |

The first two are indistinguishable from the files alone, which is why the
replacement plan opens with a **diagnostic session that costs seconds**
([§5n](backend/scripts/kaggle/run_on_kaggle.md)). **The discriminator is the
per-cell wall time**, and it is recoverable from B's own cells: the
`eval_seconds` column of each `*_institutions.csv`, summed over the eight
institutions and scaled by the **measured cell-wall-to-eval-sum ratio**,
**1.058-1.074** across the four isolated cells of the 1% sample dry run (see
[the calibration](#the-108-factor-is-a-measurement-and-is-now-published-as-a-range)).

* per-cell **under ~1 h** → two cells plus part of a third cannot reach 12 h,
  so B stopped on the **low-edge rule**;
* per-cell **4-6 h** → two cells plus one in flight *is* ~12 h, so B was
  **killed by the limit** and the 25-55 min estimate was 5-10× low.

**SETTLED — it was the low-edge rule.** The derivation was run on B's own
`*_institutions.csv` files rather than by re-measuring anything. The **only
measured quantity** is the eval sum; everything in the right-hand columns is
a **calibrated estimate**, because B's true per-cell wall clock was never
recorded:

| Cell | sum(`eval_seconds`), **measured** | calibrated wall, × 1.058-1.074 | |
|---|---:|---:|---:|
| `t100_s0` | **2,568.5s** | 2,717-2,759s | 45.3-46.0 min |
| `t100_s1` | **2,465.0s** | 2,608-2,647s | 43.5-44.1 min |

**Corrected 2026-11-28, twice.** First, the columns used to be one, headed
*sum(`eval_seconds`) × 1.08* but holding the **unscaled** sum beside the
**scaled** minutes — so 2,568.5s was labelled a *wall time* and read against
46.2 min, which is a different quantity. Second, **1.08 was a point estimate
sitting just above the range it summarised**: the ratio is measured at
**1.058-1.074** (mean 1.0687) and 1.08 exceeds its maximum, so the two cells
are published as intervals and the word "wall time" is replaced by
*calibrated estimate* throughout. The previous 46.2 and 44.4 min become
**45.3-46.0** and **43.5-44.1**.

**The conclusion holds across the whole range, which is how it is now
stated.** Two finished cells plus one in flight is **~2.10 h at the measured
sums alone** and **~2.25 h at the top of the calibration**. The 12 h limit is
excluded at every point in between, so the verdict does not depend on which
estimate anyone writes down — and nothing else on the list fits the
evidence. The second branch
above is therefore wrong on both counts, and the diagnostic session written to
test it is unnecessary: **the 25-55 min per-cell estimate was right**, not
5-10× low, and the two calibrated estimates are 43.5-46.0 min, consistent to
within 4% of each other at either end of the range.

That also removes the only reason the replacement plan was capped at three
cells a session. ~46 min a cell means 10 h of headroom is **13 cells**, so the
ten remaining cells fit in far fewer sessions — see [§5n](backend/scripts/kaggle/run_on_kaggle.md).

#### The 1.08 factor is a measurement, and is now published as a range

Asked directly, 2026-11-28: **was 1.08 measured, or assumed?** Measured — and
the session and both numbers are nameable.

It comes from the **Phase 4 dry run on the 1% sample of 2026-11-16**
(`scripts/run_phase4_chain.py --config configs/local.yaml`, `total_seconds`
1,311.3), the one run where **both** quantities were recorded for the same
cell: the isolated step's wall clock, from the chain payload's `timings`, and
the sum of the eight per-institution `eval_seconds`, from that run's
`phase4_isolated_institutions.csv`. Four cells, four pairs:

| Cell | isolated step, wall | sum(`eval_seconds`) | ratio |
|---|---:|---:|---:|
| `t025_s0` | 75.5s | 70.44s | 1.0718 |
| `t050_s0` | 70.5s | 65.64s | **1.0740** |
| `t075_s0` | 70.5s | 65.79s | 1.0716 |
| `t100_s0` | 66.2s | 62.60s | **1.0575** |

Mean **1.0687**, range **1.0575-1.0740**. So **1.08 was a point estimate just
above the maximum of the range it summarised**, and the previously stated
range of *1.05-1.11* is not reproducible from anything in this repository or
from the artifacts of either dry run. Both are retired in favour of the
measured interval.

**Three things follow, and they are why this is a section rather than a
footnote.**

**It is a calibrated estimate, not a wall time.** B's own per-cell wall clock
was never recorded; what exists is the eval sum and a ratio measured on a
different scale. Every figure derived this way now says so.

**The calibration is measured on the 1% sample and applied to full-data
cells.** That is a cross-scale borrow, and it was the weakest link in the
derivation — not the spread of the ratio, which is tight, but the assumption
that per-cell overhead scales the same way on 2M rows as on 20k.
**Quantified 2026-11-30, and it held:** D1 is the first session to record
full-data per-cell wall clocks beside its own `eval_seconds`, and wall / eval
comes to **1.0626-1.0651, aggregate 1.0636** across its six cells — inside
the 1.058-1.074 this calibration gives. The sentence that stood here, that
nothing in the repository could quantify it, was true when written and is
not now. The *other* cross-scale borrow from the same dry run, the
`fedavg / isolated` ratio, failed in the same session; see
§[6](#6-scope-runtime-and-where-the-sessions-cut).

**The conclusion is robust to all of it.** Two cells plus one in flight is
**2.10 h at the measured sums with no scaling at all** and **2.25 h at the
top of the calibration**. The 12 h session limit is excluded at every point
in that interval and would be excluded at five times the ratio, so the
verdict — B stopped on the low-edge rule, not on the limit — does not rest
on the calibration at all. A conclusion that survives the whole range of an
uncertainty is better stated that way than pinned to whichever point estimate
was written down first.

**The evidence is committed now.** The four pairs are
[`phase4_chain_sample_wall_calibration.csv`](docs/reference/phase4_chain_sample_wall_calibration.csv),
so the ratio is re-derivable from the repository. It was not: the cross-check
read `backend/artifacts/phase4_dev/`, which is gitignored, so that one figure
passed or skipped depending on whose machine ran it — the same defect found
and fixed for the dry-run figures on 2026-11-16, left in place here for one
figure. The committed `phase4_chain_sample.json` cannot serve: it is the
**2026-11-15** run (`total_seconds` 2,608.6) and carries the wall times but
not the `eval_seconds`, and pairing the two files gives ratios of 1.7-2.8,
which is a provenance error rather than a measurement.

#### If it is the low-edge rule: why, when it was supposed to be impossible

The policy said a low-edge F1 tau "should not happen at the full data's 0.102%
prevalence", on the stage 3.3 reasoning that class weights of 435-4,015 crush
scores toward 1 and push the optimum **up**. That reasoning was about the
**centralized** model, and it does not transfer to a starved institution:

* the selection rule maximises **campaign** F1, not edge F1. A campaign counts
  only when a cluster reaches **≥3 of its accounts at ≥50% purity**;
* an institution's own ceiling at target 1.0 is **0.139** on validation — it
  can reach almost nothing. At a selective threshold its components never
  reach three campaign accounts, so recall is ~0 and campaign F1 is ~0;
* with F1 ~0 everywhere selective, **any** detection beats none, so the
  optimum slides to wherever edges are numerous enough to form components at
  all — the grid floor.

So the operative quantity is not the dataset's prevalence but **how much of a
campaign the detector can see**, and the policy generalised from the wrong
one. The regime where that bites is **target 1.0**, which concentrates a
campaign into one view and starves the other seven — the same construction
session A measured as the outlier at 2.42× spread. Both of B's near-floor taus
(0.1, exactly one grid step above the 0.05 floor) were at target 1.0, in
different institutions in each of the two cells. The margin was one step in
2 of 2 cells, so a third cell reaching the floor is unsurprising.

#### DECIDED: a low-edge F1 tau is recorded and flagged — 2026-11-16

**This changes a pre-registered stop condition, with the user's explicit
approval, and is recorded as such.** The rule was fixed in advance precisely
so it could not be relaxed after seeing a result, so the change carries its
date, its reason, and what was rejected.

**The policy.** A chosen F1 tau at the **low** edge of `MODEL_TAU_GRID` is now
**recorded at the floor tau, flagged, and kept in the pooled means**. It is
not a stop and not an exclusion. `--stop-on-low-edge-tau` restores the
pre-registered behaviour for anyone reproducing it; `--allow-low-edge-tau` is
accepted and ignored, because what it asked for is now the default.

**Why recorded rather than excluded.** Excluding it would drop exactly the
starved institutions that demonstrate what fragmentation costs, which would
**raise the isolated floor** — the one arm that must not be flattered, since
every Phase 4 comparison is measured against it. A lone bank at target 1.0
with a ceiling of 0.139 cannot do that job, and **that weak number is the
finding, not an error**. The pre-registered reason for stopping was that a low
edge "means something is wrong with the training data, the weighting or the
grid" — a suspected bug. [The mechanism](#if-it-is-the-low-edge-rule-why-when-it-was-supposed-to-be-impossible)
is not a bug, so that reason no longer holds.

**Rejected, and why:**

| | Rejected policy | Reason |
|---|---|---|
| (b) | extend `MODEL_TAU_GRID` downward | touches a frozen definition, invalidates `t100_s0`/`t100_s1` (selected on the 22-point grid) so all 12 cells re-run, and answers a different question — *where* the optimum is. Worth doing as a follow-up study, not as the fix here |
| (c) | undefined, like a high edge | drops the starved institutions and flatters the isolated floor, as above |
| (d) | keep stopping | leaves the isolated arm unmeasurable at target 1.0, which is the cell the phase most needs |

#### The flag the recording policy required: `f1_degenerate`

Recording a floor tau is only honest if the report also says whether the curve
had a maximum at all. **When campaign F1 is ~0 at every threshold the argmax
is arbitrary** — it is settled by the deterministic tie-break in
`evaluation.best_tau`, not by the data — and the floor tau is not an optimum.
So, added in the same change and **before any cell ran under the new policy**:

| Added | What it is |
|---|---|
| `f1_best_value` | the best validation campaign F1 the sweep reached, i.e. the value **at** `tau_f1`. Recorded for every (institution, cell), beside the tau |
| `f1_degenerate` | true when `f1_best_value <= 0.01` |
| `f1_degenerate_epsilon` | **0.01**, fixed 2026-11-16 before any cell ran, carried in every row that uses it |
| `n_f1_degenerate`, `n_cells_with_an_f1_curve`, `f1_degenerate_fraction`, `n_institutions` | on **every** pooled row, union row and comparison row, exactly as the binding-budget count already travels with every pooled budget number. Counted over the **panel** since 2026-11-18, with `n_institutions` carrying the panel size so the denominator is never inferred from the survivor count — and [re-taken at assembly](#the-count-now-covers-the-panel-not-the-survivors) for a cell reloaded from an earlier session, which is what stops one report carrying two denominators |

**0.01 rather than exactly 0** because a curve flat at 0.004 is in the same
regime as one flat at 0.0, and demanding an exact zero would let one lucky
cluster in one window hide it. An institution with no booster has **no curve**,
which is not the same as a flat one: it is `None`, and out of both the
numerator and the denominator.

**The flag informs interpretation and must never select the comparison
point.** `f1` and `total_10` stay primary as designated in stage 4.1 — that
designation was justified independently, and letting a degeneracy count move
it would make the choice post hoc. Pinned by
`test_the_degeneracy_epsilon_is_fixed_and_its_boundary_is_inclusive` and
`test_degenerate_summary_excludes_cells_with_no_curve`.

#### C1's three outcomes, pre-registered before the run — 2026-11-16

Session C1 evaluates `t100_s2`, the cell session B stopped on, and it is the
**first cell ever evaluated under the recording policy**. That policy rests on
a diagnosis — a flat ~0 campaign-F1 objective whose argmax is settled by the
tie-break — which has not been checked against full data. So the three things
the run can say are written here **before** it says one of them. `C1g` in
[§5n](backend/scripts/kaggle/run_on_kaggle.md) classifies the result
mechanically from the cell's own rows, and prints the validation curve behind
the verdict in every branch.

| | What the run shows | What it means | What happens next |
|---|---|---|---|
| **(a)** | `LOW-EDGE F1 TAU` appears **and** `f1_degenerate` is **true** for those institutions | the mechanism is as diagnosed: flat ~0 objective, arbitrary argmax, the floor selected by the tie-break. The policy is doing what it was designed for | **proceed to C2** |
| **(b)** | `LOW-EDGE F1 TAU` appears but `f1_degenerate` is **false** | the floor is a **genuine optimum**, not a flat-curve artefact. The low-edge event is real, but the explanation in this README is **wrong** | **STOP.** The write-up is corrected before nine more cells are evaluated under an explanation that does not hold. `f1_best_value` and the full curve for those cells are reported |
| **(c)** | no `LOW-EDGE` line at all | session B stopped for a reason that has not been found | **STOP and investigate.** C2 does not run on the assumption that the cause is understood |

**Two of the three say stop**, which is the point of writing them down. **(b)**
is the one this exists for: a low-edge tau with a real maximum behind it would
be a finding about the detector rather than about a flat objective, and the
recording policy would still be right — for a different reason, with this
README asserting the wrong one. An explanation adopted after seeing which way
it fell would not be worth having. A **mixed** result counts as **(b)**: a
diagnosis that explains some of the event and not the rest has to be narrowed
before anything is built on it.

Why C1 runs alone rather than folded into C2: ~45 minutes buys a checkpoint on
a policy that has never executed on real data, and losing that checkpoint to
save the 45 minutes would be a bad trade.

#### C1's verdict: outcome (a), and the cell next to it — 2026-11-18

**C1 returned outcome (a).** `t100_s2` institution 1 is the only low-edge F1
tau, `f1_best_value` **0.0027**, and its validation curve is
0.0027 / 0.0022 / 0.0019 and then exactly 0.0 from tau 0.3 upward. The
mechanism is the one the recording policy was written for: a flat ~0
objective, an argmax that carries no information, the floor selected because
something has to be. The diagnosis in this README holds and C2 proceeds. The
nine artifacts are committed as
[`docs/reference/phase4_isolated_c1_t100_s2.*`](docs/reference/phase4_isolated_c1_t100_s2.md).

**The cell beside it is what C1 actually taught us.** Institution **2** of the
same cell has campaign F1 **exactly 0.0 at all 22 thresholds**. Its tie-break
therefore ran out of keys and fell on `best_tau`'s fourth — *"then the higher
tau"* — putting the argmax at the **top** of the grid, where it was rejected
as a high edge and excluded from the F1 pooled mean, leaving that mean over
**7 of 8**. The reason recorded beside it read *"the chosen tau is at the top
of the grid: the optimum lies beyond it"*, which is false for this cell: there
is no optimum beyond the grid and none anywhere.

**The same degeneracy, resolved in opposite directions by which end of a flat
line `max` happens to return.** Institution 1's curve is flat *enough* to be
degenerate but still ordered, so its argmax is genuine and lands at the floor,
and it is **recorded**. Institution 2's is exactly flat, so its argmax is the
tie-break and lands at the top, and it is **excluded**. Two cells, one
phenomenon, opposite treatments.

| | institution 1 | institution 2 |
|---|---|---|
| validation curve | 0.0027 at the floor, 0 from tau 0.3 | 0.0 at every one of the 22 points |
| what chose the tau | the argmax — a real, if tiny, ordering | the tie-break — nothing to order |
| edge | low | high |
| `f1_degenerate` | true | true |
| treatment | **recorded** and flagged | **excluded** |

#### DECIDED: a high-edge F1 tau has three reasons, and only one of them is a grid problem — 2026-11-18

**No number, threshold, matching rule or exclusion changes.** Every cell that
was excluded is still excluded, at the same tau, out of the same means. What
changes is the sentence beside it, plus one diagnostic count. Approved by the
user after the analysis below; implemented at **assembly time**, so no cell is
re-evaluated.

**The first-precedence reason, and the better diagnosis.** Institution 2's
**validation oracle ceiling is 0.0**, with `n_oracle_reachable = 0`. On the
split the threshold is chosen on, that institution can see no campaign well
enough for a *perfect* detector to reach one. The flat curve is not a property
of the booster at all — it is forced by the split, for any scorer. So the
first thing the report asks is not "was the curve flat" but "was there
anything there to find":

| precedence | condition | what the report says |
|---|---|---|
| 1 | val `n_oracle_reachable == 0` | `VAL_UNREACHABLE` — *no campaign is reachable on validation for this institution, so no threshold is selectable by any rule* |
| 2 | `f1_degenerate`, non-zero ceiling | `F1_CURVE_DEGENERATE` — *the curve is flat at or below the degeneracy epsilon: the argmax is the tie-break, which returns the highest tau, so no optimum exists rather than lying beyond the grid* |
| 3 | otherwise | `TAU_BEYOND_GRID`, **unchanged** |

**The precedent is already in the code.** `pooled_mean`'s docstring records
that a cell *"whose own ceiling is 0 is out of the relative mean only"* — the
same fact about the same kind of cell, for the same reason. This extends it to
the F1 point, where a zero ceiling does not merely make a ratio undefined but
makes the threshold unselectable. The exclusion stops being an accident of the
tie-break's direction and becomes a statement about the selection split.

**Only the F1 point.** `select_tau_for_budget` returns the lowest *affordable*
tau, so a budget point at the top of the grid is a statement about the budget
and not about any curve's maximum. Institution 2 is the proof from the other
side: zero validation ceiling, and **all six of its budget points defined**.

**It applies to the cells already written, without re-running them.** Both
inputs survive the per-cell CSV round trip — `n_oracle_reachable` in
`*_ceilings.csv`, `f1_degenerate` in `*_taus.csv`. The **curve** does not: it
lives only in the JSON of the session that evaluated the cell, and a reloaded
cell contributes only its seven CSVs, so a rule keying on the curve could not
have classified session B's cells at all. The session that assembles the
report re-derives the reason for every cell it reloads and prints what moved.

**Confirmed for session B from its own ceilings**, supplied by the user:
`t100_s0` institution 0 is val `oracle_recall` 0.0, `n_oracle_reachable` 0 —
the **same** case as `t100_s2` institution 2, not an optimum beyond the grid.
`t100_s1` has no zero validation ceiling anywhere, its lowest being
institutions 3 and 4 at one reachable campaign, which is consistent with its
F1 mean being over all eight. **Both high-edge exclusions observed on the full
data are the val-unreachable case**, and neither is the case the original
sentence described.

##### Rejected, and why

| | Rejected policy | Reason |
|---|---|---|
| (B) | record and flag, symmetric with the low edge | the only honest version **requires a re-run**: the curve gives the validation numbers, but val/test/stress across four subsets with bootstrap CIs at tau 0.9999999 was never computed. ~46 min a cell, to publish a number produced by a threshold the data did not choose |
| (C) | exclude every degenerate F1 cell, at either edge | internally consistent, and it **reverses the approved 2026-11-16 decision**. It would drop institution 1 from `t100_s2`'s F1 mean — the *highest* test recall of the seven, 0.2321 — taking the mean from 0.0944 to 0.0714. A changed result to fix a label |

##### The count now covers the panel, not the survivors

`degenerate_summary` was computed over the institutions left **in the mean**.
So an institution excluded *for* its degeneracy took its own flag with it:
`t100_s2`'s pooled F1 row read **1 of 7** over a cell holding **2 degenerate
curves out of 8**, and the one it omitted was the one whose threshold the flag
exists to warn about. A flag that hides the cell it exists to expose is worse
than a count that moves, so the count is now over **all institutions in the
cell** and `n_institutions` carries the panel size beside it, so the
denominator is never inferred from the number of survivors. `binding_summary`
is unchanged and still counts over the mean's own cells, which is correct for
it: a budget binds or does not bind for the cells being averaged.

This is the one number the change moves, and it is a diagnostic rather than a
result.

**Corrected 2026-11-18, same day: the change did not reach the cells it was
made for, and now does.** `degenerate_summary` runs inside `run_cell`, so it
governs a cell the moment that cell is evaluated — and nine of the twelve
cells were already evaluated. Their pooled and union rows are reloaded
verbatim from their own CSVs, which means session C3, the session that writes
the authoritative report over all twelve, would have published `t100_s2` at
**1 of 7** beside its own three cells at the new denominator: one table, two
denominators, and nothing on the page saying so. The fix is the one already
used for the exclusion *reason* — re-derive at assembly from what survives the
cell's CSV round trip. `_recount_degenerate_on_reload` reads the flags out of
the cell's own `*_taus.csv`, hands them to `degenerate_summary` itself so a
reloaded cell and a fresh one cannot mean different things by the number,
rewrites the five figures on every pooled and union row, adds `n_institutions`
to rows written before that column existed, and prints what moved. Run against
the committed artifacts it moves C1's 12 pooled and 12 union rows from `1 of 7`
to `2 of 8` (panel 8) and leaves C2's alone, which is correct — C2 has no
degenerate curve anywhere.

*A second, smaller thing the recount repairs:* C1's file disagreed with itself.
Counted over the survivors, the same cell read **1 of 7** on its validation
`recall_relative_to_own_ceiling` rows — institution 2's own validation ceiling
is 0, so it is out of that mean too — and **2 of 8** on the test and stress
rows of the same operating point. One denominator per cell was the point of
the change; now one denominator per report is as well.


##### The class of defect this was, because it will recur

Worth naming on its own, separately from the bug. This was not a wrong
computation. `degenerate_summary` was correct, its change was approved, it had
a test, and the test passed. What failed is that **the fix landed in the
function that computes the figure and not in the path that writes the report**,
and those are two different places whenever a report is assembled from inputs
some earlier session produced.

The shape, stated generally so it is recognisable next time:

1. a figure is computed by a function;
2. a cell's figures are **written once**, by whichever session evaluated it;
3. a later session **assembles** the report by reading those files back;
4. so a change to the function reaches only the cells evaluated *after* it —
   and the authoritative report is written by the session that evaluates the
   fewest.

Every correction to a per-cell figure in this project has to answer the
question "and what does it do to the nine cells already on disk?". Three have
now come up in two days and all three needed the same answer — re-derive at
assembly, from what survives the cell's CSV round trip: the **exclusions**
(2026-11-15, `_reloaded_cell_edges`), the **reason** beside an exclusion
(2026-11-18, `_reclassify_high_edge_reasons`), and the **degeneracy count**
(2026-11-18, `_recount_degenerate_on_reload`). The pattern is not a surprise
any more, and a fourth should be assumed rather than discovered.

**And the verifier did not catch it — that gap mattered more than the bug.**
Asked directly: `verify_phase4_crosscheck.py` passed **111 of 111** before the
fix, not 146 — the 35 new checks arrived with the fix in the same commit. But
the number is not the point. Re-running the verifier *exactly as it stood*
against the current tree gives 111 passed, 0 failed, 10 skipped, with the
stale count in place, because **the verifier covered the figure as the cell
shipped it and nothing covered the figure as the report would carry it.** It
even pinned C1's `n_f1_degenerate` at 1 and called it correct, which it is —
for that file.

What else was in the same gap, all of it now covered by the new `assembly_path`
section:

| Transformation at assembly | Covered before | Covered now |
|---|---|---|
| exclusions carried over from a reloaded cell (`_reloaded_cell_edges`) | unit test only | unit test + real rows |
| the reason beside an exclusion (`_reclassify_high_edge_reasons`) | unit test only | unit test + real rows |
| the degeneracy count and panel size (`_recount_degenerate_on_reload`) | **nothing** | unit test + real rows |
| `n_institutions` present on rows written before the column existed | **nothing** | real rows |
| one denominator across every row of a cell | **nothing** | real rows |
| idempotence, since C3 may reload a cell more than once | unit test only | unit test + real rows |

The distinction the table turns on is **unit test versus real rows**. The unit
tests drive these helpers with hand-built dictionaries — which is precisely how
the fix passed its own test while missing the cells it was written for. The
committed artifacts have NaNs where a column did not exist, strings where a
bool is expected, and a float32 tau round-tripped through CSV. `assembly_path`
runs the runner's own helpers over those files and checks what comes out.

Checked the only way this kind of check can be: by putting the bug back.
Reinstating the pre-fix behaviour turns six of the new checks red, including
*"C1 pooled_rows all at one denominator: claimed 1, recomputed 2"*. Before the
section existed the same reinstatement changed nothing at all.

**Still not covered, and stated rather than left implicit:** the D6
`uncapped_*` → `per_inst_*` rename lives in the C3 notebook cell rather than in
code, so no test or verifier touches it; and no figure of the twelve-cell
report itself is checked, because that report does not exist yet. When C3
writes it, both become checkable and should be checked in the same step.

##### Two consequences, recorded beside the pooled numbers

**1. The F1 point and the budget points are means over different institution
sets.** The F1 objective needs a campaign that is reachable on validation; a
budget constraint does not. `t100_s2` institution 2 is out of the F1 mean, in
all six budget means, and at `total_10` on test the **second best of the
eight** at 0.0714 — a working detector that lost its threshold, not a weak
one. **`total_10` is therefore the primary point with complete membership**,
and a reader comparing an F1 mean against a budget mean within one cell is
comparing over two different panels. `n_institutions_in_mean` and
`undefined_institutions` beside every row say which.

**2. The exclusion raises the isolated arm's F1 mean, and the direction is
stated rather than left implicit.** Entering the excluded institution at
recall 0 would move `t100_s2`'s F1 mean from **0.0944 to 0.0826** on test,
**0.0824 to 0.0721** on validation and **0.0583 to 0.0510** on stress —
**12.5% relative on every split**, since adding a zero to seven values is a
7/8 scaling. The exclusion is kept anyway, because the alternative is to
publish a number produced by `best_tau`'s tie-break rather than by the data:
the only tau the F1 rule could hand that cell is the top of the grid, where it
raises no alarms at all. An overstated isolated floor makes federation look
**less** useful than it is, which is the safer way to be wrong here — but it
is an overstatement, and both reports now say so where the number is read.

#### `t100_s0` and `t100_s1` do not need re-running — the value is backfillable

Both cells were written before `f1_best_value` existed. **They stand as they
are**, and a decision rather than a discovery at assembly time:

The value is already in each cell's `_summary.csv`, implicitly. The validation
row at the `f1` operating point was evaluated **at the chosen tau**, so its
`campaign_precision` and `campaign_recall` are the precision and recall at the
argmax, and campaign F1 is their harmonic mean, `2PR / (P + R)`.
`evaluation.select_tau` maximises exactly that quantity over the same
validation split with the same seed, so the maximum over the curve and the
value reconstructed from the row are the same number.

**Verified, not assumed:** over all 32 (cell, institution) pairs of the 1%
sample dry run — the one place both the curve and the summary row are on disk
— the reconstruction agrees with the measured curve maximum to
**≤ 2.22e-16**, one unit in the last place. It is not bit-exact, and the
reason is worth recording: the per-cell CSV stores precision and recall at 16
significant digits, so `1/26` comes back as `0.0384615384615384` rather than
`0.038461538461538464`. Against an epsilon of 0.01 and figures reported to
three decimals that is immaterial, but "exact" would have been the wrong word.
Only B's two cells carry a reconstruction at all; every cell from here on
records the measured value directly.

```
cd backend
python scripts/kaggle/kaggle_runner.py backfill-f1-value   # re-runs nothing
```

**What was called unbackfillable is derived instead — corrected
2026-11-18.** `t100_s0` institution 0's F1 point was rejected at the top of
the grid, so no validation evaluation was run at that tau and the *summary
row* holds nothing to reconstruct from. But its **validation oracle reaches no
campaign** (`n_oracle_reachable` 0, in `*_ceilings.csv`, which every cell
writes), and that forces campaign recall to 0 at every tau for any scorer — so
campaign F1 is 0 at every tau and the maximum over the curve is exactly
**0.0**. The backfill now records that as `derived_from_zero_val_ceiling`,
labelled so it can never be read as a measurement. An undefined F1 point with
a **non-zero** validation ceiling still gets `None`, never 0.

*The earlier claim that the gap "costs nothing" was true when nothing keyed on
the value, and is not true now.* `f1_degenerate` decides [which of three
reasons](#decided-a-high-edge-f1-tau-has-three-reasons-and-only-one-of-them-is-a-grid-problem--2026-11-18)
the exclusion is given, and every pooled row counts degeneracy over all
institutions — so a missing value would put the cell back outside a
denominator it belongs in, immediately after the denominator was widened to
include it. `f1_best_value_source` records which of the five cases each row
is.

**The gate is per ROW, not per cell — corrected 2026-11-18, and this is what
made the derivation reachable at all.** The backfill used to skip any cell
that already held a value anywhere: `"already has f1_best_value, left
alone"`. `t100_s0` holds a value for seven institutions and a gap for the
eighth, so it was exactly the cell that gate skipped — the cell the
zero-ceiling derivation had just been written for. A plain re-run would have
printed that it considered the cell and changed nothing. It now fills the gaps
and leaves every institution that already has a value alone, which protects
the other direction too: the backfill *reconstructs* a maximum from a summary
row, and a cell that recorded its own value from its own curve must never have
that measurement quietly overwritten. `--force` is the only way to overwrite
one, and nothing in the C3 run sheet passes it.

**Nothing is outstanding for a human here.** C3 runs the backfill itself, in
session, over the staged cells, before it asserts anything — step
[C3c2](backend/scripts/kaggle/run_on_kaggle.md) — and with the per-row gate
that run now reaches `t100_s0`'s gap. The earlier note that B's two cells
needed a backfill re-run *before* C3 was wrong about who does it and right
about what would otherwise happen: under the per-cell gate, neither a manual
re-run nor C3's own would have filled the gap.

**The assembly session refuses to write a report over cells missing the
column**, naming them and the command above, because a missing value would be
counted as not-degenerate and that is a different claim from not knowing.


#### The full-data run, session C2: the degenerate regime is target 1.0 only, and the union's F1 point is not comparable across targets — done 2026-11-18

Six cells — targets **0.75** and **0.50** at all three seeds — in 4.4 h,
2,604-2,755s each. **Exit 0**, and the artifacts say why rather than the
expectation: `tau_at_grid_edge` is empty in
[`phase4_isolated_c2.json`](docs/reference/phase4_isolated_c2.json) and no tau
row in any of the six cells carries a `tau_edge`, so there was no edge for the
session to exit 3 about. All nine files are committed as
[`docs/reference/phase4_isolated_c2.*`](docs/reference/phase4_isolated_c2.md),
session-scoped for the same reason C1's are.

**1. Zero degeneracy and zero grid edges across all 48 institution-cells.**
Every F1 point is defined, every chosen F1 tau lies between **0.9 and 0.995**
— the interior of the grid, nowhere near either end — and `f1_best_value`
runs **0.0317 to 0.3226** — 12 to 120 times the 0.0027 that `t100_s2`
institution 1 produced. All **288** budget points are defined and
all 288 bind.

This is the measured confirmation of the [risk-direction
correction](#the-full-data-run-session-b-the-ceiling-holds-the-recall-does-not--done-2026-11-15)
made on 2026-11-16, which reversed an earlier claim that the starved regime
deepened as the target fell. It does the opposite: an institution's own
ceiling *rises* as the target falls, the F1 optimum moves away from the floor
with it, and the degenerate regime exists **only at target 1.0**. The
correction was an argument from the visibility rule when it was made; it is
now a result.

**So the (A)+(D) policy binds on exactly 2 of the 12 cells** — `t100_s0` and
`t100_s2`, one institution each — and on none of the six C2 evaluated. *Nine
of the twelve are measured; the three target-0.25 cells are C3's and are
predicted clean by the same mechanism, not yet observed. If one of them is not
clean, this line is what has to change.* The denominator fix of 2026-11-18
moves nothing in C2 for the same reason: with every F1 point defined, the
panel and the survivors of the mean are the same eight institutions.

**2. NEW RESULT: the union's F1 point is not comparable across visibility
targets, because its price moves by a factor of 15 to 54.** This is a result,
not a caveat about one cell.

| Target | union recall at `f1` | its realised cost | union recall at `total_10` | its realised cost |
|---|---:|---:|---:|---:|
| **1.00** | 0.571 (seed 2) | **2,119.2 /day** | 0.339 | 3.0 /day |
| **0.75** | 0.500-0.625 | **39.0-74.5 /day** | 0.393-0.446 | 1.9-3.6 /day |
| **0.50** | 0.518-0.607 | **61.0-86.7 /day** | 0.268-0.411 | 1.9-4.0 /day |

Seed 2 is the only target-1.0 cell with committed artifacts; session B's two
reported **1,321-2,119 /day** across the three, and that lower bound is a
hand-off figure to be re-checked when C3 commits B's cells.

Read the `f1` column alone and the three targets look alike — 0.50 to 0.63,
no dose-response worth naming. They are not alike. They are the same recall
bought at prices that differ by up to fifty times, which is not a comparison
at all.

**The mechanism is the starvation the degenerate flag already marks, arriving
somewhere else.** At target 1.0 one institution holds a whole campaign and the
others see almost nothing, so their validation F1 curves are nearly flat and
the F1 rule hands them a very permissive threshold: **0.05** at `t100_s2`
institution 1, **0.1** at `t100_s0` institution 3 and `t100_s1` institution 4.
The union sums what its members raise, so it inherits the flood. On `t100_s2`
institution 1 alone raises **1,956.0** of the union's **2,119.4** summed false
alarms a day — **92%** — and institution 7, at tau 0.6, raises another 137.7.
Two institutions out of seven account for 98.8% of the cost.

**Two rules follow, and one thing deliberately does not change.**

- **A union F1 number is never quoted without its realised false-alarm
  rate.** `false_alarms_per_day` and `summed_false_alarms_per_day` are already
  on every union row and in the generated report's union table; the rule is
  that a quotation which drops them is reporting a recall at an unstated and
  wildly varying price. Every union F1 figure in this README carries its cost.
- **Cross-target comparison at the F1 point is confounded by cost and must
  not be made.** `total_10` holds alert volume fixed by construction — 1.7 to
  4.0 a day across all twelve cells, against a budget of 10 — and is the
  point that supports a cross-target reading.
- **Which points are primary does NOT change.** `f1` and `total_10` were
  designated in advance. Re-designating them now, on the strength of a result,
  is exactly the post-hoc move the pre-registration exists to prevent. The F1
  point stays primary and is reported with its price.

**3. And the union's ceiling equals the centralized ceiling at 0.75 and 0.50
too, now on committed evidence.** Session B confirmed it at target 1.00 from
figures reported before its CSVs existed. C2's union rows carry
`oracle_recall` **0.8928571** — 50 of 56 — at every one of its six cells,
identical to the target-1.00 value and to the centralized L = 48 ceiling of
0.893. The structural argument §5 rests on is now measured at three of the
four targets, from files in `docs/reference/`.

#### OPEN: should the union's F1 point exclude a degenerate institution? — proposed 2026-11-18

**Proposed, not implemented.** Nothing in the code or the artifacts changes
on the strength of this section; it exists so the decision can be made
deliberately rather than inside a commit.

**First, the asked question has a factual answer, and it is "it already
does".** The pooled mean's handling of a degenerate institution is: an
institution whose F1 point is **undefined** is out of the mean, whatever the
reason it is undefined; an institution that is **degenerate but defined** is
in the mean and carries the flag. The union applies exactly that rule
already — `operating` holds only the institutions with a tau at the point, so
an institution excluded under (D) or (A) contributes no alerts and no
outcomes to the union, and `t100_s2` institution 2 has no F1 rows in
[`phase4_isolated_c1_t100_s2_outcomes.csv`](docs/reference/phase4_isolated_c1_t100_s2_outcomes.csv)
at all. There is no asymmetry between the two pooled numbers to repair.

**So the question that is actually open is narrower:** should **option (C)** —
*exclude every degenerate F1 cell*, [rejected on
2026-11-18](#decided-a-high-edge-f1-tau-has-three-reasons-and-only-one-of-them-is-a-grid-problem--2026-11-18)
— be revisited **for the union only**, now that the cost of including a
degenerate institution is measured rather than hypothetical?

**What it would change, measured on `t100_s2`** — the one target-1.0 cell
with committed artifacts. Institution 1 is the degenerate-but-defined one
(`f1_best_value` 0.0027, tau 0.05):

| Union F1 point, test | with institution 1 | without it |
|---|---:|---:|
| campaigns detected of 56 | 32 | 23 |
| campaign recall | **0.571** | **0.411** |
| realised cost | **2,119.2 /day** | **≈163 /day** |
| institutions operating | 7 | 6 |

Nine campaigns are lost and the price falls thirteenfold. The recall figures
are exact — the union's detection set is the union of its members' sets, and
recomputing it from the committed outcomes rows reproduces 32 of 56 exactly.
The cost is `summed_false_alarms_per_day` minus institution 1's 1,956.0, so
it is an upper bound: the deduplication pass would take it slightly lower,
and that pass cannot be re-run from the artifacts.

**Recommendation: do not exclude.** Five reasons, in order of weight.

1. **It would be the same post-hoc move as re-designating the primary
   point**, which has already been refused this week. The exclusion would be
   chosen *because* of what the cost turned out to be. `degenerate_summary`'s
   own docstring states the rule it would break: *the flag informs
   interpretation and must never select the comparison point*.
2. **The direction of the bias is wrong.** Institution 1 has the **highest**
   test recall of the seven at the F1 point (0.232). Dropping it takes the
   union from 0.571 to 0.411 — it makes the isolated floor **lower**, which
   flatters whatever 4.2 and 4.3 go on to show against it. The existing
   [+12.5% overstatement](#decided-a-high-edge-f1-tau-has-three-reasons-and-only-one-of-them-is-a-grid-problem--2026-11-18)
   errs the other way deliberately, and for the stated reason that an
   overstated floor is the safer way to be wrong here.
3. **It does not actually fix the confound it would be adopted for.** At
   ≈163 a day the cell still costs 2-4x the 39-87 of the targets it is being
   compared against, because the remaining institutions' taus differ too.
   Cross-target comparison at the F1 point would still be unsafe, so the
   annotation would still be needed — and then the exclusion has bought
   nothing but a changed number.
4. **It would split the panel again.** The union's F1 point and the pooled
   F1 mean would then be taken over different institution sets within one
   cell, which is precisely the defect the
   [different-panels warning](#the-full-data-run-session-b-the-ceiling-holds-the-recall-does-not--done-2026-11-15)
   was written to expose, reintroduced on purpose.
5. **The cheaper instrument already exists and is already primary.**
   `total_10` holds volume fixed by construction and supports the
   cross-target reading the F1 point cannot. Nothing is unmeasurable without
   the exclusion.

**If it is wanted anyway, the form that costs least** is a **diagnostic
row**, not a changed primary: a second union row per cell at the F1 point
with the degenerate institutions dropped, `primary = False`, labelled the way
`per_inst_*` is labelled — reported, never the headline, and never the number
a 4.2 or 4.3 contrast is taken against. That keeps the published floor where
pre-registration put it while making the sensitivity visible. It is ~20 lines
in `run_cell` plus a schema row, and it would need C3 to re-run the three
0.25 cells only, since the nine reloaded cells could not gain a row they
never wrote.

**Not recommended in any form:** applying the exclusion to the pooled mean as
well, which is option (C) entire and was rejected on grounds that the cost
evidence does not touch.

#### The twelve-cell report, session C3 — done 2026-11-28

**Stage 4.1 is measured on the full data.** Session C3 evaluated the three
target-0.25 cells (2,720.0, 2,634.4 and 2,634.7 seconds, 2.25 h with the
pipeline build) and assembled the report over all twelve cells from its own
three plus the nine already on disk — session B's `t100_s0` and `t100_s1`,
C1's `t100_s2`, and C2's six. **Nine of its ten output files are committed**
as [`docs/reference/phase4_isolated.*`](docs/reference/phase4_isolated.md) —
the plain names, which is why C1's and C2's are session-scoped. Only
`phase4_isolated_complete.tar.gz` is left out, because it is a bundle of the
nine (see the Decision log, 2026-11-28). Between them they hold **96
institution-cells, 672 chosen taus, 8,064 summary rows, 1,008 union rows and
119,132 per-campaign outcome rows**.

**It exited 3, which was predicted before it ran and is not a failure.**
`tau_at_grid_edge` carries exactly three entries, all from target 1.0 and all
written by earlier sessions: `t100_s0` institution 0 and `t100_s2` institution
2 at the high edge, both **excluded** as the zero-validation-ceiling case, and
`t100_s2` institution 1 at the low edge, **kept and flagged** under the
2026-11-16 recording policy. C3's own three cells contributed none.

**The three target-0.25 cells came back clean, which C2's evidence had
predicted rather than assumed.** Zero degenerate curves and zero edge taus in
all 24 of their institution-cells. Across the twelve cells the degeneracy
count is now `0 of 8` at targets 0.25, 0.50 and 0.75 — nine cells — and `2 of
8`, `1 of 8`, `2 of 8` at target 1.0. The **(A)+(D) policy therefore binds on
2 of the 12 cells**, measured, where it was 2 of 12 with three cells predicted
on 2026-11-18. No `f1_best_value` is missing anywhere in the 96, and no
`uncapped_*` column name survives the D6 rename in any of the nine files.

**The union's ceiling is 0.8928571 — 50 of 56 — at all four targets**, one
value across all twelve cells. The structural argument of §5 rested on target
1.0 when it was made and on three targets after C2; it now holds at every
target in the frozen scope, from committed rows.

The two primary points, as pooled means over all institutions, test split,
`all` subset, campaign recall, given as the range over the three seeds:

| target | `f1` | `total_10` | union `f1` recall (cost/day) | union `total_10` recall (cost/day) |
|---:|---|---|---|---|
| 1.00 | 0.0663-0.0944 | 0.0424-0.0558 | 0.446-0.571 (1,321-2,119) | 0.339-0.446 (2.1-3.0) |
| 0.75 | 0.1094-0.1339 | 0.0536-0.0759 | 0.500-0.625 (39-75) | 0.393-0.446 (1.9-3.6) |
| 0.50 | 0.1116-0.1228 | 0.0402-0.0759 | 0.518-0.607 (61-87) | 0.268-0.411 (1.9-4.0) |
| 0.25 | 0.1094-0.1362 | 0.0402-0.0625 | 0.518-0.696 (53-253) | 0.286-0.393 (1.7-3.2) |

**Two things that table is not.** The `f1` column at target 1.0 is a mean over
**7** institutions in two of its three cells and over 8 in the third, against
8 everywhere else, so a down-the-column reading of `f1` is a comparison across
panels — the consequence recorded on 2026-11-18, now visible in the report it
was written for. And the union `f1` column's cost spans a factor of
[5.2 to 54.4](#known-limitations-and-open-questions) across targets, so it does not support a
cross-target reading either. `total_10` is the point that does, on both
numbers: volume-matched by construction, 1.7 to 4.0 alarms a day at every one
of the twelve cells. The report states all four targets' prices and both
exclusion derivations as of 2026-11-28; it stated two targets and one
exclusion when C3 wrote it.

#### The full-data run, sessions A to C3: the plan, and what each returned

Three CPU sessions in commit mode, cell by cell in
[`scripts/kaggle/run_on_kaggle.md` §5l](backend/scripts/kaggle/run_on_kaggle.md),
with the estimates below and no GPU quota consumed. **All of them have now
run**, and the Status column is observed rather than planned throughout:

| Session | Command | Inputs | Estimate | Status |
|---|---|---|---:|---|
| **A** | `train-isolated` — 96 boosters | the IBM dataset | 2.5-4 h | **done, 2.25 h, exit 0** |
| **B** | `evaluate-isolated --targets 1.0,0.75` — 6 cells | dataset + A | **2.5-5.5 h** | **2 of 6 cells written** (`t100_s0`, `t100_s1`), then **stopped on the low-edge F1 tau rule at `t100_s2`**, derived from its own `eval_seconds`. Its exit code was never observed; the earlier "exit 3" was inferred and is withdrawn |
| **C** | **superseded.** Its input check asserted six of B's cells and failed in 44s, correctly | — | — | replaced by sessions **C1-C3** in [§5n](backend/scripts/kaggle/run_on_kaggle.md) |
| **C1** | `evaluate-isolated --targets 1.0 --seeds 2` | dataset + A | **~0.8 h** | **done 2026-11-18 — [outcome (a)](#c1s-verdict-outcome-a-and-the-cell-next-to-it--2026-11-18), the pre-registered verdict that proceeds.** Institution 1 low-edge and degenerate as diagnosed; institution 2 excluded at the grid top with a curve flat at 0 and a **zero validation ceiling**, which is what the 2026-11-18 reason split came out of |
| **C2** | `evaluate-isolated --targets 0.75,0.5` — 6 cells | dataset + A | **~4.6 h** | **done 2026-11-18 — 6 of 6 cells, 4.4 h, [exit 0](#the-full-data-run-session-c2-the-degenerate-regime-is-target-10-only-and-the-unions-f1-point-is-not-comparable-across-targets--done-2026-11-18).** Zero degeneracy and zero grid edges across all 48 institution-cells, and the union's F1 point costs 39-87 false alarms a day here against 1,321-2,119 at target 1.0 |
| **C3** | `evaluate-isolated` (plain) — 3 cells **and** the report over all twelve | dataset + A + B + C1 + C2 | **~2.5 h** | **done 2026-11-28 — 12 of 12 cells assembled, [exit 3](#the-twelve-cell-report-session-c3--done-2026-11-28), as predicted.** Its three target-0.25 cells came back clean, as C2's evidence predicted; the three edge taus it reports are all from target 1.0 and were all written before C3 ran |

Session **C3** did exit **3**, as predicted here before it ran, and that is
correct rather than a new failure: it assembles its report from the nine reloaded cells together with
its own three, so B's excluded cell is part of the report C3 writes and C3
reports it. That was [a defect until 2026-11-15](#decision-log) — the reload
path carried the rows but not the exclusions, so the session writing the
authoritative report would have been the one session not to name them.

**Sizing, now measured rather than estimated.** B's two cells took 46.2 and
44.4 minutes, so the ten remaining cells are ~7.7 h in total. The split into
three is not about fitting 12 hours — one session would fit — but about what a
stop costs: C1 and C2 need only session A's boosters, so neither can be held
up by the other, and only C3 depends on the rest because only C3 assembles.
C1 is alone because it is the cell the pre-registered rule stopped and the
first to run under the changed policy.

The original three-session split was made when the total was estimated at
**7-14 CPU hours** against a 12-hour session limit: one session would fit the
optimistic end and lose everything at the pessimistic end. The split falls
where the work is already
resumable — `train-isolated` skips a finished booster, `evaluate-isolated`
resumes past a finished `(target, seed)` — so a session that runs out of time
costs the cell in flight and nothing else. Each long cell runs through
`subprocess` rather than `!` so its **exit code is in the log**, which is how
a commit-mode run makes an exit 3 unmissable, and each evaluation session
begins with a one-minute pre-flight that asserts the frozen scope and the
22-point grid before hours are spent.

#### Runtime on the full data

Revised now that the code exists and a performance defect was found in it:
the union's cluster pass was being handed fresh scorers, so it re-featurised
every window for every institution at every operating point, and a cell that
should take minutes hung. Each institution now owns one warm `CachingScorer`
that the per-institution evaluation and the union pass **share**; the cell
that hung now finishes in **151s** on the sample.

Per **institution-cell** on the full data: one booster (**measured 2026-11-15:
83.8s mean, 79.1-111.1s** on a view of ~2.0M rows, against a 70-110s estimate),
one evaluation across 3 splits and 7 operating points with the cache warm
(~150-280s, still an estimate), and one oracle pass for its own ceiling
(~40-90s, still an estimate).
Across the frozen scope's **96 institution-cells** (8 institutions × 4 targets
× 3 seeds, L = 48) that is **7-14 CPU hours** — one or two 12-hour sessions,
resumable per institution in `train-isolated` and per `(target, seed)` in
`evaluate-isolated`, so a lost session costs one institution or one cell
rather than the run.

## Decision log

| Date | Decision | Reason | Evidence |
|---|---|---|---|
| 2026-11-28 | **The twelve-cell report is filed under the PLAIN `phase4_isolated.*` names**, which is what C1's and C2's session-scoped names were reserved for | It is the stage 4.1 result rather than one session's evidence, and every existing pointer to "the report" — `phase4_crosscheck.md`, the run sheet's §5n, the artifacts index — was written against the plain names. The session-scoped files stay: they are the evidence for the gate verdict and for C2's two findings, and they are what `assembly_path` re-derives the reload path from | `docs/reference/phase4_isolated.*`; §[the twelve-cell report](#the-twelve-cell-report-session-c3--done-2026-11-28) |
| 2026-11-28 | **The 0.0357 decision threshold is named a RESOLUTION floor, not a seed-noise floor: it is 2/56, two campaigns, twice the smallest difference campaign recall can express.** The Phase 3 five-model-seed coincidence is recorded separately, as is 4.1's own across-seed spread | Campaign recall is `k / 56`, so the smallest expressible difference is **1/56 = 0.0179** and the floor is two of them — no estimation needed. It also equals the Phase 3 five-model-seed spread exactly, because that spread was **37, 39, 37, 39, 38 of 56** campaigns and any spread in a 1/56-quantised metric is a whole number of campaigns; the two readings are the same number written twice. **But the code's `SEED_NOISE_FLOOR` names a provenance that does not transfer to Phase 4**, which fixes model seed 0 and varies the *visibility assignment* instead, so the Phase 3 quantity is held invisible here. The corroboration that does come from Phase 4's own seeds is 4.1's across-seed spread of the pooled `total_10` mean — **0.0134 / 0.0223 / 0.0357 / 0.0223** at targets 1.0 / 0.75 / 0.50 / 0.25 — so the floor sits **at the top of the observed spread**. For a paired Δ it is deliberately **conservative**: those spreads carry assignment variance, and a paired difference is taken within a seed, where both arms share the assignment, the views, the ceilings and the boosters, so that variance cancels from the difference but not from the spreads. Erring that way can only call a real effect inconclusive, never the reverse | §[4a](#4a-what-the-00357-floor-is-and-what-it-is-not); `compare.SEED_NOISE_FLOOR`; `evaluate_baseline.csv` |
| 2026-11-28 | **TICKET, not done: rename `SEED_NOISE_FLOOR` and `below_seed_noise_floor` to say *resolution floor*.** To be done with 4.2's reporting code, not in a proposal | The name asserts the number was estimated from the seeds this phase varies, and it was not — it was estimated from Phase 3's **model** seeds, which Phase 4 holds at 0. The number itself does not change, and nor does any result; only the claim the column name makes about where it came from. **DONE 2026-11-30**, with the floor correction — see that row | `federation/compare.py` |
| 2026-11-28 | **Equal averaging weights are kept for a second and stronger reason than 'unweighted is untuned': any weighting requires the institutions to disclose training statistics, which D2's coordination does not grant** | The question is the first a reader will ask, because **institution 0 holds 44% more training positives than the panel mean** — the most in 12 of 12 cells — on 2% more rows, so an unweighted mean looks like it is discarding information. But weighting by `n_positive` publishes every institution's laundering-positive count, a **label-derived** figure, and weighting by `n_rows` publishes its volume. The condition's invariant is that models move and data does not; a weight vector computed from eight institutions' label counts is a second channel, and a condition that needs it is not the FedAvg analogue. `train_isolated.csv` carries those counts — which is why 44% can be quoted — but that is the researcher's view of a simulation, not something an institution in the condition is modelled as knowing. Reported instead: the hub's own paired difference sits in the per-institution sign count like any other, so 'averaging helps the thin and hurts the hub' is directly visible | §[3a](#3a-equal-weights-and-why-not-weighted-by-positives-or-rows); D2; `train_isolated.csv` |
| 2026-11-28 | **CONFIRMED against the code, not assumed: `fedavg` implements §1's order exactly — mask first, featurise once, eight predicts, per-edge mean, then threshold and cluster downstream. One runtime conditional is named, and NO code has to change before 4.2 runs** | Read rather than inferred: `averaged_scorer` wraps `isolated.masked_scorer`, which slices the visible rows and hands only those to the inner scorer; `predict_window_multi` returns an (8, n_visible) matrix and `.mean(axis=0)` takes the per-edge mean; the scatter back is 4.1's own code; thresholding, components and matching are all downstream. **The conditional**: `build_window_features_multi` shares the raw featurisation only when `vocabularies_agree(specs)`, and each institution's spec is fitted on its **own view**, so agreement is an empirical property of the data. Measured on the 1% sample at all four targets: all eight views carry all 15/15/7 values, so the fast path is the one the 1.03-1.12 ratio was timed on. Full-data agreement is more likely still — thickening a view can only add vocabulary — but unproven, since the 96 specs live with the boosters on Kaggle. If it failed, the fallback is **bit-identical** but up to ~8x the featurisation cost, which would break the 8.5-10.3 h estimate; the mitigation is one run-sheet line printing `vocabularies_agree` in D1's pre-flight, and no code. **The 'no code changed' status survives**: since the ratio was measured, no commit touches `fedavg.py`, `xgb_baseline.py` or `features.py`, and the one touching `isolated.py` (`531c9d1`) changed reporting downstream of scoring, not the compute path | §[1a](#1a-confirmed-the-implementation-is-that-order-with-one-conditional); `fedavg.averaged_scorer`; `features.vocabularies_agree` |
| 2026-11-29 | **PARTLY SUPERSEDED 2026-11-30 — the ratio stands as a sample measurement, the full-data hours derived from it do not; see the 2026-11-30 rows above.** **The fallback's cost is MEASURED, not estimated: 1.49-1.64x a cell, not ~8x.** One 1% sample cell run three ways on the same boosters — isolated, fedavg fast, and fedavg with `vocabularies_agree` forced `False` — on two cells. So the full-data fallback is **61-75 min a cell and 6.1-7.5 h for six**, against 42-51 min and 4.2-5.1 h fast | `t100_s0`: 86.9 / 90.9 / 142.7 s. `t050_s0`: 94.0 / 96.2 / 140.4 s. Featurisation is **8.0-8.4%** of a fast cell and **36.5%** of a fallback one, and the featurisation work rises **6.65x** rather than 8x because the per-spec standardisation already repeats on the fast path — only the raw half multiplies. The two paths' summary rows were checked **bit-identical**, as the design claims. **This answers the contingency-split question**: six cells still fit inside 12 h on the slow path with ~4.5 h of margin, so the fallback plan is not three cells a session and not two — it is six cells and a smaller margin | §[1a](#1a-confirmed-the-implementation-is-that-order-with-one-conditional); §[6](#6-scope-runtime-and-where-the-sessions-cut) |
| 2026-11-30 | **The COMPUTE PATH is pinned by hash, not trusted: D2's pre-flight asserts its clone scores identically to D1's.** 17 source files that could change a score, a tau, a cluster, a campaign match, a visibility mask or a split, hashed (sha256, CRLF normalised) and recorded at `dad9afc`. `D2b2` fails in minute one on any mismatch, naming each file and both hashes | D1 and D2 together produce the twelve cells the paired 4.2 − 4.1 comparison is taken over. Cells produced by two versions of the scoring code are not a paired comparison, and the difference between the versions would be indistinguishable from the effect being measured. The set is a **decision, not a sweep**: `federation/compare.py` is deliberately excluded because it computes differences *after* both arms exist, and so are the other conditions, the GNN, the Phase 3 reporting modules, `export` and `regression` — each named in §5p. **The manifest holds whatever SHA D1 printed**: the last commit to touch any of the 17 was `531c9d1` (2026-11-18), and all 15 commits from there to `dad9afc` leave every one byte-identical, verified by hashing each file at each commit. No file in the set contains CRLF in git, so the normalised hash equals the blob hash | `D2b2` in §5p; `hashes` evidence in the 2026-11-30 changelog entry |
| 2026-11-30 | **A DEVIATION from the 4.2 proposal, decided on the merits: the headline table is RELATIVE recall, not campaign recall.** The proposal pre-registered *mean paired Δ campaign recall*; `compare.headline()` emits `recall_relative_to_ceiling`, and the deviation is to keep relative and amend the proposal | **Recorded as a deviation, not as the code correcting the proposal** — *"the implementation wins"* was the wrong framing and is retracted: if the code's behaviour settles what the proposal said, the proposal constrains nothing. Kept because each arm is measured against **its own** ceiling and the ceilings differ across institutions **by construction** of the visibility targets, so a raw difference is not comparable between institutions in the way a relative one is. **The defence is the date**: 2026-11-30, while D1 was still running, so no 4.2 figure existed. **Consequence, measured not asserted**: Δ relative = Δ raw / ceiling_i, so a mean over institutions is a **ceiling-weighted** mean of Δ raw — the spread that bounds it is the **within-group** one, because the mean is over the eight institutions of one `(target, seed, point, split, subset)` group: at most **2.67x** at target 1.0, falling to 1.27–1.67x at target 0.25. It does not favour the hub — read off `total_10` alone, where all eight have three rows and neither F1 exclusion applies, institution 0's target-1.0 mean ceiling **0.1667** is *below* the **0.1882** panel mean. **Across** targets the factor is **2.28x** (0.4353 against 0.1910), which the per-target rule already forbids. Raw is quoted beside it at the same points, and the pre-registered *"compensates for starvation"* framing applies to both | §[4b](#4b-compare-conditions-fixed-in-writing-before-any-number-exists); `compare.headline` |
| 2026-11-30 | **FOUND, NOT FIXED: BOTH floors are constants where the metric's resolution is not — and the first version of this finding was itself wrong.** I wrote that every row has `n_campaigns = 56`, so 2/56 is two campaigns everywhere. **The check written to pin that sentence went red**: the denominator is constant *within* a (`eval_split`, `test_subset`) slice and differs across them — twelve slices, **ten distinct denominators**, from **2** (`stress`/`fully_observed`) to 76 | So the 0.0357 floor is **2.00 campaigns on the headline slice and something else everywhere else**: 2.71 on `stress`/`all`, 1.61, 1.36, 0.93 on `val`/`all`, 0.21–1.11 on `test`/`oracle_reachable`, and **0.07 campaigns on `stress`/`fully_observed`, where only two campaigns exist and the resolution is 0.5 — a floor 14x below what any real change can express**. It is under one campaign in **4,648 of the 8,040** defined rows, 58%, every one outside the headline slice; 8,040 is `pairs_compared` because the defined rows *are* the pairs. The **relative** column has the same defect *on* the headline slice: its resolution is one oracle-reachable campaign, `1/(n_campaigns x ceiling_i)` = **0.0323–0.1667**, so a flat 0.04 is worth 0.24–1.24 campaigns, under one in **146 of 190** primary-point rows and **46 of 46** at target 1.0, where it fires on everything non-zero. **One fix, not two**: express both in campaign units per row — `2 / n_campaigns` and `2 / (n_campaigns x ceiling_i)`. **Not applied**, because it changes a pre-registered quantity and D1 is in flight; `federation/compare.py` is outside the hashed compute path, so it will touch neither arm's cells. Until then the flag is informative on the headline slice's raw column and nowhere else. **APPROVED AND APPLIED the same day — see the next row; this one is left as the record of the finding** | §[4b](#4b-compare-conditions-fixed-in-writing-before-any-number-exists); `compare.SEED_NOISE_FLOOR`; `verify_phase4_crosscheck.py` section `relative_floor_and_weighting` |
| 2026-11-30 | **APPLIED, as a CORRECTION rather than a re-specification: both floors are now two campaigns rendered from each row's own denominator** — `2 / n_campaigns` for raw recall and `2 / (n_campaigns x oracle_recall)` for relative, which is two *oracle-reachable* campaigns. A group's floor is the **mean of its rows' floors**, the exact rendering of *two campaigns per institution*: if every institution moved by exactly two, the mean difference would equal the floor | **The headline slice is numerically unchanged, and that is the point** — `test` / subset `all` holds 56 campaigns, so the correction returns exactly 2/56 = 0.0357 and 0.04 there, and §8's pre-registered *"above +0.0357 at `total_10`, test, subset `all`"* criterion is untouched. That is what separates this from moving a threshold mid-stage. The pre-registered quantity is *two campaigns, twice the metric's resolution*; `0.0357` was that quantity computed at a denominator of 56 and then applied to slices whose denominators run 2 to 76. **Direction: stricter in nine slices, unchanged in one, LOOSER in two** — `stress`/`all` and `stress`/`no_shared_accounts`, both at 76 campaigns, where the constant was worth 2.71 and the floor is now 2.00 — and **no slice's rows pull both ways**. **What it corrects, over 4.1's real rows**: a uniform one-campaign move is flagged in all **1,008** per-institution groups where the constant flagged **420**, and a uniform 2.5-campaign move is flagged in **0** where the constant flagged **168**. **Made before any 4.2 number existed**: D1 does not run `compare-conditions` — D2h is the first and only place a 4.2 − 4.1 difference is computed — and `federation/compare.py` is outside the 17 hashed files, so neither arm's cells or scores are touched | §[4b](#4b-compare-conditions-fixed-in-writing-before-any-number-exists); `compare.FLOOR_CAMPAIGNS`, `compare.resolution_floor` |
| 2026-11-30 | **A zero denominator is ASSERTED, not guarded: `compare.NoResolution` raises rather than returning `inf` or `nan`.** 718 of the 8,040 defined rows carry no relative column at all — `oracle_recall` is 0 on 706 and `n_campaigns` is 0 on 12 — because `evaluate.recall_relative_to_ceiling` returns `None` at a zero ceiling | **A guard would have to invent a floor**: `inf` flags everything, `nan` and 0 flag nothing, and each is a claim about a difference nobody measured. Asserting is safe because it is measured: over all 8,040 defined rows, **no row carries a value for a metric and a non-positive denominator for it**, so a row that reaches the floor always has one. `stress`/`fully_observed` therefore produces **no relative rows at all**, which is the honest outcome for a slice whose ceiling is zero, and in the thinnest `oracle_reachable` cells the floor runs **above 1.0** — a slice that cannot express two campaigns cannot support the claim, and the flag now says so instead of passing. **The assertion fired once, inside the cross-check written to pin the correction**: the per-slice direction was first taken from each slice's *minimum* `n_campaigns`, and `val`/`oracle_reachable` has cells where the oracle reaches nothing, so that minimum is 0. The direction is now measured per row over the **8,028** rows with a positive denominator | `compare.NoResolution`; `verify_phase4_crosscheck.py` section `relative_floor_and_weighting` |
| 2026-11-30 | **RENAMED with the fix, closing the 2026-11-28 ticket: `SEED_NOISE_FLOOR` → `FLOOR_CAMPAIGNS` (the integer 2) plus `resolution_floor()`; the row fields `seed_noise_floor` / `below_seed_noise_floor` → `resolution_floor` / `below_resolution_floor`, with `floor_campaigns` beside them** | The name was **imprecise** before and **false** after: the quantity is now literally the metric's resolution per slice, and nothing about it is a seed-noise estimate. 4a logged the rename on 2026-11-28 as belonging with 4.2's reporting code, and this is that code. `floor_campaigns` travels on every row so one row states the quantity as well as its rendering, the way the degenerate counts travel with a mean. **Historical artifacts keep the old names** — `backend/artifacts/phase4_*/`, `docs/reference/phase4_chain_sample.md` — because they are records of runs that happened. The one surviving `SEED_NOISE_FLOOR` in the run sheet is `D1d`'s dated note of the assertion the in-flight D1 session actually ran | §[4a](#4a-what-the-00357-floor-is-and-what-it-is-not); `compare.FLOOR_CAMPAIGNS` |
| 2026-11-30 | **THE 1% SAMPLE'S `fedavg / isolated` RATIO DID NOT HOLD AT FULL SCALE, and D1 is what measured it: 1.03-1.12 predicted, **1.302-1.528** measured, the aggregate understated **1.32x**.** D1's six cells took **21,639.6 s of evaluation and 6.39 h of wall clock**, against a plan of 4.2-5.1 h - which is the *fallback* column's range, not the fast one. **D2 is re-derived from D1's own full-data numbers**: 4.1's eval sums for the remaining six cells (14,448.6 s, 4.3% cheaper than the six D1 ran) x the measured ratio x the measured wall/eval = **5.56-6.52 h**, cross-checked by D1's own per-cell wall x6 at **6.30-6.47 h**, so **6.1-7.0 h with 5.0-6.4 h of margin** once pre-flight, the twelve-cell assembly and `compare-conditions` are added. The margin is **thinner than the fast plan assumed** - 5.0-6.4 h against ~6.5-7.5 h - and nowhere near binding, so the six-cells-a-session split holds | The caveat was already written and was the right caveat: a ratio measured on 20k rows applied to 2M, with nothing in the repository able to quantify it. What is new is the quantity. This is **the second runtime figure from the 2026-11-16 dry run to be corrected after the fact**, after the 2026-11-28 `eval_seconds` labelling correction - and the first to be wrong rather than mislabelled. The estimate's *conclusion* survives, as B's did: 12 h was never at risk | §[6](#6-scope-runtime-and-where-the-sessions-cut); `verify_phase4_crosscheck.py` section `session_d1` |
| 2026-11-30 | **The OTHER cross-scale borrow from the same dry run HELD, and the 1.08-factor section's “nothing in the repository can quantify it” is retired.** D1 is the first session to record full-data per-cell **wall clocks** beside its own `eval_seconds`, so wall / eval is now measured at full scale: **1.0626-1.0651, aggregate 1.0636**, inside the **1.058-1.074** the sample's four committed pairs give | The two borrows differ in kind, and that is the lesson to carry: a ratio between **two clocks on the same code path** scaled, while a ratio between **two different amounts of work** did not. Every per-cell wall figure derived from `eval_seconds` rests on the one that held | [the 1.08 factor's section](#the-108-factor-is-a-measurement-and-is-now-published-as-a-range); `docs/reference/phase4_chain_sample_wall_calibration.csv` |
| 2026-11-30 | **The fallback's full-data cost is UNQUANTIFIED, the hours derived from it are retired, and the stop is KEPT.** The sample measured the fallback at 1.49-1.64x a cell; D1 then measured the **fast path** on full data at 1.302-1.528x - *inside that range* - so neither the sample's ratios nor the gap between its two paths transfers, and `D1d2` / `D2d2` no longer quote 1.49-1.64x as a full-data cost | **Ground two is untouched**: a firing is a finding about fragmentation, not a scheduling event, which is the reason the stop exists. What the 2026-11-29 measurement still establishes is what it was taken for - the fallback is **not ~8x**, so the contingency is not three cells a session. The only indication left is the sample's own fast -> fallback multiplier, ~1.45x, which on D1's measured 6.39 h puts six fallback cells near **9.3 h** and leaves **~2.2 h** inside the limit rather than the ~4.5 h recorded on 2026-11-29 - an indication, not a budget, since it is the same kind of borrow that has just failed | §[1a](#1a-confirmed-the-implementation-is-that-order-with-one-conditional); `run_on_kaggle.md` D1d2 / D2d2 |
| 2026-12-04 | **SESSION F IS WRITTEN and not run: twelve cells, eight of them committed files under `scripts/kaggle/f/`, and `d2`'s slot does a different job.** D2's `d2` asked whether eight specs inside a cell agree on their vocabularies; the centralized arm is `K = 1` - one booster, one spec, nothing to disagree with - so F's `d2` is the **environment gate** instead: xgboost's version against Phase 3's recorded **3.4.1** printed **before anything is fit**, the thread count recorded for the first time in this project, and a **stop** if less than 18,000 MB is available against the matrix's measured 15,907 MB peak | The gate is only worth something before the fit. A version match **excludes** a library change as the cause of a reproduction deviation; a mismatch makes one **attributable**, and Kaggle runs the latest container image so a mismatch is likely rather than alarming - what matters is that it is in the log before the number exists rather than argued about after. Memory is the only thing here that stops, because a session dying inside a 234-second fit leaves no artifact and no traceback. And `evaluate-centralized` returns **0 only** - no exit-3 path for a tau at a grid edge, unlike the other evaluate commands - so `Fg` checks the tau itself rather than reading it off the exit code | `run_on_kaggle.md` §5q; `scripts/kaggle/f/`; `tests/test_session_cells.py` |
| 2026-12-10 | **PRE-REGISTERED, before the analysis is written: the topology control group, as the instrument that separates *sees less* from *trained on less*.** Stage 4.4's +0.308 compares a model trained on **9,111,385** rows and 7,070 positives against institutions trained on **1,003-2,526** positives each. Equal ceilings rule out structural confounding and say nothing about training volume. The hub control group separates them **by construction**: every edge of a `FAN-IN`, `FAN-OUT` or `GATHER-SCATTER` campaign has the hub as an endpoint, and the frozen rule is *sender's institution **or** receiver's*, so the hub holder sees **100 %** of that campaign at every target while training on one eighth of the data. `G_treatment - G_control` differences out everything that is not visibility | **The damaging outcome is named first**: a gap in both groups at a similar size means +0.308 cannot be attributed to fragmentation, and both the paper's framing and the contribution statement change. Three limits are recorded before any number exists - `G_control` is the *non-visibility* difference and not the volume effect specifically; the panel's 1.25-a-day budget share is **asymmetric across groups** and under-attributes to visibility, so the contrast runs at `total_10`, `per_inst_10` and `f1`; and the control's floor is **2/20 = 0.1000** against the treatment's 2/36, so the DiD is resolved no finer than two campaigns of the smaller group and a null may be a **resolution** null. The metric is **raw** recall: the per-campaign oracle reach is not committed, so no per-group ceiling exists - which costs a difference of differences nothing and is stated rather than worked around | README stage 4.5; `docs/reference/phase4_{isolated,centralized}_outcomes.csv` |
| 2026-12-07 | **A standalone project document is added at `docs/project_overview.md`, and it SITS BESIDE this README rather than replacing it.** Its 61 figures are re-derived by a new `project_document` cross-check section, which parses each claim **out of the document** and compares it against the artifact it came from - so editing the document without the artifact agreeing fails the suite. Confirming its Phase 3 figures for the first time corrected three: the L = 48 GNN deficit is **0.043**, not 0.044; the median lead time spans **67.2-68.2 h** across the two horizons rather than sitting at 67; and the feature count is **66 at both lookbacks** - the 58-column matrix is the `no_format` ablation with 8 payment-format columns dropped, not L = 24. Two more were tightened: volume balance is **one endpoint-slot in 106,602**, not “within 3%”, and 4.2's per-institution `f1` difference is **+0.040** | **Replacing this README was rejected**: `CLAUDE.md` makes it the authoritative working document, the project's rule keys every change to it, and `tests/test_session_facts.py` parses it - so moving it would break the instruction, the rule and the test at once. The two documents have different readers and different cadences, and what makes two authoritative documents safe is the thing that caught the 2026-11-30 cell-list drift: a mechanism comparing them, not an intention to keep them in step. The document's GNN reading was corrected rather than carried - *+0.007 at L = 24* is true at **20.3 alert clusters a day against 3.8** and inside the seed spread, and at a matched budget the baseline leads at both horizons, which is what the document's own §3 says to read | `docs/project_overview.md`; `scripts/verify_phase4_crosscheck.py` (section `project_document`); the cross-check reporter |
| 2026-12-07 | **THE STAGE 4.4 RESULT: fragmentation costs recall, and federation does not close the gap.** `centralized - union(isolated)` at `total_10`, test / subset `all`, relative: mean **+0.308**, **12 of 12** cells positive and **12 of 12** clearing the floor, range **+0.22 to +0.42** - exactly the interval pre-registered on 2026-12-01, and 8.6x the floor at the mean. `centralized - union(fedavg)` is **+0.350**, also 12 of 12: the gap to fedavg is **wider** than the gap to isolated, so FEDERATION CLOSES THE GAP is **not** met. FRAGMENTATION IS FREE and CENTRALIZED IS WORSE THAN THE UNION are both excluded at 12 of 12 | The denominators are **measured equal** on this slice (0 of 96 val/test comparisons differ), so it is a pure detection difference. **The f1-versus-budget asymmetry recurs and still has no mechanism**: at `f1` the gaps shrink to **+0.150** and **+0.105** and the order reverses - fedavg closes more of the gap there - which is the same asymmetry 4.2 found and whose threshold-stability explanation was tested and dropped on 2026-12-04. Recorded as a description across two independent contrasts, not as a finding. One model seed against twelve fragmentations, `n_independent_runs = 1`, so all the spread is the union side's | `docs/reference/phase4_centralized.*`; `docs/reference/phase4_compare*`; `scripts/verify_phase4_crosscheck.py` (section `centralized`) |
| 2026-12-07 | **A PRE-REGISTERED STOP FIRED AND NOTHING STOPPED, and the condition it fired on was written too broadly.** `union_ceiling_equals_centralized` came back `agrees: false`; `compare-conditions` exited **0** and the headline printed. The stop lived in the README's prose while the code wrote a `checks` field - the **fourth instance** of *an intention written as a fact*. Both halves fixed: the decision is now `compare.ceiling_stop_required`, `compare-conditions` returns **5** on it, and the scope is `compare.CEILING_EQUALITY_SPLITS = ("val", "test")` - **narrowed from “anywhere”**, because the equality's only evidence was the 1% sample's 32 comparisons, which are 4 targets x 1 seed x (val, test) x 4 subsets and never ran `stress` | **The two objects compared are not the same object.** Centralized is the **unmasked** oracle's reach; the union is the union of the **masked** oracles' reach. Masking removes rows, the oracle's clusters are components of laundering transactions only, and the frozen rule needs purity >= 0.5 **and** >= 3 accounts - so a component too impure to match in the whole graph can split into one that matches in a restricted view. Measured: **0 of 96** in-scope comparisons differ; on `stress` the union reaches **57 of 76** against **56 of 76**, and `stress/oracle_reachable` carries the same campaign as a membership difference of 1. **57 > 56 forces the direction** but the counts cannot say whether the sets are nested - no artifact records oracle reach per campaign, and that is not claimed. The denominator's share of the stress difference is **+0.0054** at `total_10` and **+0.0080** at `f1`, below that slice's 0.0357 floor but of the same order, so every row now carries `denominators_identical`, `subset_membership_identical` and `pure_detection_difference` | `federation/compare.py`; `kaggle_runner.py`; `tests/test_federation_compare.py` |
| 2026-12-07 | **THE REFIT IS DETERMINISTIC ON THIS MACHINE - measured, and it is the evidence the thread-count question never had.** Two refits of the same configuration, **1.52x apart on the clock** (231.9 s against 351.4 s), produced **byte-identical boosters** (`xgb_model.json` sha256 `99940294c10d063d…`, 2,089,958 bytes both times) and **0 columns moved** over 336 groups of the summary rows, plus identical taus, ceilings and all **13,272** per-campaign outcome rows | Compared on **values**, as a multiset per (target, point, split, subset), because run 1's seed labels were the defect under repair. `f_environment.json` records **4 CPUs, affinity 4, OMP unset, nthread unset** on both runs, so this bounds **run-to-run** non-determinism at that thread count to **zero** and does **not** settle sensitivity to a different count - which is what Phase 3's unrecorded count would have been. With the exact reproduction, what is left is: Phase 3 fit at four threads too, or the fit is insensitive over the range that matters. Run 1's rows are **committed** as `phase4_centralized_run1_*` so the measurement is re-derivable rather than resting on a download folder | `docs/reference/phase4_centralized_run1_*`; `docs/reference/f_environment_run1.json` |
| 2026-12-06 | **SESSION F's FIRST RUN: every pre-registered risk came back clean, and it stopped at exit 4 on a cell LABEL that nothing was checking.** The reproduction gate was **exact** - recall 0.6964285714 against 0.6964285714, delta 0.0000000, ceiling and tau exact, xgboost **3.4.1 on both sides** - and then `compare-conditions` found **336 duplicated pairing keys**, each appearing 3 times. Cause, confirmed from the written rows: `summarize` and `outcome_records` report the **detection run's** seed, which for every other condition *is* the cell's seed because the run happens once per cell; this arm runs once per **model** seed and replicates, so the last splat stamped model seed 0 into all twelve cells. Fixed at the **write site** - `_cell_identity(target, seed)` re-applied last at all three - plus a library guard that raises before `run()` returns, `Fg` section 5 on the written CSV, and a pre-registered **144** in section 6. The taus were right throughout, so two of the four files disagreed about which cell a row belonged to and nothing compared them | **Three checks touched the defective rows and each looked just past it** - the same family as the session-facts regex that went quiet on an unanticipated input and the presence check that could not see a contradiction. Invariance counts distinct **values** and is blind to the label; the row count was right, because 1,008 rows on 336 keys is still 1,008 rows; and the budget identity printed *“0 of 432 differing”* when **432 was itself the cross product** (48 keys at 3 × 3) and 144 is the right denominator - a sign count over an unregistered denominator, in a phase whose own rule is that every count states its denominator. **Not deduplicated**: 1,008 rows is the right number of rows and dropping two thirds of a correctly sized output would have hidden the defect. `centralized.py` is outside `Fb2`'s 17 hashed files, verified byte-identical, so the 4.1 and 4.2 arms are untouched. The re-run also **measures** the refit's determinism instead of inferring it from one exact match | `federation/centralized.py`; `scripts/kaggle/f/fg_soundness.py`; `tests/test_federation_phase4.py` |
| 2026-12-04 | **A gap in the session-facts mechanism, found by using it: its regex assumed a session is named like `D1` and session **F** - one letter - was invisible to it.** The check passed by finding no row to compare rather than by comparing | **A mechanism that goes quiet on an input it did not anticipate is exactly the failure that file exists to prevent**, so this is logged rather than quietly fixed: the regex is now `\w+`, and the reason is in a comment beside it. It was caught the first time a new session was added, which is the cheapest moment, and by the test itself refusing to pass - it demanded F's facts in the README before F had any | `tests/test_session_facts.py` |
| 2026-12-04 | **THE STAGE 4.2 RESULT: score averaging does not clear the floor at the primary point, and the mechanism proposed for the pattern around it DID NOT SURVIVE testing.** Per-institution `total_10`, test / subset `all`: mean **−0.0145** relative and **−0.0050** raw, 4 positive and 8 negative, **inside its own floor in all twelve cells** — and **0 of 132** cells clear it across every split and subset. The pre-registered *does not work*, declared 2026-11-14. The union at the same point is **worse than null**: mean **−0.0417**, past the −0.0357 harm line, with **51 of the 67** floor-clearing cells negative | A threshold-stability mechanism was proposed from the 24 headline rows and **tested against the full comparison before publication**. It failed on both premises. (1) A budget does not remove selection: the arms choose different taus in **96 of 96** institution-cells at `per_inst_50` and 92 of 96 at `total_10`, with median |Δtau| as large as f1's. (2) The gain does not sit where 4.1 was pathological but in the **opposite** place — **−0.2436** mean gain in the 3 cells where 4.1's tau was ≤0.2, **+0.0833** in the 60 where it was >0.9, correlation with 4.1's tau level **+0.376**. And the asymmetry is not f1-versus-budget at all: **`per_inst_50`, a budget point, beats f1 in 11 of 11 slices** and is the only per-institution point where any cell clears the floor. **Dropped.** What is published instead is the budget gradient as a description, the universal tau compression (4.2's cut lower in 88-96 of 96 cells at every point) as the one solid fact, and **no mechanism** | §[4.2's result](#9-the-result--run-2026-12-04); `verify_phase4_crosscheck.py` section `comparison` |
| 2026-12-04 | **A THIRD timing figure did not transfer, and the one that keeps transferring is a different kind.** D2's six cells: **7.20 h wall, 6.78 h eval**, against 5.56-6.52 h ratio-based and 6.30-6.47 h direct — **11.2% over**. `fedavg / isolated` came to **1.633-1.749** (aggregate 1.690) against D1's 1.302-1.528, and the **±1.5%** per-cell spread the direct estimator rested on is **±8.5%** across four targets: a lower visibility target costs about **13% more** a cell | The three failures are a mislabelled sum (2026-11-28), a cross-**scale** borrow (2026-11-30, 1.32x), and a cross-**scope** borrow at the same scale (this one). The survivor is **wall / eval**: 1.058-1.074 on the sample, **1.0636** in D1, **1.0608** in D2. So the rule holds across all four — **a ratio between two clocks on the same code path transfers; a ratio between two different amounts of work does not** — and 4.4's own estimate is the second kind, so F prints a calibration line rather than trusting it | §[6](#6-scope-runtime-and-where-the-sessions-cut); `run_on_kaggle.md` §5p |
| 2026-12-04 | **The byte-identity of the 4.1 arm is now checkable rather than a measurement only one run saw.** All four digests recovered from D2's archive and recorded: the returned `phase4_isolated_summary.csv` and the committed one both hash to `30f64f7b9228e694ea30eaaf0628e74b9f51bbc0032e9aa7087a0138207949cf`, and the two unions both to `140e7c6b4bab37d787f32562b2c3ec74116c3486d70903ea0e8d4dc8698427d9` | The equality itself is history and cannot be recomputed, but the committed files' digests are now **asserted by the cross-check**, so an edit to the published 4.1 arm after the comparison ran would surface instead of silently changing what 4.2 was measured against. The injection harness that verifies the two artifact-reading sections is committed as `tests/test_crosscheck_injections.py` for the same reason: verification that lives in a scratchpad is unverified the moment the machine is cleaned | `twelve_cell_fedavg`'s sha256 checks; `tests/test_crosscheck_injections.py` |
| 2026-12-04 | **The cross-check covers stage 4.2's report and the comparison BEFORE any figure from them is quoted: two new sections, `twelve_cell_fedavg` (31 checks) and `comparison` (35).** Together they re-derive the twelve-cell report's row counts, its reload split, its exclusion set, its 1,152 ceiling rows against 4.1's, the superset relation to D1's, the degeneracy counts and the panel denominators; and the comparison's pairing (**8,040** per-institution and **1,008** union pairs, **0** dropped), its denominator agreement, its row structure, and every floor verdict with its denominator | **The 2026-11-30 undecidable pre-registration came back exactly: 168 rows**, 84 per-institution and 84 union, all on `stress/fully_observed`, and 0 for the relative metric - derived before the comparison existed. Verified by reinstating **seven bugs in the DATA rather than the code**, since these sections read artifacts and a code edit would not touch them: a moved ceiling, a changed row on the reload path, a tau back at the grid floor, the excluded cells paired anyway at 8,064, an undecidable row given a verdict, the zero-ceiling slice producing relative rows, and a disagreeing denominator. **All seven caught**, each by the check meant to catch it | `verify_phase4_crosscheck.py` sections `twelve_cell_fedavg` and `comparison`; [`phase4_crosscheck.md`](docs/reference/phase4_crosscheck.md) §5h and §5i |
| 2026-12-01 | **D2's thirteen artifacts are filed under the PLAIN `phase4_fedavg.*` and `phase4_compare.*` names** — the twelve-cell report's nine files with the 23 MB of outcome rows among them, and the comparison's four. `phase4_fedavg_d2.tar.gz` is gitignored on the same ground as 4.1's and D1's bundles. **D1's nine session-scoped files are SUPERSEDED and kept**, not deleted | Two things were established before the files were filed rather than after. **The twelve-cell report is an exact superset of D1's**: all **4,032** of D1's summary rows matched 1:1 on the natural key and **no column differs anywhere** — a cleaner result than 4.1's equivalent check, which found a 1-ULP `duration_h` drift on its reload path. And **the comparison used the published 4.1 arm**: the `phase4_isolated_{summary,union}.csv` that came back inside D2's archive are **byte-identical** to the committed ones, so the 4.2 − 4.1 differences are against exactly the numbers this README publishes, not against a re-run. D1's files stay because they are the record of what D1 produced, and the superseded-by relation is stated rather than implied | `docs/reference/phase4_fedavg.*`, `phase4_compare.*`; the repository inventory; `.gitignore` |
| 2026-12-01 | **FIXED, the same day it was found and before it reached any published file: the retrain provenance.** `retrained` is now **keyword-only with no default** on `centralized.as_model` and on `centralized.run`, so a caller cannot assert a provenance by saying nothing; `BOOSTER_SOURCES` holds one sentence per case; every row carries `training.source` **and** `training.retrained`; `run()` reports `retrained`, `any_retrained` and `booster_sources` per model seed; `booster_provenance()` accepts a bool or a per-seed mapping and **raises on a missing seed**; the runner prints the provenance per seed and a retrain says so in the report's own first paragraph; and the dev chain derives its `centralized_retrained_here` instead of asserting it | **A default would have reintroduced the defect exactly** - the old hardcoded *"not retrained"* was a caller saying nothing and a row claiming something. This is the **third instance** of *an intention written as a fact* and the **first fixed before publication**: no centralized artifact is committed, so nothing published was ever wrong, which is the one circumstance in which this pattern is cheap. Safe while D2 is in flight: `centralized.py` is outside `D2b2`'s 17 hashed files and D2 never calls it. Four tests, two of them structural - they assert the parameter is keyword-only **with no default**, because that is the property, not the string | `federation/centralized.py`; `kaggle_runner.py`; `run_phase4_chain.py`; `tests/test_federation_phase4.py` |
| 2026-12-01 | **The reproduction gate is TWO CAMPAIGNS, not 5e-3 - revised before approval, because 5e-3 sits below one campaign.** Campaign recall moves in steps of 1/56 = **0.0179**, so a 5e-3 gate could only ever fire on a one-campaign move, which is precisely the smallest thing the one unexcluded mechanism produces. The gate is now the phase's own frozen floor, **0.0357**, and a deviation under two campaigns is **reported, not attributed** | The question asked first was whether the thread count could be pinned instead, which would justify a strict gate. **It cannot**: `XGBParams.booster_params()` never sets `nthread`, and `train_baseline.{csv,json,md}` record the hyperparameters, the xgboost version, the rows, the memory and the timings but **no core or thread count** - the only `os.cpu_count()` in the project is in `gpu-check`, a different session on a GPU notebook, uncommitted. So the third explanation is named as unattributable rather than ruled out, and F records `os.cpu_count()` so the gap does not repeat. One campaign is ~0.02 relative against an expected effect of +0.22 to +0.42, **5-10%**, so a sub-floor deviation cannot change a conclusion. The ceiling half stays strict at 5e-4: it is a deterministic set operation with no fit, no threads and no reduction order | §[4.4](#6-pre-registered-outcomes); `train_baseline.json`; `models/xgb_baseline.py` |
| 2026-12-01 | **ESTABLISHED, and it revises 4.4 before approval: Phase 3's centralized booster was NEVER SAVED, so stage 4.4 is a train plus an evaluate.** `train_baseline.csv` records it written to `/kaggle/working/models/xgboost_centralized_L48_s0`, but §5g runs `train` and `evaluate` in **one session** and its what-to-send-back list asks for the reports and CSVs and **not the models**; the GNN sections ask for their output to be saved and §5g never does; nothing downstream consumed it (`compare-models` reads two outcomes CSVs and no model, session A trains its own 96 *isolated* boosters); no booster is committed; and the dev chain retrains it. So it only ever existed inside a run, and §5m's *"attach the Phase 3 training output"* assumed an output nothing asked anyone to create | **The runtime barely moves and the standing of the comparator does.** The train leg is **measured** at 35.7 + 114.0 + 234.5 s = **6.4 min** on the full data, so F is ~15 min to ~1 h against the ~2 h allowed; the new constraint is **15,907 MB** of peak memory in the matrix build, the largest single step in the session. But the comparator is now a **refit**, not Phase 3's object, so the reproduction check becomes a **gate**: it is the only evidence that 0.696 / 0.780 is this run's number too. Two of the three explanations for a mismatch are pre-excluded - the tau cannot move (superset grid, falling validation curve) and the code cannot have drifted (`xgb_baseline.py`, `windows.py` and `features.py` are hashed) - leaving non-determinism in the refit, which is a finding and not a thing to tune | §[4.4](#stage-44-the-centralized-arm-inside-the-phase-4-cell-grid--implemented-2026-11-15); `train_baseline.md`'s timing table; `verify_phase4_crosscheck.py` section `centralized_proposal` |
| 2026-12-01 | **A DEFECT in the retrain path, found while establishing the above and NOT fixed in the same step: the runner prints that the report records a retrain, and the report does not.** `centralized.run()` returns no retrain flag, `phase4_centralized.{json,md}` carry none, and `centralized.as_model` hardcodes `training={"source": "phase 3 centralized booster, not retrained"}` - false in every row on the path 4.4 now has to take. `run_phase4_chain.py`'s `centralized_retrained_here: True` is a hardcoded literal in a different script, not a report of the fact | **The third instance of the 2026-11-30 pattern**, *an intention written as a fact*: the print claims what nothing made true. Left unfixed deliberately - 4.4 was asked for as a proposal, and this is a code change - but it is a **prerequisite for F**, not a tidy-up: a run whose rows read *"not retrained"* reports a comparator it did not use. Safe to make when approved: `federation/centralized.py` is not among `D2b2`'s 17 hashed files and D2 never calls it | `federation/centralized.py:174`; `kaggle_runner.py` `command_evaluate_centralized`; §[4.4](#stage-44-the-centralized-arm-inside-the-phase-4-cell-grid--implemented-2026-11-15) |
| 2026-12-01 | **PROPOSED, NOT RUN: stage 4.4's full-data run, with its outcomes pre-registered.** One detection run at model seed 0 replicated over the twelve cells, **1,008 rows**, **no training** if Phase 3's booster is attached, **~1 h** in one session `4-4-f-centralized`. The booster is **cited**; only the measurement is re-run, for four reasons that are all about shape rather than about the model - Phase 3's rows are keyed by model seed so `paired` has nothing to join on, the primary point `total_10` exists per subset **nowhere** in the Phase 3 record (its budget table has no `test_subset` column), the columns the floor and the pairing need are absent, and citing the number would make the reproduction check compare the record with itself | The difference is taken from each arm's **union** and never from the per-institution mean, which is the average of a part; it is paired per cell with **n_pairs = 1**, and the centralized side carries **no variation** (`n_independent_runs` 1), so all the spread is the union's. Expected **+0.22 to +0.42** relative recall at `total_10` - 5.5-10.5x the two-campaign floor - from 0.72 against the union's measured 0.30-0.50. **'Fragmentation is free' is declared in advance** as a real outcome, because the union under-spends its 10-a-day budget at 1.7-4.0 where centralized spends 7.58. The reproduction check's benign explanation is **pre-excluded**: Phase 4's grid is a superset of Phase 3's and the validation curve falls from its 0.99 peak, so a wider search cannot move the tau | §[4.4](#stage-44-the-centralized-arm-inside-the-phase-4-cell-grid--implemented-2026-11-15); `verify_phase4_crosscheck.py` section `centralized_proposal` |
| 2026-12-01 | **A session's FACTS are pinned across the two documents that state them, not the four strings whose drift was noticed.** The 2026-11-30 slip was a cell list enumerated in the run sheet and in this README with nothing comparing them; a test for the Kaggle notebook titles would not have caught it. `tests/test_session_facts.py` now **parses every fact out of the run sheet** - notebook title, Add Input rows, cell order, pre-registered exit codes - for every section with a settings table, and requires this README to carry them. The sheet is the single source: nothing is listed twice, and a new session extends the suite with no edit | **One source beats two agreeing sources**, and two of the five checks need no second document at all: the order line against the cells actually present (which the 2026-11-30 slip fails on its own) and the settings table against the rows-to-tick table. Two weaknesses were measured while building it, both fixed and both recorded in the file: (1) reinstating the slip left the cross-document check **green**, because the changelog entry *describing* the slip contains the slip's own text - a check on what is true now must not be satisfiable by a record of what used to be, so the dated log rows and the Changelog are cut from the haystack; (2) a presence check cannot see a **contradiction** - replacing the session table's title with a wrong one stayed green because the right one appears in prose above - so the title and the exits are compared **cell by cell** against that table instead | `tests/test_session_facts.py`; `run_on_kaggle.md` §5o / §5p; §[6](#6-scope-runtime-and-where-the-sessions-cut)'s session table |
| 2026-11-30 | **D1's nine artifacts are filed session-scoped as `phase4_fedavg_d1.*`**, the report and seven CSVs with the outcome rows among them; `phase4_fedavg_d1.tar.gz` is gitignored. **D1's six cells are session evidence and are superseded once D2 assembles the twelve-cell report** | Exactly C1's and C2's convention: the plain `phase4_fedavg.*` names are reserved for the authoritative twelve-cell report, and the bundle is excluded on the one ground 4.1 used - it stores files that are already tracked individually a second time. The outcome rows are committed because 4.1 tracks C1's, C2's and the twelve-cell one, so leaving D1's out would be the divergence | `docs/reference/phase4_fedavg_d1.*`; `.gitignore`; the repository inventory above |
| 2026-11-30 | **A NAMED PATTERN, on the user's instruction, now that it has happened three times: an INTENTION WRITTEN AS A FACT.** A README sentence saying *what the code now does* is written in the same commit as the change meant to make it true, and nothing checks the second half. (1) `degenerate_summary` 2026-11-18: the figure's fix landed in the function and not in the assembly path, while the prose described the figure as correct. (2) `backfill-f1-value` 2026-11-18: documented as filling the gap the zero-ceiling derivation was written for, while its per-cell gate skipped exactly that cell. (3) §4b 2026-11-30: *"where the floor cannot be cleared, it now says so"* - it did not; such a row carried `below_resolution_floor` true like any other small difference | **A `checker.text` check is not a behaviour check.** It pins that the sentence exists, which is why all three sentences were green in the cross-check while two of them were false. The mitigation is specific: a claim of the form *"the code now does X"* needs a **value check or a test for X**, not only a prose check for the sentence - which is how (3) was fixed (84 / 924 / 13.29 as `checker.check` figures and five tests, with the prose checks kept beside them). Distinct from the assembly pattern under *“The class of defect this was, because it will recur”*, which is about **where** a fix lands; this one is about a **claim outrunning the code** | §[4b](#4b-compare-conditions-fixed-in-writing-before-any-number-exists); [the four-step shape](#the-class-of-defect-this-was-because-it-will-recur); `verify_phase4_crosscheck.py` |
| 2026-11-30 | **A floor that is a slice's whole range is marked UNDECIDABLE, not below the floor.** `stress`/`fully_observed` holds two campaigns, so two campaigns is the largest difference it can express: every difference there would be flagged whatever any arm did, and a column of those flags reads as *no effect*. Such rows now carry `floor_decidable` false, a `floor_undecidable_reason`, and `below_resolution_floor` **null**, and are excluded from every below-floor count — **84 of the 1,008** per-institution groups, plus 84 union rows, so **168** in D2's report, all `campaign_recall`, all on that one slice; **0 of 924** for the relative metric. This also **retracts a paragraph written earlier the same day** which said the flag already reported an unclearable floor: it did not | *"No effect of the required size is expressible here"* and *"no effect"* are different claims, and the project separates them elsewhere — an unreachable campaign is not a missed one, and a degenerate `f1` cell is undefined rather than zero. The test is the floor against the slice's **own range**, not against 1.0: `max_expressible_difference` is 1.0 for raw recall but `1 / oracle_recall` (to **13.29**) for relative, which is why a flat 1.0 would have wrongly marked **14** `val`/`fully_observed` groups whose floor is 9.1% of their range. Per row it reduces to `n_campaigns <= 2` in both metrics | §[4b](#4b-compare-conditions-fixed-in-writing-before-any-number-exists); `compare.max_expressible_difference`, `compare._floor_decision_counts`; `verify_phase4_crosscheck.py` section `relative_floor_and_weighting` |
| 2026-11-30 | **A gap closed that is independent of the floor: `n_campaigns` must agree between arms, and was never checked.** `check_ceilings_agree` now checks it alongside `oracle_recall` and raises `NonIdenticalCells` on a disagreement; both are also checked as a **NaN pattern**, not only as a value | The floor is computed from `n_campaigns`, which brought it into view — but the gap predates the floor. Two arms counting different campaigns would have produced a difference between two recalls taken over **different denominators**, and nothing would have said so. The NaN check matters because `max()` skips NaN: one side missing a ceiling where the other has one would have shown as a difference of NaN and passed. `paired` records the two sides' maximum denominator disagreement in provenance for **every** pairing, including union-against-centralized, where `check_union_ceiling_matches_centralized` deliberately reports rather than raises — so 4.4's existing policy is unchanged | `compare.check_ceilings_agree`; `compare.DENOMINATOR_COLUMNS` |
| 2026-11-30 | **Exit codes are NOT unique per meaning inside `kaggle_runner.py`: 3 and 4 are each overloaded, between a result command and a hardware or diagnostic one.** **4** = a violated pairing rule in `compare-conditions` *and* a CUDA OOM in `train-gnn`; **3** = a chosen tau at a grid edge in five evaluate commands *and* a failed probe in `gpu-probe-windows`. `2` (bad or missing inputs), `1` (a failed check) and `0` are consistent | **No operational collision for D1 or D2**, which run `evaluate-fedavg` and `compare-conditions` only and can reach neither overloading command, and none for `pytest`'s exit 4 (a missing declared dependency) or `run_phase4_chain.py`'s exit 4 (the same pairing rule as the runner's), which are separate entry points. The cost is to the reader: *"exit 4 means a pairing rule was violated"* is true only of `compare-conditions`, so every statement of an exit code must name its subcommand | `kaggle_runner.py:3899`, `:6783`; `run_phase4_chain.py:253`; `tests/conftest.py` |
| 2026-11-30 | **`compare-conditions` is specified in writing before it runs**: what it emits and in what order, how an absent cell differs from an undefined one, and exactly which table is the headline. **Pre-registered counts**: `pairs_compared` **8,040** per-institution and **1,008** union, with `pairs_dropped_undefined_on_one_side` **0** on both | Read off the implementation rather than proposed for it, so the specification cannot drift from the code. The two cases that matter are opposite: a cell **absent** on one side raises `NonIdenticalCells` and exits **4**, because a run did not cover it; a cell **present but undefined** removes the pair on **both** sides, because keeping the defined side would compare eight institutions against seven. Both arms exclude the same institutions, so the drops are symmetric and the two exclusions appear as `n_pairs = 7` rather than 8 in the affected `f1` groups — which is why the dropped count should be 0 and 8,064 − 24 = 8,040 | §[4b](#4b-compare-conditions-fixed-in-writing-before-any-number-exists); `federation/compare.py` |
| 2026-11-30 | **Session D2's notebook is written and not run**: twelve cells, order `a, b, b2, c, d, d2, e, f, g, h, i, j`. Inputs are the IBM dataset, A's 96 boosters **and D1's six staged cells**; the isolated arm is copied from the **committed** twelve-cell report rather than re-run | D1's cells are required rather than optional: D2 assembles the report over all twelve, so `c` asserts the staged set is **exactly** D1's six — fewer would publish a six-cell report as twelve, and extra would mean a cell was reloaded that this session must evaluate for real. Taking the isolated arm from the committed report means the comparison uses exactly the published 4.1 numbers rather than a re-derivation of them. `g` checks all **1,152** ceiling rows against 4.1 and raises if one moved, asserts the exclusion set is exactly the two, and prints 4.2's degeneracy counts against 4.1's with the changed cells marked | §5p |
| 2026-11-30 | **CORRECTED: `D1c`'s comment said 16 where the code computes and prints 48.** The comment had dropped the seed dimension — it is 2 targets x 3 seeds x 8 institutions. Fixed in the cell, in §5o's table and in both README references | The code was right and the prose was wrong, which is the direction that matters least for the run and most for the reader: a 16 in the sheet beside a 48 in the log is exactly the kind of mismatch that gets explained away at the time and believed later | `D1c` in §5o |
| 2026-11-30 | **D1d2 reports WHAT disagreed, not just that something did.** On a firing it prints, per vocabulary: the panel's value count, the count present in **every** view, the **contested** values, and per institution the ones it is **missing** and the ones it is the **sole holder** of | The stop's second ground makes a firing a finding about **fragmentation**, not a scheduling event: an institution missing a currency or payment format means its view never contains a transaction carrying that value. A message saying only *"they disagree"* would cost another session to learn what had just been discovered. The 1% sample holds **15 / 15 / 7 in every view at every target**, so a full-data disagreement is a property the sample could not show, and it is the result rather than the delay. Exercised against fabricated specs three ways: eight agreeing passes; one institution missing one payment currency stops and names both; and a messier case — one missing currency, two missing formats, one sole holder — names all three per institution, with the agreeing vocabularies marked as agreeing | `D1d2` in §5o; §[1a](#1a-confirmed-the-implementation-is-that-order-with-one-conditional) |
| 2026-11-29 | **`vocabularies_agree` is a HARD STOP in D1's pre-flight, not a print — and the stated reason is not the one the measurement supports** | The premise for stopping was that the slow path might push six cells past the 12 h limit, where a killed session returns nothing. The measurement above says it would not: six cells finish in 6.1-7.5 h. The stop is kept anyway, on three grounds that do survive: a **50-64% error** in the published estimate is worth knowing in minute one rather than hour five; vocabulary disagreement means **some institution's view never sees a currency or payment format**, which is a fact about the condition worth understanding before spending five hours on it; and a run that silently takes a different code path from the one the estimate describes is the kind of difference that gets written up as if it had not happened. `D1d2` fails with the measured numbers in its message, so the re-plan decision is informed rather than guessed | `D1d2` in §5o |
| 2026-11-29 | **Session D1's notebook is written and not run**: ten cells, order `a, b, b2, c, d, d2, e, f, g, h`, CPU, commit mode, inputs = the IBM dataset plus session A's output only. **No mutations**, because every cell is evaluated fresh | Shaped to what 4.1's sessions taught: cheap assertions before expensive work, capability checked by **behaviour** rather than SHA (`--depth 1` makes ancestry unresolvable), and the pre-registered signals printed **before** the long cell so the log says what to look for. Three checks exist because of a specific 4.1 failure: `c` asserts all **48** boosters are **trained** (2 targets x 3 seeds x 8 institutions), since `participating()` silently averages over fewer than eight otherwise; `g` compares all **576** ceiling rows against the committed 4.1 file and raises if one moved, which is the condition's defining invariant; and `g` asserts the exclusion set is exactly 4.1's two, since reason (D) is oracle-driven. **Two defects in my own cells were caught before shipping**, neither by parse-checking: `visible_mask` returns a numpy array and the probe called `.to_numpy()` on it, and the threshold assertion used `== 2 / 56` against a constant written to 15 figures, which is not bit-equal — it would have failed D1d in minute one. `D1d` and `D1e` now run verbatim off-Kaggle against the committed files, and `D1g`'s two assertions were exercised both ways | §5o; `d1_dryrun` evidence in the 2026-11-29 changelog entry |
| 2026-11-28 | **PROPOSED, NOT RUN: stage 4.2's full-data run, with its outcomes pre-registered.** 12 cells, no training (session A's 96 boosters reused), **8.5-10.3 h** over **two sessions of six cells** cut at the target boundary, **exit 3 expected**. Thresholds stay **K local taus**, not one global tau on the averaged score. `total_10` stays primary | Written before anything runs so the framing cannot follow the number. Three answers that were in code but not in prose: the averaged quantity is the **per-edge score**, averaged over all eight boosters inside one institution's masked view, **before** clustering; **nothing abstains** — every booster scores every edge in `i`'s view, including boosters that cannot see it, which is what makes it FedAvg rather than 4.1; and a global tau is rejected on three grounds, the binding one being that six of seven operating points are per-institution alert budgets a global tau cannot meet. Pre-registered: **works** = mean paired Δ recall at `total_10` above **+0.0357** (the seed-noise floor, 2 campaigns of 56) in most cells with a consistent sign and no higher realised cost; **does not work** = inside that floor, which was declared an expected outcome on 2026-11-14 because the union's ceiling already equals the centralized one; **harmful** = below −0.0357, a real result since seven of eight boosters never saw `i`'s edges; **mis-specified** = six named conditions, among them a ceiling differing between arms or the two `VAL_UNREACHABLE` exclusions failing to recur, since reason (D) is oracle-driven and no scorer may touch it. **And the target-1.0 framing is fixed in advance**: all five degenerate curves and both exclusions sit at target 1.0, so if the benefit concentrates there the claim is *"score averaging compensates for starvation"*, not *"score averaging works"* | §[stage 4.2's full-data run](#stage-42s-full-data-run--proposed-2026-11-28-run-2026-12-04); `federation/fedavg.py`; `federation/compare.py` |
| 2026-11-28 | **The cross-check now compares the check NAMES it ran against a committed manifest, and fails on any difference in either direction.** `scripts/verify_phase4_crosscheck_manifest.txt` lists all **292** expected names by section. A manifested name that did not run is a FAIL; a name that ran unmanifested is a FAIL. `--write-manifest` regenerates it, and refuses to write from a crashed run | **One mechanism closes both of the day's logged gaps.** The crash gap: a section that raises takes its own checks and every later section's with it, and the old output was a traceback with no summary — indistinguishable from a suite never asked to run them. Now one guard around the section sequence lets the audit run, so the output names the section that raised AND every check lost with it. The `55f57af` regression: four checks were deleted while 87 were added, the total rose, and nothing said anything was gone. Now a deletion fails unless the manifest is edited in the same commit, which puts the removal in the diff where a reviewer sees it. Adding a check costs a manifest line as well as the check, and that friction is the point. **Verified both ways**: deleting *t100_s2 publishes the panel denominator* gives `290 passed, 1 failed` naming exactly that check; making `twelve_cell_report` raise gives `163 passed, 2 failed` — one FAIL naming the section and its exception, one naming **128** missing checks, which is `twelve_cell_report`'s 98 plus `uncommitted_session_b`'s 30. **A count is not a coverage measure; the names are** | `scripts/verify_phase4_crosscheck_manifest.txt`; `manifest_audit` and `main()` |
| 2026-11-28 | **The report's two incomplete prose blocks are rewritten, in the generator and in the committed report identically.** The union-cost claim now states all **four** targets and the factor **5.2-54.4** over them, where it stated two targets and 24-54; the exclusion-direction derivation now covers **both** excluded cells, where it covered `t100_s2` only. No figure in any table or CSV moves, and no evaluation was re-run | Both were the same defect: prose written for one instance of a case that has two. Target 0.25 was missing and `t025_s0` at **252.6** a day falls outside the range the prose gave, so the stated range excluded a real cell; and `t100_s0` institution 0 is the same 7/8 scaling, **0.0663 → 0.0580** on test and 12.5% relative on every split, unstated. The report now also says that **`t100_s0`'s excluded institution is the hub** — most training positives in 12 of 12 cells, 44% above the panel mean — whose validation oracle still reached no campaign, because a reader who is not told that assumes the exclusion was a data-poverty case and has the mechanism backwards. Two figures emerge that the two-target version hid: the price is unstable **within** a target (0.25 spans 4.7x), and the isolated floor at target 1.0 is overstated in two of its three cells rather than one | `command_evaluate_isolated`'s report writer; `docs/reference/phase4_isolated.md`; `verify_phase4_crosscheck.py` section `twelve_cell_report` |
| 2026-11-28 | **The 1.08 wall-time factor was MEASURED, is now published as the interval it was measured over, and its evidence is committed.** The session: the 1% sample dry run of 2026-11-16 (`total_seconds` 1,311.3), the one run that recorded both an isolated step's wall clock and the sum of its eight `eval_seconds`. Four pairs, ratios **1.0575-1.0740**, mean **1.0687**, committed as `phase4_chain_sample_wall_calibration.csv`. Session B's two cells become **calibrated estimates** of 45.3-46.0 and 43.5-44.1 min, not wall times | 1.08 was a point estimate **above the maximum** of its own range, and the previously stated range of 1.05-1.11 is not reproducible from any artifact; both are retired. The factor is also measured on the 1% sample and applied to full-data cells, which is a cross-scale borrow that nothing in the repository can quantify, because no full-data cell's wall clock was recorded either — stated rather than hidden. **The conclusion is stated across the whole range because it survives all of it**: two cells plus one in flight is 2.10 h at the unscaled sums and 2.25 h at the top of the calibration, so the 12 h limit is excluded at every point between, and the verdict does not rest on the calibration at all. Before this the cross-check read the factor from gitignored `backend/artifacts/phase4_dev/`, so that one figure passed or skipped depending on whose machine ran it — the same defect fixed for the dry-run figures on 2026-11-16, left in place for one figure | §[the 1.08 factor](#the-108-factor-is-a-measurement-and-is-now-published-as-a-range); `_cell_wall_ratios` |
| 2026-11-28 | **REGRESSION, found and reverted: four cross-check checks were dropped when `uncommitted_session_b` was rewritten.** Replacing that function by its line range removed its tail — the wall-to-eval calibration check and the three raw ÷ ceiling arithmetic identities — and the count still rose, from 167 to 258, so nothing in the output said anything was missing | A rising total hides a removal, which is the whole difficulty: 87 checks were added and 6 names disappeared, 2 of them renames. Found by diffing the check names between the two commits rather than the counts, which is now the thing to do whenever a section is replaced wholesale. All four are restored and the calibration one is strengthened into five interval checks. **A count is not a coverage measure**; the names are | `uncommitted_session_b`; the name diff between `2693314` and `55f57af` |
| 2026-11-28 | **KNOWN GAP, not fixed: a cross-check section that RAISES is not reported as a failure — it aborts the run.** The section calls in `main()` are unguarded, so an exception kills the current section, every later section and the summary line. Exit code is 1, the same as a FAIL, and the only signal is a traceback and the **absence** of the `N passed, M failed` line | A check that dies is not distinguishable from a suite that never ran it by exit code alone, and every check after the crash point is silently not run. This was not hypothetical: one of 2026-11-28's new checks crashed rather than failed on a missing flag, and it only surfaced because it was run deliberately against mutated inputs. The fix is to wrap each section call and record the exception as a FAIL row naming the section, so the summary still prints and the count still drops. **Half-closed the same day** by the check-name manifest: one guard around the section sequence lets the manifest audit run, so a raising section is reported as a FAIL naming the section plus a FAIL naming every check lost with it, and the summary line still prints. What is still outstanding is the *traceback* and the ability to continue past a bad section, which per-section wrapping would add. **The guard does not cost the traceback**: `traceback.format_exc()` goes to stderr the moment the exception is caught, with the raising file and line, and onto the FAIL row's `traceback` field, so a crash in six months is as debuggable as it was before the guard existed | `main()` in `verify_phase4_crosscheck.py` |
| 2026-11-28 | **The cross-check covers the twelve-cell report: 81 new checks, and the skip list is empty for the first time.** New section `twelve_cell_report` over the nine committed files, covering every figure the report's own prose quotes, the D6 rename, both exclusions and the degeneracy count each cell publishes. `uncommitted_session_b` now re-derives session B's ten figures instead of listing them | Three of the four were unreachable until the report existed, and the fourth — the published degeneracy count — is the 2026-11-18 near-miss, where the corrected count reached the computation and not the report; this checks the **published** value rather than the helper. Verified by reinstating twelve defects one at a time against a copy of `docs/reference/`: every one turns at least one check red, from 1 (an exclusion with a reachable validation campaign, which only the set-equality check sees) to 8 (the D6 rename skipped). A skipped figure is a figure the README asserts on trust, and that list is now empty: **258 passed, 0 failed, 0 skipped**, up from 167/0/10 | §[5d](docs/reference/phase4_crosscheck.md); `verify_phase4_crosscheck.py` sections `twelve_cell_report` and `uncommitted_session_b` |
| 2026-11-28 | **CORRECTED: session B's per-cell figure was the sum of `eval_seconds`, not the wall time it was labelled.** `t100_s0` read *2,568.5s (46.2 min)* in the README, the run sheet and the cross-check table; 2,568.5s is the unscaled sum and 46.2 min is that sum scaled by 1.08, which is **2,774.0s**. Now stated as two numbers, and both are pinned along with the minutes | Found by the cross-check on its first run over the twelve-cell report, which is exactly when a figure that was asserted on trust becomes re-derivable. The minutes were right and the conclusion is unchanged — two cells plus one in flight is still ~2.3 h, so the 12 h limit is still excluded and the low-edge rule is still the only cause that fits. What was wrong was a label on a quantity, which is the kind of defect only re-derivation finds: nothing about *2,568.5s (46.2 min)* looks wrong until someone divides | §[session B stopped on the low-edge rule](#session-b-produced-2-of-6-cells-and-what-that-means--2026-11-16); `uncommitted_session_b` |
| 2026-11-28 | **Nine of the report's ten files are committed, the full outcome rows among them.** Only `phase4_isolated_complete.tar.gz` is gitignored. **This is the convention, not a break with it: the authoritative report's full rows are tracked.** An earlier instruction in this session to leave `phase4_isolated_outcomes.csv` out, and the entry here that recorded it as a deliberate divergence, were both written on an unchecked premise — that `docs/reference/` ignored outcome rows — and that premise was wrong: C1's and C2's `_outcomes.csv` were already tracked | The 23 MB buys the only per-campaign evidence there is: which campaign each institution detected at each tau, which is what a lead-time, a relative-recall or a counterfactual re-derivation has to be taken from. The 2026-11-18 union proposal was recomputed from outcome rows, and could not have been without them. The tarball is excluded on a different ground entirely — it is a `.tar.gz` of the nine files now tracked individually, so committing it would store each of them twice. **Established before this was written, not assumed:** the twelve-cell file is an exact superset of both legacy files. Merged on the natural key, all 9,796 of C1's rows and all 59,724 of C2's matched 1:1 with no row on either side unmatched, and every field agrees except `duration_h`, which differs by **1 ULP** (max 2.8e-14 absolute, 1.5e-16 relative) in 124 of C1's rows and 756 of C2's, because `pd.read_csv` on the reload path does not round-trip that value bit-exactly. `duration_h` is a campaign property no metric reads. The same holds for the other six file kinds, where C2's are identical field for field and C1's differ only in the two intended assembly corrections. **So C1's and C2's artifacts are now legacy rather than independent evidence**, and `verify_phase4_crosscheck.py`'s one outcome-reading check could be repointed at the twelve-cell file. It is deliberately **not** repointed yet | `.gitignore`; §[Repository structure](#repository-structure); §[the twelve-cell report](#the-twelve-cell-report-session-c3--done-2026-11-28) |
| 2026-11-27 | **C3's cell order is changed: nothing rewrites a staged cell before the scope those rewrites depend on has been verified.** Final order `a, b, c (checks), d (pre-flight), c-rename, c2, e, f, g`. `C3c` becomes checks-only — boosters, the nine staged cells, completeness — and the two **mutating** steps, the D6 rename and the `f1_best_value` backfill, move after `C3d`. The run sheet is updated in the same step | The backfill reads `isolated.F1_DEGENERATE_EPSILON` to set `f1_degenerate`, and `C3d` is what asserts that constant is still 0.01. In the old order a moved epsilon was written into the staged cells and then caught one cell too late, leaving nine rewritten files behind a failed assertion. Cheap assertions before expensive or mutating work is the pattern that has already caught two defects here. *"It deviates from the run sheet" is an argument for updating the sheet* | `scripts/kaggle/run_on_kaggle.md` §5n C3 |
| 2026-11-27 | **C3b asserts the cloned commit can assemble, by BEHAVIOUR rather than by SHA.** New `C3b2` exercises the two capabilities C3 depends on against a throwaway cell in under a second: `_recount_degenerate_on_reload` and `_reclassify_high_edge_reasons` must exist, and the backfill must fill a gap in a cell that already holds other values while leaving those values alone | `C3b` printed the cloned SHA and asserted nothing, so a stale `--depth 1` clone would have run. The specific failure it now catches: a clone at `881e767` has the assembly recount but **not** the per-row backfill gate, so `C3c2` would leave `t100_s0` institution 0 empty and `C3e` would die at `_require_f1_best_value` **after ~2.3 h** of evaluating the 0.25 cells. SHA ancestry was rejected as the mechanism: `--depth 1` keeps one commit, so `git merge-base --is-ancestor 8017645 HEAD` cannot resolve `8017645` once HEAD has moved past it, and SHA equality would reject every later commit — the opposite of "or later". A behaviour check also cannot drift from the behaviour the way a version marker can. Verified against three commits: passes at `8017645`, rejected at `881e767` naming the per-cell gate, rejected at `c928911` naming the missing recount | `scripts/kaggle/run_on_kaggle.md` §5n C3b2 |
| 2026-11-27 | **C3c2 ENFORCES "no `f1_best_value` gaps" instead of printing it.** The cell already said `EXPECT NO GAPS`; it now raises, naming each offending `(target, seed, institution)` | The assembly refuses such a report anyway — `_require_f1_best_value` raises — but it does so in `C3e`, after the three 0.25 cells have been evaluated. The same refusal in `C3c2` costs seconds. A message that states an expectation and does not check it is the weakest form of both | `scripts/kaggle/run_on_kaggle.md` §5n C3c2 |
| 2026-11-18 | **NAMED AS A CLASS: "the fix landed in the computation, not in the path that writes the report".** Every correction to a per-cell figure must now answer *"and what does it do to the cells already on disk?"* before it is called done. A fourth instance is assumed, not awaited | `degenerate_summary` was correct, approved, tested and passing, and the published count was still the old one: a cell's figures are written once by whichever session evaluated it, the authoritative report is assembled by the session that evaluates the fewest cells, so a change to the function reaches only the cells that run after it. Three instances in two days, all needing the same answer — re-derive at assembly from what survives the CSV round trip: the exclusions (2026-11-15), the reason beside one (2026-11-18), the degeneracy count (2026-11-18) | §[the class of defect this was](#the-class-of-defect-this-was-because-it-will-recur); `_reloaded_cell_edges`; `_reclassify_high_edge_reasons`; `_recount_degenerate_on_reload` |
| 2026-11-18 | **The cross-check verifier now checks the assembly path against the real rows, not only each cell as it shipped.** New `assembly_path` section: it imports the runner's own reload helpers, runs them over the committed C1 and C2 artifacts, and checks the post-assembly values, the panel-size column, one-denominator-per-cell and idempotence | The verifier passed **111 of 111** with the stale count in place, and pinned C1's `n_f1_degenerate` at 1 as correct — which it is, for that file. It covered every figure as a cell shipped it and nothing as the report would carry it. The unit tests were no help either: they drive the helpers with hand-built dicts, which is how the fix passed its own test while missing the cells it was for; the committed rows have NaNs where a column did not exist and a float32 tau round-tripped through CSV. Verified by reinstating the bug — six of the new checks go red, where before the section existed the same reinstatement changed nothing. Still uncovered and stated as such: the D6 rename, which lives in a notebook cell, and every figure of the twelve-cell report, which does not exist yet | §[the class of defect this was](#the-class-of-defect-this-was-because-it-will-recur); `verify_phase4_crosscheck.py` section `assembly_path` |
| 2026-11-18 | **CORRECTED: `backfill-f1-value` gates per ROW, not per cell.** A cell holding a value for seven institutions and a gap for the eighth now gets the gap filled; it used to be skipped whole. An institution that already has a value keeps it, so a measured curve maximum is never replaced by one reconstructed from a summary row — `--force` is the only way to overwrite one | The per-cell gate skipped exactly the cell the 2026-11-18 zero-ceiling derivation was written for. `t100_s0` holds seven values and one gap, so `notna().any()` was true, so a plain re-run printed *"already has f1_best_value, left alone"* and changed nothing — and C3's own in-session backfill would have done the same, leaving `f1_degenerate` at `None` for the institution whose count the panel denominator had just been widened to include. The fix also closes the opposite risk the per-cell gate was protecting against, by filling gaps only | `command_backfill_f1_value`; `test_the_backfill_gate_is_per_row_so_a_partly_filled_cell_is_not_skipped` |
| 2026-11-18 | **A missing DECLARED dependency now FAILS the test run (exit 4) instead of skipping the suites that need it.** `tests/conftest.py` reads `requirements.txt` at `pytest_configure` and refuses to run, naming what is missing and the install command. `--allow-missing-deps` restores the old behaviour and prints an unmissable `INCOMPLETE RUN` banner. Every run also prints its skips broken down by reason. `httpx` is now declared; `scipy` is deliberately **not**, and is the one dependency skip the suite may take quietly | A `.venv` on the development machine was missing xgboost, torch and torch_geometric. The suite reported **445 passed, 26 skipped** and exit 0 — which reads like the run before it, except the entire federation suite and the entire GNN suite had not executed. These tests are the guard on most of the frozen definitions here, so an incomplete run that exits 0 is worse than one that fails: a failure gets fixed and a green tick gets quoted. `importorskip` is right for a dependency that may genuinely be absent and wrong for one this project declares. **No recorded count was taken under a broken environment** — every entry since the full-data suite existed reads *25 skipped*, and a dependency gap moves that number | `tests/conftest.py`; `backend/requirements.txt`; §[Testing](#testing) |
| 2026-11-18 | **RECORDED AS A RESULT: the union's F1 point is not comparable across visibility targets, because its realised cost moves by a factor of 15 to 54.** Two rules follow — a union F1 number is never quoted without its realised false-alarm rate, and no cross-target reading is taken at the F1 point; `total_10` is the point that carries one. **Which points are primary is NOT changed** | Session C2 measured the union's F1 point at **39-87 false alarms a day at targets 0.75 and 0.50** against **1,321-2,119 at target 1.0**, for union recall in the same 0.50-0.63 range at all three. The recall columns therefore look comparable and are not. The mechanism is the target-1.0 starvation regime arriving somewhere new: a starved institution's validation F1 curve is nearly flat, the F1 rule hands it a very permissive tau — 0.05 at `t100_s2` institution 1 — and the union sums what its members raise, so institution 1 alone contributes **1,956.0 of 2,119.4** summed alarms a day, 92%. Re-designating the primary point on the strength of a result is the post-hoc move this stage is built to avoid, so the F1 point stays primary and is reported with its price instead | §[session C2](#the-full-data-run-session-c2-the-degenerate-regime-is-target-10-only-and-the-unions-f1-point-is-not-comparable-across-targets--done-2026-11-18); `docs/reference/phase4_isolated_c2_union.csv`; `verify_phase4_crosscheck.py --json` section `session_c2` |
| 2026-11-18 | **RECORDED: the degenerate regime exists only at target 1.0, so the (A)+(D) policy binds on 2 of the 12 cells.** Measured, not argued | C2's 48 institution-cells at targets 0.75 and 0.50 have **zero** degenerate curves and **zero** grid-edge taus; every F1 tau falls between **0.9 and 0.995** and `f1_best_value` runs **0.0317-0.3226**, 12 to 120 times `t100_s2` institution 1's 0.0027. All 288 budget points are defined and binding. This confirms on full data the [risk-direction correction](#the-full-data-run-session-b-the-ceiling-holds-the-recall-does-not--done-2026-11-15) of 2026-11-16, which was an argument from the visibility rule when it was made. Nine of twelve cells are measured; C3's three target-0.25 cells are predicted clean by the same mechanism and not yet observed | §[session C2](#the-full-data-run-session-c2-the-degenerate-regime-is-target-10-only-and-the-unions-f1-point-is-not-comparable-across-targets--done-2026-11-18); `docs/reference/phase4_isolated_c2_taus.csv` |
| 2026-11-18 | **CORRECTED, same day: the panel denominator is re-taken for reloaded cells at assembly, or it would never have reached nine of the twelve.** `_recount_degenerate_on_reload` rewrites `n_institutions`, `n_cells_with_an_f1_curve`, `n_f1_degenerate` and `f1_degenerate_fraction` on every reloaded pooled and union row, from the cell's own `*_taus.csv`, using `degenerate_summary` itself | The denominator change runs inside `run_cell`, and nine cells were already evaluated. Their pooled and union rows reload verbatim, so C3 — the session that writes the report over all twelve — would have published `t100_s2` at **1 of 7** beside its own cells at the new denominator, in one table, with nothing saying they were counted differently. The same defect and the same remedy as the exclusion *reason*, one step later. It also repairs a disagreement inside C1's own file, which read 1 of 7 on its validation relative-recall rows and 2 of 8 on test and stress | §[the count now covers the panel](#the-count-now-covers-the-panel-not-the-survivors); `_recount_degenerate_on_reload`; `test_a_reloaded_cells_degeneracy_count_is_re_taken_over_the_panel` |
| 2026-11-18 | **PROPOSED, NOT IMPLEMENTED: the union's F1 point should NOT exclude a degenerate institution.** The asked form of the question is already settled — the union applies the pooled mean's rule exactly, excluding an institution with no tau at the point and keeping a degenerate-but-defined one. The open form is whether rejected option (C) should be revisited for the union alone on the new cost evidence; the recommendation is no, with a diagnostic non-primary row as the least-cost alternative if it is wanted anyway | Dropping `t100_s2`'s degenerate institution 1 from the union's F1 point takes recall from **0.571 to 0.411** (32 campaigns to 23 of 56) and the price from 2,119.2 to **≈163 a day**. Against it: the exclusion would be selected because of a result, which `degenerate_summary`'s own rule forbids; institution 1 has the **highest** test recall of the seven, so dropping it lowers the floor and flatters 4.2 and 4.3; ≈163 a day is still 2-4x the other targets' 39-87, so the confound and its annotation survive the exclusion anyway; and the union's F1 point and the pooled F1 mean would then be over different panels within one cell, the defect the different-panels warning exists to expose | §[OPEN: should the union's F1 point exclude a degenerate institution?](#open-should-the-unions-f1-point-exclude-a-degenerate-institution--proposed-2026-11-18); recomputed from `phase4_isolated_c1_t100_s2_outcomes.csv` |
| 2026-11-18 | **C2's nine artifacts are filed session-scoped as `phase4_isolated_c2.*`**, like C1's | Same reason: they are the evidence for the two C2 findings and for the union-ceiling confirmation at 0.75 and 0.50, but under their own names they would collide with C3's report over all twelve cells, which takes the plain `phase4_isolated.*` names | `docs/reference/`; §[Artifacts](#artifacts) |
| 2026-11-18 | **DECIDED: a high-edge F1 tau is given one of THREE reasons, and the first-precedence one is a zero validation ceiling.** No exclusion, tau or pooled mean changes; the sentence beside each exclusion does, plus one diagnostic count. (D) val `n_oracle_reachable == 0` -> *no threshold is selectable by any rule*; (A) `f1_degenerate` with a real ceiling -> *the argmax is the tie-break, so no optimum exists*; otherwise `TAU_BEYOND_GRID`, unchanged. Rejected: **(B)** record-and-flag symmetric with the low edge, **(C)** exclude every degenerate F1 cell | C1 returned `t100_s2` institution 2 excluded under *"the optimum lies beyond it"* with a validation curve identically 0.0 at all 22 thresholds — a cell for which no optimum lies beyond the grid because none exists. Its **validation oracle reaches no campaign at all** (`n_oracle_reachable` 0), so the flat curve is forced by the split rather than being a property of the booster: on test the same institution detects 4 of 56 at its budget tau, second best of the eight. The precedent is already in `pooled_mean`, which drops a zero-ceiling cell from the relative mean for the same reason. **(B)** would need a ~46 min re-run per cell to publish a number chosen by `best_tau`'s tie-break; **(C)** reverses the approved 2026-11-16 policy and would drop institution 1 — the highest test recall of the seven — taking `t100_s2`'s F1 mean from 0.0944 to 0.0714. Keyed on the ceiling rather than the curve because the ceiling survives a cell's CSV round trip and the curve does not, so session B's cells can be reclassified without re-running them | §[DECIDED: a high-edge F1 tau has three reasons](#decided-a-high-edge-f1-tau-has-three-reasons-and-only-one-of-them-is-a-grid-problem--2026-11-18); `isolated.high_edge_reason`; `_reclassify_high_edge_reasons`; `test_the_three_reasons_a_high_edge_f1_tau_can_happen` |
| 2026-11-18 | **`degenerate_summary` counts over ALL institutions in the cell, not over the survivors of the mean.** `t100_s2`'s pooled F1 row goes from **1 of 7** to **2 of 8**; `n_institutions` is added beside it. The one number this change moves | An institution excluded *for* its degeneracy took its own flag out of the count with it, so the figure that exists to warn a reader about flat-curve cells omitted precisely the cell it was warning about. A flag that hides the cell it exists to expose is worse than a count that moves. `binding_summary` is deliberately **not** changed: a budget binds or does not bind for the cells actually being averaged, which is the question it answers | §[the count now covers the panel](#the-count-now-covers-the-panel-not-the-survivors); `degenerate_summary`; `test_a_degenerate_count_is_over_all_institutions_not_the_survivors` |
| 2026-11-18 | **CORRECTED: `t100_s0` institution 0's missing `f1_best_value` does NOT cost nothing, and it is derivable after all** | It was recorded as a harmless gap because the cell is excluded from every pooled mean either way. True when nothing keyed on the value; false once `f1_degenerate` decides which of three reasons the exclusion is given and the degeneracy count covers all eight institutions — a `None` would put the cell straight back outside a denominator that had just been widened to include it. It is also recoverable: a zero validation oracle ceiling forces campaign F1 to 0 at every tau for any scorer, so the curve maximum is exactly 0.0 by arithmetic on the ceiling. Recorded as `derived_from_zero_val_ceiling`, never as a measurement | §[the value is backfillable](#t100_s0-and-t100_s1-do-not-need-re-running--the-value-is-backfillable); `command_backfill_f1_value`; `test_a_zero_validation_ceiling_backfills_f1_best_value_as_zero` |
| 2026-11-18 | **RECORDED, not fixed: the isolated arm's F1 mean is raised 12.5% relative on every split by the high-edge exclusion, and the F1 and budget points are means over different institution sets** | Both are consequences of keeping the exclusion, and both are stated where the numbers are read — in `phase4_isolated.md` beside the pooled table, not only here. The direction matters: an overstated isolated floor makes federation look *less* useful than it is, which is the safer way to be wrong, but it is still an overstatement. The differing panels matter because `f1` needs a campaign reachable on validation and a budget constraint does not, so **`total_10` is the primary point with complete membership** and an F1-vs-budget comparison inside one cell is a comparison across two panels | §[two consequences](#two-consequences-recorded-beside-the-pooled-numbers); the pooled-table preamble in `command_evaluate_isolated` |
| 2026-11-18 | **C1's artifacts are filed session-scoped as `phase4_isolated_c1_t100_s2.*`** | They are the gate evidence for the pre-registered outcome (a) and are worth keeping, but under their own names they would collide with session C3's report over all twelve cells, which takes the plain `phase4_isolated.*` names | `docs/reference/`; §[Artifacts](#artifacts) |
| 2026-11-16 | **The demo failure of 2026-11-15 was a stale backend, not a code defect — and four demo-readiness fixes were applied, all of them unable to change a number** | A `uvicorn --reload` worker started 2026-11-13 still held `127.0.0.1:8000`: 24 MB resident and ~36 CPU-hours burnt, accepting connections and answering none. `fetch` had no deadline, so the status chip sat on "Checking API" forever with no error to render. Killing it and starting a clean backend restored everything; `/api/health` then answered in 90 ms with `core_artifacts_available: true`. Fixed with it: a 20 s request deadline (verified against a listener that accepts and never answers — the chip now reaches "API unreachable" in 21.6 s instead of never), the page `<title>` (was `frontend`), 270 Cytoscape `institutionLabel` warnings (scoped the mapper to `node[institutionLabel]`, which is what the warning itself recommends), and the blank panel on `/campaigns/abc`. Each is an error path or a label; none can change a displayed figure | §[Testing](#testing) 2026-11-16 walk; `docs/demo_checklist.html`; `frontend/src/api/client.ts` `REQUEST_TIMEOUT_MS` |
| 2026-11-16 | **The live panel's presentation is rebuilt in four steps, each committed separately: it opens where the two modes differ, shows both at once, collapses its apparatus, and leads its cluster tables with the match** | The panel was not demonstrable. It opened on `2022-09-06 18:00:00` / I0 — one campaign edge in the window, missed by both modes — so a viewer's first impression was *missed / 0% / 0% / no lead time*, and the comparison the panel exists to make required flipping a control and remembering the previous number. The opening setting is taken from the bundle's own `suggested_settings` rather than hard-coded, so it survives a rebuilt bundle, and a bundle with no such setting is reported on the page instead of silently shown. Nothing that qualifies a claim was collapsed — only the derivations — and the cluster tables truncate presentation without dropping a row. Committed as four separate changes so the work could be stopped after any of them | §[the live detection panel](#the-live-detection-panel--implemented-2026-11-15); `openingSetting` and `Comparison` in `LiveDemoPage.tsx`; three new tests in `liveDemo.render.test.tsx` |
| 2026-11-16 | **The aggregate card becomes a deliberate empty state, and the endpoint will not serve a development artifact at all.** Chosen by the user over both the status quo and repairing the 500 as-is. `demo_compare_csv` now points at `artifacts/phase4/phase4_compare.csv`, which the finished sweep will write; `aggregate_table` refuses any `*_dev` path whatever it is pointed at; non-finite floats serialise as `null` so the endpoint cannot 500 again | A card reading "Could not reach the API. Is the backend running?" beside a healthy backend is the worst thing that can be on screen during a talk, and repairing the 500 as-is would have put **1%-sample** differences under the heading "And how often does it hold?" next to a live panel — the exact confusion this project exists to avoid. An empty state that says *why* it is empty is the same posture the Results page already takes, and it is true: the sweep is still running. The refusal is on the path rather than on the data so that re-wiring the server cannot leak the sample numbers, and it reads the repo's own `*_dev` naming rule rather than inventing a provenance marker | §[Artifacts](#artifacts); `demo_service.is_development_artifact`; `test_a_development_comparison_is_refused_not_displayed`; `test_a_nan_in_the_comparison_cannot_500_the_endpoint` |
| 2026-11-16 | **NOT fixed before the demo, deliberately: the CYCLE ring layout** (the `/api/demo/aggregate` 500 in this row was superseded the same day by the decision above) | Both are real defects, and both change **what the demo shows** rather than whether it runs. Repairing the 500 would make a table of **1% sample** differences appear under the heading "And how often does it hold?" beside a live panel — inventing the appearance of an aggregate result is precisely what the frontend rule forbids, and the empty state it currently falls back to is the honest display. Re-laying out the cycle would invalidate the "say this, not that" guidance the run sheet is built around, the night before it is used. Both are recorded with their repair, and both are the user's call | §[Known limitations](#known-limitations-and-open-questions) |
| 2026-11-16 | **DECIDED, and it changes a pre-registered stop condition: a low-edge F1 tau is RECORDED at the floor tau, flagged `tau_at_low_edge`, and kept in the pooled means.** Approved explicitly by the user. `--stop-on-low-edge-tau` restores the old behaviour; `--allow-low-edge-tau` is accepted and ignored. Rejected: **(b)** extending `MODEL_TAU_GRID` downward, **(c)** treating it as undefined, **(d)** keeping the stop | The pre-registered rule stopped because a low edge "means something is wrong with the training data, the weighting or the grid" — a suspected **bug**. The mechanism is not one: campaign F1 needs a cluster reaching 3 of a campaign's accounts at 50% purity, an institution's own ceiling at target 1.0 is 0.139, so at any selective threshold it detects nothing, F1 is ~0 across the whole grid, and the floor is the only place detection happens at all. The policy had generalised from the **dataset's** 0.102% prevalence to a **per-institution detector's** optimum, which depends on reach instead. Recorded rather than excluded because **(c) would drop exactly the starved institutions that demonstrate what fragmentation costs, raising the isolated floor** — the one arm that must not be flattered, since every Phase 4 comparison is measured against it. A lone bank with a ceiling of 0.139 cannot do that job, and its weak number is the finding, not an error. **(b)** touches a frozen definition and would re-run all 12 cells, so it is a follow-up study; **(d)** would leave the isolated arm unmeasurable at target 1.0 | §[DECIDED: a low-edge F1 tau is recorded and flagged](#decided-a-low-edge-f1-tau-is-recorded-and-flagged--2026-11-16); `LOW_EDGE_POLICY` in `kaggle_runner.py`; `test_a_low_edge_f1_tau_is_recorded_under_the_2026_11_16_policy` |
| 2026-11-16 | **Required with the recording policy: `f1_best_value` and `f1_degenerate` on every (institution, cell), with the epsilon fixed at 0.01 before any cell ran.** Every pooled, union and comparison row carries `n_f1_degenerate`. The primary operating points are **unchanged** — `f1` and `total_10` stand as designated | Recording a floor tau is only honest beside the value at it. When campaign F1 is ~0 at every threshold the argmax is settled by the deterministic tie-break in `best_tau`, not by the data, and the floor tau is not an optimum — a reader must be told which cells are in that regime. The epsilon is 0.01 rather than exactly 0 because a curve flat at 0.004 is in the same regime as one flat at 0.0, and it is fixed **in advance** so it can never be chosen after seeing which cells it would catch. The count travels with every pooled figure for the same reason the binding-budget count does: a mean mixing flat-curve cells with real-maximum cells is not one quantity. **The flag must not select the comparison point** — `f1`/`total_10` were justified independently in stage 4.1, and letting a degeneracy count move them would make the choice post hoc | `isolated.F1_DEGENERATE_EPSILON`; `degenerate_summary`; `test_the_degeneracy_epsilon_is_fixed_and_its_boundary_is_inclusive`; `test_f1_best_value_is_the_value_at_the_chosen_tau` |
| 2026-11-16 | **`t100_s0` and `t100_s1` are BACKFILLED, not re-run**, by `kaggle_runner.py backfill-f1-value`. A decision taken before assembly, not discovered at it | The value is already implicit in each cell's `_summary.csv`: the validation row at the `f1` point was evaluated **at the chosen tau**, so its precision and recall are those at the argmax and campaign F1 is `2PR/(P+R)` of them, which is exactly what `select_tau` maximises. Verified against the measured curves over all 32 (cell, institution) pairs of the 1% sample dry run — the only place both the curve and the row are on disk — agreeing to **≤2.22e-16**, one ULP. Not bit-exact, because the per-cell CSV stores precision and recall at 16 significant digits; immaterial against an epsilon of 0.01 and figures reported to three decimals. A re-run would cost ~1.5 h and change nothing but the 16th digit. The one unrecoverable pair, `t100_s0` institution 0, had its F1 point rejected at the grid top so no validation run exists at that tau — it is `None`, never 0, and was already excluded from every pooled mean | §[`t100_s0` and `t100_s1` do not need re-running](#t100_s0-and-t100_s1-do-not-need-re-running--the-value-is-backfillable); `command_backfill_f1_value`; `test_the_backfill_identity_holds_for_the_f1_point_on_validation` |
| 2026-11-16 | **PRE-REGISTERED before session C1 runs: its three possible outcomes, and which of them stop the plan.** (a) a low-edge tau with `f1_degenerate` true -> the diagnosis holds, proceed to C2; (b) a low-edge tau with `f1_degenerate` **false** -> the floor is a genuine optimum and this README's explanation is wrong, **stop** and correct it; (c) no low-edge tau at all -> session B stopped for an unknown reason, **stop** and investigate. A mixed result counts as (b) | C1 is the first cell ever evaluated under the recording policy, and that policy rests on a mechanism never checked against full data. Writing the branches down in advance is what stops the result being explained after the fact: under (b) the policy would still be right, but for a different reason, and an explanation adopted once the answer is known is not evidence. `C1g` decides the branch from the cell's own rows and prints the validation curve behind the verdict in all three, so the classification carries its evidence rather than resting on a boolean | §[C1's three outcomes](#c1s-three-outcomes-pre-registered-before-the-run--2026-11-16); `C1g` in [§5n](backend/scripts/kaggle/run_on_kaggle.md) |
| 2026-11-16 | **`verify_phase4_crosscheck.py` now reads the COMMITTED dry-run payload, not the local development artifact** | The README's dry-run figures are sourced from `docs/reference/phase4_chain_sample.json`, but the verifier read `backend/artifacts/phase4_dev/phase4_chain.json` - a regenerable artifact. So a committed figure could pass or fail because of a later local run, in either direction: four ratios reported FAIL against a re-run whose timings a concurrent test suite had contaminated, and a drifted committed figure could equally have been masked by a fresh local run that happened to agree. Found by re-running the chain after the policy change | §[the chain re-run](#the-chain-re-run-after-the-policy-change--2026-11-16); `dry_run` in `scripts/verify_phase4_crosscheck.py` |
| 2026-11-16 | **Session B stopped on the low-edge rule, and the 25-55 min per-cell estimate was right.** Derived from B's own `*_institutions.csv` rather than re-measured; the diagnostic session written to settle it was dropped unrun | Summing `eval_seconds` over the eight institutions gives 2,568.5s and 2,465.0s, and scaling by the measured 1.08 cell-wall ratio gives estimated walls of `t100_s0` = 2,774.0s (46.2 min) and `t100_s1` = 2,662.2s (44.4 min). (The seconds and the minutes were mislabelled as one figure until 2026-11-28; see the correction beside the table.) Two cells plus one in flight is ~2.3 h, so the 12 h limit is excluded and no other cause fits a run that left two complete cells and no combined report. The two measurements agree to within 4%, which also lifts the three-cell-per-session cap: at 46 min a cell, 10 h of headroom is 13 cells | §[Session B produced 2 of 6 cells](#session-b-produced-2-of-6-cells-and-what-that-means--2026-11-16); B's `t100_s0`/`t100_s1` institution CSVs |
| 2026-11-16 | **WITHDRAWN: the claim that session B "exited 3"** | It was **inferred** from the reported high-edge tau — a high edge exits 3 after the reports are written — and then written into a table of measured outcomes as though observed. B's exit code and wall time are unknown. Two signals that B was incomplete (figures for seeds 0 and 1 only; the binding count holding in "both seeds") were in the hand-off and were read as reporting gaps rather than run gaps | §[session B produced 2 of 6 cells](#session-b-produced-2-of-6-cells-and-what-that-means--2026-11-16) |
| 2026-11-16 | **CORRECTED: the low-edge risk falls as the visibility target falls; it does not rise** | An earlier note said targets 0.50 and 0.25 would push the F1 optimum "lower still" because institutions see more of each campaign. Backwards: seeing more moves the optimum **up**. An institution's own ceiling *rises* as the target falls (0.139 → 0.346 on validation), so the starved regime is target **1.0**. Both observed near-floor taus were at target 1.0, which is the mechanism rather than a coincidence, and it is why the replacement plan runs `t100_s2` alone and first | README Reading 1; B's taus CSVs |
| 2026-11-15 | **OPEN, stopped for a decision (O1): which model seed(s) the centralized arm of 4.4 uses** | Phase 3's seeds are **model** seeds; Phase 4's are **visibility** seeds, and all 96 Phase 4 boosters are trained at model seed 0. The three readings give 0.696 / 0.780, 0.6845 / 0.7667 and 0.679 / 0.760, and D4 asks for both the 3-seed Phase 4 scope and reproduction of a headline that is a **5-seed mean**. Implemented with no default so it cannot be chosen silently. Recommendation: `matched_seed0`, the only reading where the arms differ only in the condition | §[O1](#o1-which-model-seeds-the-centralized-arm-uses); `federation/centralized.py` `MODEL_SEED_POLICIES`; `docs/reference/evaluate_baseline.csv` |
| 2026-11-15 | **D1 — the model under federation is the frozen Phase 3 XGBoost baseline, 66 features, unchanged from 4.1** | Changing the model and the condition at once would make every difference uninterpretable. Nothing in 4.2/4.3/4.4 touches the hyperparameters or the feature set | user decision D1; `models/xgb_baseline.py` |
| 2026-11-15 | **D2 — stage 4.2's FedAvg analogue is SCORE AVERAGING**: all K boosters applied to each institution's own view, equal weights, nothing retrained. No weighted variant | A booster has no parameter vector space to average in: tree content is discrete structure, trees are fitted sequentially on residuals so index `j` pairs unrelated corrections, and two views split differently at the root. Where parameters cannot be averaged, federated learning combines at the output. Equal weights because unweighted is **untuned** — any weighting is fitted and would breach the equal-effort constraint | user decision D2; §[stage 4.2](#stage-42-the-fedavg-analogue-for-a-tree-ensemble--implemented-2026-11-15); `federation/fedavg.py` |
| 2026-11-15 | **D3 — stage 4.3 shares the window NODE FEATURES of boundary accounts only**, computed on the union of the views holding each account; specs refitted and boosters retrained per institution on the augmented view; evaluated as 4.3a (own model) and 4.3b (score-averaged) | Separating the two effects needs both evaluations: 4.3a − 4.1 isolates the evidence, 4.3b − 4.2 isolates it under federation. **Consequence of the definition:** rows do not move, so the visibility mask and the per-institution ceiling are unchanged and 4.3 cannot raise a ceiling — which is what keeps the comparisons paired against one denominator | user decision D3; §[stage 4.3](#stage-43-boundary-account-evidence--implemented-2026-11-15); `federation/evidence.py` |
| 2026-11-15 | **D4 — stage 4.4 re-reports the Phase 3 centralized model in the Phase 4 cell grid as the `K = 1` case**, no retrain, one run per model seed replicated across cells | Rule 1 pairs over identical cells and the Phase 3 result is indexed by model seed, not by visibility cell. Evaluating it through a degenerate one-institution assignment reuses tau selection, the grid-edge policy, the ceiling and the summariser, so the arms are measured by the same code; D4's `total_B = per_inst_B = B` then falls out of `budget_share(B, 1)`. A centralized model cannot depend on a visibility assignment, so replication is exact rather than a shortcut | user decision D4; §[stage 4.4](#stage-44-the-centralized-arm-inside-the-phase-4-cell-grid--implemented-2026-11-15) |
| 2026-11-15 | **D5 — primary points stay `f1` and `total_10`; all comparisons paired per (target, seed, institution) or (target, seed, union) over identical cells; every pooled mean keeps its binding count and median/min/max spread** | Already designated 2026-11-14 before any federated arm existed, on the matched-volume reading, which is structural and did not move when the sample's binding result reversed | user decision D5 |
| 2026-11-15 | **D6 — `uncapped_*` renamed `per_inst_*` throughout** | Recorded in full in its own row below | user decision D6 |
| 2026-11-15 | **Condition labels are `isolated`, `fedavg`, `evidence`, `fedavg_evidence`, `centralized`**, replacing the placeholders `fedavg_only` / `fedavg_embedding` in `constants.CONDITIONS` and the frontend theme | The README had recorded this as a question 4.2 would settle. "Embedding" is wrong for a tree model — 4.3 shares window **node features**, and there is no embedding anywhere in it — and "only" named nothing | §[stage 4.2](#stage-42-the-fedavg-analogue-for-a-tree-ensemble--implemented-2026-11-15); `constants.CONDITIONS`; `frontend/src/theme.ts` |
| 2026-11-15 | **The stage 4.3 shared-evidence cache holds float64, never float32** — do not "optimise" it back | float32 halves the memory and was the first implementation. It made the node-feature substitution **lossy by ~1e-7** on `log_in_amount` and `log_out_amount` for **every** account, including the accounts where the substitution must be an exact no-op because their owner already saw every incident edge. The effect would have been a silent float-noise difference between 4.3a and 4.1 **in every node column of every row**, present even where no evidence was shared — so a 4.3a − 4.1 contrast would have measured rounding alongside the evidence, with no symptom anywhere except the numbers. Caught only by `test_an_owned_accounts_features_are_unchanged`, which asserts exact equality rather than a tolerance; a tolerance-based test would have passed | `federation/evidence.py` `BoundaryEvidence.global_nodes`; `tests/test_federation_phase4.py` |
| 2026-11-15 | **O1 DECIDED: the centralized comparator is `matched_seed0` — model seed 0, 0.696 / 0.780** | Phase 4 studies **fragmentation, not model seed**. All 96 federated boosters are model seed 0, so a comparator at any other seed, or at a mean over seeds, would carry a model-seed difference inside the contrast. `phase4_seeds_as_model_seeds` rejected explicitly: it would make centralized the only arm whose model varies per cell, so its spread would be **model noise** against every other arm's **visibility noise**, and those are not the same quantity. Phase 3's 0.679 / 0.760 remains the baseline headline as a five-model-seed mean, reported beside the comparator and never as it | user decision O1, 2026-11-15; §[the two centralized numbers](#the-two-centralized-numbers-and-why-both-are-right) |
| 2026-11-15 | **Bracket notation dropped for the Phase 3 centralized figure**: "0.679 [0.661, 0.696]" now reads "0.679 (five-model-seed mean; per-seed range 0.661-0.696)" everywhere | Brackets read as a confidence interval. It is a **seed range**, and every other interval in this README is a bootstrap CI, so the notation actively misled | user decision, 2026-11-15 |
| 2026-11-15 | **A floor on interpretable Phase 4 differences: ~0.04 relative recall (~2 campaigns of 56)** | Phase 4's three seeds vary visibility only, since all boosters are model seed 0, so model-seed noise is held fixed and invisible. Phase 3 measures it at centralized: 0.661-0.696 recall, 0.74-0.78 relative across five seeds. That is a seventh to a fifth of the union → centralized gap Phase 4 is trying to close, so a smaller difference between arms cannot be distinguished from noise in a quantity the design does not vary | user decision, 2026-11-15; `docs/reference/evaluate_baseline.csv`; Known limitations |
| 2026-11-15 | **`isolated.run_cell` and `evaluate_institution` take `condition`, `scorer_for` and `trainer`; 4.2 and 4.3 supply a scorer and nothing else** | Two copies of the evaluation loop would be two chances for the arms to diverge silently, and a paired comparison over cells measured by different code is not a paired comparison | `federation/isolated.py`; `docs/reference/phase4_unprompted_decisions.md` C3 |
| 2026-11-15 | **Recorded, from session B: the union's ceiling equals the centralized ceiling exactly, and the union still recovers 0.16-0.26 less of it. The deficit is SCORING, not visibility** — and [Reading 2's prediction](#measured-on-the-1-sample--development-only-not-for-quotation) that a near-ceiling floor would leave 4.2 little to do is **withdrawn** | Union test oracle recall **0.8928571** (50/56) at target 1.00, identical to the centralized L = 48 ceiling; union relative recall 0.500 / 0.600 against centralized 0.760. Identical ceilings mean identical visibility, so what differs is what each arm's scorer finds inside the reachable set. On the sample an institution reached 0.62-0.89 of its own ceiling and the conclusion was that only evidence sharing had room; on full data it reaches 0.306-0.369, so `fedavg` has **measured** room at unchanged visibility. Keeping the withdrawn reading in place, where it was written in advance, rather than deleting it | session B CSVs, uncommitted pending session C; §[session B](#the-full-data-run-session-b-the-ceiling-holds-the-recall-does-not--done-2026-11-15) |
| 2026-11-15 | **D6 — the per-institution full-budget points are renamed `uncapped_10/50/100` → `per_inst_10/50/100`, applied throughout** (schema, reports, tables, tests, runbook), and session C migrates session B's cached cells so one report never carries two names for one point | Session B measured `binding_fraction = 1.0` for every per-institution budget point: the budgets **do** bind on full data, against 0 of 8 on the sample, so `uncapped` asserted the opposite of the data. Reverting to `budget_*` is still rejected — it invites comparison against a centralized model's budgeted 10/day while the union spends 8 × B, which is what `total_10` exists to avoid. `per_inst_*` carries the structure (whose budget it is) and no finding, which is the lesson: a label must not encode a measurement, because measurements reverse and reports already written cannot be renamed. The sample misled for a statable reason — whether a budget binds is a property of **data density**, and thinning the background is exactly the operation that changes it | user decision D6, 2026-11-15; `federation/isolated.py` `operating_points`; `phase4_isolated_taus.csv` `budget_binding` |
| 2026-11-15 | **Defect fixed before session C: a RELOADED cell's exclusions are re-derived from its rows, so the session that writes the authoritative report names every excluded cell in it and its exit code describes the report it wrote** | Sessions B and C split the 12 cells and C writes the one report. The reload path re-read the rows but left `high_edge`, `edge_taus` and the per-cell provenance behind with the session that evaluated them, so C would have exited **0** while reporting B's cell that was excluded at the grid top, and would not have **named** it — the one thing "excluded and named" requires, in the only report that matters. Found while confirming the grid-edge policy had been applied as agreed. Same class as the session-B `sys.path` defect: created by splitting one run across sessions, invisible on the sample | `scripts/kaggle/kaggle_runner.py` `_reloaded_cell_edges`; `tests/test_federation_isolated.py` (2 new tests) |
| 2026-11-15 | **Recorded: the eight institutions are NOT exchangeable, and institution 0 is the hub holder by construction. The LEVEL of the isolated per-institution mean is therefore not interpretable on its own — only differences against 4.2 and 4.3, paired per institution, are.** This is stated beside the numbers themselves (§5(a), the head of the measured subsection, the generated report's preamble) and not only in Known limitations; §5(a)'s earlier phrasing "what does a typical bank achieve alone" is removed. The unweighted mean over the fixed panel is kept, and **every pooled mean now carries its median, min and max with the institutions that produced them**, over the same institutions the mean averages | Institution 0 held the most training positives in **12 of 12** full-data cells. The cause is deterministic, not stochastic: `assign_institutions` walks banks largest-volume-first into the least-loaded institution and breaks ties at the **lowest index**, so with every load at 0 the dataset's largest bank lands in institution 0 every time, and the assignment is seed-independent. Volume is balanced to within one endpoint-slot, but institution 0 is one hub bank plus small ones (bank 70 = 33.6% of its own load, against 4.7-9.9% elsewhere) and a hub is an endpoint of disproportionately many edges — so it holds 44.2% more positives on 2.0% more rows. **Reach, not ownership**: campaign-account ownership is not biased toward it. The mean survives as the floor because 4.2 and 4.3 are **paired per institution**, so institution 0 appears on both sides and its atypicality cancels in the contrast; it biases the level, not the result. No interval is affected, because the CIs are per-seed bootstrap over campaigns and no standard error is ever taken across institutions. Weighting was rejected: by rows it moves the figure ~2% and answers a question nobody asked, by positives it weights each institution by the fraud it already sees — the very quantity being measured | user question, 2026-11-15; `docs/reference/train_isolated.csv`; `federation.isolated.pooled_mean`; `tests/test_federation_isolated.py`; §[not exchangeable](#the-institutions-are-not-exchangeable-institution-0-holds-the-hub-bank) |
| 2026-11-15 | **Recorded: the thin-positive tiers were the right decision in advance and did not bind on the full data.** They stay in the code unchanged | 96 of 96 cells came out `normal` — 0 `untrained`, 0 `thin` — and the thinnest cell carries 1,003 positives against a `MIN_POSITIVES_TO_TRAIN` of 10. Kept because the scheme cost nothing, because it is what separates "this bank caught nothing" from "this bank had nothing to learn from" should 4.2 or 4.3 produce such a cell, and because the alternative was discovering at evaluation time that a booster had never seen a positive. Recorded explicitly so the absence of `untrained` cells in the reports reads as a measured outcome rather than as machinery that was never built | `docs/reference/train_isolated.{md,csv}`; §[stage 4.1](#stage-41-the-isolated-condition--approved-and-implemented-2026-11-14) §8 |
| 2026-11-14 | **PRIMARY comparison points for all of Phase 4, designated 2026-11-14 before any federated arm existed: `f1` and `total_10`.** Every condition-to-condition comparison is made at these two; the other five points are reported and are not comparison points. The designation travels in the data as a `primary` column | They are the only two points where the threshold is determined by something: `f1` by the frozen selection rule on validation, `total_10` by a budget that actually binds (5-7 of 8 institutions, against 0 of 8 at the per-institution budgets). Fixed in advance for the same reason equal tuning effort was — a comparison point chosen after seeing which arm it favoured is not a comparison point, and the choice would be invisible in the result | user decision, 2026-11-14; `federation.isolated.PRIMARY_POINTS`; §[stage 4.1](#stage-41-the-isolated-condition--approved-and-implemented-2026-11-14) §5 |
| 2026-11-14 | **The per-institution full-budget points are renamed `uncapped_10/50/100`** (from `budget_*`) in the schema, the reports and every table, with the binding count kept beside them. **Superseded 2026-11-15 by D6: `uncapped_*` → `per_inst_*`**, because the first reason below reversed on full data; the second reason stands and is why the name did not revert to `budget_*` | For an isolated institution they are **not budgeted operating points**: an institution seeing a fraction of the traffic cannot raise 10 alarms a day even at the grid's most sensitive threshold, so the budget never binds and the threshold is set by the grid floor. Measured: binding in **0 of 8** institutions at every target. A name reading `budget_10` invites a reader to compare it against a centralized model's genuinely budgeted 10/day, which is the error the binding count exists to prevent; the name should not have to be corrected by a footnote | user decision, 2026-11-14; `phase4_isolated_taus.csv` |
| 2026-11-14 | **Recorded before 4.2 is designed: any benefit from `fedavg` or `fedavg_exchange` must come from improving the SCORER** — not from assembling clusters that could not otherwise be assembled, and not from relieving alert pressure | Two stage 4.1 findings combine. The isolated **union** already reaches the centralized ceiling, by the argument from the frozen visibility rule, so there is no structural headroom. And isolated institutions are **evidence-limited, not alert-limited**: each reaches 0.6-0.9 of its own ceiling while holding a fraction of the evidence, and the alert budget binds in 0 of 8 at the per-institution budgets. Written down before the conditions are designed so the claim cannot be adjusted afterwards to fit a result; a null result stays an expected possible outcome, reported as a finding | user decision, 2026-11-14; §[stage 4.1](#stage-41-the-isolated-condition--approved-and-implemented-2026-11-14) |
| 2026-11-14 | **`MODEL_TAU_GRID` extended to `1 - 1e-7`, approved and applied**: six points added — 0.99995, 0.99999, 0.999995, 0.999999, 0.9999995, 0.9999999 — before the full-data run. 1.0 is excluded | Headroom was one grid point (the highest tau ever chosen on full data was 0.9995 against a top of 0.9999) and stage 4.1 makes 672 threshold choices; a sweep step above 0.99 costs 2.6s against 9.1s at 0.05, so the six points add ~26 min to a 96-cell run; and the tail stops where float32 does, since the largest float32 below 1.0 is 0.99999994 while `1 - 1e-8` **is** 1.0. **A finer tail does give selection slightly more freedom, and that is acceptable because the selection rule is fixed in advance and applied identically across every model and condition** — so it is not a tuning advantage for any arm. 1.0 is excluded because `score >= 1.0` would keep whatever rounds to exactly 1.0, which depends on the build and is not reproducible | user decision, 2026-11-14; §[stage 4.1 §12](#12-grid-edge-policy-and-the-extension-of-model_tau_grid); `tests/test_tau_and_budgets.py` |
| 2026-11-14 | **Every `(institution, operating point)` cell carries a `budget_binding` flag, and every pooled budget number prints how many of its cells had a binding budget**, with the non-binding institutions listed. If the binding fraction differs materially between two conditions, the README says so rather than averaging over it | An isolated institution sees a fraction of the traffic, so a nominal 100 alarms a day is often more than it could raise at its loosest threshold, while the centralized model at the same nominal budget is in the opposite position. Pooling the two into one "recall at 100 FA/day" compares a **budgeted** operating point against an **unbudgeted** one, and the difference would be invisible in the recall alone. The F1 point has no budget and reports no binding fraction rather than a misleading zero | user decision, 2026-11-14; `federation.isolated.binding_summary`; `tests/test_federation_isolated.py` |
| 2026-11-14 | **Grid-edge policy, fixed before the full-data run. A chosen tau at the TOP of the model grid makes that operating point UNDEFINED** — excluded from both pooled means, listed with its rejected tau, **never scored 0** — because the optimum lies beyond the grid and the point was therefore not found | Identical in kind to an unaffordable budget, and reported the same way: a detector that could not be operated at a point was not measured at that point, and a mean that absorbs it as 0 reports a measurement that was never made. Decided in advance so that no cell's treatment can depend on having seen which cells hit the edge | user decision, 2026-11-14; §[stage 4.1 §12](#12-grid-edge-policy-and-the-extension-of-model_tau_grid); `tests/test_federation_isolated.py` |
| 2026-11-14 | **A chosen F1 tau at the BOTTOM of the grid stops the full-data run and is NOT recorded** (`--allow-low-edge-tau` overrides, for the thinned sample only). **A bottom-edge *budget* tau is neither flagged nor excluded** | At the full data's 0.102% prevalence the most sensitive threshold on the grid should not be the best one; if it is, something is wrong with the data, the weighting or the grid, and recording the cell would bury that. The budget exception is measured, not assumed: on the sample **166 of 224** (institution, operating point) cells chose tau = 0.05, of which **163 are budget points** — a low budget tau says only that the budget is loose, not that an optimum is missing, so treating every low edge alike would have excluded three quarters of the matrix for no reason | user decision, 2026-11-14, with the budget refinement measured; §[stage 4.1 §12](#12-grid-edge-policy-and-the-extension-of-model_tau_grid) |
| 2026-11-14 | **Proposed, awaiting approval: `MODEL_TAU_GRID` gains six points at the top** — 0.99995, 0.99999, 0.999995, 0.999999, 0.9999995, 0.9999999 — **before** the full-data run, not in response to results. The grid is a frozen definition, so the code is unchanged until this is approved | Three measured reasons. The current headroom is **one grid point**: on the full data the highest tau ever chosen was 0.9995 (GNN at a budget) and 0.999 for XGBoost, against a top of 0.9999, and 4.1 has 672 (institution, operating point) chances to need the next step. It is nearly free: a sweep step costs 9.1s at tau 0.05 but **2.6s** from 0.99 up, so six points is ~16s per institution-cell, ~26 min across the run. And it stops where float32 does: the largest float32 below 1.0 is 0.99999994, so `1 - 1e-7` is the last distinguishable threshold while `1 - 1e-8` **is** 1.0. **1.0 itself is excluded on purpose** — `score >= 1.0` would keep whatever rounds to exactly 1.0, which depends on the arithmetic and the build and is not reproducible | §[stage 4.1 §12](#12-grid-edge-policy-and-the-extension-of-model_tau_grid); `docs/reference/evaluate_baseline_tau_curve.csv`, `evaluate_baseline_budgets.csv` |
| 2026-11-14 | **The isolated union's oracle ceiling equals the centralized oracle ceiling** — not structurally but **with the 6-hour detection grid, the lookback and the deadlines in force**. Recorded as an **argument from the frozen visibility rule, with no figure attached** until the full-data run confirms one; the sample run is cited only as a consistency check, in which the two agreed exactly in every cell (2026-11-14 amendment) | The proof is the same degree-2 argument, carried through time: if the centralized oracle detects a campaign at `t`, some window-local component held three of its accounts; that component contains an account with two campaign counterparties; that account's institution is an endpoint of **both** of those edges, so it sees the same component in the same window at the same `t` — the same detection time, hence the same lead time and the same side of the deadline. Consequence, declared in advance: a null result for 4.2 or 4.3 is an expected possible outcome, because there is no structural headroom for coordination to recover | `scripts/run_isolated.py`, `scripts/run_structural_ceiling.py`; §[stage 4.1](#stage-41-the-isolated-condition--approved-and-implemented-2026-11-14) |
| 2026-11-14 | **Stage 4.1 evaluates SEVEN operating points, not four**: `f1` and `per_inst_10/50/100` at each institution's own full budget, plus `total_10/50/100` at `B / K` each so the union's summed volume meets `B` | Measured on the sample at target 1.0: the union's deduplicated volume at `per_inst_10` is **23.3 false alarms a day**, because eight institutions each inside 10/day are not together inside 10/day, while at `total_10` it is **4.0**. Comparing a 23.3/day union against a centralized model at 10/day would measure a floor that outspends what it floors. Both readings are kept because they answer different questions — eight banks with their own analysts, and one supervisory desk — and the uncapped-budget union prints its realized total beside it so it cannot be quoted as matched | `phase4_isolated_union.csv`; §[stage 4.1](#stage-41-the-isolated-condition--approved-and-implemented-2026-11-14) §5 |
| 2026-11-14 | **The union's alert volume is counted by a second pass over the detection grid, and that pass is cross-checked against `evaluate_split` per institution** | `EvaluationResult` keeps cluster **sizes** and not account sets — deliberately, since it never stores account names — so there is nothing in it to deduplicate by. The second pass calls the same frozen `extract_clusters` and `classify_cluster`, and a test requires its per-institution false-alarm and hit counts to equal `evaluate_split`'s for every institution at two taus. Without that check the union's volume could be measured by a different rule from every per-institution number in the same table | `tests/test_federation_isolated.py` |
| 2026-11-14 | **Stage 4.1 approved, 2026-11-14.** The `isolated` condition is implemented as designed: an institution is restricted by its **scorer**, not by its data, so the Phase 3 evaluation code runs unchanged, and each institution gets **its own oracle ceiling** per target | The centralized ceiling (0.821 / 0.893) is a property of the centralized view; dividing an institution's recall by it would measure against a bound that institution could never reach. Restricting by the scorer rather than by `full_df` keeps the ground truth global - the unassigned-laundering set that makes a cluster `ambiguous` is derived from that argument, so filtering rows would silently reclassify ambiguous clusters as false alarms and move every budget-chosen tau | user approval, 2026-11-14; §[stage 4.1](#stage-41-the-isolated-condition--approved-and-implemented-2026-11-14) |
| 2026-11-14 | **The earlier "five seeds, both lookbacks" instruction for Phase 4 is WITHDRAWN. The frozen scope stands: 3 seeds, L = 48.** Standing rule for any future widening: **seeds widen, lookbacks do not** | The instruction was written from Phase 3 habit. L = 48 was settled by the Phase 3 selection rule on validation, and re-opening a decided rule inside a later phase is drift. Cost measured: 96 cells against 320, ~7-12 CPU hours against ~20-34 for 4.1 alone and ~25-35 against ~90-110 for the rest of Phase 4, inside a two-week finish. Any widening binds 4.2 and 4.3 too, since two conditions are only pairable over identical cells | user decision, 2026-11-14; §[stage 4.1](#stage-41-the-isolated-condition--approved-and-implemented-2026-11-14) §1 |
| 2026-11-14 | **The per-institution mean is reported TWICE: over all 8 institutions, and over trained institutions only.** An institution with 0 positives is `untrained` and enters the all-8 mean at recall 0; 1-9 positives trains and is flagged `thin`; `MIN_POSITIVES_TO_TRAIN = 10` stays a reporting label, never a gate | A single mean conflates **"cannot see the campaign"** with **"had no labels to learn from"**, and those are different claims about federation - the first says fragmentation hides evidence, the second says it starves learning, and 4.2 addresses them by different mechanisms. Recall 0 rather than undefined for an `untrained` cell because "this bank has nothing to learn from and therefore catches nothing" is a real outcome of the condition, not missing data. Refusing to train at 9 positives and training at 10 would delete a real outcome on an arbitrary boundary | user decision, 2026-11-14; §[stage 4.1](#stage-41-the-isolated-condition--approved-and-implemented-2026-11-14) §8 |
| 2026-11-14 | **Zero qualifying clusters at an existing tau is recall 0; no affordable tau on the grid is UNDEFINED**, excluded from the pooled mean and listed by cell with its reason | Two different events. A detector that was operable and found nothing is a measurement - the Phase 3 precedent is the no-format GNN producing zero clusters at 10 FA/day in all five seeds at L = 24, reported as a finding. A budget no tau can meet is not an operating point at all; `select_tau_for_budget` already returns `None` there deliberately, and recording 0 would drag the pooled mean down with a cell that was never measured. Every pooled number therefore prints its denominator | user decision, 2026-11-14; §[stage 4.1](#stage-41-the-isolated-condition--approved-and-implemented-2026-11-14) §9 |
| 2026-11-14 | **The union's primary operating point matches TOTAL alert volume** - B / K per institution, duplicate cluster identities deduplicated, realized volume printed beside it, and the per-institution-B union reported separately. **The union is a regulator's or FIU's number, not a bank's** | Eight institutions each at 10 false alarms a day spend 80 a day; compared against a centralized model at 10 that is not a floor but a detector with eight times the budget. Equal split specifically **because it is untuned**: allocating the budget by anything data-dependent would be a tuning step the equal-effort constraint does not cover, and would hand the floor an advantage the federated conditions never got. The union is attributed to a supervisory reader because no individual bank can compute it, see the other seven streams, or benefit from the deduplication - dedup only means anything for an entity that sees everything | user decision, 2026-11-14; §[stage 4.1](#stage-41-the-isolated-condition--approved-and-implemented-2026-11-14) §5 |
| 2026-11-14 | **A null result for `fedavg` or `fedavg_exchange` is declared IN ADVANCE to be an expected possible outcome, reported as a finding and not treated as a failure to tune** | The isolated **union** already reaches the centralized ceiling - an argument from the frozen visibility rule, carried in the README without a figure until the full data confirms one, and consistent with the sample in every cell - because a three-account component always contains an account with two campaign counterparties, and that account's institution is an endpoint of both of its edges whatever the assignment does with the rest. There is therefore no structural headroom for coordination to recover, and any benefit must come from timing, learning or feature quality. Declared before the runs for the same reason equal tuning effort was: a result that only counts when positive is not a measurement | user decision, 2026-11-14; `scripts/run_structural_ceiling.py`, §[stage 4.1](#stage-41-the-isolated-condition--approved-and-implemented-2026-11-14) §4 |
| 2026-11-14 | **Stage 4.1 is the `isolated` condition**, not the FedAvg design proposal; the tree-model definitions of `fedavg` and `fedavg_exchange` move to **4.2** and **4.3**, and the Kaggle runner stays at 4.4 | 4.1 produces the floor every later condition is measured against, so it comes first: a federation that does not beat uncoordinated banks each reporting separately has bought nothing. The `fedavg` definition is not needed to measure the floor, and deciding it later keeps the reservations about calling probability-averaging "FedAvg" open until the condition that depends on them is designed | user decision, 2026-11-14; §[the 4.1 proposal](#stage-41-the-isolated-condition--approved-and-implemented-2026-11-14) |
| 2026-11-14 | **A per-institution ceiling is computed per institution per target, and the centralized ceiling is never reused for an institution's number**. The oracle runs through the same masking scorer as the model | An institution that sees a quarter of a campaign's edges has its own, much lower ceiling, because the three-account component may not exist in its slice at all; dividing its recall by 0.893 would understate it against a bound it was never able to reach. Measured consequence of getting this wrong: the per-institution **structural** reach is 0.255 at target 1.0 against 0.546 at target 0.25, so the ceiling moves in the opposite direction to the intuition the sweep is built on | user instruction, 2026-11-14; `scripts/run_structural_ceiling.py` |
| 2026-11-14 | **Phase 3 is COMPLETE. The gate question is answered: a centralized model can discover campaigns early, and the graph model does not beat the non-graph baseline.** XGBoost reaches 0.679 test recall at L = 48 (0.760 of the ceiling); at a matched 10 FA/day budget the GNN reaches **0.525 against XGBoost's 0.654** | Five seeds, two lookbacks, two variants, on the full data, with the stage 3.3 retrain reproducing every recorded number to three decimals — so the baseline is a confirmed regression check, not a single run. The GNN's F1-point recall at L = 24 (0.661) is inside seed noise of XGBoost's (0.654) but costs **5× the alerts** (20.3 against 3.8 a day), and it is noisier across seeds (sd 0.046–0.065 against 0.009–0.016) | `docs/reference/evaluate_baseline.*`, `evaluate_gnn.*`, `compare_models.*`; tag `v0.3-phase3` |
| 2026-11-14 | **The GNN's shortfall is located at CLUSTER EXTRACTION, not at edge ranking** — and this is recorded as a **finding, not a defect to fix**. Neither the GNN nor the extraction rule is changed in response | Edge-level AP on test at L = 24 is **0.394 (XGBoost) against 0.392 (GNN)**, and on the four validation-detection windows the GNN early-stops on the **GNN ranks better**, 0.435 against 0.425 — yet its campaign recall at 10 FA/day is 0.525 against 0.654. The mechanism is in the false-alarm cluster shape: at the F1 point (test, L = 24, seed 0) XGBoost produces **16** false-alarm clusters, **all exactly 3 accounts**, while the GNN produces **158**, mean **3.20** accounts and up to **6**. Message passing correlates the scores of adjacent edges, so the GNN's high scores arrive in connected neighbourhoods and form spurious connected components; XGBoost scores transactions independently, so its high scores are scattered and rarely form a connected triple. The property that should help a graph model works against it under connected-component extraction. Tuning the model or relaxing the extraction rule now would make the comparison a record of how much attention each model received — equal tuning effort was the condition that made it a comparison of models at all | `compare_models_edge_ap.csv`, `false_alarm_cluster_shape` in `compare_models.json` |
| 2026-11-14 | **At L = 48 the GNN is behind on edge ranking too** — 0.350 against 0.387 — which is a separate deficit from the extraction effect and is reported as such | Reported rather than merged into the extraction finding, because the two have different causes and different implications: at L = 24 the ranking is equal and only extraction costs the GNN, while at L = 48 it loses at both stages. Conflating them would overstate how general the extraction mechanism is | `compare_models_edge_ap.csv` |
| 2026-11-14 | **Recorded: the no-format GNN cannot operate at the 10 FA/day budget.** At L = 24 it yields **zero clusters in all five seeds**; at L = 48, two of five are zero and a third yields one or two | There is no threshold on the frozen grid at which it alerts inside the budget and still detects anything, so its 0.032 mean recall is not a weak detector but one switched off by its own threshold. Reported rather than worked around: widening the grid for one arm would break the "one grid for every model and condition" rule that keeps a comparison from being a comparison of search effort. The XGBoost ablation reaches 0.511 at the same budget | `evaluate_gnn_budgets.csv`, `compare_models_clusters.csv` |
| 2026-11-14 | **Phase 4 uses XGBoost only. No GNN in any federated condition**; the GNN remains the Phase 3 centralized comparison | On the full data at L = 24, seed 0, the GNN matched XGBoost's test recall (**0.661**, 0.804 of the ceiling) while raising **33.3 false alarms a day against 3.4** — ten times the alert volume for the same recall — and at a matched ~4 alarms a day reached **0.231** validation recall against XGBoost's **0.423**. Equal recall at ten times the alert load is worse, not equal, so the federated comparison is built on the baseline model. This also keeps Phase 4 inside a two-week finish: four conditions × four bins × three seeds is already 48 cells, and a GNN arm would need a GPU session per cell | user decision, 2026-11-14; §[3.4.3 quick check](#343-quick-check--done-provisional-one-seed) |
| 2026-11-14 | **Phase 4 runs the full feature set only** — no `no_format` arm | The payment-format ablation is settled as a **centralized** result: format buys coverage, not earliness, with the direct paired earliness CI including zero in all ten test cells. Re-running it across four federated conditions would double the matrix for a question already answered. The limitation this leaves is explicit: Phase 4's absolute numbers inherit whatever the format shortcut contributes, so they are read as *differences between conditions*, which the shortcut affects equally | user decision, 2026-11-14 |
| 2026-11-14 | **Phase 4 uses seeds 0, 1, 2 — three, not five** | Timeline. Recorded as a limitation: three seeds give wider confidence intervals than Phase 3's five, and any Phase 4 difference smaller than the seed spread is reported as undemonstrated rather than claimed | user decision, 2026-11-14 |
| 2026-11-14 | **Phase 4 uses one lookback, L = 48**, chosen by the frozen Phase 3 protocol on validation (recall 0.531 against 0.385) | Carrying both lookbacks would double a 48-cell matrix. The protocol selects on validation and that is what was followed, but the margin is thin and is stated as such: it shrank to ~1.4 of 56 campaigns on test and cost ~3× the false alarms. Using the protocol's answer rather than re-litigating it keeps the selection rule consistent with Phase 3 | user decision, 2026-11-14; §[stage 3.3 results](#stage-33-results-full-data-five-seeds--complete) |
| 2026-11-14 | **K = 8 institutions is unchanged in Phase 4** | Every transaction is visible to both endpoint banks' institutions, so the structural visibility floor is ~`2/K`. Halving K to 4 would raise that floor from ~25% to ~50% and flatten the dose-response curve the experiment exists to measure | user decision, 2026-11-14 |
| 2026-11-14 | **Stage 4.0: an institution's view is a `windows.Window`, and the Phase 3 featuriser is reused on it unchanged** rather than given a federated variant | A second featuriser would be a second place for the leakage properties to be wrong, and the whole point of the comparison is that conditions differ only in what each party can see. Returning the same `Window` type means `features.build_window_features` computes an institution's node features from its own view by exactly the code that computes them centrally, and a view stays a pure row subset, so no institution identity can reach the model inputs | implementation, stage 4.0; `tests/test_federation_views.py` |
| 2026-11-14 | **Stage 4.0 reporting threshold: an institution with fewer than 10 positive rows in its pooled training matrix is reported as "starved"** (`federation.MIN_POSITIVES_TO_TRAIN`) | Not a frozen research definition — a reporting threshold, so that an institution that cannot learn the positive class at all is a finding before a training session discovers it. What the `isolated` condition should *do* about a starved institution is a 4.1 decision, deliberately not pre-empted here. On the 1% sample no institution is starved at any target; the thinnest cell has 274 positives | implementation, stage 4.0 |
| 2026-10-05 | Exclude data on/after Sept 11 (`CUTOFF`) from model input | Only 1,108 rows remain after the cutoff and 59.1% are laundering (vs. ~0.1% overall) — a model could learn "late = laundering" instead of real signal | notebook cell `280d9179` |
| 2026-10-05 | Test split moved from Sept 8–10 to Sept 6–7 | With the old split, 74 of 76 eval_ok test campaigns were truncated by the cutoff before completing | notebook cells `280d9179`, `6b9b3892` |
| 2026-10-05 | Size filter: `eval_ok` requires `n_txn >= 3` and `n_accounts >= 3` | About a quarter of campaigns have only 1–2 transactions, where lead time is not a meaningful concept | notebook cell `280d9179` |
| 2026-10-05 | `K` (institutions) changed from 3 to 8; the originally-considered 10% visibility target was dropped | Every transaction is visible to both of its endpoint banks, so the achievable visibility floor is ~`2/K`; `K=3` can't reach low visibility, and median campaigns have only 8 accounts to spread around | notebook cells `77e5003e`, `ed484d7c` |
| 2026-10-05 | Hub types (`FAN-IN`, `FAN-OUT`, `GATHER-SCATTER`) used as a control group, always at visibility 1.0 | The hub account's own bank sees every transaction in the campaign by construction | notebook cell `77e5003e` |
| 2026-10-05 | Analysis uses achieved-visibility bins, not raw targets | Local search only reaches a median of 0.33 at target 0.25 (not 0.25), and small campaigns bottom out around 0.5 | notebook cells `ed484d7c`, `52107d17` |
| 2026-10-05 | Results reported with and without campaigns sharing accounts across splits | 100 accounts appear in more than one campaign (83 of them across different splits); 7 of 37 fragmentable test campaigns are affected | notebook cells `52107d17`, `cb0caa40` |
| 2026-10-05 | Unassigned laundering rows used for training labels, excluded from campaign evaluation | 1,968 of 5,177 laundering rows belong to no campaign in the pattern file | derived from notebook cells `cd70c51d`, Frozen definitions |
| 2026-10-05 | `HI-Medium` kept as an optional later replication dataset, not used now | Keeps scope to one verified dataset for the main experiment while leaving a path to test generalization later | project spec |
| 2026-10-06 | Campaigns relabelled `"unfragmentable"` are **still reassigned** in the five experiment runs; reassignment is decided by topology (`eval_ok` + non-hub `base_type`), recorded as the `reassignable` column | They receive the same visibility treatment as every other fragmentable campaign and simply land in the `"100"` bin at every target — which is itself the finding. Excluding them would leave them at whatever the natural bank split happens to give, which is not necessarily >= 0.9, so they would not sit consistently in the control group | user decision, 2026-10-06 |
| 2026-10-06 | Bank volume ties broken by ascending bank id; banks with zero pre-cutoff volume still get an institution (sorted last) | The frozen definition only says "sort by volume descending", leaving ties unspecified — pinning the tie-break makes the mapping fully reproducible. Zero-volume banks must still be assigned because a campaign crossing the cutoff can reference a bank with no pre-cutoff activity, which would otherwise raise a lookup error during visibility recomputation | implementation, Stage 2 |
| 2026-10-06 | Achieved visibility is exported for **every** campaign (all 370), not only the reassignable ones | The frozen definition says to recompute "every campaign's" achieved visibility, and the frontend must be able to show visibility for any campaign the user opens, including hub and non-`eval_ok` ones. Rows carry `campaign_reassigned` so analysis can still restrict to the treated set | README frozen definitions, Stage 2 |
| 2026-10-07 | Phase 3 gate: verify every Phase 2 regression number on the full data **before** any model work | The 24 full-data tests have never run — the dataset only exists on Kaggle. Every Phase 3 result would silently inherit any discrepancy in the campaign table, splits or group assignment, and a model built on wrong ground truth is worse than no model | user instruction, stage 3.0 |
| 2026-10-07 | `pandas>=2.2` pinned in requirements.txt | `campaigns.build_campaign_table` passes `include_groups=` to `groupby.apply`, which pandas added in 2.2 and older versions reject with a `TypeError`. Unpinned, a Kaggle image with pandas 2.1 would fail deep in the pipeline with a confusing error | implementation, stage 3.0 |
| 2026-10-08 | Every collection is sorted before any seeded random step. **Bug:** a campaign's accounts were held in a Python `set`, and per-process string-hash randomisation made set iteration order differ between runs, so the seeded search followed a different trajectory each process — same seed, different assignment. **Evidence:** two Kaggle runs of the same pipeline disagreed on the unfragmentable count (3 vs 2); reproduced locally by varying `PYTHONHASHSEED`. **Fix:** accounts are now sorted tuples, and `sorted()` is applied at every point where order reaches the RNG. The algorithm, targets, iteration count and seeds are unchanged — only enumeration order is pinned, so no frozen definition moved. **Why now:** Phase 3 is centralized-only and never touches these assignments, but Phase 4-5 *is* the visibility sweep and the `unfragmentable` label defines the control group; fixing it after results existed would have invalidated them | `tests/test_determinism.py`, stage 3.0 follow-up |
| 2026-10-15 | **Alert-budget metrics added to the evaluation**: campaign recall and median lead time at false-alarm budgets of 10, 50 and 100 per day, taking the lowest tau whose validation alarm rate stays inside the budget, plus the full recall-vs-false-alarms curve saved for plotting. Campaign-F1 on validation stays the primary tau rule | On the full data the random scorer reached 0.27 recall at L = 48 while raising ~47,000 false alarms per day. Recall alone cannot distinguish a detector from one that simply alerts more, and a reader could mistake that 0.27 for signal. A budget makes the comparison operational: what recall can you get for an alarm rate an analyst could actually work through | user decision, 2026-10-15; `tests/test_tau_and_budgets.py` |
| 2026-10-15 | **Tau tie-break made fully deterministic**: among thresholds with equal campaign-F1, prefer higher precision, then fewer false alarms, then the higher tau | Ties are common — a binary-scoring detector ties everywhere — and the previous rule (lowest tau) still left the outcome sensitive to what else tied. The new order expresses a preference rather than an accident: of two equally-scoring thresholds, take the one that cries wolf less, and failing that the cheaper, more conservative one. Tested to be independent of grid order | user decision, 2026-10-15 |
| 2026-10-15 | `features-smoke` training probes are rule-3 filtered and the largest window comes from a full scan; the oracle's misses are diagnosed rather than accepted | The oracle misses 18% (L = 24) and 11% (L = 48) of test campaigns despite perfect information, so the ceiling is well below 1.0 and the reason matters: a campaign unreachable because of temporal sparsity says something different about the method than one lost to a purity failure. `oracle-diagnose` classifies each, and deliberately changes no rule | user decision, 2026-10-15; `tests/test_oracle_diagnose.py` |
| 2026-10-17 | **Two configurations are compared by the paired method, and never by subtracting two median lead times.** Earliness is the per-campaign lead-time difference over the campaigns **both** detect — median, seeded bootstrap CI, and per-side earlier/tied counts, sign convention `b − a` so positive means `b` was earlier — applied equally to `normalized_lead_time` and `frac_observed`. Coverage is reported separately as the campaigns each side detects that the other misses, by id. Applies to the lookback comparison now and to the four conditions in Phase 4-5. The earlier claim that L = 48 loses earliness (74.7h → 72.1h) is **withdrawn as untested** | Those two medians are over different sets of campaigns. L = 48 additionally detects the harder, slower campaigns, which are detected late, so its median falls even if nothing was detected later than under L = 24 — a genuine improvement reads as a regression, and the bootstrap CIs overlapped almost entirely anyway. What changed is the composition of the set, not the earliness | user-reported, 2026-10-17; `tests/test_paired_comparison.py` |
| 2026-10-17 | **The matching rule stays frozen.** The oracle's misses on the full data are 36 sparsity + 2 `late_only` + 0 `purity_failure` at L = 24, and 30 + 1 + 1 at L = 48 | One purity failure in 70 misses. The 50% purity condition is not what the ceiling is made of, so relaxing it would buy almost nothing and would cost the frozen definition every earlier result depends on | user decision, 2026-10-17; `docs/reference/oracle_diagnose.md` |
| 2026-10-17 | **`temporal_sparsity` split into `structurally_disconnected` and `slow`**, precedence `purity_failure` → `late_only` → `structurally_disconnected` → `slow`. The first pools **every** own edge before the deadline with no window at all and still cannot connect 3 accounts; the second can, but never inside one window | The two imply opposite actions — nothing can be done about a disconnected campaign, while a slow one is a lookback question — and pooling them hid which of the two the ceiling was made of. On the sample all 10 disconnected cases are BIPARTITE and fragmentable, and the count does not move with L, which is the definition working | user decision, 2026-10-17; `tests/test_oracle_diagnose.py` |
| 2026-10-17 | **Fourth test subset `oracle_reachable`** (the campaigns the oracle detects at that lookback and split) and **`recall_relative_to_ceiling`** reported for every scorer and model. Phase 5 reports the visibility analysis on both `all` and `oracle_reachable` | The oracle reaches 0.821/0.893 on test, so recall against 1.0 counts campaigns no detector could find. For Phase 5 specifically: the structurally undetectable campaigns are concentrated in the fragmentable group and are undetectable in every condition at every visibility level, so leaving them in the denominator adds the same dead weight to all four conditions and compresses the very differences the experiment measures. `all` is still reported, because that is what an institution would experience | user decision, 2026-10-17; `tests/test_evaluation.py` |
| 2026-10-17 | **Stage 3.3 hyperparameters frozen and identical for every variant, lookback and seed**: 300 trees, depth 6, eta 0.1, subsample 0.8, colsample 0.8, `hist`, `binary:logistic` with `aucpr`, seed 0. The class weight `n_negative / n_positive` is applied **per window** as a per-row weight (positives carry their own window's weight, negatives 1.0) | Tuning per lookback would make the L comparison a comparison of tuning effort rather than of lookback length, and the same applies to the four conditions in Phase 4-5. The values are deliberately unremarkable: this is a baseline, not a contender. Per-window weighting rather than pooled because the windows differ by an order of magnitude in size, and a pooled weight would let a busy window set the balance for a quiet one | implementation, stage 3.3; `tests/test_xgb_baseline.py` |
| 2026-10-17 | `xgboost>=2.1` added to requirements.txt; torch and torch_geometric still wait for 3.4 | Each dependency lands with the stage that uses it, so a baseline session does not pay for the CUDA stack. Local development used xgboost 3.4.1; the Kaggle image ships its own, hence the loose pin | implementation, stage 3.3 |
| 2026-11-09 | **Stage 3.3's 15.9 GB peak does not constrain the GNN**, and stage 3.4 runs in six sub-stages (3.4.0-3.4.5), each stopping for approval. torch and torch_geometric still stay out of requirements.txt until 3.4.2 | The 15.9 GB is XGBoost's pooled training matrix, 9.1M rows x 66 features held at once. A neighbour-sampled GNN processes one window at a time and never materialises that pool, so carrying the figure over would size the design against the wrong quantity. The GNN's memory is measured in 3.4.0 and 3.4.3 instead. Sub-staging keeps a GPU session from being spent discovering what an environment check answers in minutes | user decision, 2026-11-09 |
| 2026-11-09 | **The oracle ceiling is a reference, not a strict upper bound.** Every "no detector can beat these" claim is corrected: the oracle is the best achievable **using only the laundering edges**, and `recall_relative_to_ceiling` can exceed 1 and is never clamped | The oracle keeps exactly the laundering edges; a model keeps whatever scores above tau, which is neither a subset nor a superset of them. Keeping *every* laundering edge is not always best: at L = 48 on stress it merges campaign 295 with 9 other campaigns into a 13-account cluster at purity 0.4615, just under the 0.5 the rule needs, while a model at tau ~ 0.99 keeps a sparser set and matches it. **Measured in all five seeds**, and 295 is the single `purity_failure` in the whole full-data diagnosis | user-reported, 2026-11-09; `tests/test_evaluation.py` |
| 2026-11-09 | **Stage 3.3 selected configuration: the full model at L = 48**, by the frozen protocol (validation recall 0.531 against 0.385). Both lookbacks are carried into 3.4 rather than treating L = 48 as settled | The protocol selects on validation and that is what was done, but the margin did not survive: ~3.8 of 26 campaigns on validation against ~1.4 of 56 on test, for ~3x the false alarms (10.5/day against 3.8). Paired per seed, L = 48 adds 1-3 test campaigns and loses 0-1 at 0.0h earliness. A one-campaign edge bought with triple the alarm load is not a settled answer | implementation, stage 3.3 |
| 2026-11-09 | **The payment-format ablation is settled: format buys coverage, not earliness.** Every later model still reports both variants | The direct paired earliness CI includes zero in **all ten** test cells (2 lookbacks x 5 seeds), so no earliness effect is demonstrated. Coverage is unambiguous: the full model finds 6-14 test campaigns per seed that no-format misses, against 0-1 the other way, and 0.76-0.80 of the ceiling against 0.58-0.60. No-format is also five times noisier across seeds (sd 0.052 against 0.009), which says it is leaning on weaker signal. Since the format-laundering link is a generator artefact, the no-format column is the one expected to transfer | implementation, stage 3.3 |
| 2026-10-19 | **Rule 3 of the paired method, frozen: two configurations are compared DIRECTLY against each other.** An A-versus-B difference is never inferred from `A vs C` and `B vs C`, whatever the shared reference C — the oracle ceiling, the centralized condition, anything | Each of those comparisons is taken over its own shared set of campaigns, so the two numbers are not on a common scale and their difference is not a quantity. Pairing fixes the denominator for one comparison; it does not make two comparisons subtractable. **Evidence:** this produced the withdrawn claim that dropping payment format cost 15h of earliness — 0.0h for the full model against the oracle, -15h for the ablated one, read as a 15h ablation effect. The direct ablation is -3.0h with CI [-12, 0], so nothing is demonstrated. Structurally the same error as subtracting two medians (2026-10-17), one level up, which is why it is now written down rather than assumed | user-reported, 2026-10-19; `tests/test_paired_comparison.py` |
| 2026-10-18 | **`MODEL_TAU_GRID` extended upward with a near-1 tail**: `0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 0.995, 0.999, 0.9995, 0.9999`, the same grid for every model and condition from now on. The edge check stays: a chosen tau of 0.9999 exits 3 and stops | The full-data quick check (L = 24, seed 0) chose **0.99, the top of the grid**, for both variants, with F1 rising **0.128 at tau 0.95 to 0.543 at 0.99** - a jump that large across the final interval means the optimum lies beyond it. Per-window class weights of **495-3,461** push scores so close to 1 that a linear grid cannot resolve the region where the decision happens; the tail halves the remaining distance to 1 at each step, putting the resolution in `1 - tau`. The extra thresholds are nearly free, since almost no edges survive 0.999. If a tau ever reaches 0.9999 the answer is not more nines but the class weighting itself | user decision, 2026-10-18; `docs/reference` quick check, `tests/test_tau_and_budgets.py` |
| 2026-10-17 | **A separate tau grid for model scorers** (extended 2026-10-18, above): `0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99`, used by every model — XGBoost, the GNN, and the federated conditions. The oracle and random scorers keep `DEFAULT_TAU_GRID`. The edge warning stays, and if a model's chosen tau is still at an edge on full data the run reports it and **stops** rather than extending silently. `select_tau` records the seconds each tau cost | The two kinds of scorer are genuinely different: a sanity scorer's scores are 0 or 1, so every threshold keeps the same edges and the low end would only cost clustering time, while a class-weighted model spreads its scores across the unit interval and the old floor of 0.5 truncated its optimum (validation F1 0.821 at tau 0.3 against 0.803 at 0.5 on the sample). One grid for every model means a comparison between models or conditions is never a comparison of how far each was allowed to search. Per-tau timing is recorded because clustering cost scales with the edges kept, so the low thresholds are the expensive ones and that cost should be visible rather than inferred | user decision, 2026-10-17; `tests/test_tau_and_budgets.py` |
| 2026-10-17 | **Payment-format ablation, frozen**: alongside `xgboost_centralized`, a variant `xgboost_centralized_no_format` trained without every `fmt_*` column (including `fmt___other__`), identical in all else. Every later model, the GNN and the federated conditions included, is reported **with and without** payment format | In the IBM synthetic data laundering is strongly linked to format: on the sample `fmt_ACH` alone carries 46% of the model's gain and the format columns ~87%. Format is an allowed input — a property of the transaction, not an identity or a label — but a feature that dominant in synthetic data is a shortcut a model can take instead of learning transactional structure, and a result resting on it would say more about the generator than about campaign discovery. The two variants are built from one matrix (the ablated one is a column slice), so they see byte-identical windows, labels and weights | user decision, 2026-10-17; `tests/test_xgb_baseline.py` |
| 2026-10-17 | **Every model configuration is trained at seeds 0-4**, and results are reported per seed and as mean [min, max] across seeds | A single run cannot distinguish an effect from seed noise. XGBoost's `subsample` and `colsample_bytree` make the fit genuinely stochastic, so the spread is real and worth carrying | user decision, 2026-10-17 |
| 2026-10-17 | A **score cache** is used for the tau sweep and warmed before it | A scorer's output does not depend on tau, so a 16-point grid would otherwise re-featurise every million-edge window sixteen times for sixteen identical answers. It cannot change the curve and the cached and uncached curves are pinned equal in a test. Warming it first keeps the per-tau seconds comparable instead of letting the first tau absorb all the featurisation | implementation, stage 3.3 |
| 2026-10-17 | **False alarms report which of the rule's two conditions failed** — purity < 0.5 vs coverage < 3 campaign accounts — with counts, replacing a single "best overlap" number | The old summary line said "best overlap 0.667 (below the 0.5 the rule requires)", which contradicts itself. Those clusters passed purity and failed coverage. On the sample 21 of 22 fail coverage, so the oracle's false alarms are mostly fragments of real campaigns too small to claim — a different problem from pollution by unrelated traffic, and one the three-account floor creates by design | user-reported, 2026-10-17 |
| 2026-11-13 | **Session B of the 3.4.4 run retrains the XGBoost baseline** (`train` then `evaluate`, 1.44h + 1.59h measured, CPU), because the stage 3.3 boosters no longer exist: that run was an **interactive** session, so its `/kaggle/working` was discarded. Session B therefore runs in **commit mode** | Nothing is lost that cannot be recreated - the models are a deterministic function of the seeds, the code and the data - but it has to be recreated in the same session that evaluates them, because `evaluate` reads the boosters `train` writes. The retrain is also worth having as a **regression check**: the re-evaluated numbers must reproduce the recorded stage 3.3 results (L = 48 full model, test recall 0.679, 0.760 of the ceiling, no edge taus), and a disagreement would matter more than the comparison it was run for | user-reported, 2026-11-13; `backend/scripts/kaggle/run_on_kaggle.md` section 5k |
| 2026-11-10 | **The GNN is not tuned in response to the 3.4.3 quick check.** It matched XGBoost's test recall at ~10x the alert volume and reached a lower validation campaign-F1 (0.418 against 0.543); the configuration stays frozen anyway. Only a **demonstrated bug** - a named defect with evidence - justifies a change | Equal tuning effort is the condition that makes the comparison a comparison of models. Tuning the GNN because its number came out low, and only then, would make the final table a record of how much search each model received, and the asymmetry would be invisible in it. An underwhelming metric is not evidence of a defect | user decision, 2026-11-10 |
| 2026-11-10 | **Alert budgets (10/50/100 a day) added to `evaluate-gnn`**, tau per budget chosen on validation from the same curve the F1 tau comes from | Required by the frozen design, and the only fair head-to-head: the two models' F1-chosen operating points sit an order of magnitude apart in alert volume (33.3 against 3.4 a day), so comparing recall at those points compares a cheap detector with an expensive one. No test information enters the operating point | user decision, 2026-11-10 |
| 2026-11-10 | **Every evaluation now writes per-campaign records (`*_outcomes.csv`), and the new `compare-models` subcommand is the only place a cross-model earliness claim may come from.** Stage 3.3 saved none, so its records are regenerated by re-running `evaluate` - CPU only, 1.59h measured, no retraining | Rule 3 requires A and B be compared directly, which needs both models' per-campaign detection times at a matched seed, lookback and operating point. Those existed only inside a running process, so the GNN-versus-XGBoost comparison could not be assembled from stage 3.3's files at all. Reading two files rather than two live models also means the comparison runs in a cheap CPU session across runs days apart, which is what Phase 4+ needs for the federated conditions | user decision, 2026-11-10; `tests/test_compare_models.py` |
| 2026-11-10 | **Two diagnostics added that select nothing**: edge-level average precision for both models on the same windows (including the four validation-detection-split windows the GNN early-stops on), and the size distribution of false-alarm clusters at each operating point | A campaign-level number is the product of two stages - rank the edges, then cluster and match - and on its own it does not say which stage two models differ in. The edge metric isolates the ranking; a gap present there is a ranking gap, a gap absent there lives in what survives clustering. The cluster sizes answer the second question a matched alert rate leaves open: a hundred three-account components is not the same work as a hundred forty-account ones. Neither chooses a tau, stops a model or appears in a headline, and the GNN's early stopping and the diagnostic call one function so they cannot drift | user decision, 2026-11-10; `tests/test_compare_models.py` |
| 2026-11-10 | **The GNN gets ONE fixed hyperparameter configuration**, frozen before any full-data training and never tuned on validation or test | This is the condition that makes the GNN-versus-XGBoost comparison fair. XGBoost was given one configuration for the same reason, so neither model's number reflects how much search it received. Any later tuning of either would have to be declared, because it would change what the comparison means | user decision, 2026-11-10 |
| 2026-11-10 | **`log1p` on the heavy-tailed node counts (`in_degree`, `out_degree`, `n_counterparties`, `n_currencies`), applied INSIDE THE GNN ONLY**, before standardising, with the GNN's own statistics fitted on training windows. The shared feature spec is unchanged and the stage 3.3 results stand | The root cause of the extreme logits, not a mitigation: the shared spec standardises *raw* counts, and standardising a heavy-tailed column does not bound it. Measured on the sample's largest windows, maximum \|x\| falls from 109.9 to 40.4 (L = 24) and 158.5 to 42.2 (L = 48), and on `out_degree` alone from 156.6 to 15.3. A tree splits identically under any monotone transform, so XGBoost is unaffected even in principle. It reduces but does not *bound* the inputs - `n_counterparties` still reaches 40 - so LayerNorm is kept as well | user decision, 2026-11-10; `tests/test_gnn.py` |
| 2026-11-10 | **Early stopping on validation edge-level average precision**, computed every epoch over the **validation detection split** only. Campaign-F1 is not used for stopping; tau is still chosen once at the end by validation campaign-F1 on the model grid | AUPRC is threshold-free, so it does not need a tau that has not been chosen, and it is the right summary at a 0.1% positive rate. Campaign-F1 per epoch needs cluster extraction at several thresholds and moves in steps of 1/26 over 26 validation campaigns, so it would be both slow and noisy. The detection-split restriction matters: edge-level AUPRC reads every label in a window, and the validation *evaluation horizon* reaches into the test detection split, so stopping on it would select on test-period edges | user decision, 2026-11-10; `tests/test_gnn.py` |
| 2026-11-10 | **DECIDED: full-batch training for both lookbacks**, closing the sampling decision reopened earlier the same day. Inference runs unchunked | Measured, not estimated: the largest L = 48 training window peaks at **10.70 GB reserved** of 15.6 GB and L = 24 at 6.39 GB, both inside the 12 GB rule fixed before the run; the largest evaluation windows need 2.71 and 4.75 GB. Steps take 0.28s and 0.45s. Full-batch removes three parameters the comparison does not need - fanouts, batch size and a sampler's bias - and sees every edge of a window at every step, which is what the frozen matching rule evaluates against. The 2026-10-10 sampling choice rested on a shape-based ~16.6 GB that the measurement halved | user decision, 2026-11-10; `gpu_probe_windows.*` |
| 2026-11-10 | **Measured: full-batch training fits both lookbacks** - the largest L = 48 window peaks at **10.70 GB reserved** on a 15.6 GB T4 against the 12 GB rule fixed before the run, and L = 24 at 6.39 GB. Inference needs no chunking (4.75 GB, 0.18s for the largest evaluation window). The regime choice itself is 3.4.1's to propose on this evidence | The 2026-10-10 estimate was ~16.6 GB, the measurement is 10.70. Real windows came in ~25% heavier than `gpu-check`'s synthetic graphs (5.73 vs 4.6 MB per 1,000 edges), so the synthetic projection of 8.6 GB would have understated it - which is exactly why the probe ran real windows before anything was decided. Host memory peaks at 14.1 GB during the feature-spec fit, not on the GPU | `gpu_probe_windows.*`, 2026-11-10 |
| 2026-11-10 | **The probe exposed an activation explosion that 3.4.1 must resolve**: losses of 10,615 (L = 24) and 356,394 (L = 48) after one step from random init, where class-weighted BCE should start near 1-2. No training happens until a normalisation is proposed and approved | GINEConv aggregates by **sum**, and these windows hold accounts of very high degree; summing thousands of 64-dim messages three layers deep with nothing between them compounds beyond what a linear readout can map to sensible logits. The largest window being 34x worse than the smaller one is the pattern that explanation predicts. The frozen design names GINEConv, 2-3 layers and hidden 64 but says nothing about normalisation, so adding one is a change to approve rather than assume. A model whose activations explode on the busiest windows would still train and still report numbers | `gpu_probe_windows.*`, 2026-11-10 |
| 2026-11-10 | **Every GPU subcommand installs `torch_geometric` itself** when the session lacks it, via one shared `ensure_torch_geometric`. Only `gpu-check` also attempts the optional extensions | A Kaggle session starts clean, and `gpu-probe-windows` failed on a fresh one with "No module named 'torch_geometric'" because only `gpu-check` installed it. The alternative was a documented rule that `gpu-check` must run first, which is a rule that gets forgotten - as it just was. The extensions stay exclusive to `gpu-check` because they are not required and a training command should not spend session minutes on wheels it can run without | user-reported, 2026-11-10 |
| 2026-11-10 | **The stage 3.4 sampling decision is REOPENED**, and `gpu-probe-windows` added to settle it on a measurement. Full-batch will be proposed only if the largest L = 48 training window peaks **below 12 GB reserved** on one T4; whichever regime wins applies to **both** lookbacks | The 2026-10-10 decision rested on a shape-based estimate of ~16.6 GB for the busiest L = 48 window against 16 GB cards. `gpu-check` measured GINEConv 3x64 at **~4.6 MB per 1,000 edges** (251 MB at 50k, 936 MB at 200k, 2,302 MB at 500k), which projects **~5.1 GB** for the largest L = 24 window and **~8.6 GB** for the largest L = 48 one - roughly half the estimate. If that holds on real windows, sampling would add fanouts, a batch size and a sampler's bias to a comparison that does not need them. It is only a projection, though: a random graph's account-degree distribution is not a real window's, and linearity holds until it does not. Hence the probe before the proposal | user decision, 2026-11-10; `gpu_probe_windows.*` |
| 2026-11-10 | **Correction: a Kaggle GPU notebook has 33.7 GB of system RAM**, so stage 3.3's 15.9 GB peak would fit there. Every "too large for a GPU notebook" claim is corrected | The claim confused the GPU's **device** memory (15.6 GB per T4) with the notebook's **host** RAM, which is a different quantity in a different place. Stage 3.3 still belongs on CPU, for the reason that always applied: its bottleneck is pandas and scipy, which a GPU does not touch, and stage 3.4 needs the weekly GPU quota. The 15.9 GB also does not constrain the GNN, which never materialises a pooled matrix | user-reported, 2026-11-10 |
| 2026-10-10 | **Stage 3.4 training regime frozen: both candidate lookbacks train with neighbour sampling** (LinkNeighborLoader-style mini-batches of target edges with sampled multi-hop neighbourhoods). Inference scores full windows, chunked if needed. Fanouts, batch size and negative/positive handling are chosen in stage 3.4 and reported before training | If L = 24 trained full-batch and L = 48 trained with sampling, the L comparison would confound lookback length with training method, and the chosen L could not be attributed to the lookback. Using one regime for both keeps that comparison clean. It also sidesteps the capacity question: the busiest L = 48 window is estimated at ~16.6 GB full-batch against 16 GB GPUs | user decision, 2026-10-10. **The capacity half of this was reopened on 2026-11-10**: measured scaling is ~4.6 MB/1k edges, about half the estimate, so full-batch may fit. The *one regime for both lookbacks* half stands either way |
| 2026-10-10 | `features-smoke` samples only rule-3-valid training detection times, and a cheap full scan of **every** usable detection time supplies the largest-window figures | The first full-data run reported Sept 2 12:00 at L = 48 as the largest candidate window (1.5M edges), but that time violates rule 3: its lookback starts before `DATA_START`, so the window was silently clamped — which is also why its L = 48 and L = 72 rows were identical. Sampling five detection times cannot find the true maximum anyway, so the scan replaces guesswork with a full enumeration (counts only, no features) | user-reported, 2026-10-10 |
| 2026-10-10 | "Mostly involved in unassigned-laundering edges", for the ambiguous rule, is read as **at least 50% of the cluster's accounts** touching a laundering edge that belongs to no campaign | The design says "mostly" without a number; 0.5 mirrors the matching rule's own threshold, so the two use one consistent notion of majority. Exposed as `constants.AMBIGUOUS_MIN_FRACTION` rather than buried in the code | interpretation, stage 3.2 |
| 2026-10-10 | Stress evaluation horizon frozen at `(2022-09-08 00:00, CUTOFF]`, capped per campaign by its deadline, with other-split hits applying as in rule 1 | Stress campaigns start Sept 8-10, so the horizon opens where the validation horizon closes: the two abut without overlapping, and stress sits strictly inside the test horizon. Previously left unspecified and raising rather than guessed | user decision, 2026-10-10 |
| 2026-10-10 | Lookback candidates reduced to **L ∈ {24, 48}**; L = 72 dropped | Three independent reasons: (1) rule 3 leaves only 5 full-history training detection times at L = 72 versus 13 at L = 24, and those 5 windows overlap each other heavily, so they carry far less independent signal than the count suggests; (2) estimated full-batch GINE memory is ~18.6 GB against Kaggle's 16 GB GPUs, so it could not be trained the same way as the other candidates; (3) a 3-day lookback is large relative to a 10-day dataset, making the window a substantial fraction of the whole study period. L = 72 is still measured once by `features-smoke` and labelled `[EXCLUDED]`, so the evidence stays on the record instead of only in prose | user decision, 2026-10-10 |
| 2026-10-10 | Three evaluation rules frozen: other-split hits counted separately, the validation detection horizon extended to Sept 8, and training restricted to detection times with a full lookback | (1) A cluster that finds a real campaign from another split is neither a success for the split being scored nor a false alarm; counting it either way would misstate precision. (2) Validation campaigns start on Sept 5 but need until Sept 8 to complete, so a horizon ending Sept 6 would score them before they had happened; only validation-campaign labels inform tau, so the overlap with the test horizon leaks nothing. (3) A silently short window would train the model on a distribution it never meets at evaluation time | user decision, 2026-10-10; `tests/test_evaluation_rules.py` |
| 2026-10-10 | Stage 3.1 feature deviations and interpretations accepted as documented: `__other__` one-hot columns; `log1p` rather than `log`; in-amount from *Amount Received* and out-amount from *Amount Paid*; counterparties and currencies pooled across both directions; scaling applied to continuous columns only; float32 storage with float64 arithmetic; numpy instead of scikit-learn for the scaler | Each is either forced (log(0) is undefined; unseen categories must go somewhere) or an interpretation of wording the design left open, and each is cheaper to keep documented than to re-litigate. scikit-learn still arrives with stage 3.3, where it is actually needed | user approval of the Stage 3.1 review, 2026-10-10 |
| 2026-10-09 | "Unfragmentable campaigns" pinned at **2**, and the five visibility SHA-256 digests recorded as reference values | Determinism confirmed on Kaggle across 2 independent sessions and 3 separate pipeline processes at commit `55b645e` (Python 3.13.15, pandas 2.3.3): all produced byte-identical visibility files and the same count. That is what makes the number trustworthy — before the fix, runs disagreed (3 vs 2), so the value could not be pinned from a single run. The notebook's exploratory 2 is consistent but was computed without conflict resolution, so it was never sufficient evidence on its own | `docs/reference/visibility_hashes_session1.json`, Verified numbers |
| 2026-10-07 | torch, torch_geometric, xgboost and scikit-learn are **not** added to requirements.txt yet | They are only needed from stages 3.3-3.4. Installing ~2GB of unused ML dependencies now would slow every Kaggle session and risk disturbing the pre-installed CUDA stack during a run whose only job is verifying Phase 2. Each lands with the stage that uses it | implementation, stage 3.0 |

## Verified numbers

These are also used as the full-data regression test suite
(`@pytest.mark.fulldata`, skipped when the full dataset is absent).

| Metric | Value | Notebook cell |
|---|---|---|
| Total transaction rows | 5,078,345 | `b42159f4` |
| Rows on/after CUTOFF (2022-09-11) | 1,108 | `280d9179` |
| Campaigns (pattern-file attempts) | 370 | `cd70c51d` |
| Pattern-file transactions | 3,209 (all matched, 0 unmatched) | `cd70c51d` |
| Laundering rows (`Is Laundering == 1`) | 5,177 | `b42159f4`, `cd70c51d` |
| `eval_ok` campaigns (total) | 258 | `280d9179` |
| `eval_ok` by split | train 100, val 26, test 56, stress 76 | `b7e46dec` |
| `eval_ok` fragmentable campaigns | 152 (test: 37) | `b7e46dec` |
| Fragmentable test campaigns with `shares_train_account` | 7 of 37 | `cb0caa40` |
| `base_type` counts | CYCLE 54, GATHER-SCATTER 51, BIPARTITE 49, FAN-OUT 48, SCATTER-GATHER 44, STACK 43, RANDOM 41, FAN-IN 40 | `11875435` |
| Unfragmentable campaigns | 2 | Kaggle, commit `55b645e`, 2 sessions × 3 processes, 2026-10-09 |

The first 23 were reproduced on the full dataset on 2026-10-08
(`docs/reference/verify_report.md`). The unfragmentable count was pinned
separately on 2026-10-09, after the determinism fix, once two independent
sessions agreed — before the fix it varied between runs.

### Stage 4.2: the FedAvg analogue for a tree ensemble — implemented 2026-11-15

**The design question 4.1 deferred, answered: FedAvg for a gradient-boosted
tree ensemble is SCORE AVERAGING.** Each institution keeps its data; the eight
boosters trained in 4.1 for the same `(target, seed)` are shared; each
institution scores **its own view** with all eight and averages per edge with
equal weights. Nothing is retrained. The FedAvg invariant holds exactly:
*models move, data does not.*

**Why parameters cannot be averaged.** FedAvg averages model parameters, which
needs a fixed vector space in which a coordinate-wise mean means something. A
booster does not have one:

* a tree's content is **discrete structure** — which feature a node splits on,
  at which threshold. There is no coordinate system in which "the mean of two
  split features" exists;
* the trees are fitted **sequentially on residuals**, so tree `j` only means
  anything given trees `1..j-1`. Tree 5 of institution A and tree 5 of
  institution B correct different errors of different predecessors, so pairing
  them by index pairs unrelated things;
* two institutions trained on different views split differently at the root,
  so even the leaf values are indexed by paths that do not exist in the other
  tree.

Averaging leaf values across structurally different trees is not a smoothed
model; it is arithmetic on incommensurable numbers.

**Why score averaging is the standard substitution.** Where parameters cannot
be averaged, federated learning combines at the **output**: each client's
model is applied and the predictions pooled. For tree ensembles this is the
usual analogue, and it keeps the three properties that make FedAvg a
meaningful baseline here — no raw data leaves an institution, every
institution contributes equally, and the combination has nothing fitted in it.
The other option in the literature, jointly **growing** trees across parties
(federated XGBoost), exchanges gradients or histograms at every split: a
different condition with a different privacy cost, not an analogue of FedAvg.

**Equal weights, and no weighted variant (D2).** The mean is unweighted
because unweighted is **untuned**. Any weighting — by rows, by positives, by
validation score — is a fitted quantity, and fitting it would hand this arm an
advantage the isolated floor never had, breaking the equal-effort constraint
the phase rests on.

**What is identical to 4.1, deliberately.** The visibility mask, the
per-institution oracle ceiling, tau selection on validation, the seven
operating points, the grid-edge policy, both pooled means and the union all
come from `federation/isolated.py` unchanged — `fedavg.py` supplies a scorer
and nothing else. In particular **the ceilings are identical**, because
averaging scores cannot change what an institution can see. That is what makes
4.2 − 4.1 a clean measurement of *scoring*, paired per
`(target, seed, institution)` against the same denominator.

*Two implementation notes, both tested rather than asserted.* The raw
featurisation is **shared** across the K boosters scoring one view, because
the raw features depend on a spec only through its three one-hot vocabularies
— that is what makes 4.2 affordable instead of 8× the cost, and
`test_the_fast_and_naive_averaged_scorers_agree_exactly` pins it to bit
equality against the obvious implementation. An institution with **no
booster** is left out of the mean rather than entered at score 0, which would
claim it predicted "not laundering" and drag every averaged score down by
`1/K` per missing model.

#### Stage 4.2's full-data run — proposed 2026-11-28, RUN 2026-12-04

Nothing here is implemented or started. The code has existed since
2026-11-15; what was missing was a written answer to eight questions about
what it measures, and a pre-registration of what its result would mean. Every
quantity below is either already frozen in code or derived from the committed
stage 4.1 report.

##### 1. Exactly what is averaged, and where clustering sits

The averaged quantity is the **per-edge score**: the booster's laundering
probability for each edge in one causal detection window. The average is over
the **K = 8 boosters** trained in stage 4.1 for the same `(target, seed)`,
with equal weights, and it happens **at scoring time, inside one
institution's masked view, strictly before clustering**. The order per
institution per detection time `t` is:

1. apply institution `i`'s visibility mask — `isolated.masked_scorer`, the
   same code 4.1 uses, so the scatter back into global row order cannot
   misalign differently;
2. featurise the visible window **once**, shared across all eight boosters,
   because the raw features depend on a spec only through its three one-hot
   vocabularies (this is what makes 4.2 cost ~1.1× 4.1 rather than 8×, and
   `test_the_fast_and_naive_averaged_scorers_agree_exactly` pins it to bit
   equality against the naive implementation);
3. eight `predict_window` passes → an 8 × n_edges matrix → **mean along
   axis 0**;
4. threshold the averaged score at institution `i`'s own tau;
5. extract connected components from the surviving edges;
6. match components to campaigns by the frozen rule, ≥3 accounts at ≥50%
   purity.

So **clustering is after the averaging, on the averaged score, inside the
institution's own view**. There is no cross-institution clustering anywhere in
4.2, and no averaging of anything downstream of a threshold.

##### 1a. CONFIRMED: the implementation is that order, with one conditional

Checked against the code rather than assumed, because the 1.03-1.12 runtime
ratio is only meaningful if the thing timed is the thing described.

**Step for step, §1's order is what runs.** `fedavg.averaged_scorer` wraps
`isolated.masked_scorer`, which computes the positional visibility mask over
the global window rows, slices `visible = window_transactions[mask]`, and
hands **only those rows** to the inner scorer — so the mask is applied
first, before any model sees anything. The inner scorer calls
`xgb_baseline.predict_window_multi(boosters, visible, t)`, which featurises
the visible window through `features.build_window_features_multi` and returns
an `(8, n_visible)` matrix, then takes `.mean(axis=0)` — the per-edge mean
over the eight boosters. `masked_scorer` scatters that back into a
zero-filled array in the global window's own row order. Thresholding,
component extraction and campaign matching all happen **downstream**, in the
same evaluation code 4.1 uses, after the scorer has returned. Nothing is
averaged after a threshold and nothing is clustered before the average.

**The one conditional, and it is a runtime conditional rather than a
numerical one.** `build_window_features_multi` shares the raw featurisation
across the eight boosters **only when `features.vocabularies_agree(specs)`**
— when all eight specs carry identical payment-currency, receiving-currency
and payment-format vocabularies. When they do not, it falls back to
featurising once per spec. The fallback returns **bit-identical** matrices, so
no number changes either way; what changes is the cost, from roughly one
featurisation per window to eight.

**That matters because each institution's spec is fitted on its own view.**
`fit_feature_spec` builds each vocabulary as the sorted unique values present
in that institution's training windows, so agreement across the eight is an
**empirical property of the data**, not a design guarantee.

**Measured on the 1% sample, at all four targets, seed 0: the eight views
agree.** Every view carries all 15 payment currencies, all 15 receiving
currencies and all 7 payment formats, so `vocabularies_agree` is true and the
fast path is the one the 1.03-1.12 ratio was measured on. On the full data
each view holds ~37x more rows, so agreement is *more* likely, not less — a
vocabulary is missed by a view only when a value never appears in it, and
thickening the view can only add values. **But it is not proven for the full
data**, because the 96 full-data specs live with the boosters on Kaggle.

**The fallback's cost is MEASURED, not estimated at "~8x".** One 1% sample
cell was run three ways on the same boosters — isolated, fedavg on the fast
path, and fedavg with `vocabularies_agree` forced to `False` so the fallback
runs end to end — on two different cells:

| cell | isolated | fedavg, fast | fedavg, FALLBACK | fallback / isolated | fallback / fast |
|---|---:|---:|---:|---:|---:|
| `t100_s0` | 86.9s | 90.9s | 142.7s | **1.64** | 1.57 |
| `t050_s0` | 94.0s | 96.2s | 140.4s | **1.49** | 1.46 |

Featurisation is **8.0-8.4%** of a fast fedavg cell and **36.5%** of a
fallback one, and the featurisation work itself rises **6.65x** rather than 8x
— the per-spec standardisation is already repeated on the fast path, so only
the raw half multiplies. The summary rows of the two paths were checked
**bit-identical**, as the design claims. So the fallback is **1.49-1.64x** a
cell, not 8x.

> **RETIRED 2026-11-30: the derivation below applies these sample ratios to
> full-data cells, and D1 measured the sample's ratios wrong by 1.32x.** The
> fast path alone came to **1.302-1.528x** isolated on the full data — inside
> the 1.49-1.64x range measured here for the *fallback* — so neither ratio
> transfers and neither does the gap between them. The fallback's full-data
> cost is **unquantified**; what the 1.49-1.64x measurement still establishes
> is the thing it was taken for, that the fallback is **not ~8x** and so is
> not a reason to split the session into three cells. See
> §[6](#6-scope-runtime-and-where-the-sessions-cut).

**That made the full-data fallback 61-75 min a cell and 6.1-7.5 h for six**,
against 42-51 min and 4.2-5.1 h on the fast path — see §6. It would **not**
push six cells past the 12 h limit; it would cut the margin from ~7 h to
~4.5 h.

**It is still a HARD STOP in D1's pre-flight, not a print.** The quantitative
premise for stopping is weaker than it looked — the session would finish —
but three reasons stand: a 50-64% error in the published estimate is worth
knowing in minute one rather than hour five; vocabulary disagreement means
some institution's view never sees a currency or payment format, which is a
fact about the condition worth understanding before spending five hours on
it; and a run that silently takes a different code path from the one the
estimate describes is the kind of difference that gets written up as if it
had not happened. `D1d2` asserts
`features.vocabularies_agree([m.spec for m in models.values()])` per cell and
fails with the measured numbers in the message, so the re-plan decision is
informed rather than guessed. `vocabularies_agree` is already public API with
a test pinning the two paths to bit equality, so this costs no code.

**And because the second ground makes a firing a FINDING, the stop reports
what disagreed.** A message that said only *"they disagree"* would cost
another session to learn the thing that had just been discovered. So for each
cell that fails, `D1d2` prints per vocabulary: how many values the panel holds
between them, how many are in **every** view, the **contested** values, and
then per institution the ones it is **missing** and the ones it is the **sole
holder** of. The 1% sample holds **15 payment currencies, 15 receiving
currencies and 7 payment formats in every view at every target**, so a
disagreement on the full data is a property the sample could not show —
fragmentation appearing in the features, with a named institution and a named
currency or format. That belongs in the record before anything is re-run.
Exercised against fabricated specs three ways: all eight agreeing passes; one
institution missing one payment currency stops and names institution and
value; and a case with one missing currency, two missing formats and one sole
holder names all three, per institution, with the vocabularies that agree
marked as agreeing.

**No code has to change before 4.2 runs, and the "no code changed" status
survives.** Since the ratio was measured on 2026-11-16, `git log` shows **no
commit touching** `fedavg.py`, `xgb_baseline.py` or `features.py`, and exactly
one touching `isolated.py` — `531c9d1`, which added `high_edge_reason` and
widened `degenerate_summary`'s denominator. Both are **reporting** changes
downstream of scoring; neither touches `masked_scorer`, the scorer path or the
featurisation, so the per-edge compute path is unchanged from the one that was
timed. What `531c9d1` does change is that 4.2's cells will carry the
three-reason exclusion split and the panel denominator, which is the intended
behaviour and costs nothing measurable.

##### 2. What an institution contributes for an edge it cannot see

**All eight boosters score every edge in institution `i`'s view, including
boosters belonging to institutions that cannot see that edge.** Nothing
abstains. That is the condition: *models move, data does not* — the booster
travels to `i`'s view and predicts there, which is precisely what FedAvg's
weight-averaged model would have done had weight averaging been possible.

`participating()` removes an institution only when it has **no booster at
all**, and on the full data that never fires: all 96 trained. It exists
because the 1% sample can starve an institution, and entering a 0 for it
would claim that institution predicted "not laundering" with confidence and
drag every averaged score toward the floor by `1/K` per missing model,
changing the scores of the institutions that did train.

**Why this is not quietly the centralized condition.** The mask is applied
**first**. Institution `i` scores only its own visible edges, clusters only
inside its own view, and is measured against **its own** oracle ceiling. The
union is still a deduplicated union of K per-institution alert streams, which
no bank can compute. Stage 4.4 — centralized — scores and clusters the whole
graph with one model trained on everything, against the global ceiling. 4.2
changes the scoring function and nothing else; the ceilings are identical to
4.1's by construction, and `compare.paired` **raises** if they ever differ.

**Why it is not quietly stage 4.1 either.** The set of scorable edges *is*
identical to 4.1's — that is the point of pairing — but the score **value** is
a mean of eight predictions rather than institution `i`'s own one. An edge is
scored as 4.1 scores it only if the other seven boosters' predictions happen
to average to `i`'s, which is numerical coincidence rather than design. The
combination of identical ceilings, identical row sets and different scores is
exactly what makes **4.2 − 4.1 a measurement of scoring alone**.

##### 3. What is frozen, what is selected per institution, and the thresholds

**Frozen before the first fit** (none of it is touched by 4.2): the visibility
assignment and its three seeds; K = 8; L = 48; the 22-point tau grid and its
top; the seven operating points with **`f1` and `total_10` primary**; equal
averaging weights, with no weighted variant (D2, and see §3a); the
degeneracy epsilon 0.01; the matching rule; the 6-hour detection
grid and the campaign deadlines; and **the boosters themselves**, since 4.2
retrains nothing and reuses session A's 96.

**Selected per institution**, on its own validation view, by exactly 4.1's
rule: the tau at each of the seven operating points.

**Thresholds: K local taus, not one global tau on the averaged score.** Three
reasons, in order of force:

* **there is no global score to threshold.** Each institution computes a
  *different* averaged score vector over a *different* row set — its own
  masked view. A single tau would be applied to K different score
  distributions over K different supports, which is not one operating point
  but eight unlabelled ones;
* **the budget is defined per institution.** `total_B` gives each institution
  `B / K` alerts a day so the summed volume meets `B`; `per_inst_B` gives each
  the full `B`. A global tau cannot be made to meet a per-institution budget,
  so the budget points — six of the seven, including the primary `total_10` —
  would have no definition;
* **a global tau would be a fitted cross-institution quantity.** Selecting it
  needs someone who sees all K validation score distributions at once. That is
  both a coordination the condition does not grant and a fit the isolated
  floor never had, which D2's equal-effort constraint forbids.

The consequence that matters for the comparison: **alert-budget accounting is
identical to 4.1's**, point for point, so a paired 4.2 − 4.1 difference at
`total_10` is a difference in detection at a matched alert volume rather than
a difference in how many alerts each arm raised.

##### 3a. Equal weights, and why not weighted by positives or rows

This is the first thing a reader will ask, because **institution 0 holds 44%
more training positives than the cross-institution mean** — the most in 12 of
12 cells — on only 2% more rows. An average that treats its booster as
interchangeable with the thinnest institution's looks like it is discarding
information, and a weighting by `n_positive` or `n_rows` looks like the
obvious fix.

**Two reasons it is not taken, and the second is the binding one.**

* **Unweighted is untuned.** Any weighting is a quantity someone chooses, and
  choosing it on validation performance would fit this arm against the
  measurement it is about to be judged on. The isolated floor was never given
  that, so a weighted 4.2 would beat 4.1 partly because it had an extra fit,
  and the paired difference would stop being a measurement of score averaging.
* **Any weighting requires the institutions to disclose training statistics,
  and D2's coordination does not include that.** Weighting by positives means
  every institution publishes its laundering-positive count; by rows, its
  volume. Both are exactly the figures a bank treats as confidential, and both
  are *derived from the labels* in the first case. The condition's invariant is
  that **models move and data does not** — a booster is the only thing that
  crosses an institution boundary. A weight vector computed from eight
  institutions' label counts is a second channel, and a condition that needs
  it is not the FedAvg analogue but a different and more permissive one.

`train_isolated.csv` does carry those counts, which is why the 44% figure can
be quoted at all — but that is **the researcher's view of a simulation**, not
something any institution in the condition is modelled as knowing. Quoting it
to motivate a weighting would be using information the condition does not
grant to the thing being measured.

**What is reported instead**, so the asymmetry is visible rather than
averaged away: the hub's own paired difference appears in the per-institution
spread like every other institution's, and because it sits on **both** sides
of a paired difference its level cancels while its *change* does not. If
averaging helps the thin institutions and hurts the hub, the sign count across
the eight will say so directly, and that is a more informative result than any
single weighted mean.

##### 4. The comparison, stated before the numbers exist

**Paired per-institution differences on the fixed panel of eight**, per
`(target, seed, institution, operating_point, eval_split, test_subset)`, and
per `(target, seed, operating_point, eval_split, test_subset)` for the union.
`compare.paired` raises and names the difference if the two sides do not cover
exactly the same cells, because a comparison over nearly-identical cells is
the failure mode that looks like a result. When either arm is undefined at a
cell, **both** sides are dropped and the count is reported — keeping the
defined side would compare eight institutions against seven.

Every difference is summarised by its **mean over institutions together with
its median, its range, and the number of institutions in which it has each
sign** — never by a t-statistic across the eight, which are not exchangeable.
The level of the isolated mean is not interpretable on its own; the hub sits
on both sides of a paired difference and cancels, which is why the difference
is the reportable quantity and the level is not.

Every difference also carries the flag the code calls
**`below_seed_noise_floor`**, true when its absolute value is under **0.0357
campaign recall** or 0.04 relative. §4a says exactly what that number is.

> **CORRECTED 2026-11-30, before any 4.2 number existed — the two constants
> above are the floor on the headline slice and nowhere else, and the flag is
> now computed per row.** The pre-registered quantity is *two campaigns*;
> `0.0357` is what two campaigns comes to where `n_campaigns = 56`, which is
> `test`/`all` alone. Across the twelve (split, subset) slices the denominator
> runs from **2** to 76, so the same constant was worth 0.07 to 2.71
> campaigns and sat under **one** campaign in 4,648 of the 8,040 defined
> rows; the 0.04 relative constant was sub-resolution on the headline slice
> too. The flag is now `2 / n_campaigns` and
> `2 / (n_campaigns x oracle_recall)`, which returns exactly these two
> numbers on `test`/`all` and two campaigns everywhere else. The column is
> `below_resolution_floor`, not `below_seed_noise_floor`, and it is **null
> where the floor is the whole slice** — `stress`/`fully_observed` holds two
> campaigns, so there the flag would be true whatever any arm did, and those
> rows are marked undecidable instead of counted as no effect. The wording
> above is left as written. See §[4b](#4b-compare-conditions-fixed-in-writing-before-any-number-exists).

**The headline I will report, fixed now:** the mean paired Δ campaign recall
at **`total_10`, test, subset `all`, per visibility target**, each with its
median, range and sign count, and each flagged against the resolution floor
of §4a.

> **DEVIATED FROM, 2026-11-30, while D1 was running and before any 4.2
> number existed.** The headline table is **relative** recall, not campaign
> recall. The pre-registered wording above is left as written; the deviation,
> the reason it was taken on the merits rather than conceded to the code, and
> its ceiling-weighting consequence are in §[4b](#4b-compare-conditions-fixed-in-writing-before-any-number-exists). Raw campaign recall
> is reported immediately beside the relative column at the same points, so
> nothing pre-registered here is lost — only demoted from headline to
> adjacent.
The same at `f1`, **with the realised false-alarm rate of both arms printed
beside it**. The union difference is reported separately and is never averaged
with the per-institution one.

**Two things the 4.1 report lets me predict rather than discover.** The two
exclusions will **recur identically** — `t100_s0` institution 0 and `t100_s2`
institution 2 — because reason (D) `VAL_UNREACHABLE` depends on the
institution's validation *oracle*, which no scorer can change. So the F1
panel matches between arms and pairing at the F1 point is over the same seven
institutions. The **degeneracy flags may differ**, because a nearly flat
validation F1 curve can become non-flat under averaging; that is informative
about the mechanism, not a defect, and both arms' counts are reported side by
side.

##### 4a. What the 0.0357 floor is, and what it is not

**It is 2/56 — two campaigns — twice the metric's resolution.** Campaign
recall on the test split is `k / 56`, so it can only take 57 values and the
smallest non-zero difference expressible is **1/56 = 0.0179**. The floor is
two of those: `2/56 = 0.0357142857…`. A difference below it is a difference of
less than two campaigns, and one campaign is the unit this metric counts in.
That is the primary reading and it needs no estimation at all.

**It coincides exactly with the Phase 3 five-model-seed spread, and the
coincidence is not an accident.** Over five model seeds the centralized arm
detected **37, 39, 37, 39, 38 of 56** campaigns — 0.661, 0.696, 0.661, 0.696,
0.679 — a spread of **2 campaigns**. Because recall is quantised in 1/56, any
observed spread is a whole number of campaigns, so a seed spread of 2 and a
resolution step of 2 are the same number written twice. Both readings are
recorded; neither is doing work the other is not.

**But the code's name for it was wrong for Phase 4, and the number must not
be leaned on as a noise estimate here.** That spread was measured over
**model** seeds, at the **centralized** arm, on **Phase 3's** setup. Phase 4
trains every booster at model seed 0 and varies the *visibility assignment*
instead, so the quantity the Phase 3 spread estimates is held fixed and
invisible in this phase. Calling the constant `SEED_NOISE_FLOOR`, and the
column `below_seed_noise_floor`, therefore named a provenance that does not
transfer. **Renamed 2026-11-30**, as logged here on 2026-11-28: the constant
is now `compare.FLOOR_CAMPAIGNS`, the integer **2**, and the columns are
`resolution_floor` and `below_resolution_floor`.

> **Also corrected 2026-11-30: `2/56` is this floor on the `test` / subset
> `all` slice and is not the floor anywhere else.** Two campaigns is the
> quantity; `n_campaigns` runs from 2 to 76 across the twelve (`eval_split`,
> `test_subset`) slices, so `compare.resolution_floor()` renders two campaigns
> from each row's own denominator — returning exactly `2/56` here, where this
> section computed it, and `2 / n_campaigns` elsewhere. Everything below about
> *what the quantity is* stands unchanged; what moved is only that the same
> two campaigns is a different recall in a slice with a different number of
> campaigns in it. See §[4b](#4b-compare-conditions-fixed-in-writing-before-any-number-exists).

**The corroboration that does come from Phase 4's own seeds**, recorded
separately because it is a different measurement: 4.1's across-seed spread of
the pooled `total_10` mean — test, subset `all`, campaign recall, max − min
over the three assignment seeds — is

| target | across-seed spread | in campaigns |
|---:|---:|---:|
| 1.00 | 0.0134 | 0.75 |
| 0.75 | 0.0223 | 1.25 |
| 0.50 | **0.0357** | **2.00** |
| 0.25 | 0.0223 | 1.25 |

so the resolution floor sits **at the top of the observed spread**, equalling
the largest of the four and exceeding the other three. A difference that
clears it clears every across-seed spread 4.1 actually measured.

**And for a paired difference the floor is conservative, deliberately.** Those
spreads are *across* seeds, so they contain the variance of the visibility
assignment itself — a different seed is a different assignment of banks to
institutions and a different set of visible edges. A paired 4.2 − 4.1
difference is taken **within** a seed: both arms share the assignment, the
same eight views, the same per-institution ceilings and the same boosters. The
assignment variance therefore **cancels from the difference** while remaining
in the spreads above. Judging a within-seed difference against an across-seed
spread sets the bar above where the noise of the paired quantity actually
sits, which is the direction to err in: it can only cause a real effect to be
called inconclusive, never the reverse.

##### 4b. `compare-conditions`, fixed in writing before any number exists

Written 2026-11-30, while D1 was still running and before any 4.2 figure
existed, so the presentation cannot be chosen once the direction of the
difference is known. All of it is read off the implementation rather than
proposed for it.

**It emits four files, in this order:** `phase4_compare.csv` (every
summarised difference row), `phase4_compare_headline.csv` (the primary-point
view), `phase4_compare.json` (checks, provenance, skipped contrasts) and
`phase4_compare.md` (the report).

**Row order in `phase4_compare.csv` is fixed by the code, not chosen:**
contrast in `CONTRASTS` order — `fedavg - isolated` is **first** — then unit
(`per_institution`, then `union`), then metric in `METRICS` order
(`campaign_recall`, then `recall_relative_to_ceiling`), then the group
`(visibility_target, seed, operating_point, eval_split, test_subset)`
ascending.

**With only 4.1 and 4.2 present, exactly one contrast is computed.** The
other four in `CONTRASTS` are listed under `skipped` with the reason *"one arm
not present"* — listed, not silently absent, which is what lets stage 4.3 be
dropped later without invalidating anything.

**A cell absent on one side is a stop, not a drop.** `compare.paired` raises
`NonIdenticalCells` and the command exits **4**: an absent cell means a run
did not cover it, which is a different problem from a cell the policy
excluded, and the useful next action is to find the run that did not finish.
Duplicate cell keys raise there too, because a merge on a duplicated key is a
cross product and would inflate every `n_pairs` downstream.

**A cell present but undefined removes the pair, not just its own side.**
`usable()` drops rows whose `defined` is false — the grid-edge policy, or no
affordable budget — and the merge is inner, so both sides go together.
Keeping the defined side would compare eight institutions against seven.
Because both arms exclude the **same** institutions — reason (D) is
oracle-driven and no scorer can touch it — the drops are symmetric, so
`pairs_dropped_undefined_on_one_side` should be **0** and the exclusions
appear instead as `n_pairs = 7` rather than 8 in the affected `f1` groups.

**The counts are derivable now, and D2 pre-registers them:**

| quantity | per-institution | union |
|---|---:|---:|
| `cells_in_grid` | 12 x 8 x 7 x 12 = **8,064** | 12 x 7 x 12 = **1,008** |
| `pairs_compared` | 8,064 − 2 x 12 = **8,040** | **1,008** |
| `pairs_dropped_undefined_on_one_side` | **0** | **0** |

**Each difference is summarised by** `n_pairs`, mean, median, min, max,
`n_positive` / `n_zero` / `n_negative`, the degenerate-curve count on each
side, both arms' means, and `floor_campaigns` / `resolution_floor` /
`max_expressible_difference` / `floor_decidable` /
`floor_undecidable_reason` / `below_resolution_floor`. The **sign counts are
out of that row's own `n_pairs`** — every cell in the group, undecidable
groups included, because a direction is expressible where a size is not.
**No standard error and
no t-statistic across institutions** — they are not exchangeable. The
degenerate counts travel with the difference rather than being summarised
away, because a difference whose cells were chosen out of flat F1 curves on
one side and real maxima on the other is not the same comparison as one where
both were real.

**THE HEADLINE TABLE is `phase4_compare_headline.csv`**, which
`compare.headline()` defines as: `operating_point` in the primary pair
(`f1`, `total_10`), `eval_split` `test`, `test_subset` `all`, metric
**`recall_relative_to_ceiling`**, sorted by contrast, unit,
`visibility_target` **descending**, seed ascending.

**A DEVIATION from the proposal, decided on the merits — not a correction
the code made for us.** §4 above pre-registered the headline as *mean paired
Δ campaign recall*; `compare.headline()` emits `recall_relative_to_ceiling`.
The deviation is to **keep relative** and amend the proposal.

*"The implementation wins" is not a reason, and was the wrong framing to
record.* If the code's behaviour settles what the proposal said, the
proposal constrains nothing and the pre-registration is decoration. The
reason to keep relative is that each arm is measured against **its own**
oracle ceiling, which is the quantity this phase argues about — and the
ceilings differ across institutions **by construction** of the visibility
targets, so a raw recall difference is not comparable between institutions
in the way a relative one is. **The defence of the deviation is its date:
2026-11-30, while D1 was still running, so no 4.2 figure existed and the
direction of the difference was unknown.** It is logged as a deviation, with
that date, in the decision log.

**The consequence is not cosmetic, and it is why raw sits beside it.** Both
arms share every ceiling exactly, so Δ relative = Δ raw / ceiling_i, and a
**mean over institutions of Δ relative is a ceiling-weighted mean of Δ raw**,
with weights proportional to 1/ceiling_i. It up-weights the institutions with
the lowest ceilings — the starved ones.

**The spread that bounds it is the within-group one**, because the mean the
weighting acts on is taken over the eight institutions of **one** group
`(target, seed, operating_point, eval_split, test_subset)` — not over a
target's rows pooled across seeds, which would mix three assignments that
each have their own ceilings. Measured over the committed 4.1 rows at the
primary points (test, subset `all`, 190 defined rows):

| target | mean ceiling | within-group ceiling spread (max/min) | oracle-reachable campaigns (median) |
|---|---:|---:|---:|
| 1.00 | 0.1910 | 2.14–**2.67x** | 10 |
| 0.75 | 0.3609 | 1.63–2.36x | 20.5 |
| 0.50 | 0.4062 | 1.42–1.94x | 23.5 |
| 0.25 | 0.4353 | 1.27–1.67x | 24.5 |

Two things in that table bound the concern. **Within a target the
reweighting is modest** — at most **2.67x** between the extreme institutions
of any single group — and it is *not* systematically for or against the hub.
Read off the `total_10` rows alone, where all eight institutions have three
rows and neither F1 exclusion applies, institution 0 — which holds the most
training positives in all twelve cells — has mean ceiling **0.1667** at
target 1.0, *below* the panel mean of **0.1882**, so the weighting
up-weights it slightly; the per-institution means span 0.1310 to 0.2321.
**The large factor is across targets** — mean ceiling 0.1910 at target 1.0
against 0.4353 at 0.25, so the same Δ raw counts **2.28x** more at target
1.0 — and that is exactly what the per-target rule already forbids: **both
metrics are read per target; nothing pooled over targets is a headline.** The
`union` unit is immune either way, being a single pooled ratio with no
per-institution weighting in it.

**Where this does bite is the pre-registered target-1.0 framing, and the two
safeguards now interact.** Stage 4.2 pre-committed that if the benefit
concentrates at target 1.0 — where all five degenerate curves and both
exclusions sit — the claim is *"score averaging compensates for starvation"*
rather than *"score averaging works"*. The relative headline is the more
generous presentation of precisely that regime. So the raw column is the
**conservative** reading of a positive target-1.0 result, it is quoted
immediately beside the relative one at the same points from
`phase4_compare.csv`, and the starvation framing applies to **both**.

**One defect found while checking the above, larger than the weighting, and
CORRECTED on the same day: BOTH floors were constants where the metric's
resolution is not.** Approved and applied 2026-11-30, still before any 4.2
number existed. **The headline slice is numerically unchanged** — `test` /
subset `all` holds 56 campaigns, so the corrected floor returns exactly 2/56
= 0.0357 there, and every number this phase reports as its headline is judged
against the same bar it would have been judged against before. That is what
separates this from moving a threshold mid-stage. What follows is the defect
as found, then what the correction does.

*A false claim of mine, caught by the check written to pin it, is part of
the finding.* The first version of this paragraph said every row in the grid
has `n_campaigns = 56`, so the **2/56** floor is two campaigns everywhere.
That is true only of the **headline slice** — `eval_split` `test`,
`test_subset` `all` — and the check went red against the committed rows:
`n_campaigns` is constant *within* a (split, subset) slice and differs
*across* them — **twelve slices, ten distinct denominators**, since `val`/`all`
and `val`/`no_shared_accounts` share 26 and the two `stress` equivalents share
76. So the 0.0357 floor means a different number
of campaigns in each slice, and `phase4_compare.csv` groups by split and
subset, which means most of its rows:

| slice | campaigns | resolution (1 campaign) | the 0.0357 floor is worth |
|---|---:|---:|---:|
| `test` / `all` — **the headline** | 56 | 0.0179 | **2.00 campaigns** |
| `stress` / `all`, `no_shared_accounts` | 76 | 0.0132 | 2.71 campaigns |
| `test` / `no_shared_accounts` | 45 | 0.0222 | 1.61 campaigns |
| `test` / `fully_observed` | 38 | 0.0263 | 1.36 campaigns |
| `val` / `all`, `no_shared_accounts` | 26 | 0.0385 | 0.93 campaigns |
| `val` / `fully_observed` | 22 | 0.0455 | 0.79 campaigns |
| `test` / `oracle_reachable` | 6–31 | 0.032–0.167 | 0.21–1.11 campaigns |
| `stress` / `oracle_reachable` | 5–25 | 0.04–0.20 | 0.18–0.89 campaigns |
| `val` / `oracle_reachable` | 0–15 | ≥0.067 | 0.00–0.54 campaigns |
| `stress` / `fully_observed` | **2** | **0.50** | **0.07 campaigns** |

**The raw floor is below one campaign in 4,648 of the 8,040 defined rows** —
58%, every one of them outside the headline slice — and at the bottom of that
table it is **14x below the metric's resolution**: `stress`/`fully_observed`
contains two campaigns in total, so the smallest change expressible there is
0.5 and a 0.0357 floor can never be reached. 8,040 is not a coincidence: the
defined rows *are* the pairs, which is why `pairs_compared` is the same
number.

**The relative column has the same defect and has it on the headline slice
too.** Δ relative's resolution is one *oracle-reachable* campaign,
`1/(n_campaigns x ceiling_i)` = **0.0323–0.1667** over the primary points, so
the flat **0.04** is worth **0.24–1.24 campaigns**: under one campaign in
**146 of 190** primary-point rows, and in **46 of 46** at target 1.0, where
the smallest possible non-zero |Δ relative| is 1/16 to 1/6 =
**0.0625–0.1667** and the flag therefore fires on **everything non-zero**.
That is sub-resolution exactly where the ceiling weighting is largest, so the
two compound in the same direction.

**The correction is one change, not two: both floors are expressed in
campaign units per row** — `2 / n_campaigns` for raw and
`2 / (n_campaigns x oracle_recall)` for relative, the latter being two
*oracle-reachable* campaigns — so the flag means *"under two campaigns"* in
every row of `phase4_compare.csv` instead of in one slice of it. A group's
floor is the **mean of its rows' floors**, which is the exact rendering of
*two campaigns per institution*: if every institution moved by exactly two,
the mean difference would equal the floor. At target 1.0 the relative floor
becomes 0.125–0.333.

**It is a correction, not a re-specification.** The pre-registered quantity
is *"two campaigns, twice the metric's resolution"*
([§4a](#4a-what-the-00357-floor-is-and-what-it-is-not)). `0.0357` was that
quantity computed at a denominator of 56 and then applied to slices whose
denominators run 2 to 76. The definition did not move; its rendering outside
`test`/`all` was wrong. `federation/compare.py` is deliberately outside the
hashed compute path and D1 does not run `compare-conditions` — D2h is the
first and only place a 4.2 − 4.1 difference is computed — so the change
touches neither arm's cells and neither arm's scores.

**Direction, per slice: stricter in nine, unchanged in one, LOOSER in two.**
The two looser ones are `stress`/`all` and `stress`/`no_shared_accounts`,
both holding 76 campaigns, where the old constant was worth **2.71** campaigns
and the floor is now **2.00**. `test`/`all` is the unchanged one. Every other
slice gets stricter, `stress`/`fully_observed` by 14x. Naming the looser
direction matters: a correction that only ever tightened would be
indistinguishable from choosing a bar that flags more.

**What it corrects, measured over 4.1's real rows.** Move every institution
in every cell by exactly *k* campaigns and compare the two floors over the
1,008 per-institution groups. The corrected column is **out of the 924
decidable** groups, because the other 84 carry no verdict either way — see
the next paragraph but one; the constant had no such category, so its column
is out of all 1,008:

| uniform move | flagged, corrected floor (of 924) | flagged, old constant (of 1,008) | verdict |
|---:|---:|---:|---|
| 1 campaign | **924 / 924** | 420 / 1,008 | the constant let **588** one-campaign moves clear a two-campaign bar |
| 1.5 campaigns | 924 / 924 | 336 / 1,008 | 672 more |
| 2.5 campaigns | **0 / 924** | 168 / 1,008 | the constant flagged **168** moves that cleared two campaigns, all on the two 76-campaign slices |
| 3 campaigns | 0 / 924 | 0 / 1,008 | agree |

At an exact two-campaign move the corrected floor equals the mean difference
to within 8e-16 campaigns, which is the float noise of `(x + 2/n) - x` and
not a property of the floor.

**A zero ceiling is asserted, not guarded.** `2 / (n_campaigns x
oracle_recall)` needs an oracle-reachable campaign, and 718 of the 8,040
defined rows have none — `oracle_recall` is 0 across `val`/`all`,
`val`/`fully_observed`, `val`/`no_shared_accounts` and
`stress`/`fully_observed`, and `n_campaigns` is 0 on 12 `val`/`oracle_reachable`
rows. Those rows **carry no relative column at all**:
`evaluate.recall_relative_to_ceiling` returns `None` at a zero ceiling, so
there is no difference there to flag and the floor is never asked for. Checked
over all 8,040: **no row carries a value for a metric and a non-positive
denominator for it**. So `compare.NoResolution` raises rather than guarding
the division, because a guard would have to invent a floor — `inf` flags
everything, `nan` and 0 flag nothing, and each is a claim about a difference
nobody measured. `stress`/`fully_observed` consequently produces **no relative
rows at all**, which is the honest outcome for a slice whose ceiling is zero.

**A floor that is the whole slice is UNDECIDABLE, not below it.** Added
2026-11-30, the same day, and it replaces a paragraph here that **claimed
more than the code did**: *"where the floor cannot be cleared, it now says
so"* — it did not. Such a row simply carried `below_resolution_floor` **true**
like any other small difference. `stress`/`fully_observed` holds **two
campaigns**, so two campaigns is the largest difference it can express: every
difference there is under the floor, and always will be, whatever 4.2 or 4.3
does. A reader scanning that column sees a run of below-floor flags and reads
*no effect*, when the only true statement is *no effect of the required size
is expressible here*. Those are different claims, and this project separates
them elsewhere — a campaign the oracle cannot reach is not a campaign a model
failed on, and the `f1` point's degenerate cells are reported as undefined
rather than as zero. So such a row now carries `floor_decidable` **false**, a
`floor_undecidable_reason` naming the numbers, and `below_resolution_floor`
**null**: no verdict, rather than a verdict no result could contradict.

**The test is the floor against the slice's own range, not against 1.0**, and
getting that wrong would have mislabelled rows in both directions. Every
metric here is `k / D` for a campaign count `k` in `0 .. n_campaigns`, so the
range is `n_campaigns` steps and the floor is two of them — the row-level test
reduces to **`n_campaigns <= 2`** in both metrics, the denominator cancelling.
`max_expressible_difference` is on every row: **1.0** for `campaign_recall`,
and `1 / oracle_recall` for `recall_relative_to_ceiling`, which runs to
**13.29** on 4.1's rows and *must* be allowed above 1, since that ratio is not
bounded by 1 off the `oracle_reachable` subset (§[4a](#4a-what-the-00357-floor-is-and-what-it-is-not)
records the measured case). A flat test of *floor ≥ 1.0* would have called
**14** `val`/`fully_observed` groups undecidable whose floor is two campaigns
of the 22 they hold — **9.1%** of their range.

**Counted, with the denominators named.** Of the 1,008 per-institution groups
on 4.1's rows, **84 are undecidable and 924 decidable**, and every below-floor
count in this README, in `floor_decision_counts` and in both runners' reports
is **out of the **924 decidable** groups** with the 84 in neither direction.
The 84 are the twelve cells x seven operating points of
`stress`/`fully_observed`; the union unit adds 84 more of its own, so **D2's
report should carry exactly 168 undecidable rows**, all `campaign_recall`,
and that is derivable before it runs. For `recall_relative_to_ceiling` the
count is **0 of 924** — that slice produces no relative rows at all, its
ceiling being zero. At row level **712** institution-cells hold two campaigns
or fewer (670 there, 42 on `val`/`oracle_reachable`); the 42 sit **inside
decidable groups**, because the mark is computed on the reported row the same
way the floor is, and the other cells in those groups can express a
difference large enough to move the mean past the mean floor. The closest a
decidable group comes to its own range is **0.983** of it, on
`val`/`oracle_reachable`, with 21 groups above half: decidable, and only just.

**The boundary is deliberate.** `stress`/`fully_observed`'s floor is 1.0 and
its range is exactly 1.0, so the floor is *equal* to the range, not above it,
and the one difference that could clear it is the maximum one — every
institution going from detecting neither campaign to detecting both. A bar
only the extreme can reach does not discriminate, so the test is
`floor >= range`, and that slice is undecidable rather than clearable in
principle. What it can actually express is worth stating: with two campaigns
a cell's recall is 0, 0.5 or 1.0, so a group mean difference is a multiple of
**1/16**, and in 4.1 every cell there scores **0.0** against an oracle that
reaches **none** of the two. The old constant called any nonzero group mean
there an effect; the per-row floor calls everything short of a total swing
noise; neither is a statement the slice can support, which is the whole
point.

**The name was imprecise before and false after, so it was renamed with the
fix.** `SEED_NOISE_FLOOR` → `FLOOR_CAMPAIGNS` (the integer **2**) plus
`resolution_floor()`; the row fields `seed_noise_floor` /
`below_seed_noise_floor` → `resolution_floor` / `below_resolution_floor`, with
`floor_campaigns` beside them so one row states the quantity as well as its
rendering. The rename was logged in
[§4a](#4a-what-the-00357-floor-is-and-what-it-is-not) on 2026-11-28 as
belonging with 4.2's reporting code; this is that. Historical run artifacts
under `backend/artifacts/` and `docs/reference/phase4_chain_sample.md` keep
the old column names, because they are records of runs that happened.

**And one gap closed that is independent of the floor.** The floor is computed
from `n_campaigns`, which must be identical across arms for the same reason
the ceiling must — it is a property of the split and subset, not of scoring.
It was **never checked**. `check_ceilings_agree` now checks it alongside
`oracle_recall` and raises on a disagreement, and it checks both as a *NaN
pattern* as well as a value, because `max()` skips NaN and one side missing a
ceiling where the other has one would otherwise have passed. `paired` records
the two sides' maximum denominator disagreement in provenance for every
pairing, including the union-against-centralized one, where
`check_union_ceiling_matches_centralized` deliberately reports rather than
raises.

##### 5. `total_10` stays primary, and why

`f1` and `total_10` were designated in advance, and re-designating a primary
point on the strength of a result is the post-hoc move this stage exists to
avoid. Two independent reasons from the 4.1 result reinforce it rather than
replace it: `total_10` is the only primary point with **complete membership**
— all eight institutions, where the F1 mean is over seven in two cells — and
its alert volume is **matched by construction**, 1.7 to 4.0 a day across all
twelve 4.1 cells against a budget of 10, where the F1 point's realised price
moves by a factor of 5.2 to 54.4 across targets. A difference at `total_10`
is a difference in detection; a difference at `f1` is a difference in
detection *and* in price, and will be reported with the price attached.

##### 6. Scope, runtime, and where the sessions cut

**Scope, unchanged and frozen:** 4 targets × 3 seeds = **12 cells**, 8
institutions, L = 48, 96 institution-cells. **No training** — session A's 96
boosters are reused, so session A's 2.25 h is already spent and 4.2's sessions
attach its output the way C1, C2 and C3 did.

**Runtime: the estimate was wrong, and D1 is what measures it.** The plan
took the per-cell ratio `fedavg / isolated` from the 1% sample — **1.03-1.12,
mean 1.09** — applied it to 4.1's full-data evaluation sums of 2,465-2,755 s,
and got **2,540-3,085 s a cell, 42-51 min, 8.5-10.3 h for twelve**. The
caveat was stated at the time and was the right caveat: a ratio measured on
20k rows and applied to 2M is a cross-scale borrow, and nothing in the
repository could quantify it. **D1 has now quantified it, and it did not
hold.** Measured per cell from the two committed institutions files:

| Cell | `fedavg` eval | 4.1's eval | ratio |
|---|---:|---:|---:|
| `t100_s0` | 3,655.8 s | 2,568.5 s | 1.423 |
| `t100_s1` | 3,583.9 s | 2,465.0 s | 1.454 |
| `t100_s2` | 3,551.5 s | 2,727.5 s | **1.302** |
| `t075_s0` | 3,577.5 s | 2,522.2 s | 1.418 |
| `t075_s1` | 3,627.5 s | 2,422.0 s | 1.498 |
| `t075_s2` | 3,643.4 s | 2,385.0 s | **1.528** |
| **six cells** | **21,639.6 s = 6.011 h** | 15,090.1 s = 4.192 h | **1.434** |

**1.302-1.528 against a predicted 1.03-1.12** — the sample understated the
aggregate by **1.32x**, and D1's six cells took **6.39 h of wall clock**,
which is inside the *fallback* column this section had budgeted for the slow
path rather than the fast one. The one thing that did transfer is the other
cross-scale borrow: **wall / eval measured 1.0626-1.0651, aggregate 1.0636**,
inside the 1.058-1.074 the sample's four pairs gave. A ratio between two
clocks on the same code path scaled; a ratio between two different amounts of
work did not, and that is the distinction to carry into any later estimate.

**D2, re-derived from D1's own full-data numbers.** 4.1's evaluation sums for
the remaining six cells — targets 0.50 and 0.25 — are **14,448.6 s = 4.013
h**, 4.3% below the six D1 ran. At the measured ratio that is 5.23-6.13 h of
evaluation, and at the measured wall/eval **5.56-6.52 h of wall clock**.
Direct cross-check, D1's own per-cell wall x6: **6.30-6.47 h** — usable
because `fedavg`'s per-cell cost varied only **±1.5%** across D1's two
targets where 4.1's varied ±7.2%, so averaging eight boosters dominates and
the target barely moves it. The two estimators overlap at **6.3-6.5 h**, which
is the planning figure; 5.56 h is the optimistic end.

**Adding the rest of D2:** ~5 min of pre-flight, the twelve-cell assembly and
`compare-conditions`. The only evidence for the assembly step is C3's:
its three cells were **7,989.1 s = 2.219 h** of a session reported at ~2.25 h
*including* the pipeline build, so the build plus a twelve-cell assembly is
**~111 s**. `compare-conditions` is pandas over 8,040 + 1,008 rows. **≤0.5 h
for all of it** is therefore generous, giving **D2 at 6.1-7.0 h with 5.0-6.4 h
of margin on the 12 h limit.**

**Is the margin thinner than the split assumed? Yes on the fast path, and
the split still holds.** The fast path's margin falls from ~6.5-7.5 h to
**5.0-6.4 h** — thinner, and nowhere near binding. The contingency is the
part that changed materially: the fallback column below is **retired**, not
adjusted, because it was derived by applying the sample's fallback ratio to
full-data cells and the sample's ratios are exactly what just failed.

| Session | Notebook, and the exits it pre-registers | Cells | Fast path | Fallback path (§1a) |
|---|---|---|---:|---:|
| **D1** | `4-2-d1-fedavg-t100-t075` — `evaluate-fedavg 3` | targets 1.0 and 0.75, all three seeds | **6.39 h, measured** (planned 4.2-5.1) | **unquantified** (planned 6.1-7.5) |
| **D2** | `4-2-d2-fedavg-t050-t025` — `evaluate-fedavg 3, compare-conditions 0` | targets 0.50 and 0.25, all three seeds, **the report over all twelve, and `compare-conditions`** | **7.20 h, measured** (re-derived 6.1-7.0; planned 4.5-5.5) | **unquantified** (planned 6.4-7.9) |

**D2 measured it, and the re-derivation missed too — the third timing
figure not to transfer.** D2's six cells took **7.20 h of wall clock** and
**6.78 h of evaluation**, against **5.56–6.52 h** ratio-based and
**6.30–6.47 h** direct: **11.2% over** the direct estimate's top. Both
estimators failed for one reason — a quantity measured on D1's two targets was
applied to two different ones:

| Measured on D1's targets (1.0, 0.75) | Measured on D2's (0.50, 0.25) |
|---|---|
| `fedavg / isolated` **1.302–1.528**, aggregate 1.434 | **1.633–1.749**, aggregate **1.690** |
| per-cell eval spread **±1.5%** | ±1.7% within these two, **±8.5% across all four** |
| 3,552–3,656 s a cell | **4,023–4,158 s** a cell |

**A lower visibility target costs more**, by about 13% a cell, which is the
opposite of the intuition that a smaller view is cheaper — and the ±1.5%
target-invariance the direct estimator rested on was true of the two targets
it was measured on and nowhere else.

**Three timing figures have now failed to transfer, and one keeps
transferring.** The failures: the 2026-11-28 `eval_seconds` label (a sum
reported as a wall time); the 2026-11-30 cross-**scale** borrow (the 1%
sample's `fedavg / isolated`, understated 1.32x); and this one, a
cross-**scope** borrow at the same scale (two targets' ratio applied to two
others). The survivor: **wall / eval**, measured on the sample at 1.058–1.074
and landing at **1.0636** in D1 and **1.0608** in D2 — three measurements,
all inside. The rule that fits all four is the one 2026-11-30 drew: **a ratio
between two clocks on the same code path transfers; a ratio between two
different amounts of work does not.** Every future estimate here should say
which kind it is, and stage 4.4's — "at most one isolated cell, at least an
eighth of one" — is a **workload** ratio, so it is the unreliable kind and
session F prints a calibration line rather than trusting it.

**What is left of the contingency, stated as an indication and not a
budget:** the sample's own fast → fallback multiplier is **~1.45x**, and
applied to D1's measured 6.39 h it puts six fallback cells near **9.3 h**,
leaving **~2.2 h** inside the limit rather than the ~4.5 h recorded on
2026-11-29. That multiplier is the same kind of cross-scale borrow that has
now failed once, so it is not a number to plan against — and it is the reason
the six-cells-a-session split survives anyway: `D1d2` / `D2d2` **stop the
session** before the slow path can start, so the fallback is never entered by
accident, only accepted deliberately with the fragmentation finding in hand.

**D1 is done — 2026-11-30, six of six cells, and its artifacts are committed
session-scoped** as
[`docs/reference/phase4_fedavg_d1.*`](docs/reference/phase4_fedavg_d1.md):
the report and seven CSVs, the outcome rows among them, exactly as C1's and
C2's were filed. The plain `phase4_fedavg.*` names stay **reserved for D2's
twelve-cell report**, so **D1's six cells are session evidence and are
superseded the moment D2 assembles over all twelve**. Only
`phase4_fedavg_d1.tar.gz` is left out, because it bundles the eight files now
tracked individually — 4.1's ground, unchanged. The report's own `files` list
names the plain CSV names the runner wrote on Kaggle; the committed names
carry the `_d1` scope, which is the same divergence C1's and C2's files
carry.

**What D1 reported, re-derived here from those committed files rather than
read off the log:** **576** ceiling rows compared against 4.1 and **0**
moved — every `oracle_recall`, `n_oracle_reachable` and `tier` identical, the
`condition` column being the only difference; the grid-edge set exactly
`t100_s0`/0 and `t100_s2`/2, both at tau **0.9999999** with `f1_best_value`
**0.0**, which is 4.1's own exclusion set; degeneracy at target 1.0 of
**1/1/2** of eight against 4.1's **2/1/2**, the one that cleared being
`t100_s0` institution 3, whose tau moved **0.1 → 0.6** and whose
`f1_best_value` rose 0.0025 → 0.0451; zero degeneracy at 0.75 in both arms;
and **no selected tau below 0.4** across the 48 institution-cells, so the
grid floor (0.05) and its second point (0.1) are never chosen. **No 4.2 − 4.1
difference has been computed**, and none should be until `compare-conditions`
runs in D2.

**One correction to that list.** *"Eight institutions in every budget mean"*
holds for **`campaign_recall` on all three splits** — all 108 budget rows —
but not for `recall_relative_to_own_ceiling` on **val**, where
`n_institutions_in_mean` is **7** in 12 rows: `t100_s0` institution 0 and
`t100_s2` institution 2, whose **own val ceiling is 0**, so the ratio is
undefined there rather than zero. That is the zero-ceiling case, not the F1
exclusion, and **4.1's pooled file carries the identical 12 rows** — so it is
a property of the visibility assignment that D1 inherits, not anything 4.2
did. The `f1` point is separately over seven in the same two cells, 12 of 36
rows, in both arms.

**The Kaggle rows have names, recorded 2026-12-01.** The notebooks are
`4-1-a-train-isolated` (session A, the 96 boosters),
`4-2-d1-fedavg-t100-t075` (D1) and `4-2-d2-fedavg-t050-t025` (D2), and the
dataset row is `ealtman2019 IBM Transactions for Anti Money Laundering`. So
D2 ticks three rows — the dataset, `4-1-a-train-isolated` and
`4-2-d1-fedavg-t100-t075` — and nothing else: the 4.1 arm is copied from the
**clone's** `docs/reference/`, not from an attached input. They are recorded
because until now the run sheet described what each row must *contain*, which
is a slower and less certain way to tick a box than naming it.

**Both sessions are done: D1 on 2026-11-30 and D2 on 2026-12-04**, and
every mis-specification check the proposal pre-registered passed — ceilings
agreeing at **max disagreement 0.0 over 1,152** cells each side, **8,040**
per-institution pairs and **1,008** union pairs exactly as pre-registered,
**0** dropped, and denominator disagreement **0.0** on both `n_campaigns` and
`oracle_recall`. The artifacts are filed under the plain
[`phase4_fedavg.*`](docs/reference/phase4_fedavg.md) and
[`phase4_compare.*`](docs/reference/phase4_compare.md) names.

**The result itself is written up after the cross-check covers it, not
before** — `twelve_cell_fedavg` and `comparison` sections first, then the
verdict, on the 2026-11-28 rule that a figure nothing re-derives is a figure
asserted on trust. The runtime also came in above the estimate and is
analysed with that write-up rather than here.

**D1's own record.** D1 is
[`scripts/kaggle/run_on_kaggle.md` §5o](backend/scripts/kaggle/run_on_kaggle.md).
CPU, internet on, commit mode, inputs = the IBM dataset plus session A's
output and nothing else. Ten cells in the order `a, b, b2, c, d, d2, e, f, g,
h`: everything that can fail cheaply fails before the six hours start, and
there are **no mutations** — every cell is evaluated fresh, so the ordering
problem that reshaped C3 does not arise. `b2` exercises the clone's
capabilities against real boosters rather than checking a SHA; `c` asserts
A's 96 and that all **48** boosters this session averages are **trained** —
2 targets x 3 seeds x 8 institutions — since
`participating()` would otherwise silently average over fewer than eight;
`d` is the frozen scope; `d2` is the featurisation stop; `e` prints the
pre-registered signals **before** the long cell, so the log says what to look
for rather than being read backwards; `g` compares all **576** ceiling rows
against the committed 4.1 file and **raises** if any moved, then asserts the
exclusion set is exactly `t100_s0`/0 and `t100_s2`/2.

**D2 is [§5p](backend/scripts/kaggle/run_on_kaggle.md)**: twelve cells in the
order `a, b, b2, c, d, d2, e, f, g, h, i, j`, the same shape with two
additions. `b2` **pins the compute path** — it hashes the 17 source files
that could change a score and asserts each matches the value recorded at the
commit D1 cloned, because D1 and D2 together produce the twelve cells the
paired comparison is taken over, and cells from two versions of the scoring
code are not a paired comparison. `h` runs `compare-conditions`, the first and
only place a 4.2 − 4.1 difference is computed, and `e` prints
§[4b](#4b-compare-conditions-fixed-in-writing-before-any-number-exists)'s
specification before anything long runs. D2's inputs include **D1's six
staged cells**, asserted present and exactly six — without them it would
assemble a report over six cells and call it twelve — and the isolated arm is
copied from the **committed** twelve-cell report rather than re-run, so the
comparison uses exactly the published 4.1 numbers. Its own `g` checks all
**1,152** ceiling rows.

**Eight of D2's twelve cells are committed files, as of 2026-11-30** —
`c`, `d`, `d2`, `e`, `f`, `g`, `h`, `i` under
[`scripts/kaggle/d2/`](backend/scripts/kaggle/d2/) — and each notebook cell
is one `subprocess.run([...], check=True)` of one of them. The reasons, in
order of weight: a pasted cell leaves no diff, so a change to it is
invisible; a pasted cell cannot be run, where `d2d_preflight.py` and
`d2e_signals.py` now execute against this checkout's committed artifacts in
`tests/test_d2_cells.py`; and `check=True` **stops the session**, where
IPython's `!python` prints a traceback and lets the next cell run — which
here would mean reading a comparison whose input check never passed. `a`,
`b`, `b2` and `j` stay pasted deliberately: `a` is the dataset path and `b`
**is** the clone, `b2` checks the clone and a check of the clone run from
inside it is circular, and `j` archives the session's own output.

One session would fit at the optimistic end and leave no margin at the
pessimistic end, which is the trap to avoid rather than the risk to take. The
4.1 lesson — the session that assembles should evaluate the fewest cells,
because a change to a per-cell figure reaches only the cells that run after it
— argues for a third, assembly-only session if anything about the reporting
changes mid-run; at six cells each the cut above keeps D2's own figures and
its reloaded ones in one session, so the assembly recount applies to six
reloaded cells exactly as it did to nine.

**Exit code: expect 3**, predicted before the run, because the two
`VAL_UNREACHABLE` exclusions recur by construction. Exit 0 would mean the
exclusions did *not* recur, which is a mis-specification signal, not good news
— see §8.

##### 7. What the 4.1 result changes about what 4.2 should measure

**All five degenerate F1 curves and both exclusions in 4.1 sit at target
1.0.** Nine cells, at 0.75, 0.50 and 0.25, have none. So if score averaging
helps most where isolated scoring was starved, a pooled headline would be
driven by three cells at one visibility target. **The framing is fixed now,
before the number is known:**

* **every paired difference is reported per target**, and no quantity pooled
  over targets is presented as the headline;
* **the three target-1.0 cells are reported separately** and labelled the
  starved regime, with both arms' degenerate-curve counts beside them;
* if the mean Δ at target 1.0 exceeds the mean Δ over the other nine cells by
  more than the resolution floor, the write-up says *"the benefit is
  concentrated at target 1.0, the regime where isolated scoring was starved"*
  and reports the other nine separately. It does not average the two together
  and call the result score averaging's effect;
* **the converse is pre-committed with equal force**: if Δ at 0.75 / 0.50 /
  0.25 is at or below the floor while target 1.0 is above it, the claim is
  **not** "score averaging works". It is "score averaging compensates for
  starvation", a narrower claim about a regime that one visibility setting
  produces, and it will be written as one;
* and no 4.2 − 4.1 reading is taken **across** targets at the `f1` point,
  because the union's realised cost there moves 5.2-54.4× between targets;
  `total_10` is the point that carries a cross-target reading.

##### 8. Pre-registered outcomes

**Score averaging WORKS** if the mean paired Δ campaign recall at `total_10`,
test, subset `all`, is **above +0.0357** — two campaigns, the floor of §4a —
in a majority of the twelve cells,
with the sign consistent inside the cells (Δ > 0 in at least five of eight
institutions in most of them), the union difference positive, and the `f1`
difference of the same sign **at a realised false-alarm rate no higher than
4.1's**. A recall gain bought with more alerts is not a gain.

**Score averaging DOES NOT WORK** if `|mean Δ| ≤ 0.0357` at `total_10` in most
cells — under two campaigns, and under or at every across-seed spread 4.1
measured. **This is an
expected possible outcome, declared on 2026-11-14 and not retrofitted**: the
union's ceiling already equals the centralized ceiling exactly, so there is no
*structural* headroom for coordination to recover, and a null here is a
result. What makes it interesting rather than empty is 4.1's own measurement
that a lone institution reaches only **0.306-0.369** of its own ceiling: there
is plenty of *scoring* headroom, so a null says sharing models does not
recover it, and only sharing evidence (4.3) might.

**Score averaging is HARMFUL** if the mean Δ is **below −0.0357**. This is a
real result and will be reported as one, not treated as a bug, provided the
checks below pass. It is mechanically plausible: seven of the eight boosters
averaged into institution `i`'s score were trained on views that do not
contain `i`'s edges, so they may contribute variance rather than signal.

**The condition is MIS-SPECIFIED rather than ineffective** if any of these
holds, and in that case no effect of any sign is reported until it is
resolved:

* **a ceiling differs between arms** for any `(target, seed, institution)`.
  Impossible by construction and `compare.paired` raises on it; if it ever
  fires, the scorer has changed what an institution can see;
* **`participating()` drops an institution on the full data.** All 96
  boosters trained, so the mean must be over eight everywhere. Fewer means the
  average is not the average the condition specifies;
* **the exclusion set differs from 4.1's two.** Reason (D) is oracle-driven,
  so a difference means something scorer-dependent has reached a decision that
  must be scorer-independent;
* **4.2's scores equal 4.1's** for any institution to floating-point
  tolerance. That means the model list collapsed to one booster, or the mask
  was applied after the averaging instead of before;
* **Δ is large and positive only where 4.1 was degenerate, while 4.2's own
  `f1_degenerate` count is unchanged.** The gain would then have appeared
  without the mechanism that would explain it;
* **the averaged score is near-constant across edges**, visible as a collapsed
  tau curve or a tau at the grid floor in cells where 4.1's was interior.
  Averaging would then be destroying the ranking rather than improving it, and
  the `f1_best_value` and low-edge flags already in place will show it.

##### 9. The result — run 2026-12-04

**Score averaging does not clear the floor at the primary point.** The mean
paired difference in relative recall at `total_10`, test, subset `all`, per
institution, is **−0.0145** over the twelve cells — **4 positive, 8 negative**,
no consistent sign — and it is **inside its own two-campaign floor in all
twelve**. Raw campaign recall says the same: **−0.0050**. Over **every** split
and subset, **0 of 132** per-institution cells at that point clear their
floor. This is the **pre-registered "does not work" outcome, declared
2026-11-14** with the reason it was declared under: the union's ceiling
already equals the centralized ceiling exactly, so there was never
*structural* headroom for coordination to recover here — only scoring
headroom, and sharing models does not reach it.

**The union at the same point is worse than null.** Its mean is **−0.0417**
relative (**−0.0372** raw), past the **−0.0357** line the proposal named for
harm, and across every slice **67 of 132** union cells clear the floor of
which **51 are negative** against 16 positive — roughly 3:1. The
pre-registration required a *consistent* sign before calling an effect, and
one slice does reverse, so this is not reported as the HARMFUL verdict; but
it is a long way from null, and the honest statement is that **at the panel's
tightest budget — 10 alerts a day for eight institutions, 1.25 each —
averaging costs union recall more often than it buys it, by more than two
campaigns.**

**Every mis-specification check passed**, so the null is a result and not an
artifact: ceilings agreeing at **max disagreement 0.0 over 1,152** cells each
side, **8,040** per-institution and **1,008** union pairs exactly as
pre-registered with **0** dropped, denominator disagreement **0.0** on both
`n_campaigns` and `oracle_recall`, the exclusion set still 4.1's two, and no
selected tau below 0.4 in any of the 96 institution-cells.

###### The threshold-stability reading, tested and dropped

A mechanism was proposed from the 24 headline rows: that averaging bought
**threshold stability** rather than detection — at `total_10` the budget sets
tau so selection is removed and the effect vanishes, while at `f1` tau is
selected on validation, which is where 4.1 was pathological. It is a good
story and **the rows refuse it**. Four tests, all against the full
comparison:

**1. The asymmetry is real.** `f1` exceeds `total_10` in **all eleven**
relative slices, by **+0.0550 to +0.0952** per institution and +0.0333 to
+0.1225 at the union. Whatever explains it, it is not an artifact of the
headline slice.

**2. But it is not an f1-versus-budget split, which is what the mechanism
needs.** `per_inst_50` is a **budget** point and it beats `f1` on every
measure: **+0.0652** against +0.0404 per institution, **11 of 12** cells
positive against 10, and it is **the only per-institution point in the whole
grid where any cell clears the floor** — 4 of 12, where `f1` clears it in
none. It beats `f1` in **11 of 11** slices. A mechanism that requires the
effect to vanish wherever a budget sets tau cannot survive its largest
instance being a budget point.

**3. A budget does not remove selection.** At `per_inst_50` the two arms
choose a **different** tau in **96 of 96** institution-cells; at `total_10`,
in 92 of 96. Median |Δtau| runs 0.09–0.30 across the budget points, against
0.25 at `f1`. A budget fixes the **alert volume**, not the cut: each arm
solves for its own threshold on its own score distribution, so selection is
exactly as active at a budget point as at `f1`.

**4. The gain does not sit where 4.1 was pathological — it sits in the
opposite place.** In the **3** institution-cells where 4.1's `f1` tau was at
or below 0.2, 4.2's mean gain in relative recall is **−0.2436**, and **0 of 3**
are positive. Where 4.1's tau was above 0.9 — **60** cells — the mean gain is
**+0.0833** with 37 positive. The correlation between 4.1's tau level and
4.2's gain is **+0.376**: the *higher* 4.1's threshold, the larger the gain.
The reading predicted the opposite sign.

**So the threshold-stability interpretation is dropped.** Two smaller
corrections fell out of the same pass: `f1`'s two negative cells per
institution are at **(0.75, 2) and (1.0, 2)**, not both at target 1.0 as the
headline rows suggested — the union's two are both at 1.0 — and 4.2's `f1`
point is cheaper **on average only**: the union's false alarms fall from a
mean of 474 a day to 124, but 4.2 is the cheaper arm in just **4 of 12**
cells, the mean being carried by target 1.0 alone (2,119 → 335).

###### What the rows do support, and what they do not

**A description, offered as one.** Ordered by the alert budget each
institution actually gets — `total_B` is B a day across the panel, so B/8
each; `per_inst_B` is B each — the differences run:

| alerts / institution / day | point | per-institution mean | positive cells |
|---:|---|---:|---|
| 1.25 | `total_10` | **−0.0145** | 4/12 |
| 6.25 | `total_50` | +0.0118 | 6/12 |
| 10 | `per_inst_10` | +0.0055 | 5/12 |
| 12.5 | `total_100` | +0.0093 | 5/12 |
| 50 | `per_inst_50` | **+0.0652** | 11/12 |
| 100 | `per_inst_100` | +0.0312 | 10/12 |
| unconstrained | `f1` | +0.0404 | 10/12 |

The tightest budget is the only negative one and the loosest three are the
largest positives — but it is **not monotone** (`per_inst_10` at 10 alerts is
below `total_50` at 6.25; `per_inst_100` is half of `per_inst_50`), so this is
a gradient with a sign flip at the tight end and no functional form. **It is
a pattern in the rows, not a mechanism.**

**The one universal measurement.** 4.2's selected tau is **lower than 4.1's
in 88 to 96 of 96 institution-cells at every one of the seven points** —
median 0.95 → 0.70 at `f1`, 0.90 → 0.60 at `per_inst_50`, 0.99 → 0.90 at
`total_10`. Averaging eight scores compresses the distribution, so the same
alert volume is reached at a lower cut. That is a solid fact about the arm,
and it is **present at budget points and at `f1` alike** — which is precisely
why it cannot explain a difference *between* them. It would be easy to spin
it into one (a compressed distribution lifts marginal campaigns over a loose
cut and pulls the few extreme scores a tight cut depends on back down) but
nothing here tests that against the score distributions, and an untested
story that happens to fit seven numbers is what this section just discarded.

**So: score averaging does not clear the floor at the primary point, and we
do not have a mechanism.** That is the result. The pieces a mechanism would
have to explain are on the record — the budget gradient, the universal tau
compression, the union's negative at the tightest budget, and the single
reversing slice (`test`/`no_shared_accounts`, **+0.0209** per institution,
9 of 12 cells) — and stage 4.3 is the next thing with a chance of supplying
one, since it changes what a model *knows* rather than how its scores are
combined.

### Stage 4.3: boundary-account evidence — implemented 2026-11-15

**What crosses the boundary (D3).** A **boundary account** is one with at
least one counterparty in another institution. For its boundary accounts only,
an institution receives the **window node features** computed on the union of
the views that contain that account — in-degree, out-degree, the two log
amount aggregates, counterparty count, currency count, i.e. exactly the six
node features the spec already has. **No labels. No raw transactions. No
features for non-boundary accounts.** The feature spec is refitted per
institution on its augmented view, and the 96 boosters are retrained on
augmented views.

**The union of the views holding an account is, for that account, the whole
window.** Not obvious, and it is what makes the implementation one pass
instead of one per subset of institutions. Visibility is an endpoint rule, so
an account's **owner** sees every transaction the account is an endpoint of;
the union of the views holding it therefore already contains all of its
incident edges. Every node feature in the spec is an aggregate over incident
edges alone. So the node features of `a` over the union **equal** the node
features of `a` over the full window, exactly. Proved, not argued, by
`test_union_of_views_node_features_equal_whole_window_node_features`.

Two consequences worth stating:

* **For an account an institution owns, the augmentation is a no-op** — it
  already saw every edge. What actually moves is the profile of a boundary
  *counterparty*: what institution `i` could not see about an account held
  somewhere else. That is also the privacy-relevant half, and it is pinned by
  `test_an_owned_accounts_features_are_unchanged`.
* **Substituting boundary accounts and substituting every account in a view
  give the identical matrix**, which is simultaneously the statement that no
  non-boundary account's features were shared.

#### Result: boundary-account evidence CANNOT raise an institution's ceiling

This is a result of the stage, not a note about the implementation, and it is
available before any number is measured because it follows from the frozen
definitions alone.

**The claim.** Under D3, sharing boundary-account node features leaves every
institution's oracle ceiling exactly where it was. 4.3 can recover more of its
ceiling; it can never lift it.

**The proof, in three steps, each one a frozen definition.** *(i)* Visibility
is an **endpoint rule** — an institution sees a transaction if the sender's or
the receiver's account belongs to it — and D3 shares *features*, never
transactions, so an institution's view holds exactly the rows it held before.
*(ii)* A per-institution ceiling is the **oracle through that institution's
visibility mask** (`isolated.oracle_view_scorer`), so it is a function of the
mask alone. *(iii)* The mask did not move. Therefore the ceiling did not move.
Pinned by `test_evidence_moves_knowledge_not_rows_so_the_ceiling_cannot_move`.

**What it retires.** An earlier Phase 4 reading predicted that sharing
*evidence* would raise a view's ceiling, and that sharing *model knowledge*
would not — which is why the two were expected to separate on different
mechanisms. Under D3 that prediction does not apply: **both** 4.2 and 4.3 act
entirely on scoring, against identical denominators. The expectation was about
a form of exchange that moves **transactions** across the boundary, raising
what a view contains. D3 deliberately does not do that — no raw transactions
cross — so the ceiling-raising mechanism is simply absent from this design.

**Why that is useful rather than a loss.** Every Phase 4 contrast is now a
comparison of how much of *the same* ceiling each arm recovers: 4.2 − 4.1,
4.3a − 4.1, 4.3b − 4.2 and union − centralized all have the same denominator
on both sides. Nothing in the comparison can be explained away as "it could
see more", which is the confound that would otherwise make a federated arm's
gain uninterpretable. The cost is that this design cannot answer whether
transaction-level exchange would raise ceilings, and that is stated as a
limitation rather than left implicit.

**Two evaluations, so the two effects separate (D3).** `evidence` (4.3a) scores
each view with that institution's **own** augmented booster — against 4.1 this
isolates the evidence. `fedavg_evidence` (4.3b) scores each view with **all K**
augmented boosters averaged under the 4.2 rule — against 4.2 this isolates the
evidence under federation. Both use the same boosters and the same shared
evidence object, so they differ in the scoring rule and in nothing else.

*One implementation note that changed a number.* The shared-feature cache
holds **float64**, not float32. float32 made the substitution lossy by ~1e-7
on the two log-amount columns for *every* account — including accounts where
it must be an exact no-op — so 4.3a would have differed from 4.1 by float noise
in every node column rather than only where the evidence is genuinely new.

### Stage 4.4: the centralized arm inside the Phase 4 cell grid — implemented 2026-11-15

**Why the stage exists.** Rule 1 pairs conditions per
`(target, seed, institution)` or per `(target, seed, union)` over *identical*
cells. The Phase 3 centralized result is not in that shape — it is indexed by
**model seed**, not by visibility cell — so it cannot be pasted into a Phase 4
comparison table. This stage re-reports it in the Phase 4 shape: L = 48, the
frozen 22-point grid, the same seven operating points, the same subsets, the
same summariser.

**It is the `K = 1` case, not a special path.** A centralized model is
evaluated by `isolated.evaluate_institution` through a degenerate assignment
in which every account belongs to institution 0. Then `visible_mask` is
all-true, `oracle_view_scorer` is the unmasked oracle, and
`operating_points(k = 1)` makes `total_B` and `per_inst_B` carry the same
budget `B / 1 = B`. **D4's "for centralized, `total_B` = `per_inst_B` = B"
therefore falls out of the existing definition** rather than being a special
case written for this stage. Nothing about tau selection, the grid-edge
policy, the ceiling or the summariser is re-implemented.

**No retrain.** The Phase 3 boosters are loaded as they are, which is what D4
asks for. The detection run happens once per model seed and is **replicated**
across the `(target, seed)` cells with the cell's own seed as the bootstrap
seed: a centralized model cannot depend on a visibility assignment, because
the assignment moves accounts between institutions without touching a single
row. Every row carries `replicated_from_model_seed` and `n_independent_runs`,
so twelve cells cannot be read as twelve measurements.

**Confirmed from a committed Phase 3 file, not only from session B's report:**
the centralized oracle ceiling at L = 48 is **0.8928571 — 50 of 56 campaigns —
identical at all five model seeds** in
[`docs/reference/evaluate_baseline.csv`](docs/reference/evaluate_baseline.csv).
That is exactly the union ceiling stage 4.1 predicts and session B measured, so
the union-ceiling claim now rests on two independent records.

#### The two centralized numbers, and why both are right

**Both are correct, they measure different things, and neither is an error.**
A reader who meets two centralized figures without this note will assume one
of them is a mistake, so it is stated here and repeated next to each of them.

| | Recall | Relative to ceiling | What it is | Where it is used |
|---|---:|---:|---|---|
| **Phase 3 headline** | **0.679** | **0.760** | the **mean over five model seeds** (0, 1, 2, 3, 4), per-seed range 0.661-0.696 | the Phase 3 baseline result, and the reproduction reference D4 asks for |
| **Phase 4 comparator** | **0.696** | **0.780** | **model seed 0 alone**, constant across all 12 visibility cells | every Phase 4 comparison against centralized |

**Why they differ: five seeds versus one, and nothing else.** Same booster
configuration, same L = 48, same 22-point grid, same ceiling of 0.8928571.
The centralized model's recall moves with the model seed — 39, 37, 39, 37 and
38 campaigns detected of 56 — so a five-seed mean and a single seed are
different summaries of the same experiment.

**Why Phase 4 uses model seed 0 and not the five-seed mean (O1, decided
2026-11-15).** Phase 4 studies **fragmentation, not model seed**. Every one of
the 96 federated boosters is trained at model seed 0, so a centralized
comparator at any other seed, or at a mean over seeds, would carry a
**model-seed difference inside the contrast** — and the contrast is supposed to
isolate the condition. `matched_seed0` is the only reading in which the arms
differ in the condition and in nothing else.

`phase4_seeds_as_model_seeds` (0.6845 / 0.7667) is **rejected explicitly**: it
would make centralized the only arm whose model varies from cell to cell, so
its cell-to-cell spread would be **model noise** while every other arm's is
**visibility noise**. Those are not the same quantity and must not be averaged
or compared as though they were.

#### O1: which model seeds the centralized arm uses

**DECIDED 2026-11-15: `matched_seed0`.** The centralized comparator for every
Phase 4 arm is the **model-seed-0** model: **0.696 recall, 0.780 of the
ceiling**. *Reason of record:* Phase 4 studies fragmentation, not model seed;
every federated booster is model seed 0, so the centralized comparator must be
model seed 0 or the contrast carries a model-seed difference inside it.
`phase4_seeds_as_model_seeds` is rejected explicitly — it would make
centralized the only arm whose model varies per cell, so its spread would be
model noise against every other arm's visibility noise, and those are not the
same quantity. Consequence: session B's "0.16-0.26 of relative recall
available to 4.2" becomes **0.18-0.28**. The record of what each centralized
number is lives in [the two centralized
numbers](#the-two-centralized-numbers-and-why-both-are-right).

The analysis that produced the decision follows.

Phase 3's seeds are **model** seeds. Phase 4's are **visibility** seeds, and
all 96 Phase 4 boosters are trained at model seed **0** — `train_isolated` is
called with `params=None`, so `XGBParams(seed=0)`. So "the centralized arm at
three seeds" has three readings, and D4 asks for two things that cannot both
hold: the Phase 4 scope of **3 seeds**, and reproduction of Phase 3's
**0.679 / 0.760**, which is a mean over **5** seeds.

Phase 3, centralized, L = 48, test, subset `all`, per model seed:

| Model seed | 0 | 1 | 2 | 3 | 4 | mean of 0-2 | mean of 0-4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| campaign recall | 0.696 | 0.661 | 0.696 | 0.661 | 0.679 | **0.6845** | **0.6786** |
| relative to ceiling | 0.78 | 0.74 | 0.78 | 0.74 | 0.76 | **0.7667** | **0.7600** |

So the README's long-standing "0.679 [0.661, 0.696]" was a **five-seed mean
with the seed range beside it**, not a confidence interval. Bracket notation
said otherwise, so it is gone from the README: the figure now reads "0.679
(five-model-seed mean; per-seed range 0.661-0.696)" wherever it appears.

| Policy | Centralized comparator | What it buys, what it costs |
|---|---|---|
| **`matched_seed0`** | **0.696 / 0.780** | The only reading in which the arms differ *only* in the condition, since every federated booster is model seed 0. Constant across all 12 cells. Reproduces no Phase 3 headline |
| `phase4_seeds_as_model_seeds` | 0.6845 / 0.7667 | Fits "3 seeds" literally, but makes centralized the **only** arm whose model changes from cell to cell, so its cell-to-cell spread is model noise where every other arm's is visibility noise |
| `phase3_five_seeds` | 0.679 / 0.760 | Reproduces the headline exactly. Outside the Phase 4 scope of three seeds |

Implemented as `centralized.MODEL_SEED_POLICIES` with **no default**, so the
choice could not be made silently; `model_seed_policy()` raises until one is
named. **`matched_seed0` was chosen.** 0.679 / 0.760 stays what it already is
— the Phase 3 headline and the reproduction reference — and is never the
comparator.

#### Stage 4.4's full-data run — PROPOSED 2026-12-01 · **DONE 2026-12-06**, on the second attempt

**The specification below is the one the run was made against**, written on
2026-12-01 when nothing had started: the code had existed since 2026-11-15,
and what was missing was a written answer to six questions about what the run
measures. It is kept as it was approved, with its two later amendments dated
in place — the reproduction gate's revision (§6) and the ceiling
condition's narrowing (§3) — so what was pre-registered can be told
apart from what the run taught. **Nothing in this specification depended on
what D2 produced** — a centralized model cannot depend on a visibility
assignment — which is why it was settled before rather than after. O1 was
**not reopened**: the comparator is `matched_seed0`, decided 2026-11-15.
[§7](#7-the-two-runs--2026-12-06-and-the-one-label-the-first-got-wrong)
is what the two runs did and
[§8](#8-the-result--fragmentation-costs-recall-and-federation-does-not-close-the-gap)
is the result.

> **REVISED 2026-12-01, before approval: 4.4 is a TRAIN plus an evaluate.**
> The first version of this proposal assumed Phase 3's centralized booster
> could be attached. It cannot: the repository establishes that
> `models/xgboost_centralized_L48_s0` was **written inside the stage 3.3
> session and never kept**, and the user's own notebook list contains no
> XGBoost training notebook. The evidence, and what it costs, is
> [§5](#5-scope-runtime-and-the-session); the train leg is **6.4 measured
> minutes**, so the runtime barely moves. What moves is the **standing of
> the comparator** — it is now a refit rather than Phase 3's object, which
> makes the reproduction check a **gate** rather than a report
> ([§6](#6-pre-registered-outcomes)) — and it exposes one defect that must
> be fixed before F runs.

##### 1. What "centralized" means here, and why the measurement is re-run rather than cited

**It is the `K = 1` case of a per-institution condition.** One booster trained
on every transaction, scoring every transaction, clustering over the whole
graph, through a degenerate assignment in which every account belongs to
institution 0 — so `visible_mask` is all-true and `oracle_view_scorer` is the
unmasked oracle. No code path is specific to it.

**The computation is the same as Phase 3's `xgboost_centralized` at L = 48,
model seed 0 — but the booster will be a REFIT, not the same object.**
`evaluate-centralized` **loads** `models/xgboost_centralized_L48_s0` and
**refuses to train** unless given `--retrain`, which is the right default: a
lost model must not be silently replaced. Here it is genuinely lost, so F runs
with `--retrain` and the refit is part of the stage rather than a fallback.
Same configuration, same frozen hyperparameters, same model seed 0, same
training windows, same code — `models/xgb_baseline.py` is one of the 17 hashed
compute-path files, so it is byte-identical to what Phase 3 ran. Phase 4's tau
grid is Phase 3's 16 points **plus six above 0.9999** (0.99995 … 0.9999999),
so the selection searches a superset, and the ceiling, the clustering and the
summariser are the same.

**A refit should be bit-identical and that is not the same as being
identical.** XGBoost at a fixed seed over identical rows with identical
parameters is deterministic in principle; its multi-threaded histogram build
is not guaranteed to sum in the same order on a different thread count, and
nothing in this repository has measured that. So the claim "this is Phase 3's
comparator" is no longer free — it is exactly what the reproduction check
tests, which is why [§6](#6-pre-registered-outcomes) promotes that check from
a report to a gate.

**So why re-run it at all, when `docs/reference/evaluate_baseline.csv` already
records 0.696 / 0.78?** Four reasons, none of them about the model:

1. **Shape.** Rule 1 pairs over *identical cells*. Phase 3's rows are keyed by
   **model seed**; Phase 4's by `(visibility_target, seed, operating_point,
   eval_split, test_subset)`. `compare.paired` has nothing to join on, and a
   number pasted into a comparison table without a key is not a paired
   difference.
2. **The primary point does not exist in the Phase 3 record.** Phase 3's
   `evaluate_baseline.csv` carries one tau per row — the F1 point — across the
   four subsets. Its budget points live in a *different* file,
   `evaluate_baseline_budgets.csv`, which has **no `test_subset` column at
   all**. So `total_10` on subset `all` is in the record, and `total_10` on
   `oracle_reachable` is nowhere.
3. **The columns the comparison needs are not there.** `defined`,
   `n_campaigns`, per-subset `oracle_recall`, the degeneracy flags, and the
   per-campaign outcome rows. The resolution floor is **computed from
   `n_campaigns`**, so a cited row cannot be floored at all — it would be the
   one arm in the report with no floor.
4. **Citing it would make the reproduction check circular.** The check is
   evidence precisely because the number is recomputed and then compared with
   the record. Compare the record with itself and it proves nothing.

**So the honest shape is: the CONFIGURATION is cited, the booster is refit,
and the measurement is re-run.** The first version of this section said "the
booster is cited; the measurement is re-run", which was true only of the path
where Phase 3's output exists.

> **A DEFECT found 2026-12-01 while establishing the above, and FIXED the
> same day.** On the `--retrain` path the runner printed *"This is a retrain
> and the report says so"* — and **the report did not say so**.
> `centralized.run()` returned no retrain flag; `phase4_centralized.json` and
> `.md` carried none; and `centralized.as_model` hardcoded
> `training={"source": "phase 3 centralized booster, not retrained"}`, which
> on this path is **false in every row**. The dev chain's
> `centralized_retrained_here: True` was a hardcoded literal in
> `run_phase4_chain.py`, not a report of what happened. The **third instance**
> of the pattern logged on 2026-11-30 — *an intention written as a fact* — and
> the **first to be caught before it reached a published file**, since no
> centralized artifact is committed yet.
>
> **What the fix is.** `retrained` is now a **keyword-only argument with no
> default** on `as_model` and on `run`, so a caller cannot assert a provenance
> by saying nothing — a default would reintroduce the defect exactly.
> `centralized.BOOSTER_SOURCES` holds the two sentences, one per case; every
> row carries `training.source` **and** `training.retrained`; `run()` reports
> `retrained`, `any_retrained` and `booster_sources` per model seed;
> `booster_provenance()` takes a bool or a per-seed mapping and **raises on a
> missing seed** rather than guessing, because the guess would be written into
> every row of that seed's output as a fact. The runner prints the provenance
> per seed and, on a retrain, says so in the report's own first paragraph; the
> dev chain now derives its flag instead of asserting it. Four tests, and it
> was safe to make now: `federation/centralized.py` is **not** among `D2b2`'s
> 17 hashed files, and D2 does not call it — `compare-conditions` imports it
> only for the condition's name.

##### 2. What is frozen before the first fit, and what is selected

**Frozen** — all of it already in code, none of it decided at run time:

| Frozen | Value | Where |
|---|---|---|
| the condition | `K = 1`, every account in institution 0 | `centralized.single_institution_assignment` |
| the booster's configuration and seed | Phase 3's frozen hyperparameters at **model seed 0** (O1); the booster itself is **refit in session**, since Phase 3's was never saved | `centralized.PHASE4_POLICY = "matched_seed0"`; `models/xgb_baseline.py`, a hashed compute-path file |
| the training windows | every rule-3-valid training detection time, **9 windows at L = 48**, pooled into one matrix | `windows.py`, also hashed |
| lookback | **48 h** | `constants.PHASE4_LOOKBACK_H` |
| the tau grid | the frozen **22 points**, 0.05 … 0.9999999 | `evaluation.MODEL_TAU_GRID` |
| operating points | the same **seven**, at `k = 1` | `isolated.operating_points(1)` |
| subsets, splits | `all` / `fully_observed` / `no_shared_accounts` / `oracle_reachable`; val / test / stress | `isolated.evaluate_institution` |
| the ceiling | the **unmasked** oracle | `oracle_view_scorer` under an all-true mask |
| the floor | **two campaigns**, per row | `compare.resolution_floor` |
| the bootstrap seed | the cell's own seed | `centralized.run` |
| replication | one run per model seed, replicated over cells, with `replicated_from_model_seed` and `n_independent_runs` on every row | `centralized.run` |

**`total_B = per_inst_B = B` is not a special case.** At `k = 1` the budget
`B / k` is `B`, so D4's requirement falls out of `operating_points` rather
than being written for this stage.

**Selected: tau, and nothing else.** Per operating point, on **validation
only** — by campaign-level F1 for `f1`, by the budget for the six budget
points — which is the identical rule every other arm uses. No model-seed
choice is made at run time: `model_seed_policy()` raises without an explicit
name.

**One explanation F CAN pre-exclude: the xgboost version.** Unlike the
thread count, it is recorded on both sides —
[`train_baseline.csv`](docs/reference/train_baseline.csv) carries
`xgboost_version` **3.4.1** for all 20 boosters. Kaggle runs the latest
container image, so F's session weeks later may not have it, and **a library
version change is a far more plausible cause of a refit deviation than thread
ordering**. So F **reads the recorded version and compares it in the
pre-flight, before the comparison rather than after**: if they match, that
explanation is excluded and a deviation becomes more informative; if they
differ, F says so up front and the deviation is treated as **attributable**
rather than as a finding. `numpy` and `pandas` are **not** recorded, so they
stay unattributable like the thread count — F records all three plus
`os.cpu_count()` either way, so the next session is not in this position.

**One thing F must record that Phase 3 did not: the thread count.**
`XGBParams.booster_params()` never sets `nthread`, so XGBoost used however
many threads the session had, and **nothing in the Phase 3 record says how
many** — `train_baseline.{csv,json,md}` carry the hyperparameters, the
xgboost version, the row counts, the memory peaks and the timings, and no
core or thread count. The only `os.cpu_count()` in the project is in
`gpu-check`, a different session on a GPU notebook, uncommitted. So F records
`os.cpu_count()` and the realised thread count in its own report. That cannot
pin the past — it stops the gap repeating, and it is why
[§6](#6-pre-registered-outcomes)'s reproduction gate is set where it is.

**A prediction about the selection, stated before the run.** The six extra
Phase 4 taus are all above 0.9999, and Phase 3's committed validation curve
for this exact booster peaks at **F1 0.5886 at tau 0.99** and falls
monotonically from there — **0.4921** at 0.995, 0.3445 at 0.999, 0.2558 at
0.9995 and **0.0741 at 0.9999**, where recall is 0.0385 and the model raises
**no alerts at all**. Nothing above 0.9999 can beat 0.5886, so **the wider
grid cannot move the chosen tau**: it should be **0.99**, Phase 3's. This
matters for §6 — it removes the one benign explanation a failed reproduction
check could otherwise have.

##### 3. The ceiling it is measured against, and why it is both ceilings at once

**The centralized arm is measured against the centralized ceiling**, which is
the unmasked oracle: **0.8928571 — 50 of 56 campaigns — at L = 48 on test,
subset `all`, identical at all five model seeds** in
[`evaluate_baseline.csv`](docs/reference/evaluate_baseline.csv).

**That number is also the union ceiling on `val` and `test`, and the
equality there is the point.** The denominator is the centralized ceiling,
and because it equals the union's on those two splits,
`centralized − union` divides both sides by the same number and is a
**pure detection difference**, not a visibility one. That covers the whole of
the headline slice — `test`, subset `all` — and it is **measured**:
**0 of 96** comparisons differ at full scale, on the ceiling or on the
subset membership, at three seeds and all four subsets.

> **NARROWED 2026-12-07, after session F measured the exception. Dated
> deviation from "anywhere".** The claim as first written — *the oracle's
> reach is a property of which accounts exist, not of who holds them* — is
> not a theorem about the two objects this check actually compares. The
> centralized side is the reach of the **unmasked** oracle. The union side is
> the union over institutions of each **masked** oracle's reach
> (`isolated.union_outcomes` over `ev.oracle_results`), which is a different
> object. Masking removes rows; the oracle's clusters are connected
> components of **laundering transactions only**, since it scores everything
> else 0; and the frozen rule needs purity **≥ 0.5** *and* **≥ 3** of
> the campaign's accounts. So a component too impure to match in the whole
> graph can **split** into one that matches inside a restricted view, and the
> union can reach a campaign the centralized oracle cannot. It is the
> oracle's own version of *a model can detect a campaign the oracle
> declines*, which §6 already names as not a defect.
>
> **What the equality had ever been evidenced on**: the 1% sample's **32**
> comparisons are 4 targets × 1 seed × **`val` and `test`** × 4
> subsets — the sample never evaluated `stress`. So "anywhere" swept in a
> split that had **no evidence at all**, not merely no proof. The scope is now
> `compare.CEILING_EQUALITY_SPLITS = ("val", "test")`, frozen in code beside
> its reason, and a disagreement inside it is still an exact-equality stop.

**Where it fails, and by how much.** On `stress`, three of twelve slices
disagree, and the other nine agree to the digit:

| Slice | Union | Centralized | Difference |
|---|---:|---:|---|
| `stress` / `all` | **57 of 76** = 0.75 | **56 of 76** = 0.7368421 | ceiling, **1/76 = 0.0131579** |
| `stress` / `no_shared_accounts` | 57 of 76 | 56 of 76 | the same |
| `stress` / `oracle_reachable` | ceiling 1.0, **57** campaigns | ceiling 1.0, **56** campaigns | **subset membership**, not the ceiling |
| `stress` / `fully_observed` | ceiling 0.0, 2 campaigns | ceiling 0.0, 2 campaigns | none — and it is the undecidable slice |
| `val` and `test`, all 4 subsets each | — | — | **0.0**, both columns, 96 of 96 |

`stress/oracle_reachable` is the one `n_campaigns` disagreement in the
comparison's provenance, and it is the same campaign seen from the other
side: that subset's membership **is** the arm's own reach set, so 57 against
56 is the definition moving with the ceiling rather than a second fault.
**57 > 56 forces the direction** — at least one campaign is reachable in
some institution's masked view and not in the unmasked one, whatever the two
sets' overlap. What the counts cannot say is whether the symmetric difference
is exactly one campaign: **no artifact records oracle reach per campaign**,
only the counts, so the nesting is not established and is not claimed.

**Which contrasts are pure detection differences, and which are not.** Every
`val` and `test` slice is pure — including the primary `test` / `all`,
which is what the result rests on. The two `stress` ceiling slices are **not**:
the arms divide by 57/76 and 56/76. Re-deriving the same difference over one
denominator puts the denominator's share at **+0.0054** at `total_10` and
**+0.0080** at `f1`, against that slice's floor of **0.0357** — so the
stress reading does not rest on it, but it is of the same order, which is why
those rows are **marked** rather than quietly reported. Every difference now
carries `denominators_identical`, `subset_membership_identical` and
`pure_detection_difference` **on the row**.

**The condition is in the code, not only here.**
`compare.ceiling_stop_required` is the decision, `compare-conditions` returns
**5** on it, and the scope is `CEILING_EQUALITY_SPLITS`. Before 2026-12-07 the
stop lived in §6's prose while the code wrote a `checks` field and
carried on — which is exactly what happened on 2026-12-06.

##### 4. The comparison it enters, and whether it is paired

**One family of contrasts, and the baseline is each arm's UNION.**
`centralized − <condition>` for every per-institution condition present, at
unit **`union_vs_centralized`**, paired on `(visibility_target, seed,
operating_point, eval_split, test_subset)`. The question each row answers is
*"how much of the centralized result is still out of reach for this
condition"*.

**It is differenced from the union, never from the per-institution mean.** A
mean over eight fragmented institutions is not a system-level number — it is
the average performance of a part — so a centralized model differenced from
it would compare a whole against a part. The union *is* the panel acting
together: one deduplicated set of alerts over the same accounts the
centralized model sees.

**Paired, but each row is one cell.** The summary group equals the pairing
keys, so every reported row has **`n_pairs = 1`**: median equals mean, min
equals max, the sign counts are 1/0/0, and the resolution floor is two
campaigns of *that cell's* `n_campaigns` rather than a mean of eight rows'
floors. Twelve cells give twelve such rows per point, split and subset —
**1,008** per metric per condition.

**And the centralized side carries no variation.** `n_independent_runs = 1`:
the detection run happens once and is replicated, so the spread across the
twelve cells on that side is **zero by construction** and every bit of
variation in the difference is the union side's. Twelve cells are twelve
readings of **one** centralized measurement against twelve different
fragmentations — which is the correct design, since the centralized arm has no
visibility to vary, but it must not be read as twelve centralized
measurements.

**Expected magnitude, from committed files rather than from expectation.** The
isolated union at `total_10`, test, subset `all` reaches **0.30–0.50 of the
ceiling** across the twelve cells. Phase 3's centralized at its own 10/day
budget reaches **36 of 56 = 0.642857 raw, 0.72 of the ceiling**, at 7.58 false
alarms a day. So `centralized − union(isolated)` at the primary point is
expected at **+0.22 to +0.42** relative recall: **11 to 21 campaigns** of the
50 reachable, which is **5.5 to 10.5×** the two-campaign floor of 0.04 on that
slice.

**That 0.72 is an expectation, not the comparator.** It is Phase 3's own
budget point, selected by Phase 3's rule on Phase 3's 16-point grid; 4.4
recomputes `total_10` under the Phase 4 selection rule over 22 points and
four subsets, and the recomputed value is what enters the difference. The
expectation is stated so that a result far from it is a flag rather than a
surprise — and §6 is written against the **floor**, not against 0.72.

**The `f1` point is reported and read within a target only, and here the cost
asymmetry is the union's.** Centralized's F1 point costs **10.53 false alarms
a day**; the isolated union's F1 point at target 1.0 costs **1,321–2,119 a
day**. A difference between those two is not a like-for-like comparison, and
no amount of care in the arithmetic makes it one. `total_10` is **budget
matched on both sides** — 10 a day for the panel, 10 a day for the
centralized model — and stays primary, exactly as §5 of 4.2's proposal
fixed it.

##### 5. Scope, runtime, and the session

**Scope: one TRAIN and one detection run.** `train` one centralized booster
at L = 48, model seed 0, then one detection run replicated across the frozen
grid: 4 targets × 3 seeds × 7 points × 3 splits × 4 subsets = **1,008 rows**,
paired against each arm's 1,008 union rows.

**Why a train, established from the repository rather than assumed.** The
question was whether `models/xgboost_centralized_L48_s0` ever existed as a
Kaggle *session output* or only inside a run. Seven records, and they agree:

1. [`train_baseline.csv`](docs/reference/train_baseline.csv) records
   `model_dir = /kaggle/working/models/xgboost_centralized_L48_s0`, so the
   booster **was written**;
2. §5g instructs *"Run both cells in **one session**… `train` writes the
   models into `/kaggle/working/models/`, and `evaluate` reads them back"* —
   the booster's whole purpose was served inside that session;
3. §5g's **"What to send back"** asks for `train_baseline.md`,
   `evaluate_baseline.md` and the CSVs. **The models are not on the list**;
4. by contrast the GNN sections say *"Save the notebook output so session B
   can read the models"* explicitly. §5g never does;
5. its only mention of persistence is conditional — *"the models persist in
   `/kaggle/working`, so `evaluate` **can** also run in a later session from a
   saved notebook output **instead of** repeating `train`"* — an option for
   splitting a session, not an instruction to keep an artifact;
6. nothing downstream consumed it: `compare-models` *"reads two
   `*_outcomes.csv` files and nothing else — no model"*, every later stage
   reads committed CSVs, and Phase 4's session A trains its own 96 **isolated**
   boosters, not this one;
7. no booster is committed to this repository, and `run_phase4_chain.py`
   retrains it on the sample because no saved one exists locally either.

So it only ever existed inside a run. **§5m's "Attach the Phase 3 training
output to session F" assumed an output the run sheet never asked anyone to
create**, and the notebook list confirms it: four 3.4.x GNN runs and the four
Phase 4 sessions, none of which trains an XGBoost model.

**Runtime, and the train leg is MEASURED.** From
[`train_baseline.md`](docs/reference/train_baseline.md)'s timing table, on the
full data, on CPU:

| Step | Measured | True peak memory |
|---|---:|---:|
| build pipeline | **35.7 s** | 3,165 MB |
| build the training matrix, L = 48 | **114.0 s** | **15,907 MB** |
| fit `xgboost_centralized`, L = 48, seed 0 | **234.5 s** | 15,907 MB |
| **the train leg** | **384.2 s = 6.4 min** | |

**The scope grew by a booster and the runtime by six minutes.** The detection
run is unchanged: it scores every row once with one booster where an isolated
cell makes eight passes over eight views, so it is **at most one isolated
cell** — 4.1 measured those at 2,385–2,728 s, i.e. **40–46 min** — and **at
least about an eighth** of one, ~5–6 min. The sample's own measurement is
24.3 s of centralized evaluation against 112.7–173.6 s for its isolated
cells, 0.14–0.22 of a cell, which lands near the bottom of that bracket —
**an indication, not a budget**, because applying a sample ratio to full-data
cells is exactly what failed on 2026-11-30 by a factor of 1.32. Add
`compare-conditions` (pandas over ~9,000 rows) and the archive: **~15 min at
the low end, ~1 h at the high end, against the ~2 h §5m allowed.**

**The new constraint is memory, not time.** The L = 48 training matrix peaks
at **15,907 MB** against a Kaggle CPU session's 30 GB, and it is the largest
single step in the session — larger than anything 4.1 or 4.2 ran, because
those build per-institution views rather than the pooled matrix. It fits with
room, and it is the number to watch if the session dies without a traceback.

**Runtime, bracketed structurally rather than borrowed.** The centralized pass
scores every row once with one booster, where an isolated cell makes eight
passes over eight views. So it is **at most one isolated cell** — 4.1 measured
those at 2,385–2,728 s, i.e. **40–46 min** — and **at least about an eighth**
of one, ~5–6 min. The sample's own measurement is 24.3 s of centralized
evaluation against 112.7–173.6 s for its isolated cells, 0.14–0.22 of a cell,
which lands near the bottom of that bracket — **an indication, not a budget**,
because applying a sample ratio to full-data cells is exactly what failed on
2026-11-30 by a factor of 1.32. Add the pipeline build (~30 s–2 min),
`compare-conditions` (pandas over ~9,000 rows), and the archive: **~1 h, well
inside the ~2 h §5m allowed.** The `--retrain` branch adds one booster over
**9.1M rows** — session A trained 96 view-sized boosters in 2.25 h, ~84 s
each, so minutes rather than hours, but nothing has measured a full-data
centralized fit.

**One session**, keeping §5m's letter **F** so its cross-references hold;
§5m's D and E are superseded by D1 and D2, F is not. **The notebook is
written** — [`run_on_kaggle.md` §5q](backend/scripts/kaggle/run_on_kaggle.md),
twelve cells in the order `a, b, b2, c, d, d2, e, f, g, h, i, j`, eight of
them committed files under
[`scripts/kaggle/f/`](backend/scripts/kaggle/f/):

| Session | Notebook, and the exits it pre-registers | What it runs | Runtime |
|---|---|---|---:|
| **F** | `4-4-f-centralized` — `evaluate-centralized 0, compare-conditions 0` | one booster refit, one detection run replicated over twelve cells, then `compare-conditions` with the centralized arm present | **~15 min – 1 h** |

**DONE 2026-12-06, on the second attempt.** Run 1 returned 0 and **4** —
the replicated rows carried the model seed where the cell's seed belongs, so
`compare-conditions` stopped on a duplicated pairing key. Run 2 returned 0 and
0, with the train leg at **351.4 s** against run 1's **231.9 s** and every row
identical between the two.

`evaluate-centralized` returns **0 only** — it has no exit-3 path for a tau at
a grid edge, unlike the other evaluate commands — so `Fg` checks the tau
itself rather than reading it off the exit code.

Two input rows, not three:

| Add Input row | Why | What it must contain |
|---|---|---|
| `ealtman2019 IBM Transactions for Anti Money Laundering` | the run builds the pipeline | `HI-Small_Trans.csv`, `HI-Small_Patterns.txt` |
| ~~Phase 3's model output~~ | **not available — the booster is refit in session, see above** | — |
| **`4-2-d2-fedavg-t050-t025`** | `compare-conditions` reads 4.2's twelve-cell report | `phase4_fedavg_summary.csv` and `phase4_fedavg_union.csv` over all twelve cells |

`Fc` asserts the 4.1 arm's two files against the digests recorded on
2026-12-04 before copying them out of the clone, so this contrast is against
exactly the baseline 4.2's was.

**So F needs exactly two rows** — the dataset and D2's output.
`4-1-a-train-isolated` is **not** needed: the centralized arm uses none of the
96 boosters, and `compare-conditions` reads CSVs. The 4.1 arm is copied from
the **clone's** `docs/reference/`, as D2 does. F runs
`evaluate-centralized --retrain`, and the report must record the retrain —
which is the defect §1 names, and which has to be fixed before F runs rather
than after.

**Twelve cells in D2's shape**, with the eight assertion cells as committed
files rather than pasted text. `b2` matters here as much as in D2: the
centralized arm is scored by the same **17 compute-path files**, so a clone
that differs from D1's would make the arm being subtracted come from different
code than the arms it is subtracted from.

##### 6. Pre-registered outcomes

All at `total_10`, test, subset `all`, per target, against the floor of **two
campaigns** — 0.04 relative on that slice.

**FRAGMENTATION COSTS RECALL** if `centralized − union(isolated)` is above
**+0.04** in a majority of the twelve cells with a consistent sign. Expected
**+0.22 to +0.42**, so this outcome is 5.5–10.5× the floor and the one the
committed numbers predict.

**FEDERATION CLOSES THE GAP** if `centralized − union(fedavg)` is at or below
the floor while `centralized − union(isolated)` is above it. That would be a
strong 4.2 result read off 4.4's arm, and it is the reason 4.4 is not
optional.

**FRAGMENTATION IS FREE** if `centralized − union(isolated)` is at or below
the floor. **Declared now as a real possibility, not retrofitted later**: the
union pools eight detectors' alerts over the same accounts against the same
ceiling, and at `total_10` it spends only **1.7–4.0** alarms a day of its
10-a-day budget where centralized spends 7.58 — so an under-spending pooled
panel matching one model is not absurd. If it holds, 4.2's and 4.3's contrasts
lose their reference level and the phase's claim narrows to per-institution
performance.

**CENTRALIZED IS WORSE THAN THE UNION** if the difference is below **−0.04**.
Reportable as a result, by the same mechanism: the union takes a deduplicated
OR over eight detectors, each thresholded on its own validation curve, and an
OR of eight under-spent budgets can beat one.

**THE CONDITION IS MIS-SPECIFIED rather than informative** if any of these
holds, and then no difference of any sign is reported until it is resolved:

* **the union ceiling differs from the centralized ceiling on `val` or
  `test`**, on the ceiling or on the subset membership. Then the two arms are
  not over the same accounts and the denominators are not the same number.
  **Narrowed from "anywhere" on 2026-12-07** with its reason and its
  measurement in [§3](#3-the-ceiling-it-is-measured-against-and-why-it-is-both-ceilings-at-once);
  `stress` is recorded per slice instead, and those rows carry
  `pure_detection_difference = False`. The condition is now **in the code**:
  `compare.ceiling_stop_required` on `agrees_in_scope`, and
  `compare-conditions` returns **5**;
* **the twelve centralized cells are not identical** at the same point, split
  and subset. A centralized model cannot depend on a visibility assignment, so
  a difference means an assignment has leaked into an arm that must be
  invariant to it;
* **`total_B ≠ per_inst_B`** for any budget at `k = 1`. Then
  `operating_points(1)` is not the `K = 1` case and D4's requirement is not
  met by construction after all;
* **the reproduction check fails at TWO CAMPAIGNS or more** — measured `f1`
  / test / `all` recall **0.0357 or further** from **0.6964285714**, or the
  ceiling more than **5e-4** from **0.8928571**. It is a gate rather than a
  report because the booster is a **refit**: the check is the only evidence
  that the comparator is Phase 3's comparator rather than something that
  resembles it.

  **Why the gate is two campaigns and not 5e-3, revised 2026-12-01 before
  approval.** Two of the three explanations for a mismatch are
  **pre-excluded**: the tau cannot move, because Phase 4's grid is a superset
  of Phase 3's and this booster's validation F1 falls monotonically above
  0.99; and the code cannot have drifted, because `models/xgb_baseline.py`,
  `windows.py` and `features.py` are hashed compute-path files pinned to D1's
  clone. The third — **non-determinism in the refit**, XGBoost's
  multi-threaded histogram build not summing in the same order on a different
  thread count — **cannot be pre-excluded, because no record of Phase 3's
  thread count exists** ([§2](#2-what-is-frozen-before-the-first-fit-and-what-is-selected)).
  **A third IS pre-excluded if the version matches**: `xgboost_version`
  **3.4.1** is recorded in `train_baseline.csv`, F compares it in the
  pre-flight, and a mismatch makes a deviation **attributable** rather than a
  finding. `numpy` and `pandas` are not recorded, so they remain
  unattributable alongside the thread count.
  And 5e-3 sits **below one campaign**: campaign recall moves in steps of
  1/56 = **0.0179**, so a 5e-3 gate could only ever fire on a one-campaign
  move — which is precisely the smallest thing the mechanism we cannot rule
  out would produce. A gate whose only reachable trigger is the explanation it
  cannot exclude is not a gate.

  So the gate is the **phase's own frozen floor**:
  [two campaigns](#4a-what-the-00357-floor-is-and-what-it-is-not), the same
  quantity every other Phase 4 difference is judged by, rather than a number
  invented for this check. **A deviation under two campaigns is REPORTED, not
  attributed**: it is below the resolution the whole phase decides at, and its
  cause cannot be separated between the refit's unrecorded thread count and
  anything else. It also cannot change a conclusion — one campaign is 0.0179
  raw and about 0.02 relative, against an expected effect of **+0.22 to
  +0.42**, so it is **5 to 10%** of the thing being measured.

  **The ceiling half of the check stays strict at 5e-4**, because the ceiling
  is a deterministic set operation over the oracle's edges: no fitting, no
  threads, no float reduction order. If the ceiling moves, something real
  moved.

  Two things this does *not* license. Setting `nthread=1` would make a refit
  deterministic but would **not** make it match Phase 3's all-thread fit, so
  it buys reproducibility forward and nothing backward. And the check **has
  already failed once**, on the 1% sample — 0.8036 at tau 0.8 against 0.6964,
  far beyond two campaigns — for reasons the full data does not share: a 3.3%
  positive rate and a thinned background;
* **the report does not state that the booster was retrained.** With Phase
  3's output gone, every row's provenance has to say what it is. The defect
  that made this possible was **fixed on 2026-12-01** ([§1](#1-what-centralized-means-here-and-why-the-measurement-is-re-run-rather-than-cited)),
  so this stop now guards against a regression rather than a known fault: a
  run whose rows read *"not retrained"*, or a report with no `retrained`
  field, is reporting a comparator it did not use;
* **the selected `f1` tau lands at a grid edge**, 0.05 or 0.9999999. Then the
  comparator is itself an edge artifact and the 2026-11-16 policy applies to
  it before it is differenced from anything;
* **the 17 compute-path hashes differ from D1's;**
* **the pairing key is not unique and complete** — added 2026-12-06,
  after the first run stopped on exactly this. **1,008** rows must sit on
  **1,008** distinct `(visibility_target, seed, operating_point, eval_split,
  test_subset)` keys, which is 4 targets × 3 seeds × 7 points ×
  3 splits × 4 subsets, with none missing. A repeated key makes the merge
  in `compare-conditions` a **cross product** and inflates every `n_pairs`
  downstream; a missing one is a cell the run did not cover. The centralized
  arm is the only arm where this can happen, because it is the only arm whose
  detection run happens once and is **replicated** across the grid — so
  it is the only arm where a row can carry a cell it does not belong to.

**And one thing that is NOT a defect**: `recall_relative_to_ceiling` above
**1.0** on `all`, `fully_observed` or `no_shared_accounts`. The oracle keeps
exactly the laundering edges and a model keeps whatever scores above tau, so a
model can detect a campaign the oracle declines — measured in Phase 3 at
L = 48 on stress. The ratio is bounded by 1 only on `oracle_reachable`.

##### 7. The two runs — 2026-12-06, and the one label the first got wrong

**Everything the proposal pre-registered as a risk came back clean, and the
run stopped anyway, on something it had not pre-registered.** That is the
whole content of this section: the seven mis-specification stops were the
right seven to name, and they were not the complete set.

**What passed.** The reproduction gate is **EXACT** — measured `f1` /
test / `all` recall **0.6964285714** against Phase 3's **0.6964285714**, a
delta of **0.0000000**, the ceiling exact at **0.8928571**, and the tau exact
at **0.99**. `Fd2` measured **xgboost 3.4.1 on both sides**, so the one
explanation the gate could pre-exclude *by measurement* was excluded, and the
refit reproduces Phase 3's object to the digit rather than to a tolerance.
The six `Fg` checks passed: invariance at **max 1 distinct value** per
(point, split, subset), `total_B = per_inst_B` with **0 differing** at each
budget, and the centralized ceiling **equal** to 4.1's union at
**0.8928571** — which is what makes `centralized − union` a pure
detection difference. `Ff` took **9.2 min** inside the 15 min–1 h
bracket.

**What stopped it.** `compare-conditions` exited **4**:

> `centralized - isolated [union_vs_centralized]: the treatment has 336
> duplicated cell key(s), e.g. (0.25, 0, 'f1', 'stress', 'all') appearing 3
> times. A merge on a duplicated key is a cross product...`

**It was right to stop, and the cause was a label, not a count.** Confirmed
from the written rows rather than from the arithmetic: `evaluation.summarize`
and `evaluation.outcome_records` both report `result.seed`, the seed of the
**detection run** they describe. In every other condition that *is* the
cell's seed, because the run happens once per cell. In this one the run
happens once per **model** seed and is replicated, and the summary was
splatted **last** — so model seed 0 was stamped into all twelve cells.
**1,008** rows on **336** keys, each appearing **3** times; 336 is the key
space with the seed dimension collapsed (4 × 7 × 3 × 4) and 3
is the number of assignment seeds. Reproduced locally on the fixture world
before anything was changed: **168 rows on 56 keys, max multiplicity 3**, the
same shape at a sixth of the scale.

**The taus were right the whole time.** `phase4_centralized_taus.csv` never
splats a summary, so it carried seeds 0, 1 and 2 correctly — the two
files disagreed about which cell a row belonged to, and nothing compared
them. `phase4_centralized_outcomes.csv` was wrong in the same way as the
summary, because `outcome_records` stamps `result.seed` too.

**Fixed at the write site, not downstream.** `_cell_identity(target, seed)`
is re-applied as the **last** splat at all three write sites in
`federation/centralized.py`, and the run's own seed keeps the name it cannot
be confused with, `replicated_from_model_seed`. **Deduplicating was the wrong
repair**: 1,008 rows is the *right* number of rows, and dropping two thirds
of a correctly sized output would have hidden the defect rather than removed
it. `centralized.py` is outside `Fb2`'s 17 hashed files, so the compute path
is byte-identical and the fix does not disturb the 4.1 or 4.2 arms —
verified, all 17 hashes still match.

**Three checks touched the defective rows and each looked just past it.**

| Check | Why it passed | What it was blind to |
|---|---|---|
| `Fg` 4, invariance | it counts distinct **values** per (point, split, subset), and the values were right | the **label** on the row |
| the row count | 1,008 rows on 336 keys is still 1,008 rows | the number of distinct **keys** |
| `Fg` 5, the budget identity | it printed *"0 of 432 differing"* and read as a clean pass | **432 was itself the cross product** — 48 keys at 3 × 3. The correct denominator is **144** |

The third is the sharpest of the three: a sign count was reported over an
inflated denominator that nothing had pre-registered, in a phase whose own
rule is that every count states its denominator.

**What now exists so this fails in seconds rather than one cell later.**

* **`centralized.pairing_key_audit`** — a library guard that **raises
  before `run()` returns**, so a file that fails it cannot be written at all.
  It checks uniqueness *and* completeness, on the rows and on the tau rows,
  and the report carries the audit so the denominators are in the artifact
  rather than only in the verdict;
* **`Fg` section 5**, new — the same two properties re-checked on the
  **written CSV**, which is the file `compare-conditions` actually reads, plus
  a check that the report carries the library's audit at all;
* **`Fg` section 6** now **pre-registers its 144** and stops on any other
  pairing count;
* **three tests** in `tests/test_federation_phase4.py` (29 tests, up from 26),
  one of which reproduces the defect and its opposite and asserts the guard
  goes red on both — because a guard only ever seen passing is not known
  to be able to fail, and this one exists because two passing checks had
  already looked past the thing it catches.

**The re-run is not only a repair.** The refit reproduced Phase 3 to the
digit, so if the re-run's rows are **identical** to the first run's, the
refit's determinism on this machine is **measured** rather than inferred from
one exact match — which is the evidence the thread-count question
(§6) has never had. The comparison is recorded either way, and it is done
on the **values** per (point, split, subset), not row for row, because run
1's seed labels are the thing that was wrong. **Run 1's archive is therefore
kept**: it is the only copy of the first refit's numbers, and discarding it
would make the determinism measurement impossible rather than negative.

**Run 2, clean on everything the fix touched.** `pairing_key_audit` reports
**1,008 rows on 1,008 distinct keys**, max multiplicity 1, nothing duplicated,
missing or unexpected; all four contrasts pair **1,008 for 1,008** with 0
dropped; `Fg`'s new section 6 measured the **144** it pre-registers. The
reproduction gate came back **exact again** — 0.6964285714, 0.8928571,
tau 0.99 — with the train leg at **351.4 s** against run 1's **231.9 s**.
Both runs' artifacts are committed: run 2's under the plain
`phase4_centralized.*` names, run 1's under `phase4_centralized_run1_*`, for
the reason the next paragraph gives.

**THE REFIT IS DETERMINISTIC ON THIS MACHINE — measured, not inferred.**
Two refits of the same configuration, **1.52× apart on the clock**,
produced:

* **byte-identical boosters.** `xgb_model.json`, `feature_spec.json` and
  `model_meta.json` all match on sha256 — the model itself is
  `99940294c10d063d…`, 2,089,958 bytes both times;
* **identical numbers everywhere.** **0** columns moved over **336** groups of
  the summary rows — every value of all 38 columns, compared as a
  **multiset** per `(target, point, split, subset)` so no seed label is needed,
  which matters because run 1's seed labels were the defect. The taus (28
  groups), the ceilings (12) and the **13,272 per-campaign outcome rows**
  (4,424 groups) are identical too.

**What that does and does not settle.** `f_environment.json` records
**4 CPUs, affinity 4, `OMP_NUM_THREADS` unset, `nthread` unset** —
identical on both runs. So this bounds **run-to-run** non-determinism at that
thread count to **zero**, and the 1.52× clock difference shows the bound
does not depend on the machine being equally loaded. It does **not** settle
sensitivity to a *different* thread count, which is what Phase 3's unrecorded
count would have been. Together with the exact reproduction, what is left is:
either Phase 3 fit at four threads too, or this fit is insensitive over the
range that matters. That is strictly more than the gate had, and it is the
evidence the thread-count question never had.

Run 1's rows are committed **because of this measurement**: a comparison
whose second half lives in a download folder is not re-derivable, and the
`centralized` cross-check section now re-derives all of it, the 0-columns-moved
included, from committed files. Those rows carry the mislabelled `seed`
column on purpose — 336 keys, not 1,008 — so the defect stays
inspectable.

##### 8. THE RESULT — fragmentation costs recall, and federation does not
close the gap

All at `total_10`, test, subset `all`, relative recall, per target and seed,
against the floor of **two campaigns** (0.0357 on that slice). Every figure
re-derived in the `centralized` cross-check section **before** it was quoted
here.

| Contrast | Mean | Cells positive | Clearing the floor | Range |
|---|---:|---:|---:|---|
| `centralized − union(isolated)` | **+0.308** | **12 of 12** | **12 of 12** | +0.22 to +0.42 |
| `centralized − union(fedavg)` | **+0.350** | **12 of 12** | **12 of 12** | +0.26 to +0.44 |

**FRAGMENTATION COSTS RECALL is met**, and met in the pre-registered
interval: **+0.22 to +0.42** was declared on 2026-12-01, and the measured
range is exactly that, 8.6× the floor at the mean. One model over every
transaction detects about **three campaigns in ten more** of what its oracle
can reach than eight institutions' pooled alerts do, at the same 10
false alarms a day across the panel and against the same ceiling — a
**pure detection difference**, since the denominators are measured equal on
this slice.

**FEDERATION CLOSES THE GAP is NOT met, and it fails in the direction that
matters.** The gap to fedavg (**+0.350**) is **wider** than the gap to
isolated (**+0.308**), so score averaging leaves the panel further from the
centralized model, not closer. Read with
[stage 4.2's result](#9-the-result--run-2026-12-04) — where fedavg's own
difference from isolated was **−0.0145** at this point, inside its floor
in all twelve cells — the two readings agree: averaging does not help, and
at the union it costs a little.

**FRAGMENTATION IS FREE and CENTRALIZED IS WORSE THAN THE UNION are both
excluded**, each by 12 of 12 floor-clearing cells of one sign.

**The f1-versus-budget asymmetry recurs, and still has no mechanism.** At
`f1` both gaps shrink — **+0.150** against isolated and **+0.105**
against fedavg — and the order **reverses**: fedavg closes *more* of the
gap at `f1` than at `total_10`. That is the same asymmetry stage 4.2 found and
[could not explain](#9-the-result--run-2026-12-04), where a threshold-stability
reading was tested against the full comparison and dropped. It appears again
here, in a different pair of arms, and nothing in this run explains it either.
It is **recorded as a description, not a finding**: an f1-chosen threshold and
a budget-chosen threshold are different detectors, the asymmetry is consistent
across two independent contrasts, and no mechanism survives the rows.

**What this result does not say.** It is one centralized model at **model
seed 0** — O1's comparator, chosen because every federated booster is
model seed 0 — against twelve fragmentations. The centralized side carries
`n_independent_runs = 1`, so its spread across the twelve cells is **zero by
construction** and every bit of variation in a difference is the union side's.
Twelve cells are twelve readings of one centralized measurement, not twelve
measurements, and `n_pairs = 1` on every row makes the median, min, max and
sign columns degenerate by construction rather than dispersion.

**The two `stress` slices are excluded from this reading** and reported
separately in [§3](#3-the-ceiling-it-is-measured-against-and-why-it-is-both-ceilings-at-once):
their arms divide by different ceilings, and those rows carry
`pure_detection_difference = False`.

#### Stage 4.5's control-group analysis — PRE-REGISTERED 2026-12-10, not run

**Why it exists, and it is not the contribution statement.** Stage 4.4's
headline is `centralized − union(isolated)` = **+0.308**. Centralized
trains on **9,111,385** rows and **7,070** positives; each institution trains
on its own view — **1,003 to 2,526** positives, mean **1,598**. Equal
ceilings rule out *structural* confounding: they do not rule out
**training-volume** confounding. As it stands the contrast cannot separate
*sees less* from *trained on less*, and that is the first question an
examiner asks.

##### 1. The instrument, and why it works by construction

**The hub control group separates them, and the mechanism is provable rather
than assumed.** A hub campaign — `FAN-IN`, `FAN-OUT`, `GATHER-SCATTER`
— is built around one central account, so **every one of its edges has
the hub as an endpoint**. The frozen visibility rule is *sender's institution
**or** receiver's institution* ([`views.visible_mask`](backend/src/fraudcamp/federation/views.py),
one implementation, nothing else in Phase 4 decides visibility). Therefore the
institution holding the hub account sees **100 % of that campaign's edges**,
at every visibility target, by construction — and it trained on the same
~1,598 positives as any other institution.

So on **hub** campaigns the visibility deficit is **zero** and the
training-volume deficit is the **full 1/8**. On **fragmentable** campaigns
both are present. Writing `G` for `centralized − union(isolated)` on a
group:

| Quantity | What it contains |
|---|---|
| `G_control` | everything that is **not** visibility: training volume, each institution's own threshold choice, the panel's budget share, extraction over a fragmented graph |
| `G_treatment` | the same, **plus** visibility |
| **`G_treatment − G_control`** | the **visibility-attributable** increment, with the common part differenced out |

It is a difference-in-differences, and the control is exactly the instrument
the design hoped for.

##### 2. What it does NOT establish, stated before it runs

* **`G_control` is not "the training-volume effect."** It is *the
  non-visibility arm difference*. The conclusion is therefore **"the cost is
  specific to visibility"** or **"it is not"** — never "the cost is
  visibility and not volume". A gap on the control says part of the +0.308 is
  not visibility; it does not say which part.
* **The panel budget is asymmetric across groups, and it cuts against the
  instrument.** At `total_10` each institution gets **1.25** alert clusters a
  day against centralized's 10. For a hub campaign only *one* institution can
  detect it, so the union's effective budget there is 1.25 against 10; for a
  fragmentable campaign several institutions can contribute. That inflates
  `G_control` and so **under-attributes** to visibility. The contrast is
  therefore pre-registered at **three** points: `total_10` (primary),
  `per_inst_10` (10 a day each, which removes the asymmetry) and `f1` (no
  budget at all).
* **Resolution is asymmetric too.** Control = `hub` + `unfragmentable`, per
  the frozen definition. On test that is **20** campaigns against the
  treatment's **36**, so the floors are **2/20 = 0.1000** and
  **2/36 = 0.0556** — the control's is nearly twice the treatment's. A
  difference of differences cannot be resolved finer than its coarsest term,
  so **the DiD's floor is two campaigns of the control group, 0.1000**. On
  `val` the control holds **7** campaigns, floor **0.2857**: reported as **not
  resolvable**, never as zero. `stress` has 36 control and 40 treatment
  (floors 0.0556 and 0.0500) and is the robustness read.
* **The metric is RAW campaign recall, not relative-to-ceiling.** The
  per-campaign oracle reach is **not committed** — the outcomes files
  carry the `normal` and `union` *model* tiers only, and
  `phase4_centralized_ceilings.csv` has no `group` column — so a
  per-group ceiling cannot be rendered from the artifacts. This costs nothing
  for a **difference of differences**, which needs no ceiling: both arms are
  measured over the same campaigns within a group. It does mean **no
  per-group level may be quoted as a share of reachable**, and the phase's
  own primary metric is unavailable per group without an oracle-only pass.
* **A second instrument exists and is weak.** Per-institution training
  positives vary across the twelve cells (1,003–2,526), and the mean is
  lowest at target **1.00** (1,430 against ~1,650 at the other three). If the
  shortfall were volume-driven the gap should track that. It is reported as a
  secondary check **with its weakness named**: the variation is small and
  **confounded with the visibility target itself**, which is the one thing it
  is supposed to be independent of.

##### 3. Scope

Test split primary, `stress` for robustness, `val` reported as not
resolvable. Twelve cells (4 targets × 3 seeds), L = 48, model seed 0,
raw campaign recall, `total_10` / `per_inst_10` / `f1`. **No new run and no
new model**: every input is a committed per-campaign outcomes file, so this
is a reading of `phase4_isolated_outcomes.csv`,
`phase4_centralized_outcomes.csv` and the `group` label that is already on
every row of both.

##### 4. Pre-registered outcomes — the damaging one first

Declared **2026-12-10, before the analysis is written**, because a control
computed after the headline is only legitimate if the result that would
undermine the headline was named first.

**(B) THE COST IS NOT SPECIFIC TO VISIBILITY — the outcome that damages
the headline.** `G_control` **above** its 0.1000 floor with a consistent
sign, and the DiD **at or below** 0.1000: the gap appears in both groups at a
similar size. Then **+0.308 cannot be attributed to fragmentation.** The
headline would become *the cost of running eight separate detectors*, of
which visibility is an unseparated part; the paper's framing and the
project's contribution statement would both have to change, and the
training-volume confound would be reported as unresolved rather than as
addressed. Named first, with its consequences, before any number exists.

**(A) THE COST IS VISIBILITY-SPECIFIC.** `G_treatment` above its 0.0556 floor
with a consistent sign, `G_control` **at or below** 0.1000, and the DiD
**above** 0.1000. The headline's interpretation survives, and the
contribution statement's topology split is earned rather than asserted.

**(C) NOT RESOLVABLE.** `G_control` inside its floor **and** the DiD inside
0.1000. Then 20 campaigns is too coarse to carry the instrument: nothing is
attributed in either direction and the confound is reported as a limitation
in its own right. **This is a real possibility and must not be read as (A)**
— "no gap on the control" and "no gap the control can see" are the
distinction this phase already separates everywhere else.

**(D) REVERSED.** `G_control` exceeds `G_treatment` beyond the floor. The
arms would differ **most** where visibility is complete, which points at
threshold selection or the budget asymmetry of §2 rather than at
visibility, and §2's `per_inst_10` and `f1` readings are what would tell
them apart.

##### 5. Mis-specification stops — no difference of any sign is reported until resolved

* **the groups do not partition the split's campaigns.** 36 + 19 + 1 = **56**
  on test, 40 + 35 + 1 = **76** on stress, 19 + 7 + 0 = **26** on val. A
  campaign in two groups or in none means `group` is not what the design
  says;
* **the hub holder does not see its whole hub campaign.** The instrument
  rests entirely on this. It is **provable** from the frozen `or` rule, so it
  is asserted as a **test on the real assignment** — for every hub-type
  campaign, the maximum over institutions of its visible edge share is
  **exactly 1.0** — and not taken on the strength of the argument above;
* **`unfragmentable` is a 1-campaign slice on test**, floor 2/1 = 2.0 against
  a range of 1.0, so **UNDECIDABLE on its own** by the existing rule. It
  enters the control group because the frozen definition puts it there, and
  the control is reported **both ways** — hub + unfragmentable (20) and
  hub alone (19) — so the verdict cannot turn on one campaign;
* **the two arms' campaign sets within a group differ.** Both must be over
  the same campaigns, or the DiD is a difference between populations;
* **any per-group figure is quoted before the cross-check covers it.** A
  `control_group` section is added first, as `centralized` and `comparison`
  were.

### The Phase 4 dry run on the 1% sample — done 2026-11-15

The whole chain from scratch on a laptop: 4.1 → 4.2 → 4.3a → 4.3b → 4.4 →
`compare-conditions`, four targets at seed 0, **2,609s**, exit **3**.
Committed as
[`docs/reference/phase4_chain_sample.{md,json}`](docs/reference/phase4_chain_sample.md)
and `phase4_compare_sample{,_headline}.csv`.

> **DEVELOPMENT ONLY.** The sample thins the background to 1%, so its positive
> rate is ~3.3% against the full data's 0.102%. Nothing here is a result. Its
> job was to prove the chain runs end to end, that the pairing rules hold on
> real rows, and that the report assembles — before anything is run on Kaggle.

**The two checks that had to hold, held across all four targets.**

| Check | Result |
|---|---|
| every per-institution condition shares every oracle ceiling | **max disagreement 0.0**, over 256 ceiling cells per condition |
| the union's ceiling equals the centralized ceiling | **difference 0.0**, over 32 comparisons |

The first is the measurable form of [the 4.3
result](#result-boundary-account-evidence-cannot-raise-an-institutions-ceiling):
sharing node features changes what a model knows, never which rows it has, so
no condition may move a ceiling. It is now confirmed on real rows across all
four conditions and all four targets, not only argued from the definitions.
The second is the stage 4.1 structural claim, holding on the sample as it does
on the full data and in Phase 3's committed record.

**Exit 3, for 12 F1 taus at the LOW edge of the grid.** Expected on the
sample and not a defect: at a ~3.3% positive rate the most sensitive threshold
on the grid can genuinely be the best one, which is why the sample runners
record a low edge and the full-data runner refuses to. On the full data the
same event is a **stop condition**.

**Cost, measured in one process over four cells — the number the Kaggle plan
is sized from.**

| Step | Total, 4 cells | Ratio | Per-cell spread |
|---|---:|---:|---:|
| `evaluate-isolated` | 574.6s | 1.00 | 112.7 – 173.6s |
| `evaluate-fedavg` | 698.0s | **1.21** | 1.09 – 1.48× |
| `evaluate-evidence` (4.3a) | 488.9s | **0.85** | 0.58 – 1.19× |
| `evaluate-evidence` (4.3b) | 608.5s | **1.06** | 0.79 – 1.33× |
| `train-evidence` (all 8) | 110.7s | **1.46** vs isolated training | 27.1 – 28.3s |
| `evaluate-centralized` | 24.3s | — | one run, replicated |

**No condition is meaningfully more expensive than `isolated`.** All four
evaluation ratios fall between 0.85 and 1.21, inside a per-cell spread of
about ±40% that swamps the differences between them. `fedavg` applies eight
boosters instead of one and still costs 1.21×, because **featurisation
dominates and is shared** — the raw features of a view do not depend on which
booster scores next, so they are built once and the eight scalers applied to
them. That is what makes the full-data plan affordable rather than eight times
over budget.

#### The chain re-run after the policy change — 2026-11-16

The whole chain was run again from scratch on the sample after the low-edge
policy change and the `f1_best_value` / `f1_degenerate` addition, to check the
new columns reach every report rather than only the one they are computed in.

| | |
|---|---|
| ceilings agree across all four conditions | **max disagreement 0.0**, 256 ceiling cells each |
| union ceiling equals centralized ceiling | **0.0**, 32 comparisons |
| F1 taus at the low edge | **12**, the same as before — expected on the sample |
| files written | 37, all four conditions plus the comparison |
| `f1_best_value` present on | institutions, taus, summary, pooled, union **and** comparison rows |

**The sample cannot exercise the degenerate regime, and that is worth saying.**
Its `f1_best_value` ranges **0.074 – 0.588** across all 32 institution-cells,
so `f1_degenerate` is false everywhere and every pooled row reads
`n_f1_degenerate = 0 of 8`. At a ~3.3% positive rate every institution has a
real maximum to find. So this run checks the **plumbing** and nothing about
the regime the flag exists for — the first real test of it is session C1, at
target 1.0 on the full data. The flat-curve path is exercised by a unit test
instead, on a fixture whose campaign F1 is 0.0 at every tau.

**Its timings are NOT usable, and the committed cost figures stay the
2026-11-15 run's.** This re-run finished in 1,311s against the first run's
2,609s, and its within-run ratios came out 1.09 / 1.02 / 1.12 / 1.10 against
1.21 / 0.85 / 1.06 / 1.46. The reason is mundane and disqualifying: **the
backend test suite was run twice while this chain was in flight**, so the
steps that overlapped it were not competing for the machine on equal terms,
which is the one condition that makes a within-run ratio comparable at all.
The correctness checks above do not depend on timing and stand; the cost table
below is the 2026-11-15 measurement, and sessions D-J remain sized from it.
*A second reading of the same ratios would be worth having — it is the kind of
figure that should not rest on one run — but it has to be measured on an idle
machine, and this was not one.*

**And the re-run found a defect worth more than the run cost.** The
cross-check verifier reported four FAILs — the four cost ratios — against this
contaminated run, while the committed figures those claims describe were
untouched. The cause: `verify_phase4_crosscheck.py` read
`backend/artifacts/phase4_dev/phase4_chain.json`, a **regenerable development
artifact**, for figures the cross-check document sources from the **committed**
`docs/reference/phase4_chain_sample.json`. So any later local run could make a
committed figure pass or fail for reasons that had nothing to do with the
evidence it rests on — in the other direction, a drifted committed figure
could have been masked by a fresh local run that happened to agree. It now
reads the committed payload first and the local artifact only as a fallback,
and the verifier was back to **77 passed, 0 failed, 10 skipped** — its count at that date; it is **258 passed, 0 failed, 0 skipped** now.

*These replaced a first set of ratios taken from a single cell — 1.41 / 1.15 /
0.44 / 4.2 — every one of which was wrong. The one-cell `train-evidence`
figure had the cold boundary-account pass inside it (58.8s against 27-28s for
every later cell), and the one-cell `fedavg` was measured under different
machine load: the same cell timed 173s and 228s in two runs, a 25% spread from
load alone. Correcting them cut session G's estimate from 7-11 h to 3-4 h.
Only ratios measured in one process transfer, and even those carry ±40% per
cell, which is why every Kaggle session prints a CALIBRATION line and the
runbook says to act on that instead.*

### The live detection panel — implemented 2026-11-15

A presentation panel at `/live` in the frontend: one detection window, scored
**on the spot**, **both ways at once**.

**What it does.** The viewer picks a detection window (directly, or via the
demo campaign, which offers the windows its own transactions fall in) and an
institution. That one view is then scored twice, in parallel, and both results
are displayed together:

* **`own`** — that institution's own stage 4.1 booster, alone;
* **`averaged`** — the same view scored by all K boosters with their scores
  averaged, which is the stage 4.2 rule from D2.

On every change the backend recomputes, for each mode, the flagged edges, the
clusters, each cluster's classification, whether one matches the demo
campaign, its **purity** and **coverage**, the **lead time** against the
campaign's deadline, and the **alert count**. A six-row comparison table puts
the two modes in adjacent columns and marks every row where they disagree.

> **Presentation rebuilt 2026-11-16, after the panel proved undemonstrable.**
> It opened on window 0 / institution 0 — `2022-09-06 18:00:00`, I0, a window
> holding **one** campaign edge, which both modes miss — so the first thing on
> screen was *missed / 0% / 0% / no lead time*, and the page led with its own
> audit trail rather than with the thing it demonstrates. Four changes, all
> presentation and none touching a quantity:
>
> 1. **It opens where the modes differ.** The default is the first entry of
>    the bundle's own `suggested_settings`, resolved to a window index at
>    render time — no timestamp is hard-coded, so rebuilding the bundle moves
>    the default with it. On the current bundle that is
>    `2022-09-08 06:00:00`, I4. When a bundle offers no such setting the page
>    says so in the Input card instead of opening silently on a dead window.
> 2. **Both modes at once**, replacing the toggle: six rows (flagged edges,
>    alerts, demo campaign, best purity, best coverage, lead time) across two
>    labelled columns, differing rows marked `differs`, "found" coloured as a
>    hit. Nobody has to flip anything or remember a previous number.
> 3. **The apparatus is collapsed, not deleted** — the selection rule, the
>    rank-of-candidates provenance and the how-to-read notes moved into
>    `<details>`. What *qualifies* a claim stays visible: the 1%-sample
>    development warning, the "not a representative result" heading and
>    disclaimer, and the four-way outcome count.
> 4. **The cluster tables lead with the match** — matched clusters first,
>    then at most three others, then "Show all N" behind a disclosure. At the
>    demo setting that is 37 rows reduced to 7, with every one of them still
>    reachable.
>
> At the opening setting the two columns read: flagged 138 vs 158, alerts 17
> vs 20, demo campaign **missed vs found**, purity 0% vs 100%, coverage 0% vs
> 14%, lead time *not detected* vs **66.0 h before the deadline**.
>
> **And when the viewer moves off a listed setting**, an inline note above the
> comparison says so: *"At this setting the two modes agree on the outcome —
> neither finds the campaign. That is the common case: neither does in 58 of
> 64 settings offered here,"* with a one-click link back. The note is
> triggered by list membership but **worded from the two runs on screen** — it
> reports which way they agree and only appears when they do, so it can never
> contradict the `differs` markers in the table beneath it, which may still be
> set on the edge and alert counts. Its counts come from the manifest's
> `setting_outcomes`, not from the page.

**It is the research path, not a second implementation.** Clusters come from
`evaluation.clusters.extract_clusters`, the classification from
`classify_cluster`, and the match decision together with purity and coverage
from one new function, `clusters.cluster_match_detail`, which
`cluster_hits_campaign` now delegates to — so a cluster the panel shows as 60%
pure cannot be one the frozen rule counted as a hit at some other threshold.
The frontend formats; it computes no research metric.

**The API's no-raw-data rule still holds.** `/demo/*` is the one router that
computes rather than serves, and it reads only the bundle
`scripts/make_demo_bundle.py` writes — the offered windows' transactions, the
ground truth the matching rule needs, the account → institution map, and the
eight boosters. It never opens the dataset. With no bundle installed it 404s
with the command to build one and the page shows an **empty state**; the
aggregate section reports its own absence rather than erroring, because that
section must ship whether or not the numbers exist.

**What is cached and what is live.** The **featurised windows** are cached per
`(detection time, institution)`, four at a time, so a toggle flip costs the
scalers, the predict calls and the connected components. Nothing is replayed:
flipping really re-scores the view with a different set of boosters. Every
response carries its own `latency_ms` breakdown — featurise (and whether it
was cached), predict, clusters, total — and the panel prints it, flagging
anything over the 5 s target in the page itself rather than in a note
somewhere else.

#### Measured latency, and what to precompute if it stops being enough

Measured on the 1% sample bundle, campaign 214, through the real endpoint:

| What | Featurise | Predict | Clusters | Total |
|---|---:|---:|---:|---:|
| **first touch** of a `(window, institution)` | 134 ms | 10 ms | 2 ms | **~150 ms** |
| **toggle flip**, cache warm, `own` (1 model) | 0 ms | 10.5 ms | 1.7 ms | **~70 ms** |
| **toggle flip**, cache warm, `averaged` (8 models) | 0 ms | 48 ms | 1.6 ms | **~125 ms** |

So a flip costs **70-130 ms**, roughly forty times under the 5 s target, and
`averaged` costs about 4.5x `own` in predict alone — eight boosters instead of
one, over featurisation that is already done.

**On a full-data bundle this will be slower and the first touch is the risk.**
A full 48h window holds ~1M transactions against the sample's ~20k, so
featurisation and prediction scale roughly with it: the first touch of a window
could plausibly reach **5-10 s**, while the warm flip — the thing a viewer
actually waits for — should stay near **0.5-2.5 s**. The flip is safe; the
first click on a new window is not.

**If it stops being enough, precompute in this order.** (1) **Pre-warm the
cache at startup** for every offered `(window, institution)` — there are at
most `8 x 8 = 64` and they are known from the manifest, so the panel would
never pay a first touch during a presentation. This is the obvious fix and
needs no new definition. (2) Raise `MAX_CACHED_VIEWS` from 4 so a presenter
flipping between several windows does not evict. (3) Only if those are not
enough: cache the per-model **scores** rather than the features, which makes a
flip pure connected components (~2 ms) — at the cost that the predicts are no
longer live, so it would have to be said plainly on the page.

#### What the panel shows on the sample bundle, counted honestly

The bundle script scans every offered `(window, institution)` and records the
outcomes, so the panel is not read off its favourable cases. On the sample, for
campaign 214 at `total_10`, over **64** settings:

| Outcome | Settings |
|---|---:|
| neither mode finds the campaign | 58 |
| both modes find it | 4 |
| **averaging finds it, the own model misses it** | **2** |
| the own model finds it, averaging misses it | **0** |

The two in bold are what the panel is for — at `2022-09-08 06:00` and
`12:00`, institution 4 misses campaign 214 with its own model and finds it,
66 and 60 hours before the deadline, once the other seven institutions'
models are averaged in. Both are listed on the page as one-click settings.
Averaging never *lost* a detection here, but it gained one in 2 of 64
settings, on one campaign, on the sample: that is a demonstration of a
mechanism and not a measurement of its size.

**What to download for it.** Only the **8 boosters of one `(target, seed)`**,
not all 96: the directories `models/isolated/t100_s0_i0` … `_i7` from session
A's output. At the full data's ~1.8 MB per booster that is **about 14 MB**,
against ~170 MB for the whole set. The windows parquet is built locally from
the dataset and is small — the bundle's manifest records both sizes as
`models_mb` and the script prints them.

#### The demo campaign is chosen by a stated rule

Recorded in the bundle's manifest, shown on the page, and applied in this
order:

1. candidates are the **test-split** campaigns with `eval_ok` and at least
   `MATCH_MIN_ACCOUNTS` accounts — fewer cannot be matched by the frozen rule
   even in principle;
2. rank by the **number of distinct institutions holding the campaign's
   accounts**, descending, then `campaign_id` ascending;
3. take the first one the **centralized oracle detects** within the split's
   horizon at L = 48 — a campaign no detector could reach would demonstrate
   nothing;
4. record the chosen rank, and every candidate skipped, with why.

> **It was chosen to illustrate the mechanism. It is not a representative
> result and must not be described as one.** Step 2 deliberately picks the
> campaign most spread across institutions, because the point the panel makes
> is that no single institution sees a whole campaign. That is selection *for*
> the mechanism. How often the mechanism holds is the aggregate table, which
> the panel shows directly beneath it and without which the panel does not
> ship.

The aggregate table is read from the Phase 4 comparison artifact — each arm's
recall relative to its **own** ceiling with the number of campaigns behind it
— and never recomputed in the panel. Rows whose difference is smaller than the
model-seed floor are marked *inside noise*, so a viewer cannot read a
0.02 difference as an effect.

### Reference visibility digests

The visibility search is seeded, so the same commit and environment must
produce byte-identical files. These are the reference digests; any future run
that disagrees means something has become order-dependent again, and the
`test_determinism.py` suite should be the first place to look.

| File | SHA-256 |
|---|---|
| `visibility/seed_0.parquet` | `8953a9d77bf694e72e18fada8bd3065dfc06b4b1589e327dee6901c8adb9b0ff` |
| `visibility/seed_1.parquet` | `36a322ad1cfc9eadd2a4c554a9497a11ac4c9aa6936071b76acc1dc87ff56204` |
| `visibility/seed_2.parquet` | `d5d519ecb24001f853de2eaee2928813dda308fb5a96894d2d98bd0ca3eaed16` |
| `visibility/seed_3.parquet` | `f56ad7e33736a9824630f472a4fd090625e24194083bfde19a0ef27fcf3643bc` |
| `visibility/seed_4.parquet` | `df3139abbc850b46ecf2d499b31d55f47bffdb05ab53fc8bbdac29cd9d5ac63a` |

**Environment these were produced in** (digests are only comparable within
it, since a different pyarrow could change the bytes without changing the
data): Kaggle, commit `55b645e`, Python 3.13.15, pandas 2.3.3. Confirmed
across 2 independent sessions and 3 separate pipeline processes, all
byte-identical.

The copy installed in `backend/artifacts/` was verified against these
digests on 2026-10-09, before installation and again afterwards, so the
local artifacts are known to be the deterministic ones.
Machine-readable copy: `docs/reference/visibility_hashes_session1.json`. Regenerate
and re-compare with `backend/scripts/kaggle/run_on_kaggle.md` §5b.

Note on "eval_ok fragmentable = 152": this is the **topology** count —
`eval_ok` campaigns with a non-hub `base_type`, i.e. the `reassignable`
column — counted *before* the `"unfragmentable"` relabel, which is how the
reference notebook counted it (cell `b7e46dec`, which has no relabel step).
After the floor run relabels some of them, the three-valued `group` column
shows fewer `fragmentable`; the set of campaigns actually reassigned is
unchanged. `scripts/run_pipeline.py` prints both.

## Repository structure

```
project-root/
  README.md                        this document
  CLAUDE.md                        short pointer + update rule + core rules
  .gitignore                       data/, artifacts/ contents, node_modules, .venv, __pycache__, .env
  docs/
    PROJECT_OVERVIEW.md           readable summary of the whole project + improvement roadmap
    demo_checklist.html           standalone run sheet for a live demo: cold-start commands
                                    with the output each one prints, an 11-step browser
                                    checklist with the expected value and a rough duration at
                                    each step, the live panel's expected two-column output,
                                    where every number on screen comes from, and a 10-row "if
                                    something goes wrong" table. No dependencies, no network,
                                    opens from the filesystem
    reference/
      01_data_verification.ipynb   read-only: verified Kaggle exploration behind every definition above
      verify_report.md             stage 3.0 Kaggle run: all 24 regression numbers
      regression_actuals.json      the same, machine-readable
      visibility_hashes_session1.json  reference digests, session 1
      visibility_hashes.json       the same digests, third independent session (identical)
      pipeline_report.md           full-data pipeline run, commit eacb6d3
      features_smoke.{md,csv,json} window sizes, feature dims, GPU estimates
      features_smoke_scan_full.csv every usable detection time, scanned
      evaluate_scorers.{md,csv,json}  oracle vs random on the full data
      evaluate_scorers_tau_curve.csv  precision/recall/FA per tau
      oracle_diagnose.{md,csv,json}   every oracle miss, diagnosed, + the paired comparison
      train_baseline.{md,csv,json}    stage 3.3: 20 boosters, windows, feature importance
      train_baseline_windows.csv      per training window: edges, positives, class weight
      train_baseline_importance.csv   gain by feature, one seed per variant
      evaluate_baseline.{md,csv,json} stage 3.3 results: every subset, seed and lookback
      evaluate_baseline_across_seeds.csv  mean/min/max/sd over the five seeds
      evaluate_baseline_paired.csv    model vs ceiling, lookbacks, and the format ablation
      evaluate_baseline_tau_curve.csv per-tau precision/recall/F1 and the seconds each cost
      evaluate_baseline_budgets.csv   recall and lead time at 10/50/100 false alarms a day
      evaluate_baseline_operating.csv recall vs false alarms, for plotting
      gpu_check.{md,json}             stage 3.4.0: GPU, RAM, PyG install, GINEConv smoke test
      gpu_probe_windows.{md,json}     stage 3.4.1: real windows through the real model
      train_gnn.{md,csv,json}         stage 3.4.3: the trained GNN, epochs, memory, determinism
      evaluate_gnn.{md,csv,json}      stage 3.4.3 quick check: one GNN, L = 24, seed 0
      evaluate_gnn_paired.csv         that model against the ceiling, paired
      evaluate_gnn_tau_curve.csv      its per-tau precision/recall/F1 on validation
      evaluate_gnn_inference.csv      measured featurise and forward cost per edge
      evaluate_gnn_partial.csv        the partial report, written per configuration
      --- stage 3.4.4, the full run (2026-11-14) ---
      evaluate_outcomes.csv           XGBoost: one row per campaign per operating point
      evaluate_gnn_outcomes.csv       the GNN: the same, and what compare-models pairs on
      evaluate_clusters.csv           XGBoost false-alarm cluster sizes per operating point
      evaluate_gnn_clusters.csv       the GNN: the same
      evaluate_edge_metrics.csv       XGBoost edge-level average precision per window set
      evaluate_gnn_edge_metrics.csv   the GNN: the same
      evaluate_gnn_budgets.csv        GNN recall and lead time at 10/50/100 alarms a day
      evaluate_gnn_operating.csv      GNN recall vs false alarms, for plotting
      compare_models.{md,json}        stage 3.4.5: the direct GNN-vs-XGBoost gate report
      compare_models_paired.csv       earliness, paired per seed and operating point
      compare_models_coverage.csv     which campaigns each model finds that the other misses
      compare_models_edge_ap.csv      edge ranking compared: where the GNN is and is not behind
      compare_models_clusters.csv     false-alarm cluster shape: the extraction mechanism
      --- phase 4 stage 4.1, session A (2026-11-15) ---
      train_isolated.{md,csv,json}    the 96 isolated boosters: rows, positives, class weights, tiers, timing
      phase4_unprompted_decisions.md  every Phase 4 choice D1-D6 did not cover, with the alternative rejected
      phase4_crosscheck.md            every Phase 4 figure in the README, its source row, and the one command that reproduces it
      phase4_chain_sample.{md,json}   the Phase 4 dry run on the 1% sample, DEVELOPMENT ONLY: evidence the chain runs end to end and its checks hold
      phase4_compare_sample.csv       every paired contrast from that dry run, with its denominators and seed-noise flags (sample, not a result)
      phase4_compare_sample_headline.csv  the primary-point view of the same
      phase4_chain_sample_wall_calibration.csv  the four (step wall, summed eval_seconds) pairs behind the 1.058-1.074 calibration: DEVELOPMENT ONLY, and the only evidence any derived per-cell wall figure rests on
      --- phase 4 stage 4.1, session C1 (2026-11-18): the gate evidence ---
      phase4_isolated_c1_t100_s2.{md,json}  the one cell C1 evaluated, and the validation tau curves behind outcome (a)
      phase4_isolated_c1_t100_s2_taus.csv   the chosen taus, f1_best_value and f1_degenerate per institution
      phase4_isolated_c1_t100_s2_ceilings.csv  the per-institution oracle ceilings - institution 2's val ceiling of 0 is the whole 2026-11-18 decision
      phase4_isolated_c1_t100_s2_{institutions,summary,pooled,union,outcomes}.csv  the rest of the cell, as written
      (session-scoped on purpose: C3's report over all twelve cells takes the plain phase4_isolated.* names)
      --- phase 4 stage 4.1, session C2 (2026-11-18): targets 0.75 and 0.50, all three seeds ---
      phase4_isolated_c2.{md,json}    the six cells C2 evaluated, their timings, and an empty tau_at_grid_edge - the evidence for exit 0
      phase4_isolated_c2_taus.csv     48 institution-cells with no degenerate curve and no edge tau: F1 taus 0.9-0.995, f1_best_value 0.0317-0.3226
      phase4_isolated_c2_union.csv    the union at 0.75 and 0.50, where the F1 point costs 39-87 false alarms a day against 2,119 at target 1.0
      phase4_isolated_c2_{institutions,ceilings,summary,pooled,outcomes}.csv  the rest of the six cells, as written
      (session-scoped for the same reason C1's are)
      --- phase 4 stage 4.1, session C3 (2026-11-28): THE result, over all twelve cells ---
      phase4_isolated.{md,json}       the stage 4.1 result: twelve cells, nine reloaded and three evaluated in session, and the three edge taus behind exit 3
      phase4_isolated_taus.csv        672 rows - 96 institution-cells x 7 operating points - every chosen tau, f1_best_value, f1_degenerate and exclusion reason
      phase4_isolated_pooled.csv      the two pooled numbers per cell, point and split, each row carrying its own panel denominator
      phase4_isolated_union.csv       the union per cell and point, with summed_false_alarms_per_day beside every F1 number
      phase4_isolated_outcomes.csv    119,132 rows: which campaign each institution detected at each tau, an exact superset of C1's and C2's
      phase4_isolated_{institutions,ceilings,summary}.csv  the rest of the twelve cells, as written
      (the plain names, which is why C1's and C2's are session-scoped. Only phase4_isolated_complete.tar.gz
       is gitignored, and only because it bundles the nine files above; see the Decision log, 2026-11-28)
      --- phase 4 stage 4.2, session D1 (2026-11-30): targets 1.0 and 0.75, all three seeds ---
      phase4_fedavg_d1.{md,json}      the six cells D1 evaluated, their per-cell seconds, and a tau_at_grid_edge of exactly two - the same two 4.1 excluded
      phase4_fedavg_d1_institutions.csv  48 institution-cells: eval_seconds per institution (the fedavg/isolated cost ratio is measured from this file and 4.1's), chosen tau, f1_best_value, f1_degenerate
      phase4_fedavg_d1_ceilings.csv   576 ceiling rows, every one identical to 4.1's for the same cell - the measurable form of "averaging scores cannot change what an institution can see"
      phase4_fedavg_d1_taus.csv       the chosen taus: none below 0.4, so the grid floor and its second point are never selected
      phase4_fedavg_d1_{summary,pooled,union,outcomes}.csv  the rest of the six cells, as written
      (session-scoped for the same reason C1's and C2's are, and SUPERSEDED since 2026-12-04 by the
       twelve-cell report below, which carries all 4,032 of these rows verbatim. Kept as the record of
       what D1 itself produced. Only phase4_fedavg_d1.tar.gz is gitignored, as 4.1's bundle is)
      --- phase 4 stage 4.2, session D2 (2026-12-04): THE result, over all twelve cells ---
      phase4_fedavg.{md,json}         the stage 4.2 result: twelve cells, six reloaded from D1 and six evaluated in
                                        session, and the two edge taus behind exit 3 - both of them D1's, by reload
      phase4_fedavg_taus.csv          672 rows - 96 institution-cells x 7 operating points - every chosen tau,
                                        f1_best_value, f1_degenerate and exclusion reason
      phase4_fedavg_summary.csv       8,064 rows, an exact superset of phase4_fedavg_d1_summary.csv: all 4,032 of
                                        D1's matched 1:1 with no column differing anywhere
      phase4_fedavg_pooled.csv        the two pooled numbers per cell, point and split, each carrying its own panel
                                        denominator
      phase4_fedavg_union.csv         the union per cell and point, with summed_false_alarms_per_day beside every
                                        F1 number
      phase4_fedavg_outcomes.csv      23 MB: which campaign each institution detected at each tau, the per-campaign
                                        evidence for 4.2 as phase4_isolated_outcomes.csv is for 4.1
      phase4_fedavg_{institutions,ceilings}.csv  the rest of the twelve cells, as written
      --- phase 4 THE COMPARISON: 4.2 against 4.1, and 4.4 against both (re-written by session F) ---
      phase4_compare.csv              7,728 paired differences over four (contrast, unit) families: 4.2 - 4.1 per
                                        institution and at the union, and centralized against each arm's union.
                                        Seven points, three splits, four subsets, each row with its resolution
                                        floor, its floor verdict and (since 2026-12-07) whether its two sides
                                        divided by the same ceiling and averaged over the same campaigns
      phase4_compare_headline.csv     96 rows, the primary-point view: f1 and total_10, test, subset all, relative
      phase4_compare.{json,md}        the checks that had to hold before any difference was read, the provenance
                                        counts, and the contrasts listed as skipped (4.3's four)
      (the plain names, which is why D1's are session-scoped. Only phase4_fedavg_d2.tar.gz is gitignored,
       and only because it bundles D2's thirteen files)
      --- phase 4 stage 4.4, session F (2026-12-06): the centralized arm, DONE on the second attempt ---
      phase4_centralized.{md,json}    the stage 4.4 result: one booster REFIT in session, one detection run
                                        replicated over twelve cells, the reproduction check against Phase 3, and
                                        the pairing-key audit the first attempt stopped for the want of
      phase4_centralized_summary.csv  1,008 rows on 1,008 distinct pairing keys, every one carrying
                                        replicated_from_model_seed and n_independent_runs = 1
      phase4_centralized_taus.csv     84 rows: the f1 tau is 0.99 at every cell, interior to the grid
      phase4_centralized_ceilings.csv the 12 (split, subset) ceilings - equal to 4.1's union on val and test, and
                                        56 of 76 against the union's 57 on stress (see 4.4 section 3)
      phase4_centralized_outcomes.csv 13,272 rows: which campaign the centralized model detected at each tau
      f_environment.json              what the REFIT ran under: xgboost 3.4.1 against Phase 3's recorded 3.4.1,
                                        numpy and pandas (which Phase 3 did not record), 4 CPUs and the realised
                                        thread count, and the memory headroom against the 15,907 MB matrix peak.
                                        The reproduction gate is only interpretable beside it
      phase4_centralized_run1_*.csv, phase4_centralized_run1.json, f_environment_run1.json
                                      run 1's own rows and environment. Committed for ONE reason: the refit's
                                        determinism is a comparison between two runs, and a measurement whose
                                        second half lives in a download folder is not re-derivable. They carry
                                        the mislabelled seed column run 1 stopped on - 336 keys, not 1,008 - so
                                        the defect stays inspectable. Superseded by the plain names above
      (only phase4_centralized_f.tar.gz is gitignored, and only because it bundles the files above)
  backend/
    requirements.txt               Python dependencies: pandas, numpy, pyarrow, pyyaml, pytest, fastapi, uvicorn, pydantic
    pyproject.toml                 setuptools packaging for `fraudcamp` (src/ layout) + pytest `fulldata` marker
    configs/
      local.yaml                  paths for the downloaded sample
      kaggle.yaml                 paths for the full dataset on Kaggle
    src/fraudcamp/
      __init__.py
      constants.py                all frozen definitions, single source of truth for pipeline + API
      load_data.py                CSV loading, account IDs, cutoff split
      campaigns.py                pattern parsing, matching, campaign table
      splits.py                   train/val/test/stress, hub/fragmentable/unfragmentable groups, shared accounts
      institutions.py             bank -> institution volume-balanced assignment
      visibility.py               visibility targets, local search, conflict resolution, bins
      pipeline.py                 end-to-end orchestration shared by the runner and the exporter
      export.py                   writes backend/artifacts/
      regression.py               the full-data expected numbers + actual/expected comparison
      windows.py                  detection-time grid, causal window slicing, detection-time splits
      features.py                 edge + node features, training-only vocabularies and scaler
      models/
        __init__.py               the Phase 3 baselines
        xgb_baseline.py           stage 3.3: the non-graph control (no tau, no campaign knowledge)
        gnn.py                    stage 3.4: GINEConv edge classification, full-batch, resumable
      federation/
        __init__.py               Phase 4: the public federation API
        views.py                  stage 4.0: per-institution views of every window,
                                    boundary accounts, and the per-institution
                                    training-load report
      evaluation/
        __init__.py               the public evaluation API
        clusters.py               extraction, the matching rule, outcome classification
        evaluate.py               the detection-time loop, lead time, metrics, bootstrap CIs,
                                    per-campaign records, cluster-size distributions
        edge_metrics.py           edge-level average precision: the diagnostic, and the GNN's
                                    early-stopping metric, one definition for both
        compare.py                two detectors compared directly from their saved records
        scorers.py                the oracle and random sanity scorers
        diagnose.py               why the oracle misses a campaign; what its false alarms are
    app/
      __init__.py                 puts src/ on sys.path so the app can import fraudcamp uninstalled
      main.py                     create_app(): FastAPI app, CORS, router registration, artifact load
      schemas.py                  pydantic response models for every endpoint
      routers/
        meta.py                   /health, /summary, /methodology
        campaigns.py              /campaigns (filter, sort, search, paginate), /campaigns/{id}
        visibility.py             /campaigns/{id}/visibility, /visibility/distribution
        results.py                /results/summary, /results/detections (404 until Phase 5)
      services/
        artifacts.py              ArtifactStore: loads+caches artifacts, guarded accessors, JSON coercion
        methodology.py            frozen definitions as structured JSON, values read from constants
    scripts/
      make_sample.py              run ON KAGGLE: all pattern txns + random 1% of the rest, seed 42
      make_demo_data.py           seeded SYNTHETIC dev dataset (not the research sample)
      run_sanity_scorers.py       runs the oracle and random scorers through the real evaluation code
      run_xgb_baseline.py         stage 3.3 locally on the 1% sample: train, tau, evaluate, paired
      run_institution_split.py    stage 4.0: per-institution training rows and positives at
                                    every (seed, target), + the visibility cross-check
      run_structural_ceiling.py   evidence for the 4.1 proposal: the per-institution STRUCTURAL
                                    ceiling (upper bound on its oracle ceiling), and the union
      run_isolated.py             stage 4.1 locally on the 1% sample: the isolated condition
                                    end to end, per institution and pooled two ways
      run_institution_composition.py  why institution 0 is not like the other seven: bank
                                    composition per institution, and campaign accounts
                                    owned against campaign accounts visible
      run_pipeline.py             runs the pipeline end to end; prints every Verified-numbers value; --export writes artifacts
      verify_phase4_crosscheck.py  re-derives every committed Phase 4 figure from its source file
      verify_phase4_crosscheck_manifest.txt  the expected check NAMES, by section, that the
                                    script above compares every run against: a check that
                                    vanishes is a FAIL, not a smaller total
      verify_f1_backfill.py       the evidence that session B's two cells need no re-run
      kaggle/
        run_on_kaggle.md          the exact notebook cells for running this repo on Kaggle
        kaggle_runner.py          verify / pipeline / features-smoke / evaluate-scorers /
                                  oracle-diagnose / make-sample / train / evaluate /
                                  gpu-check / gpu-probe-windows / train-gnn / evaluate-gnn /
                                  compare-models
        d2/                       session D2's cells as files, not pasted text (2026-11-30).
                                    The notebook runs each as one subprocess.run([...],
                                    check=True), so a failure stops the session
          paths.py                REPO / OUT / INPUT / REF, defaulting to the Kaggle paths the
                                    cells used inline, overridable by PHASE4_* so a cell can be
                                    run against a local checkout
          d2c_inputs.py           A's 96 boosters, the 48 D2 scores, D1's six staged cells
          d2d_preflight.py        the frozen scope, 4.2's three adds, the floor as a function
          d2d2_featurisation.py   the fast-path hard stop and its fragmentation report
          d2e_signals.py          the pre-registered signals and the comparison specification
          d2f_cells.py            the six cells and the twelve-cell report; exit 3 expected
          d2g_soundness.py        1,152 ceiling rows, the exclusion set, degeneracy
          d2h_compare.py          compare-conditions - the only 4.2 - 4.1 difference
          d2i_headline.py         the headline table and its provenance
        f/                        session F's cells, same shape (2026-12-04; RUN twice, 2026-12-06)
          paths.py                a deliberate copy of d2/paths.py: d2/'s files are the record of a
                                    run that happened and are not edited to share a module
          fc_inputs.py            D2's twelve-cell report, and the 4.1 arm pinned by sha256
          fd_preflight.py         D2d's scope and floor verbatim, plus O1's policy, the k = 1
                                    budget identity, and the reproduction gate's two numbers
          fd2_environment.py      THE ENVIRONMENT GATE: xgboost's version against Phase 3's record
                                    before anything is fit, the thread count recorded for the first
                                    time, and a memory stop for the 15,907 MB matrix
          fe_signals.py           the pre-registered signals and the comparison specification
          ff_centralized.py       the refit and the detection run, with a calibration line
          fg_soundness.py         the reproduction gate and five more stops
          fh_compare.py           compare-conditions, with the centralized arm present
          fi_headline.py          the headline, and a check that 4.2's contrasts did not move
    tests/
      conftest.py                 src/ on sys.path, the `mini_dataset` synthetic-dataset fixture, and
                                    the dependency guard: a package declared in requirements.txt but not
                                    installed fails the run (exit 4) instead of letting its suites skip,
                                    plus a per-reason breakdown of every skip the run took
      test_load_data.py           leading-zero banks, account IDs, timestamp parsing, cutoff
      test_campaigns.py           pattern parsing, base_type normalization, matching, eval_ok
      test_splits.py              split boundaries, hub/fragmentable, unfragmentable, shared accounts
      test_institutions.py        volume-balanced assignment, determinism, natural institution lookup
      test_visibility.py          visibility_of, local search, conflict resolution, bins
      test_pipeline.py            end-to-end build() on the synthetic dataset; determinism; reassignable set
      test_export.py              every artifact's shape, contents, determinism, empty results/
      test_api.py                 every endpoint via TestClient against a real exported fixture artifact set
      test_determinism.py         cross-process reproducibility: subprocess runs under differing PYTHONHASHSEED
      test_windows.py             detection-time grid, splits, strict causal window bounds
      test_evaluation_rules.py    the three frozen evaluation rules + their violation checks
      test_evaluation.py          extraction, matching, outcomes, lead time, metrics, bootstrap CIs
      test_tau_and_budgets.py     the deterministic tau tie-break and the alert budgets
      test_oracle_diagnose.py     the four oracle-miss reasons, each on a hand-built case
      test_compare_models.py      the saved records, the round trip, the direct comparison,
                                    edge-level AP, false-alarm cluster shape
      test_paired_comparison.py   the paired lead-time method, incl. the misleading-medians case
      test_xgb_baseline.py        the baseline: rule 3, score alignment, identity, save/load
      test_gnn.py                 the GNN: causality, identity, log1p, the loss, resumability
      test_federation_views.py    stage 4.0: a view is exactly what an institution sees,
                                    the views cover everything, and they reproduce the
                                    recorded achieved visibility
      test_federation_isolated.py stage 4.1: the mask lives in the scorer, the ground truth
                                    stays global, each institution's own ceiling, the union
                                    (earliest wins, deduplicated), the two pooled means
      test_features.py            feature shapes + the leakage properties (future, labels, identity)
      test_fulldata.py            @pytest.mark.fulldata, one test per regression number; skip if no data
    data/                         gitignored: raw/, sample/, processed/
    artifacts/                    gitignored except .gitkeep; summary.json, campaigns.parquet,
                                  campaign_transactions.parquet, institutions.json, visibility/, results/
  frontend/                       Vite + React + TypeScript app
    README.md                     pointer to this document + the npm commands
    .env.example                  VITE_API_URL template
    vite.config.ts                react + tailwind plugins, vitest (jsdom) config
    src/
      main.tsx                    entry: QueryClient, ThemeProvider, BrowserRouter
      App.tsx                     routes; Stage 5 pages render an honest placeholder
      index.css                   Tailwind v4 import, dark variant, chrome/ink tokens
      theme.ts                    THE colour source: institutions (8), conditions (4), bins (4)
      api/
        types.ts                  TS mirrors of every pydantic response model
        client.ts                 fetch wrapper, ApiError (isNotExported / isMissing)
        hooks.ts                  TanStack Query hooks per endpoint
      lib/
        themeContext.ts           theme context + useThemeMode hook
        ThemeProvider.tsx         light/dark state, persisted to localStorage
        glossary.ts               plain-language definitions for technical terms
        visibility.ts             the ONE frontend-computed metric: mirror of visibility_of
        visibility.test.ts        chain = 1.0, fan-out = 1.0, bins, per-institution subsets
      components/
        Layout.tsx                sidebar nav, top bar, API status, theme toggle, skip link
        FourStepStory.tsx         the four-picture explanation of the research problem
        cards.tsx                 StatCard, ChartCard, InstitutionBadge, Pill
        states.tsx                Skeleton, LoadingBlock, EmptyState, ErrorState
        ConditionLegend.tsx       the 4 conditions, each with colour AND dash pattern
        GlossaryTerm.tsx          hover/focus tooltip on a technical term
        CampaignGraph.tsx         Cytoscape graph: accounts as nodes, transactions as arrows
        Timeline.tsx              time replay slider with play/pause, deadline + cutoff marks
        VisibilityToy.tsx         the drag-accounts-between-banks sandbox
        states.test.tsx           empty-state and error-state tests
      pages/
        HomePage.tsx              research question, four-step story, key stats, pipeline status
        DatasetPage.tsx           stat cards + 4 charts + split/group breakdowns + cutoff card
        CampaignExplorerPage.tsx  filter/sort/search/paginate table
        CampaignDetailPage.tsx    graph, replay, visibility controls, bank's-eye view, metadata
        VisibilityLabPage.tsx     the toy + real achieved-visibility distributions per target
        ResultsPage.tsx           empty state + labelled outlines of the planned figures
        MethodologyPage.tsx       /api/methodology rendered as cards
        campaignFilters.ts        pure filter logic (query building, chips, sorting)
        campaignFilters.test.ts   filter logic tests
        pages.render.test.tsx     render smoke tests for Home, Dataset, Explorer
        stage5.render.test.tsx    render tests for Detail, Lab, Results, Methodology
      test/setup.ts               jest-dom matchers + Testing Library cleanup
```

## Setup

- **Backend:** Python 3.11+ virtual environment, then `pip install -r
  backend/requirements.txt` — **all of it**. The file now declares everything
  the test suite needs: pandas **>= 2.2**, numpy, pyarrow, pyyaml, pytest,
  fastapi, uvicorn, pydantic, httpx, and the ML dependencies xgboost, torch
  and torch_geometric. *Phase 3 and 4 are built, so "the ML dependencies are
  added by the stages that use them" is no longer true and that sentence is
  withdrawn — they are required.* A **missing declared dependency fails the
  test run** rather than skipping the suites that need it; see
  §[Testing](#testing) for why and for the `--allow-missing-deps` escape
  hatch. `scipy` is the one deliberate exception: optional, with a
  pure-Python fallback and an equivalence test. Tests also run directly
  against any Python interpreter that already has those packages —
  `backend/tests/conftest.py` puts `backend/src` on `sys.path`, so an
  editable install is convenient but not required.
  > Note (this machine, 2026-10-05): the C: drive had ~65MB free, too
  > little to create a venv or install packages. The system Python
  > already had every required package, so Stage 1 was developed and
  > tested against it directly. Free up disk space before relying on a
  > project-local venv.
- **Frontend:** Node.js (LTS; developed on Node 22); `npm install` inside
  `frontend/`. Copy `frontend/.env.example` to `frontend/.env` if the API is
  not on `http://localhost:8000`.
- **Environment variables:**
  - `FRAUDCAMP_ARTIFACTS_DIR` — which artifacts directory the API server
    reads. Defaults to `backend/artifacts`.
  - `VITE_API_URL` — backend base URL for the frontend (Stage 4).

  Pipeline **data** paths come from `backend/configs/local.yaml` or
  `backend/configs/kaggle.yaml`, not from environment variables.

## How to run

- **Run the pipeline on sample data** (after `make_sample.py` output has
  been downloaded into `backend/data/sample/`):
  ```
  cd backend
  python scripts/run_pipeline.py --config configs/local.yaml
  ```
- **Run the pipeline on the full Kaggle data** (on Kaggle, with the
  dataset mounted):
  ```
  cd backend
  python scripts/run_pipeline.py --config configs/kaggle.yaml
  ```
  Prints every number in the [Verified numbers](#verified-numbers) table
  so a run can be checked against it.
- **Write the artifacts** (add `--export` to either command above):
  ```
  cd backend
  python scripts/run_pipeline.py --config configs/local.yaml --export
  ```
  Writes everything listed in [Artifacts](#artifacts) into the
  `artifacts_dir` from the config, and prints each file's size. Runtime is
  dominated by the visibility local search — 6 runs (5 experiment seeds +
  the floor run) × 4 targets × ~152 campaigns × 400 iterations — expect a
  few minutes on the full dataset, seconds on the sample.
- **Generate the sample on Kaggle and copy it locally:** on Kaggle, run
  `python backend/scripts/make_sample.py` (writes
  `/kaggle/working/HI-Small_Trans.csv` and `HI-Small_Patterns.txt`); then
  download those two files into `backend/data/sample/`.
- **Train and evaluate the baseline locally, on the 1% sample:**
  ```
  cd backend
  python scripts/run_xgb_baseline.py --config configs/local.yaml
  ```
  Trains one model per lookback, picks tau on validation, evaluates every
  split on all four subsets against the oracle ceiling, and writes
  `artifacts/baseline_dev/`. Development only — the sample's background is
  thinned to 1%, so precision and false alarms per day do not transfer. A
  couple of minutes end to end.
- **Report the Phase 4 institution split (stage 4.0):**
  ```
  cd backend
  python scripts/run_institution_split.py --config configs/local.yaml
  ```
  For every `(seed, target)` it builds each institution's view of the rule-3
  training windows and reports its pooled rows, positives, positive rate and
  class weight, flagging any institution with fewer than 10 positives; it
  also cross-checks every campaign's visibility recomputed from the views
  against the pipeline's own figure and reports the mismatch count, which
  must be 0. `--lookbacks`, `--seeds` and `--targets` narrow the run. Writes
  `artifacts/federation_dev/` (gitignored, development only). About two
  minutes on the sample.
- **Measure the per-institution structural ceiling (evidence for the 4.1
  proposal):**
  ```
  cd backend
  python scripts/run_structural_ceiling.py --config configs/local.yaml
  ```
  For every `(target, seed)` and institution it asks whether that
  institution's view holds a connected component of 3+ of a campaign's
  accounts, over the campaign's own laundering edges — an **upper bound** on
  that institution's oracle ceiling, since it ignores the detection grid and
  the deadline. It also prints the centralized value and the count of
  campaigns holding an account with 2+ distinct campaign counterparties,
  which must be equal (see
  §[the 4.1 proposal](#stage-41-the-isolated-condition--approved-and-implemented-2026-11-14)).
  Writes `artifacts/federation_dev/structural_ceiling.csv`. Under 10 seconds
  on the sample.
- **Why institution 0 is not like the other seven (stage 4.1):**
  ```
  cd backend
  python scripts/run_institution_composition.py --config configs/local.yaml
  ```
  ~4s. Prints and writes the bank composition of each institution (institution
  0 holds the dataset's largest bank, deterministically) and campaign accounts
  owned against campaign accounts visible. Evidence for
  [not exchangeable](#the-institutions-are-not-exchangeable-institution-0-holds-the-hub-bank);
  the full-data counterpart is `docs/reference/train_isolated.csv`.
- **Run the isolated condition on the sample (stage 4.1):**
  ```
  cd backend
  python scripts/run_isolated.py --config configs/local.yaml
  python scripts/run_isolated.py --config configs/local.yaml --targets 1.0 --seeds 0 --splits val
  ```
  For each `(target, seed)` it trains one booster per institution on that
  institution's own view, picks each institution's tau on validation, computes
  each institution's **own** oracle ceiling, and reports the two pooled
  numbers and the union at all seven operating points. Writes
  `artifacts/isolated_dev/` (gitignored, development only). **Development
  check, not a result:** the sample's thinned background makes precision,
  false alarms per day and every budget tau untransferable. Exit 3 if any
  chosen tau is at a grid edge, after the reports are written. A few minutes
  per `(target, seed)` on the sample.
- **Run the whole Phase 4 chain on the sample (the dry run):**
  ```
  cd backend
  python scripts/run_phase4_chain.py --config configs/local.yaml
  python scripts/run_phase4_chain.py --config configs/local.yaml --targets 1.0 --seeds 0
  python scripts/run_phase4_chain.py --config configs/local.yaml --skip-evidence
  ```
  4.1 → 4.2 → 4.3a/b → 4.4 → `compare-conditions`, from scratch, per
  `(target, seed)`. Reuses one set of boosters wherever two conditions are
  defined to share them: 4.2 scores with 4.1's boosters, and 4.3a and 4.3b
  come from one set of augmented boosters and one shared-evidence object.
  Writes `artifacts/phase4_dev/` (gitignored). **Development check, not a
  result.** `--skip-evidence` runs the 4.1/4.2/4.4 subset, which is the same
  thing the Kaggle plan does if time runs out. Exit 3 on a grid-edge tau,
  **exit 4** if a pairing rule is violated — a stop condition, not a bad
  number. ~12 min per `(target, seed)` on the sample.
- **Build and check the live panel's bundle:**
  ```
  cd backend
  python scripts/make_demo_bundle.py --config configs/local.yaml       --target 1.0 --seed 0 --taus artifacts/phase4_dev/phase4_isolated_taus.csv
  uvicorn app.main:app --reload     # then open the frontend at /live
  ```
  Picks the demo campaign by the [stated
  rule](#the-demo-campaign-is-chosen-by-a-stated-rule), exports the offered
  windows and the 8 boosters of that one cell, and scans every offered
  `(window, institution)` to record which settings show the mechanism. Writes
  `artifacts/demo_panel/` (gitignored). Without `--taus` the bundle has no
  recorded operating point and the panel needs an explicit `?tau=`.
- **Add `f1_best_value` to cells written before it existed** (session B's
  two), and check that the reconstruction matches what a run measured:
  ```
  cd backend
  python scripts/kaggle/kaggle_runner.py backfill-f1-value   # re-runs nothing
  python scripts/verify_f1_backfill.py                       # the evidence
  ```
  The first rewrites each cell's `institutions`, `taus` and `summary` CSVs in
  place — `compare.py` reads the flag from the summary frame, so all three
  need it. The second stages a local run's cells with the columns stripped,
  runs the first against them, and compares every value with the measured
  curve maximum: **≤2.22e-16** over 32 (cell, institution) pairs, one ULP
  rather than bit-exact because the CSV stores precision and recall at 16
  significant digits.
- **Re-derive every Phase 4 figure in this README from its source:**
  ```
  cd backend
  python scripts/verify_phase4_crosscheck.py
  python scripts/verify_phase4_crosscheck.py --json
  ```
  Prints PASS/FAIL per figure with the value it recomputed, and lists as
  SKIPPED the figures whose evidence is not committed yet — the ones this
  README asserts on trust. Exit 0 if every committed figure matches. This is
  the one command [`phase4_crosscheck.md`](docs/reference/phase4_crosscheck.md)
  points at.
- **Run stages 4.2 / 4.3 / 4.4 and the comparison on the full data (on Kaggle):**
  ```
  python scripts/kaggle/kaggle_runner.py evaluate-fedavg      --config configs/kaggle.yaml
  python scripts/kaggle/kaggle_runner.py train-evidence       --config configs/kaggle.yaml
  python scripts/kaggle/kaggle_runner.py evaluate-evidence    --config configs/kaggle.yaml
  python scripts/kaggle/kaggle_runner.py evaluate-centralized --config configs/kaggle.yaml
  python scripts/kaggle/kaggle_runner.py compare-conditions   --config configs/kaggle.yaml
  ```
  Session by session, with the cells verbatim, in
  [`run_on_kaggle.md` §5m](backend/scripts/kaggle/run_on_kaggle.md). All of
  them are resumable, and each evaluation session prints a **CALIBRATION**
  line after its first cell so the rest of the plan is sized from a
  measurement. `evaluate-centralized` refuses to train without `--retrain`.
- **Run the isolated condition on the full data (on Kaggle):**
  ```
  python scripts/kaggle/kaggle_runner.py train-isolated    --config configs/kaggle.yaml
  python scripts/kaggle/kaggle_runner.py evaluate-isolated --config configs/kaggle.yaml
  ```
  The frozen scope is the default: targets 1.0/0.75/0.5/0.25, seeds 0-2,
  L = 48 — 96 institution-cells. `train-isolated` saves each booster as it
  finishes and skips it on a restart; `evaluate-isolated` writes each
  `(target, seed)` cell's rows as it finishes and resumes past them. It
  **never trains**, so a lost evaluation session can never silently retrain
  on different boosters. `--targets`, `--seeds` and `--force` narrow or redo a
  run; more than one `--lookbacks` is refused, because Phase 4 runs one. It
  **stops without recording a cell** whose F1 tau lands at the bottom of the
  tau grid, which should not happen at full-data prevalence;
  `--allow-low-edge-tau` overrides that and is only for the thinned sample.
- **Train and evaluate the baseline on the full data (on Kaggle):**
  ```
  cd backend
  python scripts/kaggle/kaggle_runner.py train
  python scripts/kaggle/kaggle_runner.py evaluate
  ```
  Covers both variants, both lookbacks and seeds 0–4 — 20 boosters — and
  writes `train_baseline.{md,json}` + 3 CSVs and
  `evaluate_baseline.{md,json}` + 6 CSVs. **CPU is enough**: the dominant
  cost is pandas featurisation and scipy clustering, neither of which a GPU
  touches, and stage 3.4 needs the GPU quota. Expect **~3.5–4 hours** end to
  end — training ~1.5 h (215s per booster, measured at L = 24) and
  evaluation ~2 h (~3.5 min per model at L = 24, measured) — with memory
  peaking at **9.9 GB at L = 24, measured**, and an estimated 12–13 GB at
  L = 48. `evaluate` exits 2 if no model is there and **exits 3 if a chosen
  tau lands on an edge of the model grid**, after writing every report. Full
  details in §5g of `run_on_kaggle.md`.
- **Check a GPU notebook before stage 3.4 (on Kaggle, Accelerator: GPU):**
  ```
  cd backend
  python scripts/kaggle/kaggle_runner.py gpu-check
  ```
  Reports the GPU, the host RAM, the torch/CUDA/PyG versions and which PyG
  extensions install, then runs a GINEConv forward+backward at the real
  feature widths. Writes `gpu_check.{md,json}` and exits 2 if there is no
  usable GPU. This is the **only** command here that needs a GPU; §5h of
  `run_on_kaggle.md` has the detail.
- **Verify Phase 2 against the full data (on Kaggle):**
  ```
  cd backend
  python scripts/kaggle/kaggle_runner.py verify
  ```
  Runs `pytest -m fulldata` and prints a PASS/FAIL table of every number in
  [Verified numbers](#verified-numbers), expected against actual. Writes
  `/kaggle/working/verify_report.md` and `regression_actuals.json`. Exits
  non-zero if anything fails or if the dataset is not where
  `configs/kaggle.yaml` expects it.
- **Run the pipeline and zip the artifacts (on Kaggle):**
  ```
  cd backend
  python scripts/kaggle/kaggle_runner.py pipeline
  ```
  Builds the pipeline, exports the artifacts, writes
  `/kaggle/working/artifacts.zip` plus `pipeline_report.md`, and re-checks
  the same regression numbers so the run is self-verifying. Download the zip
  and unpack it into `backend/artifacts/` to give the API and frontend real
  data.

- **Measure window sizes and GNN feasibility (on Kaggle):**
  ```
  cd backend
  python scripts/kaggle/kaggle_runner.py features-smoke
  ```
  Builds windows at L = 24, 48 and 72 hours at five detection times — a
  weekday and a weekend day from train and from test, plus the one weekday
  validation has (validation spans only Mon Sept 5 → Tue Sept 6, so it has
  no weekend time) — and reports per window: edges, accounts, laundering
  edges, laundering rate, class weight, slice and build time, process
  memory, the in-memory tensor footprint, and the analytic size of the
  XGBoost matrix. It also reports, per lookback, how many training detection
  times survive rule 3 (full-history windows). Then it estimates full-batch
  GPU memory for a 3-layer GINEConv with hidden 64 on the largest window.
  Writes `features_smoke.{csv,json,md}` to `/kaggle/working/`.

  The feature spec for this command is fitted on a **single** training
  window, deliberately: the command measures sizes and timing, and fitting
  across all training windows would concatenate overlapping windows into
  tens of millions of rows for no benefit here.

  All three commands print elapsed time and memory per step, take `--config`
  and `--out`, and work locally too (pointed at a sample config, the regression
  table is skipped with an explanation rather than reporting 23 meaningless
  failures). The full notebook walkthrough is
  `backend/scripts/kaggle/run_on_kaggle.md`.
- **Validate the evaluation on the full data (on Kaggle):**
  ```
  cd backend
  python scripts/kaggle/kaggle_runner.py evaluate-scorers
  ```
  Oracle and random at L = 24 and 48 over the val, test and stress
  horizons, with tau chosen on validation by campaign-level F1 (the full
  precision/recall-vs-tau curve is saved), bootstrap CIs, and the oracle
  broken down by `base_type` and group. Writes
  `evaluate_scorers.{md,csv,json}` plus the tau-curve and breakdown CSVs.
  `--lookbacks`, `--splits`, `--tau-grid`, `--bootstrap` and `--seed` narrow
  the run.
- **Build the real 1% sample (on Kaggle):**
  ```
  cd backend
  python scripts/kaggle/kaggle_runner.py make-sample
  ```
  Or `python scripts/make_sample.py --config configs/kaggle.yaml --out /kaggle/working`
  — both call the same `build_sample`. Download the two files into
  `backend/data/sample/`; after that local development uses the real
  sample via `--config configs/local.yaml`, and the synthetic generator is
  for unit tests only.
- **Generate synthetic development data and run the sanity scorers:**
  ```
  cd backend
  python scripts/make_demo_data.py --out data/demo --seed 7
  python scripts/run_sanity_scorers.py --config data/demo/demo.yaml --lookback 24
  ```
  The generated data is **synthetic and not the research sample** — it
  exists so the evaluation code can be exercised locally at a size where
  recall and lead time mean something. It is gitignored. The scorer run
  prints per-split metrics for all three test subsets, bootstrap CIs, a
  breakdown by topology group, and a pass/fail verdict comparing oracle
  against random.
- **Start the backend server:**
  ```
  cd backend
  python -m uvicorn app.main:app --reload --port 8000
  ```
  Serves `http://localhost:8000/api/...`, with interactive docs at
  `http://localhost:8000/docs`. Reads `backend/artifacts` unless
  `FRAUDCAMP_ARTIFACTS_DIR` says otherwise. It starts fine with no
  artifacts at all — `/api/health` reports what is missing and the data
  endpoints return 503 telling you to run the export.
- **Start the frontend dev server:**
  ```
  cd frontend
  npm run dev
  ```
  Serves `http://localhost:5173`, which the API already allows via CORS. Run
  the backend at the same time; without it the app still loads and every page
  shows an honest "API unreachable" or "not exported yet" state.
- **Build the frontend:** `npm run build` (type-checks with `tsc -b`, then
  bundles). **Lint:** `npm run lint` (oxlint).
- **Run backend tests:**
  ```
  cd backend
  python -m pytest tests/
  ```
  Full-data regression tests (`@pytest.mark.fulldata`) run automatically
  once `backend/data/sample/` or the Kaggle paths in
  `backend/configs/kaggle.yaml` exist; otherwise they skip.
- **Run frontend tests:**
  ```
  cd frontend
  npm run test
  ```

### Installing artifacts from Kaggle

After a Kaggle `pipeline` run, download `/kaggle/working/artifacts.zip` and
unpack it so that these sit **directly** in `backend/artifacts/`:

```
backend/artifacts/
  summary.json
  campaigns.parquet
  campaign_transactions.parquet
  institutions.json
  visibility/seed_0.parquet ... seed_4.parquet
  results/          (empty until Phase 5)
  .gitkeep          (tracked - leave it alone)
```

On Windows, **do not** use Explorer's "Extract All" directly onto
`backend/artifacts/`: it creates a folder named after the archive, giving
`backend/artifacts/artifacts/summary.json`. That is one level too deep, and
the API then reports every artifact as missing. Either extract elsewhere and
move the *contents* in, or use PowerShell, which lets you control the
destination exactly:

```powershell
cd "C:\Users\ASUS\Downloads\FRAUD CAMPAIGN DETECTION PROJECT"
Expand-Archive -Path "$HOME\Downloads\artifacts.zip" -DestinationPath "backend\artifacts" -Force
# if it still landed nested, flatten it:
if (Test-Path "backend\artifacts\artifacts\summary.json") {
  Move-Item "backend\artifacts\artifacts\*" "backend\artifacts" -Force
  Remove-Item "backend\artifacts\artifacts"
}
Get-ChildItem backend\artifacts        # summary.json must be listed here
```

**Restart the backend afterwards.** Artifacts are read once at startup and
cached, so a running server will keep reporting them missing no matter what
is on disk. `--reload` only restarts on *code* changes, not data.

If `/api/health` still shows `core_artifacts_available: false`, read its
`hint` field: the server detects the nesting mistake and names the offending
directory, both in that response and in a warning logged at startup.

The artifacts stay gitignored — they are derived data and must never be
committed.

## Backend: modules

- **`constants.py`** — every frozen definition (cutoff, split boundaries,
  hub types, K, visibility targets/seeds/bins, planned evaluation
  constants) as plain Python values. Nothing else in the backend hardcodes
  these.
- **`load_data.py`** — `load_config`/`resolve_path` (YAML config
  handling), `load_transactions` (reads the CSV with correct dtypes,
  parses timestamps, derives `src`/`dst` global account IDs),
  `apply_cutoff` (pre-cutoff subset), `account_bank` (extracts the bank
  int from a global account ID).
- **`campaigns.py`** — `parse_patterns` (BEGIN/END block parsing),
  `build_pattern_df` (flattens attempts into one row per pattern
  transaction, with `campaign_id`, `base_type`), `match_patterns` (joins
  pattern rows onto the full transaction table, asserts all match, tags
  `campaign_id` onto every transaction, -1 for non-campaign rows),
  `build_campaign_table` (aggregates to one row per campaign), `add_eval_fields`
  (`crosses_cutoff`, `deadline`, `eval_ok`), `campaign_accounts`/`campaign_edges`
  (per-campaign account set / transaction edge list, used by visibility).
- **`splits.py`** — `assign_split` (train/val/test/stress by start date,
  `None` for campaigns starting on/after `CUTOFF`), `assign_group`
  (hub/fragmentable by `base_type`), `reassignable_mask` (the topology
  test that decides which campaigns get reassigned: `eval_ok` + non-hub
  `base_type`), `mark_unfragmentable` (relabels fragmentable campaigns
  whose floor visibility can't drop below 0.9), `control_group_mask`
  (hub + unfragmentable), `mark_shared_accounts` (flags test campaigns
  sharing an account with any train campaign).
- **`institutions.py`** — `bank_volume` (pre-cutoff sender+receiver
  counts), `assign_institutions` (deterministic greedy volume balancing
  across `K` institutions), `natural_institution` (bank-based institution
  of an account).
- **`visibility.py`** — **determinism:** every account collection is sorted
  before anything random touches it, because sets iterate in a
  hash-dependent order that varies per process and would otherwise make the
  seeded search irreproducible (see Decision log, 2026-10-08).
  `visibility_of` (max-over-institutions seen
  fraction), `assign_campaign`/`_local_search_free` (per-campaign
  institution assignment toward a target, respecting already-locked
  shared accounts), `build_global_assignment` (processes eval_ok
  fragmentable campaigns in start-time order, resolving shared-account
  conflicts in favor of the earliest campaign), `institution_of` (final
  institution of an account, falling back to natural), `recompute_achieved`
  (final achieved visibility per campaign from the global assignment),
  `bin_of` (visibility -> `"100"/"75"/"50"/"low"`), `visible_transactions`
  (the required "subset an institution can see" function).
- **`pipeline.py`** — `build(config_path)` runs every deterministic stage
  (load → parse → match → campaign table → splits → groups → institutions
  → floor run → unfragmentable relabel → shared-account flags) and returns
  a `PipelineResult` holding the transaction table, pattern table, campaign
  table, bank→institution map, loads, and per-campaign edges/accounts.
  `ordered_reassignable` returns the reassignable campaigns in start-time
  order (which is what makes conflict resolution favour the earliest
  campaign); `run_visibility(seed, target)` builds one global assignment and
  recomputes achieved visibility for every campaign. Shared by
  `scripts/run_pipeline.py` and `export.py` so the two cannot drift apart.
- **`export.py`** — `build_summary`, `build_campaign_transactions`,
  `build_institutions`, `build_visibility_table(seed)`, and `export_all`,
  which writes every file described in [Artifacts](#artifacts) and creates
  an empty `results/`.
- **`windows.py`** — the only place allowed to slice a window, so the
  causality rule lives in one place: `detection_times` (the aligned grid),
  `split_of_detection_time`, `detection_times_for_split`, `window_slice`
  (`t - L <= ts < t`, upper bound strict), `build_window`/`iter_windows`
  (which skip empty windows), and `window_summary` for checking a
  configuration's size and label balance before spending GPU time on it.
  It also holds the three evaluation rules' time logic: `has_full_lookback`
  and `training_detection_times` /
  `usable_training_times_per_lookback` (rule 3), `evaluation_horizon` and
  `evaluation_detection_times` (rule 2, with `"stress"` deliberately
  raising), and `hit_kind` (rule 1, the hit vs other-split-hit decision).
- **`features.py`** — `fit_feature_spec(train_windows)` learns the
  category vocabularies and the scaler and **refuses** anything that is not
  a training window; `FeatureSpec.save/load` persists them;
  `build_window_features(window, spec)` returns a `WindowFeatures` holding
  node features, edge features, `edge_index`, labels, campaign ids and
  timestamps, with `xgboost_matrix()` flattening to edge + both endpoints'
  features for the non-graph baseline and `class_weight()` giving the
  imbalance weight.
- **`evaluation/`** — the fixed, non-learned half of Phase 3, identical for
  every model and condition so that differences in results come from the
  scores alone.
  - `clusters.py` — `extract_clusters` (connected components of the edges
    scoring >= tau, components of >= 3 accounts, accounts enumerated sorted
    so the output does not depend on hash order), `cluster_hits_campaign`
    (the frozen >= 50% / >= 3 rule), `find_hit_campaigns` (indexed by
    account, so a cluster is only compared against campaigns it touches),
    `is_ambiguous`, and `classify_cluster` returning one of
    `hit` / `other_split_hit` / `ambiguous` / `false_alarm`.
  - `evaluate.py` — `evaluate_split` walks a split's horizon, scores each
    window, classifies every cluster, and records each campaign's first
    detection *if* it beats the deadline; `CampaignOutcome` carries the
    three lead-time forms; `summarize` gives recall, precision, false
    alarms per day and medians per test subset, with `bootstrap_ci`
    (seeded percentile bootstrap over campaigns) and `summarize_by` for
    group and base_type breakdowns; `subset_filter` resolves a subset name,
    including `oracle_reachable`, which it refuses to guess the denominator
    for; `recall_relative_to_ceiling` divides a recall by the oracle's on the
    same subset; `select_tau` chooses the threshold on
    **validation only** by campaign-level F1 and returns the full
    precision/recall-vs-tau curve, with `campaign_f1` as the cheap
    statistic the sweep uses instead of a bootstrap at every candidate;
    `best_tau` applies the deterministic tie-break, and
    `select_tau_for_budget` / `recall_vs_false_alarms` provide the
    alert-budget view. `paired_lead_time_comparison` is the **only**
    sanctioned way to compare two configurations' earliness — per-campaign
    differences over the campaigns both detect, with coverage reported
    separately — and `describe_paired_comparison` renders it in words,
    declining to state a direction when the CI includes zero. See
    §[the paired method](#comparing-two-configurations-the-paired-method).
  - `diagnose.py` — `diagnose_misses` classifies every missed campaign into
    `purity_failure` / `late_only` / `structurally_disconnected` / `slow` /
    `unexplained`, in that precedence, with the evidence behind the verdict:
    the largest fragment reached inside a window, the largest reached with
    every own edge pooled and no window at all (which is what separates the
    last two), transaction gaps against the lookback, best cluster purity
    and what the campaign merged with. `diagnose_false_alarms` characterises
    the oracle's false-alarm clusters and names which half of the matching
    rule each one fails, purity or coverage, against its own threshold.
    Diagnosis only: nothing here scores, and nothing changes a rule.
  - `scorers.py` — the oracle (score = true label) and random scorers.
  The scorer is called as `scorer(window_transactions, t)` and only ever
  receives the window, so a scorer cannot reach past `t` even if it tries.
- **`models/xgb_baseline.py`** — the non-graph baseline. `XGBParams`
  holds the frozen hyperparameters; `build_training_data` pools every
  rule-3-valid training window into one matrix and carries each row's
  per-window class weight; `train_baseline` fits one booster per lookback;
  `TrainedBaseline.scorer()` returns a `scorer(window, t)` that
  `evaluate_split` accepts unchanged, so a model is scored by exactly the
  code that scored the oracle. `save`/`load` round-trip the booster, the
  feature spec and the parameters together, and scoring refuses a spec that
  does not match the model rather than producing numbers that look fine.
  `feature_importance` is report-only — selecting features from it would
  make the baseline's feature set differ from the GNN's, which is what the
  comparison holds fixed.
- **`federation/`** — Phase 4. `views.py` (stage 4.0) turns a `(seed,
  target)` visibility assignment into **per-institution views**:
  `visible_mask` is the one implementation of the frozen "sees" rule (sender
  **or** receiver), `institution_view` wraps a view as a
  `windows.Window` so the Phase 3 featuriser runs on it unchanged,
  `all_views` builds all `K` from a single endpoint pass,
  `boundary_accounts` names the accounts visible to more than one
  institution (what stage 4.3's exchange condition reasons about),
  `campaign_visibility_from_views` recomputes achieved visibility from the
  views as an independent check on the pipeline's own figure, and
  `view_load_report` reports each institution's pooled training rows and
  positives so a starved institution is a finding before training. Nothing
  in `views.py` trains or scores.

  `isolated.py` (stage 4.1) is the **`isolated` condition**.
  `masked_scorer` is where an institution's visibility is applied and the
  only place it is: it hands an inner scorer the visible rows and scatters
  the result back into the global window's own row order, so the evaluation
  keeps the **global** transactions, campaigns, deadlines and horizons and no
  line of the Phase 3 evaluation code changes. `oracle_view_scorer` is the
  oracle through the same mask, which is how each institution gets **its
  own** ceiling. `train_isolated` trains on the institution's view — the one
  place the view *is* passed as the frame, because training labels are
  per-row and no cluster or ambiguity logic is involved — and returns an
  `untrained` record rather than raising when there are no positives.
  `union_outcomes` combines per-institution outcomes (any detects it,
  earliest wins, ties to the lowest institution), `union_cluster_accounting`
  counts the union's clusters deduplicated by account set,
  `pooled_mean` returns the per-institution mean twice with its
  denominators, `operating_points` defines the seven points, and `run_cell`
  runs one `(target, seed, lookback)` so the local script and the Kaggle
  runner report from one code path.
- **`regression.py`** — the single source for the full-data expectations:
  `METRICS` (each with its expected value and the notebook cell it came
  from), `compute_actuals(result)`, `compare`, `format_table` /
  `format_markdown`, and `is_full_dataset`. Both `tests/test_fulldata.py`
  and the Kaggle runner read it, so the test suite and the PASS/FAIL report
  cannot disagree about what is expected.

### Scripts

- **`scripts/run_pipeline.py`** — local/Kaggle pipeline run, prints every
  regression number, `--export` writes artifacts.
- **`scripts/make_sample.py`** — run on Kaggle to build the 1% sample.
- **`scripts/kaggle/kaggle_runner.py`** — the Kaggle entry point.
  `verify` runs the full-data tests and prints the expected-vs-actual table;
  `pipeline` builds, exports and zips the artifacts; `features-smoke` builds
  detection windows at L = 24/48/72 on the full data and reports per-window
  size, timing, memory and tensor footprint plus a full-batch GNN memory
  estimate; `evaluate-scorers` runs the oracle and random scorers on the
  full data at both candidate lookbacks over all three horizons, with tau
  chosen on validation, bootstrap CIs and recall at fixed false-alarm
  budgets; `oracle-diagnose` explains every campaign the oracle misses and
  characterises its false alarms; `make-sample` builds the 1%
  development sample; `train` and `evaluate`
  exist but exit with a message until stages 3.3 and 3.4. Every step reports
  elapsed time and memory (a true peak via `resource` on Linux; on Windows it
  falls back to current RSS and says so rather than mislabelling it).
- **`scripts/kaggle/run_on_kaggle.md`** — the notebook cells, what to send
  back, expected runtimes, and the failure modes worth recognising.

### API server (`backend/app/`)

- **`main.py`** — `create_app(artifacts_dir=None)` builds the FastAPI app,
  adds CORS for the Vite dev server, loads the artifacts into
  `app.state.store`, and mounts every router under `/api`. The
  module-level `app` is what uvicorn serves; tests call `create_app()`
  with a temporary directory instead of touching environment variables.
- **`services/artifacts.py`** — `ArtifactStore` loads and caches every
  artifact at startup, tolerating missing files so `/health` can report
  them; `require_*` accessors raise 503 (not exported yet) or 404
  (campaign not found) with actionable messages. `to_records` converts
  DataFrame rows to JSON-safe dicts (numpy scalars unwrapped, `NaN`/`NaT`
  → `null`). When core artifacts are missing it logs a warning naming each
  one and the directory searched, and `find_nested_artifacts` detects the
  common case of artifacts extracted one directory too deep
  (`artifacts/artifacts/summary.json`) and says so explicitly — in the log
  and in `/api/health`'s `nested_artifacts_dir` and `hint` fields.
- **`services/methodology.py`** — builds the `/methodology` document,
  reading every value from `fraudcamp.constants` so the published
  definitions cannot disagree with the pipeline.
- **`schemas.py`** — pydantic response models mirroring the artifact
  schemas, so an artifact change that is not reflected here fails the API
  tests.
- **`routers/`** — one module per endpoint group (`meta`, `campaigns`,
  `visibility`, `results`, and `demo`, the live panel — the only one that
  computes rather than serves).

## Artifacts

The full transaction data is too large to serve directly, so `export.py`
writes these small derived files to the config's `artifacts_dir`
(`backend/artifacts/` by default). Write them with
`python scripts/run_pipeline.py --config <cfg> --export`.

> **The `*_dev` suffix is load-bearing, not decoration.**
> `artifacts/federation_dev/`, `artifacts/isolated_dev/` and
> `artifacts/phase4_dev/` hold development checks built from the 1% sample.
> Nothing under a `*_dev` directory is a result, and since 2026-11-16 that is
> enforced rather than merely documented: `demo_service.aggregate_table`
> refuses to serve any file whose path contains such a directory. The
> **full-scale** Phase 4 comparison belongs at
> `artifacts/phase4/phase4_compare.csv` — unpack it there from the completed
> sweep's output, and the live panel's aggregate card fills itself in. Until
> then that card is a deliberate empty state.

**`summary.json`** — everything the Dataset page needs without touching
the raw data:

| Field | Contents |
|---|---|
| `generated_at` | ISO timestamp of the export |
| `source` | `trans_csv`, `patterns_txt` paths the run used |
| `rows` | `total`, `pre_cutoff`, `post_cutoff` |
| `date_range` | `min`, `max` transaction timestamps |
| `banks` | `total` distinct banks |
| `laundering` | `rows`, `in_campaign`, `unassigned` |
| `campaigns` | `total`, `eval_ok`, `pattern_transactions`, `reassignable` |
| `by_base_type` | campaign count per `base_type` |
| `by_split` | per split: `campaigns`, `eval_ok`, `crosses_cutoff`, `shares_train_account` |
| `by_group`, `by_group_eval_ok` | campaign count per `group` (hub / fragmentable / unfragmentable) |
| `cutoff` | `timestamp`, `rows_excluded`, `laundering_rows_excluded`, `laundering_share_excluded`, `laundering_share_overall` |
| `transactions_per_day` | date → row count (includes the excluded tail, so the Dataset chart can shade it) |
| `campaigns_starting_per_day` | date → campaign count |
| `institutions` | `k` |
| `visibility` | `targets`, `seeds`, `bins` |

**`campaigns.parquet`** — one row per campaign (370 on full data):
`campaign_id`, `base_type`, `n_txn`, `n_accounts`, `n_banks`, `start`,
`end`, `duration_h`, `crosses_cutoff`, `deadline`, `eval_ok`, `split`,
`group`, `shares_train_account`, `reassignable`.

**`campaign_transactions.parquet`** — only transactions belonging to a
campaign (~3.2k rows on full data): `campaign_id`, `txn_index`,
`timestamp`, `from_bank`, `to_bank`, `src`, `dst`, `amount_paid`,
`payment_currency`, `amount_received`, `receiving_currency`,
`payment_format`, `is_laundering`, `src_natural_institution`,
`dst_natural_institution`. Sorted by `campaign_id`, then `timestamp`.
`timestamp` is a real datetime (not the raw `2022/09/01 00:10` string) so
the frontend can sort and replay on it. `txn_index` is the 0-based
position within the campaign's time-ordered transactions — a stable
transaction id assigned by the pipeline, which the API's visibility
endpoint uses to say which transactions an institution can see. The two
`*_natural_institution` columns are what lets the API answer "each
account's natural institution" without shipping the whole
bank→institution map.

**`institutions.json`** — `k`, `total_banks`, a `note` describing the
assignment rule, and `institutions`: one entry per institution with
`institution` (0..K-1), `load` (pre-cutoff transaction endpoints), and
`n_banks`.

**`visibility/seed_{s}.parquet`** — one file per experiment seed
(`0..4`), in long format: one row per `(target, campaign_id, account)`
with columns `target`, `campaign_id`, `account`, `institution`,
`account_reassigned`, `achieved_visibility`, `bin`,
`campaign_reassigned`. `achieved_visibility` and `bin` are constant
within a `(target, campaign_id)` group and are recomputed from the final
global assignment. **Every** campaign appears, not just the reassignable
ones — hub and non-`eval_ok` campaigns carry their natural-assignment
visibility and `campaign_reassigned = False`. Long format (rather than a
nested per-campaign structure) keeps the file flat enough to filter
directly in pandas and to serve per-campaign slices cheaply. The
seed-42 floor run is not exported; it exists only to decide the
`"unfragmentable"` relabel, which is already baked into
`campaigns.parquet`'s `group`.

**`results/`** — created, but **deliberately empty** (only a `.gitkeep`).
Later phases write it; see [Results schema](#results-schema). The API
404s and the frontend shows an empty state until then.

## API reference

All endpoints are `GET` under the `/api` prefix. Interactive docs at
`/docs`, raw schema at `/openapi.json`. CORS allows
`http://localhost:5173` and `http://127.0.0.1:5173` (the Vite dev server).
The server reads the artifacts **once at startup** and caches them; it
never touches the raw dataset.

Status codes used throughout:

| Code | Meaning |
|---|---|
| 404 | the campaign does not exist, or results have not been generated yet |
| 422 | an invalid parameter (unknown sort key, seed, or visibility target) |
| 503 | the artifact needed has not been exported yet, with the command to run |

**`/api/health`** — `status`, `artifacts_dir`, `artifacts` (a map of every
expected artifact path to whether it exists), `core_artifacts_available`,
`results_available`, plus `missing_artifacts`, `nested_artifacts_dir` and a
human-readable `hint` when something is wrong (see
[Installing artifacts from Kaggle](#installing-artifacts-from-kaggle)).
Works even with no artifacts at all, so the frontend's API-status indicator
can always render.

**`/api/summary`** — `summary.json` verbatim, validated against the
response model (see [Artifacts](#artifacts) for every field).

**`/api/campaigns`** — the campaign table, filtered, sorted and paginated.

| Parameter | Values | Default |
|---|---|---|
| `page` | >= 1 | 1 |
| `page_size` | 1–500 | 25 |
| `base_type`, `split`, `group` | exact match | — |
| `eval_ok`, `crosses_cutoff`, `shares_train_account` | bool | — |
| `search` | campaign id, or part of an account id | — |
| `sort_by` | `campaign_id`, `base_type`, `n_txn`, `n_accounts`, `n_banks`, `start`, `end`, `duration_h` | `campaign_id` |
| `sort_dir` | `asc`, `desc` | `asc` |

Returns `items`, `total`, `page`, `page_size`, `pages`. **Search rule:** a
digits-only query means the campaign id, plus any account whose account
part (after the `bank_` prefix) starts with those digits — so `3` finds
campaign 3 rather than every account containing a 3, while `800737690`
still finds that account. Any other query is a case-insensitive substring
match on the full account id, e.g. `1_A`.

**`/api/campaigns/{id}`** — `campaign` (the full row), `transactions`
(time-ordered, each with its `txn_index`), and `accounts` (each account
with its `natural_institution`). 404 if the campaign does not exist.

**`/api/campaigns/{id}/visibility?seed=&target=`** — `achieved_visibility`,
`bin`, `campaign_reassigned`, `n_transactions`, `accounts` (each with
`institution` and whether it was `reassigned`), and `institutions` — one
entry per institution with `visible_txn_indices` and `n_visible`, which is
exactly what the frontend's bank's-eye view ("this bank sees X of Y")
needs. Transactions are referenced by `txn_index`, the 0-based position in
the campaign's time-ordered list from `/api/campaigns/{id}`; the index is
assigned by the pipeline and stored in the artifact, not invented by the
API. `seed` must be one of the five experiment seeds and `target` one of
the four visibility targets, else 422.

**`/api/visibility/distribution?seed=`** — for each target: every
campaign's `achieved_visibility`, `bin`, `group` and `reassigned` flag,
plus `bin_counts` and `bin_counts_by_group`. Also returns
`unfragmentable_campaigns`. All campaigns are included, not only the
reassignable ones, so hub and control-group distributions can be drawn.

**`/api/methodology`** — the frozen definitions as structured `entries`,
each with `key`, `title`, `definition`, `value` and `reason`. Every
*value* is read from `fraudcamp.constants` — the same module the pipeline
uses — so the published methodology cannot drift from what the code did.
Served even when no artifacts exist.

**`/api/results/summary`** and **`/api/results/detections?campaign_id=`** —
both 404 with a clear message until Phase 5 writes
`artifacts/results/`. Shape once populated is in
[Results schema](#results-schema).

**`/api/demo/manifest`**, **`/api/demo/run`** and **`/api/demo/aggregate`** —
the [live detection panel](#the-live-detection-panel--implemented-2026-11-15).
**The one part of this API that computes rather than serves**, and it is kept
in its own router and labelled for that reason. It still never opens the raw
dataset: it reads the bundle `scripts/make_demo_bundle.py` wrote.

* `manifest` — what the panel can offer, plus the campaign-selection rule
  verbatim, its audit trail and its disclaimer.
* `run?detection_time=&institution=&mode=own|averaged&operating_point=` —
  scores that institution's view, extracts and classifies the clusters, and
  returns the flagged edges, purity, coverage, lead time, the alert count and
  a `latency_ms` breakdown. Recomputed on every call. `mode=averaged` applies
  all K boosters and averages, which is the stage 4.2 rule.
* `aggregate` — the **full-scale** comparison artifact's test rows, or an
  explicit `available: false` with a reason. Deliberately **not** a 404: the
  absence of an aggregate is a state to report, because the panel's aggregate
  section ships whether or not the numbers exist.

> **`aggregate` serves a full-scale artifact only, and says so when there
> isn't one — decided 2026-11-16.** It reads
> `artifacts/phase4/phase4_compare.csv`, which does not exist until the Phase
> 4 sweep finishes, and `aggregate_table` additionally **refuses any path
> inside a `*_dev` directory** — so wiring the server back at `phase4_dev/`
> cannot leak 1%-sample differences onto a card headed "And how often does it
> hold?". Until the sweep lands, the panel renders a deliberate empty state:
> *"The full-scale comparison has not been measured yet - the Phase 4 sweep
> is still running."* Same posture as the Results page.
>
> Non-finite floats are also stripped to `null` on the way out
> (`_json_safe`). Before 2026-11-16 they were not, and the endpoint **500ed**
> on `ValueError: Out of range float values are not JSON compliant: nan` —
> `n_f1_degenerate_baseline` and `n_f1_degenerate_treatment`, added that same
> day, are null on 252 of the 392 rows the filter keeps, because a cell with
> no F1 curve is `None` rather than `0`. Since an unhandled exception is
> rendered *outside* `CORSMiddleware`, that 500 reached the browser with no
> `Access-Control-Allow-Origin` header and the page reported it as *"Could
> not reach the API. Is the backend running?"* with the backend healthy.
> Pinned by `test_a_nan_in_the_comparison_cannot_500_the_endpoint`.

`manifest` and `run` 404 with the command to build the bundle when it is
absent, so the page shows an empty state rather than placeholder numbers.

## Frontend

**Stack:** Vite + React + TypeScript, React Router, TanStack Query,
Tailwind CSS v4, Recharts, Cytoscape.js, lucide-react, Vitest + React
Testing Library.

> Deviation from the original spec: the spec said React 18, but the current
> Vite template ships **React 19** (with Vite 8, Tailwind 4, TypeScript 6).
> Nothing here depends on 18-only behaviour, so the newer versions were kept
> rather than pinned backwards. This is a tooling choice, not a research
> definition.

**Why Cytoscape.js over react-force-graph-2d:** the research question is
*about topology*, so a viewer must see at a
glance that a FAN-OUT is a star and a CYCLE is a ring. Cytoscape's
deterministic layouts (`circle`, `concentric`, `breadthfirst`) make that
structure legible and render the same campaign identically every time, which
also matters for figures in the paper. Force-directed layouts look livelier
but can settle a ten-node cycle into an ambiguous blob and vary run to run.
In practice the layout is chosen per `base_type`: `circle` for CYCLE,
`concentric` for the hub shapes (which puts the hub account in the middle by
degree), and `breadthfirst` for chains, bipartite and random patterns.

> **Half of that motivation is not delivered, measured 2026-11-14.** The
> FAN-OUT claim holds: `concentric` puts the hub account in the centre and the
> campaign reads as an unmistakable star. **The CYCLE claim does not.**
> `circle` places nodes in collection order, which here is
> `[...accounts].sort()` — alphabetical by account id, not cycle traversal —
> so consecutive accounts in the cycle land on opposite sides of the circle and
> most edges cross the interior as chords instead of following the rim. The
> determinism claim is unaffected, and nothing is broken; the graph is simply
> not self-describing for this one topology. See
> §[Known limitations](#known-limitations-and-open-questions) for the counts.

### Pages

| Page | Route | What it shows | Status |
|---|---|---|---|
| Home ("Start here") | `/` | The research question in plain language, the four-step visual story (campaign → split across banks → each bank sees a fragment → collaboration recovers it), key stat cards, a live pipeline-status panel, guided-tour buttons | done |
| Dataset | `/dataset` | Stat cards; transactions per day with the cutoff line and shaded excluded tail; campaigns per pattern type (hub types marked); campaign duration distribution; split breakdown with evaluable/censored/shared-account counts; treatment vs control group split; a "why we excluded data after Sept 10" card using the real numbers | done |
| Campaign Explorer | `/campaigns` | Searchable, filterable, sortable, paginated table with removable filter chips and a live result count; rows open a campaign | done |
| Campaign Detail | `/campaigns/:id` | The demo centrepiece. Interactive Cytoscape graph (accounts as nodes labelled by institution, transactions as directed arrows, hover for amount/time, drag/zoom/pan, click a node for its details); time replay with play/pause and deadline + cutoff marks; visibility controls (seed, and either the natural bank split or a target) with the achieved-visibility and bin badge; bank's-eye-view tabs that fade everything the selected bank cannot see and report "this bank sees X of Y"; a detection panel that is an explicit empty state until Phase 5; and a metadata sidebar explaining every flag in plain language | done |
| Visibility Lab | `/visibility` | A sandbox where accounts of a fan-out and a cycle are dragged (or clicked) between three bank zones while visibility updates live, then the real achieved-visibility histogram per target, bins per group, and the unfragmentable count | done |
| Live panel | `/live` | The demo centrepiece for the mechanism. One detection window scored on the spot **both ways at once** — own model and all 8 models averaged, side by side, with the rows that differ marked. Opens on the first setting where the two modes disagree, so the mechanism is visible without touching a control. Carries its own "chosen to illustrate, not representative" disclaimer and the four-way count over every offered setting so it cannot be read as "averaging always helps"; the selection rule and the how-to-read notes sit behind disclosures | done; **every number on it is from the 1% sample**, and its aggregate card is a deliberate empty state until the full sweep lands |
| Results | `/results` | Empty state plus labelled outlines of all five planned figures, each with a "how to read this" note and no numbers at all; the condition legend with its fixed colours and dash patterns | done |
| Methodology | `/methodology` | `/api/methodology` rendered as cards: each definition, the reason for it, and its machine-readable values | done |

### Where numbers come from

Every number in the app is served by the API, with exactly one exception:
the **Visibility Lab toy**, where the user invents a scenario the backend has
never seen. That number is computed by `src/lib/visibility.ts`, a direct
mirror of `visibility_of` in `backend/src/fraudcamp/visibility.py`, and it is
tested against the same cases as the Python function. Nothing else on any
page is computed locally, and no page ever displays a placeholder value as
though it were a result.

### Theme and colour system

`src/theme.ts` is the single source for every series colour: one fixed colour
per institution (8), per condition (4), and per visibility bin (4). Chart
chrome and ink live as CSS custom properties in `src/index.css`, redefined
under `.dark` so the light/dark swap happens in one place.

Colours come from a validated categorical palette, with both light and dark
steps checked against the chart surface for lightness band, chroma floor,
colour-vision-deficiency separation, normal-vision separation, and contrast.

**Colour is never the only cue**, as the spec requires — and in one case it
*cannot* be. Eight categorical hues cannot be told apart reliably under
colour-vision deficiency when any two of them may appear side by side (the
validator fails that case for any ordering of eight hues). So institution
identity is carried **label-first**: every institution mark also shows its
label (`I0`–`I7`) in badges, legends and graph nodes, with colour as the
secondary cue. Conditions likewise each carry a line dash pattern plus a
label, and visibility bins use an ordered single-hue ramp (which reverses
direction in dark mode so the "more visible" end always reads strongest
against its own background) plus their written range.

### Accessibility

Keyboard navigation throughout (including a skip-to-content link and
keyboard-activatable table rows), visible focus rings, `aria-sort` on
sortable columns, `aria-live` on the result count and API status, table
captions, `role="alert"` on errors, and `prefers-reduced-motion` honoured.
Layout is responsive from phone width up, with the sidebar collapsing to a
toggle below `lg`.

## Results schema

Later experiment phases (4–5) must write exactly this shape into
`backend/artifacts/results/`. Nothing in this section is generated yet —
the Results Dashboard frontend page renders an empty state until these
files exist.

**`results/runs.parquet`** — one row per `(condition, seed, visibility_bin,
group, test_subset)`:

| Column | Meaning |
|---|---|
| `condition` | one of `isolated`, `fedavg_only`, `fedavg_embedding`, `centralized` |
| `seed` | experiment seed, one of `0,1,2,3,4` |
| `visibility_bin` | one of `"100", "75", "50", "low"` |
| `group` | `hub` or `fragmentable` (control group = `hub` + `unfragmentable`) |
| `test_subset` | `"all"`, `"fully_observed"`, `"no_shared_accounts"`, or `"oracle_reachable"` |
| `campaign_recall` | fraction of eligible campaigns detected by deadline |
| `campaign_precision` | fraction of detections that are true positives |
| `false_alarms` | count of false-positive detections |
| `median_lead_time_h` | median lead time in hours, among detected campaigns |
| `median_normalized_lead_time` | median lead time normalized by campaign duration |
| `median_frac_observed_at_detection` | median fraction of campaign transactions observed at detection |
| `oracle_recall` | the oracle's recall on the same split, lookback and subset: the ceiling |
| `recall_relative_to_ceiling` | `campaign_recall / oracle_recall`, the honest fraction achieved |

**`results/detections.parquet`** — one row per `(condition, seed, target,
campaign_id)`:

| Column | Meaning |
|---|---|
| `condition` | as above |
| `seed` | as above |
| `target` | visibility target used for this run (`1.0, 0.75, 0.5, 0.25`) |
| `campaign_id` | campaign identifier |
| `detected` | bool |
| `detection_time` | timestamp of detection, if any |
| `lead_time_h` | hours between detection and true completion |
| `normalized_lead_time` | `lead_time_h` normalized by campaign duration |
| `frac_observed` | fraction of the campaign's transactions observed at detection time |

## Testing

- **Backend unit tests** (`backend/tests/test_{load_data,campaigns,splits,institutions,visibility}.py`)
  on tiny hand-made fixtures: pattern parsing, base_type normalization,
  leading-zero banks, cutoff, eval_ok, splits, volume balancing,
  visibility (`A->B->C` chain = 1.0, fan-out = 1.0), conflict resolution,
  recomputation.
- **Backend leakage tests** (`test_features.py`, `test_windows.py`), written
  as properties rather than spot checks, because a leak is easier to prove
  by invariance than by inspection:
  - **No future.** Deleting every transaction from `t` onward must not
    change a single number in either matrix — and a sharper version sets the
    post-`t` rows to absurd values (1e12 amounts, an invented currency, all
    labels flipped to 1) and requires the features to be bit-identical.
  - **No labels.** Flipping every `Is Laundering` leaves the features
    identical while the targets differ.
  - **No identity.** Relabelling every account leaves the edge features
    identical and the set of node rows unchanged (only their order moves);
    renumbering banks while preserving which pairs differ leaves everything
    identical, since only the `!=` equality is permitted.
  - **No training data from Sept 5 onward**, checked over every training
    window; and no window of any lookback reaches at or past its `t`.
  - **Scaler provenance.** Fitting on a validation or test window raises;
    fitting is unchanged by whether later data exists in the dataframe at
    all; and the scaler's identity columns are exactly the non-continuous
    features.
  - Plus the grid's alignment, 6-hour spacing, inclusive split boundaries,
    partitioning, that longer lookbacks are supersets of shorter ones, and
    that unseen categories land in the `__other__` column without shifting
    the known ones.

  **Verified by deliberately introducing leaks** (2026-10-09), the same way
  the determinism suite was checked, because a leakage test that cannot fail
  is worthless:

  | Injected leak | Caught by |
  |---|---|
  | `Is Laundering` added to the edge features | `test_labels_do_not_leak_into_features` |
  | window upper bound `ts <= t` instead of `ts < t` | `test_window_excludes_its_own_detection_time`, and `test_a_transaction_stamped_exactly_at_t_is_treated_as_future` |
  | `From Bank` added as a numeric feature | `test_no_identity_feature_names`, `test_bank_identity_does_not_leak_beyond_the_equality_flag` |

  The off-by-one leak initially escaped the *feature-level* future test,
  because the fixture had no transaction stamped exactly on the detection
  time being used, so the boundary was never exercised where it matters.
  `test_a_transaction_stamped_exactly_at_t_is_treated_as_future` was added
  to close that, and confirmed to fail under the same injected leak.
- **Backend tau and budget tests** (`test_tau_and_budgets.py`, 22 tests):
  each level of the tie-break in isolation, that precision outranks the
  tau preference rather than being overridden by it, and that the result is
  **independent of grid order** under four different orderings — the whole
  reason the tie-break was fixed. Then the budget selection at each frozen
  budget, the inclusive boundary, an unreachable budget returning `None`
  rather than approximating, the curve sorted for plotting, and the
  motivating case written as a test: of two detectors the profligate one has
  the higher recall and is the one the budget rejects. Then the model grid:
  that it is frozen and reaches below the sanity grid's floor, that a tau at
  either end is reported as an edge, that **caching the scorer cannot change
  the curve** — the cached and uncached curves are compared row by row, and
  the cached run is shown to do exactly one scoring call per window instead
  of one per (window, tau) — that the cache raises if a window changes size
  under a key it has already answered, and that every curve row records what
  that tau cost.
- **Backend GNN tests** (`test_gnn.py`, 25 tests): causality — a
  transaction stamped exactly `t` is added to the data and the window graph
  does not grow — and that early stopping never sees a test detection time,
  which is the leakage trap of this sub-stage since edge-level AUPRC reads
  every label in a window. Then that no account, bank or campaign name
  reaches the inputs and no parameter is account-vocabulary sized; that
  `log1p` is applied to the four count columns and not to the already-logged
  amounts, with the mechanism tested on a power-law column where it cuts the
  maximum z-score five-fold but demonstrably does **not** bound it, which is
  why LayerNorm is kept; that the balanced loss is `ln 2` at initialisation
  for a 100-edge and a 100,000-edge window alike, that its per-sample weight
  ratio is exactly `n_neg / n_pos` (checked through the gradients), and that
  a window with no positives still has a finite loss; that average precision
  matches hand-computed values and is NaN without positives; that scores
  number `E` rather than the doubled `2E` and line up positionally; that the
  no-format variant drops exactly the `fmt_*` columns including
  `fmt___other__` and leaves labels, graph and node features untouched; that
  a saved model reloads to identical scores while a half-written one is not
  counted as finished; and that `max |logit|` stays under 100 through
  training, which is the fix working.
- **Backend federation-view tests** (`test_federation_views.py`, 31 tests,
  stage 4.0): the three properties the stage is defined by — a view holds
  **exactly** the rows that institution is an endpoint of (checked both ways:
  every row inside the view qualifies, and every row outside does not), the
  union of the views is the whole dataset, and a campaign's visibility
  recomputed **from the views** equals the achieved visibility the pipeline
  records, at every one of the 12 `(seed, target)` combinations. The last is a
  genuine cross-check, because the pipeline reaches that number through a
  campaign's pattern edge list and the test reaches it by counting rows of the
  tagged transaction table. Then: that a view is a pure row subset adding no
  column, so institution identity cannot become a feature; that a transaction
  is seen by exactly two institutions when its endpoints differ and one when
  they do not; that the fast `all_views` path and the per-institution path
  agree frame for frame; that Phase 4 agrees row for row with **Phase 2's own**
  `visibility.visible_transactions`, so there is only one notion of "sees" in
  the project; that the Phase 3 featuriser accepts a view unchanged and that a
  boundary account really does lose degree in a view, which is the deficiency
  stage 4.1's exchange condition exists to repair; that `all_views` returns
  all `K` entries even when some are empty; that views are reproducible from
  the seed and that different seeds give different views; and that the load
  report's per-institution rows sum back between 1× and 2× the central total.
  **Proven able to fail** by mutating the real source, not a stand-in:
  reducing `visible_mask` to sender-only breaks 4 tests, looping
  `range(k - 1)` in `all_views` breaks 2, and replacing the `max` over
  institutions with a `mean` breaks 13.
- **Backend isolated-condition tests** (`test_federation_isolated.py`, 49
  tests, stage 4.1): that a masked scorer scores the visible rows and
  **zeroes the rest**, that the scores land on the rows they describe (the
  values are row-identifying, so a misalignment shows), and that the clusters
  it produces are **identical** to the clusters extracted from the view alone
  — which is what "a cluster can only form inside the view" means
  operationally. That the ground truth stays **global**: on a fixture where a
  cluster touches unassigned laundering the institution cannot see, the
  classification is `ambiguous` under the global truth and `false_alarm`
  under the view's, so the rejected design is shown getting it wrong rather
  than argued about. That `oracle_view_scorer` is the oracle on the view and
  nothing more, and that on a four-account chain spread one account per
  institution the centralized oracle detects the campaign while only the two
  institutions holding a **middle** account can — four of eight have a
  ceiling of 0 on it, which is why a ceiling is never shared. That the union
  detects what any institution detects, at the **earliest** time, with ties
  broken to the lowest institution so a dict order cannot change a result,
  and that it **deduplicates** a cluster two institutions both raise. That
  the pooled mean carries both denominators, enters an untrained institution
  at 0, and excludes an undefined cell from both means while listing it. And
  on a whole cell: that `run_cell` emits every report, that the union never
  detects less than its best institution, that the pooled rows are a function
  of the per-institution rows above them, that the outcome rows carry every
  key a later paired comparison needs, and that two runs at one seed agree —
  including the union's credited institutions, which a non-deterministic
  tie-break would change. **Proven able to fail** against the same fixtures:
  a scorer that fills positions instead of rows leaves non-zero scores on
  invisible rows, a union that sums instead of deduplicating disagrees with
  the deduplicated count, and an untrained institution recorded as undefined
  lifts the pooled mean from 0.40 to 0.80. And the grid-edge policy, with tau
  selection **stubbed** so the tests are about the policy rather than about
  coaxing a fixture into choosing a particular threshold: that a tau at the
  top of the grid makes every operating point undefined, carrying its rejected
  tau and its reason and leaving the pooled means empty rather than 0; that a
  bottom-edge F1 tau is flagged while a bottom-edge **budget** tau is not,
  because a loose budget is not a missing optimum; that `tau_grid_edge`
  follows whatever grid is in force, so extending the grid moves the edge
  instead of leaving the check behind; and that a tau beyond the grid is filed
  under its own reason and never as an unaffordable budget. And the
  budget-binding audit: that a budget tau at the bottom of the grid is
  recorded as **not binding** while one inside it is, that the F1 point
  reports no binding fraction rather than a misleading zero, and that every
  pooled budget number's binding count is taken over **that mean's own**
  cells — which is not always the same set, since a cell whose own ceiling is
  0 leaves the relative mean but not the recall mean.
- **Backend cross-model comparison tests** (`test_compare_models.py`, 22
  tests): the three that matter are the ones whose failure would be
  invisible. That a per-campaign record survives a CSV round trip with
  `detected` intact — the string `"False"` is truthy, so a careless parse
  reports every campaign detected and a recall of 1.0, and because pandas
  usually infers a real boolean column and would hide that, the guard is
  tested through a file read as text and through records whose flag is
  already a string. That a comparison run from two files is **identical** to
  the same comparison in process, median and CI bound for bound, so rule 3
  holds across sessions and machines rather than only inside one run. And
  that two detectors tagged into one match key are **refused** rather than
  silently mixed into one paired set, which is how an ablation arm or a
  variant would otherwise disappear into a mixture. Then the sign
  convention (`b − a`, so positive means the second detected earlier,
  checked by swapping the inputs), that unmatched seeds are not compared and
  are reported instead, that the two ablation arms are compared arm by arm,
  and that coverage is reported by campaign id each way. Then the edge
  metrics: average precision against hand-computed values, NaN rather than
  0.0 where a window holds no positive, a lift of about 1 for a random
  ranker at a 0.1% positive rate, that the pooled row is **recomputed**
  rather than averaged over windows, that a scorer returning the wrong
  number of scores raises, and that the GNN's early-stopping metric and this
  diagnostic are the *same function object*. Then cluster shape: that it
  counts only its own kind, that two runs matching on false-alarm count can
  differ entirely in size distribution — the case the measure exists for —
  and that an empty distribution reports no clusters rather than failing.
  Each of the three leading guards was confirmed to fail with the guard
  removed.
- **Backend baseline tests** (`test_xgb_baseline.py`, 20 tests): the
  things that would quietly invalidate a result rather than the model's
  accuracy, which is measured on the full data and not asserted in a unit
  test. That training uses only rule-3-valid training detection times (13
  at L = 24) and that a feature spec cannot be fitted outside training;
  that the class weight is per window and not pooled; that no account,
  bank, institution, campaign or label name reaches the feature matrix;
  that scores line up positionally with the window's rows, checked against
  a column whose relationship to the score is known rather than by
  comparing a reversed input to a reversed output, which would cancel; that
  an empty window scores to an empty array; that the same seed gives the
  same model; that save/load round-trips to identical scores; that a
  mismatched spec is refused instead of scored; that the model chooses no
  threshold of its own; and that it plugs into `evaluate_split` with no
  model-specific path. Then the ablation: that it drops every `fmt_*`
  column **including `fmt___other__`** and nothing else (currencies, the
  one-hot block's neighbours, survive); that it changes only the columns,
  with labels, weights, windows and per-window stats identical and the kept
  columns equal to a slice of the original matrix rather than recomputed;
  that the full variant is a no-op view and slicing twice is free, so five
  seeds share one matrix without copying it; that an ablated model trains,
  scores and round-trips carrying its variant; that an unknown variant is
  refused; and that the variants and seeds are frozen and the variant names
  are not the four federated conditions. **Proven able to fail:** dropping
  the rule-3 filter fails the training-times test, and permuting the
  scorer's output fails the alignment test.
- **Backend paired-comparison tests** (`test_paired_comparison.py`, 15
  tests): two are constructed so that a shortcut gives the wrong answer.
  The second pins rule 3: C is a reference both detectors are scored
  against, A ties with C on two campaigns and is 50h later on two more that
  only it reaches, B ties with C on the same two and misses the rest — so
  `A vs C` is −25h and `B vs C` is 0h, and subtracting them says B is 25h
  earlier, while the direct comparison is a tie with A simply covering more.
  The first is constructed so that the *unpaired* medians give
  the wrong answer — B detects everything A detects at exactly the same time,
  plus one campaign only detectable late, so medians make B look 45 hours
  worse while the paired difference is 0.0h with one extra detection. Then
  the sign convention in both directions, coverage counted separately and by
  id, campaigns neither side detects excluded but counted, campaigns missing
  from one evaluation ignored rather than treated as misses, no shared
  detections yielding `None` instead of a number, the normalized and
  `frac_observed` pairings, a missing normalized value not sinking the hours
  comparison, identical detectors giving a zero interval, the interval being
  a function of the seed alone, `describe_paired_comparison` refusing a
  direction when zero is inside the interval and stating one when it is not,
  and `as_dict` staying flat enough for a CSV row. One test runs the real
  oracle through `evaluate_split` at both lookbacks on a built world where a
  campaign's 30-hour gaps put it beyond any 24h window, checking it surfaces
  as coverage rather than as a lead-time change. **Proven able to fail:**
  making the comparison unpaired fails 4 of the 14.
- **Backend oracle-diagnosis tests** (`test_oracle_diagnose.py`, 14 tests):
  each of the four reasons on a hand-built case where the answer follows
  from the construction — 40-hour gaps for `temporal_sparsity`, a campaign
  swallowed by an unassigned-laundering chain for `purity_failure`, a
  deadline before the first usable window for `late_only` — plus that a
  longer lookback rescues a sparse campaign, that a *detected* campaign is
  never diagnosed as sparse, that a genuine miss is never `unexplained`, and
  that running a diagnosis leaves the evaluation's verdict untouched. Then
  the two sparsity reasons: three disjoint pairs that no lookback can ever
  connect are `structurally_disconnected`, a 40-hour-gap chain is `slow`,
  and one test isolates the single thing that separates them by holding the
  miss fixed and varying only the pooled connectivity. For false alarms,
  that a cluster can fail coverage while *passing* purity — the case the old
  summary line contradicted itself over — each failing condition named for
  the binding bound, and that the classification agrees with
  `cluster_hits_campaign` on five hand-built clusters rather than
  re-implementing the thresholds.
- **Backend evaluation tests** (`test_evaluation.py`, 37 tests): cluster
  extraction (tau threshold, transitive joining, the >= 3 account minimum,
  direction-independence, determinism); the matching rule at and around both
  of its thresholds; classification of all four outcome kinds, including
  that a cluster hitting both an evaluated-split and another-split campaign
  is credited only to the evaluated split; and metrics, with the bootstrap
  CI shown to be seeded and to bracket its statistic. The end-to-end cases
  are hand-built with timestamps chosen so the answer is checkable on
  paper — one campaign is asserted to be detected at Sept 6 12:00 with
  lead time exactly 32.0h, normalized 32/37, and `frac_observed` 0.75; the
  same campaign with no later transactions has its deadline pass first and
  is asserted **missed**; an unassigned-laundering cluster is asserted
  `ambiguous` with false alarms still zero; and a train campaign inside a
  test window is asserted to produce an other-split hit rather than a false
  alarm.
- **Backend evaluation-rule tests** (`test_evaluation_rules.py`, 44 tests)
  cover the three rules frozen on 2026-10-10: that a same-split hit is a
  hit and a different-split (or no-split) hit is an `other_split_hit`; that
  the validation horizon runs to Sept 8 with an exclusive start and
  inclusive end, reaches past the Sept 5–6 data split, and overlaps the test
  horizon by exactly 8 times; that the test horizon is unchanged; that the
  stress horizon runs `(Sept 8, CUTOFF]` over 12 times, abuts validation
  without overlapping it and sits strictly inside test; that training has no
  horizon and asking raises; that the lookback candidates are exactly
  {24, 48} with 72 excluded-but-measured and the two sets disjoint; and that
  every training detection time has its full lookback, with the counts
  13 / 9 / 5 pinned for L = 24 / 48 / 72, longer lookbacks giving strict
  subsets, evaluation times unaffected, and the *unfiltered* grid shown to
  contain short windows so the filter is demonstrably doing work.

  **Verified by deliberate violation** (2026-10-10), as with the leakage and
  determinism suites:

  | Injected violation | Tests that failed |
  |---|---|
  | `hit_kind` returns `"hit"` for every match | 7 (`test_a_hit_on_a_different_split_is_an_other_split_hit`, all cases) |
  | validation horizon capped at Sept 6 | 4, incl. the overlap and past-the-split tests |
  | full-lookback filter removed | 8, incl. the pinned 13/9/5 counts |
  | stress horizon starting Sept 6 instead of Sept 8 | 4, incl. the abuts-validation and inside-test tests |
  | L = 72 left in as a candidate | 3, incl. the minimum-training-windows guard |

- **Backend determinism tests** (`test_determinism.py`): the visibility build
  must be reproducible from its seed alone. Because one process has one hash
  seed, in-process tests cannot detect hash-order dependence, so these run
  the build in **subprocesses** with `PYTHONHASHSEED=1/2/3` and require the
  account order, the account-to-institution map, the achieved visibilities,
  the unfragmentable count and the whole serialised payload to be identical.
  Also covers two in-process runs at each of the four targets, and asserts
  the accounts invariant (sorted sequence, never a set) directly. Verified to
  *fail* when the old set-iteration is reintroduced — 4 of the 10 break,
  including the byte-identical check.
- **Backend pipeline and export tests** (`test_pipeline.py`,
  `test_export.py`) run the whole pipeline against the `mini_dataset`
  fixture — a synthetic 18-row, 4-campaign dataset built in `conftest.py`
  that deliberately covers a hub campaign, a fragmentable campaign, a
  too-small (non-`eval_ok`) campaign, a test campaign sharing an account
  with a train campaign, an unassigned laundering row, a post-cutoff row,
  and a bank that appears only after the cutoff. They assert every
  artifact's columns and contents, that `results/` stays empty, that two
  runs produce byte-identical tables, and that different seeds actually
  produce different assignments.
- **Backend API tests** (`test_api.py`) with FastAPI `TestClient` against a
  fixture artifact set produced by the **real** export, so the API is
  tested against artifacts of exactly the shape the pipeline writes.
  Covers health with and without artifacts, the 503-with-instructions path
  when nothing is exported, summary, campaign filtering/sorting/paging/
  search, campaign detail, per-campaign visibility (including that
  `visible_txn_indices` agree with the detail endpoint and that achieved
  visibility equals the best institution's share), the distribution
  endpoint, methodology values matching `constants`, the results 404s,
  OpenAPI/docs, and the CORS header.
- **Backend full-data regression tests** (`backend/tests/test_fulldata.py`,
  `@pytest.mark.fulldata`): one parametrized test per number in
  [Verified numbers](#verified-numbers), so a failure names the exact metric
  rather than one assertion failing for all of them. Expectations come from
  `fraudcamp.regression`. The suite builds the pipeline once and, when
  `FRAUDCAMP_REGRESSION_OUT` is set, writes the computed numbers as JSON so
  the Kaggle runner can print its table without a second full build. Skips
  automatically when the dataset is absent.
  > **Confirmed on 2026-10-08:** a Kaggle `verify` run reproduced all 23
  > numbers (pytest exit 0, pandas 2.3.3, 39.3s, 3,207 MB peak). The report
  > is kept at `docs/reference/verify_report.md`. They still skip on any
  > machine without the full dataset, which is every local machine.
- **Frontend tests** (Vitest + React Testing Library), in `frontend/src`:
  - `pages/campaignFilters.test.ts` — explorer filter logic: query building
    (including that a `false` boolean survives rather than being dropped as
    empty), chip labelling, clearing a filter back to `null` not `false`, and
    sort toggling.
  - `components/states.test.tsx` — empty states, and that a 503 is presented
    as "not exported yet" with the API's own message rather than as a crash.
  - `pages/pages.render.test.tsx` — render smoke tests mounting the real
    Home, Dataset and Campaign Explorer pages against a stubbed API, checking
    the research question, real statistics, pipeline status, cutoff
    explanation, split/group breakdowns, the result count, and that every
    table row is a keyboard-reachable link.
  - `lib/visibility.test.ts` — the toy visibility function against the same
    cases as the Python original: chain `A->B->C` = 1.0, fan-out = 1.0, the
    no-overlap case = 1/3, the bin thresholds, and per-institution visible
    subsets. It also pins two results that are easy to get wrong: a
    four-account cycle **cannot** go below 0.75 across two banks (the
    boundary transactions stay visible to both), and reaches 0.5 only once
    there are four banks — which matches what the backend pipeline produces
    for the same cycle in the test fixture.
  - `pages/stage5.render.test.tsx` — Campaign Detail (loads, defaults to the
    natural split with the seed selector disabled, shows achieved visibility
    and bin after choosing a target, reports "this bank sees 2 of 3" when a
    bank is selected, explains each metadata flag, and shows a detection
    empty state), Visibility Lab (live recomputation as accounts move, the
    hub shape staying at 100%, and the real distributions rendering), Results
    (the not-available-yet state, five figure outlines each with a
    how-to-read note, the four named conditions, and that it does *not* claim
    results are missing when the API has some), and Methodology (each
    definition with its reason and values, plus the not-a-production-system
    note). Cytoscape needs a real canvas, so the graph component itself is
    stubbed in these tests.

**Current pass status (2026-11-16):**
- Backend: `python -m pytest tests/` from `backend/` → **471 passed, 25
  skipped**, 0 failed.

  **A missing dependency that `requirements.txt` declares FAILS the run.** It
  does not skip the suites that need it. `tests/conftest.py` reads
  `requirements.txt` at `pytest_configure`, and a gap aborts with exit **4**
  naming what is missing and the install command. The reason, recorded
  2026-11-18 after it happened: a local `.venv` was missing xgboost, torch and
  torch_geometric, and the suite reported **445 passed, 26 skipped** and exit
  0 — indistinguishable at a glance from the run before it, except that the
  whole federation suite and the whole GNN suite had not executed. These tests
  are the guard on most of the frozen definitions in this project, so an
  incomplete run that exits 0 is worse than one that fails. `importorskip` is
  the right tool for a dependency that may genuinely be absent and the wrong
  one for a dependency this project declares.

  `pytest --allow-missing-deps` restores the old skipping behaviour and prints
  an `INCOMPLETE RUN` banner. **A count taken under that flag is not a suite
  result and is never recorded as one.**

  **Every run prints its skips broken down by reason**, because "25 skipped"
  and "64 skipped" otherwise look like the same kind of result:

  ```
  ------------------------------ skips, by reason -------------------------------
      25  full dataset not available locally
  ```

  Those 25 are `test_fulldata.py`, which needs the dataset that only exists on
  Kaggle; all 24 of its numbers passed there on 2026-10-08/09. **Any other
  reason in that list is worth reading before the count is quoted.**

  **`scipy` is deliberately not declared**, and is the one dependency skip the
  suite may take quietly. `evaluation.clusters` labels connected components
  with scipy when it is installed and with a pure-Python pass when it is not,
  and `test_scipy_and_python_component_labellings_agree` checks the two agree —
  so it is a genuine optional accelerator rather than a missing requirement.
  `httpx` was undeclared until 2026-11-18, which was loud rather than quiet:
  starlette's `TestClient` runs on it, so `test_api.py` and
  `test_demo_panel.py` failed at *collection* with an error about starlette.
  It is declared now.
- Frontend: `npm run test` from `frontend/` → **56 passed**, 0 failed.
  `npm run build` (tsc + bundle) and `npm run lint` both clean
  (re-checked 2026-11-16, after the demo-readiness fixes and the live
  panel's presentation rebuild). Three of those tests are new that day: the
  panel opens on the setting where the two modes differ, both modes are shown
  at once with the differing rows marked, and the cluster table leads with the
  matched cluster while keeping the rest behind its disclosure. A fourth
  checks the agreement note: absent on a listed setting, present with the
  manifest's own counts off one, and one click returns to the opening
  setting.

**Browser verification (2026-11-14).** The pages have now been opened in a
real browser — headless Chrome driven over the DevTools protocol, which needs
no new dependency — and the **Cytoscape graph has been seen rendering**. What
was checked, and what it found:

- All six pages render with **no exceptions and no failed requests**. First
  render: Campaign Explorer with no filters **153 ms**, the heaviest campaign
  (239 — 45 accounts, 30 transactions) **198 ms**, Visibility Lab **272 ms**.
- The graph was rendered for eight hand-picked cases: a cycle, a fan-out, the
  largest campaign, the smallest (1 transaction, 2 accounts), a post-cutoff
  campaign whose `split` is `null`, and campaigns carrying a **self-transfer**
  (`src == dst`) and a **duplicate account pair**. All drew correctly;
  self-loops render as loop arcs and reciprocal edges separate under
  `curve-style: bezier`.
- Separately, **all 370 campaigns** were built headlessly through the same
  element construction and per-`base_type` layout the component uses: no
  throw, no non-finite position, no overlapping nodes, correct node and edge
  counts, mean layout 1.16 ms and worst 18.6 ms. The three layouts are
  discrete and synchronous with `animate: false`, so there is no force
  simulation that could fail to settle.
- Error and empty states were exercised against a live backend: a 404 campaign
  gives a clean alert in ~1.1 s, a **fully unreachable backend** puts "Could
  not reach the API at http://localhost:8000" on every page within ~150 ms with
  the status chip reading "API unreachable", the results 404 gives the empty
  state, and a slow API shows "Loading campaign...".
- **Two defects found.** A CYCLE does not read as a ring — still open, and
  still recorded under
  §[Known limitations](#known-limitations-and-open-questions). A non-numeric id
  in the URL (`/campaigns/abc`) left the main panel empty with no message,
  because `Number('abc')` is `NaN`, the query is disabled, and
  `CampaignDetailPage` returned `null` — **fixed 2026-11-16**, it now renders
  "Not a campaign id" with a link back to the list.

**Browser verification (2026-11-16), the demo-readiness walk.** The whole
faculty demo was walked end to end in headless Chrome over CDP against a live
backend, and every expected value was read back out of the rendered DOM and
compared with the API rather than inspected in the source.

- **Zero uncaught exceptions on every path**, and after the fixes below,
  **zero console warnings of any kind** (270 before: Cytoscape's
  `institutionLabel` mapper, 34 on campaign 211, 28 on 219, 208 on 241).
- The three demo campaigns render: 211 (17 accounts, 16 transactions),
  241 (26, 13), 219 (7, 7) — graph aria-labels and canvas sizes checked, and
  the hub of 211 seen centred in a screenshot with every node labelled.
- The visibility control changes what is displayed, at every target and on
  every campaign: 241 steps 100% → 77% → 46% → 23% (bins 100/75/50/low) and
  219 steps 100% → 71% → 57% → 29%, each matching
  `/api/campaigns/{id}/visibility` exactly. 211 stays 100% at every target and
  shows the "never reassigned" note, as the control must.
- **"This bank sees X of Y" agrees with the API's `n_visible` on 23 of 23
  bank-campaign pairs** at target 0.25 (8 banks on 211, 8 on 241, 7 on 219).
  The earlier suspicion that these two disagree is not reproducible.
- Explorer filters are live: 25 rows and "370 campaigns" by default,
  5 rows and "5" with Pattern=BIPARTITE and Split=Test, matching
  `/api/campaigns?base_type=BIPARTITE&split=test` → `total: 5`.
- Time replay on 219 runs and stops: 7 of 7 → Play → 4 of 7 at +3 s →
  7 of 7 at +8 s → Show all → Reset view.
- The Visibility Lab toy recomputes live, walking 100% → 83% → 67% → 50%
  (bin 50%, "3 of 6 transactions") as accounts are moved to a third bank.
  It takes **two** accounts in two different banks before the number can
  move, which is correct and looks like a bug if you only move one.
- The live panel works end to end. At the suggested setting
  `2022-09-08 06:00:00, I4`: own model → 17 alerts, demo campaign **missed**,
  purity 0%; averaged → 20 alerts, **found**, purity 100%, coverage 14%,
  66.0 h before the deadline. Toggle measured at **526 ms** end to end
  (backend-reported 347 ms), and 35 ms flipping back onto a warm cache.
- Results still shows the empty state with **no numbers**, and Methodology
  renders 10 definition cards against `/api/methodology`'s `n_entries: 10`.
- Theme toggle works on a live graph: `dark` → light, background
  `rgb(249, 249, 247)`, all three canvases still painted.

Still not verified: human visual judgement on a real display (projector colour,
and edge contrast in light mode), and any browser other than Chrome. The jsdom
tests continue to stub the graph because jsdom has no canvas, so this evidence
is recorded here rather than in the suite.

## Known limitations and open questions

- **Some campaigns are undetectable by construction, and they are not
  randomly distributed.** On the sample's test split, 5 of 56 campaigns are
  `structurally_disconnected`: pooling every one of their own edges before
  the deadline, their largest connected set of accounts is 2, and the rule
  needs 3. All are BIPARTITE and all are `fragmentable`. No model, lookback
  or condition can ever detect them, so they are a fixed floor under every
  result — and because they sit in the group whose fragmentation Phase 5
  studies, they would dilute that comparison if left in the denominator.
  Hence `oracle_reachable`. The full-data split of this floor across all
  three splits needs the next Kaggle run; only the pooled totals (36/30) are
  measured on the full data so far.
- **The baseline's full-data numbers are provisional.** One seed, at
  L = 24 only — so the 0.661 recall, the 0.804-of-ceiling figure and the
  ablation's 11-campaign coverage gap are all subject to change under five
  seeds and the second lookback. Nothing about earliness is established at
  all: the direct paired ablation is −3.0h with a CI of [−12, 0], which
  includes zero.
- **Everything else reported for stage 3.3 comes from the 1% sample** and is
  a **development check, not a result**: the thinned background makes separation artificially easy and
  false alarms artificially scarce, so neither the recall, the
  recall-against-ceiling, the payment-format dominance nor the ablation gap
  is evidence about the method. They are not a bar for stage 3.4.
- **Payment format may be doing most of the work, and it is a synthetic
  artefact.** The IBM generator links laundering strongly to format. That
  is why every model is reported with and without it; if the gap on full
  data is large, the honest reading is that the dataset is more separable
  than the problem, and the no-format numbers are the ones that transfer.
- **The 1% sample keeps every campaign transaction and thins only the
  background**, so it has 53,960 rows at a 5.99% laundering rate against the
  full data's 0.1%. Campaign-level recall and lead time transfer closely —
  it reproduces the full-data test outcomes exactly — but anything involving
  the background does not: false-alarm rates, precision, FA/day and any
  threshold chosen against them are ~60x off and must come from a full-data
  run.
- The pipeline currently targets only `HI-Small`; generalization to
  `HI-Medium`/`HI-Large` or the `LI-*` (low-illicit-ratio) files is
  unverified and deferred to a possible later replication.
- Institution assignment is bank-volume-balanced but not otherwise
  realistic (no real-world bank identities or geography).
- The local-search visibility procedure is a heuristic, not an optimal
  solver; achieved visibility can miss its target, which is why analysis
  uses bins rather than raw targets.
- Detection-window evaluation rules (Phase 3) are specified but not yet
  implemented or validated against the data.
- No model, training, federated-learning or experiment code exists yet. The
  four experimental conditions are defined and the result schema is fixed,
  but nothing has been run, so the project has no findings of any kind.
- **The Phase 3 comparison holds the extraction rule fixed, and that choice
  is not neutral between the two models.** The gate report shows the GNN's
  shortfall is at connected-component extraction rather than edge ranking:
  message passing correlates adjacent edges' scores, so its high scores form
  spurious components where XGBoost's scattered ones do not. The honest
  reading is **"the GNN does not beat the baseline under this extraction
  rule"**, not "graph models do not help here" — a rule less sensitive to
  score correlation might change the verdict, and testing that is future
  work. The rule stays frozen because every earlier result depends on it.
- **The Phase 3 models no longer exist.** The 3.4.4 `models/` trees were not
  kept, so every Phase 3 number is reproducible only by retraining from the
  seeds, the code and the data. That path is demonstrated — the stage 3.3
  retrain reproduced all four configurations to three decimals — but it costs
  a GPU session per lookback plus a CPU session.
- **Phase 4 is scoped down, and every cut is a limitation.** XGBoost only
  (no federated GNN), the full feature set only (no `no_format` arm), **three
  seeds rather than five**, and **one lookback**. The three-seed choice in
  particular gives **wider confidence intervals** than Phase 3's five, so a
  Phase 4 difference smaller than the seed spread must be reported as
  undemonstrated rather than claimed. The single lookback rests on a
  validation margin that did not survive to test. See
  §[Phase 4 frozen scope](#phase-4-frozen-scope).
- **Phase 4's three seeds capture VISIBILITY noise only, and there is a floor
  below which no difference between arms should be read as real.** Every one of
  the 96 boosters is trained at model seed 0 ([O1](#o1-which-model-seeds-the-centralized-arm-uses)),
  so the three Phase 4 seeds vary the visibility assignment and nothing else.
  Model-seed noise is not measured anywhere in Phase 4 — but it *is* measured
  in Phase 3, at centralized: across its five model seeds the same configuration
  gives **0.661-0.696** recall and **0.74-0.78** relative, a spread of **0.035
  recall and 0.040 relative — exactly 2 campaigns of 56.**

  Against the gaps Phase 4 is measuring, that spread is:

  | Gap | Size (relative recall) | Model-seed spread as a fraction of it |
  |---|---:|---|
  | union → centralized (the room 4.2 and 4.3 have to close) | 0.18-0.28 | **a seventh to a fifth** |
  | lone institution → centralized | 0.41-0.47 | about a tenth |

  **So the operative rule for the write-up: a difference between Phase 4 arms
  smaller than ~0.04 relative recall (~0.035 raw, ~2 campaigns of 56) must not
  be reported as a real effect.** It is inside the noise of a quantity Phase 4
  holds fixed and therefore cannot see. This binds the 4.2 − 4.1, 4.3a − 4.1
  and 4.3b − 4.2 contrasts in particular, which are the differences most likely
  to land small.
- **Some per-institution F1 operating points are chosen out of a flat curve,
  and `n_f1_degenerate` is how many.** A starved institution's campaign F1 is
  ~0 at every threshold on the grid — at target 1.0 its own ceiling is 0.139 —
  so the argmax is settled by the deterministic tie-break in
  `evaluation.best_tau` rather than by the data, and the tau it operates at is
  a boundary, not an optimum. Those cells **are** recorded and kept in the
  pooled means ([policy, 2026-11-16](#decided-a-low-edge-f1-tau-is-recorded-and-flagged--2026-11-16)),
  because excluding them would drop exactly the institutions that demonstrate
  what fragmentation costs. The consequence for a reader: **an `f1` row whose
  `n_f1_degenerate` is a large fraction of `n_cells_with_an_f1_curve` is
  reporting the floor of a flat curve, not a tuned detector**, and a
  difference between two arms at that point may be a difference between two
  arbitrary thresholds. The `total_10` point is not affected — its threshold
  comes from the alarm budget — which is part of why both are primary. The
  count is on every pooled, union and comparison row, and the epsilon (0.01)
  was fixed before any cell ran under the policy. How many of the full data's
  96 institution-cells are degenerate is **not yet known**: only
  `t100_s0`/`t100_s1` exist, and the risk is concentrated at target 1.0.
- **The live panel's numbers are only as real as its bundle, and the bundle
  on disk is the 1% sample.** `artifacts/demo_panel/demo_manifest.json`
  records `config: configs/local.yaml`, which is
  `data/sample/HI-Small_Trans.csv` — **53,960 rows against the full
  5,078,345**. Every figure the panel computes is therefore a development
  check. The page carries the warning, but it is phrased conditionally — *"If
  this bundle was built from the 1% sample..."* — and `/api/demo/manifest`
  does not expose the manifest's `config` field, so **the page cannot tell the
  viewer that the answer is yes**. Resolving that would change what the demo
  displays, so it is recorded here and left to a decision. Built from a
  full-data bundle the same panel is a real detection on one window. Either way the
  campaign was **selected for the mechanism** by a stated rule that
  deliberately picks the campaign most spread across institutions, so nothing
  the panel shows is evidence of typicality. That is what the aggregate table
  beneath it is for, and the panel is not shipped without it.
- **Stages 4.2, 4.3 and 4.4 are implemented and tested but have produced no
  full-data numbers at all.** The sample dry run passed end to end; sessions
  D-J have not run. No dry run on the sample yet, no full-data run, no
  comparison report. Everything written about them in this README is about
  what the code does and what the definitions imply, never about a result.
- **Two centralized numbers coexist on purpose: 0.679 / 0.760 and 0.696 /
  0.780.** The first is Phase 3's five-model-seed mean and stays the baseline
  headline; the second is the model-seed-0 comparator every Phase 4 arm is
  measured against ([O1](#o1-which-model-seeds-the-centralized-arm-uses)). They
  differ by the number of model seeds averaged and by nothing else. Neither is
  an error, and the distinction is stated next to both — see [the two
  centralized numbers](#the-two-centralized-numbers-and-why-both-are-right).
  Session B's "0.16-0.26 of relative recall available to 4.2" was quoted
  against 0.760 and becomes **0.18-0.28** against the matched comparator.
- **Stage 4.1's full-data detection numbers cover two of four targets, and
  their reports are not committed yet.** Session B evaluated targets 1.00 and
  0.75; session C evaluates 0.50 and 0.25 and writes the one complete report,
  which is what lands in `docs/reference/`. The session B figures quoted in
  this README were read off its CSVs before those CSVs were committed, and
  they are the only figures here that do not cite a committed file. They are
  to be re-checked against the complete set — including the operating point
  they were read at, which the hand-off did not name, and seed 2, which it did
  not include. Everything at targets 0.50 and 0.25 is still sample-only.
- **Operating-point names changed once mid-phase, and reports written before
  2026-11-15 use the old ones.** The per-institution full-budget points were
  `budget_*`, then `uncapped_*` (2026-11-14), and are `per_inst_*` from
  2026-11-15 ([D6](#decision-log)). Phase 3 evidence in `docs/reference/` uses
  `budget_*` for its single centralized model, and that is a *different*
  operating point from Phase 4's `per_inst_*` — the comparable Phase 4 point
  is `total_10`. Anything regenerated after 2026-11-15 uses `per_inst_*`. Read
  `budget_binding` for whether a cell was actually budgeted; the name says
  only whose budget was applied.
- **The LEVEL of the isolated per-institution mean is not interpretable on its
  own.** `K = 8` is a construction, not a sample of banks, and institution 0 is
  a deterministic hub: the bank-to-institution assignment hands it the
  dataset's largest bank every time, and on the full data it held 44.2% more
  training positives than the cross-institution mean on 2.0% more rows. Only
  **differences against 4.2 and 4.3, paired per institution**, are
  interpretable — there the hub sits on both sides and cancels. No isolated
  level may be quoted as what a bank achieves alone, and no standard error is
  ever taken across the eight institutions. See [the institutions are not
  exchangeable](#the-institutions-are-not-exchangeable-institution-0-holds-the-hub-bank).
- **Phase 4's per-institution training loads are now measured on the full
  data** (stage 4.1 session A, 2026-11-15): ~2.0M rows and 1,003-2,526
  positives per institution-cell, a 0.080% positive rate, class weights
  435-4,015, and no institution starved at any target. The *detection* numbers
  are still sample-only until sessions B and C run. The stage 4.0 sample
  figures remain in the README as the prediction they were, with the sample's
  3.55% positive rate against the full data's 0.102% as the reason their
  absolute values never transferred.
- **The isolated condition's union is not structurally handicapped, which
  constrains what Phase 4 can claim.** Measured on the sample: the union over
  institutions of "this institution's own view holds a connected triple of
  this campaign" **equals the centralized value at every visibility
  target** — an argument from the frozen visibility rule, carried without a
  figure until the full-data run confirms one, because a three-account
  component always contains an account with two campaign counterparties, and
  that account's institution sees both of its edges whatever the assignment
  does. So any benefit `fedavg_exchange` shows over `isolated` cannot be
  attributed to "the cluster could not be assembled from one view"; it has to
  be attributed to **timing** (both edges inside one lookback window),
  **learning** (thin positives) or **weaker features** from a partial view.
  This is a structural proxy on the sample that ignores time, not the
  measured ceiling, and stage 4.1 is what measures the real one.
- **The union's F1 point is priced differently at every visibility target, so
  a cross-target reading of it is confounded by cost and is not made.**
Measured over all twelve cells: the union's F1 point costs
  **1,321-2,119 false alarms a day at target 1.0** against **39-75 at 0.75,
  61-87 at 0.50 and 53-253 at 0.25** — a factor of **5.2 to 54.4** between
  target 1.0 and the rest — for union recall in the same 0.45-0.70 band at
  every target. The recall numbers therefore look comparable and are not.
  **The price is not stable within a target either**: target 0.25 spans
  **4.7x** across its three seeds (252.6 a day at `t025_s0` against 53.3 at
  `t025_s2`), 0.75 spans 1.9x and target 1.0 itself 1.6x, so no single number
  stands for a target's cost. The cause is the target-1.0 starvation regime: an
  institution that sees almost nothing has a nearly flat validation F1 curve
  and is handed a very permissive threshold — 0.05 at `t100_s2` institution
  1, where it alone raises 1,956 of the union's 2,119 summed alarms a day —
  and the union sums what its members raise. The consequences are recorded as
  a [result](#the-full-data-run-session-c2-the-degenerate-regime-is-target-10-only-and-the-unions-f1-point-is-not-comparable-across-targets--done-2026-11-18)
  rather than only here: every union F1 figure is quoted with its realised
  false-alarm rate, and `total_10` — volume-matched by construction, 1.9 to
  4.0 a day at every target — is the point that carries a cross-target
  reading. **Which points are primary was fixed in advance and is not
  changed in response to this**, so the F1 point stays primary and is
  reported with its price. Open: whether the union's F1 point should apply
  the same degenerate-institution handling the pooled mean applies, which is
  [proposed and not implemented](#open-should-the-unions-f1-point-exclude-a-degenerate-institution--proposed-2026-11-18).
- **No stage 4.1 figure may be quoted yet.** Everything measured so far is
  on the 1% sample, whose 3.3% positive rate against the full data's 0.102%
  moves the class weights by an order of magnitude and with them every chosen
  tau — and three of the 32 institution-cells chose the most sensitive
  threshold on the grid, which at full-data prevalence should not happen. The
  ceilings are the one family of figures expected to transfer, because they
  are a property of the campaign edges and the assignment, which the sample
  preserves. Until the Kaggle run, stage 4.1 has **no** reportable result
  except the union-ceiling argument, which rests on the visibility rule rather
  than on data.
- **The condition names in code and in this README do not match yet, and
  4.2 has to settle it.** `constants.CONDITIONS` and the frontend's theme use
  `isolated`, `fedavg_only`, `fedavg_embedding`, `centralized`, while this
  README and the Phase 4 sections use `fedavg` and `fedavg_exchange` for the
  middle two. Only `isolated` is in use so far, and it agrees, so nothing is
  wrong today — but renaming touches the results schema and the frontend, so
  it is done once, deliberately, when 4.2 defines the condition it names,
  rather than silently now.
- **Declared before 4.2 runs: a null result for `fedavg` or
  `fedavg_exchange` is an expected possible outcome and is reported as a
  finding, not treated as a failure to tune.** It follows from two stage 4.1
  findings together. The isolated union already reaches the centralized
  ceiling, so there is no structural headroom for coordination to recover;
  and isolated institutions are **evidence-limited rather than
  alert-limited** — each reaches 0.6-0.9 of its own ceiling, and the alert
  budget binds in 0 of 8 at the per-institution budgets. Any benefit must
  therefore come from **improving the scorer**, not from assembling clusters
  that could not otherwise be assembled and not from relieving alert
  pressure — and nothing guarantees that improvement is large. This is written down **in advance**, on
  2026-11-14, for the same reason equal tuning effort was: a result that only
  counts as a result when it is positive is not a measurement. If a condition
  shows no benefit, nothing is tuned in response and the mechanism is
  diagnosed instead, exactly as the Phase 3 GNN verdict was.
- **Stage 4.1's scope is not settled.** Its instruction asks for five seeds
  and both lookbacks where the frozen Phase 4 scope says three seeds and
  L = 48; the amendment is costed in the proposal (96 cells against 320, and
  ~25-35 CPU hours against ~90-110 for the rest of Phase 4) and **awaits an
  explicit decision**. Whichever is chosen binds 4.2 and 4.3, because two
  conditions are only pairable over identical cells.
- The **1% research sample is present locally** (`backend/data/sample/`), so
  local development runs against the real sample rather than the synthetic
  generator. Stage 3.2's sanity-scorer numbers in this README still come from
  the seeded synthetic dataset and validate the evaluation *code*, not the
  dataset; they have not been re-run on the sample, because the full-data
  `evaluate-scorers` run superseded them.
- The first full-data `features-smoke` run (commit `caae35f`) reported a
  "largest candidate window" that violated rule 3 and was silently clamped.
  Its other figures — 54 edge dims, 13/9/5 usable training times, build
  times — stand; its largest-window line is **superseded** by the corrected
  scan. The original report is kept in `docs/reference/` as the first
  measurement.
- Reproducibility is verified for the visibility search but **only within
  one environment**. The reference digests hold for Python 3.13 / pandas
  2.3.3 / the Kaggle image of 2026-10-09; a different pyarrow could change
  the parquet bytes without changing the data, so a digest mismatch should
  be read as "investigate", not automatically "the search broke". The
  `unfragmentable` count and the achieved-visibility values are the
  environment-independent things to compare.
- **The live panel's aggregate card is empty, and will stay empty until the
  Phase 4 sweep finishes.** This is a limitation of the *evidence*, not of the
  code: there is no full-scale comparison yet, so the panel can show the
  mechanism on one window and cannot say how often it holds. The card states
  that in those words. The development comparison that does exist
  (`phase4_dev/`, 1% sample) is deliberately never substituted — see
  §[Artifacts](#artifacts) for the rule and `artifacts/phase4/` for where the
  real one goes. Until it lands, **no aggregate claim can be made from this
  app**, on screen or in a talk.
- **A CYCLE does not read as a ring, so the topology rationale for Cytoscape
  is only half met.** Measured 2026-11-14 on the real artifacts: `circle`
  layout orders nodes by collection order — `[...accounts].sort()`, i.e.
  alphabetical by account id — rather than by cycle traversal, so most of a
  cycle's edges cut across the interior as chords. Counting edges that join
  two *circle-adjacent* nodes: **campaign 192 5 of 8, campaign 219 5 of 7,
  campaign 181 4 of 10, campaign 37 3 of 7, campaign 62 2 of 6** (steps apart
  per edge for 192: `[1,1,1,1,1,3,3,3]`). The **FAN-OUT star claim holds** —
  `concentric` centres the hub account and the shape is unmistakable — and so
  does the determinism claim, since the same campaign still draws identically
  every time. Fixing it means ordering a cycle's nodes by traversal before
  handing them to `circle`; until then, a demo should not claim the ring is
  visible. Recorded rather than fixed, by decision of 2026-11-14 —
  **re-confirmed 2026-11-16** (219 still joins exactly 5 of 7 circle-adjacent
  pairs) and **still not fixed**, deliberately: changing a layout the night
  before a demo would invalidate the "say this, not that" guidance built
  around it in the run sheet. An hour's work, whenever it is wanted.
- The frontend **has** now been inspected in a real browser (headless Chrome
  over CDP, 2026-11-14, and the whole demo walked again 2026-11-16): all
  pages, the live panel and eight hand-picked campaign graphs render with no
  exceptions and no console warnings, and all 370 campaigns build finite,
  non-overlapping Cytoscape layouts headlessly.
  What remains unverified is **human visual judgement** on a real display —
  colour rendition on a projector, and the low-contrast edge styling in light
  mode — plus every browser other than Chrome. The jsdom tests still stub the
  graph, so the browser evidence lives in this README, not in the suite.
- `backend/artifacts/` is empty on a fresh clone. Both the API and the
  frontend handle that deliberately (503 with the command to run, and an
  honest empty state), but the app shows nothing real until the pipeline has
  been run on Kaggle and the artifacts copied down.

## Future phases

- **Phase 3 — Baselines and evaluation (in progress):** see the Phase 3
  table in [Project status](#project-status). Implements the
  detection-window / matching / lead-time rules above, plus oracle and
  random sanity scorers, an XGBoost baseline and a centralized GNN. Its
  gate question is whether a full-visibility model can discover campaigns
  early at all.
- **Phase 4 — Federated conditions:** FedAvg-only and FedAvg + boundary
  embedding exchange.
- **Phase 5 — Core experiment:** run all four conditions across visibility
  bins, seeds, groups, and test subsets; populate `results/`.
- **Phase 6 — Extensions:** imperfect alignment across institutions,
  adversarial fragmentation, differential-privacy noise on shared
  embeddings/weights.
- **Phase 7 — Analysis and paper:** write up findings against the related
  work positioning in the Research question section.

**Follow-up suggested by the Phase 3 gate report, not attempted here.** The
GNN loses at cluster extraction rather than at edge ranking, because message
passing correlates the scores of adjacent edges and connected-component
extraction turns those correlated neighbourhoods into spurious clusters. The
natural follow-up is therefore **an extraction rule less sensitive to score
correlation** — for example requiring a minimum score margin across a
component, or a density/size prior — or **per-neighbourhood score
calibration** that removes the local correlation before thresholding. Either
would change a frozen definition every existing result depends on, so it is
future work and explicitly **not** a correction to the Phase 3 result: the
comparison reported here is between two models under one fixed extraction
rule, which is what makes it a comparison of models.

## Version history

Tagged points in the repository, newest first. Check one out with
`git checkout <tag>`.

| Tag | Date | What it contains |
|---|---|---|
| `v0.3-phase3` | 2026-11-14 | **Phase 3 complete.** The centralized gate question answered on the full data: the XGBoost baseline reaches 0.679 test recall at L = 48 (0.760 of the oracle ceiling), and the centralized GNN does **not** beat it — 0.525 against 0.654 at a matched 10 false alarms a day. The gate report locates the GNN's shortfall at **cluster extraction rather than edge ranking**, with the mechanism measured. 20 boosters and 20 GNN models trained on the full data across five seeds, two lookbacks and two variants; the stage 3.3 retrain reproduced every recorded number. Phase 4 (federated) has its stage 4.0 data layer built. Still no federated results and no visibility sweep. |
| `v0.2-verified` | 2026-10-09 | Phase 2 verified end to end on the full dataset, and reproducible. All 24 regression numbers pinned and confirmed on Kaggle; the visibility search made deterministic across processes, with reference SHA-256 digests recorded and confirmed across 2 sessions × 3 processes. Still no models and no experiment results. |
| `v0.1-data-pipeline` | 2026-10-08 | Phase 2 complete, plus the stage 3.0 Kaggle runner. The research pipeline (campaign ground truth, splits, topology groups, institutions, visibility), the artifact export, the read-only FastAPI server, and the full React frontend — 69 backend tests and 48 frontend tests passing. **No models and no experiment results**: the four conditions are defined and the result schema is fixed, but nothing has been trained or run, and the full-data regression numbers are still unverified (that is what stage 3.0's Kaggle run is for). |

## Changelog

- **2026-12-10 (stage 4.5 pre-registered: the control group, and the
  confound it is there to answer)** — not run, nothing computed. Stage
  4.4's **+0.308** compares a model trained on **9,111,385** rows against
  institutions trained on **1,003–2,526** positives each, and equal
  ceilings do not address that: the contrast cannot yet separate *sees less*
  from *trained on less*.

  **The hub control group separates them by construction.** Every edge of a
  hub campaign has the hub account as an endpoint, and the frozen visibility
  rule is *sender's institution **or** receiver's* — so the hub holder
  sees **100 %** of that campaign at every visibility target while training
  on one eighth of the data. The difference of differences,
  `G_treatment − G_control`, differences out everything that is not
  visibility. The mechanism is **provable**, so it is asserted as a test on
  the real assignment rather than argued.

  **The outcome that damages the headline is declared first**: a gap in both
  groups at a similar size means +0.308 cannot be attributed to
  fragmentation, and the paper's framing and the project's contribution
  statement both change. Three limits are on the record before any number
  exists — `G_control` is the *non-visibility* difference rather than the
  volume effect specifically; the panel's 1.25-a-day budget share is
  asymmetric across groups and **under-attributes** to visibility, so the
  contrast runs at `total_10`, `per_inst_10` **and** `f1`; and the control
  group holds 20 campaigns against the treatment's 36, so the DiD's floor is
  **0.1000** and a null may be a **resolution** null, which is reported as
  outcome (C) and not as (A).

  **The metric is raw campaign recall.** The per-campaign oracle reach is not
  committed — the outcomes files carry the `normal` and `union` model
  tiers only and the ceilings file has no `group` — so no per-group
  ceiling can be rendered. A difference of differences needs none; the
  limitation is that no per-group level may be quoted as a share of
  reachable.

  **Nothing is quoted until a `control_group` cross-check section covers it**,
  as `centralized` and `comparison` were. The three documents wait on the
  result: the paper's contribution statement is settled **by** this analysis,
  not in advance of it.

- **2026-12-07 (a standalone project document, and the Phase 3 figures
  confirmed for the first time)** —
  [`docs/project_overview.md`](docs/project_overview.md) is the project as a
  reader meets it: the question, the measurement, the four conditions, the
  results, the theorem, what is and is not claimed, and the verification
  practices. **It sits beside this README, which stays authoritative** —
  `CLAUDE.md` says so, the project's update rule is keyed to it, and
  `tests/test_session_facts.py` parses it.

  **The drift between them is prevented by a mechanism, not by care.** A new
  `project_document` cross-check section parses **61** claims out of the
  document and compares each against the artifact it came from; the suite is
  now **746 passed, 0 failed, 0 skipped**. Confirming the document's Phase 3
  figures corrected three of them: the L = 48 GNN deficit is **0.043** and
  not 0.044, the median lead time spans **67.2–68.2 h** rather than
  sitting at 67, and the feature count is **66 at both lookbacks** — the
  58-column matrix is the `no_format` ablation, not L = 24. Volume balance is
  **one endpoint-slot in 106,602**, not “within 3%”, and 4.2's
  per-institution `f1` difference is **+0.040**. The document's *+0.007 at
  L = 24* for the GNN now carries what it costs: **20.3 alert clusters a day
  against 3.8**, inside the seed spread, and behind at a matched budget.

  The theorem is also restated as what it proves — the union reaches **at
  least** what centralized reaches, so nothing is hidden from every bank at
  once — with equality marked as the empirical claim it is, exact on
  `val` and `test` and failing on `stress` in the permitted direction.

  The cross-check reporter was made encoding-safe in passing: a text pin
  containing `≥` killed the run on a cp1252 console **after** every
  check had passed.

  **Correction, same day: `docs/PROJECT_OVERVIEW.md` already existed** —
  an overview written 2026-10-11 at commit `127cf90`, which predates every
  result — and the new document was written over it before its contents
  were read. Nothing is lost (it is in git at that commit), and what was
  still true has been **carried forward**: the positioning against related
  work, the topology control group, a refreshed weaknesses table and the
  glossary. Its roadmap is not restored, because Phase 4 executed it. The
  carried-forward figures are pinned like the rest.

  **And carrying it forward surfaced a real gap**: the contribution
  statement names a **topology split** — fragmentable campaigns against
  a hub control group — and **no reported Phase 4 contrast is split by
  it.** The `group` label is on every committed per-campaign row (test: 36
  fragmentable, 19 hub, 1 unfragmentable), so the split is a reading of
  existing artifacts rather than a new run, but it has not been computed or
  pre-registered. The document says so where the contribution is stated, a
  check asserts that `phase4_compare.csv` carries no `group` column, and no
  topology result is claimed anywhere.

- **2026-12-07 (stage 4.4 is DONE: the result, a narrowed stop, and a
  determinism measurement)** — session F's second run is clean on
  everything the 2026-12-06 fix touched: `pairing_key_audit` reports **1,008
  rows on 1,008 distinct keys**, all four contrasts pair **1,008 for 1,008**,
  and `Fg`'s new section 6 measured the **144** it pre-registers. The
  reproduction gate is **exact again**.

  **THE RESULT.** `centralized − union(isolated)` at `total_10`, test /
  subset `all`, relative: **+0.308**, **12 of 12** cells positive and clearing
  the floor, range **+0.22 to +0.42** — exactly the interval
  pre-registered on 2026-12-01. **FRAGMENTATION COSTS RECALL is met.**
  `centralized − union(fedavg)` is **+0.350**, *wider*, so **FEDERATION
  CLOSES THE GAP is not met**. At `f1` the gaps shrink to **+0.150** and
  **+0.105** and the order reverses — the same f1-versus-budget asymmetry
  stage 4.2 found, recurring in a different pair of arms and **still without
  a mechanism**.

  **A pre-registered stop fired and nothing stopped.**
  `union_ceiling_equals_centralized` returned `agrees: false` and
  `compare-conditions` exited 0. The stop was in the prose and the code wrote
  a field. Now: `compare.ceiling_stop_required`, exit **5**, and the scope
  narrowed to `CEILING_EQUALITY_SPLITS = ("val", "test")` — the splits the
  equality was ever evidenced on, since the 1% sample's 32 comparisons never
  ran `stress`. The exception is explained rather than excused: the union side
  is the union of the **masked** oracles' reach and masking can split an
  impure cluster into a matching one. **0 of 96** in-scope comparisons differ;
  on `stress` it is **57 of 76 against 56 of 76**, and the denominator's share
  of that slice's difference is **+0.0054** / **+0.0080**, below its floor.
  Every difference now carries `pure_detection_difference` on the row.

  **The refit is deterministic on this machine**, measured: two refits
  **1.52× apart on the clock** gave byte-identical boosters and **0
  columns moved** over 336 groups, taus, ceilings and 13,272 outcome rows
  included. At **four threads both times**, so it bounds run-to-run variation
  and not thread sensitivity.

  **Filed and pinned.** Run 2's artifacts under the plain
  `phase4_centralized.*` names with `f_environment.json` beside them, the four
  `phase4_compare*` re-written with the centralized contrasts, run 1's rows
  under `phase4_centralized_run1_*`, and `phase4_centralized_f.tar.gz`
  gitignored. The cross-check gained a **`centralized`** section and grew
  **621 → 685** checks; the manifest records the four renamed names and
  the 70 new ones. The four echoed input files came back **byte-identical** to
  the committed 4.1 and 4.2 arms and were discarded rather than re-committed.

- **2026-12-06 (session F ran, stopped at exit 4, and is fixed for the
  re-run)** — every pre-registered risk came back clean and the run
  stopped on one that had not been named. The reproduction gate is **exact**:
  measured `f1` / test / `all` recall **0.6964285714** against Phase 3's
  **0.6964285714**, delta **0.0000000**, ceiling **0.8928571** and tau
  **0.99** exact, with `Fd2` measuring **xgboost 3.4.1 on both sides** —
  so the library explanation is excluded by measurement rather than argued
  about. All six `Fg` checks passed, `Ff` took **9.2 min** inside the
  15 min–1 h bracket, and then `compare-conditions` exited **4** on
  **336 duplicated pairing keys**, each appearing three times.

  **The cause was a label.** `evaluation.summarize` and
  `evaluation.outcome_records` report `result.seed` — the **detection
  run's** seed, which in every other condition *is* the cell's seed because
  the run happens once per cell. The centralized arm runs once per **model**
  seed and replicates across the grid, and the summary was splatted last, so
  model seed 0 landed in all twelve cells: **1,008 rows on 336 keys**.
  Reproduced on the fixture world first (168 rows on 56 keys, max
  multiplicity 3), then fixed where the row is **written** —
  `_cell_identity(target, seed)` re-applied as the last splat at all three
  sites in `federation/centralized.py`. **Not deduplicated**: 1,008 rows is
  the right number of rows. The tau rows were correct throughout, because
  they never splat a summary, so two of the four CSVs disagreed about which
  cell a row belonged to and nothing compared them.

  **Three checks looked just past it**, which is why three new ones exist:
  `centralized.pairing_key_audit` raises before `run()` returns, so a file
  that fails it cannot be written; `Fg` section 5 re-checks uniqueness and
  completeness on the **written CSV** and requires the report to carry the
  audit; and `Fg` section 6 now pre-registers its **144** pairs, because the
  *“0 of 432 differing”* it printed was the cross product itself.
  Three tests in `tests/test_federation_phase4.py` (**29**, up from 26), one
  of which reinstates the defect and its opposite and asserts the guard goes
  red on both. `centralized.py` is outside `Fb2`'s 17 hashed files — all
  17 verified byte-identical — so the 4.1 and 4.2 arms are untouched and
  §5q's cells need no change. Backend suite **554 passed, 25 skipped**.

  **The re-run buys a measurement, not only a repair:** the refit reproduced
  Phase 3 to the digit, so identical rows on a second run would **measure**
  its determinism on this machine instead of inferring it from one exact
  match — the evidence the unrecorded thread count has never had.

- **2026-12-04 (session F is written: stage 4.4's notebook, twelve cells)** —
  the proposal approved as revised, so this is the notebook. `a`, `b`, `b2`
  and `j` pasted; `c` through `i` as `subprocess.run([...], check=True)` of
  committed files under `backend/scripts/kaggle/f/`. `b2` carries the
  compute-path pin verbatim from D2's, because the centralized arm is scored
  by the same **17** files as the arms it is **subtracted from**. Two input
  rows: the dataset and `4-2-d2-fedavg-t050-t025`; the 4.1 arm comes from the
  clone and `Fc` asserts both of its **sha256** digests before using it.

  **D2's `d2` slot does a different job here.** Its featurisation stop asked
  whether eight specs inside a cell agree; `K = 1` has one booster and one
  spec, so F's `d2` is the **environment gate**: xgboost's version against
  Phase 3's recorded **3.4.1** printed **before anything is fit**, `numpy` and
  `pandas` recorded because Phase 3 did not record them, `os.cpu_count()` and
  the thread count recorded for the first time in this project, and a **stop**
  if less than **18,000 MB** is available against the matrix's measured
  **15,907 MB** peak — a session that dies inside a 234-second fit leaves no
  artifact and no traceback.

  **The reproduction gate is wired as specified**: recall against
  **0.6964285714** at the phase's own floor of **two campaigns**, ceiling
  against **0.8928571** at **5e-4**, with the retrain provenance in the
  report's first paragraph. `Fg` also checks the five other
  mis-specification stops — including the selected tau, because
  `evaluate-centralized` returns **0 only** and would not signal an edge — and
  `Fi` checks that re-running `compare-conditions` left 4.2's contrasts
  **unchanged**, since the same inputs must give the same differences.

  **`tests/test_d2_cells.py` becomes `test_session_cells.py`**, parametrised
  over both sessions rather than copied: **42 tests**, and adding a session is
  now one dict entry. Three of F's cells run against this checkout —
  `fd_preflight.py`, `fe_signals.py` and `fd2_environment.py` — with
  `PHASE4_OUT` pointed at a temporary directory so a cell that writes a record
  cannot write into the repo.

  **And the session-facts mechanism had a gap, found by using it**: its regex
  assumed a session is named like `D1`, so **F** was invisible and the check
  passed by finding nothing to compare. Fixed to `\w+` with the reason in a
  comment, and logged — a mechanism that goes quiet on an unanticipated input
  is the failure that file exists to prevent. It was caught at the cheapest
  possible moment, by the test refusing to pass when F's facts were not yet
  in the README.

  Cross-check **621 passed, 0 failed, 0 skipped**; backend **551 passed, 25
  skipped** (was 518: 42 session-cell tests in place of 14, and F's three
  runnable cells). The run sheet's **129** snippets parse and its 7 anchors
  resolve; README links 291, 0 dangling.

- **2026-12-04 (stage 4.2's result, and a mechanism dropped before
  publication)** — **score averaging does not clear the floor at the primary
  point.** Per-institution `total_10`, test / subset `all`: **−0.0145**
  relative, **−0.0050** raw, 4 positive and 8 negative, **inside its own floor
  in all twelve cells**, and **0 of 132** cells clear it across every slice.
  The pre-registered *does not work*, declared 2026-11-14 with its reason: the
  union's ceiling already equals the centralized ceiling, so there was never
  structural headroom here. The union at the same point is **worse than
  null** — mean **−0.0417**, past the −0.0357 harm line, with **51 of 67**
  floor-clearing cells negative.

  **A mechanism was proposed and did not survive.** The threshold-stability
  reading — that averaging bought stability, not detection, because a budget
  removes selection — failed on both premises when tested against the full
  comparison rather than the 24 headline rows. The arms choose **different**
  taus in 96 of 96 cells at `per_inst_50` and 92 of 96 at `total_10`, so a
  budget fixes the alert volume and not the cut; and the gain sits in the
  **opposite** place from the one predicted — **−0.2436** where 4.1's tau was
  ≤0.2, **+0.0833** where it was >0.9, correlation **+0.376** with 4.1's tau
  level. Nor is the asymmetry f1-versus-budget: **`per_inst_50` beats f1 in 11
  of 11 slices** and is the only per-institution point where any cell clears
  the floor. Published instead: the budget gradient **as a description**, the
  universal tau compression (4.2's cut lower in 88–96 of 96 cells at every
  point) as the one solid fact, and **no mechanism**. 28 cross-checks were
  added with the write-up, not after it.

  **A third timing figure did not transfer.** 7.20 h wall and 6.78 h eval
  against 5.56–6.52 h / 6.30–6.47 h estimated — 11.2% over — because
  `fedavg / isolated` rose to **1.633–1.749** and the **±1.5%** per-cell
  spread measured on D1's two targets is **±8.5%** across four. Logged beside
  the other two with the rule that now fits all four: **clock-to-clock ratios
  transfer, workload ratios do not** (wall/eval has now landed inside
  1.058–1.074 three times). 4.4's own estimate is the second kind.

  **And two things made permanent.** The byte-identity of the 4.1 arm is
  recorded as **four digests** recovered from D2's archive and the committed
  files' hashes are now asserted, so the claim is checkable rather than
  resting on one measurement; and the injection harness that verifies the two
  artifact-reading sections is committed as
  `tests/test_crosscheck_injections.py` — verification in a scratchpad is
  unverified the moment the machine is cleaned. For session F: the
  **xgboost version 3.4.1 is recorded**, so unlike the thread count it can be
  compared and that explanation **pre-excluded**; `numpy` and `pandas` are
  not, and F records all three plus `os.cpu_count()`.

  Cross-check **621 passed, 0 failed, 0 skipped**; backend **518 passed, 25
  skipped** (was 508; the ten injection tests are the difference); README
  links 289, 0 dangling.

- **2026-12-04 (the cross-check covers 4.2's report and the comparison, before
  any figure from them is quoted)** — `twelve_cell_fedavg` (**31** checks) and
  `comparison` (**35**), the fourteenth and fifteenth sections. Together:
  every row count in the twelve-cell report, its six-reloaded / six-evaluated
  split, its exclusion set arriving **by reload**, all **1,152** ceiling rows
  against 4.1's with **0** moved, the **4,032**-row superset relation to D1's
  with no column differing, the degeneracy counts, the panel denominators —
  and the comparison's **8,040** per-institution and **1,008** union pairs
  with **0** dropped, denominator agreement at **0.0** on both columns, the
  **3,864**-row structure, and every floor verdict with the denominator it is
  out of.

  **The undecidable pre-registration came back exactly.** On 2026-11-30, four
  days before the comparison existed, this README derived **168** undecidable
  rows — 84 per-institution groups and 84 union rows, all on
  `stress/fully_observed`, and **0** for the relative metric because that
  slice has no relative rows at all. The comparison reports 168 and 0.

  **Verified by reinstating seven bugs in the DATA, not the code.** These
  sections read committed artifacts, so a code edit proves nothing about them;
  each case copies `docs/reference`, perturbs one thing, points `REFERENCE` at
  the copy and runs the one section. A moved ceiling; a changed row on the
  reload path; a tau back at the grid floor; the two excluded cells paired
  anyway at 8,064; an undecidable row given a verdict; the zero-ceiling slice
  producing relative rows; a disagreeing denominator. **All seven caught**,
  each by the check meant to catch it.

  Cross-check **578 passed, 0 failed, 0 skipped**; manifest **+70**, no
  deletions. The verdict and the runtime follow now that the checks cover
  them.

- **2026-12-04 (D2 landed; its thirteen artifacts are filed under the plain
  names)** — the twelve-cell `fedavg` report and the comparison, filed as
  `docs/reference/phase4_fedavg.*` and `phase4_compare.*`, outcome rows
  included, `phase4_fedavg_d2.tar.gz` gitignored on the same ground as 4.1's
  and D1's bundles. **D1's nine session-scoped files are superseded and
  kept**: they are the record of what D1 produced, and the twelve-cell report
  carries their rows.

  **Two things checked before filing, not after.** The twelve-cell report is
  an **exact superset** of D1's — all **4,032** of D1's summary rows matched
  1:1 on the natural key with **no column differing anywhere**, cleaner than
  4.1's equivalent check, which found a 1-ULP `duration_h` drift on its
  reload path. And the comparison used **the published 4.1 arm**: the
  `phase4_isolated_{summary,union}.csv` returned inside D2's archive are
  **byte-identical** to the committed ones, so every 4.2 − 4.1 difference is
  against exactly the numbers this README publishes.

  **Every pre-registered mis-specification check passed**: ceilings agreeing
  at max disagreement **0.0 over 1,152** cells each side, **8,040**
  per-institution and **1,008** union pairs as pre-registered, **0** dropped,
  and denominator disagreement **0.0** on both `n_campaigns` and
  `oracle_recall`.

  **The result is deliberately not written up in this entry.** The
  `twelve_cell_fedavg` and `comparison` cross-check sections come first, on
  the 2026-11-28 rule that a figure nothing re-derives is asserted on trust;
  the verdict and the runtime analysis follow them.

- **2026-12-01 (the reproduction gate moves to the floor, and the retrain
  provenance is fixed)** — both before approval, and the first is a narrowing
  of a claim rather than a loosening of a standard.

  **The gate.** The question asked first was whether Phase 3's thread count
  could be pinned, which would justify the strict 5e-3 gate. **It cannot**:
  `XGBParams.booster_params()` never sets `nthread`, so XGBoost used whatever
  the session had, and `train_baseline.{csv,json,md}` record the
  hyperparameters, the xgboost version, the row counts, the memory peaks and
  the timings — and **no core or thread count**. The only `os.cpu_count()` in
  the project is in `gpu-check`, a different session on a GPU notebook, and
  uncommitted. So the third explanation for a reproduction mismatch is named
  as **unattributable** rather than pre-excluded.

  And 5e-3 was indefensible for a second reason: campaign recall moves in
  steps of **1/56 = 0.0179**, so a 5e-3 gate could only ever fire on a
  **one-campaign** move — exactly the smallest thing the unexcluded mechanism
  produces. The gate is now the **phase's own frozen floor, 0.0357 — two
  campaigns** — the same quantity every other Phase 4 difference is judged by,
  and a deviation under it is **reported, not attributed**. It cannot change a
  conclusion either: one campaign is ~0.02 relative against an expected effect
  of +0.22 to +0.42, **5–10%** of it. The ceiling half of the check **stays
  strict at 5e-4**, because the ceiling is a deterministic set operation —
  no fit, no threads, no reduction order. F also records `os.cpu_count()` and
  its realised thread count, which cannot pin the past but stops the gap
  repeating.

  **The provenance.** `retrained` is now **keyword-only with no default** on
  `centralized.as_model` and `centralized.run` — a default would have
  reintroduced the defect exactly, since the old hardcoded *"not retrained"*
  was a caller saying nothing and a row claiming something.
  `BOOSTER_SOURCES` holds one sentence per case; every row carries
  `training.source` and `training.retrained`; `run()` reports `retrained`,
  `any_retrained` and `booster_sources` per model seed;
  `booster_provenance()` takes a bool or a per-seed mapping and **raises on a
  missing seed**, because a guess would be written into every row of that
  seed's output as a fact. The runner prints the provenance per seed and a
  retrain says so in the report's first paragraph; the dev chain now derives
  its flag instead of asserting it.

  **This is the third instance of *an intention written as a fact* and the
  first fixed before publication** — no centralized artifact is committed, so
  nothing published was ever wrong, which is the one circumstance in which
  this pattern is cheap to close. Four tests, two of them structural: they
  assert the parameter is keyword-only **with no default**, because that is
  the property rather than the string. Backend **508 passed, 25 skipped**;
  cross-check **512 passed, 0 failed, 0 skipped**.

- **2026-12-01 (4.4 is a train plus an evaluate: the Phase 3 booster was
  never saved)** — asked before approving the proposal, and the repository
  answers it seven ways. `train_baseline.csv` records the booster written to
  `/kaggle/working/models/xgboost_centralized_L48_s0`; §5g runs `train` and
  `evaluate` in **one session**; its what-to-send-back list asks for the
  reports and the CSVs and **not the models**; the GNN sections *do* ask for
  their output to be saved and §5g never does; nothing downstream consumed it;
  no booster is committed here; and the dev chain retrains it. **It only ever
  existed inside a run** — so §5m's *"attach the Phase 3 training output to
  session F"* assumed an output nothing asked anyone to create.

  **The runtime barely moves.** The train leg is **measured** on the full
  data, not estimated: build pipeline **35.7 s**, build the L = 48 matrix
  **114.0 s**, fit the booster **234.5 s** — **6.4 min** in total, so F is
  **~15 min to ~1 h** against the ~2 h §5m allowed. The new constraint is
  **memory**: the matrix peaks at **15,907 MB** of a 30 GB session, the
  largest single step in F and larger than anything 4.1 or 4.2 ran.

  **What does move is the standing of the comparator.** It is now a **refit**
  rather than Phase 3's object. Same config, same seed, same hashed code — so
  it should be bit-identical, and "should" is not "is": XGBoost's
  multi-threaded histogram build need not sum in the same order. So the
  reproduction check is promoted from a report to a **gate**, and two of the
  three explanations for a mismatch are pre-excluded: the tau cannot move
  (superset grid, falling validation curve) and the code cannot have drifted
  (three hashed compute-path files). What is left is non-determinism in the
  refit, which is a finding to report rather than a thing to tune away.

  **And a defect found on the way, left unfixed on purpose.** The runner
  prints *"This is a retrain and the report says so"* — and the report does
  not: `run()` returns no retrain flag, the report files carry none, and
  `as_model` hardcodes *"not retrained"*, false in every row on this path.
  Third instance of 2026-11-30's *intention written as a fact*. It is a
  **prerequisite for F**, not a tidy-up, and 4.4 was asked for as a proposal
  — so it is logged with the fix named rather than applied.

  **14 more cross-checks**, three of them prose checks on the *run sheet*,
  including one that pins a list's wording because what matters is what the
  list does **not** contain. Cross-check **510 passed, 0 failed, 0 skipped**;
  manifest +15 / −1, the deletion being the check whose sentence the revision
  replaced.

- **2026-12-01 (stage 4.4's full-data run, proposed)** — no code, no session,
  and nothing touching the compute path while D2 is in flight. 4.3 is
  deliberately **not** designed: it is sequenced last and droppable, and it
  stays undesigned until 4.2 and 4.4 are both in.

  **The measurement is re-run; the booster is cited.** `evaluate-centralized`
  loads `models/xgboost_centralized_L48_s0` and refuses to train without
  `--retrain`, so 4.4 repeats Phase 3's computation in Phase 4's **shape**,
  not its model. Four reasons it cannot simply be cited, all about shape:
  Phase 3's rows are keyed by model seed, so `compare.paired` has nothing to
  join on; the primary point `total_10` exists **per subset nowhere** in the
  Phase 3 record, because its budget table has no `test_subset` column at
  all; `defined`, `n_campaigns`, the per-subset ceilings and the degeneracy
  flags are absent, and the resolution floor is computed from `n_campaigns`,
  so a cited row could not be floored; and citing the number would make the
  reproduction check compare the record with itself.

  **What it is differenced from, and how.** One family of contrasts,
  `centralized − <condition>` at unit `union_vs_centralized`, paired per
  `(target, seed, point, split, subset)` against each arm's **union** — never
  the per-institution mean, which is the average of a part. Each row is one
  cell, `n_pairs = 1`, and the centralized side has `n_independent_runs = 1`,
  so its spread across the twelve cells is zero by construction and every bit
  of variation is the union's.

  **The ceiling is the centralized one, and that is also the union's.** The
  oracle's reach is a property of which accounts exist, not of who holds them,
  so the union ceiling equals it exactly — 4.1 measured difference 0.0 — which
  is what makes the contrast a pure *detection* difference. **0.8928571, 50 of
  56.**

  **Pre-registered**: +0.22 to +0.42 relative recall at `total_10`, 5.5–10.5×
  the two-campaign floor, from centralized's 0.72 against the union's measured
  0.30–0.50. *"Fragmentation is free"* is declared in advance as a real
  outcome, since the union spends 1.7–4.0 alarms a day of its 10-a-day budget
  where centralized spends 7.58. Six mis-specification stops, and one thing
  named as **not** a defect: relative recall above 1.0 off the
  `oracle_reachable` subset.

  **The reproduction check's benign explanation is pre-excluded**, which is
  what makes it a check: Phase 4's 22-point grid is a **superset** of Phase
  3's 16, and this booster's validation F1 peaks at **0.5886 at tau 0.99** and
  falls to **0.0741 at 0.9999**, where it raises no alerts — so the six extra
  taus cannot move the choice. A mismatch therefore means a different booster
  or a drifted path. It has already failed once, on the 1% sample, for the two
  reasons that make the sample not the full data.

  **34 new cross-checks** re-derive every figure the proposal quotes, five of
  them prose. Cross-check **496 passed, 0 failed, 0 skipped**.

- **2026-12-01 (session facts are pinned across both documents, with the run
  sheet as the single source)** — the narrow fix would have been a test for
  the four Kaggle notebook titles. It would not have caught what actually
  drifted: a **cell list** enumerated in the run sheet and in this README
  with nothing comparing them. `tests/test_session_facts.py` pins the facts
  instead, for **every** run-sheet section with a settings table, by parsing
  them out of the sheet and requiring this README to carry them — the
  notebook title, the Add Input rows, the cell order, and the exit codes the
  session pre-registers. A new session extends the suite with no edit to it.

  **Two of the five checks need no second document.** The order line is
  compared against the cells the section actually contains — which is what
  the 2026-11-30 slip fails on, inside one file — and the settings table's
  `Inputs` row against the same section's rows-to-tick table. §5o gained
  that table and a command name on its exit row so both sessions state the
  facts in one parseable place.

  **Both weaknesses found while building it are measured and recorded.**
  Reinstating the slip left the cross-document check **green**, because the
  changelog entry describing the slip contains the slip's own text — so the
  dated decision-log rows and everything from the Changelog on are cut from
  what is searched: a check on what is true now must not be satisfiable by a
  record of what used to be. And a presence check cannot see a
  *contradiction* — replacing the session table's notebook title with a wrong
  one stayed green, since the right title appears in prose two paragraphs
  above — so the title and the exits are compared **cell by cell** against
  §6's session table, which gained a column for them. Backend **506 passed,
  25 skipped**.

- **2026-12-01 (the Kaggle input rows get their titles, and `5p`'s order line
  gets its twelfth cell)** — the run sheet described what each attachable
  output must contain; it now names it. `4-1-a-train-isolated`,
  `4-2-d1-fedavg-t100-t075` and the `ealtman2019 IBM Transactions for Anti
  Money Laundering` dataset are the three rows D2 ticks, recorded in
  §5p as a table beside what each must still contain — the contents are kept
  as the check, not replaced by the name — and `4-2-d2-fedavg-t050-t025` is
  recorded as D2's own notebook. §5o gains D1's title for the same reason.

  **Corrected in the same step:** §5p's order line read
  `a, b, b2, c, d, d2, e, f, g, h, i` while the section has always carried
  **twelve** cells, `j` being the archive. The line now ends at `j` and says
  so. The README's own enumeration was already right, which is how the slip
  survived.

- **2026-11-30 (D2's cells are committed files, not pasted text)** — `c`,
  `d`, `d2`, `e`, `f`, `g`, `h` and `i` moved into
  `backend/scripts/kaggle/d2/`, 566 lines of pasted notebook Python replaced
  by eight one-line invocations: `subprocess.run([sys.executable,
  "scripts/kaggle/d2/<file>.py"], cwd=..., check=True)`. The bodies are the
  cells' own, unchanged apart from the paths, which now come from
  `d2/paths.py` (`REPO` / `OUT` / `INPUT` / `REF`, defaulting to the Kaggle
  paths the cells carried inline and overridable by `PHASE4_*`).

  **Why it is worth doing:** a pasted cell leaves no diff; a pasted cell
  cannot be run — `d2d_preflight.py` and `d2e_signals.py` are now executed
  against this checkout's committed artifacts by `tests/test_d2_cells.py`;
  and `check=True` stops the session where `!python` prints a traceback and
  lets the next cell run anyway, which on this notebook would mean reading a
  comparison whose input check never passed. Two cells gained a real exit
  decision in the move: `d2f_cells.py` accepts the pre-registered 0 or 3 from
  `evaluate-fedavg` and **stops** on anything else, where the cell only
  printed the code, and `d2h_compare.py` raises `SystemExit` rather than an
  assertion so the message survives `-O`.

  **`a`, `b`, `b2` and `j` stay pasted**, which the new tests pin as a
  decision rather than an omission: `a` is the dataset path and `b` **is**
  the clone, so neither can come from it; `b2` checks the clone's
  capabilities and hashes its compute path, and a check of the clone that
  runs from inside the clone is circular; `j` archives `/kaggle/working`.

  **14 new tests** hold the migration: one checked invocation per cell and
  nothing more in the notebook, no `!python` anywhere in D2, files and cells
  agreeing one-to-one, each file opening with the cell id it came from, the
  four pasted cells still pasted, and the two self-contained cells running
  green. Backend **495 passed, 25 skipped**; the run sheet's 117 snippets
  still parse. The `§5o` heading's anchor changed with its figure, so the one
  inbound link was updated and a harness now checks the sheet's internal
  anchors.

- **2026-11-30 (the runtime calibration did not transfer, and D2's estimate
  is re-derived from D1)** — the plan took `fedavg / isolated` from the 1%
  sample at **1.03-1.12, mean 1.09**, and applied it to 4.1's full-data eval
  sums. D1 measured it at **1.302-1.528, aggregate 1.434** — the sample
  understated it **1.32x** — so its six cells took **6.011 h of evaluation
  and 6.39 h of wall clock** against a planned 4.2-5.1 h, which was this
  section's *fallback* range rather than its fast one.

  **D2, re-derived from D1's own full-data numbers:** 4.1's eval sums for
  targets 0.50 and 0.25 are 14,448.6 s, 4.3% below the six D1 ran; at the
  measured ratio and the measured wall/eval that is **5.56-6.52 h**, and
  D1's own per-cell wall x6 gives **6.30-6.47 h** as a direct cross-check —
  usable because `fedavg`'s per-cell cost varied only ±1.5% across D1's two
  targets where 4.1's varied ±7.2%. With ≤0.5 h for pre-flight, the
  twelve-cell assembly and `compare-conditions` — bounded by C3's evidence,
  whose three cells were 7,989.1 s of a ~2.25 h session including the
  pipeline build — **D2 is 6.1-7.0 h with 5.0-6.4 h of margin on 12.**
  Thinner than the ~6.5-7.5 h the fast plan assumed, nowhere near binding,
  and the six-cells-a-session split holds.

  **The other cross-scale borrow held.** D1 is the first session to record
  full-data per-cell wall clocks, so wall / eval is measured at scale for the
  first time: **1.0626-1.0651, aggregate 1.0636**, inside the 1.058-1.074 the
  sample's four committed pairs give. The sentence that nothing in the
  repository could quantify it is retired where it stood. A ratio between two clocks on the
  same code path scaled; a ratio between two different amounts of work did
  not.

  **The fallback's full-data cost is now unquantified**, and `D1d2` / `D2d2`
  no longer quote 1.49-1.64x as one: the fast path alone measured inside that
  range. The stop is kept unchanged — a firing is a finding about
  fragmentation — and the only indication left, the sample's own ~1.45x
  fast → fallback multiplier, puts six fallback cells near **9.3 h** with
  ~2.2 h of margin rather than ~4.5 h. Stated as an indication, not a budget.

  Changed: README §1a, §6 and the 1.08-factor section, the `run_on_kaggle.md` §5o and §5p
  headings and runtime rows (and the one inbound link to §5o, whose anchor
  carries the figure), both featurisation stops, and **21 new cross-checks**
  in `session_d1`. Cross-check **462 passed, 0 failed, 0 skipped**.

- **2026-11-30 (D1's artifacts committed session-scoped)** — six of six cells,
  filed as `docs/reference/phase4_fedavg_d1.*`: the report plus seven CSVs,
  the 11.7 MB of outcome rows among them, on exactly C1's and C2's
  convention. The plain `phase4_fedavg.*` names stay reserved for D2's
  twelve-cell report, so **D1's six cells are superseded once D2 assembles**.
  `phase4_fedavg_d1.tar.gz` is gitignored on 4.1's ground — it bundles files
  now tracked individually — by a named line beside 4.1's, not a new glob.

  Every figure D1 reported is **re-derived from the committed files** in a new
  `session_d1` cross-check section rather than read off the session log: 576
  ceiling rows and 0 moved, the two grid-edge exclusions at tau 0.9999999 with
  `f1_best_value` 0.0, degeneracy 1/1/2 against 4.1's 2/1/2 with institution
  3's tau moving 0.1 → 0.6, and no selected tau below 0.4 in the 48
  institution-cells. **One correction**: *"eight institutions in every budget
  mean"* holds for `campaign_recall` but not for the relative metric on
  **val**, where two cells average over seven because their own val ceiling is
  zero — and 4.1's pooled file carries the identical 12 rows, so it is
  inherited, not introduced. No 4.2 − 4.1 difference has been computed.

  Cross-check **439 passed, 0 failed, 0 skipped** (30 new in `session_d1`,
  the twelfth section; manifest +32, no deletions).

  Also recorded: **a named pattern** the user asked for — *an intention
  written as a fact*, three instances now, and the mitigation that a prose
  check pins a sentence while only a value check or a test pins the
  behaviour.

- **2026-11-30 (a floor that is the whole slice is UNDECIDABLE, not below
  it)** — the same day as the correction below, and still before any 4.2
  number existed. `stress`/`fully_observed` holds **two campaigns**, so two
  campaigns is the largest difference it can express: every difference there
  sits under the floor whatever any arm does, and a column of
  `below_resolution_floor` flags reads as *no effect* where the only true
  statement is *no effect of the required size is expressible here*.

  Such a row now carries `floor_decidable` **false**, a
  `floor_undecidable_reason` naming the numbers, and `below_resolution_floor`
  **null** — no verdict, rather than one no result could contradict — and is
  excluded from every below-floor count. **84 of the 1,008** per-institution
  groups on 4.1's rows, plus **84** union rows, so **168** in D2's report,
  all `campaign_recall`, all on that one slice; **0 of 924** for the relative
  metric, which has no rows there at all.

  **The test is the floor against the slice's own range, not against 1.0.**
  `compare.max_expressible_difference` is new beside `resolution_floor`: 1.0
  for `campaign_recall`, `1 / oracle_recall` for
  `recall_relative_to_ceiling`, which runs to **13.29** on 4.1's rows and has
  to be allowed above 1 because that ratio is not bounded by 1 off the
  `oracle_reachable` subset. A flat *floor ≥ 1.0* test would have marked
  **14** `val`/`fully_observed` groups undecidable whose floor is **9.1%** of
  what they can express. Per row the test reduces to `n_campaigns <= 2` in
  both metrics.

  **It also retracts a paragraph written earlier the same day.** §4b said
  *"where the floor cannot be cleared, it now says so"* — it did not; such a
  row carried `below_resolution_floor` true like any other small difference.
  The retraction is in §4b where the claim was, not only here.

  Changed: `federation/compare.py` (`max_expressible_difference`,
  `_resolution_denominator`, `_floor_decision_counts`, three new row fields),
  both runners' reports and their column lists, `run_on_kaggle.md` (the
  shared floor block in D1d and D2d, D2e's pre-registered counts, D2i's
  reading rules), `LiveDemoPage.tsx` (an undecidable row renders as
  *undecidable*, never as a blank cell, which the panel reads as *cleared the
  floor*), five new tests, and **23** new cross-checks. Cross-check **409
  passed, 0 failed, 0 skipped**; backend **481 passed, 25 skipped** (was 476);
  frontend 56 passed; the run sheet's 117 snippets parse. Safe mid-flight for the same two reasons as the correction below:
  `compare.py` is outside D2b2's 17 hashed files, and D1 never runs
  `compare-conditions`.

- **2026-11-30 (the resolution floor is corrected: two campaigns, rendered
  from each row's own denominator)** — approved and applied the same day the
  defect was found, still before any 4.2 number existed. **This is the first
  change under `backend/src/` since D1's clone commit**, and it is safe to
  make now for two independent reasons: `federation/compare.py` is outside the
  **17 hashed compute-path files**, so `D2b2`'s pin is unaffected; and D1 does
  not run `compare-conditions` at all — **D2h is the first and only place a
  4.2 − 4.1 difference is computed**, and D2 has not run.

  **The headline slice is numerically unchanged, stated first because it is
  what separates a correction from moving a threshold mid-stage.** `test` /
  subset `all` holds 56 campaigns, so `resolution_floor` returns exactly
  **2/56 = 0.0357** raw and **0.04** relative there — the two numbers the 4.2
  proposal named — and §8's pre-registered criterion, *"above +0.0357 at
  `total_10`, test, subset `all`"*, is untouched.

  **A correction, not a re-specification.** The pre-registered quantity is
  *two campaigns, twice the metric's resolution*. `0.0357` was that quantity
  computed at a denominator of 56 and then applied to slices whose
  denominators run **2 to 76**. The definition did not move; its rendering
  outside `test`/`all` was wrong. `compare.FLOOR_CAMPAIGNS` is now the integer
  **2** and `compare.resolution_floor()` renders it per row:
  `2 / n_campaigns` raw, `2 / (n_campaigns x oracle_recall)` relative — two
  *oracle-reachable* campaigns. A group's floor is the **mean of its rows'
  floors**, which is the exact rendering of *two campaigns per institution*.

  **Direction: stricter in NINE slices, unchanged in ONE, looser in TWO.** The
  looser two are `stress`/`all` and `stress`/`no_shared_accounts`, both holding
  76 campaigns, where the constant was worth **2.71** campaigns and the floor
  is now **2.00**. No slice's rows pull both ways — checked. Naming the looser
  direction matters: a correction that only ever tightened would be
  indistinguishable from choosing a bar that flags more.

  **What it corrects, measured over 4.1's real rows** rather than argued. Move
  every institution in every cell by exactly *k* campaigns and compare the two
  floors over the 1,008 per-institution groups: at **one campaign** the
  corrected floor flags all **1,008** while the constant flagged **420**, so
  the constant let **588** one-campaign moves clear a two-campaign bar; at
  **2.5 campaigns** the corrected floor flags **0** while the constant flagged
  **168**, all on the two 76-campaign slices. At an exact two-campaign move
  the floor equals the mean difference to within **8e-16** campaigns, which is
  the float noise of `(x + 2/n) - x`.

  **A zero denominator is asserted, not guarded.** 718 of the 8,040 defined
  rows carry no relative column at all, because
  `evaluate.recall_relative_to_ceiling` returns `None` at a zero ceiling — so
  there is no difference there to flag and the floor is never asked for.
  Measured over all 8,040: **no row carries a value for a metric and a
  non-positive denominator for it**. `compare.NoResolution` therefore raises,
  because a guard would have to invent a floor — `inf` flags everything, `nan`
  and 0 flag nothing. Where two campaigns exceeds a slice's whole reachable
  set the floor runs **above 1.0** and the flag says so, which is the honest
  report for a slice that cannot express the quantity the phase judges by.

  **Renamed with the fix, closing the ticket 4a logged on 2026-11-28.**
  `SEED_NOISE_FLOOR` → `FLOOR_CAMPAIGNS` + `resolution_floor()`;
  `seed_noise_floor` / `below_seed_noise_floor` → `resolution_floor` /
  `below_resolution_floor`, with `floor_campaigns` beside them. The name was
  imprecise before and false after. Updated in `compare.py`,
  `run_phase4_chain.py`, `kaggle_runner.py`'s report prose, the run sheet, and
  the one place the frontend reads the column (`LiveDemoPage.tsx`, now *"Under
  2 campaigns?"*). **Historical run artifacts keep the old names**, because
  they are records of runs that happened. The one surviving `SEED_NOISE_FLOOR`
  in the run sheet is `D1d`'s dated note of what the in-flight D1 session
  actually ran.

  **And one gap closed that is independent of the floor.** `n_campaigns` has
  to agree between arms for the same reason the ceiling does — it is a
  property of the split and subset, not of scoring — and it was **never
  checked**. `check_ceilings_agree` now checks it and raises; both it and
  `oracle_recall` are checked as a **NaN pattern** as well as a value, because
  `max()` skips NaN and one side missing a ceiling where the other has one
  would have passed. `paired` records the maximum denominator disagreement in
  provenance for every pairing; the union-against-centralized policy of
  reporting rather than raising is deliberately unchanged.

  **`D1d` and `D2d` now pin the FUNCTION, not a constant.** A per-slice floor
  breaks `assert abs(floor - 2/56) < 1e-12`, so both cells assert
  `FLOOR_CAMPAIGNS == 2`, `FLOOR_DENOMINATOR`, that the headline slice still
  returns 2/56 (and 0.04 in D2d, at 4.1's own 50/56 ceiling), and that two
  campaigns comes out at **every** denominator — with the denominators read
  from `phase4_isolated_summary.csv` in the clone rather than from a table
  typed into the cell, which could carry the same mistake. 35 denominators,
  1 to 76. `D1d`'s header records that the in-flight session ran the previous
  form. All three rewritten cells were executed locally against the committed
  data.

  **Verification.** Cross-check **386 passed, 0 failed, 0 skipped** (was 352;
  the new section is now 94 checks). Manifest diff **37 insertions, 3
  deletions** — the three removals are the prose checks whose subject ceased
  to exist (*"recorded and NOT applied"*, *"until the fix lands"*,
  *"Marked"*), which is the audit mechanism working as designed. Backend
  **476 passed, 25 skipped** (was 471; five new tests). Run sheet **117**
  snippets, the same four pre-existing failures. Verified by reinstating the
  defect: reverting `resolution_floor` to the two constants turns **11**
  checks red while the headline-slice checks stay **green**, because 2/56 is
  genuinely unchanged there. **And one error was caught live by the checks
  written for the correction**: the per-slice direction was first taken from
  each slice's *minimum* `n_campaigns`, and `val`/`oracle_reachable` has cells
  where the oracle reaches nothing, so `NoResolution` refused it — the
  assertion firing inside the suite written to pin it. Measured per row since.

- **2026-11-30 (the headline is recorded as a deviation, not as the code
  correcting the proposal — and the relative floor turns out to be
  sub-resolution)** — all prose and one message rewrite; **nothing here
  touches the compute path**, and `federation/compare.py`, where the floor fix
  would land, is deliberately outside the 17 hashed files because it computes
  differences after both arms exist.

  **The headline justification is rewritten as a deviation.** *"The
  implementation wins"* is retracted: if the code's behaviour settles what the
  proposal said, the pre-registration constrains nothing. The headline stays
  **relative** recall, kept on the merits — each arm is measured against its
  **own** oracle ceiling and the ceilings differ across institutions **by
  construction** of the visibility targets, so a raw difference is not
  comparable between institutions in the way a relative one is — and the
  defence of the deviation is its **date**: 2026-11-30, with D1 still running,
  so no 4.2 figure existed. The pre-registered wording in §4 is left as
  written and carries a dated pointer to §4b instead of being edited.

  **Its consequence is measured, not asserted.** Both arms share every
  ceiling, so Δ relative = Δ raw / ceiling_i and a mean over institutions of
  Δ relative is a **ceiling-weighted** mean of Δ raw, up-weighting the lowest
  ceilings. Over the committed 4.1 rows at the primary points: within a target
  the within-group 1/ceiling spread is at most **2.67x** at target 1.0, falling
  to 1.27–1.67x at 0.25, and it does **not** favour the hub — read off
  `total_10` alone, institution 0's mean target-1.0 ceiling **0.1667** sits
  *below* the **0.1882** panel mean. The large factor is **across**
  targets, 0.1910 against 0.4353, which the standing per-target rule already
  forbids; the `union` unit is immune, being one pooled ratio. Where it does
  bite is the pre-registered target-1.0 framing: the relative headline is the
  more generous presentation of the starved regime, so raw is the conservative
  reading and *"compensates for starvation"* applies to both columns.

  **One defect found while checking that, recorded and NOT fixed — and my
  first statement of it was wrong, which is part of the record.** I wrote that
  every row has `n_campaigns = 56`, so the 2/56 floor is two campaigns
  everywhere. **The check written to pin that sentence went red against the
  committed rows.** The denominator is constant *within* a (`eval_split`,
  `test_subset`) slice and differs across them: twelve slices, **ten distinct
  denominators**, from **2** to 76. So the 0.0357 floor is 2.00 campaigns on
  the headline slice and 2.71, 1.61, 1.36, 0.93, 0.21–1.11 or **0.07**
  elsewhere — at the bottom, `stress`/`fully_observed` holds two campaigns in
  total, so its resolution is 0.5 and the floor is **14x below** anything a
  real change can express. **The raw floor is under one campaign in 4,648 of
  the 8,040 defined rows**, 58%, every one outside the headline slice; 8,040
  is `pairs_compared` because the defined rows *are* the pairs. The relative
  column has the same defect *on* the headline slice: resolution
  `1/(n_campaigns x ceiling_i)` = 0.0323–0.1667, so a flat 0.04 is worth
  0.24–1.24 campaigns, under one in **146 of 190** primary-point rows and
  **46 of 46** at target 1.0, where it fires on everything non-zero. So it is
  **one fix, not two**: both floors in campaign units per row,
  `2 / n_campaigns` and `2 / (n_campaigns x ceiling_i)`. **Not applied** — it
  changes a pre-registered quantity and D1 is in flight. `D2e` prints the
  warning beside the floors, and §4 carries a marker saying to read the flag
  on the headline slice's raw column and nowhere else.

  **And the suite now pins all of it: a new `relative_floor_and_weighting`
  section, 60 checks, 352 passed / 0 failed / 0 skipped.** Verified the usual
  way, by reinstating each bug: the *56-everywhere* claim (caught **live**,
  against the README sentence I had just written, which is the strongest form
  this verification takes); the row-set slip that compared institution 0's
  `total_10` ceiling against an `f1`-and-`total_10` panel mean; and the spread
  pooled over seeds instead of taken within a group, which collapses the
  within-group minimum onto the pooled maximum at all four targets. Then a
  deliberate crash at the top of the new section: reported as a FAIL with the
  full traceback, the run continued, and the manifest audit named all **90**
  lost checks — the section's 60 and the 30 in the section after it. The
  manifest diff is **62 insertions, 0 deletions**.

  **Exit codes audited, one overlap each at 3 and 4.** Inside
  `kaggle_runner.py`, **4** means a violated pairing rule in
  `compare-conditions` *and* a CUDA OOM in `train-gnn`; **3** means a chosen
  tau at a grid edge in five evaluate commands *and* a failed probe in
  `gpu-probe-windows`. `2`, `1` and `0` are consistent. No operational
  collision for D1 or D2, which can reach neither overloading command, and
  none with `pytest`'s exit 4 or `run_phase4_chain.py`'s, which are separate
  entry points — but every written exit code must now name its subcommand.

  **`D1d2`'s and `D2d2`'s failure message is one triple-quoted literal.** It
  was 21 and 25 concatenated fragments, correct only because a boundary space
  was placed by hand in each; a dropped one is invisible in the source and
  silently joins two words. The text and every number are unchanged, the
  message is now hard-wrapped deterministically rather than emitted as one
  long line, and the interpolated cell count was moved off a wrap boundary.
  Verified by exercising **both** raise paths end to end against fabricated
  specs — agreeing panel passes, institution 2 missing a currency and
  institution 7 missing a format stops with the full report — with each cell
  asserted by the targets it loops over before it runs, after a heredoc
  swallowed a backslash and made one harness test `D1d2` twice while
  reporting `D2d2`.

  **The 72-character reflow check specified alongside it was withdrawn before
  being built**: the line that broke was 69 characters while 79-character
  lines in the same cell arrived intact, so the mechanism is not a width wrap
  and the guard would have passed the failing line while flagging sound ones.

- **2026-11-30 (D2 is written, the compute path is pinned by hash, and the
  comparison is specified before any number exists)** — D1 is running; D2 has
  not been started. **Nothing in this entry touches the compute path**, by
  constraint: no file that could change a score was modified, and the
  constraint is now checkable rather than trusted.

  **The compute path is pinned by hash.** `D2b2` hashes **17 source files** —
  the scorer, featurisation, inference, windows, thresholds, clustering,
  matching, and everything that decides what exists, what is visible and what
  is in which split — and asserts each matches the value recorded at the
  commit D1 cloned. On a mismatch it fails in minute one, naming each file and
  both hashes, and says not to proceed. The reason is that D1 and D2 together
  produce the twelve cells the paired comparison is taken over: cells from two
  versions of the scoring code are not a paired comparison, and the difference
  between the versions would be indistinguishable from the effect being
  measured.

  **The set is a decision, not a sweep.** `federation/compare.py` is
  deliberately excluded — it computes differences *after* both arms exist, so
  changing it changes the presentation and neither arm's cells — and so are
  the other conditions, the GNN, Phase 3's reporting modules, `export` and
  `regression`. Each exclusion is named in §5p with its reason.

  **And the manifest holds whatever SHA D1 printed.** The last commit to touch
  any of the 17 was `531c9d1` (2026-11-18), and all **15** commits from there
  to `dad9afc` leave every one byte-identical — verified by hashing each file
  at each commit, which also located the boundary exactly: the set changes at
  `531c9d1` and nowhere after. No file in the set contains CRLF in git, so the
  CRLF-normalised hash the cell computes equals the blob hash.

  **`compare-conditions` is specified in writing, read off the
  implementation.** Four files in a fixed order; row order fixed by the code
  (`fedavg - isolated` first, then unit, then metric, then the group
  ascending); four of the five contrasts listed as `skipped` rather than
  silently absent. A cell **absent** on one side raises and exits **4**,
  because a run did not cover it; a cell **present but undefined** removes the
  pair on **both** sides, because keeping the defined side would compare eight
  institutions against seven. Pre-registered counts: `pairs_compared`
  **8,040** per-institution and **1,008** union, `dropped_undefined_on_one_side`
  **0** on both — 8,064 − 24, the two exclusions' twelve (split, subset) rows
  each.

  **One correction the specification forced, made before any number existed.**
  The proposal pre-registered the headline as *campaign recall*;
  `compare.headline()` emits **relative** recall, and the deviation is to keep
  relative. Recorded as a **deviation decided on the merits**, not as the code
  correcting the proposal — *"the implementation wins"* is retracted, because
  if the code's behaviour settles what the proposal said then the
  pre-registration constrains nothing. Kept because the ceilings differ across
  institutions **by construction** of the visibility targets. **Its
  consequence is measured**: Δ relative = Δ raw / ceiling_i, so a mean over
  institutions is a ceiling-weighted mean of Δ raw — at most **2.67x** within
  one `(target, seed, point, split, subset)` group, which is the spread that
  bounds it, and 2.28x across targets, which is why nothing pooled over
  targets is a headline. Raw is quoted beside it, and the *"compensates for starvation"*
  framing applies to both. **And one defect found while checking it, recorded
  and not fixed**: the flat **0.04** relative floor is worth 0.24–1.24
  campaigns and is sub-resolution in 146 of 190 primary-point rows — at target
  1.0, in 46 of 46, where it flags everything non-zero. The coherent fix is
  `2 / (56 x ceiling_i)`; it changes a pre-registered quantity, so it awaits
  approval.

  **D2's notebook**: twelve cells, same shape as D1, plus the hash pin first
  and `compare-conditions` last. Its inputs include **D1's six staged cells**,
  asserted to be exactly six, and the isolated arm is copied from the
  **committed** twelve-cell report so the comparison uses the published 4.1
  numbers. Its `g` checks all **1,152** ceiling rows.

  **Also corrected**: `D1c`'s comment said *16* where the code computes and
  prints **48** — the comment had dropped the seed dimension. Fixed in the
  cell, §5o's table and both README references.

  Verification: run sheet **117** snippets parse (105 + D2's 12; the same four
  pre-existing failures are three shell-magic cells and one artifact of the
  parse harness, confirmed individually); README anchors and relative links
  clean.

- **2026-11-30 (D1d2's stop reports the fragmentation it finds)** — one
  amendment to one pre-flight cell. D1 has not been run; no research number
  moves.

  A firing of the vocabulary stop is a **finding**, not a delay: an
  institution missing a currency or payment format means its view never
  contains a transaction carrying that value, which is fragmentation showing
  up in the features. A message that said only *"they disagree"* would cost
  another session to learn what had just been discovered. So on a firing
  `D1d2` now prints, per vocabulary: how many values the panel holds between
  them, how many are in **every** view, the **contested** values, and then per
  institution the ones it is **missing** and the ones it is the **sole holder**
  of — with the vocabularies that do agree marked as agreeing, so the report
  is readable rather than exhaustive.

  The 1% sample holds **15 payment currencies, 15 receiving currencies and 7
  payment formats in every view at every target**, so a full-data
  disagreement is a property the sample could not show. Exercised against
  fabricated specs three ways: all eight agreeing passes with the
  per-cell sizes printed; institution 3 missing one payment currency stops and
  names institution and value; and a case with one missing currency, two
  missing formats and one sole holder names all three, per institution.

  Verification: run sheet **105** snippets parse, unchanged; README anchors and
  relative links clean.

- **2026-11-29 (the fallback is measured instead of guessed, the
  featurisation check becomes a stop, and session D1's notebook is written)**
  — D1 has not been run. No research number moves.

  **The fallback costs 1.49-1.64x a cell, not ~8x.** Measured, not modelled:
  one 1% sample cell run three ways on the same boosters — isolated, fedavg on
  the fast path, and fedavg with `vocabularies_agree` forced to `False` so the
  fallback runs end to end — on two cells. `t100_s0`: **86.9 / 90.9 / 142.7
  s**. `t050_s0`: **94.0 / 96.2 / 140.4 s**. Featurisation is **8.0-8.4%** of
  a fast cell and **36.5%** of a fallback one, and the featurisation work
  itself rises **6.65x** rather than 8x, because the per-spec standardisation
  already repeats on the fast path and only the raw half multiplies. The two
  paths' summary rows were checked **bit-identical**.

  **So the contingency split is answered with a number**: the full-data
  fallback is **61-75 min a cell and 6.1-7.5 h for six**, against 42-51 min
  and 4.2-5.1 h fast. Six cells still fit inside 12 h, with ~4.5 h of margin
  instead of ~7 h — so the fallback plan is **not** three cells a session and
  not two. It is six cells and a smaller margin.

  **The check is a hard stop anyway, and the honest reason is not the original
  one.** The premise was that the slow path might push six cells past 12 h,
  where a killed session returns nothing; the measurement says it would not.
  Three grounds survive: a 50-64% error in the published estimate is worth
  knowing in minute one rather than hour five; vocabulary disagreement means
  some institution's view never sees a currency or payment format, which is a
  fact about the condition and not only about the clock; and a run that
  silently takes a different code path from the one the estimate describes is
  the kind of difference that gets written up as if it had not happened.
  `D1d2` fails with the measured numbers in its message.

  **Session D1's notebook is written**: §5o of the run sheet, ten cells in the
  order `a, b, b2, c, d, d2, e, f, g, h`. CPU, internet on, commit mode,
  inputs = the IBM dataset and session A's output only. **No mutations** — every
  cell is evaluated fresh, so the ordering problem that reshaped C3 does not
  arise. `b2` checks the clone by **behaviour**, including that the mask is
  applied *before* the inner scorer, proved with a constant-returning fake
  scorer: the constant must land on exactly the visible rows and nowhere else.
  `c` asserts all **48** boosters are **trained**, because `participating()` would
  otherwise silently average over fewer than eight. `e` prints the
  pre-registered signals before the long cell. `g` compares all **576**
  ceiling rows against the committed 4.1 file and raises if any moved, then
  asserts the exclusion set is exactly `t100_s0`/0 and `t100_s2`/2.

  **Two defects in my own cells, caught before shipping and neither by
  parse-checking.** `visible_mask` returns a numpy array, and the probe called
  `.to_numpy()` on it. And the threshold assertion was written `==  2 / 56`
  against a constant stored to 15 figures — **not bit-equal**, so `D1d` would
  have failed in minute one. It now checks a tolerance and separately that the
  threshold is still two campaigns. `D1d` and `D1e` were then run verbatim
  off-Kaggle against the committed files and pass; `D1g`'s ceiling comparison
  reports 0 moved on identical input and 12 rows red when one ceiling is
  nudged by 0.01; `D1g`'s exclusion assertion passes on 4.1's two and raises
  on an injected third.

  Verification: `verify_phase4_crosscheck.py` **292 passed, 0 failed, 0
  skipped**; backend **471 passed, 25 skipped**; run sheet **105** snippets
  parse (95 + D1's 10, same four pre-existing artifacts of the magic-line
  substitution); README anchors and relative links clean.

- **2026-11-28 (three amendments to §4.2 before it runs: the floor is named
  for what it is, equal weights get their binding reason, and the
  implementation is confirmed against the written order)** — still a
  proposal. No code changed, nothing implemented, no session started.

  **The 0.0357 threshold is a RESOLUTION floor: 2/56, two campaigns.**
  Campaign recall is `k / 56`, so the smallest difference it can express is
  **1/56 = 0.0179** and the floor is two of those — no estimation required.
  It *also* equals the Phase 3 five-model-seed spread exactly, because that
  spread was **37, 39, 37, 39, 38 of 56** campaigns and any spread in a
  1/56-quantised metric is a whole number of campaigns. Both readings are
  recorded; neither does work the other does not. **The code's
  `SEED_NOISE_FLOOR` names a provenance that does not transfer**, since Phase
  4 fixes model seed 0 and varies the visibility assignment instead — logged
  as a rename to be done with 4.2's reporting code, with the number and every
  result unchanged.

  **The corroboration from Phase 4's own seeds, recorded separately.** 4.1's
  across-seed spread of the pooled `total_10` mean — test, subset `all`, max −
  min over the three assignment seeds — is **0.0134, 0.0223, 0.0357, 0.0223**
  at targets 1.0, 0.75, 0.50, 0.25, or 0.75 to 2.00 campaigns. The resolution
  floor therefore sits **at the top of the observed spread**, equalling the
  largest and exceeding the other three. And for a paired difference it is
  **conservative on purpose**: those spreads contain the variance of the
  assignment itself, while a paired 4.2 − 4.1 difference is taken within a
  seed, where both arms share the assignment, the views, the ceilings and the
  boosters — so assignment variance cancels from the difference but not from
  the spreads. Erring that way can only call a real effect inconclusive.

  **Equal weights get the reason that actually binds.** "Unweighted is
  untuned" was the stated ground; the stronger one is that **any weighting
  requires the institutions to disclose training statistics, which D2's
  coordination does not grant**. Weighting by positives publishes every
  institution's laundering-positive count — a label-derived figure — and by
  rows, its volume. The condition's invariant is that models move and data
  does not, so a weight vector built from eight institutions' label counts is
  a second channel. The question is the first a reader will ask, because
  institution 0 holds **44% more training positives than the panel mean** in
  12 of 12 cells on 2% more rows; `train_isolated.csv` is why that can be
  quoted at all, and it is the researcher's view of a simulation, not
  something any institution in the condition knows. What is reported instead:
  the hub's own paired difference sits in the per-institution sign count like
  everyone else's, so "averaging helps the thin and hurts the hub" is directly
  visible rather than averaged away.

  **The implementation is confirmed to be §1's order, read rather than
  assumed.** `averaged_scorer` → `isolated.masked_scorer` slices the visible
  rows and hands only those onward; `predict_window_multi` returns an
  `(8, n_visible)` matrix and `.mean(axis=0)` takes the per-edge mean; the
  scatter back into global row order is 4.1's own code; thresholding,
  component extraction and campaign matching are all downstream. **One
  conditional found**: the shared featurisation is taken only when
  `vocabularies_agree(specs)`, and each spec is fitted on its own view, so
  agreement is empirical. Measured on the 1% sample at all four targets — all
  eight views carry all 15/15/7 values, so the fast path is what the 1.03-1.12
  ratio was timed on. Full-data agreement is likelier still but unproven; the
  fallback is bit-identical and up to ~8× the featurisation cost, which would
  break the 8.5-10.3 h estimate. **Named now**: one run-sheet line printing
  `vocabularies_agree` in D1's pre-flight, no code. And **"no code changed"
  survives** — since the ratio was measured, no commit touches `fedavg.py`,
  `xgb_baseline.py` or `features.py`, and the one touching `isolated.py`
  (`531c9d1`) changed reporting downstream of scoring, not the compute path.

  Verification: `verify_phase4_crosscheck.py` **292 passed, 0 failed, 0
  skipped**; the four across-seed spreads and the five model-seed campaign
  counts re-derived from committed rows; README anchors and relative links
  clean.

- **2026-11-28 (stage 4.2's full-data run is proposed, with its outcomes
  pre-registered; nothing is implemented and no session is started)** — the
  code has existed since 2026-11-15; what was missing was a written answer to
  eight questions about what it measures and a pre-registration of what its
  result would mean. No code changed in this entry.

  **Three answers that were in the code but not in prose.** The averaged
  quantity is the **per-edge score** — the booster's laundering probability
  for each edge in one causal window — averaged over all eight boosters with
  equal weights, **inside one institution's masked view and before
  clustering**; the order is mask, featurise once, eight predicts, mean,
  threshold, components, campaign match. **Nothing abstains**: every booster
  scores every edge in institution `i`'s view, including boosters belonging to
  institutions that cannot see that edge, which is exactly what makes this
  FedAvg rather than 4.1 — the models travel, the rows do not.
  `participating()` drops an institution only when it has no booster at all,
  which never fires on full data. And **thresholds stay K local taus**, not
  one global tau on the averaged score: there is no global score vector to
  threshold, six of the seven operating points are per-institution alert
  budgets a global tau cannot meet, and selecting one would be a fitted
  cross-institution quantity the isolated floor never had.

  **The comparison is stated before the numbers exist**: paired differences
  per `(target, seed, institution, operating_point, eval_split, test_subset)`
  on the fixed panel of eight, both sides dropped together where either is
  undefined, summarised by mean **with** median, range and sign count and
  never by a t-statistic across institutions, every difference flagged against
  the **0.0357** seed-noise floor. Headline: mean paired Δ campaign recall at
  `total_10`, test, subset `all`, **per target**. `total_10` stays primary —
  designated in advance, the only primary point with complete membership, and
  the only one whose alert volume is matched by construction.

  **Two predictions the 4.1 report makes possible.** The two exclusions will
  **recur identically**, because reason (D) `VAL_UNREACHABLE` depends on the
  institution's validation oracle and no scorer can change it — so the F1
  panel matches between arms and **exit 3 is expected**. The degeneracy flags
  **may** differ, since a flat validation F1 curve can become non-flat under
  averaging, and both arms' counts will be reported side by side.

  **The target-1.0 framing is fixed before the number is known.** All five
  degenerate curves and both exclusions in 4.1 sit at target 1.0; nine cells
  have none. So if the benefit concentrates there, the claim is **"score
  averaging compensates for starvation"** — a narrower claim about a regime
  one visibility setting produces — and **not** "score averaging works". Every
  difference is reported per target and nothing pooled over targets is a
  headline.

  **Outcomes pre-registered**: *works* = mean paired Δ at `total_10` above
  **+0.0357** in most cells, consistent in sign, with no higher realised cost;
  *does not work* = inside that floor, an expected outcome declared on
  2026-11-14 because the union's ceiling already equals the centralized one,
  and interesting because 4.1 measured a lone institution at only 0.306-0.369
  of its own ceiling; *harmful* = below −0.0357, a real result rather than a
  bug, since seven of eight boosters never saw institution `i`'s edges;
  *mis-specified rather than ineffective* = six named conditions, including a
  ceiling differing between arms, `participating()` dropping an institution,
  the exclusion set changing, or 4.2's scores equalling 4.1's.

  **Scope and runtime**: 12 cells, 8 institutions, L = 48, no training.
  Calibrated from the dry run's measured `fedavg / isolated` per-cell ratio of
  **1.03-1.12** against 4.1's measured eval sums: **42-51 min a cell, 8.5-10.3
  h for twelve**, split into **two sessions of six** at the target boundary,
  because one session fits at the optimistic end and leaves no margin at the
  pessimistic one.

- **2026-11-28 (the cross-check knows which checks it is supposed to
  run)** — a committed manifest of expected check names, compared on every
  run. **292 passed, 0 failed, 0 skipped**, of which two are the audit's own.
  No research number moves.

  **`scripts/verify_phase4_crosscheck_manifest.txt`** lists every check name
  by section. On each run the script compares the names it actually produced
  against that list and **fails on any difference in either direction**: a
  manifested name that did not run, and a name that ran without being
  manifested. `--write-manifest` regenerates it and refuses to write from a
  crashed run, because a manifest taken from a truncated run would record the
  truncation as correct.

  **It closes both of the gaps logged earlier today with one mechanism.** The
  crash gap: a section that raises takes its own checks and every later
  section's with it, and what came out was a traceback with no summary —
  indistinguishable from a suite that was never asked to run them. The
  `55f57af` regression: four checks deleted while 87 were added, so the total
  rose and nothing said anything had gone. Now a deletion is a FAIL unless
  the manifest is edited in the same commit, which puts the removal in the
  diff where a reviewer sees it. **A count is not a coverage measure; the
  names are.**

  **Verified by breaking it both ways, against copies of the script.**
  Deleting one check — *t100_s2 publishes the panel denominator*, the
  2026-11-18 near-miss check — gives `290 passed, 1 failed, 0 skipped`, exit
  1, with the FAIL naming exactly that check and its section. Making
  `twelve_cell_report` raise partway through gives `163 passed, 2 failed, 0
  skipped`, exit 1, with **two** FAILs: one naming the section and its
  exception, one naming **128** missing checks — `twelve_cell_report`'s 98
  plus `uncommitted_session_b`'s 30, which is every check from the point of
  the crash onward. The summary line still prints in both cases.

  **One guard, not per-section wrapping, and it does not cost the stack.**
  `main()` runs the sections in a loop inside a single `try`, whose only job
  is to let the audit run and to record which section was in flight. A guard
  that kept only the exception's type and message would have bought the audit
  with the traceback, so the handler prints `traceback.format_exc()` to
  **stderr** the moment it happens — with the raising file and line, exactly
  as an unguarded crash did — and carries it on the FAIL row's `traceback`
  field for `--json` consumers. Verified: the injected crash prints the full
  stack naming the raising line, and the audit still reports its 128.
  Per-section wrapping — which would continue past a bad section — is
  deliberately not done; the manifest supplies that signal.

  Verification: `verify_phase4_crosscheck.py` **292 passed, 0 failed, 0
  skipped**; both manifest failure modes exercised as above; backend **471
  passed, 25 skipped**; README anchors and relative links clean.

- **2026-11-28 (the report's prose catches up with its own rows; the 1.08
  factor becomes an interval; four dropped checks restored)** — no evaluation
  re-run, no figure in any table or CSV moved. The cross-check goes from
  **258** to **290 passed, 0 failed, 0 skipped**.

  **The report's union-cost claim now states all four targets.** It read
  *"1,321-2,119 at target 1.0 against 39-87 at targets 0.75 and 0.50 - a
  factor of 24 to 54"*; target 0.25 was missing and `t025_s0` at **252.6** a
  day falls outside the range given. Re-derived over all twelve cells:
  **1,321-2,119** at 1.0, **39-75** at 0.75, **61-87** at 0.50, **53-253** at
  0.25, a factor of **5.2 to 54.4**, for union recall in the same 0.45-0.70
  band throughout. Two things the two-target version hid are now stated: the
  price is unstable **within** a target — 0.25 spans **4.7x** across its
  seeds, 0.75 spans 1.9x, 1.0 itself 1.6x — so no single number stands for a
  target's cost.

  **And the exclusion-direction derivation now covers both excluded cells.**
  It covered `t100_s2` only. `t100_s0` institution 0 is the same 7/8 scaling:
  **0.0663 → 0.0580** on test, 0.0659 → 0.0577 on validation, 0.0395 →
  0.0345 on stress, **12.5% relative on every split**. So the isolated floor
  at target 1.0 is overstated in **two of its three cells**, by a known and
  identical factor. The report also now says that `t100_s0`'s excluded
  institution **is the hub** — the dataset's largest bank by construction,
  most training positives in 12 of 12 cells, 44% above the panel mean — whose
  validation oracle still reached no campaign. A reader not told that assumes
  a data-poverty case and has the mechanism backwards: what target 1.0
  concentrates is a campaign's edges, not volume, and the hub is not exempt
  from being on the wrong side of that. Both rewrites went into the
  **generator and the committed report identically**, so the next run writes
  what is published.

  **The 1.08 wall-time factor: measured, and now published as the interval it
  was measured over.** Asked directly, answered from the artifacts. The
  session is the 1% sample dry run of **2026-11-16** (`total_seconds`
  1,311.3), the one run that recorded both quantities for the same cell — the
  isolated step's wall clock and the sum of its eight `eval_seconds`. Four
  pairs, ratios **1.0575-1.0740**, mean **1.0687**. So 1.08 was a point
  estimate **above its own maximum**, and the previously quoted range of
  1.05-1.11 is not reproducible from any artifact; both are retired. Session
  B's two cells are now **calibrated estimates** — 45.3-46.0 and 43.5-44.1
  min, not 46.2 and 44.4 — because B's true per-cell wall clock was never
  recorded. The four pairs are committed as
  `phase4_chain_sample_wall_calibration.csv`, since the cross-check had been
  reading them from gitignored `backend/artifacts/phase4_dev/`, so that one
  figure passed or skipped depending on whose machine ran it.

  **The conclusion is now stated across the range, because it survives all of
  it**: two cells plus one in flight is **2.10 h at the unscaled sums** and
  **2.25 h at the top of the calibration**, and the 12 h session limit is
  excluded at every point between — it would be excluded at five times the
  ratio. The verdict that B stopped on the low-edge rule does not rest on the
  calibration at all. Also stated and not quantified: the ratio is measured
  on the 1% sample and applied to full-data cells, which nothing in the
  repository can check, because no full-data cell's wall clock was recorded
  either.

  **A regression of my own, found and reverted.** Rewriting
  `uncommitted_session_b` by line range on 2026-11-27 removed its tail — the
  calibration check and three `raw ÷ ceiling` arithmetic identities — and the
  **total still rose**, 167 to 258, so nothing in the output said anything
  had gone. Found by diffing the check **names** between the two commits
  rather than the counts: 87 added, 6 names gone, 2 of those renames. All
  four are restored, and the calibration one is strengthened into five
  interval checks. A count is not a coverage measure; the names are.

  **One gap logged and deliberately not fixed:** a section that raises is not
  reported as a failure. The section calls in `main()` are unguarded, so an
  exception kills the section, every later section and the summary line —
  exit code 1, the same as a FAIL, with the only signal being a traceback and
  the *absence* of the count. One of this week's new checks did exactly that
  on a missing flag. Logged for the next change to this script.

  Verification: `verify_phase4_crosscheck.py` **290 passed, 0 failed, 0
  skipped**; the twelve reinstated bugs still all go red; backend **471
  passed, 25 skipped**; README anchors and relative links clean.

- **2026-11-28 (the cross-check covers the twelve-cell report, and the skip
  list is empty)** — `verify_phase4_crosscheck.py` goes from **167 passed, 0
  failed, 10 skipped** to **258 passed, 0 failed, 0 skipped**. No research
  number moves and no evaluation was re-run; one mislabelled figure is
  corrected, below.

  **81 new checks over the nine committed files**, in a new
  `twelve_cell_report` section, covering the four things nothing covered
  before. *Every figure the report's own prose quotes* — the hub
  institution's share of the training positives, the exclusion-direction
  derivation on all three splits, the excluded institution's standing at the
  budget points, the three permissive taus, the flood, C3's own 2.22 h.
  *The union's false-alarm range at every target*, since "not comparable
  across targets" is a claim about those twelve numbers, with the summed rate
  checked to **be** the sum of its members' rates. *The D6 rename*, which
  until now lived in a notebook cell with nothing testing it. *Both
  exclusions and the degeneracy counts*, including that the set of
  institution-cells with a zero validation ceiling **equals** the excluded
  set over all 96 — so an exclusion with any other cause fails rather than
  passing quietly — and that `t100_s2` publishes **2 of 8**, which is the
  first check of the **published** count rather than of the helper behind it.

  **Checked by putting each bug back.** Twelve defects were reinstated one at
  a time against a copy of `docs/reference/`, and every one turns at least
  one check red — 2 for the un-recounted degeneracy, 8 for the skipped D6
  rename, 5 for a low-edge tau excluded instead of flagged, 1 for an
  exclusion whose validation oracle did reach a campaign, which only the
  set-equality check sees. The clean run stays at 0 red.

  **The skip list is empty for the first time.** All ten skips were session
  B's figures, reported on 2026-11-15 from CSVs that were never committed;
  C3's report carries B's two cells, so each one is now re-derived instead of
  listed — `0.306 / 0.369` to 0.30552 / 0.36927, the union's `0.446 / 0.536`
  and `0.500 / 0.600` exactly, `binding_fraction` 1.0 as the only value in
  all twelve cells. The operating point B never named is pinned as part of
  it: the **`f1`** point, test split, subset `all`.

  **One correction, found by exactly that.** B's per-cell figure was the
  **sum of `eval_seconds`**, not the wall time it was labelled: `t100_s0`
  read *2,568.5s (46.2 min)*, but 2,568.5s is the unscaled sum and 46.2 min
  is that sum × 1.08, which is **2,774.0s**. Corrected in the README, the run
  sheet and the cross-check table, with both numbers and the minutes pinned
  separately. The minutes were right and the conclusion is unchanged. Nothing
  about *2,568.5s (46.2 min)* looks wrong until someone divides, which is the
  argument for re-derivation over review.

  **Two defects in the new checks themselves, found before they shipped.**
  One check claimed session B's `per_inst_*` summary rows carry a recall
  everywhere and went red on six legitimate rows — the validation
  `oracle_reachable` subset of the two starved institutions, where
  `n_campaigns` is 0 and a recall would be 0/0; it now asserts the stronger
  and correct thing, that no row is empty **where a campaign was reachable**,
  and those six are pinned as what they are. The other crashed instead of
  failing when a flag was missing, because this pandas keeps NA through
  `astype(str)` — a check written for a missing value has to survive one.

  **Still uncovered, stated rather than implied**: nothing re-derives a
  figure from `phase4_isolated_outcomes.csv`, because no figure in the README
  or the report is taken from it directly; and the backfill's `--force` path
  and the notebook cells themselves remain untested.

  Verification: `verify_phase4_crosscheck.py` **258 passed, 0 failed, 0
  skipped**; backend **471 passed, 25 skipped**, unchanged; README anchors and
  relative links clean.

- **2026-11-28 (stage 4.1 is measured on the full data: the twelve-cell
  report is committed)** — session C3 evaluated the three target-0.25 cells in
  2.25 h and assembled the report over all twelve from its own three and the
  nine on disk. It **exited 3**, predicted before it ran: three edge taus, all
  from target 1.0, all written by earlier sessions, two excluded as the
  zero-validation-ceiling case and one kept and flagged at the low edge. No
  evaluation was re-run and no research definition moved.

  **Nine of the report's ten files are committed** as
  `docs/reference/phase4_isolated.*` — the plain names C1's and C2's
  session-scoped names were reserved for — including the full 23 MB of
  per-campaign outcome rows, because the convention here is that the
  authoritative report's full rows are tracked. Only
  `phase4_isolated_complete.tar.gz` is gitignored, and on its own ground: it
  is a bundle of the nine files now tracked individually.

  **Checked rather than assumed: the twelve-cell outcomes file is an exact
  superset of C1's and C2's.** Merged on the natural key, all 9,796 of C1's
  rows and all 59,724 of C2's matched 1:1 with nothing unmatched on either
  side, and every field agrees except `duration_h` — 1 ULP apart (2.8e-14
  absolute, 1.5e-16 relative) in 124 and 756 rows respectively, because
  `pd.read_csv` does not round-trip that value bit-exactly on the reload path.
  `duration_h` is a campaign property no metric reads. Across the other six
  file kinds C2's rows are identical field for field and C1's differ only in
  the two intended assembly corrections — the re-derived `undefined_reason`
  and the degeneracy recount. **C1's and C2's artifacts are therefore legacy
  rather than independent evidence.** The crosscheck's one outcome-reading
  check could be repointed at the twelve-cell file; it is deliberately not
  repointed yet.

  **What the assembly did, checked on the committed rows rather than
  asserted**: each of the twelve cells publishes one degeneracy denominator —
  `0 of 8` at targets 0.25, 0.50 and 0.75, and `2 of 8`, `1 of 8`, `2 of 8` at
  target 1.0, so `t100_s2` is published at the panel denominator and not at
  the `1 of 7` it shipped with; both exclusions are worded as *"no campaign is
  reachable on validation for this institution, so no threshold is selectable
  by any rule"* and neither as `TAU_BEYOND_GRID`; no `f1_best_value` is
  missing in any of the 96 institution-cells; and no `uncapped_*` column
  survives in any of the nine files, with all 288 `per_inst_*` rows defined.
  The **(A)+(D) policy binds on 2 of the 12 cells**, measured.

  **One new result**: the union's ceiling is **0.8928571 — 50 of 56 — at all
  four targets**, one value across all twelve cells. The §5 structural
  argument rested on target 1.0 when it was made and on three targets after
  C2.

  Verification: README anchors and relative links clean; the figures above are
  re-derived from the committed CSVs. The crosscheck's coverage of the
  twelve-cell report is the next step and is not claimed here.

- **2026-11-27 (C3's run sheet: cheap assertions first, and two expectations
  turned into checks)** — no code outside the run sheet changes, and no
  research number moves. C3 has not been run yet.

  **Cell order changed to `a, b, c (checks), d (pre-flight), c-rename, c2, e,
  f, g`.** `C3c` is now checks-only — the 24 boosters, the nine staged cells,
  completeness — and the two steps that **rewrite** a staged cell, the D6
  `uncapped_* → per_inst_*` rename and the `f1_best_value` backfill, move
  after `C3d`'s scope pre-flight. The backfill reads
  `isolated.F1_DEGENERATE_EPSILON` to set `f1_degenerate` and `C3d` is what
  asserts that constant is still 0.01, so the old order could write flags
  under a moved epsilon and catch it one cell too late, leaving nine
  rewritten files behind a failed assertion.

  **`C3b` now asserts the clone can assemble, by behaviour rather than by
  SHA.** It printed the commit and asserted nothing, so a stale `--depth 1`
  clone would have run. The new `C3b2` exercises the two capabilities C3
  depends on, on a throwaway cell, in under a second: the two assembly
  helpers must exist, and the backfill must fill a gap in a cell that already
  holds other values *while leaving those values alone*. SHA ancestry was
  rejected as the mechanism — `--depth 1` keeps one commit, so
  `git merge-base --is-ancestor` cannot resolve an older SHA once HEAD has
  moved past it, and SHA equality would reject every later commit, which is
  the opposite of "or later". Verified against three commits: it passes at
  `8017645`, rejects `881e767` naming the per-cell backfill gate, and rejects
  `c928911` naming the missing assembly recount.

  The failure it exists to prevent is specific. A clone at `881e767` has the
  assembly recount but not the per-row backfill gate, so `C3c2` would leave
  `t100_s0` institution 0 empty and `C3e` would die at
  `_require_f1_best_value` **after ~2.3 h** of evaluating the 0.25 cells.

  **`C3c2` enforces "no `f1_best_value` gaps" instead of printing it**, naming
  each offending `(target, seed, institution)`. The assembly refuses such a
  report anyway, but two hours later. A message that states an expectation and
  does not check it is the weakest form of both.

  Verification: 95 run-sheet snippets parse, both new assertions exercised
  against synthetic inputs and against three real commits, backend **471
  passed, 25 skipped**, `verify_phase4_crosscheck.py` **167 passed, 0 failed,
  10 skipped**.


- **2026-11-18 (a fix that reached the computation and not the report, and the
  gaps that let it)** — three repairs, one named defect class, and one
  correction to how the test suite reports itself. No research number moves.

  **Named as a class, because it will recur: the fix landed in the function
  that computes a figure, not in the path that writes the report.** A cell's
  figures are written once by whichever session evaluated it; the
  authoritative report is assembled by the session that evaluates the fewest
  cells; so a change to the function reaches only the cells that run after it.
  Three instances in two days — the exclusions, the reason beside one, the
  degeneracy count — all needing the same answer: re-derive at assembly from
  what survives the cell's CSV round trip. Every future correction to a
  per-cell figure answers *"and what does it do to the cells already on
  disk?"* before it is called done.

  **The verifier did not catch it, and that gap mattered more than the bug.**
  Answered directly: `verify_phase4_crosscheck.py` passed **111 of 111**
  before the fix, and re-running it exactly as it stood gives 111 / 0 / 10
  *with the stale count in place*. It covered every figure as a cell shipped
  it and nothing as the report would carry it — it even pinned C1's
  `n_f1_degenerate` at 1 and was right to, for that file. The new
  `assembly_path` section imports the runner's own reload helpers, runs them
  over the committed C1 and C2 artifacts, and checks what comes out: the
  re-derived reason, the re-taken count and panel size, one denominator across
  all 126 of C1's pooled and union rows, `n_institutions` present on rows
  written before the column existed, idempotence, and a clean cell passing
  through untouched. Verified by putting the bug back: six checks go red where
  the same reinstatement previously changed nothing. Still uncovered and said
  so: the D6 rename, which lives in a notebook cell, and every figure of the
  twelve-cell report, which does not exist yet.

  **`backfill-f1-value` gates per row now, not per cell — and this is what
  made yesterday's derivation reachable at all.** It used to skip any cell
  holding a value anywhere, which was precisely `t100_s0`: seven values and
  one gap, the gap being the institution the zero-ceiling derivation was
  written for. A plain re-run would have printed *"already has f1_best_value,
  left alone"* and changed nothing, and C3's own in-session backfill would
  have done the same. **So nothing is outstanding for a human**: C3 runs the
  backfill itself, before it asserts, and now reaches the gap. Filling gaps
  only also protects the other direction — an institution that recorded its
  own value from its own curve keeps it, and `--force` is the only way to
  overwrite a measurement with a reconstruction.

  **A missing declared dependency now fails the test run instead of skipping
  the suites that need it.** A local `.venv` was found missing xgboost, torch
  and torch_geometric; the suite reported **445 passed, 26 skipped** and exit
  0, indistinguishable at a glance from the run before it, except that the
  entire federation suite and the entire GNN suite had not executed. These
  tests are the guard on most of the frozen definitions here, so an incomplete
  run that exits 0 is worse than one that fails: a failure gets fixed, a green
  tick gets quoted. `tests/conftest.py` now reads `requirements.txt` at
  `pytest_configure` and aborts with exit **4**, naming what is missing and
  the install command; `--allow-missing-deps` restores the old behaviour
  behind an `INCOMPLETE RUN` banner, and a count taken that way is never
  recorded as a result. Every run also prints its skips by reason, so `25
  skipped` and `64 skipped` can no longer look like the same kind of result.
  `httpx` is declared now — starlette's `TestClient` runs on it, and without
  it two test files failed at collection. `scipy` is deliberately **not**: it
  is a real optional accelerator with a pure-Python fallback and an
  equivalence test, and it is the one dependency skip the suite may take
  quietly.

  **Audited, as asked: no recorded test count was taken under a broken
  environment.** Every entry since the full-data suite existed reads **25
  skipped**, and a dependency gap moves that number — the broken run measured
  445 / **26**. The passed counts rise monotonically across the record (85 →
  128 → … → 434 → 469 → 471) with the skip count constant, which is what a
  sequence of complete runs looks like.

  Verification: backend **471 passed, 25 skipped** (two new tests),
  `verify_phase4_crosscheck.py` **167 passed, 0 failed, 10 skipped** (up from
  146), 92 run-sheet snippets parse, README anchors and relative links clean.


- **2026-11-18 (C2 returns clean, and prices the union's F1 point)** —
  session C2 evaluated six cells at targets **0.75** and **0.50** in 4.4 h and
  exited **0**, which its own artifacts show rather than assert:
  `tau_at_grid_edge` is empty and no tau row carries an edge. All nine files
  are committed as `docs/reference/phase4_isolated_c2.*`, session-scoped so
  C3's twelve-cell report can take the plain names.

  **Zero degeneracy and zero grid edges across all 48 institution-cells.**
  Every F1 tau lands between 0.9 and 0.995, `f1_best_value` runs 0.0317-0.3226,
  and all 288 budget points are defined and binding. The degenerate regime
  exists **only at target 1.0**, which is the measured confirmation of the
  2026-11-16 risk-direction correction — an argument from the visibility rule
  when it was made, a result now. The (A)+(D) policy therefore binds on **2 of
  the 12 cells**; nine are measured and C3's three target-0.25 cells are
  predicted clean rather than observed.

  **A new result, recorded as one: the union's F1 point is not comparable
  across visibility targets, because its price is not.** It costs **39-87
  false alarms a day at 0.75 and 0.50** against **1,321-2,119 at target
  1.0** — a factor of 15 to 54 — for union recall sitting in the same
  0.50-0.63 range at all three. The cause is the target-1.0 starvation regime
  arriving somewhere new: a starved institution's validation F1 curve is
  nearly flat, the F1 rule hands it a very permissive threshold (0.05 at
  `t100_s2` institution 1), and the union sums what its members raise — that
  one institution contributes 1,956.0 of the union's 2,119.4 summed alarms a
  day, 92% of the total. Two rules follow: **no union F1 number is quoted
  without its realised false-alarm rate**, and **no cross-target reading is
  taken at the F1 point**, where `total_10` — volume-matched by construction,
  1.9 to 4.0 a day at every target — is the point that supports one. **Which
  points are primary does not change**, because re-designating them on the
  strength of a result is the post-hoc move the pre-registration exists to
  prevent. The generated report now carries all of this above its union table.

  **Also measured, and not previously on committed evidence: the union's
  ceiling equals the centralized ceiling at 0.75 and 0.50 too** — 0.8928571,
  50 of 56, identical at every one of C2's six cells. The structural argument
  §5 rests on now holds at three of the four targets, from files in
  `docs/reference/`.

  **One correction to the morning's commit, found by this run.** The panel
  denominator for `degenerate_summary` runs inside `run_cell`, and nine cells
  were already evaluated — their pooled and union rows reload verbatim, so C3
  would have published `t100_s2` at `1 of 7` beside its own three cells at the
  new denominator. `_recount_degenerate_on_reload` re-takes the count at
  assembly from the cell's own `*_taus.csv`, through `degenerate_summary`
  itself, and prints what moved; on the committed artifacts it moves C1's 12
  pooled and 12 union rows to `2 of 8` (panel 8) and leaves C2 alone. It also
  repairs a disagreement inside C1's own file, which read 1 of 7 on its
  validation relative-recall rows and 2 of 8 on test and stress.

  Verification at the time of that commit: backend **470 passed, 25
  skipped** (one new test), `verify_phase4_crosscheck.py` **146 passed, 0
  failed, 10 skipped** (up from 111 — the new `session_c2` section pins every
  C2 figure the README quotes, the target-1.0 contrast it is read against,
  and the counterfactual behind the proposal), README anchors and relative
  links **237 checked, 0 dangling, 0 missing**.

  **Proposed and not implemented**, at the user's request: whether the union's
  F1 point should exclude a degenerate institution. The asked form is already
  settled — the union applies the pooled mean's rule exactly. The open form,
  revisiting rejected option (C) for the union alone, is recommended
  **against**: it would take `t100_s2` from 0.571 to 0.411 recall for a price
  of ≈163 a day that is still 2-4x the other targets, it drops the highest
  test recall of the seven and so lowers the floor 4.2 and 4.3 must beat, and
  it would be an exclusion selected because of a result.

- **2026-11-18 (C1 returns outcome (a); a high-edge exclusion learns to say
  which of three things happened)** — session C1 evaluated `t100_s2` and
  returned the pre-registered verdict that proceeds: institution 1's F1 tau is
  at the floor with `f1_best_value` 0.0027 and a curve that is 0 from tau 0.3
  upward, exactly the flat objective the 2026-11-16 recording policy was
  written for. C2 is running. The nine artifacts are committed as
  `docs/reference/phase4_isolated_c1_t100_s2.*`, session-scoped so C3's
  twelve-cell report can take the plain names.

  The cell beside it is the finding. Institution 2 has campaign F1 **exactly
  0.0 at all 22 thresholds**, so `best_tau`'s last tie-break key — *the higher
  tau* — put its argmax at the top of the grid, where it was excluded with the
  reason *"the optimum lies beyond it"*. That sentence is false for the cell:
  there is no optimum beyond the grid and none anywhere. The reason is now
  derived rather than assumed, in three cases with the **validation ceiling
  first** — institution 2's validation oracle reaches no campaign at all, so
  no threshold is selectable for it by any rule, and the flat curve is forced
  by the split rather than being a property of the booster. The same
  institution detects 4 of 56 campaigns on test at its budget tau, the second
  best of the eight. Session B's `t100_s0` institution 0 is the same case,
  confirmed from its own ceilings.

  **No exclusion, tau, threshold, matching rule or pooled mean changes.**
  Implemented at assembly time, so nothing is re-run: the two inputs the rule
  needs survive a cell's CSV round trip, and the session that assembles the
  report re-derives the reason for every cell it reloads and prints what
  moved. One diagnostic count does move, with approval — `degenerate_summary`
  now counts over all institutions in the cell rather than the survivors of
  the mean, so `t100_s2` reads **2 of 8** where it read 1 of 7, the omitted
  cell having been the very one the flag exists to warn about.

  Two consequences are now stated beside the pooled numbers rather than left
  implicit: the F1 point and the budget points are means over **different
  institution sets**, so `total_10` is the primary point with complete
  membership; and the exclusion **raises** the isolated arm's F1 mean by
  **12.5% relative on every split**, which is accepted because the
  alternative is to publish a number produced by a tie-break. The claim that
  `t100_s0` institution 0's missing `f1_best_value` "costs nothing" is
  withdrawn, and the value is derived from its zero validation ceiling.
  Backend **469 passed, 25 skipped**.

- **2026-11-17 (the live panel says when a setting is an agreeing one)** — a
  small addition to yesterday's rebuild. When the viewer moves off one of the
  settings the bundle lists, an inline note above the comparison reads *"At
  this setting the two modes agree on the outcome — neither finds the
  campaign. That is the common case: neither does in 58 of 64 settings offered
  here,"* and offers a one-click link back to the opening setting.

  It is triggered by list membership but **worded from the two runs already on
  screen**: it names which way they agree, and it only renders when they
  actually do, so it cannot contradict the `differs` markers underneath —
  which at window 0 are still set on the edge and alert counts even though the
  campaign outcome matches. "Agree **on the outcome**" rather than "agree" for
  the same reason. The counts come from the manifest's `setting_outcomes`.

  Presentation only; no computation changed. Verified in the browser: absent
  on open, present after moving to window 0, gone again after the one click,
  with zero console errors and zero failed requests. Frontend **56 passed**,
  lint and build clean.

- **2026-11-16 (the live panel made demonstrable: four presentation changes,
  four commits)** — the panel was not usable in front of an audience. It
  opened on `2022-09-06 18:00:00` / I0, a window holding **one** campaign edge
  that both modes miss, so the first thing on screen was *missed / 0% / 0% /
  no lead time*; and it led with its selection rule and provenance rather than
  with the comparison it exists to make.

  **P1 — it opens where the modes differ.** The default window and institution
  come from the first entry of the bundle's own `suggested_settings`, resolved
  to a window index at render time. No timestamp is hard-coded, so a rebuilt
  bundle moves the default with it; on the current bundle that is
  `2022-09-08 06:00:00`, I4. A bundle offering no such setting is reported in
  the Input card rather than opened on silently.

  **P2 — both modes at once.** The toggle is replaced by a six-row comparison
  across two labelled columns, both computed on every change, with the
  disagreeing rows marked `differs` and "found" coloured as a hit. At the
  opening setting: flagged 138 vs 158, alerts 17 vs 20, demo campaign
  **missed vs found**, purity 0% vs 100%, coverage 0% vs 14%, lead time *not
  detected* vs **66.0 h before the deadline**.

  **P3 — the apparatus is collapsed, not deleted.** The selection rule, the
  rank-0-of-56 provenance and the how-to-read notes moved behind `<details>`;
  they are still in the DOM, which the pre-existing test asserting the rule is
  on the page now also proves. Everything that *qualifies* a claim stays
  visible: the 1%-sample development warning, the "not a representative
  result" heading and disclaimer, and the four-way outcome count. The
  aggregate card was left exactly as it was.

  **P4 — the cluster tables lead with the match.** Matched clusters first,
  then at most three others, then "Show all N clusters (M more)" behind a
  disclosure. At the demo setting that is 17 and 20 rows shown as 3 and 4,
  with every row still rendered and reachable. The test builds a run whose
  match is *last* in the payload, so leading with it proves the ordering is
  the page's and not the backend's.

  Presentation only throughout: both columns call the same `/api/demo/run`
  the toggle already called, and no number, threshold, matching rule or
  computation changed. Verified in headless Chrome after each step — opens on
  the right setting, both columns compute in ~1.2 s, zero console errors,
  zero failed requests, zero responses ≥ 400. Frontend **55 passed**, lint and
  build clean.

  *Run sheet:* the STOP box about the default window is **removed** — P1 made
  it false — and the live-panel step now reads "nothing to click", with the
  expected two-column table, where the collapsed apparatus went, and two
  replacement troubleshooting rows.

- **2026-11-16 (the aggregate card becomes a deliberate empty state)** —
  decided by the user against both alternatives: leaving a card that reads
  "Could not reach the API. Is the backend running?" beside a healthy
  backend, and repairing the 500 so that **1%-sample** differences appear
  under the heading "And how often does it hold?".

  `app.state.demo_compare_csv` now points at
  `artifacts/phase4/phase4_compare.csv` — the **full-scale** comparison the
  finished Phase 4 sweep will write, which does not exist yet — so the
  existing absent-artifact branch renders the empty state, with a reason that
  says why: *"The full-scale comparison has not been measured yet - the Phase
  4 sweep is still running."* Same posture as the Results page.

  Two guards make that stick. `aggregate_table` **refuses any path inside a
  `*_dev` directory** regardless of what it is handed, so pointing the server
  back at `phase4_dev/` cannot leak the sample numbers; the check reads the
  repo's own naming rule rather than inventing a provenance marker, and the
  rule is now stated in §[Artifacts](#artifacts). And `_json_safe` strips
  non-finite floats to `null`, so the endpoint cannot 500 again — the
  original fault was `n_f1_degenerate_baseline`/`_treatment`, added that same
  day, being null on 252 of the 392 rows the filter keeps.

  Verified in the browser: the card reads its empty state, renders **no
  table**, and `/live` now produces **zero console errors, zero failed
  requests and zero responses ≥ 400**. The caption above it was changed in
  the same step — it used to say "These are the aggregate figures from the
  evaluation runs" directly above "there are none", which undercut the
  deliberateness the empty state is for.

  *Run sheet:* the live-panel step now opens with a **STOP box** — the default
  window `2022-09-06 18:00:00` misses in both modes and must not be demoed,
  with the click path to `2022-09-08 06:00:00, I4` spelled out — and carries
  the line to **say aloud**: across the 64 settings neither mode finds the
  campaign in 58, both in 4, averaging alone in 2, the own model alone in 0,
  so the two differ in two settings and the own model never wins; a single
  window at a time, with the aggregate left to the sweep that is still
  running.

  *Decided unchanged:* the CYCLE layout. It alters what is displayed and the
  run sheet's wording already handles it.

  Backend **469 passed, 25 skipped**; frontend 52 passed, lint and build
  clean.

- **2026-11-16 (demo readiness: the failure diagnosed, four fixes, and the
  run sheet re-verified)** — unrelated to Phase 4; nothing under stage 4.1 was
  touched and C2 has not been started.

  *The failure of the 15th.* The dashboard sat on "Loading the demo bundle..."
  with "Checking API" never resolving. Cause: a `uvicorn --reload` worker from
  **2026-11-13** still owned `127.0.0.1:8000` — 24 MB resident, ~36 CPU-hours
  of spin — accepting the TCP connection and never writing a response. The
  browser therefore got no error to show, and `fetch` had no deadline, so
  every query stayed pending forever. It was not a code defect: with the stale
  process killed, a clean backend answered `/api/health` in 90 ms with
  `core_artifacts_available: true` and all 11 artifacts present, and the whole
  demo walked through without a single exception.

  *Fixed (none of these can change a number).* A **20 s request deadline** in
  `api/client.ts`, so a silent backend now reaches "API unreachable" rather
  than hanging — verified against a listener that accepts and never answers:
  21.6 s, where before it was never. The page **`<title>`**, which was
  `frontend`. The **270 Cytoscape warnings** (`institutionLabel` mapped before
  the data exists) by scoping the mapper to `node[institutionLabel]`, which is
  what Cytoscape's own warning recommends; labels still draw, confirmed in a
  screenshot. And the **blank panel on a non-numeric campaign id**, which now
  says "Not a campaign id" with a link back to the list. Frontend: 52 passed,
  lint and build clean.

  *Reported, not fixed, because both change what the demo shows.*
  `/api/demo/aggregate` **returns 500** on a NaN in the 1% sample's
  `phase4_compare.csv`, and because the error is rendered outside
  `CORSMiddleware` the browser calls it a CORS failure and the page says
  "Could not reach the API" with the backend healthy. Repairing it would put
  **development-sample** differences under the heading "And how often does it
  hold?". The **CYCLE still does not read as a ring** (219: 5 of 7 edges join
  circle-adjacent pairs, re-measured) and re-laying it out would invalidate
  the run sheet's "say this, not that" guidance the night before it is used.

  *Measured in the walk.* All three demo campaigns render; the visibility
  control steps 241 through 100/77/46/23% and 219 through 100/71/57/29%,
  matching the API exactly; "this bank sees X of Y" **agrees with the API's
  `n_visible` on 23 of 23** bank-campaign pairs; the live panel's toggle takes
  **526 ms** end to end and flips the demo campaign from **missed** to
  **found** at `2022-09-08 06:00:00, I4` (purity 100%, coverage 14%, 66.0 h
  before the deadline).

  *Changed:* `frontend/index.html`, `frontend/src/api/client.ts`,
  `frontend/src/components/CampaignGraph.tsx`,
  `frontend/src/pages/CampaignDetailPage.tsx`, `docs/demo_checklist.html`
  (cold-start commands with their expected output, 11 steps with durations,
  the live-panel click path, a provenance box, and an 8-row troubleshooting
  table). No backend code and no research code changed.

- **2026-11-16 (C1's outcomes pre-registered, before it runs)** — session C1
  is approved to run. Before it does, its three possible outcomes are
  [written down](#c1s-three-outcomes-pre-registered-before-the-run--2026-11-16)
  and two of the three say **stop**: (a) a low-edge tau with `f1_degenerate`
  true means the diagnosis holds and C2 follows; (b) a low-edge tau with
  `f1_degenerate` **false** means the floor is a genuine optimum and this
  README's explanation is wrong, so the write-up is corrected before nine more
  cells are spent under it; (c) no low-edge tau at all means session B stopped
  for a reason not yet found. A mixed result counts as (b). The `C1g` cell
  decides the branch from the cell's own rows and prints the validation curve
  behind the verdict in every branch, so the classification carries its
  evidence rather than resting on a boolean — it was exercised against
  fabricated cells for all four cases first. C1 runs alone because ~45 minutes
  buys a checkpoint on a policy that has never executed on real data.

- **2026-11-16 (the low-edge policy decided, the degeneracy flag, and three
  sessions instead of five)** — session B's stop is explained, the
  pre-registered rule it fired is changed with approval, and the ten remaining
  stage 4.1 cells are re-planned from measured timings.

  *Why B stopped: settled from its own output.* Summing `eval_seconds` over
  each finished cell's eight institutions and scaling by the measured ratio
  cell-wall ratio gives `t100_s0` = 2,774.0s (**46.2 min**) and `t100_s1` =
  2,662.2s (**44.4 min**), from eval sums of 2,568.5s and 2,465.0s.
  (Corrected 2026-11-28: the sum and the scaled wall were quoted as one
  number.) Two cells plus one in flight is ~2.3 h, so the 12 h
  limit is excluded and the **low-edge F1 tau rule** is the only cause that
  fits. The **25-55 min per-cell estimate was right**, not 5-10× low as one
  reading of the evidence had suggested, and the diagnostic session written to
  settle the question was dropped unrun.

  *The policy, changed with explicit approval.* A low-edge F1 tau is now
  **recorded at the floor tau, flagged, and kept in the pooled means** — see
  [DECIDED: a low-edge F1 tau is recorded and
  flagged](#decided-a-low-edge-f1-tau-is-recorded-and-flagged--2026-11-16).
  The rule was pre-registered against a suspected bug; the mechanism is not
  one. Excluding the cell instead would drop exactly the starved institutions
  that demonstrate what fragmentation costs and would **raise the isolated
  floor**, the one arm every Phase 4 contrast is measured against. Extending
  the grid downward was rejected as a frozen-definition change that would
  re-run all 12 cells, and is recorded as a follow-up study instead.
  `--stop-on-low-edge-tau` restores the old behaviour; `--allow-low-edge-tau`
  is accepted and ignored.

  *The flag the policy required.* Every (institution, cell) now records
  **`f1_best_value`** — the validation campaign F1 **at** the chosen tau — and
  **`f1_degenerate`**, true when that value is `<= 0.01`, an epsilon fixed
  before any cell ran under the new policy. Every pooled, union and comparison
  row carries `n_f1_degenerate` the way it already carries the binding-budget
  count, because a mean mixing flat-curve cells with real-maximum cells is not
  one quantity. **`f1` and `total_10` stay primary**: the flag informs
  interpretation and must not select the comparison point, or the choice
  becomes post hoc.

  *B's two cells are backfilled, not re-run.* The value is already implicit in
  their `_summary.csv`, and `backfill-f1-value` reconstructs it as
  `2PR/(P+R)` of the validation row at the `f1` point, re-evaluating nothing.
  Verified against the measured curves over all 32 (cell, institution) pairs
  of the sample dry run: agreement to **≤2.22e-16**, one ULP — not bit-exact,
  because the per-cell CSV stores precision and recall at 16 significant
  digits. The assembly session now **refuses** to write a report over cells
  missing the column, naming them and the command, because a missing value
  would be counted as not-degenerate.

  *Two findings from checking the work rather than from the work.* The chain
  was re-run on the sample to confirm the new columns reach every report: both
  structural checks held exactly (ceilings **0.0** across all four conditions,
  union = centralized **0.0** over 32 comparisons) and all 37 files carry the
  new columns. Its **timings were discarded** — the test suite ran twice while
  it was in flight, so its within-run ratios are not comparable and the
  committed 2026-11-15 cost figures stand. That re-run then exposed a defect
  in `verify_phase4_crosscheck.py`: it read the **regenerable** local
  `phase4_chain.json` for figures the cross-check document sources from the
  **committed** `phase4_chain_sample.json`, so a later local run could make a
  committed figure pass or fail either way. It now reads the committed payload
  first — **77 passed, 0 failed, 10 skipped**. And the sample turns out not to
  exercise the degenerate regime at all: `f1_best_value` runs 0.074-0.588
  there, so the flag is false everywhere and its first real test is C1.

  *Three sessions, not five.* At a measured 46 min per cell, 10 h of headroom
  is 13 cells rather than 3, so §5n is now **C1** (`t100_s2` alone, ~0.8 h, so
  the policy change is observed on its own), **C2** (0.75 and 0.50, six cells,
  ~4.6 h) and **C3** (0.25, three cells, **and the complete report over all
  twelve**, ~2.5 h). C1 and C2 take only session A's boosters, so neither can
  be held up by the other. C3's merge of evaluation and assembly is safe
  because `evaluate-isolated` already reloads finished cells, with one
  condition the input check enforces: the nine staged cells must be **renamed**
  (D6) and **backfilled** *before* the run, or the concat produces two column
  sets with NaNs in each.

- **2026-11-15 (O1 decided; the comparison, the Kaggle sessions, the live
  panel and the cross-check)** — Phase 4 is now implemented end to end, with
  one dry run behind it and no full-data numbers yet.

  *O1 = `matched_seed0`, and three things with it.* The centralized comparator
  is model seed 0, **0.696 / 0.780**: Phase 4 studies fragmentation, not model
  seed, and every federated booster is model seed 0, so any other reading
  would carry a model-seed difference inside the contrast.
  `phase4_seeds_as_model_seeds` is rejected explicitly — it would make
  centralized the only arm whose model varies per cell, so its spread would be
  model noise against every other arm's visibility noise. Phase 3's
  **0.679 / 0.760** stays the baseline headline as a five-model-seed mean, and
  the two numbers now have [their own section](#the-two-centralized-numbers-and-why-both-are-right)
  explaining what each is, next to both. The notation `0.679 [0.661, 0.696]`
  is gone from all five sites — it read as a confidence interval and is a seed
  range. And Known limitations now states the floor **before** any Phase 4
  number is interpreted: the model-seed spread is 0.035 recall / 0.040
  relative, exactly **2 campaigns of 56**, a seventh to a fifth of the
  union → centralized gap, so a difference between arms smaller than ~0.04
  relative must not be reported as an effect. Every comparison row carries
  `below_seed_noise_floor` so the write-up cannot forget.

  *The comparison enforces rule 1 instead of assuming it.*
  `federation/compare.py` raises when two arms do not cover the same cells; a
  cell undefined on one side removes the **pair**, not just its own side; and
  the per-institution ceilings must agree across all four conditions, which is
  the measurable form of the 4.3 result and raises if it ever fails. No
  standard error is taken across the non-exchangeable institutions — each
  difference carries its median, range and sign counts.

  *Dry run on the 1% sample, the whole chain, four targets, 2,609s, exit 3.*
  Exit 3 is 12 F1 taus at the **low** edge of the grid, which is expected at
  the sample's ~3.3% positive rate and is a stop condition only on full data.
  Two checks came out exactly right **across all four targets**: all four
  per-institution conditions share **every** oracle ceiling (max disagreement
  0.0, over 256 ceiling cells each), and the union ceiling equals the
  centralized ceiling (difference 0.0, over 32 comparisons). Committed as
  [`phase4_chain_sample.{md,json}`](docs/reference/phase4_chain_sample.md),
  fenced development-only. Measured per-cell ratios against isolated:
  **fedavg 1.21x** — not 8x, because the raw featurisation of a view is shared
  across the eight boosters scoring it — evidence 0.85x, fedavg_evidence 1.06x,
  and evidence training 1.46x. *Those replace a first set of ratios taken from
  a single cell (1.41 / 1.15 / 0.44 / 4.2), every one of which was wrong: the
  four-cell measurement is in one process, and the one-cell training figure had
  the cold boundary-account pass inside it.* **No condition is meaningfully
  more expensive than isolated** — all four ratios fall between 0.85 and 1.21,
  inside a per-cell spread of ±40% — which is what makes the Kaggle plan
  affordable, and it cut session G's estimate from 7-11 h to 3-4 h. Dropping
  4.3 is
  **verified** to leave a complete 4.1/4.2/4.4 result with the four missing
  contrasts named rather than silently absent.

  *Five Kaggle subcommands and six sessions.* `evaluate-fedavg`,
  `train-evidence`, `evaluate-evidence`, `evaluate-centralized` and
  `compare-conditions` share one resumable per-cell driver that re-derives a
  reloaded cell's exclusions, and **each session prints a CALIBRATION line
  after its first cell** so the rest of the plan is sized from a measurement
  rather than from an extrapolation. `evaluate-isolated` is untouched, because
  stage 4.1's sessions B and C depend on it. Sessions D-J are in
  [`run_on_kaggle.md` §5m](backend/scripts/kaggle/run_on_kaggle.md), with 4.3
  last so it can be dropped.

  *The live panel.* `/live`: one window, one toggle, recomputed on the spot,
  with the aggregate table beneath it. Purity and coverage come from one new
  definition, `clusters.cluster_match_detail`, which `cluster_hits_campaign`
  now delegates to, so a displayed number cannot disagree with the frozen
  match. Needs only the 8 boosters of one cell — about 14 MB, against 170 MB
  for all 96.

  *The cross-check.* [`phase4_crosscheck.md`](docs/reference/phase4_crosscheck.md)
  is one table over every Phase 4 figure here, and
  `scripts/verify_phase4_crosscheck.py` re-derives each one from its source
  file: **70 passed, 0 failed, 9 skipped**. The nine are session B's, reported
  before its CSVs were committed, and they are listed as the figures this
  README asserts on trust. Two tolerances that had been loose enough to hide
  drift were tightened, which corrected "inside 2%" to **2.2%**.

- **2026-11-15 (stages 4.2, 4.3 and 4.4 implemented; D1-D6 recorded; one
  decision stopped)** — the three remaining Phase 4 arms exist in code and are
  tested. None has produced a number.

  *D6 first, as instructed.* `uncapped_*` → `per_inst_*` throughout, because
  session B measured every per-institution budget binding on full data against
  0 of 8 on the sample. Not back to `budget_*`, which invites comparison
  against a centralized model's genuinely budgeted B a day while the union
  spends up to `K × B`. The sample misled for a statable reason: whether a
  budget binds is a property of **data density**, and thinning the background
  to 1% is exactly the operation that changes it.

  *4.2 — the FedAvg analogue is score averaging.* Trees have no parameter
  vector space to average in: discrete split structure, sequential fitting on
  residuals, and different roots on different views. So the combination happens
  at the output, with equal weights because unweighted is untuned. The raw
  featurisation is shared across the K boosters scoring one view — otherwise
  4.2 costs 8× — and two tests pin that path to **bit equality** against
  featurising once per booster.

  *4.3 — boundary evidence, and a definitional consequence worth more than the
  code.* The union of the views holding an account is, for that account, the
  whole window: visibility is an endpoint rule, so the owner already sees every
  incident edge, and every node feature is an aggregate over incident edges.
  That makes the implementation one pass, and it makes the augmentation a
  **no-op for accounts an institution owns** — what moves is the profile of a
  boundary counterparty. And because rows do not move, **the ceiling cannot
  move**: 4.3 can only recover more of its ceiling, never lift it. An earlier
  note expected exchange to raise a ceiling; that was a form that moves
  transactions, and this is not it.

  *4.4 — centralized as the `K = 1` case.* Evaluated through a degenerate
  one-institution assignment, so tau selection, the grid-edge policy, the
  ceiling and the summariser are the same code as every other arm, and D4's
  `total_B = per_inst_B = B` falls out of `budget_share(B, 1)` instead of being
  special-cased. Confirmed from a committed Phase 3 file, not only from session
  B: the centralized ceiling at L = 48 is **0.8928571, 50 of 56, identical at
  all five model seeds** — exactly the union ceiling 4.1 predicts.

  *One stop condition fired.* **O1:** Phase 3's seeds are model seeds, Phase
  4's are visibility seeds, and all 96 Phase 4 boosters are model seed 0. The
  README's long-standing "0.679 [0.661, 0.696]" turns out to be a **five-seed
  mean with the seed range beside it**, not a confidence interval — so D4's two
  requirements (the 3-seed Phase 4 scope, and reproducing 0.679 / 0.760) cannot
  both hold. Implemented as three named policies with **no default**;
  recommendation `matched_seed0`, which makes the comparator 0.780 and widens
  the room for 4.2 to 0.18-0.28.

  *One bug caught by a test that would otherwise have been invisible.* The
  shared-evidence cache held float32, which made the substitution lossy by
  ~1e-7 on the log-amount columns for **every** account — including those where
  it must be an exact no-op — so 4.3a would have differed from 4.1 by float
  noise in every node column. It holds float64 now.

  *Also:* condition labels settled (`fedavg`, `evidence`, `fedavg_evidence`
  replacing `fedavg_only` / `fedavg_embedding`, in `constants.CONDITIONS` and
  the frontend theme); `isolated.run_cell` parameterised over the condition and
  the scorer so no evaluation logic is duplicated;
  [`docs/reference/phase4_unprompted_decisions.md`](docs/reference/phase4_unprompted_decisions.md)
  records every choice D1-D6 did not cover. **19 new tests**
  (`tests/test_federation_phase4.py`), backend **434 passed / 25 skipped**,
  frontend 48 passed, `tsc -b` clean.

- **2026-11-15 (stage 4.1 — session B: six cells evaluated, and the stage's own
  prediction overturned)** — the ceiling argument survives full data; the
  reading built on top of it does not.

  *The structural claim is confirmed.* The union's test oracle recall is
  **0.8928571** — 50 of 56 campaigns — at target 1.00, **identical** to the
  centralized L = 48 ceiling of 0.893. Eight institutions between them can
  reach every campaign a centralized model can reach, on the full data and not
  only on the sample.

  *The result is that reaching the ceiling and recovering it are different
  things.* Relative to that same ceiling the union recovers **0.500 / 0.600**
  (seeds 0 / 1) against centralized **0.760**, raw 0.446 / 0.536 against 0.679.
  Identical ceilings mean identical visibility, so the gap is **scoring**, not
  structure. This **contradicts** Reading 2, which found each institution
  reaching 0.62-0.89 of its own ceiling on the sample and concluded that
  sharing model knowledge addressed an already-saturated part. On full data an
  institution reaches **0.306-0.369** of its own ceiling, and there is
  **0.16-0.26 of relative recall** between the union and the centralized model
  at unchanged visibility — measured room for `fedavg`, where the sample said
  there was none. Reading 2 is marked withdrawn in place rather than deleted,
  because it was written in advance and that is where it was written.

  *Three things handled alongside it.* **(1)** The grid-edge policy fired for
  real: seed 0, institution 0, the F1 point, rejected at 0.9999999 — undefined,
  excluded from **both** pooled means, named in `undefined_institutions`, never
  scored 0, leaving that mean over seven. It is a **representability** limit,
  not a short grid: `1 - 1e-7` is the last rung of the tail's decimal ladder
  that float32 keeps distinct from 1.0, and the single float32 value above it
  is excluded deliberately for reproducibility, so the grid is already at its
  useful maximum and what the top edge points at is the class weighting.
  **(2)** The per-institution budgets **bind** on full data,
  `binding_fraction = 1.0`, against 0 of 8 on the sample — so `uncapped_*` said
  the opposite of the data and is renamed `per_inst_*` throughout (D6).
  Reverting to `budget_*` stays rejected for the reason it was rejected
  before. The PRIMARY pair is unaffected: `f1` and `total_10` were designated
  on the matched-volume reading, which is structural. **(3)** A low-edge F1 tau is a live risk at
  targets 0.50 and 0.25 — two cells chose 0.1, one step above the floor. If a
  cell lands on 0.05 the session stops without recording it, and that is the
  rule working; it gets reported, not re-run with `--allow-low-edge-tau`.

  *One defect fixed before C.* Confirming the grid-edge policy turned up that
  the reload path carried a cell's rows but **not** its exclusions: session C
  would have exited 0 while writing a report containing B's excluded cell, and
  would not have named it. `_reloaded_cell_edges` re-derives both from the
  reloaded rows, with the CSV round trip handled explicitly — `tau_edge` comes
  back as NaN and a boolean column can come back as the truthy string
  `"False"`. Two tests added (**53** in `test_federation_isolated.py`, backend
  **415 passed / 25 skipped**): the one-of-eight exclusion session B actually
  produced, where an off-by-one would still look plausible, and the reload
  carry-over. Session B's reports are **not** committed yet — they cover two of
  four targets and C writes the complete set, which lands in `docs/reference/`
  after it.

- **2026-11-15 (stage 4.1 — session A: 96 boosters trained on the full data)**
  — the first full-data numbers of Phase 4, and one finding that had to be
  settled before any pooled number is built.

  *Session A ran clean.* Kaggle commit mode, CPU, the IBM dataset as the only
  input: pre-flight passed, `train-isolated` exited **0**, 96 institution-cells
  written in **2.25 h** (against a 2.5-4 h estimate) at a **5,353 MB** peak,
  83.8s mean per booster. Evidence committed to
  [`docs/reference/train_isolated.{md,csv,json}`](docs/reference/train_isolated.md);
  the ~170 MB of boosters stays out of the repo and is attached to sessions B
  and C from session A's Kaggle output. Coming in under the estimate does not
  license merging B and C — training was the half of the estimate anchored on
  a measured Phase 3 number, evaluation is the half that is not.

  *The thin-positive tiers never fired, and are recorded as right in advance
  and not binding:* 96 of 96 cells `normal`, 0 `untrained`, 0 `thin`, thinnest
  cell 1,003 positives against a threshold of 10. Kept in the code unchanged.

  *Result: full visibility is the outlier, and below it the spread is flat.*
  The thinnest cell of all 96 is at target **1.0** (seed 1, institution 2), not
  at 0.25, as stage 4.0 predicted. The spread across institutions is **2.42×**
  at target 1.0 and then **1.93 / 1.89 / 1.91** at 0.75 / 0.50 / 0.25 — the
  three fragmented targets inside 2.2% of each other, with target 1.0 sitting
  25-28% above all three. So
  full visibility concentrates campaigns and starves some views, and below full
  visibility the degree of fragmentation does not measurably change how
  unevenly positives are spread. The sample's monotone decline across all four
  targets does not survive: only its first step does. Consequence for 4.2 and
  4.3: a difference between the 0.75, 0.50 and 0.25 arms cannot be explained by
  how thinly positives are spread, because there they are spread equally
  thinly. *Correction in the same step:* a first draft of this table pooled
  both lookbacks into the stage 4.0 column, which is not Phase 4's scope
  (L = 48 only) and inflated it — target 1.0 read 4.22× rather than 3.13×, and
  the "roughly half the sample's magnitude" claim drawn from it was an artefact
  of the mixed lookbacks. At L = 48 it is 2.42 against 3.13 at target 1.0, and
  at 0.25 the full data is **higher** than the sample (1.91 against 1.60).

  *Stated next to the numbers, not only in Known limitations:* the **level** of
  the isolated per-institution mean is not interpretable on its own, because
  K = 8 is a construction and institution 0 is a deterministic hub. Only
  differences against 4.2/4.3, paired per institution, are. §5(a) had defined
  the mean as "what does a typical bank achieve alone"; that phrasing is
  removed, and the caveat now sits in §5(a), at the head of the measured
  numbers, in Known limitations, and in the generated report's preamble.

  *Recorded: the eight institutions are not exchangeable.* Institution 0 held
  the most positives in **12 of 12** cells, deterministically —
  `assign_institutions` breaks ties at the lowest index with every load at 0,
  so the dataset's largest bank is always institution 0's, and the assignment
  is seed-independent. Volume is balanced to one endpoint-slot, but institution
  0 is one hub bank plus small ones and holds **44.2%** more positives on
  **2.0%** more rows: reach, not ownership. Consequences, in full under
  [not exchangeable](#the-institutions-are-not-exchangeable-institution-0-holds-the-hub-bank):
  neither pooled mean may be read as "a typical bank"; the mean survives as the
  floor because 4.2 and 4.3 are paired per institution, so the atypicality
  cancels in the contrast; no interval is affected, since the CIs bootstrap
  over campaigns and no standard error is ever taken across institutions; and
  weighting was considered and rejected. New:
  `scripts/run_institution_composition.py` makes both sample-measured tables
  reproducible in ~4s.

  *Added before B and C so the CSVs carry it:* every pooled mean now reports
  its **median, min and max with the institutions that produced them**, over
  exactly the institutions the mean averages, with undefined cells excluded
  from the spread as they already are from the mean. Two tests pin the
  denominator and the tie-breaking (backend **413 passed / 25 skipped**). A
  stale `budget_*` in the report preamble was corrected to `per_inst_*` at the
  same time.

- **2026-11-14 (stage 4.1 — naming, primary points, and the 4.2 constraint)**
  — three things fixed before any federated arm exists.

  *The per-institution full-budget points are renamed `uncapped_10/50/100`*
  (renamed again to `per_inst_10/50/100` on 2026-11-15, [D6](#decision-log)),
  in the schema, the reports and every table. For an isolated institution
  they are not budgeted operating points at all — the budget binds in **0 of
  8** institutions at every target — and a name reading `budget_10` invites
  exactly the comparison against a centralized model's genuinely budgeted
  10/day that the binding count exists to prevent. The binding count stays
  beside them, and remains authoritative per cell.

  *Two PRIMARY comparison points designated: `f1` and `total_10`*, the only
  two where the threshold is determined by something — the frozen selection
  rule on validation, and a budget that actually binds (5-7 of 8, against 0
  of 8 at the uncapped points). Every Phase 4 condition comparison is made at
  these two. Fixed now, before any federated arm exists, for the same reason
  equal tuning effort was: a comparison point chosen after seeing which arm
  it favoured is not a comparison point. It travels in the data as a
  `primary` column, so 4.2 and 4.3 cannot quietly compare somewhere else.

  *The combined reframing is recorded before 4.2 is designed:* the isolated
  union already reaches the centralized ceiling, **and** isolated
  institutions are **evidence-limited rather than alert-limited** — 0.6-0.9
  of their own ceiling, with the alert budget binding in 0 of 8. **Any
  benefit from 4.2 or 4.3 must therefore come from improving the scorer**,
  not from assembling clusters that could not otherwise be assembled and not
  from relieving alert pressure. A null result stays an expected possible
  outcome, reported as a finding.

  *Sessions B and C now assert their inputs in the first minute* — all 96
  booster directories present, complete, non-empty and spot-loaded at L = 48
  with 66 features — **before** the scope and grid pre-flight, because a
  missing booster is the likelier failure and `evaluate-isolated` never
  trains. One correction to the instruction: there is no shared `spec_L24` /
  `spec_L48` pair to check as there was for the GNN. Each institution fits
  its **own** feature spec on its own view — that is the condition — so every
  booster directory carries its own `feature_spec.json` and all 96 are
  checked.

  49 tests, backend 411 passed / 25 skipped.

- **2026-11-14 (stage 4.1 — the grid applied, budgets audited, the run
  planned)** — four approved changes, and the full-data session plan.

  *`MODEL_TAU_GRID` extended to `1 - 1e-7`*, six points, applied before the
  run and not in response to a result. 1.0 is excluded because `score >= 1.0`
  would keep whatever rounds to exactly 1.0, which depends on the build.
  Recorded with it: a finer tail does give threshold selection slightly more
  freedom, and that is acceptable **because the selection rule is fixed in
  advance and applied identically to every model and condition** — so it is
  not a tuning advantage for any arm.

  *Every `(institution, operating point)` cell now carries `budget_binding`*,
  false when the budget tau sits at the bottom of the grid, and **every
  pooled budget number prints how many of its cells had a binding budget**,
  with the non-binding institutions listed. An isolated institution sees a
  fraction of the traffic and is often under a nominal budget without the
  budget doing any work, while the centralized model at the same nominal
  budget is not; pooling those compares a budgeted operating point against an
  unbudgeted one. Standing rule recorded: where the binding fraction differs
  materially between conditions, the README says so rather than averaging
  over it.

  *The union-ceiling claim no longer carries a figure anywhere.* It is an
  **argument from the frozen visibility rule**; the sample run is cited only
  as a consistency check, in which the two agreed exactly in every cell. The
  numbers are withheld until the full-data run confirms one, including in the
  earlier entries, which now say so.

  *Two things the re-run with the new grid showed.* The single cell that had
  **no affordable tau** before — institution 6 at target 0.75, at `total_10`
  — now has one, and no cell on the sample is undefined any longer: the
  missing operating point was missing because the grid stopped too early. And
  the per-institution budgets **never bind on the sample**: 0 of 8 institutions
  at `per_inst_10/50/100` at every target, against 5-7 of 8 at `total_10`
  (*reversed on the full data, 2026-11-15 — they all bind*). An
  institution that sees a fraction of the traffic cannot reach 10 alarms a
  day even at the loosest threshold, which is precisely why the binding count
  is now printed beside every pooled budget number. The re-run also came in
  at **317s** against the earlier 628s, the shared score cache.

  *The full-data run is proposed, not started:* three CPU sessions in commit
  mode — train 96 boosters, evaluate two targets, evaluate the rest and write
  the complete report — with cell-by-cell code, per-session inputs, exit-code
  meanings and what to expect, in
  [`run_on_kaggle.md` §5l](backend/scripts/kaggle/run_on_kaggle.md). Three
  rather than one because 7-14 CPU hours against a 12-hour limit would fit
  only the optimistic end, and the split falls where the work is already
  resumable.

- **2026-11-14 (stage 4.1 — grid-edge policy, and the sample figures fenced
  off)** — both decided before the full-data run, so no cell's treatment can
  depend on having seen which cells hit an edge.

  *Every 4.1 figure is now marked development-only and not quotable*, in the
  subsection itself and under Known limitations. The reason is the tau
  behaviour diagnosed yesterday: the sample's 3.3% positive rate against the
  full data's 0.102% moves the class weights by an order of magnitude and with
  them every chosen threshold, and so every recall, precision and alert rate
  downstream of one. The exception is noted rather than quietly relied on —
  the union-ceiling claim rests on an argument about the frozen visibility
  rule, not on this run, but its figures are still sample figures and its
  full-data confirmation is pending.

  *A tau at the TOP of the grid now makes that operating point undefined* —
  excluded from both pooled means, listed with its **rejected tau** and the
  reason, never scored 0 — because the optimum lies beyond the grid and the
  point was not found. It is reported exactly like an unaffordable budget, and
  for the same reason: a detector that could not be operated at a point was
  not measured there.

  *A bottom-edge F1 tau stops the full-data run and is not recorded*, with
  `--allow-low-edge-tau` for the sample only. Both paths were verified on the
  sample: the default stops with nothing written, the override writes the cell
  and still exits 3.

  *One refinement to the rule as stated, and it is not small.* A bottom-edge
  **budget** tau is neither flagged nor excluded, because it says only that
  the budget is loose. Measured: **166 of 224** (institution, operating point)
  cells on the sample chose tau = 0.05, of which **163 are budget points** and
  only **3 are F1 points**. Treating every low edge alike would have stopped
  on or excluded three quarters of the matrix for the uninteresting reason
  that `per_inst_100` is easy to satisfy.

  *Proposed, awaiting approval:* six more grid points at the top — 0.99995
  through 0.9999999 — continuing the existing tail's halving pattern.
  `MODEL_TAU_GRID` is frozen, so the code is unchanged. Evidence: the current
  headroom is **one** grid point (the highest tau ever chosen on full data was
  0.9995), the extension is nearly free (**2.6s** per sweep step above 0.99
  against 9.1s at 0.05, so ~26 minutes across the 96-cell run), and it stops
  where float32 does (the largest float32 below 1.0 is 0.99999994, and
  `1 - 1e-8` **is** 1.0). **1.0 itself is excluded on purpose**: `score >= 1.0`
  would keep whatever rounds to exactly 1.0, which is not reproducible across
  builds.

  40 tests in `test_federation_isolated.py`; the policy is pinned by tests
  that stub tau selection, so they are about the policy rather than about
  coaxing a fixture into producing a particular threshold.

- **2026-11-14 (stage 4.1 — BUILT)** — **the isolated condition exists, is
  tested, and has already produced one result.**

  *What was built.* `federation/isolated.py`: the masking scorer,
  per-institution training on the institution's own view, the per-institution
  oracle ceiling through the same mask, the union (earliest detection wins,
  clusters deduplicated by account set), the two pooled means with their
  denominators, seven operating points, and `run_cell`, which both runners
  call so the local and Kaggle reports cannot drift. The frozen scope is now
  **in code** as `constants.PHASE4_SEEDS` and `constants.PHASE4_LOOKBACK_H`,
  and `evaluate-isolated` refuses more than one lookback outright.
  `tests/test_federation_isolated.py`, **36 tests**; backend **397 passed, 25
  skipped**. New runner subcommands `train-isolated` and `evaluate-isolated`,
  resumable per institution and per `(target, seed)`; the evaluator never
  trains, so a lost session cannot silently retrain on different boosters.
  Verified across processes: the eight taus chosen in one process are the
  eight chosen from the saved boosters.

  *A result, not a development reading.* The isolated **union's** oracle
  ceiling equals the **centralized** ceiling exactly, with the 6-hour
  detection grid, the lookback and the deadlines in force. *(Amended the same
  day: this is carried as an **argument** from the frozen visibility rule with
  **no figure attached** until the full data confirms one; the sample run is a
  consistency check, in which the two agreed exactly in every cell.)* The
  degree-2 argument carries through time — the institution holding an account
  with two campaign counterparties sees the same component in the same window
  at the same detection time, so it matches not only the campaign but the lead
  time and the side of the deadline. Recorded in the Decision log, with the
  consequence declared in advance: **a null result for 4.2 or 4.3 is an
  expected possible outcome**, to be reported as a finding.

  *Three development readings* (sample; the thinned background makes
  precision, alert rates and budget taus untransferable). An individual
  institution's own ceiling is far lower and moves the **opposite** way to the
  union's — test mean 0.194 at target 1.0 against 0.442 at 0.25 — so the
  dose-response runs in opposite directions for the two pooled numbers. Each
  institution nevertheless achieves **0.6-0.9 of its own ceiling**: its
  problem is not that it detects badly on what it sees, it is that it cannot
  see. That is a prediction about 4.2 versus 4.3 worth having on the record
  before either runs. And both approved reporting rules fired on real data —
  institution 6 at target 0.75 has **no affordable tau** at `total_10`, so
  that cell is undefined and the pooled mean is over 7 institutions and says
  so, while deduplication sheds **80-138** duplicate clusters a cell at
  targets 0.75 and below against **3-8** at target 1.0.

  *The sample run exits 3, at the LOW edge of the tau grid* — three of 32
  institution-cells chose tau = 0.05, the opposite direction from stage 3.3's
  near-1 problem, because the sample's 3.3% positive rate puts class weights
  near 30 instead of 495-3,461. Expected on the sample; on full data either
  edge must be explained. Both runners now print **which** edge was hit, and
  the explanation of the two directions lives in `_edge_tau_rows`.

  *Seven operating points, because four would have flattered the floor.* At
  target 0.25 the union's deduplicated volume is 39.8 false alarms a day at
  `per_inst_10` against 18.3 at `total_10` — eight institutions each inside 10 a
  day are not together inside 10 a day. Both readings are kept, and the
  per-institution-budget union prints its realized total beside it.

  *One performance defect found and fixed during the run.* The union's cluster
  pass was given fresh scorers, so it re-featurised every window for every
  institution at every operating point, and a cell that should take minutes
  hung. Each institution now owns one warm `CachingScorer` that the
  per-institution evaluation and the union pass share; the cell that hung now
  finishes in 151s. The full-data estimate is revised to **7-14 CPU hours**
  for the 96 institution-cells.

  *Also corrected:* `boundary_accounts`' description pointed at "stage 4.1's
  exchange condition", which is now stage 4.3. And a limitation is recorded:
  `constants.CONDITIONS` and the frontend still spell the middle two
  conditions `fedavg_only` / `fedavg_embedding` where this README says
  `fedavg` / `fedavg_exchange`. Only `isolated` is in use so far and it
  agrees; the rename touches the results schema and the frontend, so 4.2 does
  it once, deliberately.

- **2026-11-14 (stage 4.1 — APPROVED, with one measured correction)** — the
  design is approved with six decisions and implementation begins.

  *Scope settled.* The five-seed/two-lookback instruction is **withdrawn**;
  the frozen scope stands at **3 seeds, L = 48**, 96 cells. Standing rule
  recorded for any future widening: **seeds widen, lookbacks do not**.

  *Two reporting rules fixed.* The per-institution mean is now reported
  **twice** — over all 8 institutions and over **trained** institutions only
  — because one mean conflates "cannot see the campaign" with "had no labels
  to learn from", which are different claims about federation. Recall 0
  versus undefined is accepted unchanged.

  *The union now has an owner.* Its matched-total budget (B / K, deduplicated)
  is accepted, and the README states **whose number it is: a regulator or FIU
  receiving all eight alert streams, not a bank** — no individual bank can
  compute it or benefit from the deduplication. Equal split is primary
  **because it is untuned**: an optimised allocation would be a tuning step
  the equal-effort constraint does not cover.

  *Declared in advance:* a **null result for 4.2/4.3 is an expected possible
  outcome**, to be reported as a finding and not treated as a failure to tune,
  because the isolated union already reaches the centralized structural
  ceiling and leaves no structural headroom to recover.

  *One correction to what was written yesterday.* The reversal mechanism in
  §4(a) was stated as "at target 1.0 a campaign's accounts are all moved to
  one institution". That is true of only **144-147 of 258** campaigns.
  Measured and rewritten: full visibility needs **one institution to be an
  endpoint of every campaign edge**, which for a hub topology means holding
  the hub rather than the whole campaign, so 113 campaigns reach visibility
  1.0 with their accounts still spread across institutions. The per-institution
  figure is also now stated to be a **mean over the 8 institutions, not a
  max**, with the strongest-institution column added — the reversal survives
  there too (0.353 at target 1.0 against 0.609 at 0.25), so it is not an
  artefact of averaging. `run_structural_ceiling.py` now prints the reach
  distribution and the single-holder count that back these claims.

- **2026-11-14 (stage 4.1 — PROPOSAL ONLY, awaiting approval)** — **the
  isolated condition is designed, nothing is implemented.**

  *What changed in the plan.* Stage 4.1 is now the **`isolated` condition** —
  each institution trained and scoring on its own view alone — and the
  tree-model definitions of `fedavg` and `fedavg_exchange` move to **4.2** and
  **4.3**. The floor comes first because a federation that cannot beat
  uncoordinated banks each reporting separately has bought nothing.

  *The design.* An institution is restricted by its **scorer**, not by its
  data: `full_df`, `camp`, the detection grid, the horizons and the deadlines
  stay global and identical to Phase 3, and institution *i*'s scorer returns 0
  outside `views.visible_mask` and its booster's probability inside, with
  features built from the view alone. **No line of the Phase 3 evaluation code
  changes.** Passing the view as `full_df` is rejected and why is recorded: it
  would move the ground truth, because the unassigned-laundering set that
  makes a cluster `ambiguous` is derived from that argument. Each institution
  gets **its own oracle ceiling** per target, through the same mask, never
  clamped and never the centralized 0.821/0.893.

  *Measured for the proposal*, `scripts/run_structural_ceiling.py` (new,
  under 10s on the sample): the per-institution **structural** reach runs
  **backwards** — 0.255 at target 1.0 against 0.546 at 0.25, because at
  target 1.0 a campaign sits inside one institution while at 0.25 its
  scattered edges are each seen by both endpoints — and the **union equals
  the centralized value at every target** *(carried without a figure: see the
  amendment below)*.
  That identity is a theorem the script checks: a three-account component
  contains an account with two campaign counterparties, whose institution is
  an endpoint of both edges. Consequence recorded under Known limitations:
  any `exchange`-over-`isolated` benefit cannot be attributed to "the cluster
  could not be assembled from one view".

  *Two decisions requested, with the premise of one corrected.* The thin-data
  risk is at the **100 bin**, not the 25 bin (stage 4.0: 3.13× positive spread
  at target 1.0 against 1.60× at 0.25). Proposed: 0 positives → `untrained`
  and recall **0** (an outcome, not missing data); 1-9 → trains, flagged
  `thin`; `MIN_POSITIVES_TO_TRAIN` stays a reporting threshold, not a gate.
  And zero qualifying clusters at an existing tau → recall **0** (Phase 3
  precedent: the no-format GNN at 10 FA/day), while **no affordable tau on the
  grid** → **undefined**, excluded from the pooled mean and listed, because
  `select_tau_for_budget` already returns `None` for exactly that and 0 would
  conflate "found nothing" with "cannot be run here".

  *Raised as an objection.* Eight institutions each at 10 false alarms a day
  spend 80 a day, so the **union's primary operating point matches total
  volume** (B / K per institution, duplicate cluster identities
  deduplicated), with the per-institution-B union reported separately and its
  measured total volume printed beside it. The per-institution mean is a
  **statistic, not a detector**, so it is never the subject of a paired
  comparison; the union is.

  *Awaiting a decision.* The instruction's **five seeds and both lookbacks**
  are a change to the frozen Phase 4 scope and are **not applied**: 96 cells
  against 320, ~7-12 CPU hours against ~20-34, and ~25-35 hours against
  ~90-110 for the rest of Phase 4. Recommendation: keep three seeds and
  L = 48; if one widens, widen seeds, not lookbacks. Whatever is chosen binds
  4.2 and 4.3, since two conditions are only pairable over identical cells.
  **(Resolved the same day — see the entry above: the frozen scope was kept
  and the wider instruction withdrawn.)**

- **2026-11-14 (stage 3.4.4 + 3.4.5 — PHASE 3 COMPLETE, tag `v0.3-phase3`)** —
  **the full run is in, the GNN does not beat the baseline, and the reason is
  located.**

  *The run.* Three Kaggle sessions as planned — two GPU (ten models each) and
  one CPU session in commit mode that retrained the 20 boosters, evaluated all
  40 models and ran `compare-models`. All exit 0, **no tau at a grid edge**.
  The `models/` trees were not kept; the reports are committed under
  `docs/reference/`.

  *The regression check passed exactly*, which was the point of retraining
  rather than the comparison it was run for. All four XGBoost configurations
  reproduce the recorded stage 3.3 numbers **to three decimal places**,
  including the per-seed min and max and the five-fold seed-noise difference
  between the variants: L = 48 full at **0.679 (five-seed mean; per-seed
  range 0.661-0.696), 0.760 of the
  ceiling**.

  *The result.* At the F1 operating point the GNN's L = 24 recall (0.661) sits
  inside seed noise of XGBoost's (0.654) but costs **20.3 false alarms a day
  against 3.8**; at L = 48 it is behind on both (0.636 at 34.2/day against
  0.679 at 10.5). **At a matched 10 FA/day budget the gap is unambiguous:
  0.525 against 0.654.** The GNN is also 3–5× noisier across seeds. No
  earliness difference is demonstrated in either direction — the direct paired
  comparison is 0.0h with a CI containing zero in every seed — so what differs
  is coverage.

  *The diagnosis, and it is the useful part.* **The shortfall is at cluster
  extraction, not at edge ranking.** Edge-level AP on test at L = 24 is
  **0.394 (XGBoost) against 0.392 (GNN)**, and on the four
  validation-detection windows the GNN early-stops on the **GNN ranks
  better**, 0.435 against 0.425 — while its recall at 10 FA/day is 0.525
  against 0.654. The mechanism is in the false-alarm cluster shape: at the F1
  point (test, L = 24, seed 0) XGBoost produces **16** false-alarm clusters,
  **all exactly 3 accounts**, and the GNN produces **158**, mean **3.20**
  accounts, up to **6**. Message passing correlates adjacent edges' scores, so
  the GNN's high scores arrive in connected neighbourhoods and form spurious
  components; XGBoost scores transactions independently, so its high scores
  are scattered and rarely form a connected triple. **The property that should
  help a graph model works against it under connected-component extraction.**
  At L = 48 the GNN is additionally behind on ranking (0.350 against 0.387),
  recorded separately because it is a different deficit.

  *Also recorded:* the **no-format GNN cannot operate at 10 alarms a day** —
  zero clusters in all five seeds at L = 24, and two of five at L = 48 — so
  its 0.032 mean recall is a detector switched off by its own threshold rather
  than a weak one. The XGBoost ablation reaches 0.511 there.

  *This is a finding, not a defect.* The GNN is **not** tuned and the
  extraction rule is **not** changed: both were frozen before any full-data
  training, and changing either now would make the comparison a record of
  which model got more attention. The follow-up it suggests — an extraction
  rule less sensitive to score correlation, or per-neighbourhood score
  calibration — is written into §[Future phases](#future-phases) as further
  work, and the limitation that the verdict is "under this extraction rule"
  is stated under Known limitations.

  *Phase 3 is marked COMPLETE* and tagged **`v0.3-phase3`**. Stage 3.5's
  results files and the frontend Results page stay deferred to Phase 5, which
  is what populates `artifacts/results/`.

- **2026-11-14 (stage 4.0)** — **Phase 4 begins: the institution-split data
  layer is built, tested and measured. Nothing federated is implemented yet.**

  *Scope frozen first.* Phase 4 is cut to fit a two-week finish: **XGBoost
  only** (no federated GNN — on full data it matched XGBoost's recall at ten
  times the alert volume), **the full feature set only** (the format ablation
  stands as a centralized result), **seeds 0-2** rather than 0-4, **one
  lookback, L = 48** by the frozen Phase 3 protocol on validation, and
  **K = 8 unchanged**, since halving K would raise the visibility floor from
  ~25% to ~50% and flatten the sweep. Five Decision-log entries record each
  cut with its reason, and the narrowing is listed under Known limitations —
  three seeds mean wider confidence intervals, and that is reported rather
  than hidden.

  *Stage 4.0.* `federation/views.py` turns a `(seed, target)` assignment into
  per-institution **views**. Two choices matter. The frozen "sees" rule —
  sender **or** receiver — is implemented **once**, and a test requires it to
  agree row for row with Phase 2's own `visibility.visible_transactions`, so
  the project cannot acquire a second notion of visibility. And a view is
  returned as a `windows.Window`, so `features.build_window_features` runs on
  it **unchanged** and computes an institution's node features from its own
  view alone — no second featuriser, and the Phase 3 leakage properties carry
  over. A view is a pure row subset, so institution identity never reaches
  the model inputs.

  *Tests:* `tests/test_federation_views.py`, 31 tests, backend **362 passed,
  25 skipped**. The three defining properties were each **proven able to fail
  by mutating the real source**: sender-only visibility breaks 4 tests,
  looping `range(k - 1)` breaks 2, and a `mean` in place of the `max` over
  institutions breaks 13. The visibility check is a real cross-check — the
  pipeline computes achieved visibility from each campaign's pattern edge
  list, the test counts rows of the tagged transaction table landing in each
  view — and it agrees exactly: **0 mismatches across all 370 campaigns in all
  26 runs**.

  *Measured on the 1% sample (a development check, not a result).* Pooled over
  the 9 rule-3 training windows at L = 48, **no institution is starved of
  positives at any target**; the thinnest cell is institution 2 at seed 1,
  target 1.0, with **274 positives in 19,803 rows**. The finding worth
  carrying into 4.1: **target 1.0 is the most imbalanced condition, not the
  easiest** — the positive spread across institutions is **3.1× at target 1.0
  against 1.6× at target 0.25**, because at target 1.0 a campaign's accounts
  all go to one institution and its laundering edges stop crossing
  boundaries, so fewer institutions see each positive. The isolated
  condition's weakest institution is therefore weakest at the **100 bin**, and
  that is a candidate explanation for any flattening at the top of the
  dose-response curve.

  *Added:* `federation/__init__.py`, `federation/views.py`,
  `tests/test_federation_views.py`, `scripts/run_institution_split.py`, and a
  new README section, §[Phase 4 definitions](#phase-4-definitions-the-federated-conditions).
  Two stale Known-limitations entries removed on the evidence of this work:
  the 1% sample **is** present locally, and the evaluation module **has** been
  run on full data.

  *Next:* stage **4.1**, the design proposal — what "FedAvg" and "embedding
  exchange" mean for a tree model. No code until it is approved.

- **2026-11-14 (demo readiness)** — **the frontend was audited in a real
  browser for the first time; the campaign graph works, and the "a CYCLE reads
  as a ring" claim does not.**

  *The audit.* Artifacts re-verified against the reference digests (370
  campaigns, 258 eval_ok, 152 reassignable, 3,209 campaign transactions, five
  seeds × 14,384 rows, **all five SHA-256 digests byte-identical** to
  §[Verified numbers](#verified-numbers), nothing nested). Every `/api`
  endpoint exercised over HTTP across 45 calls: no unexpected status, every
  non-200 an expected 404 or 422, and the slowest response **50 ms**. Every
  TypeScript response type in `src/api/types.ts` diffed field-by-field against
  the **live** responses rather than the schema — 17 interfaces, no drift.
  `npm run build`, `tsc -b`, `oxlint` and the 48 frontend tests are all clean
  (and oxlint was confirmed able to fail, by injecting a constant condition).

  *The browser.* Headless Chrome over the DevTools protocol — no new
  dependency — rendered all six pages and eight hand-picked campaign graphs
  with **no exceptions**, and all 370 campaigns were built headlessly through
  the component's own element construction and layout choice without a single
  throw, non-finite position or collapsed layout. Self-transfers (11 rows in
  11 campaigns, all GATHER-SCATTER) draw as loop arcs; the 68 campaigns with
  reciprocal pairs separate under `curve-style: bezier`; the heaviest campaign
  reaches first render in 198 ms. Error states were exercised too: a dead
  backend puts an honest message on every page in ~150 ms. Details in
  §[Testing](#testing).

  *What it found.* **A CYCLE does not read as a ring** — `circle` layout orders
  nodes alphabetically by account id rather than by cycle traversal, so most
  edges cross the interior as chords (campaign 192 joins 5 of 8 circle-adjacent
  pairs, 219 5 of 7, 181 4 of 10, 37 3 of 7, 62 2 of 6). The **FAN-OUT star
  claim holds** and so does determinism. **Decided 2026-11-14: recorded, not
  fixed** — this is a presentation flaw, not a correctness one, and it is
  handled by not claiming the ring. Also found: `/campaigns/<non-numeric>`
  leaves the main panel empty with no message. Both are in
  §[Known limitations](#known-limitations-and-open-questions); the remaining
  findings were cosmetic and are deferred.

  *Added:* `docs/demo_checklist.html` — a standalone, dependency-free run sheet
  with the startup commands, the campaigns to show (211, 241, 219) and the
  expected value at every step. **No code changed.**

- **2026-11-13 (3.4.4 plan revised)** — **the stage 3.3 boosters are gone,
  so the full run needs three sessions and session B retrains them.**

  The stage 3.3 run was an *interactive* Kaggle session, so its
  `/kaggle/working` was discarded when the session ended: the 20 boosters do
  not exist any more. Session B of the 3.4.4 plan therefore runs `train`
  (1.44h measured) before `evaluate` (1.59h), because `evaluate` reads the
  models `train` writes in the same session, and the whole session runs in
  **commit mode** rather than interactively. Nothing is lost that cannot be
  recreated — the boosters are a deterministic function of the seeds, the
  code and the data — and the retrain doubles as a **regression check**: the
  re-evaluated numbers must reproduce test recall 0.679 and 0.760 of the
  ceiling for the L = 48 full model, with no tau at a grid edge.

  *Session B, in order:* locate both GPU sessions' `models/gnn` trees under
  `/kaggle/input` with `find`, copy them into one directory and **assert**
  20 models and both specs are there — a one-minute check that fails before
  hours are spent, rather than `evaluate-gnn` exiting 2 after the XGBoost
  work; then `train`, `evaluate`, `evaluate-gnn`, `compare-models`. XGBoost
  first because its cost is known to within a percent, which leaves the
  whole remaining margin for the one uncertain step. **~4.8–7.1 hours** of a
  12-hour session. The copy cell was run against a fake `/kaggle/input` tree
  in all three states — both sessions attached, one attached, none — and
  stops with a named assertion in the last two.

  *The GPU estimates are now anchored on measurement* rather than on the
  live log's epoch time. `train_gnn.md` from the quick check gives **463.4s
  for one model of 56 epochs** — ~95s to featurise and cache the 17 window
  graphs on the host, then ~7s an epoch — plus a 54.4s feature-spec fit per
  lookback at a 10.6 GB host peak, and `deterministic: true`. So ten models
  is **~1.4h at L = 24** and **~1.9h at L = 48** (~2.2h and ~3.1h if every
  one runs the 100-epoch cap), each inside a 9-hour session. The tightest
  point of the stage is L = 48's GPU memory: the probe's 10.70 GB for the
  largest window plus the 1.16× training added at L = 24 projects **~12.4 GB
  of a 15.6 GB card**, which is extrapolated, not measured, and fails loudly
  (exit 4 with the window, epoch and peak) rather than silently.

  *Evidence committed:* `docs/reference/train_gnn.{md,csv,json}`.

- **2026-11-10 (3.4.3 + the evaluation gaps)** — **the quick check ran; the
  GNN is behind; four gaps in the evaluation closed and the full-run plan
  written.**

  *The quick check* (Kaggle, `8d8929c`, both sessions exit 0; evidence in
  `docs/reference/evaluate_gnn.*`). One model, L = 24, full variant, seed 0.
  Training behaved as designed: first epoch's loss ~0.69 (`ln 2`, so the
  loss scale is right), `max |logit|` 1.2 → 14 against the 10⁴–10⁵ the
  unnormalised probe implied, peak GPU memory **7.43 GB flat across epochs**
  against the probe's 6.39 GB for the largest window alone — 16% above it,
  in the expected direction, and flat, so nothing leaks — ~7s an epoch, best
  epoch 45, stopped at 55 with patience 10. Validation AP is 0.419 on the
  full data against 0.94 on the 1% sample, which is the positive rate
  (0.102% against ~6%), not a regression: the sample's figure was never
  comparable.

  *The result, provisional on one seed.* Test recall 0.661 (37/56, 0.804 of
  the ceiling) at tau 0.995 — the same recall as XGBoost at the same
  lookback and seed, **at 33.3 false alarms a day against 3.4**. Equal
  recall at ten times the alert volume is not equal. The comparable readings
  favour XGBoost: best validation campaign-F1, which is what tau selection
  maximises, 0.418 against 0.543; validation recall at ~4 alerts a day 0.231
  against 0.423. So the GNN is behind by roughly a factor of two in recall
  at a comparable alert volume on this configuration. **It is not being
  tuned to close that gap** — equal tuning effort is what makes the
  comparison a comparison of models, and only a demonstrated bug, a named
  defect with evidence, justifies a change.

  *Gap 1, the alert budgets.* `evaluate-gnn` was missing them, and they are
  required by the frozen design. Added: 10, 50 and 100 a day, tau per budget
  chosen on **validation** from the same curve the F1 tau comes from. This
  is the fair head-to-head, exactly because the F1-chosen points sit an
  order of magnitude apart in alert volume.

  *Gap 2, no direct comparison was possible at all.* Rule 3 requires A and B
  be compared to each other, which needs both models' per-campaign detection
  times at a matched seed, lookback and operating point — and **stage 3.3
  saved none of them**: summaries, tau curves, budget rows and its own
  comparisons against the oracle, but not one row per campaign. So every
  evaluation now writes `*_outcomes.csv`, and a new **`compare-models`**
  subcommand reads two such files and nothing else — no model, no features,
  no transactions — pairing on split, lookback, seed, operating point and
  ablation arm, reporting earliness over the campaigns both detect with a
  bootstrap CI and coverage each way by campaign id, and **refusing** to run
  if two detectors collapse into one key. Stage 3.3's records are
  regenerated by re-running `evaluate`: CPU only, 1.59h measured, no
  retraining. Reading files rather than live models is also what lets the
  Phase 4+ federated conditions be compared across sessions.

  *Gap 3, two diagnostics that select nothing.* Edge-level average precision
  over the raw scores, for both models on the **same** four
  validation-detection-split windows the GNN early-stops on and on each
  horizon — if the campaign-level gap is there too it is a ranking gap, and
  if it is not it lives in what survives clustering. And the size
  distribution of false-alarm clusters at each operating point, because a
  hundred three-account components is not the same alert load as a hundred
  forty-account ones. The GNN's early stopping and the diagnostic call one
  function, so the two numbers cannot drift.

  *Gap 4.* The quick-check numbers are recorded above as provisional.

  *Code.* New `evaluation/edge_metrics.py` and `evaluation/compare.py`, both
  model-agnostic; per-campaign records and cluster-size distributions in
  `evaluate.py`; the budget loop and both diagnostics in `evaluate` and
  `evaluate-gnn`; `windows.full_lookback_detection_times` so the GNN's
  early-stopping window set has one definition; the `compare-models`
  subcommand; runbook §5k for the full run.

  *Verified end to end on the real 1% sample* — development numbers only:
  both models trained and evaluated at L = 24 seed 0, then `compare-models`
  pairing all four operating points on both splits. The GNN's
  `val_detection` edge AP there is 0.9406, **the same number training
  reported as its best epoch's validation AP**, which is the check that the
  diagnostic computes the quantity early stopping used.

  *Tests:* backend 331 passed, 25 skipped (`test_compare_models.py`, 22 new).
  The three leading guards — the boolean round trip, in-process-versus-file
  identity, and the refusal to mix two detectors under one key — were each
  confirmed to fail with the guard removed.

- **2026-11-10 (3.4.2)** — **3.4.1 approved with four additions; the GNN is
  implemented, tested and smoke-run.**

  *Approved as proposed:* the balanced-mean loss, LayerNorm after each
  convolution, sequential training on one GPU, one shared feature spec per
  lookback, window-major CPU evaluation.

  *Addition 1, the root cause.* `log1p` on the heavy-tailed node counts —
  `in_degree`, `out_degree`, `n_counterparties`, `n_currencies` — applied
  **inside the GNN only**, before standardising, with the GNN's own
  statistics fitted on training windows. The shared spec is untouched and
  stage 3.3 stands: a tree splits identically under a monotone transform.
  Measured on the sample's largest windows, maximum |x| falls **109.9 → 40.4**
  (L = 24) and **158.5 → 42.2** (L = 48), and on `out_degree` alone
  156.6 → 15.3. It reduces but does not bound — `n_counterparties` still
  reaches 40, and `n_currencies` barely moves because standardisation
  normalises away any monotone transform of a near-binary column — so
  LayerNorm stays.

  *Addition 2.* Early stopping on validation edge-level average precision,
  every epoch, over the **validation detection split only**. That
  restriction is the leakage trap here: AUPRC reads every label in a window,
  and the validation *evaluation horizon* reaches into the test detection
  split, so stopping on it would select on test-period edges. Campaign-F1 is
  not used for stopping (slow per epoch, and 1/26 steps over 26 campaigns);
  tau is still chosen once at the end by validation campaign-F1 on the model
  grid.

  *Additions 3 and 4.* One frozen hyperparameter configuration, never tuned
  on validation or test — recorded as the condition that makes the
  GNN-versus-XGBoost comparison fair — and every parameter stated
  explicitly: 3 layers, hidden 64, dropout 0.0, Adam 1e-3, **weight decay
  0.0**, max 100 epochs, patience 10, per-epoch window order shuffled from
  `seed * 1000 + epoch`.

  *Implemented:* `models/gnn.py`, `tests/test_gnn.py` (25 tests, backend 309
  passing), the `train-gnn` and `evaluate-gnn` subcommands, and `torch` /
  `torch_geometric` in requirements unpinned. The scorer matches the XGBoost
  scorer's interface, so the evaluation code is shared rather than
  duplicated. Resumability: each model saved the moment it finishes and
  skipped on restart, `is_trained` requiring all four files so a
  mid-save interruption is retrained rather than loaded broken, the spec
  fitted once per lookback, and partial reports written per configuration.

  *Local CPU smoke run on the real 1% sample — development numbers only.*
  Loss starts near `ln 2` and falls to 0.06, validation AP reaches 0.94,
  early stopping fires at epoch 31 having peaked at 21, and **`max |logit|`
  stays near 10** against the 10⁴–10⁵ the unnormalised probe implied.
  Evaluation gives test recall 0.786 at tau 0.99 (interior), 0.957 of the
  oracle, 0.0h paired against the ceiling.

  *One implementation bug found and fixed while measuring:* the first
  evaluation loop built each window's graph once **per model**, which would
  have featurised every window ten times and defeated the window-major
  design. It now builds once per (window, variant) — the five seeds of a
  variant consume byte-identical graphs — and the numbers are unchanged
  either way, which is the invariance that restructuring had to preserve.
  Featurisation costs ~40 µs/edge against ~9 µs for a forward pass on the
  sample's small windows, so it is indeed the dominant cost.

- **2026-11-10 (3.4.1 proposal)** — **Full-batch training decided; the
  design proposal written, awaiting approval.**

  *Decided:* full-batch at **both** lookbacks, closing the sampling
  decision reopened the same day. The largest L = 48 window peaks at 10.70
  GB of 15.6 against the 12 GB rule, L = 24 at 6.39 GB, and inference runs
  unchunked at 4.75 GB. Full-batch removes three parameters the comparison
  does not need — fanouts, batch size, sampler bias — and the 2026-10-10
  estimate that argued for sampling was twice the measurement.

  *The loss scale is explained, and two of the three candidate causes are
  ruled out by arithmetic.* The reduction is already `mean` (a `sum` would
  have given ~6.7 × 10¹¹, not 3.6 × 10⁵), and the class weight is
  self-normalising: `n_pos × pos_weight = n_neg ≈ N`, measured at 0.9997
  and 0.9996 of N, so it contributes ≈ 1 whatever the window. What is left
  is the logits, of order 10⁴–10⁵. Measured support: after the feature
  spec's standardisation, node features on the sample's largest windows
  still reach **|x| = 110 and 159** — standardising a heavy-tailed degree
  column does not bound it — and three layers of **sum** aggregation over
  high-degree accounts compound from there. Edge features are fine (max
  4.6).

  *Proposed:* a **balanced-mean loss** (½ mean over positives + ½ mean over
  negatives), which keeps the frozen class weight exactly — per-positive to
  per-negative weight is `n_neg / n_pos` — makes window-invariance exact
  rather than approximate, and starts at ln 2 ≈ 0.693 for any window, so a
  wrong first step is obvious. And **layer normalisation** after each
  GINEConv, the proposal's one addition to the frozen design: chosen over
  BatchNorm (its running statistics would be fitted on training windows and
  applied to evaluation windows up to 3× different in size) and over mean
  aggregation (which would discard what makes a GIN a GIN).

  *Also proposed:* `expandable_segments:True` and per-epoch peak logging
  with a loud failure on OOM and **no silent fallback**; pre-fitting each
  spec once and sharing it, since the 14.1 GB host peak is the spec fit
  rather than training — which makes two-GPU parallelism safe but also
  unnecessary, as the whole 20-model matrix is ~2 h on one GPU; evaluation
  in a separate CPU session, **window-major** so each evaluation window is
  featurised once and scored by all ten models at that lookback, keeping
  1.6 GB of scores instead of ~14 GB of features and saving roughly 1.2 of
  the 1.59 hours stage 3.3 spent; early stopping on **validation
  campaign-F1** rather than loss, with the reasons; seeded window shuffling;
  and an honest statement that GPU scatter may not be bit-reproducible,
  mitigated by reporting the five-seed spread and by evaluation running from
  saved weights.

  Nothing is implemented. 3.4.2 starts once the proposal is approved or
  amended.

- **2026-11-10 (3.4.1 evidence)** — **`gpu-probe-windows` ran on one T4,
  and full-batch training fits both lookbacks.**

  The largest L = 48 training window — 1,869,370 edges, 509,993 accounts —
  peaks at **10.70 GB reserved** against the 12 GB rule fixed before the
  run, leaving 4.9 GB on a 15.6 GB card; L = 24 peaks at **6.39 GB**. Steps
  take 0.28s and 0.45s. Inference needs **no chunking**: the largest
  evaluation window scores unchunked in 0.18s at 4.75 GB. Host memory peaks
  at 14.1 GB during the feature-spec fit, against 33.7 GB — the GPU is not
  the binding constraint. Every window matched what `features-smoke`
  recorded.

  **Running real windows mattered.** They came in **~25% heavier** than
  `gpu-check`'s synthetic graphs — 5.73 against 4.6 MB per 1,000 edges — so
  the synthetic projection of 8.6 GB for L = 48 understated the truth of
  10.70. Still inside the budget, but with meaningfully less headroom than
  the projection implied, which is why the projection was never treated as
  the answer.

  **The probe also exposed something that has to be fixed before any
  training.** The losses are **10,615 at L = 24 and 356,394 at L = 48**
  after one step from random initialisation, where a class-weighted BCE on
  these windows should start near 1–2. GINEConv aggregates by **sum**, these
  windows hold very high-degree accounts, and three layers of summing
  64-dimensional messages with no normalisation between them compounds past
  what a linear readout can turn into sensible logits — the largest window
  being 34× worse than the smaller one is the pattern that predicts. The
  frozen design names GINEConv, 2–3 layers and hidden 64 and says nothing
  about normalisation, so **3.4.1 must propose one** and have it approved. A
  model whose activations explode on the busiest windows would still train
  and still report numbers.

- **2026-11-10 (later)** — **Every GPU subcommand now installs PyG
  itself.** `gpu-probe-windows` failed on a fresh Kaggle session with "No
  module named 'torch_geometric'", because only `gpu-check` installed it.

  The install logic is now one function, `ensure_torch_geometric`, which
  every GPU subcommand calls and any later one should too. The first GPU
  command of a session pays about 30 seconds for it; the rest find it
  already present. Only `gpu-check` asks for the optional extensions, since
  they are not required and a command that needs to train should not spend
  session minutes installing wheels it can run without.

  The alternative — documenting that `gpu-check` must run first — is a rule
  that gets forgotten, as it just was.

  Verified by uninstalling `torch_geometric` locally and running the probe:
  it installed it in 29s, re-imported it and completed all four windows.
  `gpu-check`'s own report is unchanged apart from a new `installed_now`
  field.

- **2026-11-10** — **3.4.0 measured, and the sampling decision reopened.**

  `gpu-check` passed on Kaggle at commit `2755139`, exit 0: Python 3.13.16,
  torch 2.11.0+cu130, PyG 2.8.1, **all four optional extensions installed**,
  **2 × Tesla T4 (15.6 GB each)**, **33.7 GB system RAM**. GINEConv 3×64
  forward+backward took 0.07–0.16s at every size, using 251 MB at 50k edges,
  936 MB at 200k and 2,302 MB at 500k.

  **That is ~4.6 MB per 1,000 edges, about half the estimate the sampling
  decision rested on.** Projected onto the real windows: ~5.1 GB for the
  largest L = 24 training window (1.11M edges) and ~8.6 GB for the largest
  L = 48 one (1.87M), against the shape-based ~16.6 GB of 2026-10-10. So
  full-batch may fit both lookbacks, and the 2026-10-10 regime decision is
  **reopened** — its *one regime for both lookbacks* half stands regardless,
  but which regime is now an open question.

  It is still only a projection, so nothing is decided on it: a random
  graph's account-degree distribution is not a real window's, and linearity
  holds until it does not. `gpu-probe-windows` runs **the real thing** — the
  largest rule-3 training window at each lookback and the largest evaluation
  window, with real features from a spec fitted on every training window as
  training fits it, through GINE 3×64 + the edge readout MLP + the
  class-weighted loss + an Adam step on **one** T4. It reports peak memory
  allocated *and* reserved (reserved is what runs out), MB per 1,000 edges,
  step time and build+featurise time, finds the largest windows by a full
  scan rather than remembering them, and checks them against what
  `features-smoke` recorded so a mismatch shows. **The decision rule is
  fixed in advance:** full-batch only if the largest L = 48 window peaks
  below 12 GB reserved, leaving headroom on a 15.6 GB card.

  *Correction:* the claim that stage 3.3's 15.9 GB peak was "conclusively
  too large for a GPU notebook" was **wrong** — it put a host-memory figure
  against the GPU's device memory. A GPU notebook has 33.7 GB of system RAM,
  so the matrix would fit there. Stage 3.3 stays on CPU for the reason that
  always applied: pandas and scipy dominate it, and 3.4 needs the quota.
  Corrected in all four places it appeared.

  *Verified locally before the GPU run:* `--allow-cpu` exercises the whole
  probe path off a GPU — it measures nothing, and says so — which caught a
  real bug, `torch.cuda.reset_peak_memory_stats()` being called
  unconditionally and raising on a CPU-only build. Every `torch.cuda` call
  is now guarded. On the 1% sample all four probes complete: real class
  weights (119.2 and 70.1), 54 edge dims, finite losses, and one score per
  real transaction rather than per directed edge.

- **2026-11-09 (stage 3.4.0)** — **The GPU environment check**, the first
  piece of stage 3.4. No model, no data, no training.

  `kaggle_runner.py gpu-check` reports the accelerator (name, memory, compute
  capability, count), the host (Python, CPUs, total and available RAM) and
  the torch / CUDA / cuDNN / PyG versions; installs `torch_geometric` and
  attempts `pyg-lib`, `torch-scatter`, `torch-sparse` and `torch-cluster`
  from the wheel index matching the image, reporting each as installed or
  failed **without aborting** since none is required; then runs a GINEConv
  forward and backward **at the real feature widths** — 3 layers, hidden 64,
  54 edge features plus the direction flag, 6 node features, every edge also
  inserted reversed — at 50k, 200k and 500k edges, reporting seconds and
  peak GPU memory. An OOM is caught and reported as a result. Writes
  `gpu_check.{md,json}` and exits 2 without a usable GPU.

  Using the project's real widths rather than round numbers means the check
  exercises the shape 3.4 will actually run, and the probe sizes are what
  3.4.1 will size fanouts and chunking against — measurements rather than
  guesses.

  Verified locally on CPU end to end (torch 2.7.1, PyG 2.8.1): the stack
  builds, forward and backward run at 20k and 50k edges, the report is
  written, and it exits 2 for want of a GPU, which is the designed
  behaviour.

  *Carried forward, at the user's correction:* stage 3.3's 15.9 GB peak is
  **XGBoost's pooled training matrix** and says nothing about the GNN, which
  processes one window at a time under neighbour sampling. The GNN's memory
  is measured in 3.4.0 and 3.4.3, not inherited. torch and torch_geometric
  stay out of `requirements.txt` until 3.4.2, when the model exists.

  Stage 3.4 now has its own README section with the frozen design and the
  six sub-stages, and `run_on_kaggle.md` has §5h — the only section in that
  document that needs **Accelerator: GPU**.

- **2026-11-09** — **Stage 3.3 is complete**, and the oracle ceiling turns
  out not to be a ceiling.

  The full run went through on Kaggle CPU at commit `de48b35`: 20 boosters,
  **exit 0, no tau at a grid edge**. Evidence committed under
  `docs/reference/`.

  *Results (test, `all`, mean over five seeds).* The full model reaches
  **0.654 at L = 24** and **0.679 at L = 48** — 0.796 and 0.760 of the
  oracle. The no-format variant reaches 0.479 and 0.532. **Selected by the
  frozen protocol: the full model at L = 48**, on validation recall 0.531
  against 0.385.

  *The selection is honest but thin.* That validation margin, about 3.8 of
  26 campaigns, came to roughly **1.4 of 56** on test — 1–3 campaigns
  gained and 0–1 lost per seed, at 0.0h earliness on the campaigns both
  detect — and it costs **3× the false alarms**, 10.5 a day against 3.8. So
  both lookbacks go into 3.4 rather than L = 48 being treated as settled.

  *The format ablation is settled.* The direct paired earliness CI includes
  zero in **all ten** test cells, so the withdrawn 15-hour claim is retired
  for good. What format buys is **coverage**: 6–14 test campaigns per seed
  against 0–1 the other way. It also buys stability — no-format's seed sd
  is **0.052** against **0.009**, five times noisier. Since the
  format-laundering link is a generator artefact, the no-format column is
  the one expected to transfer.

  **The oracle ceiling is not strict, and the README said it was.** At
  L = 48 on stress the full model detects **campaign 295 in all five
  seeds** and the oracle does not. The oracle's own diagnosis explains it:
  295 is the single `purity_failure` in the entire full-data run — its own
  laundering edges connect 5 accounts, well past the 3 required, but
  keeping *every* laundering edge merges it with 9 other campaigns into a
  13-account cluster at purity **0.4615**, just under 0.5. A model at
  tau ≈ 0.99 keeps a sparser edge set, drops part of that bridge, and
  matches. The oracle is therefore the best achievable *from the laundering
  edges*, not the best achievable, and every "no detector can beat these"
  claim is corrected in the README, in `scorers.py`, in
  `recall_relative_to_ceiling` and in the runner's printed and written
  reports. The ratio **can exceed 1 and is never clamped**;
  `tests/test_evaluation.py` pins the case and fails if it is. Worth
  noting what the evidence does *not* show: a model firing on background
  edges to bridge a disconnected campaign is possible in principle but did
  not happen here — a cluster only loses purity by gaining accounts, so
  295 was won back by keeping fewer edges, not more.

  *Cost, measured against the estimate:* train 1.45 h (estimated ~1.5 h),
  evaluate 1.59 h (~2 h), about **3 hours** end to end. Peak memory at
  L = 24 was 9.9 GB, exactly as estimated; at L = 48 it was **15.9 GB**
  against an estimate of 12–13, because scaling by row count under-counts
  the `np.vstack` transient where the pooled and per-window matrices
  coexist. Still comfortable in a 30 GB CPU notebook, and conclusively too
  large for a GPU notebook's 13–16 GB. *(Corrected 2026-11-10: wrong —
  that is the GPU's device memory, not the notebook's 33.7 GB of system
  RAM.)*

  *One reported detail did not hold up.* The run notes said the no-format
  variant also beat the oracle once on test at L = 48 (seeds 3, 4). It does
  not: its `all` and `oracle_reachable` detections are equal in every seed
  there (28/28, 29/29, 32/32, 29/29, 31/31). What those two seeds show is
  no-format detecting one campaign the **full model** misses — 225 and 207
  — which is in the `format_ablation` rows, not `model_vs_oracle`. The
  ceiling is beaten in exactly one place: `xgboost_centralized`, L = 48,
  stress, campaign 295.

  *Tests:* backend 284 passed, 25 skipped.

- **2026-10-19** — **Quick check 2 recorded, and the earliness framing
  corrected.**

  At commit `6a6d1be` the extended grid did its job: the run **exited 0**
  with both taus interior. The full model chose **0.99** (validation F1
  0.543, falling to 0.490 at 0.995) and the no-format variant **0.995**
  (F1 0.343, falling to 0.205 at 0.999) — maxima rather than boundaries, so
  the near-1 tail reaches past where the decision happens and the grid
  question is settled.

  *Provisional, one seed, L = 24 only:* the full model reaches test recall
  **0.661 (0.804 of the ceiling)** at 3.4 false alarms a day; the no-format
  variant **0.464 (0.565 of the ceiling)** at 1.7. The ablated model's
  recall moved from quick check 1's 0.500 because its tau moved from 0.99
  to 0.995; the full model's tau did not move, so its row is unchanged.

  **The earliness claim is withdrawn.** The previous entry said dropping
  payment format cost 15 hours of earliness. That came from comparing each
  variant against the **oracle** separately — 0.0h for the full model,
  −15h for the ablated one — and treating the gap between those two numbers
  as the ablation's effect. They are taken over different shared sets of
  campaigns, so their difference is not a quantity. The criterion is the
  **direct** paired ablation, no-format against the full model, and it is
  **−3.0h with a 95% CI of [−12, 0]**: the interval includes zero, so no
  earliness difference is demonstrated. What the ablation clearly costs is
  **coverage** — 37 test campaigns against 26, eleven fewer. The five-seed
  run over both lookbacks decides it.

  *Rule 3 of the paired method, now frozen:* compare two configurations
  **directly against each other**; never infer an A-versus-B difference
  from `A vs C` and `B vs C`. Pairing fixes the denominator for one
  comparison; it does not make two comparisons subtractable. This is the
  same error as subtracting two medians (2026-10-17) one level up — the
  second time the project has produced a claim by putting two numbers on
  different scales side by side — so it is written into the method with a
  test that fails on the shortcut: two reference comparisons implying a
  25-hour difference where the direct one is a tie.

  *Tests:* backend 283 passed, 25 skipped.

- **2026-10-18 (later)** — **The model tau grid gets a near-1 tail, and the
  first full-data numbers are in — provisionally.**

  The quick check (L = 24, seed 0, both variants) ran cleanly and
  `evaluate` **exited 3**, as designed: the sweep chose **tau = 0.99, the
  top of the grid**. The reason is visible in the curve — F1 rises from
  **0.128 at 0.95 to 0.543 at 0.99** — and in the weights: at 495–3,461 per
  window, a class-weighted model's scores pile up against 1, and a linear
  grid cannot resolve the region where the decision happens. The grid is
  therefore extended to `…, 0.99, 0.995, 0.999, 0.9995, 0.9999`, halving
  the remaining distance to 1 at each step so the resolution sits in
  `1 − tau`. Same grid for every model and condition. The edge check
  stands: a chosen tau of 0.9999 exits 3 again, and at that point the thing
  to examine would be the class weighting, not the grid.

  *Provisional results, recorded as such:* the full model reaches test
  recall **0.661 (0.804 of the ceiling)** at 3.4 false alarms a day and is
  exactly as early as the oracle on the campaigns both detect; the
  no-format variant reaches **0.500 (0.609 of the ceiling)** and is 15
  hours later than the oracle, 95% CI [−27, −6]. *(Corrected 2026-10-19:
  this entry went on to call that the first non-zero paired earliness
  result and to read it as the ablation's effect. It is neither. The
  ablation's effect is the **direct** comparison between the two variants,
  which is −3.0h with CI [−12, 0] — nothing demonstrated. Comparing each
  variant against the oracle separately and subtracting is invalid, because
  the two comparisons are over different shared sets; see rule 3 of the
  paired method and the 2026-10-19 entry.)* One seed and an edge tau, so
  neither reading is a result.

  *Runtime and memory, now measured rather than estimated:* **215s per
  booster** at L = 24 (the earlier guess of ~90s was scaled from the sample
  and wrong) and **~3.5 min per model** to evaluate, with the training
  matrix peaking at **9.9 GB** against the ~7 GB first written here —
  `np.vstack` holds the per-window matrices and the pooled copy at once.
  Scaling the parts that grow (1.36× the rows, 1.97× the evaluation edges)
  puts L = 48 at ~290s per booster and ~12–13 GB. The full 20-booster run
  is **~3.5–4 hours**: training ~1.5 h, evaluation ~2 h. Inside a CPU
  notebook's 30 GB and 12 hours; the L = 48 memory would *not* be
  comfortable on a GPU notebook's 13–16 GB, which is one more reason this
  stage is CPU. *(Corrected 2026-11-10: that comparison was wrong — a GPU
  notebook has 33.7 GB of system RAM, measured. The CPU case rests on the
  bottleneck being pandas and scipy, and on 3.4 needing the quota.)*

  Also fixed `run_on_kaggle.md` §6, which still said `train` and `evaluate`
  were not implemented.

- **2026-10-18** — **Three decisions taken on stage 3.3 before the
  full-data run, and the sample numbers demoted to development checks.**

  *A separate tau grid for model scorers, frozen:* `0.05, 0.1, 0.2, 0.3,
  0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99`, used by every model — XGBoost
  now, the GNN and the federated conditions later — while the oracle and
  random scorers keep `DEFAULT_TAU_GRID`. One grid for every model means a
  comparison between models or conditions is never a comparison of how far
  each was allowed to search. `select_tau` now records **the seconds each
  tau cost**, because clustering scales with the edges kept and the low
  thresholds are the expensive ones; the score cache is warmed before the
  sweep so those seconds are clustering alone. If a chosen tau still lands
  on an edge of the grid, `evaluate` writes every report and **exits 3**
  rather than extending the grid silently.

  *A payment-format ablation, frozen:* `xgboost_centralized_no_format`
  drops every `fmt_*` column (including `fmt___other__`) and is identical in
  all else, built as a column slice of the same matrix so the two variants
  see byte-identical windows, labels and weights. Reported alongside the
  full model, and **every later model is reported with and without payment
  format**. The IBM generator links laundering strongly to format, which is
  an allowed input but a shortcut-prone one: a result resting on it would
  say more about the generator than about campaign discovery.

  *Five seeds:* every configuration is trained at seeds 0–4 and reported
  per seed and as mean [min, max], so a difference is read against seed
  noise. With both variants and both lookbacks that is 20 boosters.

  *Sample numbers relabelled.* Everything measured on the 1% sample is now
  presented as a **development check, not a result**, in the stage 3.3
  section, the limitations and the earlier changelog entry: the thinned
  background makes separation artificially easy and false alarms
  artificially scarce, so none of it is a bar for stage 3.4.

  *Runtime, for the record:* the full run is **CPU, about 3.5–4.5 hours**.
  A GPU would shorten only the ~35 minutes of training — featurisation
  (pandas) and clustering (scipy) dominate and neither uses one — and stage
  3.4 needs the GPU quota. Estimated from rates measured on this dataset:
  0.7s per 100k edges to featurise and ~14s per million edges clustered,
  against the pooled edge counts (6.71M training rows at L = 24, 9.11M at
  L = 48). §5g of `run_on_kaggle.md` has the breakdown.

  *Tests:* backend 281 passed, 25 skipped. The decisive new one is that
  **caching the scorer cannot change the tau curve** — cached and uncached
  curves compared row by row, with the cached run doing one scoring call
  per window instead of one per (window, tau) — plus that the ablation drops
  every format column including `fmt___other__` and nothing else, and
  changes only the columns.

- **2026-10-17 (stage 3.3)** — **The XGBoost baseline is implemented and
  validated on the real 1% sample.** Ready for the full-data Kaggle run;
  nothing here is a full-data result.

  `models/xgb_baseline.py` trains one booster per lookback over every
  rule-3-valid training detection time pooled into one matrix, with the
  class weight `n_negative / n_positive` applied per window as a per-row
  weight. Hyperparameters are frozen and identical for both lookbacks. The
  model emits probabilities and chooses no threshold: tau comes from
  `evaluation.select_tau` on validation only, and `TrainedBaseline.scorer()`
  plugs into the same `evaluate_split` that scored the oracle, so there is
  no model-specific evaluation path to keep honest.

  *As a development check on the 1% sample* — not a result, and not a bar
  for anything: test recall 0.768 at L = 24 and 0.821 at L = 48, which is
  0.935 and 0.920 of the oracle's on the same split. Paired against the
  oracle it is **0.0h, CI [0.0, 0.0]** on every split and both lookbacks,
  and it never finds a campaign the oracle misses, so what differs is
  coverage rather than lateness; whether that holds on the full data is
  open. Gain is dominated by payment format (`fmt_ACH` 46%, formats
  together ~87%) — an allowed feature, but a shortcut-prone one, which is
  what the 2026-10-18 ablation decision answers. *(Corrected 2026-10-17:
  this entry originally called these numbers a high bar for 3.4. The 1%
  background makes separation artificially easy, so they are a check that
  the code runs, nothing more.)*

  *Reported, not changed:* on the sample the chosen tau landed on
  `DEFAULT_TAU_GRID`'s floor of 0.5, and a wider sweep put the validation
  optimum at 0.3 (F1 0.821 vs 0.803). The grid was designed for scorers
  whose scores are 0 or 1. It is an implementation default rather than a
  frozen definition, so it is left alone; `evaluate` now warns when the
  chosen tau sits at an edge, `--tau-grid` can widen it, and the options are
  written up for a decision **before** the full-data run.

  *New:* `kaggle_runner.py train` and `evaluate` (no longer stubs),
  `scripts/run_xgb_baseline.py` for local development, `xgboost>=2.1` in
  requirements.txt, and `tests/test_xgb_baseline.py` (13 tests, backend 269
  passed / 25 skipped), with the rule-3 filter and the score alignment each
  proven able to fail.

- **2026-10-17 (later)** — **Full-data results recorded, and three
  refinements before stage 3.3.** Kaggle run at commit `eacb6d3`; the
  evidence files are committed under `docs/reference/`, and the real 1%
  sample is in `backend/data/sample/` (gitignored, as always).

  *The earliness question is answered.* The paired comparison ran on the
  full data: **0.0h difference with a 95% CI of [0.0, 0.0] on every split**,
  for absolute, normalized and `frac_observed` lead time alike. L = 48 costs
  no earliness and detects 4 test campaigns L = 24 misses (187, 194, 238,
  245) while missing none. The withdrawn claim was not merely unsupported;
  it was wrong, and the paired method is what showed that.

  *Also measured:* 24 of 24 pinned regression numbers pass again, and the
  five visibility digests are byte-identical in a **third** independent
  session. Oracle misses: 36 sparsity + 2 `late_only` + 0 `purity_failure`
  at L = 24, and 30 + 1 + 1 at L = 48. **Decision: the matching rule stays
  frozen** — one purity failure in 70 misses means the 50% condition is not
  what the ceiling is made of.

  *`temporal_sparsity` is now two reasons*, `structurally_disconnected` and
  `slow`, with precedence `purity_failure` → `late_only` →
  `structurally_disconnected` → `slow`. The first pools **every** own edge
  before the deadline, with no window at all, and still cannot connect 3
  accounts, so no lookback can ever detect it; the second can, and a longer
  lookback may reach it. They were separated because they imply opposite
  actions. On the sample's test split the 8 pooled sparsity misses at L = 24
  split 5 / 3, all 10 disconnected cases across both lookbacks are BIPARTITE
  and fragmentable, the count does not move with L, and the 4 campaigns
  L = 48 rescues are exactly the 3 `slow` ones plus 1 `late_only` — the
  mechanism behind its recall, now named rather than inferred.

  *A fourth test subset, `oracle_reachable`*, and
  `recall_relative_to_ceiling`, reported for every scorer and model
  alongside `all` / `fully_observed` / `no_shared_accounts`. `summarize`
  **raises** if asked for the subset without the oracle's detected ids,
  rather than dividing by the wrong denominator. Phase 5 will report the
  visibility analysis on both `all` and `oracle_reachable`, because the
  structurally undetectable campaigns sit in the fragmentable group and
  would add the same dead weight to all four conditions, compressing the
  effect the experiment exists to measure.

  *The false-alarm summary is corrected.* It read "best overlap 0.667
  (below the 0.5 the rule requires)", which contradicts itself. Purity and
  coverage are now checked against their own thresholds and the binding one
  named: on the sample, 21 of 22 clusters fail **coverage**, median purity
  0.667 against 0.50 and median coverage 2 accounts against 3. The oracle's
  false alarms are mostly fragments of real campaigns too small to claim,
  which the three-account floor creates by design.

  *Tests:* backend 256 passed, 25 skipped (`test_oracle_diagnose.py` 14,
  `test_evaluation.py` 36). All three refinements were also run end to end
  through `oracle-diagnose` and `evaluate-scorers` on the real sample.

- **2026-10-17** — **Lookback and condition comparisons are now paired, and
  the earliness claim about L = 48 is withdrawn as untested.**

  The README claimed that L = 48 buys recall but loses earliness, 74.7h →
  72.1h. That was not supported by the measurement. The two medians are taken
  over *different sets of campaigns*: L = 48 additionally detects the harder,
  slower campaigns, and those are detected late, so its median falls even if
  no campaign was detected later than it would have been under L = 24. The
  bootstrap CIs also overlap almost entirely. The claim is removed. The
  recall numbers stand; the earliness side now reads **untested**, pending
  the paired comparison on the full data.

  *The paired method is frozen* as the way two configurations are ever
  compared, lookbacks now and the four conditions in Phase 4–5. Earliness is
  the per-campaign lead-time difference over the campaigns **both** detect,
  as a median with a seeded bootstrap CI and the per-side earlier/tied
  counts, sign convention `b − a` so positive means `b` was earlier; the same
  pairing is applied to `normalized_lead_time` and `frac_observed`. Coverage
  is reported **separately**, as how many campaigns each side detects that
  the other misses, named by id. Two medians of `median_lead_time_h` are
  never subtracted.

  *New:* `evaluation.paired_lead_time_comparison` and
  `evaluation.describe_paired_comparison`, the latter refusing to state a
  direction when the CI includes zero. `oracle-diagnose` gained a paired
  section, printed and written to `oracle_diagnose_paired.csv` and into
  `oracle_diagnose.{md,json}`, so it lands with the next Kaggle run. The
  ceiling table now says in words that its medians are each over that row's
  own campaigns and are not comparable across rows.

  *Tests:* `tests/test_paired_comparison.py`, 14 tests, backend now 248
  passing (25 full-data tests skipped locally). The decisive one is built so
  the unpaired medians are *wrong*: B detects everything A detects at exactly
  the same time, plus one campaign only detectable late, which makes B look
  45 hours worse by medians while the paired difference is 0.0h with one
  extra detection. Proven able to fail: making the comparison unpaired
  (`a.detected or b.detected`) fails 4 of the 14. One test runs the real
  oracle through `evaluate_split` at both lookbacks on a built world where a
  campaign's 30-hour gaps put it out of reach of any 24h window, and checks
  it appears as coverage rather than as a lead-time change. The paired
  section was also run end to end through the runner on the local demo data.

- **2026-10-15** — **The evaluation is validated on the full data** (oracle
  far above random on every split), and three follow-ups landed before stage
  3.3 begins.

  *The oracle ceiling is now a measured number, and it is not 1.0.* Recorded
  in its own section: test recall 0.821 at L = 24 and 0.893 at L = 48, with
  median lead times of 74.7h and 72.1h and median `frac_observed` 0.25. Two
  readings worth keeping: 11–18% of evaluable test campaigns are
  **unreachable** under the frozen matching rule whatever the model, so the
  honest denominator for a model's recall is the oracle rather than 1.0; and
  L = 48 raises test recall from 0.821 to 0.893. *(Corrected 2026-10-17: this
  entry originally read that L = 48 buys recall while losing earliness,
  74.7h → 72.1h. That comparison was invalid — see the 2026-10-17 entry.)*

  *`oracle-diagnose`* explains every missed campaign as
  `temporal_sparsity`, `purity_failure`, `late_only` or `unexplained`, with
  the evidence — largest connected fragment reached, transaction gaps against
  the lookback, best cluster purity, and what the campaign merged with —
  summarised by reason, `base_type` and group, and also characterises the
  oracle's false-alarm clusters. Writing the tests surfaced a precedence
  error in my first version: a campaign with transactions an hour apart whose
  deadline falls before the first usable window was being reported as
  *temporal sparsity*, which would send a reader looking for a longer
  lookback when the real cause is censoring. Precedence is now
  purity → late → sparsity, so the most specific explanation wins.

  *Alert-budget metrics*, frozen: recall and median lead time at 10, 50 and
  100 false alarms per day, taking the lowest tau that stays inside each
  budget on validation, plus the recall-vs-alarm-rate curve for plotting.
  Prompted by random reaching 0.27 recall at L = 48 on ~47,000 alarms a day.
  An unreachable budget is reported as unreachable with the cheapest rate the
  grid achieves — verified on the demo data, where random cannot get below
  48.4/day and the 10/day budget correctly declines to pretend otherwise.

  *The tau tie-break is now deterministic*: equal F1 → higher precision →
  fewer false alarms → higher tau, tested to be independent of grid order.
  This reverses the previous "prefer the lower tau", so the oracle now
  selects the top of the grid; one existing test was updated accordingly.

  Backend: 234 passed, 25 skipped.
- **2026-10-11** — Added `docs/PROJECT_OVERVIEW.md`: a readable account of
  the whole project for someone arriving fresh — the problem, the research
  question and its positioning, the data, the frozen design in condensed
  form, what has been built, what is verified versus assumed, the four bugs
  worth writing up, and an improvement roadmap separating immediate
  unblocking actions from research and engineering suggestions. It is a
  summary that defers to this README on every point of fact, and it states
  plainly in two places that the project has no results yet, since a reader
  skimming a repository this size would otherwise assume it does.
- **2026-10-11** — Full-data validation of the evaluation, ahead of stage
  3.3. Added `kaggle_runner.py evaluate-scorers`: oracle and random at both
  candidate lookbacks over the val, test and stress horizons, reporting
  recall, precision, false alarms per day, other-split hits, ambiguous
  clusters and all three lead-time forms with 95% bootstrap CIs, plus the
  oracle broken down by `base_type` and by topology group, into
  `evaluate_scorers.{md,csv,json}` with separate tau-curve and breakdown
  CSVs. Tau is chosen **on validation only** by campaign-level F1 with the
  curve saved beside it — the same procedure stage 3.3 will use for a real
  model, so random is tuned exactly as a model would be rather than handed a
  convenient threshold. Added `select_tau` and `campaign_f1` to the
  evaluation module (the latter so the sweep does not pay for a 1000-sample
  bootstrap at every candidate), and a `DEFAULT_TAU_GRID` weighted toward
  high thresholds because a low tau keeps most of a million-edge window.
  Added `kaggle_runner.py make-sample`, with `make_sample.py` refactored
  around a reusable `build_sample` so the script and the subcommand share
  one implementation. Two performance defects fixed before they reached full
  data: `evaluate_split` was doing an O(campaigns) dataframe filter per hit
  to look up a deadline and another per campaign when building outcomes, both
  now dictionary and row lookups; and `extract_clusters` gained a scipy
  `connected_components` fast path with the pure-Python union-find kept as a
  fallback and a test proving the two partition identically. Recorded the
  **oracle ceiling** as its own README section — the best lead time
  achievable under the frozen matching rule, currently filled with the
  synthetic figures and marked pending the full-data run. `run_on_kaggle.md`
  gained an explicit run order table and sections §5d and §5e. Backend: 208
  passed, 25 skipped.
- **2026-10-10** — **Stage 3.2: the evaluation module, plus a
  `features-smoke` correctness fix.**

  *The fix first.* The first full-data `features-smoke` run reported
  Sept 2 12:00 at L = 48 as the largest candidate window, but that
  detection time violates rule 3 — its lookback starts before `DATA_START`,
  so the window was silently clamped, which is also why its L = 48 and
  L = 72 rows came out identical. `features-smoke` now (a) skips rule-3-
  invalid training probes and prints why, naming the first valid time at
  that lookback, (b) performs a cheap full scan of **every** usable
  detection time per (lookback, split) — counts only, located by binary
  search over sorted timestamps, laundering via a prefix sum — reporting
  min/median/max edges and accounts and the time of the maximum, and (c)
  computes the GPU estimate from the true maximum valid window, split into
  an inference figure (any split) and a training figure, and reports
  candidates separately from the excluded lookback. The scan is tested to
  agree exactly with the real `window_slice` and to include no invalid
  training time.

  *The module.* Added `fraudcamp/evaluation/` — `clusters.py` (extraction,
  the frozen >= 50% / >= 3 matching rule, and classification into
  hit / other-split hit / ambiguous / false alarm), `evaluate.py` (the
  horizon loop, first-detection-before-deadline logic, the three lead-time
  forms, per-subset metrics, a seeded percentile bootstrap, and group /
  base_type breakdowns) and `scorers.py` (oracle and random). 28 tests,
  with the end-to-end cases hand-built so the expected detection time and
  lead time are checkable on paper. `AMBIGUOUS_MIN_FRACTION = 0.5` makes
  the "mostly" in the ambiguous rule explicit.

  *Validation.* The 1% research sample has never been downloaded locally,
  so there was nothing to run the scorers on; added
  `scripts/make_demo_data.py` (seeded, synthetic, gitignored, clearly not
  the research sample) and `scripts/run_sanity_scorers.py`. The oracle
  reaches recall 1.00 / precision 1.00 / zero false alarms at a median
  `frac_observed` of 0.33, and random reaches 0.00 with ~950 false alarms a
  day — the behaviour the design predicts. Getting there required fixing
  the *generator*, not the rule: its first version gave campaign accounts no
  background traffic, so random scored 0.57–0.71 recall by keeping pure
  fragments of campaigns. Full numbers and that diagnosis are in
  "Sanity scorer results".

  Also froze the **stage 3.4 training regime**: both candidate lookbacks
  train with neighbour sampling so the L comparison is not confounded by
  different training methods; inference scores full windows, chunked if
  needed. Backend: 203 passed, 25 skipped.
- **2026-10-10** — Two further decisions frozen. **Stress evaluation
  horizon** set to `(2022-09-08 00:00, CUTOFF]`, capped per campaign by its
  deadline, with other-split hits applying as in rule 1; it abuts the
  validation horizon without overlapping and sits strictly inside the test
  horizon, both pinned by tests. The previous "raises rather than guess"
  behaviour and its Known-limitations entry are gone, replaced by nine tests
  covering the horizon, its boundaries, its relationship to the other two,
  and that training still has no horizon. **Lookback candidates reduced to
  L ∈ {24, 48}**, dropping L = 72 for three reasons recorded in the Decision
  log: only 5 heavily-overlapping full-history training windows under rule 3,
  ~18.6 GB estimated full-batch GINE memory against 16 GB GPUs, and a 3-day
  window being large relative to a 10-day dataset. `constants` now separates
  `LOOKBACKS_H` (candidates) from `EXCLUDED_LOOKBACKS_H` and
  `MEASURED_LOOKBACKS_H`, so `features-smoke` still measures L = 72 once and
  labels it `[EXCLUDED]`, and reports the largest **candidate** window's GPU
  estimate separately from the excluded one. Tests that assert "no lookback
  we ever build reaches past `t`" now cover the measured set, not just the
  candidates. Both decisions verified by deliberate violation (a stress
  horizon starting Sept 6 fails 4 tests; leaving L = 72 as a candidate fails
  3). Backend: 173 passed, 25 skipped.
- **2026-10-10** — Stage 3.1 **approved**. Recorded the accepted feature
  deviations and interpretations in the Decision log, and froze three new
  Phase 3 evaluation rules (documented now, mostly implemented in stage
  3.2): other-split hits counted separately from hits and false alarms; the
  validation detection horizon extended to `(Sept 5, Sept 8]`, overlapping
  the test horizon by 8 times with only validation labels informing tau; and
  training restricted to detection times whose full lookback lies inside the
  data. The time logic for all three went into `windows.py` now
  (`hit_kind`, `evaluation_horizon`/`evaluation_detection_times`,
  `has_full_lookback`/`training_detection_times`/
  `usable_training_times_per_lookback`), with the clustering and matching
  that feed rule 1 left to stage 3.2. 35 new tests, each rule verified by
  deliberate violation (see Testing). **Rule 3 has a real cost worth
  noting: L = 72 leaves only 5 usable training detection times out of 16,
  versus 13 at L = 24** — `features-smoke` now reports these counts per
  lookback, in its console output and both report files. One gap surfaced
  and is deliberately left open rather than guessed: rule 1 mentions stress
  evaluation but no stress horizon was specified, so
  `evaluation_horizon("stress")` raises with a pointer to Known limitations.
  Backend: 164 passed, 25 skipped.
- **2026-10-09** — Stage 3.1 review follow-ups, plus a `features-smoke`
  runner subcommand. Proved the leakage tests can actually fail by injecting
  three leaks in turn — the label into the edge features, an `ts <= t`
  off-by-one in the window bound, and `From Bank` as a numeric feature — and
  confirming which tests break in each case (see Testing). The off-by-one
  exposed a real gap: the feature-level future test used a detection time
  with no transaction exactly on it, so only the window test caught it.
  Added `test_a_transaction_stamped_exactly_at_t_is_treated_as_future`,
  which anchors on a `t` a transaction really sits on, and verified it fails
  under that same leak. Backend tests: 129 passed.
  Added `kaggle_runner.py features-smoke`, which builds windows at
  L = 24/48/72 at five detection times (weekday and weekend from train and
  test, plus validation's single weekday — validation spans only Mon Sept 5
  → Tue Sept 6, so it has no weekend time) and reports edges, accounts,
  laundering edges and rate, class weight, timings, memory and tensor
  footprints, then estimates full-batch GPU memory for a 3-layer GINEConv
  with hidden 64. It writes `features_smoke.{csv,json,md}`, fits its spec on
  a single training window on purpose, and hand-rolls its markdown table
  because `pandas.to_markdown` needs `tabulate`, which this project does not
  depend on.
  **The estimate already matters:** full-batch at L = 48/72 on the busiest
  days comes to ~17–19 GB against Kaggle's 16 GB GPUs, so stage 3.4 will
  likely need neighbour sampling for the longer lookbacks — recorded under
  Phase 3 definitions, to be replaced by real figures from the run.
- **2026-10-09** — Installed the verified deterministic artifacts locally.
  The files previously in `backend/artifacts/` were from a pre-fix run —
  their visibility digests matched none of the references — so they were
  removed (`.gitkeep` kept) and replaced from the Kaggle archive. The
  archive was extracted to a temporary folder and checked **before**
  installation against both `hashes_session1.json` and the confirmed
  reference digests, which also agree with each other; the installed copies
  were re-hashed afterwards and are byte-identical. Validated through the
  API's own `ArtifactStore`: 370 campaigns, 258 eval_ok, 152 reassignable,
  3,209 campaign transactions, 5 visibility seeds × 14,384 rows, exactly 2
  unfragmentable, splits 100/26/56/76, and no nested-folder false positive.
  Renamed the committed evidence to
  `docs/reference/visibility_hashes_session1.json` (updating the three
  README references), deleted the downloaded archive, and added `*.zip` to
  `.gitignore` so an archive sitting in the project root can never be
  committed.
- **2026-10-09** — **Stage 3.1: detection windows, features, leakage
  tests.** Added `windows.py` (the aligned 6-hourly detection grid over
  `(DATA_START, CUTOFF]` = 40 times, detection-time splits, and
  `window_slice` as the single place a window is ever cut, with a strict
  `ts < t` upper bound) and `features.py` (32 edge features, 6 window-local
  node features, training-only category vocabularies with an `__other__`
  column, and a mean/std scaler over the continuous columns that refuses to
  be fitted on anything but training windows). `WindowFeatures` carries
  node/edge matrices, `edge_index`, labels, campaign ids and timestamps,
  with `xgboost_matrix()` for the non-graph baseline and `class_weight()`
  for the imbalance. New detection-time constants (`DATA_START`,
  `LOOKBACKS_H`, `DETECTION_{TRAIN,VAL,TEST}_END`) are additive — no frozen
  Phase 2 definition changed — and are written up in a new "Phase 3
  definitions" README section. 43 new tests: the leakage properties are
  invariance checks (delete the future, poison the future with absurd
  values, flip every label, relabel every account, renumber every bank) plus
  the grid, split boundaries, lookback nesting and unseen-category handling.
  Two implementation notes: one-hot encoding uses a dict map rather than
  `pd.Categorical`, whose out-of-category behaviour is deprecated and is
  exactly the `__other__` path; and matrices are stored float32 after
  float64 arithmetic, which halves memory without affecting
  bit-reproducibility. Measured on a synthetic 400k-transaction window:
  32 + 6 dims, a 44-column XGBoost matrix, ~8s to build, and a class weight
  of 1,014 at a 0.098% positive rate. Backend: 128 passed, 25 skipped.
- **2026-10-09** — **Determinism confirmed; unfragmentable count pinned at
  2.** Two independent Kaggle sessions and three separate pipeline processes
  at commit `55b645e` (Python 3.13.15, pandas 2.3.3) produced byte-identical
  `visibility/seed_*.parquet` files and the same unfragmentable count, so
  the metric moved from pending to pinned — the regression table is now 24
  of 24 checked, with nothing pending. Recorded the five reference SHA-256
  digests in Verified numbers together with the environment they are valid
  for, and committed `docs/reference/visibility_hashes_session1.json` as the
  machine-readable copy; the README digests were verified against that file
  programmatically rather than by eye, which caught one transcription slip.
  Removed the stale-artifacts warning from Known limitations (artifacts
  regenerated and reinstalled), replacing it with the narrower caveat that
  digests are only comparable within one environment, since a different
  pyarrow could change parquet bytes without changing the data. Tagged
  `v0.2-verified`.
- **2026-10-08** — **Fixed a reproducibility defect in the visibility
  search.** A campaign's accounts were held in a Python `set`, and
  per-process string-hash randomisation made set iteration order vary, so
  the seeded search followed a different trajectory in every process:
  identical seed, different account-to-institution map. It surfaced as two
  Kaggle runs disagreeing on the unfragmentable count (3 vs 2) and was
  reproduced locally by varying `PYTHONHASHSEED`. Fixed by sorting at every
  point where order reaches the RNG — `visibility.build_global_assignment`
  (accounts sorted before the locked/free split), `visibility.assign_campaign`
  and `visibility._local_search_free` (free list sorted), plus
  `pipeline._edges_and_accounts` and `campaigns.campaign_accounts` now
  return sorted **tuples** instead of sets, with `PipelineResult` typed
  accordingly and `groupby(sort=True)` made explicit. An audit of the rest
  of the backend found the other order-sensitive spots already pinned in
  earlier work (`institutions.bank_volume` tie-breaks by bank id,
  `pipeline.ordered_reassignable` sorts by `[start, campaign_id]`,
  `export.build_visibility_table` sorts campaigns and accounts,
  `find_nested_artifacts` sorts `iterdir`) and the remaining set usage to be
  membership tests or `len()` only, where order cannot leak. No frozen
  definition changed: same algorithm, targets, iteration count and seeds —
  only enumeration order is pinned. Added `tests/test_determinism.py` (10
  tests) which runs the build in subprocesses under `PYTHONHASHSEED=1/2/3`
  and requires byte-identical results; confirmed it *fails* when the bug is
  reintroduced. Added "Unfragmentable campaigns" as a **pending** regression
  metric — reported every run, never failed — since the notebook's
  exploratory 2 came from a procedure without conflict resolution and the
  pre-fix runs disagreed; `regression.py` now supports pending entries and
  the full-data suite skips them with the actual value in the skip reason.
  `kaggle_runner pipeline` now prints a SHA-256 for each
  `visibility/seed_*.parquet` and writes `visibility_hashes.json`, so two
  independent sessions can be compared directly; verified locally that
  parquet bytes are stable across processes, which is what makes that
  comparison meaningful. Added §5b to `run_on_kaggle.md` with the
  two-session regeneration and comparison procedure. Backend: 85 passed, 25
  skipped. **The local `visibility/seed_*.parquet` files are now stale** and
  must be regenerated — see Known limitations.
- **2026-10-08** — **Phase 2 verified on the full dataset.** A Kaggle
  `verify` run reproduced all 23 regression numbers (pytest exit 0, pandas
  2.3.3, 39.3s, 3,207 MB peak); the report is in
  `docs/reference/verify_report.md`. Phase 2's agreement with the reference
  notebook is now a measured fact rather than an assumption, which clears
  the stage 3.0 gate.
  Installed the exported artifacts locally: they had been unpacked into
  `backend/artifacts/artifacts/`, one directory too deep, which is why
  `/api/health` reported every core artifact missing. Moved the contents up,
  restored the tracked `backend/artifacts/.gitkeep` (the extraction had
  removed it), and validated every file through the API's own
  `ArtifactStore`: 370 campaigns, 258 eval_ok, 152 reassignable, 3,209
  campaign transactions, 14,384 rows per visibility seed file, splits
  100/26/56/76 — all matching the verified numbers.
  Made that failure self-diagnosing: the server now logs a warning at
  startup naming each missing core artifact and the directory it searched,
  and `find_nested_artifacts` detects the extracted-too-deep case and
  reports it in both the log and `/api/health` (new `missing_artifacts`,
  `nested_artifacts_dir` and `hint` fields, mirrored in the frontend's
  `Health` type). Six new API tests cover detection, the health response,
  that `visibility/` and `results/` are never mistaken for an extra nesting
  level, and the all-present and absent-directory cases — backend is now 75
  passed, 24 skipped. Added an "Installing artifacts from Kaggle"
  subsection to How to run with the PowerShell commands, the Explorer
  "Extract All" pitfall and the restart requirement.
- **2026-10-08** — Added `.gitattributes` with `* text=auto eol=lf`, so text
  files are stored and checked out as LF on every platform and a Windows
  clone sees the same bytes as a Linux/Kaggle one. `git add --renormalize .`
  changed **nothing**: the system-wide `core.autocrlf=true` had already been
  normalising content to LF on commit, so the index was LF throughout (an
  audit with `git ls-files --eol` showed 76 LF, 7 empty, 0 binary files).
  What the file actually fixes is *checkout* — 12 working-tree files had
  picked up CRLF, which is where the "LF will be replaced by CRLF" warnings
  came from. Those 12 were restored from the index so the local tree now
  matches a fresh clone: all 89 text files are LF on both sides. Backend
  (69 passed) and frontend (48 passed, lint clean) re-run afterwards, since
  source files were rewritten in place.
- **2026-10-08** — Published to GitHub at
  https://github.com/jerinsaji299-coder/Fraud-campaign-detection and tagged
  `v0.1-data-pipeline`. Initialised the repository (branch `main`), filled
  the gaps in `.gitignore` (`*.env`, `kaggle.json`, `*.pem`, `*.key`,
  `credentials.json`, `Thumbs.db`, `desktop.ini`, `.vscode/`, `.idea/`,
  `*.swp`, `venv/`, `build/`, `dist/`) and changed `backend/data/` to
  `backend/data/*` with `!backend/data/.gitkeep`, because the directory-wide
  rule also hid the placeholder and a fresh clone therefore lost the folder.
  Verified before staging that no secrets exist in the project (the only
  `.env`-shaped file is `frontend/.env.example`, holding just
  `VITE_API_URL`), that nothing over 5 MB would be committed (largest:
  `package-lock.json` at 123 KB), and that the evidence notebook (32.9 KB)
  and `.env.example` are **not** ignored while data, artifacts,
  `node_modules`, `dist` and credential files are. First commit: 95 files,
  14,027 insertions. Added the repository URL and clone command to the top
  of this README, a Version history section, and the real clone URL in
  `backend/scripts/kaggle/run_on_kaggle.md` (it previously carried a
  `<YOUR-USERNAME>/<YOUR-REPO>` placeholder).
- **2026-10-07** — Phase 3 begins. Stage 3.0: Kaggle runner and the means to
  verify Phase 2 on the full data. Added
  `backend/src/fraudcamp/regression.py` (every expected number with the
  notebook cell it came from, plus `compute_actuals`, comparison and table
  formatting) and rewrote `tests/test_fulldata.py` on top of it — the suite
  is now one parametrized test per number (24 instead of 10), so a failure
  names the exact metric, and it can dump the computed numbers to JSON via
  `FRAUDCAMP_REGRESSION_OUT`. Added
  `backend/scripts/kaggle/kaggle_runner.py` (`verify` runs the full-data
  tests then prints an expected-vs-actual PASS/FAIL table and writes
  `verify_report.md`; `pipeline` builds, exports, zips to
  `artifacts.zip` and re-checks the same numbers; `train`/`evaluate` exit
  with a not-implemented message until stages 3.3-3.4) and
  `scripts/kaggle/run_on_kaggle.md` (notebook cells, what to send back,
  expected runtimes, failure modes). Pinned `pandas>=2.2` in
  requirements.txt: the pipeline passes `include_groups=` to
  `groupby.apply`, which older pandas rejects, so an older Kaggle image would
  have failed confusingly. Both runner commands were exercised locally
  against the synthetic fixture, and the comparison table was proven to
  render both all-PASS and FAIL rows, so the first Kaggle run is not also
  the first test of the reporting code. Two things fixed while doing that:
  the regression table is now skipped with an explanation when the run is
  not the full dataset (it previously printed 23 meaningless FAILs on sample
  data), and memory is labelled honestly — a true peak via `resource` on
  Linux, explicitly marked "current, not peak" on Windows. **Note:** the
  full-data tests still have not run anywhere; that is what the Kaggle run
  is for. Updated README: Project status (restructured into Phase 2 / Phase
  3 / later phases), Repository structure, Setup, How to run, Backend
  modules (new Scripts subsection), Testing, Decision log.
- **2026-10-07** — Stage 5: the remaining four pages, completing this phase
  of work. Added `lib/visibility.ts` (a direct mirror of the backend's
  `visibility_of`, the only research metric the frontend computes, and only
  for the user-built Lab scenario), `components/CampaignGraph.tsx`
  (Cytoscape, layout chosen per `base_type` so topology is legible and
  reproducible), `components/Timeline.tsx` (time replay with deadline and
  cutoff markers), `components/VisibilityToy.tsx` (drag or click accounts
  between three bank zones), and the Campaign Detail, Visibility Lab,
  Results and Methodology pages; removed the Stage 4 placeholder page and
  installed `cytoscape`. The Results page deliberately ships as the
  empty-state version: labelled outlines of all five planned figures with
  their how-to-read notes and **no numbers**, since Phase 5 has not run.
  Three things found while building: two `setState`-in-effect patterns in
  Campaign Detail were replaced with derived values (the bank filter now
  resets correctly when a view change moves every account, instead of
  flashing a stale view); and **two of my own test expectations were wrong
  in ways worth recording** — a four-account cycle cannot be pushed below
  0.75 across two banks, and moving a single account out of a six-account
  cycle does not reduce visibility at all, because the bank holding the
  remaining five still touches every transaction. Both are now pinned as
  tests, and the second is used as the teaching point in the Lab. Added 25
  frontend tests (48 total); build and lint clean; every Stage 5 endpoint
  verified over HTTP. The Cytoscape graph is stubbed in tests and has not
  been seen rendering in a browser — see Testing. Updated README: Project
  status, Repository structure, Frontend (pages table, graph layouts, a new
  "where numbers come from" note), Testing.
- **2026-10-06** — Stage 4: frontend scaffold and the first three pages.
  Created `frontend/` with Vite + React + TypeScript, React Router, TanStack
  Query, Tailwind v4, Recharts, lucide-react and Vitest. Added the theme
  system (`src/theme.ts` as the single colour source, chrome tokens in
  `index.css` with a `.dark` override), the API layer (TS types mirroring
  every pydantic model, a fetch wrapper with a typed `ApiError`, and query
  hooks), the app shell (sidebar, top bar with live API status and a
  light/dark toggle, skip link, responsive collapse), reusable components
  (StatCard, ChartCard, EmptyState, ErrorState, Skeleton, GlossaryTerm,
  InstitutionBadge, ConditionLegend, FourStepStory), and the Home, Dataset
  and Campaign Explorer pages. Routes for the Stage 5 pages exist but render
  an explicit "not built yet" placeholder rather than a mock-up. Decisions:
  (1) **Cytoscape.js** chosen over react-force-graph-2d for the Stage 5
  campaign graph, because deterministic layouts make campaign *topology*
  legible and reproducible — the thing the research question is actually
  about; (2) React 19 / Vite 8 / Tailwind 4 kept as shipped by the current
  template instead of pinning back to the spec's React 18 — a tooling
  choice, not a research definition; (3) institution identity is carried
  label-first, because the palette validator confirms eight categorical hues
  cannot clear colour-vision-deficiency separation when any two may sit side
  by side, so `I0`–`I7` labels accompany colour everywhere. Fixed while
  building: Recharts 3's stricter tooltip formatter types; a Windows
  case-only filename collision between `ThemeContext.tsx` and
  `themeContext.ts` (provider renamed to `ThemeProvider.tsx`); and missing
  Testing Library auto-cleanup (it does not self-register when Vitest globals
  are off, so the DOM accumulated across tests and queries found duplicates —
  now handled centrally in `src/test/setup.ts`). Added 23 frontend tests;
  `npm run build` and `npm run lint` are clean. Verified both servers start
  and communicate over HTTP including CORS, but the UI has **not** been
  visually inspected in a browser — see Testing. Updated README: Project
  status, Repository structure, Setup, How to run, Frontend (new full
  section), Testing.
- **2026-10-06** — Stage 3: FastAPI server. Added `backend/app/` —
  `main.py` (`create_app`, CORS for the Vite dev server, routers under
  `/api`, artifacts loaded once at startup), `schemas.py` (pydantic
  response models for every endpoint), `services/artifacts.py`
  (`ArtifactStore` with caching, guarded accessors and JSON-safe record
  conversion), `services/methodology.py` (frozen definitions as structured
  JSON, every value read from `fraudcamp.constants`), and routers for
  meta/campaigns/visibility/results. Two artifact changes made to support
  it, with `campaign_transactions.parquet` updated accordingly: the
  `timestamp` column is now a real datetime instead of the raw
  `2022/09/01 00:10` string, and a `txn_index` column (0-based position
  within a campaign's time-ordered transactions) gives each transaction a
  stable id that the pipeline — not the API — defines, which is what
  `/api/campaigns/{id}/visibility` uses to report what each institution
  can see. Campaign search was tightened after a test caught that a bare
  `1` matched every account containing a 1: digits-only queries now mean
  the campaign id plus accounts whose account part starts with those
  digits, and everything else is a substring match on the account id.
  Added `tests/test_api.py` (24 tests) run against artifacts produced by
  the real export; also booted the server under uvicorn and exercised
  `/api/health`, `/api/campaigns`, `/api/campaigns/{id}/visibility`,
  `/api/visibility/distribution`, `/api/methodology` and the results 404
  over HTTP. Test suite: 69 passed, 10 skipped. Updated README: Project
  status, Repository structure, Setup (new `FRAUDCAMP_ARTIFACTS_DIR` env
  var), How to run (server command), Backend: modules (new API server
  subsection), Artifacts (`timestamp`/`txn_index`), API reference (full
  contract), Testing.
- **2026-10-06** — Stage 2: artifact export. Added
  `backend/src/fraudcamp/pipeline.py` (end-to-end orchestration, shared by
  the runner and the exporter so they cannot drift) and `export.py`
  (writes `summary.json`, `campaigns.parquet`,
  `campaign_transactions.parquet`, `institutions.json`,
  `visibility/seed_{0..4}.parquet`, and an empty `results/`). Rewrote
  `scripts/run_pipeline.py` on top of `pipeline.build()` and gave it an
  `--export` flag. Decisions settled this stage and recorded in the
  Decision log: (1) campaigns relabelled `"unfragmentable"` are **still
  reassigned** — reassignment is now an explicit topology test exposed as
  the `reassignable` column, which also makes the "152 eval_ok
  fragmentable" verified number reproducible after the relabel; (2) bank
  volume ties are broken by bank id and zero-pre-cutoff-volume banks still
  get an institution, fixing a latent `KeyError` for campaigns that cross
  the cutoff into a bank with no earlier activity; (3) achieved visibility
  is exported for all 370 campaigns, with a `campaign_reassigned` flag,
  since the frontend must be able to open any campaign. Added
  `tests/test_pipeline.py` and `tests/test_export.py` (20 new tests) plus a
  `mini_dataset` synthetic-dataset fixture in `conftest.py`; verified the
  `--export` CLI path end to end against that fixture outside pytest. Test
  suite: 45 passed, 10 skipped. Updated README: Project status, Frozen
  research definitions (reassignment-is-topology, institution tie-break and
  zero-volume banks, floor-run seed note), Decision log, Verified numbers
  (footnote on the 152 figure), Repository structure, How to run,
  Backend: modules, Artifacts (full schema of every file), Testing.
- **2026-10-05** — Stage 1: implemented the research pipeline —
  `backend/src/fraudcamp/{constants,load_data,campaigns,splits,institutions,visibility}.py`
  — covering column/timestamp/account-ID loading, cutoff, pattern
  parsing + matching (asserts all pattern transactions match), the
  campaign table (`eval_ok`, `crosses_cutoff`, `deadline`), splits,
  hub/fragmentable/unfragmentable groups, `shares_train_account`,
  volume-balanced institution assignment (K=8), and visibility (local
  search, start-time-ordered conflict resolution with recomputation,
  bins). Added `backend/requirements.txt`, `backend/pyproject.toml`
  (src-layout packaging + `fulldata` pytest marker),
  `backend/scripts/make_sample.py` (Kaggle-side 1%-sample generator) and
  `run_pipeline.py` (prints every Verified-numbers value for a given
  config). Added 25 unit tests across 5 test files plus
  `test_fulldata.py` (10 regression tests, `@pytest.mark.fulldata`,
  auto-skip without the full dataset) and `conftest.py`. Fixed two issues
  found while running the suite: `splits.assign_split` had to build its
  `None`-valued column via a plain list instead of `.apply()`/`np.select`,
  because pandas 3.x's default string-dtype inference silently turns
  `None` into `<NA>` before an `.astype(object)` can recover it; and an
  initial `test_visibility_no_overlap_is_low` fixture was constructed
  wrong (gave 2/3 visibility, not 1/3) and was corrected. All 25 unit
  tests pass; the 10 fulldata tests skip on this machine (no dataset
  downloaded locally, and the C: drive had too little free space —
  ~65MB — to create a venv; verified the system Python already has
  pandas/numpy/pyarrow/pyyaml/pytest/fastapi/pydantic and ran the suite
  against it directly). Updated README: Project status, Setup, How to
  run, Backend: modules, Repository structure, Testing.
- **2026-10-05** — Stage 0: moved `01_data_verification.ipynb.ipynb` →
  `docs/reference/01_data_verification.ipynb` (read-only evidence, not
  run or modified locally); created repo skeleton (`backend/`,
  `frontend/`, `docs/reference/`, placeholder `README.md`s in
  `models/`, `federation/`, `evaluation/`); created `.gitignore`; created
  `CLAUDE.md`; created this `README.md` with all required sections,
  frozen research definitions, decision log, and verified numbers
  transcribed from the notebook's cell outputs.
