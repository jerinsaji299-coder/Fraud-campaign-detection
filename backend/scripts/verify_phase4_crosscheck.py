"""Re-derive every committed Phase 4 figure in the README from its source file.

This is the one command `docs/reference/phase4_crosscheck.md` points at. It
reads the committed evidence files, recomputes each figure the README quotes,
and prints PASS or FAIL per figure with the value it found.

    cd backend
    python scripts/verify_phase4_crosscheck.py
    python scripts/verify_phase4_crosscheck.py --json   # machine-readable

Exit **0** if every figure matches, **1** otherwise. Figures that depend on
artifacts that are not committed - the 1% sample development runs, and session
B's uncommitted reports - are listed as SKIPPED with the file they would need,
rather than silently passing. That distinction is the point: a figure this
script cannot check is a figure the README is asserting on trust, and the
count of those is printed at the end.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import traceback
from pathlib import Path

BACKEND = Path(__file__).resolve().parent.parent
ROOT = BACKEND.parent
for path in (BACKEND / "src", BACKEND):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import pandas as pd  # noqa: E402

from fraudcamp import evaluation  # noqa: E402

README = ROOT / "README.md"
REFERENCE = ROOT / "docs" / "reference"


class Checker:
    def __init__(self):
        self.rows: list[dict] = []
        self.readme = io.open(README, encoding="utf-8").read()

    def check(self, figure, claimed, actual, source, how, tol=5e-4):
        ok = None
        if actual is None:
            status = "SKIPPED"
        else:
            try:
                ok = abs(float(claimed) - float(actual)) <= tol * max(
                    1.0, abs(float(actual))
                )
            except (TypeError, ValueError):
                ok = str(claimed) == str(actual)
            status = "PASS" if ok else "FAIL"
        self.rows.append({
            "figure": figure, "claimed": claimed, "recomputed": actual,
            "status": status, "source": source, "how": how,
        })

    def text(self, figure, needle, source, how, haystack=None):
        """A claim that is a form of words rather than a number.

        `haystack` defaults to the README. Pass the generated report when the
        claim is one the report makes about its own numbers: a figure quoted
        there and nowhere else is still a figure a reader will act on.
        """
        present = needle in (self.readme if haystack is None else haystack)
        self.rows.append({
            "figure": figure, "claimed": needle[:70], "recomputed": present,
            "status": "PASS" if present else "FAIL",
            "source": source, "how": how,
        })

    def skip(self, figure, claimed, source, why):
        self.rows.append({
            "figure": figure, "claimed": claimed, "recomputed": None,
            "status": "SKIPPED", "source": source, "how": why,
        })


def phase3_centralized(checker: Checker) -> None:
    """O1 and the two centralized numbers, from the committed Phase 3 file."""
    path = REFERENCE / "evaluate_baseline.csv"
    source = "docs/reference/evaluate_baseline.csv"
    how = (
        "rows where split=test, variant=xgboost_centralized, lookback_h=48, "
        "test_subset=all"
    )
    if not path.exists():
        checker.skip("Phase 3 centralized", "all", source, "file missing")
        return
    frame = pd.read_csv(path)
    rows = frame[
        (frame.split == "test")
        & (frame.variant == "xgboost_centralized")
        & (frame.lookback_h == 48)
        & (frame.test_subset == "all")
    ].sort_values("seed")

    per_seed = dict(zip(rows.seed.astype(int), rows.campaign_recall))
    per_seed_rel = dict(zip(rows.seed.astype(int), rows.recall_relative_to_ceiling))
    for seed, claimed in ((0, 0.696), (1, 0.661), (2, 0.696), (3, 0.661),
                          (4, 0.679)):
        checker.check(
            f"centralized recall, model seed {seed}", claimed,
            round(float(per_seed[seed]), 3), source, how, tol=2e-3,
        )
    for seed, claimed in ((0, 0.78), (1, 0.74), (2, 0.78), (3, 0.74), (4, 0.76)):
        checker.check(
            f"centralized relative, model seed {seed}", claimed,
            round(float(per_seed_rel[seed]), 2), source, how, tol=2e-3,
        )

    checker.check(
        "Phase 3 headline recall (five-seed mean)", 0.6786,
        float(rows.campaign_recall.mean()), source, how + ", mean over 5 seeds",
    )
    checker.check(
        "Phase 3 headline relative (five-seed mean)", 0.760,
        float(rows.recall_relative_to_ceiling.mean()), source,
        how + ", mean over 5 seeds",
    )
    three = rows[rows.seed <= 2]
    checker.check(
        "centralized, Phase 4's three seeds as model seeds (rejected)", 0.6845,
        float(three.campaign_recall.mean()), source, how + ", mean over seeds 0-2",
    )
    checker.check(
        "centralized relative, three seeds (rejected)", 0.7667,
        float(three.recall_relative_to_ceiling.mean()), source,
        how + ", mean over seeds 0-2",
    )
    checker.check(
        "PHASE 4 COMPARATOR recall (matched_seed0)", 0.6964,
        float(per_seed[0]), source, how + ", seed 0 only",
    )
    checker.check(
        "PHASE 4 COMPARATOR relative (matched_seed0)", 0.780,
        float(per_seed_rel[0]), source, how + ", seed 0 only",
    )
    checker.check(
        "centralized ceiling at L=48", 50 / 56,
        float(rows.oracle_recall.iloc[0]), source, how + ", oracle_recall",
    )
    checker.check(
        "centralized ceiling is identical at every model seed", 1,
        int(rows.oracle_recall.nunique()), source, how + ", nunique",
    )

    # the seed-noise floor
    spread_recall = float(rows.campaign_recall.max() - rows.campaign_recall.min())
    spread_rel = float(
        rows.recall_relative_to_ceiling.max() - rows.recall_relative_to_ceiling.min()
    )
    checker.check(
        "model-seed spread, recall", 0.0357, spread_recall, source,
        how + ", max - min", tol=2e-3,
    )
    checker.check(
        "model-seed spread, relative (THE FLOOR)", 0.040, spread_rel, source,
        how + ", max - min", tol=2e-3,
    )
    checker.check(
        "model-seed spread as campaigns of 56", 2.00,
        spread_recall * int(rows.n_campaigns.iloc[0]), source,
        how + ", spread x n_campaigns", tol=1e-2,
    )
    # the two ratios the README states
    for label, lo, hi, claimed_lo, claimed_hi in (
        ("union -> centralized", 0.500, 0.600, 1 / 7, 1 / 4.5),
        ("lone institution -> centralized", 0.306, 0.369, 1 / 11.8, 1 / 10.3),
    ):
        checker.check(
            f"floor as a fraction of the {label} gap (narrow end)", claimed_hi,
            spread_rel / (0.780 - hi), source,
            f"0.040 / (0.780 - {hi})", tol=2e-2,
        )
        checker.check(
            f"floor as a fraction of the {label} gap (wide end)", claimed_lo,
            spread_rel / (0.780 - lo), source,
            f"0.040 / (0.780 - {lo})", tol=2e-2,
        )
    checker.check(
        "room for 4.2 against the matched comparator, narrow end", 0.18,
        0.780 - 0.600, source, "0.780 - union relative at seed 1", tol=2e-2,
    )
    checker.check(
        "room for 4.2 against the matched comparator, wide end", 0.28,
        0.780 - 0.500, source, "0.780 - union relative at seed 0", tol=2e-2,
    )


def session_a(checker: Checker) -> None:
    """The 96 boosters, from the committed training report."""
    path = REFERENCE / "train_isolated.csv"
    source = "docs/reference/train_isolated.csv"
    if not path.exists():
        checker.skip("session A", "all", source, "file missing")
        return
    frame = pd.read_csv(path)
    how = "all 96 rows"
    checker.check("session A institution-cells", 96, int(len(frame)), source, how)
    checker.check(
        "session A cells with tier=normal", 96,
        int((frame.tier == "normal").sum()), source, how,
    )
    checker.check(
        "session A untrained cells", 0,
        int((~frame.trained.astype(bool)).sum()), source, how,
    )
    checker.check(
        "thinnest cell, positives", 1003, int(frame.n_positive.min()), source,
        how + ", min n_positive",
    )
    checker.check(
        "mean positives per cell", 1598.1, float(frame.n_positive.mean()),
        source, how + ", mean n_positive", tol=1e-3,
    )
    checker.check(
        "mean rows per cell", 1999169, float(frame.n_rows.mean()), source,
        how + ", mean n_rows", tol=1e-5,
    )
    checker.check(
        "class weight, min", 435.23, float(frame.class_weight_min.min()),
        source, how, tol=1e-3,
    )
    checker.check(
        "class weight, max", 4014.69, float(frame.class_weight_max.max()),
        source, how, tol=1e-3,
    )
    checker.check(
        "n_windows per cell", 9, int(frame.n_windows.max()), source,
        how + ", every row",
    )
    checker.check(
        "train_seconds mean", 83.8, float(frame.train_seconds.mean()), source,
        how, tol=2e-3,
    )
    checker.check(
        "train_seconds min", 79.1, float(frame.train_seconds.min()), source, how,
        tol=2e-3,
    )
    checker.check(
        "train_seconds max", 111.1, float(frame.train_seconds.max()), source, how,
        tol=2e-3,
    )

    # the thinnest cell's identity, and the cross-institution spread
    thinnest = frame.loc[frame.n_positive.idxmin()]
    checker.check(
        "thinnest cell target", 1.0, float(thinnest.visibility_target), source,
        "row with min n_positive",
    )
    checker.check(
        "thinnest cell seed", 1, int(thinnest.seed), source,
        "row with min n_positive",
    )
    checker.check(
        "thinnest cell institution", 2, int(thinnest.institution), source,
        "row with min n_positive",
    )
    for target, claimed in ((1.0, 2.42), (0.75, 1.93), (0.5, 1.89), (0.25, 1.91)):
        block = frame[frame.visibility_target == target]
        checker.check(
            f"full-data spread at target {target}", claimed,
            float(block.n_positive.max() / block.n_positive.min()), source,
            f"max/min n_positive within visibility_target == {target}",
            tol=2e-3,
        )
    # the flat band, and the gap from target 1.0
    flat = [
        float(frame[frame.visibility_target == t].n_positive.max()
              / frame[frame.visibility_target == t].n_positive.min())
        for t in (0.75, 0.5, 0.25)
    ]
    top = float(frame[frame.visibility_target == 1.0].n_positive.max()
                / frame[frame.visibility_target == 1.0].n_positive.min())
    # exact values, tight tolerance. A loose tolerance here would hide the
    # drift between the rounded figures the README quotes and the real ones.
    checker.check(
        "the three fragmented targets are within 2.1% of each other", 2.12,
        100 * (max(flat) / min(flat) - 1), source, "max/min of the three ratios",
        tol=5e-3,
    )
    checker.check(
        "target 1.0 is this % above the highest of the three", 25.12,
        100 * (top / max(flat) - 1), source,
        "spread(1.0) / spread(0.75) - 1", tol=5e-3,
    )
    checker.check(
        "target 1.0 is this % above the lowest of the three", 27.78,
        100 * (top / min(flat) - 1), source,
        "spread(1.0) / spread(0.5) - 1", tol=5e-3,
    )

    # institution 0, the hub
    totals = frame.groupby("institution").agg(
        positives=("n_positive", "sum"), rows=("n_rows", "sum")
    )
    mean_pos = float(totals.positives.mean())
    mean_rows = float(totals.rows.mean())
    checker.check(
        "institution 0 positives vs the cross-institution mean", 1.442,
        float(totals.positives.loc[0]) / mean_pos, source,
        "sum of n_positive by institution, index 0 / mean", tol=2e-3,
    )
    checker.check(
        "institution 0 rows vs the cross-institution mean", 1.020,
        float(totals.rows.loc[0]) / mean_rows, source,
        "sum of n_rows by institution, index 0 / mean", tol=2e-3,
    )
    checker.check(
        "institution 0 holds the most positives in how many of 12 cells", 12,
        int(sum(
            1 for (_, _), block in frame.groupby(["visibility_target", "seed"])
            if int(block.loc[block.n_positive.idxmax()].institution) == 0
        )), source, "per (target, seed), argmax of n_positive",
    )


def float32_grid(checker: Checker) -> None:
    """The representability claim about the top of the tau grid."""
    import numpy as np

    from fraudcamp import evaluation

    source = "fraudcamp.evaluation.MODEL_TAU_GRID + IEEE 754 binary32"
    grid = evaluation.MODEL_TAU_GRID
    checker.check("tau grid points", 22, len(grid), source, "len(MODEL_TAU_GRID)")
    checker.check("tau grid top", 0.9999999, float(grid[-1]), source, "grid[-1]",
                  tol=1e-12)
    checker.check("1.0 excluded from the grid", False, 1.0 in grid, source,
                  "1.0 in MODEL_TAU_GRID")
    steps = []
    x = np.float32(grid[-1])
    while x < np.float32(1.0):
        x = np.nextafter(x, np.float32(1.0))
        steps.append(float(x))
    checker.check(
        "float32 values strictly between the grid top and 1.0", 1,
        len(steps) - 1, source, "np.nextafter walk from grid[-1] to 1.0",
    )
    checker.check(
        "that one value is 1 - 6.0e-8", 1 - 6.0e-8, steps[0], source,
        "the first nextafter step", tol=1e-3,
    )
    checker.check(
        "1 - 1e-8 collapses to 1.0 in float32", 1.0,
        float(np.float32(1 - 1e-8)), source, "np.float32(1 - 1e-8)",
    )


def sample_runs(checker: Checker) -> None:
    """The 1% sample figures: checked when the artifacts are present."""
    for label, rel, how, figures in (
        (
            "stage 4.0 sample spread (L=48)",
            "backend/artifacts/federation_dev/institution_split.csv",
            "max/min positives within target, lookback_h == 48, seed >= 0",
            ((1.0, 3.13), (0.75, 2.03), (0.5, 1.76), (0.25, 1.60)),
        ),
        (
            "stage 4.1 sample spread (seed 0)",
            "backend/artifacts/isolated_dev/phase4_isolated_institutions.csv",
            "max/min n_positive within visibility_target",
            ((1.0, 2.01), (0.75, 1.86), (0.5, 1.44), (0.25, 1.53)),
        ),
    ):
        path = ROOT / rel
        if not path.exists():
            checker.skip(
                label, ", ".join(str(v) for _, v in figures), rel,
                "development artifact, not committed: regenerate with the "
                "stage's local script",
            )
            continue
        frame = pd.read_csv(path)
        for target, claimed in figures:
            if "institution_split" in rel:
                block = frame[
                    (frame.lookback_h == 48)
                    & (frame.seed >= 0)
                    & (frame.target.astype(str) == str(target))
                ]
                value = float(block.positives.max() / block.positives.min())
            else:
                block = frame[frame.visibility_target == target]
                value = float(block.n_positive.max() / block.n_positive.min())
            checker.check(f"{label} at {target}", claimed, value, rel, how,
                          tol=3e-3)


def dry_run(checker: Checker) -> None:
    """The chain dry run's ratios and checks, from the COMMITTED payload.

    The committed `docs/reference/phase4_chain_sample.json` first, and the
    local development artifact only as a fallback. The order matters and used
    to be the other way round, which was a defect: the README's dry-run
    figures are sourced from the committed file, so checking them against a
    regenerable artifact meant any later local run could make them pass or
    fail for reasons that had nothing to do with the committed evidence.
    Re-running the chain on 2026-11-16 is what surfaced it - four ratios
    "failed" against a run whose timings were contaminated by a concurrent
    test suite, while the committed figures they describe were untouched.
    """
    committed = REFERENCE / "phase4_chain_sample.json"
    local = BACKEND / "artifacts" / "phase4_dev" / "phase4_chain.json"
    if committed.exists():
        path, rel = committed, "docs/reference/phase4_chain_sample.json"
    elif local.exists():
        path, rel = local, "backend/artifacts/phase4_dev/phase4_chain.json"
    else:
        checker.skip(
            "dry-run ratios and checks", "1.21 / 0.85 / 1.06 / 1.46, 0.0, 0.0",
            "docs/reference/phase4_chain_sample.json",
            "neither the committed payload nor a local artifact is present: "
            "regenerate with `python scripts/run_phase4_chain.py --config "
            "configs/local.yaml`",
        )
        return
    payload = json.loads(path.read_text(encoding="utf-8"))
    checks = payload.get("checks", {})
    ceilings = checks.get("ceilings_agree_across_conditions", {})
    checker.check(
        "ceilings agree across all four per-institution conditions", 0.0,
        ceilings.get("max_disagreement"), rel,
        "checks.ceilings_agree_across_conditions.max_disagreement", tol=1e-12,
    )
    union = checks.get("union_ceiling_equals_centralized", {})
    checker.check(
        "union ceiling equals centralized ceiling", 0.0,
        union.get("max_difference"), rel,
        "checks.union_ceiling_equals_centralized.max_difference", tol=1e-12,
    )
    # Totals over EVERY cell, matched on the exact step suffix. Matching on
    # `endswith(" isolated")` also matches "train isolated", which is how an
    # earlier version of this check reported a fedavg ratio of 20.45: it was
    # dividing an evaluation by a training time.
    def total(condition: str) -> float | None:
        seconds = [
            row["seconds"] for row in payload.get("timings", [])
            if row["step"].split(" ", 1)[-1] == condition
        ]
        return sum(seconds) if seconds else None

    base = total("isolated")
    train_base = total("train isolated")
    if base:
        for condition, claimed in (("fedavg", 1.21), ("evidence", 0.85),
                                   ("fedavg_evidence", 1.06)):
            value = total(condition)
            checker.check(
                f"{condition} cost ratio to isolated", claimed,
                (value / base) if value else None, rel,
                "sum of per-cell timings / sum of isolated timings", tol=2e-2,
            )
    if train_base:
        value = total("train evidence")
        checker.check(
            "train-evidence cost ratio to train-isolated", 1.46,
            (value / train_base) if value else None, rel,
            "sum of per-cell training timings", tol=2e-2,
        )


def _cell_wall_ratios() -> list[float]:
    """A cell's isolated wall time over the sum of its eight `eval_seconds`.

    The calibration factor every per-cell wall figure derived from
    `eval_seconds` rests on, including the two that settled why session B
    stopped. Both numbers were recorded together on **one** run - the 1%
    sample dry run of 2026-11-16, `total_seconds` 1,311.3 - and the four
    pairs are committed as
    `docs/reference/phase4_chain_sample_wall_calibration.csv` so the factor
    is re-derivable from the repository rather than from whatever happens to
    be in `backend/artifacts/phase4_dev/`.

    The committed `phase4_chain_sample.json` is a DIFFERENT run (2026-11-15,
    `total_seconds` 2,608.6) and carries the step wall times but not the
    per-institution `eval_seconds`, so pairing the two files gives ratios of
    1.7-2.8 and means nothing. The ratio is only a ratio within one run.
    """
    import csv

    committed = REFERENCE / "phase4_chain_sample_wall_calibration.csv"
    if committed.exists():
        ratios = []
        with io.open(committed, encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                try:
                    summed = float(row["summed_eval_seconds"])
                    if summed > 0:
                        ratios.append(
                            float(row["isolated_step_wall_seconds"]) / summed
                        )
                except (KeyError, TypeError, ValueError):
                    continue
        if ratios:
            return ratios

    chain = BACKEND / "artifacts" / "phase4_dev" / "phase4_chain.json"
    rows = BACKEND / "artifacts" / "phase4_dev" / "phase4_isolated_institutions.csv"
    if not chain.exists() or not rows.exists():
        return []
    payload = json.loads(chain.read_text(encoding="utf-8"))
    # `split(" ", 1)[-1] == "isolated"`, NOT `endswith(" isolated")`: the
    # latter also matches "t100_s0 train isolated", and dividing an
    # evaluation by a training time is exactly the bug that once made this
    # script report a fedavg ratio of 20.45.
    wall = {
        row["step"].split(" ", 1)[0]: row["seconds"]
        for row in payload.get("timings", [])
        if row["step"].split(" ", 1)[-1] == "isolated"
    }
    summed: dict[str, float] = {}
    with io.open(rows, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                target = float(row["visibility_target"])
                seed = int(row["seed"])
                seconds = float(row["eval_seconds"])
            except (KeyError, TypeError, ValueError):
                continue
            name = "t%03d_s%d" % (round(target * 100), seed)
            summed[name] = summed.get(name, 0.0) + seconds
    return [
        wall[name] / summed[name]
        for name in sorted(set(wall) & set(summed))
        if summed[name] > 0
    ]

def twelve_cell_report(checker: Checker) -> None:
    """The stage 4.1 report over all twelve cells, section 5d.

    Everything here is re-derived from `docs/reference/phase4_isolated_*`, the
    nine files session C3 wrote. Four things get covered that nothing covered
    before: every figure the report's own prose quotes, the D6
    `uncapped_* -> per_inst_*` rename, the two exclusions and their wording,
    and the degeneracy count each cell publishes. The first three were
    unreachable until the report existed; the fourth was the 2026-11-18
    near-miss, where a corrected count reached the computation and not the
    report, and this is the first time the PUBLISHED value is checked rather
    than the helper that produces it.
    """
    stem = "phase4_isolated"
    source = f"docs/reference/{stem}_*"
    taus_path = REFERENCE / f"{stem}_taus.csv"
    if not taus_path.exists():
        checker.skip("the twelve-cell report", "all", source,
                     "C3's report is not committed")
        return

    taus = pd.read_csv(taus_path)
    pooled = pd.read_csv(REFERENCE / f"{stem}_pooled.csv")
    union = pd.read_csv(REFERENCE / f"{stem}_union.csv")
    ceilings = pd.read_csv(REFERENCE / f"{stem}_ceilings.csv")
    summary = pd.read_csv(REFERENCE / f"{stem}_summary.csv", low_memory=False)
    report = io.open(REFERENCE / f"{stem}.md", encoding="utf-8").read()
    with io.open(REFERENCE / f"{stem}.json", encoding="utf-8") as fh:
        meta = json.load(fh)
    f1 = taus[taus.operating_point == "f1"]
    cell = ["visibility_target", "seed"]

    def istrue(series):
        # a missing flag is not a true one, and this pandas keeps NA through
        # astype(str) - so coerce before comparing, or a check written for a
        # missing value crashes instead of failing
        return (series.astype(object).fillna(False).astype(str)
                .str.lower().eq("true"))

    def cellname(target, seed):
        return "t%03d_s%d" % (round(float(target) * 100), int(seed))

    # --- 1. the scope the report claims to cover -------------------------
    checker.check("report cells", 12, int(len(meta["cells"])), source,
                  "the cells list in the report JSON")
    checker.check("report institution-cells", 96, int(len(f1)), source,
                  "one f1 tau row per institution per cell")
    checker.check(
        "report targets", "0.25,0.5,0.75,1.0",
        ",".join(str(v) for v in sorted(taus.visibility_target.unique())),
        source, "the distinct targets in the tau rows",
    )
    checker.check(
        "report seeds", "0,1,2",
        ",".join(str(v) for v in sorted(taus.seed.unique())), source,
        "the distinct seeds in the tau rows",
    )
    for name, frame, claimed in (
        ("taus", taus, 672), ("summary", summary, 8064),
        ("pooled", pooled, 504), ("union", union, 1008),
        ("ceilings", ceilings, 1152),
    ):
        checker.check(f"report {name} rows", claimed, int(len(frame)), source,
                      "the committed row count")

    # --- 2. D6: the rename landed, and landed everywhere ----------------
    # The bug this catches is the rename left undone, which is what a C3 run
    # that skipped C3c-rename would publish: either an `uncapped_*` name
    # surviving, or a `per_inst_*` column sitting empty beside a populated
    # `uncapped_*` one in the two cells session B wrote before the rename.
    survivors = sorted(
        path.name for path in REFERENCE.glob(f"{stem}*")
        if "_c1_" not in path.name and "_c2" not in path.name
        and path.suffix in {".csv", ".md", ".json"}
        and "uncapped" in path.read_text(encoding="utf-8", errors="replace")
    )
    checker.check(
        "D6: committed files still carrying an uncapped_ name", "",
        ",".join(survivors), source,
        "a literal scan of all nine files of the report",
    )
    checker.check(
        "D6: operating points, exactly the seven designated",
        "f1,per_inst_10,per_inst_100,per_inst_50,total_10,total_100,total_50",
        ",".join(sorted(taus.operating_point.unique())), source,
        "the distinct operating_point values",
    )
    per_inst = taus[taus.operating_point.str.startswith("per_inst")]
    checker.check("D6: per_inst_* tau rows", 288, int(len(per_inst)), source,
                  "96 institution-cells x 3 per-institution budgets")
    checker.check("D6: per_inst_* rows with no tau", 0,
                  int(per_inst.tau.isna().sum()), source,
                  "a NaN tau is the shape an unrenamed column leaves behind")
    b_cells = per_inst[(per_inst.visibility_target == 1.0)
                       & (per_inst.seed.isin([0, 1]))]
    checker.check(
        "D6: per_inst_* tau rows in session B's two cells", 48,
        int(len(b_cells)), source,
        "t100_s0 and t100_s1, the cells written before the rename",
    )
    checker.check(
        "D6: of those, rows with a tau AND a defined flag", 48,
        int((b_cells.tau.notna() & istrue(b_cells.defined)).sum()), source,
        "populated, not NaN beside a second column set",
    )
    b_summary = summary[(summary.visibility_target == 1.0)
                        & (summary.seed.isin([0, 1]))
                        & (summary.operating_point.str.startswith("per_inst"))]
    checker.check(
        "D6: session B's per_inst_* summary rows, total", 576,
        int(len(b_summary)), source,
        "2 cells x 8 institutions x 3 budget points x 12 split/subset pairs",
    )
    checker.check(
        "D6: of those, rows with no recall where a campaign WAS reachable", 0,
        int(len(b_summary[b_summary.campaign_recall.isna()
                          & (b_summary.n_campaigns > 0)])),
        source,
        "an unrenamed column leaves an empty metric beside a reachable "
        "campaign; a zero-campaign subset leaves one legitimately",
    )
    # the only per_inst_* rows in the whole report with no recall are the
    # validation oracle_reachable subset of the two starved institutions,
    # where n_campaigns is 0 and a recall would be 0/0
    empty = summary[summary.operating_point.str.startswith("per_inst")
                    & summary.campaign_recall.isna()]
    checker.check(
        "per_inst_* rows with no recall anywhere in the report", 6,
        int(len(empty)), source,
        "3 budget points x the 2 institutions whose validation oracle "
        "reaches nothing",
    )
    checker.check(
        "every one of them is a 0-campaign subset, not a missing metric", 0,
        int((empty.n_campaigns.fillna(-1) != 0).sum()), source,
        "n_campaigns == 0, so a recall would be 0/0",
    )
    checker.check(
        "and they belong to the two excluded institutions", "t100_s0/0,t100_s2/2",
        ",".join(sorted({
            f"{cellname(t, sd)}/{int(i)}"
            for t, sd, i in zip(empty.visibility_target, empty.seed,
                                empty.institution)
        })),
        source, "the same two the validation ceiling identified",
    )

    # --- 3. the two exclusions, and why each one is excluded -------------
    # The bug this catches is the pre-2026-11-18 wording: a high-edge F1 tau
    # reported as TAU_BEYOND_GRID, which asserts the optimum lies past the
    # grid. For both of these cells there is no optimum anywhere - the
    # validation oracle reaches no campaign, so no rule can select a tau.
    undefined = f1[~istrue(f1.defined)]
    checker.check("report undefined F1 points", 2, int(len(undefined)),
                  source, "f1 tau rows with defined false")
    checker.check(
        "report undefined F1 points, which ones", "t100_s0/0,t100_s2/2",
        ",".join(
            f"{cellname(t, sd)}/{int(i)}"
            for t, sd, i in zip(undefined.visibility_target, undefined.seed,
                                undefined.institution)
        ),
        source, "the (target, seed, institution) of each",
    )
    val = ceilings[(ceilings.eval_split == "val")
                   & (ceilings.test_subset == "all")]
    starved = val[val.n_oracle_reachable == 0]
    checker.check(
        "institution-cells whose validation oracle reaches no campaign",
        "t100_s0/0,t100_s2/2",
        ",".join(
            f"{cellname(t, sd)}/{int(i)}"
            for t, sd, i in zip(starved.visibility_target, starved.seed,
                                starved.institution)
        ),
        source,
        "val n_oracle_reachable == 0 over all 96 institution-cells: this SET "
        "must equal the excluded set, or an exclusion has some other cause",
    )
    checker.check(
        "both exclusions sit at the top of the grid", 2,
        int((undefined.rejected_tau == 0.9999999).sum()), source,
        "rejected_tau, the tau best_tau's tie-break returned",
    )
    reasons = sorted(set(undefined.undefined_reason
                         .astype(object).fillna("(no reason given)")
                         .astype(str)))
    checker.check("both exclusions give the same reason", 1, len(reasons),
                  source, "the distinct undefined_reason values on the two rows")
    checker.check(
        "the exclusion reason is the validation-ceiling one",
        "no campaign is reachable on validation for this institution, so no "
        "threshold is selectable by any rule",
        reasons[0], source, "the undefined_reason text itself",
    )
    checker.check(
        "no reason anywhere claims the optimum lies beyond the grid", 0,
        int(summary.undefined_reason.astype(object).fillna("").astype(str)
            .str.contains("beyond", case=False, na=False).sum()),
        source, "every undefined_reason in the 8,064 summary rows",
    )
    edges = meta["tau_at_grid_edge"]
    checker.check("report edge taus", 3, len(edges), source,
                  "tau_at_grid_edge in the report JSON - the exit-3 evidence")
    checker.check(
        "report edge taus, high and low", "high:2,low:1",
        "high:%d,low:%d" % (sum(e["edge"] == "high" for e in edges),
                            sum(e["edge"] == "low" for e in edges)),
        source, "a high edge is excluded and named, a low edge is kept",
    )
    low = [e for e in edges if e["edge"] == "low"]
    kept = f1[(f1.visibility_target == low[0]["visibility_target"])
              & (f1.seed == low[0]["seed"])
              & (f1.institution == low[0]["institution"])]
    checker.check(
        "the low-edge institution is KEPT, not excluded", "True",
        str(bool(istrue(kept.defined).iloc[0])), source,
        "the 2026-11-16 record-and-flag policy, on the one cell it fired on",
    )

    # --- 4. the degeneracy count each cell publishes ---------------------
    # This is the 2026-11-18 near-miss. The count is taken over the PANEL -
    # every institution in the cell - not over the institutions that kept an
    # F1 point. Reinstating the bug means a reloaded cell keeping the
    # denominator its own session counted over: t100_s2 at 1 of 7 beside
    # C3's own cells at 2 of 8, in one report, with nothing saying so.
    published = []
    for key, rows in pd.concat([pooled, union]).groupby(cell):
        published.append(
            (key, sorted(set(zip(rows.n_f1_degenerate, rows.n_institutions))))
        )
    checker.check(
        "every cell publishes ONE degeneracy denominator", 0,
        sum(1 for _, pairs in published if len(pairs) != 1), source,
        "the distinct (n_f1_degenerate, n_institutions) pairs per cell over "
        "all 504 pooled and 1,008 union rows",
    )
    counts = {
        cellname(t, sd): "%d of %d" % (int(pairs[0][0]), int(pairs[0][1]))
        for (t, sd), pairs in published if len(pairs) == 1
    }
    checker.check(
        "t100_s2 publishes the panel denominator", "2 of 8",
        counts.get("t100_s2"), source,
        "the cell the near-miss was about: it shipped 1 of 7",
    )
    checker.check("t100_s0 publishes", "2 of 8", counts.get("t100_s0"), source,
                  "two degenerate curves, one of them excluded")
    checker.check("t100_s1 publishes", "1 of 8", counts.get("t100_s1"), source,
                  "one degenerate curve, kept at the low edge")
    checker.check(
        "cells publishing 0 of 8", 9,
        sum(1 for v in counts.values() if v == "0 of 8"), source,
        "every cell at targets 0.75, 0.50 and 0.25",
    )
    both = pd.concat([pooled, union])
    checker.check("rows missing the panel size", 0,
                  int(both.n_institutions.isna().sum()), source,
                  "n_institutions on all 1,512 pooled and union rows")
    checker.check(
        "the panel is one size on every row", 1,
        int(both.n_institutions.nunique()), source,
        "K = 8 is the panel in every cell, degenerate or not",
    )
    checker.check(
        "the published fraction equals count / panel", 0,
        int(len(both[(both.n_f1_degenerate / both.n_institutions
                      - both.f1_degenerate_fraction).abs() > 1e-9])),
        source, "f1_degenerate_fraction against its own two numerators",
    )
    checker.check(
        "the degeneracy epsilon on every row", 0.01,
        float(both.f1_degenerate_epsilon.dropna().unique()[0]), source,
        "fixed 2026-11-16 before any cell ran under the policy",
    )
    checker.check(
        "degenerate F1 curves across the twelve cells", 5,
        int(istrue(f1.f1_degenerate).sum()), source,
        "2 + 1 + 2 at target 1.0 and none anywhere else",
    )
    checker.check(
        "institution-cells with no f1_best_value", 0,
        int(f1.f1_best_value.isna().sum()), source,
        "what the per-row backfill gate is for, over all 96",
    )

    # --- 5. the report's own prose, figure by figure ---------------------
    how = "the committed rows the report was written from"
    training = REFERENCE / "train_isolated.csv"
    wins = None
    if training.exists():
        tr = pd.read_csv(training)
        wins, pos, nrows = 0, [], []
        for _, g in tr.groupby(cell):
            g = g.set_index("institution")
            wins += int(g.n_positive.idxmax() == 0)
            pos.append(g.loc[0, "n_positive"] / g.n_positive.mean())
            nrows.append(g.loc[0, "n_rows"] / g.n_rows.mean())
        checker.check(
            "prose: institution 0 holds the most training positives, in cells",
            12, wins, "docs/reference/train_isolated.csv",
            "the argmax of n_positive in each of the twelve cells",
        )
        checker.check(
            "prose: institution 0's positives, against the panel mean", 1.44,
            sum(pos) / len(pos), "docs/reference/train_isolated.csv",
            "'44% above the cross-institution mean'", tol=5e-3,
        )
        checker.check(
            "prose: institution 0's rows, against the panel mean", 1.02,
            sum(nrows) / len(nrows), "docs/reference/train_isolated.csv",
            "'on 2% more rows'", tol=5e-3,
        )

    def pooled_f1(target, seed, split):
        row = pooled[(pooled.visibility_target == target)
                     & (pooled.seed == seed)
                     & (pooled.operating_point == "f1")
                     & (pooled.eval_split == split)
                     & (pooled.test_subset == "all")
                     & (pooled.metric == "campaign_recall")]
        return (float(row.mean_over_all_institutions.iloc[0]),
                int(row.n_institutions_in_mean.iloc[0]))

    # the exclusion-direction derivation, for BOTH excluded cells: the mean
    # as published, and the mean the excluded institution would produce if it
    # entered at recall 0. Until 2026-11-28 the report stated only t100_s2's.
    for seed, rows in (
        (2, (("test", 0.0944, 0.0826), ("val", 0.0824, 0.0721),
             ("stress", 0.0583, 0.0510))),
        (0, (("test", 0.0663, 0.0580), ("val", 0.0659, 0.0577),
             ("stress", 0.0395, 0.0345))),
    ):
        for split, published_mean, with_zero in rows:
            mean, n = pooled_f1(1.0, seed, split)
            checker.check(f"prose: t100_s{seed} F1 mean on {split}",
                          published_mean, mean, source, how, tol=5e-3)
            checker.check(
                f"prose: t100_s{seed} F1 mean on {split}, excluded zero entered",
                with_zero, mean * n / (n + 1), source,
                "the 7/8 scaling the prose derives it by", tol=5e-3,
            )
        drops = sorted({
            round(100 * (1 - n / (n + 1)), 4)
            for n in (pooled_f1(1.0, seed, sp)[1]
                      for sp in ("test", "val", "stress"))
        })
        checker.check(
            f"prose: t100_s{seed} is 12.5% relative on EVERY split", "12.5",
            ",".join(str(d) for d in drops), source,
            "one value across the three splits, or it is not 'every split'",
        )
        checker.check(f"prose: t100_s{seed}'s F1 mean is over 7 of 8", 7,
                      pooled_f1(1.0, seed, "test")[1], source,
                      "n_institutions_in_mean")
    over_seven = pooled[(pooled.operating_point == "f1")
                        & (pooled.n_institutions_in_mean != 8)]
    checker.check(
        "prose: exactly two cells have an F1 mean over fewer than 8",
        "t100_s0,t100_s2",
        ",".join(sorted({cellname(t, sd) for t, sd in
                         zip(over_seven.visibility_target, over_seven.seed)})),
        source, "the two the report now derives the direction for",
    )
    # the hub observation the report makes about t100_s0's excluded institution
    if training.exists():
        checker.check(
            "prose: the institution excluded at t100_s0 IS the hub", 12, wins,
            "docs/reference/train_isolated.csv",
            "institution 0 holds the most training positives in every cell, "
            "so this exclusion is not a data-poverty case",
        )
        checker.check(
            "prose: and its validation oracle still reached no campaign", 0,
            int(val[(val.visibility_target == 1.0) & (val.seed == 0)
                    & (val.institution == 0)].n_oracle_reachable.iloc[0]),
            source,
            "the best-resourced institution in the panel, unreachable anyway",
        )
    budgets = taus[(taus.visibility_target == 1.0) & (taus.seed == 2)
                   & (taus.institution == 2) & (taus.operating_point != "f1")]
    checker.check(
        "prose: the excluded institution is IN all six budget points", 6,
        int(istrue(budgets.defined).sum()), source,
        "a budget constraint needs no reachable validation campaign",
    )
    t10 = summary[(summary.visibility_target == 1.0) & (summary.seed == 2)
                  & (summary.operating_point == "total_10")
                  & (summary.eval_split == "test")
                  & (summary.test_subset == "all")]
    ranked = list(t10.sort_values("campaign_recall", ascending=False).institution)
    checker.check(
        "prose: at total_10 on test the excluded institution ranks", 2,
        int(ranked.index(2) + 1), source, "'the second best of the eight'",
    )
    for target, seed, institution, claimed in (
        (1.0, 2, 1, 0.05), (1.0, 0, 3, 0.1), (1.0, 1, 4, 0.1),
    ):
        row = f1[(f1.visibility_target == target) & (f1.seed == seed)
                 & (f1.institution == institution)]
        checker.check(
            f"prose: the permissive F1 tau at {cellname(target, seed)} "
            f"institution {institution}",
            claimed, float(row.tau.iloc[0]), source,
            "a nearly flat validation curve, so the F1 rule takes the floor",
        )

    # the union's price per target: the claim that the F1 point is not
    # comparable across targets is a claim about these twelve numbers
    uf1 = union[(union.operating_point == "f1")
                & (union.eval_split == "test")
                & (union.test_subset == "all")]
    cost = uf1.groupby("visibility_target").summed_false_alarms_per_day
    for target, lo, hi in ((1.0, 1321.47, 2119.37), (0.75, 38.95, 74.53),
                           (0.5, 61.05, 86.74), (0.25, 53.26, 252.63)):
        g = cost.get_group(target)
        checker.check(f"prose: union F1 cost/day at target {target}, cheapest",
                      lo, float(g.min()), source, how)
        checker.check(f"prose: union F1 cost/day at target {target}, dearest",
                      hi, float(g.max()), source, how)
    quiet = uf1[uf1.visibility_target.isin([0.75, 0.5])] \
        .summed_false_alarms_per_day
    others = uf1[uf1.visibility_target != 1.0].summed_false_alarms_per_day
    at_100 = cost.get_group(1.0)
    t100_s2_cost = float(uf1[(uf1.visibility_target == 1.0)
                             & (uf1.seed == 2)]
                         .summed_false_alarms_per_day.iloc[0])
    # the factor the prose states, over all four targets. Until 2026-11-28 it
    # read 24-54 against the one target-1.0 cell, with 0.25 missing entirely.
    checker.check(
        "prose: the factor over all four targets, low", 5.2,
        float(at_100.min() / others.max()), source,
        "the cheapest target-1.0 cell over the dearest cell elsewhere",
        tol=1e-2,
    )
    checker.check(
        "prose: the factor over all four targets, high", 54.4,
        float(at_100.max() / others.min()), source,
        "the dearest target-1.0 cell over the cheapest cell elsewhere",
        tol=1e-2,
    )
    checker.check(
        "prose: union recall sits in one band at every target", "0.45-0.70",
        "%.2f-%.2f" % (uf1.campaign_recall.min(), uf1.campaign_recall.max()),
        source, "which is why the recall column looks comparable and is not",
    )
    # the within-target spreads, the stronger form of the same claim
    for target, claimed in ((0.25, 4.7), (0.75, 1.9), (1.0, 1.6)):
        g = cost.get_group(target)
        checker.check(
            f"prose: the price spread WITHIN target {target}", claimed,
            float(g.max() / g.min()), source,
            "no single number stands for a target's cost", tol=2e-2,
        )
    checker.check(
        "prose: t025_s0 is the dear cell inside target 0.25", 252.63,
        float(uf1[(uf1.visibility_target == 0.25)
                  & (uf1.seed == 0)].summed_false_alarms_per_day.iloc[0]),
        source, "the outlier the prose names",
    )
    checker.check(
        "prose: and t025_s2 the cheap one", 53.26,
        float(uf1[(uf1.visibility_target == 0.25)
                  & (uf1.seed == 2)].summed_false_alarms_per_day.iloc[0]),
        source, "the other end of that 4.7x range",
    )
    checker.text(
        "the report states the cost at all FOUR targets, not two",
        "| 0.25 | 53.3 | 252.6 |", source,
        "target 0.25 was missing from the prose until 2026-11-28",
        haystack=report,
    )
    checker.text(
        "the report derives the direction for BOTH exclusions",
        "on `t100_s0`, institution 0 is out on the same rule", source,
        "only t100_s2's was stated until 2026-11-28", haystack=report,
    )
    checker.text(
        "the report says the excluded hub is not a data-poverty case",
        "is not a data-poverty case", source,
        "institution 0 holds the most training positives in 12 of 12 cells",
        haystack=report,
    )
    members = summary[(summary.visibility_target == 1.0) & (summary.seed == 2)
                      & (summary.operating_point == "f1")
                      & (summary.eval_split == "test")
                      & (summary.test_subset == "all")]
    flood = float(members[members.institution == 1].false_alarms_per_day.iloc[0])
    total = float(members.false_alarms_per_day.sum())
    checker.check("prose: institution 1's own alarms a day", 1956.0, flood,
                  source, how)
    checker.check("prose: the union's summed alarms a day", 2119.4, total,
                  source, "the sum of the eight members' rates")
    checker.check("prose: institution 1's share of the flood", 0.92,
                  flood / total, source, "1,956.0 of 2,119.4", tol=5e-3)
    checker.check(
        "the union's summed rate IS the sum of its members", total,
        t100_s2_cost, source,
        "summed_false_alarms_per_day against the eight summary rows",
    )
    utotal = union[(union.operating_point == "total_10")
                   & (union.eval_split == "test")
                   & (union.test_subset == "all")].summed_false_alarms_per_day
    checker.check(
        "the volume-matched point IS volume-matched, over all twelve cells",
        "1.7-4.0", "%.1f-%.1f" % (utotal.min(), utotal.max()), source,
        "total_10 is the point a cross-target reading may be taken at",
    )
    checker.check(
        "the union ceiling, one value over all twelve cells", 0.8928571,
        float(uf1.oracle_recall.unique()[0])
        if uf1.oracle_recall.nunique() == 1 else None,
        source, "50 of 56, at every target in the frozen scope",
    )
    evaluated = [c["seconds"] for c in meta["cells"] if c.get("seconds")]
    checker.check("report cells C3 evaluated itself", 3, len(evaluated), source,
                  "the cells carrying a seconds field: the three 0.25 ones")
    checker.check("C3's own evaluation, hours", 2.22, sum(evaluated) / 3600,
                  source, "2,720.0 + 2,634.4 + 2,634.7 seconds", tol=5e-3)

    # --- 6. three rules the report states, which it must not drop --------
    checker.text(
        "the report states the F1 point's price beside it",
        "A union F1 number is never\nquoted without its realised false-alarm "
        "rate", source,
        "the rule is in the generated report, not only in the README",
        haystack=report,
    )
    checker.text(
        "the report forbids a cross-target reading at the F1 point",
        "cross-target reading of union recall at the F1 point is confounded\n"
        "by cost", source, "the second of the two consequences",
        haystack=report,
    )
    checker.text(
        "the report keeps the primary points as designated",
        "**Which points are primary does not change.**", source,
        "re-designating on the strength of a result is the post-hoc move the "
        "pre-registration exists to prevent",
        haystack=report,
    )


def session_d1(checker: Checker) -> None:
    """D1's six fedavg cells, re-derived from the committed artifacts.

    Every figure here is read out of `docs/reference/phase4_fedavg_d1.*` and,
    where it is a comparison, out of 4.1's committed files beside it - never
    off the session log, which is what reported them in the first place.

    These are **six cells of 4.2, not a 4.2 result**: no 4.2 - 4.1 difference
    is computed anywhere in this section, and none exists until
    `compare-conditions` runs in D2. The ceiling comparison is not a
    difference in a metric - it is the check that the two arms saw the same
    thing, which is a precondition for any later difference.
    """
    stem = "phase4_fedavg_d1"
    source = f"docs/reference/{stem}_*"
    report_path = REFERENCE / f"{stem}.json"
    if not report_path.exists():
        checker.skip("session D1", "all", source, "file missing")
        return

    report = json.loads(report_path.read_text(encoding="utf-8"))
    inst = pd.read_csv(REFERENCE / f"{stem}_institutions.csv")
    iso_inst = pd.read_csv(REFERENCE / "phase4_isolated_institutions.csv")
    how = "D1's own report and institution rows"

    # --- scope -----------------------------------------------------------
    checker.check("D1 cells evaluated", 6, len(report["cells"]), source, how)
    checker.check(
        "D1 targets", [1.0, 0.75], report["targets"], source,
        "the session cut is at the target boundary, so a third target here "
        "would mean D2's six cells are not the remaining six")
    checker.check("D1 seeds", [0, 1, 2], report["seeds"], source, how)
    checker.check("D1 lookback", 48, report["lookback_h"], source, how)
    checker.check(
        "D1 institution-cells", 48, len(inst), source,
        "2 targets x 3 seeds x 8 institutions")
    checker.check(
        "D1 boosters retrained", 0.0, float(inst.train_seconds.sum()), source,
        "4.2 reuses session A's boosters and trains nothing; a non-zero sum "
        "here would mean the arm is not the one the stage specifies")

    # --- the ceilings: the precondition, not a difference ----------------
    ceil = pd.read_csv(REFERENCE / f"{stem}_ceilings.csv")
    iso_ceil = pd.read_csv(REFERENCE / "phase4_isolated_ceilings.csv")
    keys = ["visibility_target", "seed", "institution", "eval_split",
            "test_subset"]
    merged = ceil.merge(iso_ceil, on=keys, suffixes=("_f", "_i"))
    checker.check(
        "D1 ceiling rows", 576, len(ceil), source,
        "6 cells x 8 institutions x 12 (eval_split, test_subset) slices")
    checker.check(
        "D1 ceiling rows that pair 1:1 with 4.1's", 576, len(merged), source,
        "an unmatched row either side would mean the arms are not over the "
        "same cells, which stops the comparison before any metric is read")
    moved = sum(
        int((merged[f"{c}_f"].fillna(-1) != merged[f"{c}_i"].fillna(-1)).sum())
        for c in ("oracle_recall", "n_oracle_reachable", "tier")
    )
    checker.check(
        "D1 ceiling rows where anything moved", 0, moved, source,
        "oracle_recall, n_oracle_reachable and tier across all 576; the only "
        "column that differs is `condition`, by construction. This is the "
        "measurable form of 'averaging scores cannot change what an "
        "institution can see'")

    # --- the exclusion set, which must be 4.1's -------------------------
    edges = report["tau_at_grid_edge"]
    checker.check("D1 grid-edge taus", 2, len(edges), source, how)
    checker.check(
        "D1 grid-edge cells and institutions", [(1.0, 0, 0), (1.0, 2, 2)],
        sorted((e["visibility_target"], e["seed"], e["institution"])
               for e in edges), source,
        "t100_s0 institution 0 and t100_s2 institution 2 - 4.1's own "
        "exclusion set, arrived at independently from averaged scores")
    checker.check(
        "D1 grid-edge taus are all at the high edge", ["high"],
        sorted({e["edge"] for e in edges}), source,
        "a LOW edge would be the 2026-11-16 recording policy instead, which "
        "keeps and flags the cell rather than excluding it")
    excluded = inst[inst.tau_at_grid_edge.astype(str).str.lower().eq("true")]
    checker.check(
        "D1 excluded institution-cells", 2, len(excluded), source,
        "the institutions file must agree with the report's own list")
    checker.check(
        "D1 excluded taus", [0.9999999],
        sorted({round(float(t), 7) for t in excluded.tau_f1}), source,
        "the grid's top point; 1.0 is not in the grid")
    checker.check(
        "D1 excluded f1_best_value", 0.0,
        float(excluded.f1_best_value.max()), source,
        "a zero validation ceiling, which is the exclusion REASON and not "
        "merely a tau at an edge")

    # --- degeneracy, against 4.1's own count ----------------------------
    def degenerate(frame, target):
        at = frame[frame.visibility_target == target]
        flagged = at[at.f1_degenerate.astype(str).str.lower().eq("true")]
        return [int((flagged.seed == seed).sum()) for seed in (0, 1, 2)]

    checker.check(
        "D1 degenerate curves at target 1.0, per seed", [1, 1, 2],
        degenerate(inst, 1.0), source,
        "of eight institutions in each cell")
    checker.check(
        "4.1's degenerate curves at target 1.0, per seed", [2, 1, 2],
        degenerate(iso_inst, 1.0), "docs/reference/phase4_isolated_*",
        "the arm D1 is read against; the difference is one institution in "
        "one cell")
    checker.check(
        "D1 degenerate curves at target 0.75", [0, 0, 0],
        degenerate(inst, 0.75), source,
        "the degenerate regime is target 1.0 only, as 4.1 measured")
    checker.check(
        "4.1's degenerate curves at target 0.75", [0, 0, 0],
        degenerate(iso_inst, 0.75), "docs/reference/phase4_isolated_*",
        "unchanged between the arms")

    def cell(frame, target, seed, institution, column):
        row = frame[(frame.visibility_target == target)
                    & (frame.seed == seed)
                    & (frame.institution == institution)]
        return float(row[column].iloc[0])

    checker.check(
        "t100_s0 institution 3's tau in 4.1", 0.1,
        cell(iso_inst, 1.0, 0, 3, "tau_f1"),
        "docs/reference/phase4_isolated_*",
        "the grid's second point, and the cell 4.1 flagged degenerate")
    checker.check(
        "t100_s0 institution 3's tau under fedavg", 0.6,
        cell(inst, 1.0, 0, 3, "tau_f1"), source,
        "the one institution whose degeneracy cleared; its curve now has a "
        "maximum away from the grid floor")
    checker.check(
        "t100_s0 institution 3's f1_best_value in 4.1", 0.0025338,
        cell(iso_inst, 1.0, 0, 3, "f1_best_value"),
        "docs/reference/phase4_isolated_*", "flat to within the epsilon",
        tol=5e-4)
    checker.check(
        "t100_s0 institution 3's f1_best_value under fedavg", 0.0451128,
        cell(inst, 1.0, 0, 3, "f1_best_value"), source,
        "17.8x 4.1's, which is why the curve is no longer degenerate",
        tol=5e-4)

    # --- the selected taus ----------------------------------------------
    checker.check(
        "D1's lowest selected tau", 0.4, float(inst.tau_f1.min()), source,
        "so the grid floor 0.05 and its second point 0.1 are never chosen "
        "in 4.2's first six cells")
    checker.check(
        "D1 institution-cells with a tau below 0.4", 0,
        int((inst.tau_f1 < 0.4).sum()), source,
        "the low-edge recording policy therefore has nothing to record here")

    # --- the panel denominators, where the claim needed correcting -------
    pooled = pd.read_csv(REFERENCE / f"{stem}_pooled.csv")
    iso_pooled = pd.read_csv(REFERENCE / "phase4_isolated_pooled.csv")
    iso_pooled = iso_pooled[iso_pooled.visibility_target.isin([1.0, 0.75])]
    raw = pooled[(pooled.metric == "campaign_recall")
                 & (pooled.operating_point != "f1")]
    checker.check(
        "D1 budget rows of raw campaign recall", 108, len(raw), source,
        "6 cells x 6 budget points x 3 splits")
    checker.check(
        "D1 budget rows of raw recall NOT over all eight institutions", 0,
        int((raw.n_institutions_in_mean != 8).sum()), source,
        "'eight institutions in every budget mean' holds here and on every "
        "split")
    rel = pooled[(pooled.metric == "recall_relative_to_own_ceiling")
                 & (pooled.operating_point != "f1")]
    short = rel[rel.n_institutions_in_mean != 8]
    checker.check(
        "D1 budget rows of RELATIVE recall over seven institutions", 12,
        len(short), source,
        "the correction to that claim: the relative metric is undefined "
        "where an institution's own ceiling is 0, so the mean is over seven")
    checker.check(
        "the cells and split those twelve rows come from",
        [(1.0, 0, "val"), (1.0, 2, "val")],
        sorted(set(zip(short.visibility_target, short.seed,
                       short.eval_split))), source,
        "val only, and the same two institution-cells as the F1 exclusions - "
        "a zero VALIDATION ceiling, which is why test and stress are "
        "unaffected")
    iso_rel = iso_pooled[
        (iso_pooled.metric == "recall_relative_to_own_ceiling")
        & (iso_pooled.operating_point != "f1")]
    checker.check(
        "4.1's identical rows over seven institutions", 12,
        int((iso_rel.n_institutions_in_mean != 8).sum()),
        "docs/reference/phase4_isolated_*",
        "so this is INHERITED from the visibility assignment, not something "
        "4.2 introduced - the two arms' panel denominators agree row for row")

    # --- the runtime, which is where the 1% sample did not transfer ------
    # D1 is the first session to record full-data per-cell WALL clocks
    # beside its own eval_seconds, so it settles two cross-scale borrows at
    # once: one held and one did not.
    wall = {(c["target"], c["seed"]): float(c["seconds"])
            for c in report["cells"]}
    fed_eval = inst.groupby(["visibility_target", "seed"]).eval_seconds.sum()
    iso_eval = iso_inst.groupby(
        ["visibility_target", "seed"]).eval_seconds.sum()
    d1_cells = [(1.0, 0), (1.0, 1), (1.0, 2), (0.75, 0), (0.75, 1), (0.75, 2)]
    d2_cells = [(0.5, 0), (0.5, 1), (0.5, 2),
                (0.25, 0), (0.25, 1), (0.25, 2)]
    fed_total = sum(float(fed_eval[k]) for k in d1_cells)
    iso_total = sum(float(iso_eval[k]) for k in d1_cells)
    wall_total = sum(wall[k] for k in d1_cells)
    ratios = [float(fed_eval[k]) / float(iso_eval[k]) for k in d1_cells]
    per_cell = [wall[k] / float(fed_eval[k]) for k in d1_cells]
    runtime = "D1's cell seconds and both arms' eval_seconds"

    checker.check(
        "D1's six cells, summed eval_seconds", 21639.6, fed_total, source,
        runtime)
    checker.check(
        "4.1's same six cells, summed eval_seconds", 15090.1, iso_total,
        "docs/reference/phase4_isolated_institutions.csv", runtime)
    checker.check(
        "D1's six cells, summed WALL seconds", 23017.0, wall_total, source,
        "the `seconds` field of each cell - the first full-data per-cell "
        "wall clock this project has recorded")
    checker.check(
        "D1's six cells in hours of wall clock", 6.394, wall_total / 3600,
        source, "against a planned 4.2-5.1 h, which is the FALLBACK column's "
        "range and not the fast one")
    checker.check(
        "fedavg / isolated, lowest cell", 1.302, min(ratios), source,
        "t100_s2, whose 4.1 cell was the dearest of the six")
    checker.check(
        "fedavg / isolated, highest cell", 1.528, max(ratios), source,
        "t075_s2")
    checker.check(
        "fedavg / isolated, aggregate over the six", 1.434,
        fed_total / iso_total, source,
        "the figure the 1% sample put at 1.03-1.12, mean 1.09")
    checker.check(
        "how far the sample understated it", 1.316,
        (fed_total / iso_total) / 1.09, source,
        "the aggregate against the sample's mean; 1.16-1.48x at the ends. "
        "This is the miss, and it is the second runtime figure from the dry "
        "run to be corrected after the fact")

    # the OTHER borrow from the same dry run, which held
    sample = _cell_wall_ratios()
    checker.check(
        "wall / eval on full data, aggregate", 1.0636, wall_total / fed_total,
        source, "six full-data cells; the sample's four pairs give "
        "1.058-1.074")
    checker.check(
        "wall / eval on full data, lowest cell", 1.0626, min(per_cell),
        source, runtime)
    checker.check(
        "wall / eval on full data, highest cell", 1.0651, max(per_cell),
        source, runtime)
    checker.check(
        "the full-data wall/eval sits INSIDE the sample's range", True,
        bool(sample) and min(sample) <= wall_total / fed_total <= max(sample),
        "docs/reference/phase4_chain_sample_wall_calibration.csv",
        "a ratio between two clocks on the same code path transferred, where "
        "the ratio between two different amounts of work did not - which is "
        "the distinction any later estimate has to carry")

    # --- D2's estimate, re-derived from the above -----------------------
    d2_iso = sum(float(iso_eval[k]) for k in d2_cells)
    aggregate_we = wall_total / fed_total
    checker.check(
        "4.1's eval sums for D2's six cells", 14448.6, d2_iso,
        "docs/reference/phase4_isolated_institutions.csv",
        "targets 0.50 and 0.25, which is what D2 evaluates")
    checker.check(
        "how much cheaper those six are in 4.1", -4.3,
        round(100 * (d2_iso / iso_total - 1), 1),
        "docs/reference/phase4_isolated_institutions.csv",
        "per cent against the six D1 ran, so the ratio is applied to the "
        "right baseline rather than to D1's")
    checker.check(
        "D2's six cells, low end in hours of wall clock", 5.559,
        d2_iso * min(ratios) * aggregate_we / 3600, source,
        "4.1's sums for those cells x the measured ratio x the measured "
        "wall/eval")
    checker.check(
        "D2's six cells, high end in hours of wall clock", 6.521,
        d2_iso * max(ratios) * aggregate_we / 3600, source, "the same")
    checker.check(
        "the direct cross-check, D1's own per-cell wall x6, low", 6.296,
        6 * min(wall[k] for k in d1_cells) / 3600, source,
        "usable because fedavg's per-cell cost barely moves with the target")
    checker.check(
        "the direct cross-check, D1's own per-cell wall x6, high", 6.474,
        6 * max(wall[k] for k in d1_cells) / 3600, source, "the same")
    checker.check(
        "fedavg's per-cell eval spread across D1's two targets", 1.5,
        round(100 * (max(float(fed_eval[k]) for k in d1_cells)
                     / min(float(fed_eval[k]) for k in d1_cells) - 1) / 2, 1),
        source,
        "plus or minus, per cent, rounded as the README quotes it: "
        "averaging eight boosters dominates, so the target barely moves "
        "the cost")
    checker.check(
        "4.1's, for contrast", 7.2,
        round(100 * (max(float(iso_eval[k]) for k in d1_cells)
                     / min(float(iso_eval[k]) for k in d1_cells) - 1) / 2, 1),
        "docs/reference/phase4_isolated_institutions.csv",
        "plus or minus, per cent - five times fedavg's spread, which is why "
        "the direct estimator is the sounder of the two")
    checker.check(
        "D2's margin on the 12 h limit, lowest", 4.98,
        12 - (d2_iso * max(ratios) * aggregate_we / 3600 + 0.5), source,
        "the high end plus 0.5 h for pre-flight, the twelve-cell assembly "
        "and compare-conditions; thinner than the ~6.5-7.5 h the fast plan "
        "assumed, and nowhere near binding")
    checker.check(
        "the fallback INDICATION, six cells at the sample's ~1.45x", 9.25,
        wall_total * (1.49 / 1.03) / 3600, source,
        "an indication and NOT a budget: it borrows the sample's own "
        "fast -> fallback multiplier, which is the same kind of cross-scale "
        "borrow that just failed. It leaves ~2.2 h inside the limit against "
        "the ~4.5 h recorded on 2026-11-29")

    # the assembly step's only evidence, which bounds D2's overhead
    iso_report = REFERENCE / "phase4_isolated.json"
    if iso_report.exists():
        own = [c for c in json.loads(
            iso_report.read_text(encoding="utf-8")).get("cells", [])
            if c.get("target") == 0.25]
        checker.check(
            "C3's own three cells, summed seconds", 7989.1,
            sum(float(c["seconds"]) for c in own),
            "docs/reference/phase4_isolated.json",
            "of a session reported at ~2.25 h INCLUDING the pipeline build, "
            "so the build plus a twelve-cell assembly is ~111 s - which is "
            "what bounds D2's non-cell overhead at under half an hour")



def control_group(checker: Checker) -> None:
    """Stage 4.5, the topology control group: every figure, re-derived.

    The analysis itself is `backend/scripts/control_group.py`, which reads
    committed per-campaign outcomes and writes
    `phase4_control_group.{csv,json}`. This section re-derives its figures
    from the SAME source rows independently of that script, so a bug in it
    shows up here rather than being carried into the write-up.

    The verdict is the pre-registered one and nothing else: (A) is not met at
    any point on any split in either metric.
    """
    report_path = REFERENCE / "phase4_control_group.json"
    if not report_path.exists():
        checker.skip("stage 4.5", "all",
                     "docs/reference/phase4_control_group.json",
                     "file missing")
        return
    report = json.loads(report_path.read_text(encoding="utf-8"))
    rows = pd.read_csv(REFERENCE / "phase4_control_group.csv")
    source = "docs/reference/phase4_control_group.json"
    rsrc = "docs/reference/phase4_control_group.csv"

    # --- the analysis takes no seed, and says why ----------------------
    checker.check(
        "stage 4.5 declares no seed, with its reason", True,
        report["seed"] is None and "no stochastic step" in report["seed_note"],
        source,
        "every random step in this project takes an explicit seed; this one "
        "has none because it has no random step, which is stated rather than "
        "left as an absence")

    # --- THE PER-GROUP CEILING, re-derived from Phase 3's breakdown ----
    breakdown = pd.DataFrame(json.loads(
        (REFERENCE / "evaluate_scorers.json").read_text(encoding="utf-8")
    )["oracle_breakdown"])
    g = breakdown[(breakdown.lookback_h == 48)
                  & (breakdown.attribute == "group")]
    overall = pd.read_csv(REFERENCE / "evaluate_scorers.csv")
    osrc = "docs/reference/evaluate_scorers.json (oracle_breakdown)"
    for split, treat, ctrl in (("test", 30 / 36, 20 / 20),
                               ("stress", 26 / 40, 30 / 36),
                               ("val", 14 / 19, 6 / 7)):
        table = g[g.split == split].set_index("value")
        checker.check(
            f"{split}: the treatment group's oracle ceiling", treat,
            float(table.n_detected["fragmentable"]
                  / table.n_campaigns["fragmentable"]), osrc,
            "the oracle's reach among `fragmentable` campaigns at L=48 - "
            "available at zero compute, which is why the DiD is reported "
            "ceiling-normalised as well as raw")
        # `unfragmentable` has no campaigns on val, so .get - the first
        # version indexed it directly and the section raised on val.
        n = float(sum(table.n_campaigns.get(m, 0)
                      for m in ("hub", "unfragmentable")))
        d = float(sum(table.n_detected.get(m, 0)
                      for m in ("hub", "unfragmentable")))
        checker.check(
            f"{split}: the control group's oracle ceiling", ctrl, d / n, osrc,
            "hub + unfragmentable, the frozen control group")
        checker.check(
            f"{split}: the control group is MORE reachable than the treatment",
            True, d / n > float(table.n_detected["fragmentable"]
                                / table.n_campaigns["fragmentable"]), osrc,
            "so the control has more headroom for a raw gap and the DiD is "
            "biased DOWNWARD - the direction recorded before the analysis ran")
        # the reconciliation that makes this the phase's own oracle
        committed = overall[(overall.scorer == "oracle")
                            & (overall.lookback_h == 48)
                            & (overall.split == split)
                            & (overall.test_subset == "all")]
        total_d = float(sum(table.n_detected.get(m, 0) for m in
                            ("fragmentable", "hub", "unfragmentable")))
        checker.check(
            f"{split}: the per-group counts reconcile with the overall ceiling",
            float(committed.n_detected.iloc[0]), total_d,
            "docs/reference/evaluate_scorers.csv",
            "a mismatch would mean the breakdown is not the oracle every "
            "other figure in the phase is measured against")

    # --- THE GAPS, re-derived from the per-campaign rows ---------------
    cols = ["visibility_target", "seed", "operating_point", "eval_split",
            "campaign_id", "group", "detected"]
    cen = pd.read_csv(REFERENCE / "phase4_centralized_outcomes.csv",
                      usecols=cols)
    iso = pd.read_csv(REFERENCE / "phase4_isolated_outcomes.csv",
                      low_memory=False, usecols=cols + ["tier"])
    union = iso[iso.tier == "union"]
    MEMBERS = {"treatment": ("fragmentable",),
               "control": ("hub", "unfragmentable")}
    CELL = ["visibility_target", "seed", "operating_point", "eval_split"]
    osrc2 = ("docs/reference/phase4_{centralized,isolated}_outcomes.csv, "
             "per campaign")

    def gap(split, point, label):
        out = []
        for frame in (cen, union):
            k = frame[(frame.eval_split == split)
                      & (frame.operating_point == point)
                      & (frame.group.isin(MEMBERS[label]))]
            out.append(k.groupby(CELL).detected.mean())
        paired = pd.concat(out, axis=1, join="inner")
        return paired.iloc[:, 0] - paired.iloc[:, 1]

    #: Cells agreeing with the mean's sign, of twelve, as measured.
    SIGN_COUNTS = {
        ("test", "total_10", "treatment"): 12,
        ("test", "total_10", "control"): 12,
        ("test", "f1", "treatment"): 10,
        ("test", "f1", "control"): 12,
        ("test", "per_inst_10", "treatment"): 10,
        ("test", "per_inst_10", "control"): 12,
        ("stress", "total_10", "treatment"): 12,
        ("stress", "total_10", "control"): 12,
    }
    for split, point, label, claimed in (
        ("test", "total_10", "treatment", 0.2176),
        ("test", "total_10", "control", 0.3792),
        ("test", "f1", "treatment", 0.1042),
        ("test", "f1", "control", 0.1875),
        ("test", "per_inst_10", "treatment", 0.0625),
        ("test", "per_inst_10", "control", 0.1875),
        ("stress", "total_10", "treatment", 0.1812),
        ("stress", "total_10", "control", 0.2917),
    ):
        series = gap(split, point, label)
        checker.check(
            f"{split}/{point}: the {label} group's raw gap", claimed,
            float(series.mean()), osrc2,
            "centralized minus union(isolated), mean over the twelve cells, "
            "on that group's campaigns only", tol=1e-3)
        # Pinned as MEASURED, not as 12: the control group is unanimous
        # everywhere and the treatment group is NOT at f1 or per_inst_10,
        # which is itself part of the result.
        agreeing = (int((series > 0).sum()) if series.mean() > 0
                    else int((series < 0).sum()))
        checker.check(
            f"{split}/{point}: {label} cells agreeing with the mean's sign",
            SIGN_COUNTS[(split, point, label)], agreeing, osrc2,
            "of twelve. The control group is 12 of 12 at every point; the "
            "treatment group is 10 of 12 at f1 and per_inst_10, which is the "
            "weaker arm of the two and worth not rounding up")
        row = rows[(rows.eval_split == split)
                   & (rows.operating_point == point)
                   & (rows.group == label)]
        checker.check(
            f"{split}/{point}: the committed {label} row agrees", claimed,
            float(row.gap_raw.iloc[0]), rsrc,
            "the script's own output against this independent re-derivation",
            tol=1e-3)

    # --- THE VERDICT ---------------------------------------------------
    verdicts = {(v["eval_split"], v["operating_point"], v["metric"]):
                v for v in report["verdicts"]}
    for split, point, raw_did, outcome in (
        ("test", "total_10", -0.1616, "D_REVERSED"),
        ("test", "per_inst_10", -0.1250, "D_REVERSED"),
        ("test", "f1", -0.0833, "B_NOT_SPECIFIC_TO_VISIBILITY"),
        ("stress", "total_10", -0.1104, "D_REVERSED"),
        ("stress", "per_inst_10", -0.1292, "D_REVERSED"),
        ("stress", "f1", -0.0167, "B_NOT_SPECIFIC_TO_VISIBILITY"),
        ("val", "total_10", -0.0927, "C_NOT_RESOLVABLE"),
    ):
        v = verdicts[(split, point, "raw")]
        checker.check(
            f"{split}/{point}: the raw difference of differences", raw_did,
            float(v["did"]), source,
            "treatment gap minus control gap; negative means the gap is "
            "LARGER where visibility is complete", tol=1e-3)
        checker.check(
            f"{split}/{point}: the pre-registered outcome", outcome,
            v["outcome"], source,
            "classified by the 2026-12-10 rules, not after the fact")
        checker.check(
            f"{split}/{point}: and the normalised metric agrees", outcome,
            verdicts[(split, point, "normalised")]["outcome"], source,
            "the ceiling normalisation does not rescue (A); a verdict holding "
            "in one metric and not the other would be (C) by the stop")
    checker.check(
        "OUTCOME (A) IS NOT MET ANYWHERE", 0,
        sum(1 for v in report["verdicts"] if v["outcome"].startswith("A_")),
        source,
        "no split, no operating point, neither metric. The +0.308 headline "
        "therefore cannot be attributed to visibility, which is the "
        "consequence pre-registered for (B) and (D) on 2026-12-10")
    checker.check(
        "the DiD floor is two campaigns of the CONTROL group", 0.1,
        float(verdicts[("test", "total_10", "raw")]["did_floor"]), source,
        "2/20 on test: a difference of differences is resolved no finer than "
        "its coarsest term, which is the smaller group")

    # --- the asymmetry the pre-registration got WRONG ------------------
    mult = {(m["eval_split"], m["operating_point"], m["group"]): m
            for m in report["multiplicity"]}
    for point, frag, hub in (("f1", 1.53, 1.57), ("total_10", 1.25, 1.13)):
        checker.check(
            f"test/{point}: mean finders, fragmentable", frag,
            mult[("test", point, "fragmentable")]["mean_finders"], source,
            "distinct institutions detecting the same campaign", tol=5e-3)
        checker.check(
            f"test/{point}: mean finders, hub", hub,
            mult[("test", point, "hub")]["mean_finders"], source,
            "the pre-registration asserted a hub campaign has 'exactly one "
            "possible finder'. It does not: an institution holding two spokes "
            "sees two edges sharing the hub, which is a three-account pure "
            "component. The claimed multiplicity asymmetry is NOT in the "
            "data, and so cannot explain the reversal away", tol=5e-3)

    # --- the sentences the write-up must keep --------------------------
    for name, needle in (
        ("the README states (A) is not met",
         "**(A) is not met at any point, on any split, in either metric.**"),
        ("and that the headline cannot be attributed to visibility",
         "cannot be attributed to visibility"),
        ("the README retracts the multiplicity asymmetry",
         "the pre-registration's second asymmetry is **not in the data**"),
        ("the proportional reading is marked as not pre-registered",
         "**not pre-registered**, carries **no floor**"),
    ):
        checker.text(name, needle,
                     "README.md stage 4.5's result",
                     "a claim the write-up must keep; pinned so a later edit "
                     "cannot soften the result it reports")


def results_page(checker: Checker) -> None:
    """Every figure the dashboard's /results page shows, re-derived.

    Added 2026-12-10, when `/results` was rebuilt from the pre-experiment
    placeholder. The page renders ONE committed payload,
    `phase4_results_page.json`, built by `scripts/results_page.py`; this
    section recomputes each of its figures **from the underlying CSVs, never
    from the payload**, so the payload cannot drift from the evidence it was
    built from without failing here.

    The frontend rule is that the page never computes a research metric and
    never shows invented data. The first half is enforced by the payload
    existing at all; this section is the second half. It is deliberately
    stricter than the page needs: it checks figures the page shows AND the
    counts and denominators behind them, because a count is what tells a
    reader whether a mean is one measurement or twelve.
    """
    path = REFERENCE / "phase4_results_page.json"
    if not path.exists():
        checker.skip("the results page payload", "all",
                     "docs/reference/phase4_results_page.json",
                     "not built; run scripts/results_page.py")
        return
    page = json.loads(path.read_text(encoding="utf-8"))
    PAGE = "docs/reference/phase4_results_page.json"
    SPLIT, SUBSET = "test", "all"

    # --- the payload is derived, and says so ---------------------------
    checker.check(
        "the payload declares itself derived with no seed", [True, None],
        [page.get("derived"), page.get("seed")], PAGE,
        "it is a pooling of committed rows, not a run; a payload that "
        "claimed a seed would be claiming a stochastic step it does not have")
    checker.check(
        "and every input it names exists", 0,
        len([name for name in page["inputs"] if not (ROOT / name).exists()]),
        PAGE, "a payload citing a file that is not committed is a figure "
              "nobody can check")

    # --- the scope, which every figure below is read on ----------------
    scope = page["scope"]
    checker.check(
        "the page's scope is the frozen Phase 4 scope",
        [48, 0, 12, "test", "all", "total_10", 2],
        [scope["lookback_h"], scope["model_seed"], scope["cells"],
         scope["eval_split"], scope["test_subset"],
         scope["primary_operating_point"], scope["floor_campaigns"]],
        PAGE, "L = 48, model seed 0 in every arm, twelve cells, read on "
              "test / all at the designated primary point, floor two "
              "campaigns - none of these is the page's choice to make")
    checker.text(
        "the page says the axis is the TARGET and not an achieved bin",
        "not an achieved-visibility bin", PAGE,
        "achieved bins are Phase 1-3 vocabulary; Phase 4's rows carry the "
        "target the seeded search aimed at, and relabelling one as the "
        "other would be a quiet substitution",
        haystack=json.dumps(page))

    # --- 1. the ladder -------------------------------------------------
    pooled = pd.read_csv(REFERENCE / "phase4_isolated_pooled.csv")
    own = pooled[(pooled.metric == "recall_relative_to_own_ceiling")
                 & (pooled.eval_split == SPLIT)
                 & (pooled.test_subset == SUBSET)]
    arms = {(row["arm"], row["reading"]): row for row in page["ladder"]}
    for point in ("total_10", "f1"):
        k = own[own.operating_point == point]
        checker.check(
            f"the ladder, one institution alone at {point}",
            arms[("isolated", "per_institution")][point],
            float(k.mean_over_all_institutions.mean()),
            "docs/reference/phase4_isolated_pooled.csv",
            "the arm's OWN pooled statistic - the mean over institutions "
            "per cell, averaged over the twelve cells")
    checker.check(
        "and it is over twelve cells, not ninety-six rows", 12,
        int(len(own[own.operating_point == "total_10"])),
        "docs/reference/phase4_isolated_pooled.csv",
        "a flat mean over the 96 institution rows is a different number")

    LADDER = (
        ("isolated", "union", "phase4_isolated_union.csv"),
        ("fedavg", "union", "phase4_fedavg_union.csv"),
        ("centralized", "pooled_ledger", "phase4_centralized_summary.csv"),
    )
    for arm, reading, filename in LADDER:
        frame = pd.read_csv(REFERENCE / filename)
        src = f"docs/reference/{filename}"
        for point in ("total_10", "f1"):
            k = frame[(frame.operating_point == point)
                      & (frame.eval_split == SPLIT)
                      & (frame.test_subset == SUBSET)]
            if "defined" in k.columns:
                k = k[k.defined.astype(str).str.lower() == "true"]
            checker.check(
                f"the ladder, {arm} ({reading}) at {point}",
                arms[(arm, reading)][point],
                float(k.recall_relative_to_ceiling.mean()), src,
                "mean relative recall over the twelve cells, test / all")
        at_f1 = frame[(frame.operating_point == "f1")
                      & (frame.eval_split == SPLIT)
                      & (frame.test_subset == SUBSET)]
        if "defined" in at_f1.columns:
            at_f1 = at_f1[at_f1.defined.astype(str).str.lower() == "true"]
        for label, claimed, actual in (
            ("low", arms[(arm, reading)]["alerts_per_day_low"],
             float(at_f1.false_alarms_per_day.min())),
            ("high", arms[(arm, reading)]["alerts_per_day_high"],
             float(at_f1.false_alarms_per_day.max())),
        ):
            checker.check(
                f"the ladder's alert cost, {arm} ({reading}), {label} end",
                claimed, actual, src,
                "min-max of false_alarms_per_day at the f1 point; the page "
                "shows the cost beside the recall it bought, which is the "
                "only place either can be read honestly", tol=2e-3)

    checker.check(
        "the centralized arm has ONE value over the twelve cells", 1,
        int(pd.read_csv(REFERENCE / "phase4_centralized_summary.csv")
            .pipe(lambda f: f[(f.operating_point == "total_10")
                              & (f.eval_split == SPLIT)
                              & (f.test_subset == SUBSET)])
            .recall_relative_to_ceiling.nunique()),
        "docs/reference/phase4_centralized_summary.csv",
        "one measurement replicated, so the page must not present its zero "
        "spread as agreement between runs")
    checker.text(
        "and the page says that zero spread is by construction",
        "BY CONSTRUCTION", PAGE,
        "a reader who reads it as dispersion reads twelve confirmations "
        "where there is one measurement", haystack=json.dumps(page))
    checker.text(
        "the page marks the union as a supervisory reading",
        "No bank can compute it", PAGE,
        "the union pools eight alert streams; presenting it as a bank's "
        "number would overstate what any one institution can do",
        haystack=json.dumps(page))

    # --- 2. the null ---------------------------------------------------
    compare = pd.read_csv(REFERENCE / "phase4_compare.csv")
    CSRC = "docs/reference/phase4_compare.csv"
    rel = compare[(compare.metric == "recall_relative_to_ceiling")
                  & (compare.eval_split == SPLIT)
                  & (compare.test_subset == SUBSET)]
    for row in page["fedavg_null"]:
        k = rel[(rel.contrast == "fedavg - isolated")
                & (rel.unit == row["unit"])
                & (rel.operating_point == row["operating_point"])]
        tag = f"{row['unit']} at {row['operating_point']}"
        checker.check(
            f"4.2's null, {tag}: mean difference", row["mean_difference"],
            float(k.mean_difference.mean()), CSRC,
            "mean of the twelve paired differences; nothing is retrained, "
            "so this is a pure scoring contrast", tol=1e-3)
        checker.check(
            f"4.2's null, {tag}: signs", 
            [row["n_positive"], row["n_zero"], row["n_negative"]],
            [int((k.mean_difference > 0).sum()),
             int((k.mean_difference == 0).sum()),
             int((k.mean_difference < 0).sum())], CSRC,
            "the page prints the sign split, because a mean near zero over "
            "twelve cells and a consistent small effect are different things")
        checker.check(
            f"4.2's null, {tag}: cells clearing the floor",
            row["cells_above_floor"],
            int((~k.below_resolution_floor.astype(bool)).sum()), CSRC,
            "a difference inside its floor is not an effect")
    primary_null = next(
        row for row in page["fedavg_null"]
        if row["unit"] == "per_institution"
        and row["operating_point"] == "total_10")
    checker.check(
        "THE NULL: score averaging clears the floor in no cell at total_10",
        0, primary_null["cells_above_floor"], CSRC,
        "the pre-registered outcome of 2026-11-14, at the primary point")

    taus = page["thresholds"]
    for arm, filename in (("isolated", "phase4_isolated_taus.csv"),
                          ("fedavg", "phase4_fedavg_taus.csv")):
        frame = pd.read_csv(REFERENCE / filename)
        at_f1 = frame[frame.operating_point == "f1"].tau.dropna()
        src = f"docs/reference/{filename}"
        checker.check(
            f"the threshold reading, {arm}: defined points",
            taus[arm]["defined"], int(len(at_f1)), src,
            "two of 96 are undefined because the f1 point was rejected at "
            "the grid top, which is why the denominator is 94")
        checker.check(
            f"the threshold reading, {arm}: selections below 0.4",
            taus[arm]["below_0_4"], int((at_f1 < 0.4).sum()), src,
            "the one real change averaging bought - it eliminates the floor "
            "thresholds; a change in operating behaviour, not in detection")

    # --- 3. the headline ----------------------------------------------
    for row in page["headline"]:
        k = rel[(rel.contrast == row["contrast"])
                & (rel.operating_point == row["operating_point"])]
        tag = f"{row['contrast']} at {row['operating_point']}"
        checker.check(
            f"the headline, {tag}: mean", row["mean_difference"],
            float(k.mean_difference.mean()), CSRC,
            "mean of twelve PAIRED differences - never a difference of two "
            "pooled levels, which is not the same quantity", tol=1e-3)
        checker.check(
            f"the headline, {tag}: cells", row["cells"], int(len(k)), CSRC,
            "one per (target, seed)")
        checker.check(
            f"the headline, {tag}: cells positive", row["n_positive"],
            int((k.mean_difference > 0).sum()), CSRC,
            "a consistent sign is what the pre-registered outcome required")
        checker.check(
            f"the headline, {tag}: cells clearing the floor",
            row["cells_above_floor"],
            int((~k.below_resolution_floor.astype(bool)).sum()), CSRC,
            "against a floor of two campaigns")
        checker.check(
            f"the headline, {tag}: range", 
            [round(row["range_low"], 2), round(row["range_high"], 2)],
            [round(float(k.mean_difference.min()), 2),
             round(float(k.mean_difference.max()), 2)], CSRC,
            "the observed spread over the twelve cells, all of it the "
            "panel's since the centralized side is one measurement")
    primary = next(row for row in page["headline"]
                   if row["contrast"] == "centralized - isolated"
                   and row["operating_point"] == "total_10")
    checker.check(
        "the page carries the 2026-12-01 pre-registered range",
        [0.22, 0.42],
        [primary["pre_registered_low"], primary["pre_registered_high"]], PAGE,
        "written before the measurement; the page shows it beside the "
        "observed range so a reader can see the prediction was not fitted")

    # --- 3b. the gradient that is NOT claimable ------------------------
    by_target = page["headline_by_target"]
    for contrast, spread in by_target["spreads"].items():
        k = rel[(rel.contrast == contrast)
                & (rel.operating_point == "total_10")]
        means = k.groupby("visibility_target").mean_difference
        between = float(means.mean().max() - means.mean().min())
        within = float((means.max() - means.min()).max())
        checker.check(
            f"the per-target reading, {contrast}: between-target spread",
            spread["between_target_spread_of_means"], between, CSRC,
            "the range of the four target means")
        checker.check(
            f"the per-target reading, {contrast}: within-target seed spread",
            spread["max_within_target_seed_spread"], within, CSRC,
            "the widest spread across the three assignment seeds AT ONE "
            "target")
        checker.check(
            f"the per-target reading, {contrast}: no gradient is claimable",
            False, bool(between > within), CSRC,
            "THE REASON THE PAGE DRAWS NO TREND LINE. The placeholder "
            "promised the gap would widen as visibility fell; the seed "
            "noise at one target is wider than the whole range across "
            "targets, so the ordering is not resolvable at three seeds")
    checker.check(
        "and every per-target point is over exactly three seeds", {3},
        set(int(point["seeds"]) for point in by_target["points"]), CSRC,
        "four targets x two contrasts, three assignment seeds each")
    for point in by_target["points"]:
        k = rel[(rel.contrast == point["contrast"])
                & (rel.operating_point == point["operating_point"])
                & (rel.visibility_target == point["visibility_target"])]
        checker.check(
            f"per-target mean, {point['contrast']} at "
            f"{point['visibility_target']}", point["mean"],
            float(k.mean_difference.mean()), CSRC,
            "the three seeds at that target", tol=1e-3)

    # --- 4. the control group -----------------------------------------
    control = page["control_group"]
    committed = json.loads(
        (REFERENCE / "phase4_control_group.json").read_text(encoding="utf-8"))
    frame = pd.read_csv(REFERENCE / "phase4_control_group.csv")
    GSRC = "docs/reference/phase4_control_group.csv"
    for row in control["table"]:
        k = frame[(frame.eval_split == SPLIT)
                  & (frame.operating_point == "total_10")
                  & (frame.group == row["group"])]
        tag = f"{row['group']} on test at total_10"
        checker.check(
            f"the control table, {tag}: campaigns and ceiling",
            [row["n_campaigns"], round(row["group_ceiling"], 4)],
            [int(k.n_campaigns.iloc[0]),
             round(float(k.group_ceiling.iloc[0]), 4)], GSRC,
            "the per-group oracle reach, computed from the committed "
            "outcome rows at zero extra compute")
        checker.check(
            f"the control table, {tag}: gap", row["gap_raw"],
            float(k.gap_raw.iloc[0]), GSRC,
            "centralized minus panel, within this group only", tol=1e-3)
        checker.check(
            f"the control table, {tag}: floor", row["floor_raw"],
            float(k.floor_raw.iloc[0]), GSRC,
            "two campaigns rendered against this group's own denominator")

    did = control["headline_did"]
    treat = frame[(frame.eval_split == SPLIT)
                  & (frame.operating_point == "total_10")
                  & (frame.group == "treatment")].gap_raw.iloc[0]
    ctrl = frame[(frame.eval_split == SPLIT)
                 & (frame.operating_point == "total_10")
                 & (frame.group == "control")].gap_raw.iloc[0]
    checker.check(
        "THE REVERSAL the page reports as a finding", did["did"],
        float(treat - ctrl), GSRC,
        "treatment gap minus control gap, re-derived from the two rows "
        "rather than read from the verdict table", tol=1e-3)
    checker.check(
        "and it clears its floor", [True, 0.1],
        [bool(did["did_clears_floor"]), round(float(did["did_floor"]), 4)],
        GSRC, "-0.162 against 0.100, so the reversal is expressible")
    checker.check(
        "and the page's verdict for it is D_REVERSED", "D_REVERSED",
        did["outcome"], GSRC,
        "the outcome pre-registered as the one that would UNDERMINE the "
        "headline, named before it was computed")

    counts = {}
    for row in committed["verdicts"]:
        counts[row["outcome"]] = counts.get(row["outcome"], 0) + 1
    checker.check(
        "the verdict counts over all eighteen slices",
        control["verdict_counts"], counts,
        "docs/reference/phase4_control_group.json",
        "three splits x three operating points x raw and normalised; "
        "written as 6/4/6 once, which is 16 and not 18")
    checker.check(
        "and they sum to the slices that exist", 18, sum(counts.values()),
        "docs/reference/phase4_control_group.json",
        "a count that does not sum to the table is a count of something else")
    checker.check(
        "outcome (A) is met NOWHERE, and the page's field says so",
        False, control["outcome_a_met_anywhere"],
        "docs/reference/phase4_control_group.json",
        "the outcome that would have CONFIRMED a visibility-specific cost; "
        "the field is named `met_anywhere` so it cannot be read backwards")

    for row in control["residual"]:
        k = frame[(frame.eval_split == SPLIT)
                  & (frame.operating_point == row["operating_point"])
                  & (frame.group == "control")]
        checker.check(
            f"what remains at {row['operating_point']}: centralized",
            row["centralized"], float(k.centralized.iloc[0]), GSRC,
            "on the control group, where the visibility deficit is zero by "
            "construction")
        checker.check(
            f"what remains at {row['operating_point']}: the panel",
            row["panel"], float(k.union.iloc[0]), GSRC,
            "eight separate detectors recover materially less than one "
            "pooled model even with nothing hidden from anyone")

    for row in control["multiplicity"]:
        source = next(
            entry for entry in committed["multiplicity"]
            if entry["eval_split"] == row["eval_split"]
            and entry["operating_point"] == row["operating_point"]
            and entry["group"] == row["group"])
        checker.check(
            f"the retracted asymmetry, {row['group']}: mean finders",
            row["mean_finders"], float(source["mean_finders"]),
            "docs/reference/phase4_control_group.json",
            "a hub campaign does NOT have one possible finder - an "
            "institution holding two spokes sees two edges sharing the hub; "
            "the page carries the measurement that retracted the claim",
            tol=1e-3)

    # --- 5. the arms that did not run ---------------------------------
    provenance = json.loads(
        (REFERENCE / "phase4_compare.json").read_text(encoding="utf-8"))
    sample = pd.read_csv(REFERENCE / "phase4_compare_sample.csv",
                         usecols=["contrast"]).contrast.value_counts()
    checker.check(
        "the page names exactly the contrasts the comparison skipped",
        sorted(row["name"] for row in page["not_run"]["contrasts"]),
        sorted(row["name"] for row in provenance["skipped"]),
        "docs/reference/phase4_compare.json",
        "every contrast that could not be taken is listed as skipped in the "
        "artifact rather than omitted, and the page lists the same four")
    for row in page["not_run"]["contrasts"]:
        checker.check(
            f"{row['name']}: rows on the 1% sample", row["sample_rows"],
            int(sample.get(row["name"], 0)),
            "docs/reference/phase4_compare_sample.csv",
            "the evidence that the arm is implemented and runs end to end; "
            "a zero would make the page's claim unsupported")
    checker.check(
        "and no evidence arm is present in the full-scale comparison", 0,
        len([name for name in (provenance.get("conditions_present") or [])
             if "evidence" in name]),
        "docs/reference/phase4_compare.json",
        "specified, implemented, verified on the reduced sample, never run "
        "on the full ledger - stated as that and not as coming")

    # --- 6. lead time: what IS known ----------------------------------
    lead = page["lead_time"]
    base = pd.read_csv(REFERENCE / "evaluate_baseline.csv")
    BSRC = "docs/reference/evaluate_baseline.csv"
    for lookback, measured in lead["measured_centrally"].items():
        rows = base[(base.split == SPLIT)
                    & (base.variant == "xgboost_centralized")
                    & (base.lookback_h == int(lookback))
                    & (base.test_subset == SUBSET)]
        checker.check(
            f"lead time measured centrally at L={lookback}",
            measured["median_lead_time_h"],
            float(rows.median_lead_time_h.mean()), BSRC,
            "five-seed mean of the median lead time on test / all. The page "
            "states this BECAUSE a reader shown only 'no figure' concludes "
            "lead time was never measured at all", tol=1e-3)
        checker.check(
            f"and its seed count at L={lookback}", measured["seeds"],
            int(len(rows)), BSRC, "five seeds, as Phase 3 reported it")
    checker.check(
        "the Phase 4 comparison carries NO lead-time metric",
        ["campaign_recall", "recall_relative_to_ceiling"],
        sorted(compare.metric.unique().tolist()), CSRC,
        "which is why there is no cross-arm lead-time figure: one would "
        "need its own pre-registration, pairing rule and resolution floor")
    checker.check(
        "and the page does not claim one exists", False,
        bool(lead["lead_time_in_the_comparison"]), CSRC,
        "the per-campaign hours are in every outcomes file, so a contrast "
        "is possible - it is simply not something this project measured")


def project_document(checker: Checker) -> None:
    """Every figure `docs/PROJECT_OVERVIEW.md` quotes, re-derived.

    The document is a standalone project description, written for a reader
    rather than for the working record, so it restates figures that live in
    many different artifacts. This section is what stops it drifting from
    them: each claim is **parsed out of the document** and compared against a
    value recomputed from the file it came from, so editing the document
    without the artifact agreeing fails here.

    Added 2026-12-07, when the document's Phase 3 figures were confirmed for
    the first time. Three did not survive: the L = 48 GNN deficit was quoted
    as 0.044 and is 0.043, the median lead time was quoted as a single 67 h
    and spans 67-68 h across the two horizons, and the feature count was
    quoted as 66 at L = 48 and 58 at L = 24 when it is 66 at both and 58 is
    the `no_format` ablation.
    """
    doc_path = ROOT / "docs" / "PROJECT_OVERVIEW.md"
    if not doc_path.exists():
        checker.skip("the project document", "all",
                     "docs/PROJECT_OVERVIEW.md", "file missing")
        return
    doc = doc_path.read_text(encoding="utf-8")
    DOC = "docs/PROJECT_OVERVIEW.md"

    def claimed(pattern, group=1, cast=float):
        """What the DOCUMENT says, so the check is driven by the document."""
        found = re.search(pattern, doc)
        if not found:
            return None
        return cast(found.group(group).replace(",", "").replace("\u2212", "-"))

    def figure(name, pattern, recomputed, source, how, group=1, cast=float,
               tol=5e-4):
        value = claimed(pattern, group, cast)
        if value is None:
            checker.skip(name, f"pattern {pattern!r}", DOC,
                         "the document no longer states this figure in the "
                         "form the check reads; update both or neither")
            return
        checker.check(name, value, recomputed, source, how, tol=tol)

    # --- the dataset, from the read-only verification notebook ----------
    nb_path = REFERENCE / "01_data_verification.ipynb"
    if nb_path.exists():
        cells = json.loads(nb_path.read_text(encoding="utf-8"))["cells"]
        blob = "\n".join(
            "".join(cell.get("source", []))
            + "\n".join("".join(out.get("text", []))
                        for out in cell.get("outputs", []))
            for cell in cells
        )
        nb = "docs/reference/01_data_verification.ipynb (read-only evidence)"
        banks = re.search(r"Unique banks:\s*(\d+)", blob)
        figure("the document's bank count", r"\| Banks \| ([\d,]+) \|",
               int(banks.group(1)) if banks else None, nb,
               "the notebook's own printed output, never re-run", cast=int)

    train = REFERENCE / "train_baseline.csv"
    if train.exists():
        t = pd.read_csv(train)
        src = "docs/reference/train_baseline.csv"
        full = t[t.variant == "xgboost_centralized"]
        figure("features, both lookbacks", r"\*\*(\d+) at both lookbacks\*\*",
               int(full.n_features.max()), src,
               "n_features for xgboost_centralized at L=24 and L=48 alike; "
               "the 58-column matrix is the no_format ablation, 8 payment-"
               "format columns dropped", cast=int)
        checker.check(
            "and the two lookbacks really do agree", 1,
            full.n_features.nunique(), src,
            "one distinct value over both horizons and all five seeds - the "
            "figure the document quoted as 66/58 before 2026-12-07")
        ablation = t[t.variant == "xgboost_centralized_no_format"]
        figure("the ablation's width", r"the (\d+)-column variant",
               int(ablation.n_features.max()), src,
               "n_features for the no_format ablation", cast=int)
        figure("columns the ablation drops", r"(\d+) payment-format columns",
               int(ablation.n_dropped_columns.max()), src,
               "n_dropped_columns for the no_format ablation", cast=int)

    # --- the splits table, and the ceilings -----------------------------
    base_path = REFERENCE / "evaluate_baseline.csv"
    if not base_path.exists():
        checker.skip("the document's Phase 3 figures", "all",
                     "docs/reference/evaluate_baseline.csv", "file missing")
        return
    base = pd.read_csv(base_path)
    gnn_path = REFERENCE / "evaluate_gnn.csv"
    gnn = pd.read_csv(gnn_path) if gnn_path.exists() else None
    bsrc = "docs/reference/evaluate_baseline.csv"

    def centralized(frame, variant, lookback, split="test", subset="all"):
        return frame[(frame.variant == variant)
                     & (frame.lookback_h == lookback)
                     & (frame.split == split)
                     & (frame.test_subset == subset)]

    for split, label in (("val", "validation"), ("test", "test"),
                         ("stress", "stress")):
        rows = centralized(base, "xgboost_centralized", 48, split)
        if not len(rows):
            continue
        figure(f"the splits table, {label}: campaigns",
               r"\| \*?\*?" + label + r"\*?\*? \| \*?\*?([\d,]+)\*?\*? \|",
               int(rows.n_campaigns.iloc[0]), bsrc,
               f"n_campaigns on {split} at L=48", cast=int)

    figure("the L=24 ceiling", r"\*\*(0\.\d+)\*\* at L = 24",
           float(centralized(base, "xgboost_centralized", 24).oracle_recall.iloc[0]),
           bsrc, "oracle_recall on test / all at L=24")
    figure("the L=48 ceiling", r"\*\*(0\.\d+)\*\* at L = 48",
           float(centralized(base, "xgboost_centralized", 48).oracle_recall.iloc[0]),
           bsrc, "oracle_recall on test / all at L=48")
    figure("structurally undetectable at L=24",
           r"(\d+\.\d+) % of campaigns structurally undetectable",
           100 * (1 - float(centralized(base, "xgboost_centralized", 24)
                            .oracle_recall.iloc[0])), bsrc,
           "1 - the L=24 ceiling, as a percentage", tol=5e-3)
    figure("structurally undetectable at L=48",
           r"(\d+\.\d+) % structurally undetectable",
           100 * (1 - float(centralized(base, "xgboost_centralized", 48)
                            .oracle_recall.iloc[0])), bsrc,
           "1 - the L=48 ceiling, as a percentage", tol=5e-3)

    # --- THE GNN COMPARISON, the document's Phase 3 claim ---------------
    if gnn is not None:
        gsrc = ("docs/reference/evaluate_gnn.csv against "
                "docs/reference/evaluate_baseline.csv")
        x24 = centralized(base, "xgboost_centralized", 24).campaign_recall.mean()
        g24 = centralized(gnn, "gnn_centralized", 24).campaign_recall.mean()
        x48 = centralized(base, "xgboost_centralized", 48).campaign_recall.mean()
        g48 = centralized(gnn, "gnn_centralized", 48).campaign_recall.mean()
        figure("the GNN's L=24 margin", r"ahead by \*\*(0\.\d+)\*\*",
               g24 - x24, gsrc,
               "five-seed mean campaign_recall, gnn minus xgboost, test / all")
        figure("the GNN's L=48 deficit", r"it is behind by \*\*(0\.\d+)\*\*",
               x48 - g48, gsrc,
               "five-seed mean campaign_recall, xgboost minus gnn, test / "
               "all. The document said 0.044 until 2026-12-07")
        figure("the GNN's own L=24 recall", r"\((0\.\d+) against 0\.\d+\) ",
               g24, gsrc, "five-seed mean, gnn_centralized L=24")
        figure("the baseline's L=24 recall", r"\(0\.\d+ against (0\.\d+)\) ",
               x24, gsrc, "five-seed mean, xgboost_centralized L=24")
        figure("the GNN's alert volume at L=24",
               r"\*\*(\d+\.\d+) false-alert clusters a day",
               centralized(gnn, "gnn_centralized", 24)
               .false_alarms_per_day.mean(), gsrc,
               "five-seed mean false_alarms_per_day - the cost the +0.007 is "
               "bought at, which the document omitted until 2026-12-07",
               tol=5e-3)
        figure("the GNN's seed noise at L=24", r"sd (0\.\d+)\n?against",
               centralized(gnn, "gnn_centralized", 24)
               .campaign_recall.std(ddof=1), gsrc,
               "sample sd of campaign_recall over the five seeds", tol=5e-3)

    # --- the baseline's own operating level -----------------------------
    for lookback, pattern in ((24, r"\((0\.\d+) at L = 24"),
                              (48, r"(0\.\d+) at L = 48\)")):
        rows = centralized(base, "xgboost_centralized", lookback)
        figure(f"relative recall at L={lookback}", pattern,
               rows.recall_relative_to_ceiling.mean(), bsrc,
               "five-seed mean recall_relative_to_ceiling, test / all")
        figure(f"median lead time at L={lookback}",
               r"\((\d+\.\d+) h and \d+\.\d+ h" if lookback == 24
               else r"\(\d+\.\d+ h and (\d+\.\d+) h",
               rows.median_lead_time_h.mean(), bsrc,
               "five-seed mean of that row's own median lead time", tol=5e-3)
    budgets = REFERENCE / "evaluate_baseline_budgets.csv"
    if budgets.exists() and gnn is not None:
        bud = pd.read_csv(budgets)
        gbud_path = REFERENCE / "evaluate_gnn_budgets.csv"
        gbud = pd.read_csv(gbud_path) if gbud_path.exists() else None
        bsrc2 = "docs/reference/evaluate_baseline_budgets.csv"
        column = ("campaign_recall" if "campaign_recall" in bud.columns
                  else None)
        if column and gbud is not None:
            # The budget files carry no `test_subset` and name the budget
            # `budget_per_day`, unlike the headline files - so they get their
            # own filter rather than the headline one, which is what made
            # this section raise the first time it ran.
            def at_budget(frame, variant, lookback):
                k = frame[(frame.variant == variant)
                          & (frame.lookback_h == lookback)
                          & (frame.split == "test")
                          & (frame.budget_per_day == 10)]
                return k[column].mean() if len(k) else None
            figure("matched budget, xgboost at L=24",
                   r"\*\*(0\.\d+) against 0\.\d+\*\* at\nL = 24",
                   at_budget(bud, "xgboost_centralized", 24), bsrc2,
                   "recall at 10 false alarms a day, five-seed mean")
            figure("matched budget, gnn at L=24",
                   r"\*\*0\.\d+ against (0\.\d+)\*\* at\nL = 24",
                   at_budget(gbud, "gnn_centralized", 24), bsrc2,
                   "recall at 10 false alarms a day, five-seed mean")

    # --- PHASE 4: the ladder, from each arm's own committed file --------
    pooled_path = REFERENCE / "phase4_isolated_pooled.csv"
    LADDER = (
        ("One institution, alone", pooled_path, "pooled"),
        ("The eight, separately (union)", REFERENCE / "phase4_isolated_union.csv", "rows"),
        ("The eight, score-averaged (union)", REFERENCE / "phase4_fedavg_union.csv", "rows"),
        ("Centralized (pooled ledger)", REFERENCE / "phase4_centralized_summary.csv", "rows"),
    )
    for label, path, kind in LADDER:
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        src = f"docs/reference/{path.name}"
        for point, column in (("total_10", 2), ("f1", 3)):
            if kind == "pooled":
                k = frame[(frame.operating_point == point)
                          & (frame.eval_split == "test")
                          & (frame.test_subset == "all")
                          & (frame.metric == "recall_relative_to_own_ceiling")]
                value = k.mean_over_all_institutions.mean()
                how = ("the arm's OWN pooled statistic: the mean over "
                       "institutions per cell, averaged over the twelve "
                       "cells - not a flat mean over rows, which differs")
            else:
                k = frame[(frame.operating_point == point)
                          & (frame.eval_split == "test")
                          & (frame.test_subset == "all")]
                if "defined" in k.columns:
                    k = k[k.defined.astype(str).str.lower() == "true"]
                value = k.recall_relative_to_ceiling.mean()
                how = "mean relative recall over the twelve cells, test / all"
            escaped = re.escape(label)
            pattern = (r"\| \*?\*?" + escaped + r"\*?\*? \| \*?\*?(0\.\d+)\*?\*?"
                       if column == 2 else
                       r"\| \*?\*?" + escaped + r"\*?\*? \| \*?\*?0\.\d+\*?\*? \| (0\.\d+)")
            figure(f"the ladder, {label} at {point}", pattern, value, src, how)

    # --- 4.2's four contrasts, and 4.4's headline -----------------------
    compare_path = REFERENCE / "phase4_compare.csv"
    if compare_path.exists():
        rows = pd.read_csv(compare_path)
        csrc = "docs/reference/phase4_compare.csv"
        rel = rows[(rows.metric == "recall_relative_to_ceiling")
                   & (rows.eval_split == "test") & (rows.test_subset == "all")]
        for unit, point, pattern in (
            ("per_institution", "total_10",
             r"\| per-institution, `total_10` \| (\u2212?-?0\.\d+) \|"),
            ("per_institution", "f1",
             r"\| per-institution, `f1` \| \+?(\u2212?-?0\.\d+) \|"),
            ("union", "total_10", r"\| union, `total_10` \| (\u2212?-?0\.\d+) \|"),
            ("union", "f1", r"\| union, `f1` \| \+?(\u2212?-?0\.\d+) \|"),
        ):
            k = rel[(rel.contrast == "fedavg - isolated") & (rel.unit == unit)
                    & (rel.operating_point == point)]
            figure(f"4.2's difference, {unit} at {point}", pattern,
                   k.mean_difference.mean(), csrc,
                   "mean paired difference over the twelve cells",
                   tol=1e-3)
        for contrast, pattern in (
            ("centralized - isolated",
             r"\*\*centralized \u2212 isolated\*\* \| \*\*\+(0\.\d+)\*\*"),
            ("centralized - fedavg",
             r"\*\*centralized \u2212 fedavg\*\* \| \*\*\+(0\.\d+)\*\*"),
        ):
            k = rel[(rel.contrast == contrast)
                    & (rel.operating_point == "total_10")]
            figure(f"the headline, {contrast}", pattern,
                   k.mean_difference.mean(), csrc,
                   "THE stage 4.4 result at the primary budget point",
                   tol=1e-3)
            checker.check(
                f"{contrast}: the document's twelve of twelve", 12,
                int((k.mean_difference > 0).sum()), csrc,
                "every cell positive, which is what the document claims")
        f1gaps = {
            c: rel[(rel.contrast == c) & (rel.operating_point == "f1")]
            .mean_difference.mean()
            for c in ("centralized - isolated", "centralized - fedavg")
        }
        figure("the f1 gaps: against isolated", r"\(\+(0\.\d+) and \+0\.\d+\)",
               f1gaps["centralized - isolated"], csrc,
               "both gaps shrink at f1, and the order reverses", tol=1e-3)
        figure("the f1 gaps: against fedavg", r"\(\+0\.\d+ and \+(0\.\d+)\)",
               f1gaps["centralized - fedavg"], csrc,
               "the asymmetry 4.2 found, recurring here", tol=1e-3)

    # --- the topology control group, carried forward 2026-12-07 --------
    out_path = REFERENCE / "phase4_centralized_outcomes.csv"
    if out_path.exists():
        outs = pd.read_csv(out_path, usecols=["group", "eval_split",
                                              "campaign_id"])
        test = outs[outs.eval_split == "test"]
        counts = test.groupby("group").campaign_id.nunique().to_dict()
        osrc = "docs/reference/phase4_centralized_outcomes.csv"
        figure("the test split's fragmentable campaigns",
               r"\*\*(\d+) fragmentable, \d+ hub",
               counts.get("fragmentable"), osrc,
               "distinct campaign_id per group on test - the `group` label "
               "is on every per-campaign row, which is why the split is "
               "available and why its absence from the contrasts is stated",
               cast=int)
        figure("the test split's hub campaigns",
               r"\*\*\d+ fragmentable, (\d+) hub",
               counts.get("hub"), osrc, "the control group, per campaign",
               cast=int)
        figure("the test split's unfragmentable campaigns",
               r"hub and (\d+) unfragmentable",
               counts.get("unfragmentable"), osrc,
               "fragmentable in shape, never below 90% visibility in "
               "practice, so it joins the control group", cast=int)
        checker.check(
            "the groups are exactly the three the design names",
            ["fragmentable", "hub", "unfragmentable"],
            sorted(outs.group.dropna().unique()), osrc,
            "a fourth would mean the control group is not what the "
            "contribution statement describes")
        checker.check(
            "no reported contrast is split by topology group", True,
            "group" not in pd.read_csv(
                REFERENCE / "phase4_compare.csv", nrows=1).columns, osrc,
            "the claim the document makes about its own gap: the label "
            "exists per campaign and the comparison does not carry it, so "
            "the topology result is not claimed anywhere")

    # --- the sentences that are claims, not numbers ---------------------
    for name, needle in (
        ("the document calls total_10 primary",
         "`total_10` \u2014\nten a day across the whole federation \u2014 is "
         "the primary operating point,\ndesignated in advance"),
        ("the document states the matching rule",
         "purity \u2265 0.5\nand coverage \u2265 3 accounts"),
        ("the document states the floor as two campaigns",
         "The floor is **two campaigns**"),
        ("the document keeps undecidable separate from no effect",
         '"no effect of the required\nsize is expressible here" is a different '
         'statement from "no effect"'),
        ("the theorem is stated as a lower bound, not an equality",
         "reaches **at least** what the centralized\n> oracle reaches"),
        ("and equality is marked empirical",
         "**Equality is a stronger claim than the theorem, and it is "
         "empirical.**"),
        ("the stress exception is in the permitted direction",
         "the union reaches *more*, not less, so nothing is hidden and the "
         "theorem is\nuntouched"),
        ("the document refuses the per-institution LEVEL",
         "the *level* of a per-institution mean is not\n  interpretable on "
         "its own"),
        ("the document says the union is not a bank's number",
         "It is a supervisory number"),
        ("no mechanism is claimed for the asymmetry",
         "it still has no mechanism"),
        ("the document says the control group WITHDREW the attribution",
         "**The control group was computed on 2026-12-10, and it withdrew "
         "the\n> attribution of the headline.**"),
        ("and that the gap is larger where visibility is complete",
         "**The gap is larger where visibility is complete.**"),
        ("and refuses the fragmentation reading in its own claims list",
         "**That the 0.31 is the cost of fragmentation.** Its own control "
         "group\n  withdrew that attribution"),
        ("the document defers to the README",
         "where the two ever disagree, **the README is right**"),
        ("and records which overview it replaces",
         "overview written on **2026-10-11** (commit\n> `127cf90`)"),
    ):
        checker.text(name, needle, DOC,
                     "a claim the document makes in words; pinned so it "
                     "cannot be softened or dropped without this failing",
                     haystack=doc)


def centralized(checker: Checker) -> None:
    """Stage 4.4's own artifacts, session F, 2026-12-06.

    Everything here is read off `phase4_centralized.*`, `f_environment.json`
    and the committed 4.1 / 4.2 arms. Three things it covers that nothing else
    does: the **reproduction gate** against Phase 3, which is the only
    evidence the comparator is Phase 3's comparator at all, since the booster
    is a refit; the **pairing key**, whose collapse stopped run 1; and the
    **ceiling comparison**, re-derived per slice so the narrowed scope is a
    measurement in this file rather than a sentence in the README.

    Run 1's own rows are committed as `phase4_centralized_run1_*` for one
    reason: the determinism of the refit is a comparison between two runs, and
    a measurement whose second half lives in a download folder is not
    re-derivable. Those rows carry the mislabelled `seed` column that run 1
    stopped on - which is why the comparison below is on VALUES, keyed on
    `visibility_target` (never mislabelled) and compared as a multiset over
    each group's three cells.
    """
    report_path = REFERENCE / "phase4_centralized.json"
    if not report_path.exists():
        checker.skip("4.4 centralized", "all",
                     "docs/reference/phase4_centralized.json", "file missing")
        return

    report = json.loads(report_path.read_text(encoding="utf-8"))
    summary = pd.read_csv(REFERENCE / "phase4_centralized_summary.csv")
    taus = pd.read_csv(REFERENCE / "phase4_centralized_taus.csv")
    ceilings = pd.read_csv(REFERENCE / "phase4_centralized_ceilings.csv")
    source = "docs/reference/phase4_centralized.json"
    rows_src = "docs/reference/phase4_centralized_summary.csv"

    # --- provenance: a refit, and the report says so --------------------
    checker.check(
        "the model-seed policy", "matched_seed0", report["policy"], source,
        "O1, 2026-11-15: the comparator is model seed 0, because every "
        "federated booster is model seed 0")
    checker.check(
        "model seeds evaluated", [0], list(report["model_seeds"]), source,
        "one, so the twelve cells are one measurement replicated")
    checker.check(
        "this report is a RETRAIN's", True, bool(report["any_retrained"]),
        source, "Phase 3's booster was written inside the stage 3.3 session "
        "and never kept, established 2026-12-01")
    checker.check(
        "and every row says which", True,
        "RETRAINED" in str(report["booster_sources"]["0"]), source,
        "the 2026-12-01 provenance fix: a caller cannot assert a provenance "
        "by saying nothing")

    # --- THE REPRODUCTION GATE ------------------------------------------
    measured = {r["model_seed"]: r for r in report["reproduction"]["per_seed"]}[0]
    recall = float(measured["measured"]["campaign_recall"])
    ceiling = float(measured["measured"]["oracle_recall"])
    checker.check(
        "the refit's f1 / test / all recall", 0.6964285714285714, recall,
        source, "39 of 56 campaigns; Phase 3's recorded number at model "
        "seed 0 in evaluate_baseline.csv")
    checker.check(
        "and its distance from Phase 3's, in campaigns", 0.0,
        (recall - float(measured["phase3_recorded"]["campaign_recall"])) * 56,
        source,
        "EXACT, not within a tolerance. The gate allowed two campaigns "
        "(0.0357) because the refit's thread count could not be excluded; it "
        "did not need the room")
    checker.check(
        "the refit's ceiling", 0.8928571428571429, ceiling, source,
        "50 of 56 - a deterministic set operation over the oracle's edges, "
        "which is why its gate stays at 5e-4")
    checker.check(
        "the gate's own two thresholds", [0.0005, 0.03571428571428571],
        [5e-4, 2 / 56], "backend/scripts/kaggle/f/fg_soundness.py",
        "two campaigns for the recall, 5e-4 for the ceiling - the phase's "
        "frozen floor rather than a number invented for this check")
    checker.check(
        "the selected f1 tau", 0.99, float(measured["measured"]["tau"]),
        source, "interior to the grid; `evaluate-centralized` returns 0 "
        "whatever the tau, so nothing else would have caught an edge")

    # --- the environment the refit ran under ----------------------------
    env_path = REFERENCE / "f_environment.json"
    if env_path.exists():
        env = json.loads(env_path.read_text(encoding="utf-8"))
        esrc = "docs/reference/f_environment.json"
        checker.check(
            "xgboost, this session against Phase 3's record",
            ["3.4.1", ["3.4.1"]],
            [env["installed"]["xgboost"], env["phase3_recorded"]["xgboost"]],
            esrc,
            "a MATCH, so a library change is excluded by measurement rather "
            "than by argument - which is the whole reason this file exists")
        checker.check(
            "the version verdict the gate read", True,
            bool(env["version_verdicts"]["xgboost"]), esrc,
            "printed before anything was fit, so a deviation would have been "
            "attributable rather than argued about")
        checker.check(
            "the realised thread count", [4, 4],
            [env["cpu_count"], env["sched_affinity"]], esrc,
            "recorded for the first time in this project: Phase 3's is NOT "
            "recorded, which is why a sub-campaign deviation could not have "
            "been attributed")
        checker.check(
            "memory headroom against the matrix peak", True,
            float(env["mem_available_mb"]) >= float(env["required_mb"]), esrc,
            "15,907 MB peak, 18,000 MB demanded, 27,406 MB available - a "
            "session that dies inside the fit leaves no artifact")

    # --- THE PAIRING KEY, which run 1 collapsed -------------------------
    audit = report.get("pairing_key_audit") or {}
    checker.check(
        "the report carries a pairing-key audit", True, bool(audit), source,
        "added to the library 2026-12-06 so a file that fails it cannot be "
        "written; a report without the field was produced by code that could "
        "not have checked")
    checker.check(
        "summary rows", 1008, len(summary), rows_src,
        "4 targets x 3 seeds x 7 points x 3 splits x 4 subsets")
    key = ["visibility_target", "seed", "operating_point", "eval_split",
           "test_subset"]
    counts = summary.groupby(key, dropna=False).size()
    checker.check(
        "distinct pairing keys", 1008, int(len(counts)), rows_src,
        "run 1 had 1,008 rows on 336 keys - the row count was never wrong, "
        "which is why only a check on the KEYS could see it")
    checker.check(
        "the worst key multiplicity", 1,
        int(counts.max()) if len(counts) else 0, rows_src,
        "3 in run 1, which made compare-conditions a cross product and "
        "stopped it at exit 4")
    checker.check(
        "cell seeds present in the rows", [0, 1, 2],
        sorted(int(v) for v in summary.seed.unique()), rows_src,
        "run 1 carried [0] - the MODEL seed, stamped into all twelve cells "
        "by the last splat")
    checker.check(
        "and the run's own seed, under the name it cannot be confused with",
        [0], sorted(int(v) for v in
                    summary.replicated_from_model_seed.unique()), rows_src,
        "one detection run, replicated; twelve cells are not twelve "
        "measurements")
    checker.check(
        "n_independent_runs on every row", [1],
        sorted(int(v) for v in summary.n_independent_runs.unique()), rows_src,
        "the field that stops a reader counting twelve")

    # --- invariance: a centralized model cannot see an assignment -------
    metrics = ["campaign_recall", "recall_relative_to_ceiling"]
    spread = summary.groupby(
        ["operating_point", "eval_split", "test_subset"], dropna=False
    )[metrics].agg(lambda col: col.dropna().nunique())
    checker.check(
        "distinct values per (point, split, subset) over the twelve cells", 1,
        int(spread.max().max()), rows_src,
        "the assignment moves accounts between institutions without touching "
        "a row, so a centralized model must be invariant to it")
    checker.check(
        "groups that invariance was taken over", 84, int(len(spread)),
        rows_src, "7 points x 3 splits x 4 subsets")

    # --- total_B = per_inst_B at k = 1, over a stated denominator -------
    for budget in (10, 50, 100):
        pair_key = ["visibility_target", "seed", "eval_split", "test_subset"]
        left = summary[summary.operating_point == f"total_{budget}"]
        right = summary[summary.operating_point == f"per_inst_{budget}"]
        merged = left.merge(right, on=pair_key, suffixes=("_t", "_p"))
        checker.check(
            f"total_{budget} against per_inst_{budget}: pairs", 144,
            int(len(merged)), rows_src,
            "4 targets x 3 seeds x 3 splits x 4 subsets. Run 1's Fg printed "
            "432 here and read as a pass - 48 keys at 3 x 3, the cross "
            "product of the collapsed seed")
        checker.check(
            f"total_{budget} against per_inst_{budget}: rows differing", 0,
            int((merged.campaign_recall_t.fillna(-1)
                 != merged.campaign_recall_p.fillna(-1)).sum()), rows_src,
            "at k = 1 they are the same budget, so operating_points(1) is "
            "the K = 1 case by construction and not by special case")

    # --- THE CEILING COMPARISON, re-derived per slice -------------------
    iso_union = pd.read_csv(REFERENCE / "phase4_isolated_union.csv")
    ck = ["visibility_target", "seed", "eval_split", "test_subset"]
    u = (iso_union[iso_union.operating_point == "f1"]
         .groupby(ck, dropna=False)[["oracle_recall", "n_campaigns"]].first())
    c = (summary[summary.operating_point == "f1"]
         .groupby(ck, dropna=False)[["oracle_recall", "n_campaigns"]].first())
    both = u.join(c, lsuffix="_u", rsuffix="_c")
    ceiling_gap = (both.oracle_recall_u - both.oracle_recall_c).abs()
    campaign_gap = (both.n_campaigns_u - both.n_campaigns_c).abs()
    in_scope = both.index.get_level_values("eval_split").isin(("val", "test"))
    csrc = ("docs/reference/phase4_centralized_summary.csv and "
            "phase4_isolated_union.csv")
    checker.check(
        "ceiling comparisons available", 144, int(len(both)), csrc,
        "4 targets x 3 seeds x 3 splits x 4 subsets")
    checker.check(
        "IN SCOPE (val, test): comparisons", 96, int(in_scope.sum()), csrc,
        "the splits the equality was ever evidenced on - the 1% sample's 32 "
        "comparisons are 4 targets x 1 seed x (val, test) x 4 subsets")
    checker.check(
        "IN SCOPE: largest ceiling difference", 0.0,
        float(ceiling_gap[in_scope].max()), csrc,
        "exact on both splits at three seeds, so `centralized - union` on "
        "test / all divides both sides by the same number")
    checker.check(
        "IN SCOPE: largest subset-membership difference", 0.0,
        float(campaign_gap[in_scope].max()), csrc,
        "equal n_campaigns, so the two sides average over the same campaigns "
        "and not merely against the same denominator")
    checker.check(
        "OUT OF SCOPE (stress): largest ceiling difference",
        0.013157894736842146, float(ceiling_gap[~in_scope].max()), csrc,
        "1 of 76 campaigns: the union's masked oracles reach 57, the "
        "unmasked oracle reaches 56. RECORDED, not a stop - see "
        "compare.CEILING_EQUALITY_SPLITS")
    checker.check(
        "OUT OF SCOPE: largest subset-membership difference", 1.0,
        float(campaign_gap[~in_scope].max()), csrc,
        "stress/oracle_reachable is 57 against 56 - the subset IS the reach "
        "set, so its membership moves with the ceiling")
    # 57 > 56 forces the direction, whatever the two sets' overlap is
    stress = both.xs("stress", level="eval_split")
    checker.check(
        "the union's stress reach exceeds the unmasked oracle's", True,
        float(stress.loc[(slice(None), slice(None), "oracle_reachable"),
                         "n_campaigns_u"].max())
        > float(stress.loc[(slice(None), slice(None), "oracle_reachable"),
                           "n_campaigns_c"].max()), csrc,
        "57 > 56, so at least one campaign is reachable in some institution's "
        "MASKED view and not in the unmasked one. The counts cannot say "
        "whether the sets are nested - no artifact records oracle reach per "
        "campaign")
    disagreeing = sorted({
        (split, subset) for (_t, _s, split, subset) in
        both.index[(ceiling_gap > 1e-12) | (campaign_gap > 0)]
    })
    checker.check(
        "the slices that disagree, and only those",
        [["stress", "all"], ["stress", "no_shared_accounts"],
         ["stress", "oracle_reachable"]],
        [list(x) for x in disagreeing], csrc,
        "three of twelve, all on stress; stress/fully_observed agrees at a "
        "ceiling of 0 on both sides, which is the undecidable slice")

    # --- how much of the stress difference is the denominator -----------
    compare_rows = pd.read_csv(REFERENCE / "phase4_compare.csv")
    for point, share in (("total_10", 0.0054), ("f1", 0.0080)):
        left = iso_union[(iso_union.operating_point == point)
                         & (iso_union.eval_split == "stress")
                         & (iso_union.test_subset == "all")].set_index(
                             ["visibility_target", "seed"])
        right = summary[(summary.operating_point == point)
                        & (summary.eval_split == "stress")
                        & (summary.test_subset == "all")].set_index(
                            ["visibility_target", "seed"])
        as_reported = (right.recall_relative_to_ceiling
                       - left.recall_relative_to_ceiling)
        one_denominator = ((right.campaign_recall - left.campaign_recall)
                           / right.oracle_recall)
        checker.check(
            f"stress / all / {point}: the denominator's share of the "
            f"difference", share,
            float((as_reported - one_denominator).mean()), csrc,
            "re-derived by recomputing the same difference over ONE ceiling. "
            "Below the 0.0357 floor, so the stress reading does not rest on "
            "it - but it is of the same order, which is why the slice is "
            "marked rather than quietly reported")

    # --- THE HEADLINE, 4.4's pre-registered outcome ---------------------
    rel = compare_rows[compare_rows.metric == "recall_relative_to_ceiling"]
    for contrast, mean, lo, hi in (
        ("centralized - isolated", 0.308, 0.22, 0.42),
        ("centralized - fedavg", 0.350, 0.26, 0.44),
    ):
        slice_ = rel[(rel.contrast == contrast)
                     & (rel.operating_point == "total_10")
                     & (rel.eval_split == "test")
                     & (rel.test_subset == "all")]
        checker.check(
            f"{contrast}: cells at total_10, test / all", 12,
            int(len(slice_)), "docs/reference/phase4_compare.csv",
            "one per (target, seed); the centralized side is one measurement "
            "replicated, so every bit of spread is the union side's")
        checker.check(
            f"{contrast}: mean difference", mean,
            float(slice_.mean_difference.mean()),
            "docs/reference/phase4_compare.csv",
            "THE STAGE 4.4 RESULT at the primary budget point")
        checker.check(
            f"{contrast}: cells positive", 12,
            int((slice_.mean_difference > 0).sum()),
            "docs/reference/phase4_compare.csv",
            "a consistent sign, which the outcome requires of a majority")
        checker.check(
            f"{contrast}: cells clearing the floor", 12,
            int(slice_.below_resolution_floor.eq(False).sum()),
            "docs/reference/phase4_compare.csv",
            "every one, against a floor of two campaigns")
        checker.check(
            f"{contrast}: range across the twelve cells", [lo, hi],
            [round(float(slice_.mean_difference.min()), 2),
             round(float(slice_.mean_difference.max()), 2)],
            "docs/reference/phase4_compare.csv",
            "against the +0.22 to +0.42 pre-registered on 2026-12-01")
    for contrast, mean in (("centralized - isolated", 0.150),
                           ("centralized - fedavg", 0.105)):
        slice_ = rel[(rel.contrast == contrast)
                     & (rel.operating_point == "f1")
                     & (rel.eval_split == "test")
                     & (rel.test_subset == "all")]
        checker.check(
            f"{contrast}: mean difference at f1", mean,
            float(slice_.mean_difference.mean()),
            "docs/reference/phase4_compare.csv",
            "both gaps shrink at f1 and fedavg closes MORE of it there - the "
            "same f1-versus-budget asymmetry stage 4.2 found and could not "
            "explain. It recurs here and still has no mechanism")

    # --- DETERMINISM: run 1 against run 2, on values -------------------
    run1 = REFERENCE / "phase4_centralized_run1_summary.csv"
    if not run1.exists():
        checker.skip("4.4 determinism", "all",
                     "docs/reference/phase4_centralized_run1_summary.csv",
                     "run 1's rows are not committed")
        return
    first = pd.read_csv(run1)
    dsrc = ("docs/reference/phase4_centralized_run1_summary.csv against "
            "phase4_centralized_summary.csv")
    checker.check(
        "run 1's rows", 1008, len(first), dsrc,
        "the right NUMBER of rows all along - the defect was the label")
    checker.check(
        "run 1's distinct pairing keys", 336,
        int(len(first.groupby(key, dropna=False).size())), dsrc,
        "the collapse itself, kept so the defect is inspectable and the "
        "determinism measurement re-derivable")
    group = ["visibility_target", "operating_point", "eval_split",
             "test_subset"]
    columns = [c for c in first.columns if c != "seed"]
    checker.check(
        "the two runs' column sets agree", True,
        list(first.columns) == list(summary.columns), dsrc,
        "compared column by column below, so a changed set would make the "
        "comparison meaningless")
    g1 = first.groupby(group, dropna=False)
    g2 = summary.groupby(group, dropna=False)
    checker.check(
        "groups the comparison is over", 336, int(len(g1.size())), dsrc,
        "4 targets x 7 points x 3 splits x 4 subsets, three cells each - "
        "keyed on visibility_target, which run 1 never mislabelled")
    moved = 0
    for name, chunk in g1:
        other = g2.get_group(name)
        for column in columns:
            a = sorted(chunk[column].astype(object).where(
                chunk[column].notna(), None).tolist(), key=repr)
            b = sorted(other[column].astype(object).where(
                other[column].notna(), None).tolist(), key=repr)
            if a != b:
                moved += 1
    checker.check(
        "columns that moved between the two refits", 0, moved, dsrc,
        f"every value of all {len(columns)} columns over 336 groups, "
        "compared as a MULTISET so no seed label is needed. Two refits of "
        "the same configuration at the same recorded thread count (4), with "
        "wall clocks 231.9 s and 351.4 s - a 1.52x difference - produced the "
        "same numbers. It bounds run-to-run non-determinism at that thread "
        "count to zero; it does not settle sensitivity to a DIFFERENT thread "
        "count, which is what Phase 3's unrecorded count would have been")


def centralized_proposal(checker: Checker) -> None:
    """Stage 4.4's proposal, 2026-12-01: every figure it quotes.

    The comparator itself - 0.696 / 0.780 at model seed 0, the 0.8928571
    ceiling, the model-seed spread - is already re-derived in
    `phase3_centralized` and is not repeated here. What this section covers is
    what the PROPOSAL adds: the cost of the centralized F1 point, its own
    budget point at 10 a day, the validation curve that makes the wider Phase
    4 grid irrelevant to the chosen tau, the union's level the difference is
    taken from, and the runtime bracket.
    """
    baseline = REFERENCE / "evaluate_baseline.csv"
    if not baseline.exists():
        checker.skip("4.4 proposal", "all", "docs/reference/evaluate_baseline.csv",
                     "file missing")
        return

    base = pd.read_csv(baseline)
    src = "docs/reference/evaluate_baseline.csv"
    f1 = base[(base.variant == "xgboost_centralized")
              & (base.lookback_h == 48) & (base.split == "test")
              & (base.test_subset == "all") & (base.seed == 0)]
    how = "Phase 3's centralized L=48 seed 0, test, subset all"

    checker.check(
        "the centralized F1 point's chosen tau", 0.99,
        float(f1.tau.iloc[0]), src,
        how + "; interior to BOTH grids, which is why a wider search cannot "
        "move it")
    checker.check(
        "what the centralized F1 point COSTS, per day", 10.53,
        float(f1.false_alarms_per_day.iloc[0]), src,
        how + "; the cost asymmetry at `f1` is the UNION's, not this arm's",
        tol=5e-3)

    budgets = REFERENCE / "evaluate_baseline_budgets.csv"
    if budgets.exists():
        b = pd.read_csv(budgets)
        b = b[(b.variant == "xgboost_centralized") & (b.lookback_h == 48)
              & (b.seed == 0) & (b.split == "test") & (b.budget_per_day == 10)]
        bsrc = "docs/reference/evaluate_baseline_budgets.csv"
        checker.check(
            "centralized at its own 10/day budget, campaigns detected", 36,
            int(b.n_detected.iloc[0]), bsrc,
            "of 56; the point the primary comparison is against")
        checker.check(
            "centralized at 10/day, raw recall", 0.642857,
            float(b.campaign_recall.iloc[0]), bsrc, "36 of 56")
        checker.check(
            "centralized at 10/day, as a fraction of the ceiling", 0.72,
            float(b.campaign_recall.iloc[0]) / 0.8928571428571429, bsrc,
            "against the 0.8928571 ceiling - the expected level of the arm "
            "the union is differenced from at total_10", tol=5e-3)
        checker.check(
            "what that budget point costs, per day", 7.58,
            float(b.false_alarms_per_day.iloc[0]), bsrc,
            "UNDER its own 10-a-day budget, which is why 'fragmentation is "
            "free' is a declared possible outcome rather than an absurd one",
            tol=5e-3)
        checker.check(
            "budget points in the Phase 3 record that carry a test_subset", 0,
            int("test_subset" in pd.read_csv(budgets).columns), bsrc,
            "the reason the measurement is re-run rather than cited: "
            "total_10 on subset `all` is in the record and total_10 on "
            "`oracle_reachable` is nowhere")

    # the validation curve, which pre-excludes the benign explanation
    curve = REFERENCE / "evaluate_baseline_tau_curve.csv"
    if curve.exists():
        c = pd.read_csv(curve)
        c = c[(c.variant == "xgboost_centralized") & (c.lookback_h == 48)
              & (c.seed == 0)].sort_values("tau")
        csrc = "docs/reference/evaluate_baseline_tau_curve.csv"
        peak = c.loc[c.campaign_f1.idxmax()]
        checker.check(
            "the tau that maximises validation F1", 0.99, float(peak.tau),
            csrc, "the selection rule is campaign F1 on validation, so this "
            "is what the run should choose")
        checker.check(
            "validation F1 at that tau", 0.5886, float(peak.campaign_f1),
            csrc, "the bar anything above 0.9999 would have to beat",
            tol=5e-3)
        top = c[c.tau == 0.9999]
        checker.check(
            "validation F1 at the TOP of Phase 3's grid", 0.0741,
            float(top.campaign_f1.iloc[0]), csrc,
            "8x below the peak, with recall 0.0385 and no alerts at all - so "
            "the six Phase 4 taus ABOVE this cannot win", tol=5e-3)
        checker.check(
            "taus above the peak with higher validation F1", 0,
            int((c[c.tau > 0.99].campaign_f1 > float(peak.campaign_f1)).sum()),
            csrc,
            "the curve falls monotonically from 0.99, which is what removes "
            "the one benign explanation a failed reproduction check could "
            "have")
        checker.check(
            "Phase 3's grid, in points", 16, int(c.tau.nunique()), csrc,
            "against Phase 4's 22")
        grid = list(evaluation.MODEL_TAU_GRID)
        checker.check(
            "Phase 4's grid is a SUPERSET of Phase 3's", 0,
            len([t for t in c.tau.unique() if t not in grid]),
            "evaluation.MODEL_TAU_GRID",
            "Phase 3 taus missing from Phase 4's grid; a tau that could not "
            "be chosen again would make the arms incomparable")
        checker.check(
            "the extra Phase 4 taus, all above Phase 3's top", 6,
            len([t for t in grid if t > 0.9999]),
            "evaluation.MODEL_TAU_GRID",
            "0.99995 to 0.9999999, every one in the region where this "
            "booster raises no alerts")

    # the union's level, which is the other side of the difference
    union_path = REFERENCE / "phase4_isolated_union.csv"
    if union_path.exists():
        u = pd.read_csv(union_path)
        usrc = "docs/reference/phase4_isolated_union.csv"
        total10 = u[(u.eval_split == "test") & (u.test_subset == "all")
                    & (u.operating_point == "total_10")]
        f1u = u[(u.eval_split == "test") & (u.test_subset == "all")
                & (u.operating_point == "f1") & (u.visibility_target == 1.0)]
        checker.check(
            "the isolated union at total_10, lowest of the twelve cells", 0.30,
            float(total10.recall_relative_to_ceiling.min()), usrc,
            "relative recall; the level the centralized arm is differenced "
            "FROM, never the per-institution mean")
        checker.check(
            "the isolated union at total_10, highest", 0.50,
            float(total10.recall_relative_to_ceiling.max()), usrc,
            "so the expected gap is 0.72 - (0.30 to 0.50)")
        gap_low = 0.72 - float(total10.recall_relative_to_ceiling.max())
        gap_high = 0.72 - float(total10.recall_relative_to_ceiling.min())
        checker.check(
            "expected centralized - union(isolated), narrow end", 0.22,
            gap_low, usrc, "relative recall at the primary point", tol=5e-3)
        checker.check(
            "expected centralized - union(isolated), wide end", 0.42,
            gap_high, usrc, "relative recall at the primary point", tol=5e-3)
        checker.check(
            "that gap as a multiple of the two-campaign floor, narrow end",
            5.5, gap_low / 0.04, usrc,
            "the floor on test / subset all is 0.04 relative", tol=5e-3)
        checker.check(
            "the same, wide end", 10.5, gap_high / 0.04, usrc,
            "an effect this far above the floor is what makes the primary "
            "outcome the one the committed numbers predict", tol=5e-3)
        checker.check(
            "what the union SPENDS at total_10, lowest", 1.68,
            float(total10.false_alarms_per_day.min()), usrc,
            "of a 10-a-day budget - under-spent, against centralized's 7.58",
            tol=5e-3)
        checker.check(
            "what the union SPENDS at total_10, highest", 4.00,
            float(total10.false_alarms_per_day.max()), usrc,
            "still under budget in every cell")
        checker.check(
            "what the union's F1 point costs at target 1.0, lowest", 1321.47,
            float(f1u.false_alarms_per_day.min()), usrc,
            "against centralized's 10.53, which is why `f1` is read within a "
            "target only and total_10 stays primary", tol=5e-3)
        checker.check(
            "the same, highest", 2119.16,
            float(f1u.false_alarms_per_day.max()), usrc, "the same point",
            tol=5e-3)

    # the runtime bracket, and the sample figure that is only an indication
    chain = REFERENCE / "phase4_chain_sample.json"
    if chain.exists():
        timings = json.loads(chain.read_text(encoding="utf-8"))["timings"]
        step = {t["step"]: float(t["seconds"]) for t in timings}
        iso = [v for k, v in step.items()
               if k.endswith(" isolated") and not k.endswith("train isolated")]
        csrc = "docs/reference/phase4_chain_sample.json"
        checker.check(
            "the sample's centralized evaluation, in seconds", 24.3,
            step.get("evaluate centralized"), csrc,
            "DEVELOPMENT ONLY. One detection run, replicated - the figure "
            "the proposal quotes as an indication and not as a budget")
        checker.check(
            "the sample's cheapest isolated cell, for the ratio", 112.7,
            min(iso) if iso else None, csrc, "eight institutions")
        checker.check(
            "the sample's dearest isolated cell", 173.6,
            max(iso) if iso else None, csrc, "eight institutions")
        checker.check(
            "centralized as a fraction of an isolated cell, on the sample",
            0.14, step.get("evaluate centralized") / max(iso) if iso else None,
            csrc,
            "0.14-0.22 of a cell. Applied to the full data this is 6-10 min, "
            "which the proposal states as an indication because this is the "
            "same cross-scale borrow that failed by 1.32x on 2026-11-30",
            tol=5e-3)


    # --- the train leg, and why 4.4 needs one at all --------------------
    # Established 2026-12-01: Phase 3's centralized booster was written
    # inside the stage 3.3 session and never kept, so 4.4 refits it. These
    # pin both halves - that it was written, and that nothing asked for it
    # to be saved - because the second is what makes the first irrelevant.
    train_csv = REFERENCE / "train_baseline.csv"
    if train_csv.exists():
        t = pd.read_csv(train_csv)
        row = t[(t.variant == "xgboost_centralized") & (t.lookback_h == 48)
                & (t.seed == 0)]
        tsrc = "docs/reference/train_baseline.csv"
        checker.check(
            "where Phase 3 WROTE the centralized booster",
            "/kaggle/working/models/xgboost_centralized_L48_s0",
            str(row.model_dir.iloc[0]), tsrc,
            "it was written - inside the session, to the session's own "
            "working directory, which is not the same as being kept")
        checker.check(
            "rows the full training matrix produced, L=48", 9111385,
            int(row.n_rows.iloc[0]), tsrc,
            "what the refit has to featurise again; the memory peak below "
            "is this matrix")


    # --- what session F can pre-exclude, and what it cannot -------------
    # Asked 2026-12-04: the xgboost version IS recorded on both sides, unlike
    # the thread count, so F can compare it and rule that explanation in or
    # out before the comparison rather than after.
    if train_csv.exists():
        versions = sorted(pd.read_csv(train_csv).xgboost_version.unique())
        checker.check(
            "the xgboost version Phase 3's boosters were fit under",
            ["3.4.1"], [str(v) for v in versions],
            "docs/reference/train_baseline.csv",
            "one value across all 20 boosters. Kaggle runs the latest "
            "container image, so F's session weeks later may differ - and "
            "because this is recorded, a mismatch is an ATTRIBUTABLE cause "
            "for a refit deviation rather than an unexplained one")
        columns = [c for c in pd.read_csv(train_csv).columns
                   if "version" in c.lower()]
        checker.check(
            "library versions the Phase 3 record carries", ["xgboost_version"],
            columns, "docs/reference/train_baseline.csv",
            "xgboost and nothing else: numpy and pandas are NOT recorded, so "
            "they stay unattributable like the thread count. F records all "
            "three plus os.cpu_count() so the gap closes going forward")

    report = REFERENCE / "train_baseline.md"
    if report.exists():
        text = report.read_text(encoding="utf-8")
        steps = dict(re.findall(r"^\| ([^|]+?) \| ([\d.]+) \|", text, re.M))
        msrc = "docs/reference/train_baseline.md"
        legs = {
            "build pipeline": 35.7,
            "build training matrix, L=48h": 114.0,
            "train xgboost_centralized, L=48h, seed=0": 234.5,
        }
        for step, claimed in legs.items():
            checker.check(
                f"MEASURED on the full data: {step}", claimed,
                float(steps[step]) if step in steps else None, msrc,
                "from the stage 3.3 timing table; the three steps 4.4's "
                "retrain repeats")
        checker.check(
            "the whole train leg, in minutes", 6.4,
            sum(float(steps[k]) for k in legs if k in steps) / 60, msrc,
            "so the scope grew by a booster and the runtime by six minutes",
            tol=5e-3)
        peaks = [int(m.replace(",", "")) for m in
                 re.findall(r"\| ([\d,]+) MB \|", text)]
        checker.check(
            "the training matrix's true peak memory, MB", 15907,
            max(peaks) if peaks else None, msrc,
            "against a Kaggle CPU session's 30 GB - the largest single step "
            "in F, and larger than anything 4.1 or 4.2 ran, because those "
            "build per-institution views rather than the pooled matrix")

    checker.check(
        "boosters committed to this repository", 0,
        len(list(REFERENCE.rglob("xgb_model.json"))), "docs/reference/",
        "nothing downstream consumed the centralized booster, so nothing "
        "kept it: compare-models reads two outcomes CSVs and no model, and "
        "Phase 4's session A trains its own 96 ISOLATED boosters")

    sheet = BACKEND / "scripts" / "kaggle" / "run_on_kaggle.md"
    if sheet.exists():
        sheet_text = sheet.read_text(encoding="utf-8")
        checker.text(
            "5g runs train and evaluate in ONE session",
            "Run both cells in **one session**, in this order. `train` writes "
            "the models", "run_on_kaggle.md 5g",
            "the booster's whole purpose was served inside that session, "
            "which is why keeping it was never asked for",
            haystack=sheet_text)
        checker.text(
            "5g's what-to-send-back list, which does NOT include the models",
            "`train_baseline.md` and `evaluate_baseline.md`, plus the CSVs",
            "run_on_kaggle.md 5g",
            "pinned as a form of words so that adding the models to the "
            "list later cannot happen silently - the ABSENCE is the evidence "
            "that 4.4 must refit",
            haystack=sheet_text)
        checker.text(
            "the GNN sections DO ask for their output to be saved",
            "**Save the notebook output** so session B can read the models",
            "run_on_kaggle.md 5i", "the contrast that makes 5g's silence "
            "meaningful rather than an omission",
            haystack=sheet_text)

    checker.check(
        "rows the centralized arm produces", 1008, 4 * 3 * 7 * 3 * 4,
        "the frozen grid",
        "4 targets x 3 seeds x 7 points x 3 splits x 4 subsets, paired "
        "against each arm's 1,008 union rows one-to-one")

    # --- and the words, since this is a pre-registration ----------------
    checker.text(
        "4.4's proposal says WHAT is cited and what is refit",
        "**So the honest shape is: the CONFIGURATION is cited, the booster "
        "is refit,", "README stage 4.4",
        "the question is whether the same computation is being repeated; "
        "since 2026-12-01 the answer is that its configuration is, its "
        "booster is not, and its shape changes too")
    checker.text(
        "it says the difference is from the UNION, not the per-institution mean",
        "**It is differenced from the union, never from the per-institution "
        "mean.**", "README stage 4.4",
        "a mean over eight fragmented institutions is the average of a part, "
        "so a centralized model differenced from it compares a whole against "
        "a part")
    checker.text(
        "it says the centralized side carries no variation",
        "**And the centralized side carries no variation.**",
        "README stage 4.4",
        "twelve cells are twelve readings of one measurement, and a reader "
        "must not count them as twelve")
    checker.text(
        "it declares 'fragmentation is free' as a possible outcome in advance",
        "**Declared now as a real possibility, not retrofitted later**",
        "README stage 4.4",
        "the same discipline 4.2's null outcome was declared under")
    checker.text(
        "4.4's proposal is revised to a TRAIN plus an evaluate",
        "**REVISED 2026-12-01, before approval: 4.4 is a TRAIN plus an "
        "evaluate.**", "README stage 4.4",
        "the first version assumed an attachable booster; the repository "
        "says it was written inside the stage 3.3 session and never kept")
    checker.text(
        "it names the retrain-provenance defect AND that it was fixed",
        "A DEFECT found 2026-12-01 while establishing the above, and FIXED",
        "README stage 4.4",
        "the runner printed that the report records a retrain and nothing "
        "made it true - the third instance of the 2026-11-30 pattern, and "
        "the first fixed before it reached a published file")
    checker.text(
        "it says this is the first of the three caught before publication",
        "first to be caught before it reached a published file",
        "README stage 4.4",
        "the other two were found after the figure they touched had been "
        "written up, which is what made them expensive")
    checker.text(
        "the reproduction gate is TWO CAMPAIGNS, not a sub-campaign tolerance",
        "the reproduction check fails at TWO CAMPAIGNS or more",
        "README stage 4.4",
        "5e-3 sits below one campaign of 1/56, so it could only ever fire "
        "on the smallest move the one unexcluded mechanism produces; the "
        "gate is the phase's own frozen floor instead")
    checker.text(
        "it says plainly that the thread count cannot be pre-excluded",
        "cannot be pre-excluded, because no record of Phase 3's",
        "README stage 4.4",
        "nothing in train_baseline.{csv,json,md} records a core or thread "
        "count, and booster_params never sets nthread - so the third "
        "explanation is named as unattributable rather than ruled out")
    checker.text(
        "it pre-excludes the benign explanation for a failed reproduction",
        "explanations for a mismatch are\n  **pre-excluded**",
        "README stage 4.4",
        "a check that can fail for an innocent reason is not a check, so "
        "both innocent reasons are ruled out from committed files first - "
        "the tau from Phase 3's own validation curve, the code from D1's "
        "hash pin - leaving only non-determinism in the refit")


def twelve_cell_fedavg(checker: Checker) -> None:
    """Stage 4.2's twelve-cell report, re-derived from the filed artifacts.

    Session D2 assembled it on 2026-12-04 from its own six cells and D1's six
    reloaded. Everything here reads `docs/reference/phase4_fedavg.*` and, for
    the comparisons, 4.1's committed files beside them. **No 4.2 - 4.1
    difference in a metric is computed here** - that is the `comparison`
    section's job, and this one is the soundness that has to hold before any
    difference may be read.
    """
    stem = "phase4_fedavg"
    source = f"docs/reference/{stem}_*"
    report_path = REFERENCE / f"{stem}.json"
    if not report_path.exists():
        checker.skip("stage 4.2's twelve-cell report", "all", source,
                     "file missing")
        return

    report = json.loads(report_path.read_text(encoding="utf-8"))
    how = "the twelve-cell report's own JSON"

    # --- scope, and which half of it was reloaded ------------------------
    checker.check("4.2 cells in the report", 12, len(report["cells"]), source,
                  how)
    checker.check(
        "4.2 targets", [1.0, 0.75, 0.5, 0.25], report["targets"], source,
        "the frozen grid; a missing target would make the report six cells "
        "calling itself twelve")
    checker.check("4.2 seeds", [0, 1, 2], report["seeds"], source, how)
    checker.check(
        "cells RELOADED from D1 rather than re-run", 6,
        len([c for c in report["cells"] if "reloaded_from" in c]), source,
        "targets 1.0 and 0.75; re-running them would have produced the same "
        "numbers by construction and claimed twelve measurements")
    checker.check(
        "cells D2 evaluated itself", 6,
        len([c for c in report["cells"] if "seconds" in c]), source,
        "targets 0.50 and 0.25")

    # --- the row counts the report is made of ---------------------------
    expected_rows = {
        "institutions": 96, "ceilings": 1152, "taus": 672, "summary": 8064,
        "pooled": 504, "union": 1008, "outcomes": 119132,
    }
    frames = {}
    for name, claimed in expected_rows.items():
        path = REFERENCE / f"{stem}_{name}.csv"
        frames[name] = pd.read_csv(path) if path.exists() else None
        checker.check(
            f"4.2 {name} rows", claimed,
            len(frames[name]) if frames[name] is not None else None,
            f"docs/reference/{stem}_{name}.csv",
            "96 institution-cells is 12 x 8; 672 is that x 7 points; 8,064 is "
            "x 12 (split, subset) slices; 1,152 ceiling rows is 96 x 12; and "
            "119,132 outcome rows is the same count 4.1 wrote, because the "
            "campaigns are the same campaigns")

    inst = frames["institutions"]
    iso_inst = pd.read_csv(REFERENCE / "phase4_isolated_institutions.csv")
    checker.check(
        "4.2 boosters retrained", 0.0, float(inst.train_seconds.sum()), source,
        "the condition reuses session A's 96; a non-zero sum would mean the "
        "arm is not the one the stage specifies")

    # --- the taus, over all twelve this time ----------------------------
    checker.check(
        "4.2's lowest selected tau, over 96 institution-cells", 0.4,
        float(inst.tau_f1.min()), source,
        "D1 measured this over 48; it holds over all 96, so the grid floor "
        "0.05 and its second point 0.1 are never chosen anywhere in 4.2")
    checker.check(
        "4.2 institution-cells with a tau below 0.4", 0,
        int((inst.tau_f1 < 0.4).sum()), source,
        "4.1 chose 0.1 in one cell and 0.05 in another, which is the "
        "pathology the f1 point carried there")

    # --- the exclusion set, which must still be 4.1's two ---------------
    edges = report["tau_at_grid_edge"]
    checker.check("4.2 grid-edge taus, all twelve cells", 2, len(edges),
                  source, how)
    checker.check(
        "and which cells they are", [(1.0, 0, 0), (1.0, 2, 2)],
        sorted((e["visibility_target"], e["seed"], e["institution"])
               for e in edges), source,
        "4.1's own exclusion set, arriving here by RELOAD - both are in D1's "
        "half, and D2's six cells contributed none")
    taus = frames["taus"]
    f1 = taus[taus.operating_point == "f1"]
    undefined = f1[~f1.defined.astype(str).str.lower().eq("true")]
    checker.check("4.2 f1 rows", 96, len(f1),
                  f"docs/reference/{stem}_taus.csv", "one per institution-cell")
    checker.check(
        "4.2 undefined f1 points", ["t100_s0/0", "t100_s2/2"],
        sorted("t%03d_s%d/%d" % (round(float(t) * 100), int(sd), int(i))
               for t, sd, i in zip(undefined.visibility_target,
                                   undefined.seed, undefined.institution)),
        f"docs/reference/{stem}_taus.csv",
        "reason (D) is oracle-driven, so it must be exactly 4.1's two")
    checker.check(
        "4.2 institution-cells with no f1_best_value", 0,
        int(f1.f1_best_value.isna().sum()),
        f"docs/reference/{stem}_taus.csv",
        "the gap 4.1 had to backfill does not recur here")

    # --- the ceilings: the precondition for every difference ------------
    ceil = frames["ceilings"]
    iso_ceil = pd.read_csv(REFERENCE / "phase4_isolated_ceilings.csv")
    keys = ["visibility_target", "seed", "institution", "eval_split",
            "test_subset"]
    merged = ceil.merge(iso_ceil, on=keys, suffixes=("_f", "_i"))
    checker.check(
        "4.2 ceiling rows that pair 1:1 with 4.1's", 1152, len(merged), source,
        "all twelve cells this time, against D1's 576")
    checker.check(
        "4.2 ceiling rows where anything moved", 0,
        sum(int((merged[f"{c}_f"].fillna(-1) != merged[f"{c}_i"].fillna(-1)).sum())
            for c in ("oracle_recall", "n_oracle_reachable", "tier")), source,
        "oracle_recall, n_oracle_reachable and tier over all 1,152: averaging "
        "scores cannot change what an institution can see, and this is the "
        "measurable form of it")

    # --- the 4.1 arm the comparison actually ran against ----------------
    # D2's archive returned the two files its cell `c` had copied out of the
    # clone, and they hashed identically to the committed ones - recorded in
    # the Decision log on 2026-12-04 with all four digests. That equality is
    # history and cannot be recomputed here; what CAN be is that the
    # committed files are still the files those digests were taken from, so
    # the claim "the comparison ran against exactly the published 4.1 arm"
    # stays checkable instead of resting on one measurement.
    for name, digest in (
        ("summary",
         "30f64f7b9228e694ea30eaaf0628e74b9f51bbc0032e9aa7087a0138207949cf"),
        ("union",
         "140e7c6b4bab37d787f32562b2c3ec74116c3486d70903ea0e8d4dc8698427d9"),
    ):
        path = REFERENCE / f"phase4_isolated_{name}.csv"
        checker.check(
            f"the published 4.1 {name}, by sha256", digest,
            hashlib.sha256(path.read_bytes()).hexdigest()
            if path.exists() else None,
            f"docs/reference/phase4_isolated_{name}.csv",
            "the digest D2's own returned copy had, so an edit to the "
            "published 4.1 arm after the comparison ran would show up here "
            "rather than silently changing what 4.2 was measured against")

    # --- the superset claim, which is why D1's files are superseded -----
    d1_path = REFERENCE / "phase4_fedavg_d1_summary.csv"
    if d1_path.exists():
        d1 = pd.read_csv(d1_path)
        summary_keys = ["visibility_target", "seed", "institution",
                        "operating_point", "eval_split", "test_subset"]
        joined = d1.merge(frames["summary"], on=summary_keys,
                          suffixes=("_d1", "_12"), how="left")
        checker.check(
            "D1's summary rows", 4032, len(d1),
            "docs/reference/phase4_fedavg_d1_summary.csv",
            "six cells of the twelve")
        checker.check(
            "D1's rows that pair 1:1 into the twelve-cell report", 4032,
            len(joined), source,
            "a row of D1's missing here would mean the reload lost a cell")
        differing = [
            c for c in d1.columns if c not in summary_keys
            and f"{c}_d1" in joined.columns
            and (joined[f"{c}_d1"].fillna("~").astype(str)
                 != joined[f"{c}_12"].fillna("~").astype(str)).any()
        ]
        checker.check(
            "columns where D1's rows changed on the reload path", [],
            differing, source,
            "carried VERBATIM - cleaner than 4.1's equivalent check, which "
            "found a 1-ULP duration_h drift reloading C1's and C2's cells. "
            "This is what makes D1's session-scoped files superseded rather "
            "than merely older")

    # --- degeneracy and the panel denominators, over four targets -------
    def degenerate(frame, target):
        at = frame[frame.visibility_target == target]
        flagged = at[at.f1_degenerate.astype(str).str.lower().eq("true")]
        return [int((flagged.seed == seed).sum()) for seed in (0, 1, 2)]

    checker.check(
        "4.2 degenerate curves at target 1.0, per seed", [1, 1, 2],
        degenerate(inst, 1.0), source, "of eight institutions each")
    checker.check(
        "4.1's, for the same cells", [2, 1, 2], degenerate(iso_inst, 1.0),
        "docs/reference/phase4_isolated_institutions.csv",
        "one institution's curve stopped being degenerate under averaging")
    checker.check(
        "4.2 degenerate curves at every OTHER target", 0,
        sum(sum(degenerate(inst, t)) for t in (0.75, 0.5, 0.25)), source,
        "the degenerate regime is target 1.0 only, as 4.1 measured and 4.2 "
        "reproduces over all twelve cells")


    # --- the runtime, and the third figure that did not transfer --------
    wall = {(c["target"], c["seed"]): float(c["seconds"])
            for c in report["cells"] if "seconds" in c}
    fed_eval = inst.groupby(["visibility_target", "seed"]).eval_seconds.sum()
    iso_eval = iso_inst.groupby(
        ["visibility_target", "seed"]).eval_seconds.sum()
    d1_cells = [(1.0, 0), (1.0, 1), (1.0, 2), (0.75, 0), (0.75, 1), (0.75, 2)]
    d2_cells = [(0.5, 0), (0.5, 1), (0.5, 2), (0.25, 0), (0.25, 1), (0.25, 2)]
    d2_eval = sum(float(fed_eval[k]) for k in d2_cells)
    d2_iso = sum(float(iso_eval[k]) for k in d2_cells)
    d2_wall = sum(wall[k] for k in d2_cells)
    ratios = [float(fed_eval[k]) / float(iso_eval[k]) for k in d2_cells]
    runtime = "D2's own six cells, from its report and both institutions files"

    checker.check(
        "D2's six cells, hours of EVAL", 6.784, d2_eval / 3600, source, runtime)
    checker.check(
        "D2's six cells, hours of WALL clock", 7.197, d2_wall / 3600, source,
        "against an estimate of 5.56-6.52 h ratio-based and 6.30-6.47 h "
        "direct - over the top of both")
    checker.check(
        "how far over the direct estimate's top it came", 11.2,
        100 * (d2_wall / 3600 / 6.474 - 1), source, "per cent", tol=5e-3)
    checker.check(
        "4.1's eval for the same six cells, hours", 4.013, d2_iso / 3600,
        "docs/reference/phase4_isolated_institutions.csv", runtime)
    checker.check(
        "fedavg / isolated on D2's cells, aggregate", 1.690, d2_eval / d2_iso,
        source,
        "against D1's 1.434 - the per-cell maximum is 1.749, which is the "
        "figure a reader of one cell would quote")
    checker.check(
        "the same, lowest cell", 1.633, min(ratios), source, runtime)
    checker.check(
        "the same, highest cell", 1.749, max(ratios), source, runtime)
    checker.check(
        "wall / eval on D2's cells, aggregate", 1.0608, d2_wall / d2_eval,
        source,
        "inside the sample's 1.058-1.074 for the SECOND time, after D1's "
        "1.0636: the clock-to-clock ratio keeps transferring where the "
        "workload ratios do not")

    # the +/-1.5% claim, which was measured on two targets and used on four
    everywhere = d1_cells + d2_cells
    spread = lambda cells: 100 * (                       # noqa: E731
        max(float(fed_eval[k]) for k in cells)
        / min(float(fed_eval[k]) for k in cells) - 1) / 2
    checker.check(
        "fedavg's per-cell eval spread over D1's two targets", 1.5,
        spread(d1_cells), source,
        "the figure 4.2's estimate leaned on, and it is correct - for those "
        "two targets", tol=5e-2)
    checker.check(
        "the same over all FOUR targets", 8.5, spread(everywhere), source,
        "nearly six times as wide. The cost is target-dependent: ~3,552-3,656 "
        "s a cell at targets 1.0 and 0.75 against ~4,023-4,158 s at 0.50 and "
        "0.25, so a lower visibility target costs MORE, and a figure measured "
        "on two targets did not survive the other two", tol=5e-2)
    checker.check(
        "the twelve cells' total eval, hours", 12.795,
        sum(float(fed_eval[k]) for k in everywhere) / 3600, source,
        "what stage 4.2 cost to evaluate, over two sessions")

    pooled = frames["pooled"]
    raw = pooled[(pooled.metric == "campaign_recall")
                 & (pooled.operating_point != "f1")]
    rel = pooled[(pooled.metric == "recall_relative_to_own_ceiling")
                 & (pooled.operating_point != "f1")]
    short = rel[rel.n_institutions_in_mean != 8]
    checker.check(
        "4.2 budget rows of raw recall NOT over all eight institutions", 0,
        int((raw.n_institutions_in_mean != 8).sum()),
        f"docs/reference/{stem}_pooled.csv",
        "216 rows: 12 cells x 6 budget points x 3 splits")
    checker.check(
        "4.2 budget rows of RELATIVE recall over seven", 12, len(short),
        f"docs/reference/{stem}_pooled.csv",
        "the zero-val-ceiling case, inherited from the visibility assignment "
        "- the same twelve rows 4.1 and D1 carry")
    checker.check(
        "and which cells and split those are", [(1.0, 0, "val"), (1.0, 2, "val")],
        sorted(set(zip(short.visibility_target, short.seed, short.eval_split))),
        f"docs/reference/{stem}_pooled.csv",
        "val only, so test and stress are unaffected")


def comparison(checker: Checker) -> None:
    """The 4.2 - 4.1 comparison, re-derived from `phase4_compare.*`.

    The first and only place a difference between the arms exists. This
    section covers what the comparison IS - its pairing, its provenance
    counts, its floor verdicts and their denominators - which is what has to
    hold before the verdict is read off it.
    """
    source = "docs/reference/phase4_compare.*"
    path = REFERENCE / "phase4_compare.json"
    if not path.exists():
        checker.skip("the 4.2 - 4.1 comparison", "all", source, "file missing")
        return

    report = json.loads(path.read_text(encoding="utf-8"))
    rows = pd.read_csv(REFERENCE / "phase4_compare.csv")
    head = pd.read_csv(REFERENCE / "phase4_compare_headline.csv")

    # --- what was compared against what --------------------------------
    checker.check(
        "arms present in the comparison", ["fedavg", "isolated"],
        sorted(report["conditions_present"]), source,
        "4.3's two arms and centralized are absent, and that is reported "
        "rather than silent")
    checker.check(
        "the centralized arm", True, bool(report["centralized_present"]),
        source, "session F ran 2026-12-06, so 4.4's two contrasts are here; "
        "this check read False until then")
    checker.check(
        "contrasts listed as skipped", 4, len(report["skipped"]), source,
        "4.3's four and only those - dropping 4.3 leaves a complete result "
        "with the gaps NAMED, which is what makes it droppable")
    checker.check(
        "contrasts actually computed",
        ["centralized - fedavg", "centralized - isolated",
         "fedavg - isolated"],
        sorted(rows.contrast.unique()), source,
        "4.2's one plus 4.4's two, each against an arm's union")

    # --- the pairing, against what the proposal pre-registered ----------
    prov = {(p["contrast"], p["unit"]): p for p in report["provenance"]}
    for unit, grid, compared in (("per_institution", 8064, 8040),
                                 ("union", 1008, 1008)):
        row = prov.get(("fedavg - isolated", unit))
        checker.check(
            f"{unit}: cells in the grid", grid,
            row["cells_in_grid"] if row else None, source,
            "12 x 8 x 7 x 12 per institution, 12 x 7 x 12 for the union")
        checker.check(
            f"{unit}: pairs compared", compared,
            row["pairs_compared"] if row else None, source,
            "8,040 is 8,064 minus the two excluded institution-cells' 12 "
            "(split, subset) rows each - pre-registered 2026-11-28 and met "
            "exactly")
        checker.check(
            f"{unit}: pairs dropped as undefined on one side", 0,
            row["pairs_dropped_undefined_on_one_side"] if row else None,
            source,
            "both arms exclude the same institutions, so no pair is "
            "half-defined")
        for column in ("n_campaigns", "oracle_recall"):
            checker.check(
                f"{unit}: {column} disagreement between the arms", 0.0,
                (row["denominator_disagreement"] or {}).get(column)
                if row else None, source,
                "the floor is computed from these, so a disagreement would "
                "mean the two sides were floored against different "
                "denominators")

    ceilings = report["checks"]["ceilings_agree_across_conditions"]
    checker.check(
        "ceiling cells checked per arm", [1152, 1152],
        [ceilings["n_ceiling_cells"]["fedavg"],
         ceilings["n_ceiling_cells"]["isolated"]], source, "all twelve cells")
    checker.check(
        "max ceiling disagreement across the arms", 0.0,
        float(ceilings["max_disagreement"]), source,
        "`compare.check_ceilings_agree` raises above 0, so this passing is "
        "the condition under which any difference may be read at all")
    checker.check(
        "columns that agreement was checked on", ["n_campaigns", "oracle_recall"],
        sorted(ceilings["columns_checked"]), source,
        "n_campaigns was added 2026-11-30: it must agree for the same reason "
        "the ceiling must, and until then nothing checked it")

    # --- the shape of the output ----------------------------------------
    checker.check("comparison rows", 7728, len(rows), source,
                  "(1,008 + 924) x four (contrast, unit) families: 4.2 at "
                  "two units, and each of 4.4's two contrasts at one")
    FAMILIES = (
        ("fedavg - isolated", "per_institution"),
        ("fedavg - isolated", "union"),
        ("centralized - isolated", "union_vs_centralized"),
        ("centralized - fedavg", "union_vs_centralized"),
    )
    for contrast, unit in FAMILIES:
        family = rows[(rows.contrast == contrast) & (rows.unit == unit)]
        checker.check(
            f"{contrast} [{unit}]: raw-recall difference rows", 1008,
            int((family.metric == "campaign_recall").sum()), source,
            "one per cell, point, split and subset")
        checker.check(
            f"{contrast} [{unit}]: relative-recall difference rows", 924,
            int((family.metric == "recall_relative_to_ceiling").sum()),
            source,
            "1,008 minus the 84 on stress/fully_observed, whose oracle "
            "ceiling is 0 - so the metric is undefined there rather than zero")
    checker.check(
        "headline rows", 96, len(head),
        "docs/reference/phase4_compare_headline.csv",
        "2 primary points x 12 cells x the four (contrast, unit) families, "
        "relative recall on test / subset all; 48 before 4.4 ran")

    # --- the floor, and the 2026-11-30 pre-registration -----------------
    counts = report["floor_decision_counts"]
    checker.check("floor_campaigns in the report", 2,
                  report["floor_campaigns"], source, "the quantity, not a recall")
    checker.check(
        "UNDECIDABLE rows, raw recall", 336,
        counts["campaign_recall"]["undecidable"], source,
        "84 per (contrast, unit) family, four of them. Read 168 until 4.4 "
        "ran, which is why the pre-registered figure is checked separately "
        "below rather than being replaced by this one")
    checker.check(
        "UNDECIDABLE rows, raw recall, STAGE 4.2's OWN", 168,
        int((rows.below_resolution_floor.isna()
             & (rows.contrast == "fedavg - isolated")).sum()), source,
        "84 per-institution groups and 84 union rows - the number "
        "pre-registered on 2026-11-30, before the comparison existed, and met "
        "exactly. Pinned to 4.2's contrast so adding an arm cannot quietly "
        "retire the pre-registration")
    checker.check(
        "and which slice they are", ["stress/fully_observed"],
        counts["campaign_recall"]["undecidable_slices"], source,
        "it holds two campaigns, so two campaigns is everything it can "
        "express - a property of the slice, not of either arm")
    checker.check(
        "UNDECIDABLE rows, relative recall", 0,
        counts["recall_relative_to_ceiling"]["undecidable"], source,
        "that slice has no relative rows at all, which was pre-registered too")
    for metric in ("campaign_recall", "recall_relative_to_ceiling"):
        c = counts[metric]
        checker.check(
            f"{metric}: below_floor + at_or_above_floor equals DECIDABLE",
            c["decidable"], c["below_floor"] + c["at_or_above_floor"], source,
            "if it summed to `rows` an undecidable row would have landed in "
            "one of the two directions")
        checker.check(
            f"{metric}: rows carrying a floor", c["rows"], c["with_floor"],
            source, "every row with a difference has a denominator for it")
    checker.check(
        "rows with a floor verdict of neither kind", 336,
        int(rows.below_resolution_floor.isna().sum()), source,
        "the undecidable ones, counted off the CSV rather than the JSON")
    for contrast, unit in FAMILIES:
        checker.check(
            f"{contrast} [{unit}]: undecidable rows", 84,
            int((rows.below_resolution_floor.isna()
                 & (rows.contrast == contrast)
                 & (rows.unit == unit)).sum()), source,
            "stress/fully_observed at seven points over twelve cells - a "
            "property of the slice, so every family has exactly the same 84")

    # --- THE VERDICT, and the reading that did not survive it -----------
    # Added 2026-12-04 with the write-up, not after it. Everything below is
    # read off phase4_compare.csv and the two arms' taus.
    rel = rows[rows.metric == "recall_relative_to_ceiling"]
    raw = rows[rows.metric == "campaign_recall"]

    def at(frame, unit, point, split="test", subset="all"):
        return frame[(frame.unit == unit)
                     & (frame.operating_point == point)
                     & (frame.eval_split == split)
                     & (frame.test_subset == subset)]

    primary = at(rel, "per_institution", "total_10")
    checker.check(
        "THE PRIMARY POINT: per-institution total_10, mean difference",
        -0.0145, float(primary.mean_difference.mean()), source,
        "relative recall, test / subset all, over the twelve cells - the "
        "quantity 4.2's proposal pre-registered its verdict on", tol=5e-3)
    checker.check(
        "the same, raw campaign recall", -0.0050,
        float(at(raw, "per_institution", "total_10").mean_difference.mean()),
        source, "both metrics point the same way", tol=5e-3)
    checker.check(
        "cells where the primary difference is POSITIVE", 4,
        int((primary.mean_difference > 0).sum()), source,
        "against 8 negative - no consistent sign, which the pre-registration "
        "required for any verdict of effect")
    checker.check(
        "cells where the primary difference clears its own floor", 0,
        int(primary.below_resolution_floor.eq(False).sum()), source,
        "zero of twelve: this is the pre-registered DOES NOT WORK outcome, "
        "declared 2026-11-14")
    everywhere = rel[(rel.unit == "per_institution")
                     & (rel.operating_point == "total_10")]
    checker.check(
        "per-institution total_10 rows over EVERY slice", 132, len(everywhere),
        source, "12 cells x 11 slices; the twelfth has no relative rows")
    checker.check(
        "and how many of those clear the floor", 0,
        int(everywhere.below_resolution_floor.eq(False).sum()), source,
        "not one, in any split or subset - the verdict is not a property of "
        "the headline slice")

    # the union at the same point, which is worse than null
    union_primary = at(rel, "union", "total_10")
    checker.check(
        "the UNION at total_10, mean difference", -0.0417,
        float(union_primary.mean_difference.mean()), source,
        "below the pre-registered -0.0357 line, where the per-institution "
        "mean is inside it", tol=5e-3)
    checker.check(
        "the same, raw", -0.0372,
        float(at(raw, "union", "total_10").mean_difference.mean()), source,
        "also past the line", tol=5e-3)
    union_all = rel[(rel.unit == "union")
                    & (rel.operating_point == "total_10")]
    cleared = union_all[union_all.below_resolution_floor.eq(False)]
    checker.check(
        "union total_10 cells clearing the floor, over every slice", 67,
        len(cleared), source,
        "of 132 - half of them, where the per-institution unit has none")
    checker.check(
        "of those, how many are NEGATIVE", 51,
        int((cleared.mean_difference < 0).sum()), source,
        "against 16 positive, a 3:1 split: at the panel's tightest budget "
        "averaging costs union recall more often than it buys it")

    # the f1-vs-total_10 gap: real, and not what it was read as
    checker.check(
        "f1, per-institution, mean difference", 0.0404,
        float(at(rel, "per_institution", "f1").mean_difference.mean()), source,
        "10 of 12 positive", tol=5e-3)
    checker.check(
        "f1, union, mean difference", 0.0450,
        float(at(rel, "union", "f1").mean_difference.mean()), source,
        "9 of 12 positive", tol=5e-3)
    checker.check(
        "f1's negative cells, per-institution", [(0.75, 2), (1.0, 2)],
        sorted((float(t), int(sd)) for t, sd in zip(
            at(rel, "per_institution", "f1").query("mean_difference < 0")
            .visibility_target,
            at(rel, "per_institution", "f1").query("mean_difference < 0").seed)),
        source,
        "NOT both at target 1.0: one is at 0.75, which the first reading of "
        "these rows had wrong")
    checker.check(
        "f1's negative cells, union", [(1.0, 0), (1.0, 2)],
        sorted((float(t), int(sd)) for t, sd in zip(
            at(rel, "union", "f1").query("mean_difference < 0").visibility_target,
            at(rel, "union", "f1").query("mean_difference < 0").seed)),
        source, "both at target 1.0 in this unit")

    gaps = {}
    for unit in ("per_institution", "union"):
        values = []
        for _, g in rel[rel.unit == unit].groupby(["eval_split", "test_subset"]):
            values.append(
                g[g.operating_point == "f1"].mean_difference.mean()
                - g[g.operating_point == "total_10"].mean_difference.mean())
        gaps[unit] = values
    checker.check(
        "slices where f1 exceeds total_10, per-institution", 11,
        sum(1 for v in gaps["per_institution"] if v > 0), source,
        "all eleven: the gap itself is robust, whatever explains it")
    checker.check(
        "the narrowest such gap, per-institution", 0.0550,
        min(gaps["per_institution"]), source, "and the widest is 0.0952",
        tol=5e-3)

    # the budget point that beats f1, which is what the reading cannot survive
    best = at(rel, "per_institution", "per_inst_50")
    checker.check(
        "per_inst_50, per-institution, mean difference", 0.0652,
        float(best.mean_difference.mean()), source,
        "a BUDGET point, larger than f1's 0.0404", tol=5e-3)
    checker.check(
        "per_inst_50 cells that are positive", 11,
        int((best.mean_difference > 0).sum()), source,
        "of twelve, against f1's 10 - more consistent as well as larger")
    checker.check(
        "per_inst_50 cells clearing the floor, per-institution", 4,
        int(best.below_resolution_floor.eq(False).sum()), source,
        "the only per-institution point in the grid where any cell clears "
        "it; f1 clears it in none")
    checker.check(
        "slices where per_inst_50 beats f1, per-institution", 11,
        sum(1 for _, g in rel[rel.unit == "per_institution"].groupby(
            ["eval_split", "test_subset"])
            if g[g.operating_point == "per_inst_50"].mean_difference.mean()
            > g[g.operating_point == "f1"].mean_difference.mean()), source,
        "eleven of eleven. A budget point dominating f1 everywhere is what "
        "the threshold-stability reading cannot survive: it requires the "
        "effect to vanish where tau is set by a budget")

    # the one slice where the primary point reverses
    reversal = at(rel, "per_institution", "total_10", subset="no_shared_accounts")
    checker.check(
        "total_10 on test / no_shared_accounts, per-institution", 0.0209,
        float(reversal.mean_difference.mean()), source,
        "the one slice where the primary point goes positive, 9 of 12 cells",
        tol=5e-3)

    # --- the taus: the reading's two premises, both measured ------------
    iso_taus = REFERENCE / "phase4_isolated_taus.csv"
    fed_taus = REFERENCE / "phase4_fedavg_taus.csv"
    if iso_taus.exists() and fed_taus.exists():
        keys = ["visibility_target", "seed", "institution", "operating_point"]
        paired_taus = (pd.read_csv(iso_taus)[keys + ["tau"]]
                       .merge(pd.read_csv(fed_taus)[keys + ["tau"]], on=keys,
                              suffixes=("_iso", "_fed")))
        tsrc = "docs/reference/phase4_{isolated,fedavg}_taus.csv"
        checker.check(
            "institution-cells where BOTH arms chose the same tau at total_10",
            4,
            int((paired_taus[paired_taus.operating_point == "total_10"]
                 .pipe(lambda g: g.tau_iso == g.tau_fed)).sum()), tsrc,
            "of 96. The reading's premise was that a budget 'sets tau, so "
            "selection is removed' - it does not: the budget fixes the alert "
            "VOLUME and each arm solves for its own cut")
        checker.check(
            "the same at per_inst_50", 0,
            int((paired_taus[paired_taus.operating_point == "per_inst_50"]
                 .pipe(lambda g: g.tau_iso == g.tau_fed)).sum()), tsrc,
            "not one of 96; selection is as active at a budget point as at f1")
        lower = {
            point: int((g.tau_fed < g.tau_iso).sum())
            for point, g in paired_taus.groupby("operating_point")
        }
        checker.check(
            "the fewest cells where 4.2's tau is LOWER, over the seven points",
            88, min(lower.values()), tsrc,
            "88 to 96 of 96 at every point - averaging compresses the score "
            "distribution, so the same volume needs a lower cut. Universal, "
            "which is why it cannot explain an f1-versus-budget asymmetry")

        iso_sum = REFERENCE / "phase4_isolated_summary.csv"
        fed_sum = REFERENCE / "phase4_fedavg_summary.csv"
        if iso_sum.exists() and fed_sum.exists():
            skeys = ["visibility_target", "seed", "institution",
                     "operating_point", "eval_split", "test_subset"]
            take = skeys + ["recall_relative_to_ceiling", "defined"]
            per_cell = (pd.read_csv(iso_sum)[take]
                        .merge(pd.read_csv(fed_sum)[take], on=skeys,
                               suffixes=("_iso", "_fed")))
            per_cell = per_cell[
                per_cell.defined_iso.astype(str).str.lower().eq("true")
                & per_cell.defined_fed.astype(str).str.lower().eq("true")]
            per_cell = per_cell[(per_cell.operating_point == "f1")
                                & (per_cell.eval_split == "test")
                                & (per_cell.test_subset == "all")].merge(
                paired_taus[paired_taus.operating_point == "f1"]
                .drop(columns="operating_point"),
                on=["visibility_target", "seed", "institution"])
            per_cell["gain"] = (per_cell.recall_relative_to_ceiling_fed
                                - per_cell.recall_relative_to_ceiling_iso)
            sick = per_cell[per_cell.tau_iso <= 0.2]
            well = per_cell[per_cell.tau_iso > 0.9]
            ssrc = "docs/reference/phase4_{isolated,fedavg}_summary.csv"
            checker.check(
                "institution-cells where 4.1's f1 tau was at or below 0.2", 3,
                len(sick), ssrc,
                "the pathological ones the reading said the gain came from")
            checker.check(
                "4.2's mean gain in exactly those cells", -0.2436,
                float(sick.gain.mean()), ssrc,
                "NEGATIVE, and 0 of 3 positive: the gain is absent precisely "
                "where 4.1 was pathological, which is the reverse of the "
                "reading", tol=5e-3)
            checker.check(
                "4.2's mean gain where 4.1's tau was above 0.9", 0.0833,
                float(well.gain.mean()), ssrc,
                "60 cells, 37 of them positive - the gain sits where 4.1 was "
                "ALREADY well-behaved", tol=5e-3)
            checker.check(
                "correlation between 4.1's tau level and 4.2's gain", 0.376,
                float(per_cell.tau_iso.corr(per_cell.gain)), ssrc,
                "positive: the higher 4.1's threshold, the larger the gain. "
                "The reading predicted the opposite sign", tol=5e-3)

    observed = report["resolution_floor_observed"]
    checker.check(
        "the smallest floor in the report", 0.0263157895,
        observed["campaign_recall"]["min"], source,
        "two campaigns of 76, on the two stress slices")
    checker.check(
        "the largest raw floor", 1.0, observed["campaign_recall"]["max"],
        source, "two campaigns of two - the undecidable slice")
    checker.check(
        "the largest RELATIVE floor", 1.2083333333,
        observed["recall_relative_to_ceiling"]["max"], source,
        "above 1.0 and still clearable, because that metric's range is "
        "1 / oracle_recall rather than 1 - the distinction the 2026-11-30 "
        "span derivation exists for")


def uncommitted_session_b(checker: Checker) -> None:
    """Session B's figures, now re-derivable from the twelve-cell report.

    These ten were the script's whole SKIPPED list: reported into the README
    on 2026-11-15 from CSVs that were never committed, and listed here rather
    than passed, because a figure this script cannot check is a figure the
    README asserts on trust. C3's report carries B's two cells among its
    twelve, so on 2026-11-28 every one of them became derivable from a
    committed file and the list is checked instead of listed. They stay in
    their own section because they are session B's claims about session B,
    not claims the report makes about itself.
    """
    stem = "phase4_isolated"
    source = f"docs/reference/{stem}_*"
    pooled_path = REFERENCE / f"{stem}_pooled.csv"
    if not pooled_path.exists():
        for figure, claimed in (
            ("union test oracle recall (session B)", 0.8928571),
            ("lone institution relative, seed 0", 0.306),
            ("lone institution relative, seed 1", 0.369),
            ("union relative, seed 0", 0.500),
            ("union relative, seed 1", 0.600),
            ("union raw recall, seed 0", 0.446),
            ("union raw recall, seed 1", 0.536),
            ("binding_fraction at per_inst_* on full data", 1.0),
            ("t100_s0 eval_seconds, summed over the eight", 2568.5),
            ("t100_s1 eval_seconds, summed over the eight", 2465.0),
        ):
            checker.skip(
                figure, claimed, "the twelve-cell report (not committed)",
                "reported into the README before any CSV was committed; "
                "re-checkable once C3's report lands",
            )
    else:
        pooled = pd.read_csv(pooled_path)
        union = pd.read_csv(REFERENCE / f"{stem}_union.csv")
        institutions = pd.read_csv(REFERENCE / f"{stem}_institutions.csv")
        how = "session B's two cells inside C3's report, test split, f1 point"

        def union_row(seed, column):
            row = union[(union.visibility_target == 1.0)
                        & (union.seed == seed)
                        & (union.operating_point == "f1")
                        & (union.eval_split == "test")
                        & (union.test_subset == "all")]
            return float(row[column].iloc[0])

        def pooled_mean(seed, metric):
            row = pooled[(pooled.visibility_target == 1.0)
                         & (pooled.seed == seed)
                         & (pooled.operating_point == "f1")
                         & (pooled.eval_split == "test")
                         & (pooled.test_subset == "all")
                         & (pooled.metric == metric)]
            return float(row.mean_over_all_institutions.iloc[0])

        checker.check(
            "union test oracle recall (session B)", 0.8928571,
            union_row(0, "oracle_recall"), source,
            "the union ceiling at target 1.0, now from a committed file",
        )
        for seed, claimed in ((0, 0.306), (1, 0.369)):
            checker.check(
                f"lone institution relative, seed {seed}", claimed,
                pooled_mean(seed, "recall_relative_to_own_ceiling"), source,
                how + " - each institution against ITS OWN ceiling",
                tol=2e-3,
            )
        for seed, claimed in ((0, 0.500), (1, 0.600)):
            checker.check(
                f"union relative, seed {seed}", claimed,
                union_row(seed, "recall_relative_to_ceiling"), source, how,
            )
        for seed, claimed in ((0, 0.446), (1, 0.536)):
            checker.check(
                f"union raw recall, seed {seed}", claimed,
                union_row(seed, "campaign_recall"), source, how, tol=1e-3,
            )
        per_inst = pooled[pooled.operating_point.str.startswith("per_inst")]
        fractions = sorted(per_inst.binding_fraction.dropna().unique())
        checker.check(
            "binding_fraction at per_inst_* on full data", 1.0,
            fractions[0] if len(fractions) == 1 else None, source,
            "every per_inst_* budget binds, in all twelve cells, or this is "
            "not one number",
        )
        # The two per-cell timings that settled WHY session B stopped: at
        # 44-46 min a cell, two cells plus one in flight is ~2.3 h, which
        # excludes the 12 h limit and leaves the low-edge rule as the only
        # cause that fits. `eval_seconds` is per institution, so the figure
        # is the sum over the eight; the ESTIMATED WALL is that sum scaled
        # by the measured 1.08, and the two are not the same number - see
        # the 2026-11-28 correction in the README.
        for seed, summed, wall in ((0, 2568.5, 2774.0), (1, 2465.0, 2662.2)):
            cell_rows = institutions[(institutions.visibility_target == 1.0)
                                     & (institutions.seed == seed)]
            total = float(cell_rows.eval_seconds.sum())
            checker.check(
                f"t100_s{seed} eval_seconds, summed over the eight", summed,
                total, source, "the eight institution rows of that cell",
            )
            checker.check(
                f"t100_s{seed} estimated wall, that sum x 1.08", wall,
                total * 1.08, source,
                "1.08 is the wall-to-eval ratio measured on the dry run",
                tol=1e-3,
            )
            checker.check(
                f"t100_s{seed} estimated wall, in minutes",
                round(wall / 60, 1), round(total * 1.08 / 60, 1), source,
                "the minutes the README quotes beside it",
            )
    checker.check(
        "50/56 is the union ceiling session B reported", 0.8928571, 50 / 56,
        "arithmetic", "50 / 56",
    )
    for label, raw, claimed in (
        ("union seed 0", 0.446, 0.4995), ("union seed 1", 0.536, 0.6003),
        ("centralized five-seed", 0.679, 0.7605),
    ):
        checker.check(
            f"{label}: raw / ceiling reproduces the relative value", claimed,
            raw / (50 / 56), "arithmetic", f"{raw} / (50/56)", tol=1e-3,
        )
    # The calibration factor itself, as an INTERVAL rather than a point. It
    # was measured - both numbers recorded on one run - and the committed
    # pairs make it re-derivable here rather than on whoever's machine has
    # backend/artifacts/phase4_dev/. 1.08 was the point estimate the README
    # carried until 2026-11-28; the measured maximum is 1.074, so it sat
    # marginally ABOVE the range it was supposed to summarise.
    ratios = _cell_wall_ratios()
    if ratios:
        source = "docs/reference/phase4_chain_sample_wall_calibration.csv"
        checker.check("wall-to-eval calibration, cells measured", 4,
                      len(ratios), source,
                      "the four isolated cells of the 1% sample dry run")
        checker.check("wall-to-eval calibration, mean", 1.069,
                      sum(ratios) / len(ratios), source,
                      "mean of the four per-cell ratios", tol=1e-3)
        checker.check("wall-to-eval calibration, lowest", 1.058, min(ratios),
                      source, "t100_s0, the tightest cell", tol=1e-3)
        checker.check("wall-to-eval calibration, highest", 1.074, max(ratios),
                      source, "t050_s0, the loosest cell", tol=1e-3)
        checker.check(
            "the retired 1.08 point estimate sits above that range", "True",
            str(1.08 > max(ratios)), source,
            "why the two cells are now published as intervals",
        )
        # session B's two cells under the whole calibrated range, which is
        # the form the conclusion is stated in: the 12 h limit is excluded
        # at the unscaled sum and at the scaled one alike
        for seed, summed, lo_min, hi_min in (
            (0, 2568.51, 45.3, 46.0), (1, 2464.99, 43.5, 44.1),
        ):
            checker.check(
                f"t100_s{seed} calibrated wall, lower end (minutes)", lo_min,
                summed * min(ratios) / 60, source,
                "the eval sum under the lowest measured ratio", tol=5e-3,
            )
            checker.check(
                f"t100_s{seed} calibrated wall, upper end (minutes)", hi_min,
                summed * max(ratios) / 60, source,
                "the eval sum under the highest measured ratio", tol=5e-3,
            )
        unscaled = (2568.51 + 2464.99 + (2568.51 + 2464.99) / 2) / 3600
        scaled = unscaled * max(ratios)
        checker.check(
            "two cells plus one in flight, UNSCALED sums (hours)", 2.1,
            unscaled, source,
            "the measured sums alone, with the cell in flight at their mean",
            tol=2e-2,
        )
        checker.check(
            "the same, at the top of the calibrated range (hours)", 2.25,
            scaled, source,
            "the conclusion has to hold across the range, not at a point; "
            "the ~2.3 h once quoted came from the retired 1.08 estimate",
            tol=1e-2,
        )
        checker.check(
            "the 12 h session limit is excluded across the whole range",
            "True", str(scaled < 12.0 and unscaled < 12.0), source,
            "which is why the low-edge rule is the only cause that fits",
        )
    else:
        checker.skip(
            "wall-to-eval calibration", "1.058-1.074",
            "docs/reference/phase4_chain_sample_wall_calibration.csv",
            "the committed calibration pairs are missing, and so are the "
            "development artifacts they were taken from",
        )

def session_c1(checker: Checker) -> None:
    """C1's gate evidence: outcome (a), and the cell that produced the
    2026-11-18 reason split.

    Everything here reads the session-scoped artifacts committed on
    2026-11-18. The figures are a single cell of the full data and are
    reported as such - `t100_s2` alone, not a pooled Phase 4 result.
    """
    stem = "phase4_isolated_c1_t100_s2"
    source = f"docs/reference/{stem}_*"
    taus_path = REFERENCE / f"{stem}_taus.csv"
    if not taus_path.exists():
        checker.skip("session C1", "all", source, "file missing")
        return

    taus = pd.read_csv(taus_path)
    f1 = taus[taus.operating_point == "f1"].set_index("institution")
    how = "the f1 rows of t100_s2"

    # --- outcome (a): one low edge, and it is degenerate -----------------
    low = f1[f1.tau_edge.astype(str).str.lower() == "low"]
    checker.check("C1 low-edge F1 taus", 1, int(len(low)), source, how)
    checker.check("C1 low-edge institution", 1, int(low.index[0]), source, how)
    checker.check(
        "C1 institution 1 f1_best_value", 0.0027,
        float(f1.loc[1, "f1_best_value"]), source, how, tol=5e-5,
    )
    checker.check(
        "C1 institution 1 is degenerate", True,
        bool(f1.loc[1, "f1_degenerate"]), source, how,
    )

    # --- the high edge, and why -----------------------------------------
    high = f1[f1.tau_edge.astype(str).str.lower() == "high"]
    checker.check("C1 high-edge F1 taus", 1, int(len(high)), source, how)
    checker.check("C1 high-edge institution", 2, int(high.index[0]), source, how)
    checker.check(
        "C1 institution 2 f1_best_value", 0.0,
        float(f1.loc[2, "f1_best_value"]), source, how,
    )
    checker.check(
        "C1 institution 2 budget points defined", 6,
        int(taus[(taus.institution == 2) & (taus.operating_point != "f1")]
            .defined.astype(bool).sum()),
        source, "the six budget rows of institution 2",
    )

    # --- the curve behind both, from the cell's own JSON -----------------
    report = REFERENCE / f"{stem}.json"
    if report.exists():
        curves = json.loads(report.read_text(encoding="utf-8"))["cells"][0][
            "tau_curves"
        ]
        how_c = "tau_curves in the cell JSON"
        checker.check(
            "C1 institution 2 curve points", 22, len(curves["2"]), source, how_c,
        )
        checker.check(
            "C1 institution 2 curve maximum", 0.0,
            max(r["campaign_f1"] for r in curves["2"]), source, how_c,
        )
        checker.check(
            "C1 institution 2 campaigns ever detected on val", 0,
            max(r["n_detected"] for r in curves["2"]), source, how_c,
        )
        checker.check(
            "C1 institution 1 curve maximum", 0.0027,
            max(r["campaign_f1"] for r in curves["1"]), source, how_c, tol=5e-5,
        )
        checker.check(
            "C1 institution 1 curve is 0 from tau 0.3 up", 0.0,
            max(r["campaign_f1"] for r in curves["1"] if r["tau"] >= 0.3),
            source, how_c,
        )

    # --- the ceiling that drives the first-precedence reason -------------
    ceilings = pd.read_csv(REFERENCE / f"{stem}_ceilings.csv")
    val = ceilings[
        (ceilings.eval_split == "val") & (ceilings.test_subset == "all")
    ].set_index("institution")
    how_v = "the val/all ceiling rows"
    checker.check(
        "C1 institution 2 val oracle recall", 0.0,
        float(val.loc[2, "oracle_recall"]), source, how_v,
    )
    checker.check(
        "C1 institution 2 val campaigns reachable", 0,
        int(val.loc[2, "n_oracle_reachable"]), source, how_v,
    )
    checker.check(
        "C1 institutions with a zero val ceiling", 1,
        int((val.n_oracle_reachable == 0).sum()), source, how_v,
    )

    # --- the pooled F1 mean, and what including the cell would do --------
    summary = pd.read_csv(REFERENCE / f"{stem}_summary.csv")
    for split, claimed_in, claimed_out in (
        ("val", 0.082418, 0.072115),
        ("test", 0.094388, 0.082589),
        ("stress", 0.058271, 0.050987),
    ):
        rows = summary[
            (summary.split == split)
            & (summary.test_subset == "all")
            & (summary.operating_point == "f1")
        ]
        values = rows.campaign_recall.dropna()
        how_p = f"the {split} f1 rows, subset all"
        checker.check(
            f"C1 F1 mean over 7 ({split})", claimed_in, float(values.mean()),
            source, how_p, tol=1e-5,
        )
        checker.check(
            f"C1 F1 mean with institution 2 at recall 0 ({split})",
            claimed_out, float(values.sum() / (len(values) + 1)),
            source, how_p + ", plus one zero", tol=1e-5,
        )
        checker.check(
            f"C1 relative change from including it ({split})", -0.125,
            float(values.sum() / (len(values) + 1)) / float(values.mean()) - 1,
            source, "arithmetic on the two above", tol=1e-9,
        )

    # the two institution-level numbers the README quotes
    test_f1 = summary[
        (summary.split == "test") & (summary.test_subset == "all")
        & (summary.operating_point == "f1")
    ]
    checker.check(
        "C1 institution 1 test recall at f1 (highest of the seven)", 0.2321,
        float(test_f1.set_index("institution").loc[1, "campaign_recall"]),
        source, "the test f1 rows", tol=1e-4,
    )
    checker.check(
        "C1 F1 mean if institution 1 were dropped too", 0.0714,
        float(test_f1[test_f1.institution != 1].campaign_recall.sum() / 6),
        source, "the test f1 rows without institution 1", tol=1e-4,
    )
    test_t10 = summary[
        (summary.split == "test") & (summary.test_subset == "all")
        & (summary.operating_point == "total_10")
    ].set_index("institution")
    checker.check(
        "C1 institution 2 test recall at total_10", 0.0714,
        float(test_t10.loc[2, "campaign_recall"]), source,
        "the test total_10 rows", tol=1e-4,
    )
    checker.check(
        "C1 institutions beating it at total_10 (so: second best)", 1,
        int((test_t10.campaign_recall > test_t10.loc[2, "campaign_recall"]).sum()),
        source, "the test total_10 rows",
    )

    # --- the degeneracy count, before and after the denominator fix ------
    flags = {int(i): bool(v) for i, v in f1.f1_degenerate.items()}
    checker.check(
        "C1 degenerate curves in the cell (2 of 8)", 2,
        sum(1 for v in flags.values() if v), source, how,
    )
    checker.check(
        "C1 panel size the count is now over", 8, len(flags), source, how,
    )
    checker.check(
        "C1 degenerate count as the cell SHIPPED it (1 of 7)", 1,
        sum(1 for i, v in flags.items() if v and i != 2), source,
        how + ", excluding institution 2 as the old denominator did",
    )
    pooled = pd.read_csv(REFERENCE / f"{stem}_pooled.csv")
    shipped = pooled[
        (pooled.operating_point == "f1") & (pooled.metric == "campaign_recall")
    ]
    checker.check(
        "C1 n_institutions_in_mean at f1, as shipped", 7,
        int(shipped.n_institutions_in_mean.iloc[0]), source,
        "the pooled f1 rows as C1 wrote them",
    )
    checker.check(
        "C1 n_f1_degenerate at f1, as shipped", 1,
        int(shipped.n_f1_degenerate.iloc[0]), source,
        "the pooled f1 rows as C1 wrote them - this is the figure the "
        "2026-11-18 denominator fix changes to 2 of 8 from C2 onward",
    )


def session_c2(checker: Checker) -> None:
    """C2's two findings, and the union-ceiling confirmation beside them.

    Six cells at targets 0.75 and 0.50, committed 2026-11-18. The cost
    figures are pinned here because the README now states a rule about them -
    a union F1 number is never quoted without its realised false-alarm rate -
    and a rule whose numbers are not re-derivable is a rule nobody can check.
    """
    stem = "phase4_isolated_c2"
    source = f"docs/reference/{stem}_*"
    taus_path = REFERENCE / f"{stem}_taus.csv"
    if not taus_path.exists():
        checker.skip("session C2", "all", source, "file missing")
        return

    taus = pd.read_csv(taus_path)
    f1 = taus[taus.operating_point == "f1"]
    how = "the f1 tau rows of C2's six cells"

    # --- finding 1: the degenerate regime is target 1.0 only -------------
    checker.check("C2 institution-cells", 48, int(len(f1)), source, how)
    checker.check(
        "C2 cells evaluated", 6,
        int(taus[["visibility_target", "seed"]].drop_duplicates().shape[0]),
        source, "the distinct (target, seed) pairs",
    )
    checker.check(
        "C2 targets", "0.5,0.75",
        ",".join(str(v) for v in sorted(taus.visibility_target.unique())),
        source, "the distinct targets",
    )
    checker.check(
        "C2 degenerate F1 curves", 0,
        int(f1.f1_degenerate.astype(str).str.lower().eq("true").sum()),
        source, how,
    )
    checker.check(
        "C2 F1 points with no flag at all (would hide a degeneracy)", 0,
        int(f1.f1_degenerate.isna().sum()), source, how,
    )
    checker.check(
        "C2 undefined F1 points", 0,
        int((~f1.defined.astype(bool)).sum()), source, how,
    )
    checker.check(
        "C2 tau rows at a grid edge", 0,
        int(taus.tau_edge.notna().sum()), source,
        "every tau row of the six cells",
    )
    checker.check("C2 lowest F1 tau", 0.9, float(f1.tau.min()), source, how)
    checker.check("C2 highest F1 tau", 0.995, float(f1.tau.max()), source, how)
    checker.check(
        "C2 lowest f1_best_value", 0.0317, float(f1.f1_best_value.min()),
        source, how, tol=5e-4,
    )
    checker.check(
        "C2 highest f1_best_value", 0.3226, float(f1.f1_best_value.max()),
        source, how, tol=5e-4,
    )
    budgets = taus[taus.operating_point != "f1"]
    checker.check(
        "C2 budget points", 288, int(len(budgets)), source,
        "the budget tau rows",
    )
    checker.check(
        "C2 budget points that bind", 288,
        int(budgets.budget_binding.astype(str).str.lower().eq("true").sum()),
        source, "the budget tau rows",
    )
    # the exit code, from the artifacts rather than from the expectation
    report = REFERENCE / f"{stem}.json"
    if report.exists():
        payload = json.loads(report.read_text(encoding="utf-8"))
        checker.check(
            "C2 edge taus in its own report (so: exit 0)", 0,
            len(payload["tau_at_grid_edge"]), source,
            "tau_at_grid_edge in the session JSON",
        )
        checker.check(
            "C2 cells in its own report", 6, len(payload["cells"]), source,
            "the cells list in the session JSON",
        )

    # --- finding 2: the union's F1 point costs 20-50x more at target 1.0 -
    union = pd.read_csv(REFERENCE / f"{stem}_union.csv")
    head = union[(union.eval_split == "test") & (union.test_subset == "all")]
    uf1 = head[head.operating_point == "f1"]
    ut10 = head[head.operating_point == "total_10"]
    how_u = "the test/all union rows of C2's six cells"
    checker.check(
        "C2 union F1 cheapest cell", 39.0,
        float(uf1.false_alarms_per_day.min()), source, how_u, tol=5e-3,
    )
    checker.check(
        "C2 union F1 dearest cell", 86.7,
        float(uf1.false_alarms_per_day.max()), source, how_u, tol=5e-3,
    )
    checker.check(
        "C2 union F1 lowest recall", 0.500,
        float(uf1.campaign_recall.min()), source, how_u, tol=5e-3,
    )
    checker.check(
        "C2 union F1 highest recall", 0.625,
        float(uf1.campaign_recall.max()), source, how_u, tol=5e-3,
    )
    checker.check(
        "C2 union total_10 cheapest cell", 1.9,
        float(ut10.false_alarms_per_day.min()), source, how_u, tol=5e-2,
    )
    checker.check(
        "C2 union total_10 dearest cell", 4.0,
        float(ut10.false_alarms_per_day.max()), source, how_u, tol=5e-2,
    )

    # the target-1.0 side of the contrast, from C1's committed cell
    c1_union = REFERENCE / "phase4_isolated_c1_t100_s2_union.csv"
    if c1_union.exists():
        c1 = pd.read_csv(c1_union)
        c1h = c1[(c1.eval_split == "test") & (c1.test_subset == "all")]
        c1f1 = c1h[c1h.operating_point == "f1"].iloc[0]
        how_c = "the test/all union f1 row of t100_s2"
        checker.check(
            "t100_s2 union F1 cost", 2119.2,
            float(c1f1.false_alarms_per_day), source, how_c, tol=5e-4,
        )
        checker.check(
            "t100_s2 union F1 recall", 0.571,
            float(c1f1.campaign_recall), source, how_c, tol=1e-3,
        )
        checker.check(
            "the factor between target 1.0 and the dearest C2 cell", 24.4,
            float(c1f1.false_alarms_per_day)
            / float(uf1.false_alarms_per_day.max()),
            source, "arithmetic on the two above", tol=5e-3,
        )
        checker.check(
            "the factor between target 1.0 and the cheapest C2 cell", 54.3,
            float(c1f1.false_alarms_per_day)
            / float(uf1.false_alarms_per_day.min()),
            source, "arithmetic on the two above", tol=5e-3,
        )
        # the mechanism: one starved institution raises nearly all of it
        c1_summary = pd.read_csv(
            REFERENCE / "phase4_isolated_c1_t100_s2_summary.csv"
        )
        rows = c1_summary[
            (c1_summary.split == "test") & (c1_summary.test_subset == "all")
            & (c1_summary.operating_point == "f1")
        ].set_index("institution")
        checker.check(
            "t100_s2 institution 1's F1 tau", 0.05,
            float(rows.loc[1, "tau"]), source, "the test f1 summary rows",
        )
        checker.check(
            "t100_s2 institution 1's own false alarms a day", 1956.0,
            float(rows.loc[1, "false_alarms_per_day"]), source,
            "the test f1 summary rows", tol=5e-4,
        )
        checker.check(
            "its share of the union's summed volume", 0.923,
            float(rows.loc[1, "false_alarms_per_day"])
            / float(c1f1.summed_false_alarms_per_day),
            source, "arithmetic on the two above", tol=1e-3,
        )

        # the counterfactual behind the PROPOSAL, so the recommendation can
        # be checked rather than taken on trust
        outcomes = pd.read_csv(
            REFERENCE / "phase4_isolated_c1_t100_s2_outcomes.csv"
        )
        f1_test = outcomes[
            (outcomes.operating_point == "f1") & (outcomes.eval_split == "test")
        ]
        members = f1_test[f1_test.institution.astype(str) != "union"]
        detected = {
            str(i): set(g[g.detected.astype(bool)].campaign_id)
            for i, g in members.groupby("institution")
        }
        n_campaigns = f1_test.campaign_id.nunique()
        whole = set().union(*detected.values())
        without_1 = set().union(*[v for k, v in detected.items() if k != "1"])
        how_o = "the per-institution f1/test outcome rows, unioned"
        checker.check(
            "the union's own detection count, recomputed from members", 32,
            len(whole), source, how_o,
        )
        checker.check(
            "the union's F1 recall, recomputed", 0.571,
            len(whole) / n_campaigns, source, how_o, tol=1e-3,
        )
        checker.check(
            "campaigns left if the degenerate institution were dropped", 23,
            len(without_1), source, how_o + ", without institution 1",
        )
        checker.check(
            "union F1 recall if it were dropped", 0.411,
            len(without_1) / n_campaigns, source,
            how_o + ", without institution 1", tol=1e-3,
        )
        checker.check(
            "the cost left if it were dropped (an upper bound)", 163.4,
            float(c1f1.summed_false_alarms_per_day)
            - float(rows.loc[1, "false_alarms_per_day"]),
            source, "summed volume minus institution 1's", tol=5e-3,
        )

    # --- the union ceiling, at 0.75 and 0.50 as well ---------------------
    checker.check(
        "C2 union oracle recall, every cell", 0.8928571,
        float(head.oracle_recall.unique()[0])
        if head.oracle_recall.nunique() == 1 else float("nan"),
        source, "oracle_recall on the test/all union rows - one value or fail",
        tol=1e-6,
    )

    # --- the rule the README now states about quoting these numbers ------
    checker.text(
        "the README states the cross-target confound at the F1 point",
        "Cross-target comparison at the F1 point is confounded by cost",
        "README.md", "a form of words, not a number",
    )


def assembly_path(checker: Checker) -> None:
    """What the ASSEMBLY does to a reloaded cell, run against the real rows.

    Every other section here checks a figure as some session wrote it. This
    one checks a figure as the report over all twelve cells will carry it,
    which is not the same number: a cell evaluated by an earlier session is
    reloaded from its own CSVs and then corrected at assembly, and only the
    corrected value is ever published.

    Added 2026-11-18, after a fix that was committed, unit-tested and still
    absent from the report. `degenerate_summary` began counting over the
    panel, but nine of the twelve cells were already on disk, and their rows
    reload verbatim; nothing here or in the suite looked at the assembled
    value, so the verifier passed in full with the published count still at
    the old denominator. The remedy is this section: import the runner's own
    reload helpers, run them over the committed artifacts, and check what
    comes out rather than what went in.

    It is deliberately not a unit test. The unit tests drive these helpers
    with hand-built dicts, which is how the same fix passed its tests while
    missing the real rows - the rows that have NaNs where a column did not
    exist yet, strings where a bool is expected, and a float32 tau written
    through CSV.
    """
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "_kaggle_runner_for_crosscheck",
        BACKEND / "scripts" / "kaggle" / "kaggle_runner.py",
    )
    if spec is None or spec.loader is None:
        checker.skip("assembly path", "all", "kaggle_runner.py", "not importable")
        return
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)

    keys = {
        "institution_rows": "institutions", "tau_rows": "taus",
        "ceiling_rows": "ceilings", "summary_rows": "summary",
        "pooled_rows": "pooled", "union_rows": "union",
    }

    def load(stem):
        if not (REFERENCE / f"{stem}_taus.csv").exists():
            return None
        return {
            key: pd.read_csv(REFERENCE / f"{stem}_{suffix}.csv").to_dict("records")
            for key, suffix in keys.items()
            if (REFERENCE / f"{stem}_{suffix}.csv").exists()
        }

    # --- C1: the cell both corrections actually move ---------------------
    stem = "phase4_isolated_c1_t100_s2"
    source = f"docs/reference/{stem}_*, through the runner's reload helpers"
    cell = load(stem)
    if cell is None:
        checker.skip("assembly path, C1", "all", source, "file missing")
    else:
        from fraudcamp.federation import isolated

        moved = runner._reclassify_high_edge_reasons(cell)
        checker.check(
            "assembly: reasons re-derived on C1", 1, len(moved), source,
            "the rows whose undefined_reason the assembly changes",
        )
        if moved:
            checker.check(
                "assembly: which institution", 2, int(moved[0]["institution"]),
                source, "the one moved row",
            )
            checker.check(
                "assembly: the reason it had", isolated.TAU_BEYOND_GRID,
                str(moved[0]["was"]), source, "the one moved row",
            )
            checker.check(
                "assembly: the reason it gets", isolated.VAL_UNREACHABLE,
                str(moved[0]["now"]), source, "the one moved row",
            )

        counted = runner._recount_degenerate_on_reload(cell)
        by_rows = {m["rows"]: m for m in counted}
        checker.check(
            "assembly: row families whose count moves on C1", "pooled,union",
            ",".join(sorted(by_rows)), source,
            "the families _recount_degenerate_on_reload reports",
        )
        for family, n_rows in (("pooled", 12), ("union", 12)):
            if family not in by_rows:
                continue
            move = by_rows[family]
            checker.check(
                f"assembly: C1 {family} rows re-counted", n_rows,
                int(move["n_rows"]), source, f"the {family} rows that move",
            )
            checker.check(
                f"assembly: C1 {family} count before", "1 of 7",
                f"{move['was'][0]} of {move['was'][1]}", source,
                "the value the cell shipped",
            )
            checker.check(
                f"assembly: C1 {family} count after", "2 of 8",
                f"{move['now'][0]} of {move['now'][1]}", source,
                "the value the report over all twelve will carry",
            )
            checker.check(
                f"assembly: C1 {family} panel size", 8, int(move["panel"]),
                source, "n_institutions, which old rows did not carry at all",
            )

        # the published state, not the diff: every row agrees after assembly
        for family in ("pooled_rows", "union_rows"):
            rows = cell.get(family, [])
            checker.check(
                f"assembly: C1 {family} all at one denominator", 1,
                len({(r.get("n_f1_degenerate"), r.get("n_cells_with_an_f1_curve"))
                     for r in rows}),
                source, f"distinct counts across all {len(rows)} rows",
            )
            checker.check(
                f"assembly: C1 {family} all carry n_institutions", 0,
                sum(1 for r in rows if r.get("n_institutions") is None),
                source, "rows still missing the panel size",
            )

        # idempotent, because C3 may reload a cell more than once
        checker.check(
            "assembly: re-running it reports nothing further", 0,
            len(runner._reclassify_high_edge_reasons(cell))
            + len(runner._recount_degenerate_on_reload(cell)),
            source, "both helpers, run a second time",
        )

    # --- C2: a clean cell must come through untouched ---------------------
    stem = "phase4_isolated_c2"
    source = f"docs/reference/{stem}_*, through the runner's reload helpers"
    cell = load(stem)
    if cell is None:
        checker.skip("assembly path, C2", "all", source, "file missing")
        return
    checker.check(
        "assembly: reasons re-derived on C2", 0,
        len(runner._reclassify_high_edge_reasons(cell)), source,
        "a cell with no exclusion has no reason to move",
    )
    checker.check(
        "assembly: counts re-taken on C2", 0,
        len(runner._recount_degenerate_on_reload(cell)), source,
        "a cell with no degenerate curve counts the same either way",
    )
    checker.check(
        "assembly: C2 pooled rows gain the panel size anyway", 0,
        sum(1 for r in cell.get("pooled_rows", [])
            if r.get("n_institutions") is None),
        source, "n_institutions is added even where the count does not move",
    )


def relative_floor_and_weighting(checker: Checker) -> None:
    """The headline deviation's two measured consequences, over real rows.

    Added 2026-11-30 with the deviation itself. The headline table is
    relative recall rather than campaign recall, which was pre-registered,
    and the argument for keeping it rests on two claims about numbers:
    that the ceiling weighting the choice implies is bounded, and that the
    flat 0.04 floor on the relative column is sub-resolution. Both are
    quoted in README 4b. Neither is checkable by reading code - they are
    properties of the committed 4.1 rows - so they are re-derived here.

    The row set matters and is the thing that went wrong once while this
    was being written: the institution-0 comparison first took 0.1667 from
    the `total_10` rows and the panel mean 0.1910 from `f1` and `total_10`
    together, which is two row sets in one sentence. The f1 point is
    undefined in the two excluded institution-cells, so a mean that
    includes it is over 46 rows at target 1.0 rather than 48, and no longer
    balanced across institutions. Everything institution-level here is read
    off `total_10` alone and says so.
    """
    summary = pd.read_csv(REFERENCE / "phase4_isolated_summary.csv")
    union = pd.read_csv(REFERENCE / "phase4_isolated_union.csv")
    src = "phase4_isolated_summary.csv"

    primary = summary[
        (summary.eval_split == "test")
        & (summary.test_subset == "all")
        & (summary.defined.astype(object).fillna(False).astype(str)
           .str.lower().eq("true"))
        & (summary.operating_point.isin(["f1", "total_10"]))
    ].copy()
    primary["reach"] = (primary.n_campaigns * primary.oracle_recall).round(0)

    checker.check(
        "primary-point defined rows the weighting is measured over", 190,
        len(primary), src,
        "test, subset all, defined, operating_point in (f1, total_10)")

    # --- the denominator both floors are campaign counts against ---------
    # Written first as "every row has n_campaigns = 56", which is false and
    # which this check caught: it is constant WITHIN a (split, subset) slice
    # and takes twelve values across them. The floor is a constant, so it
    # means a different number of campaigns in each slice.
    defined = summary[
        summary.defined.astype(object).fillna(False).astype(str)
        .str.lower().eq("true")
    ].copy()
    checker.check(
        "defined per-institution rows, which ARE the pairs compared", 8040,
        len(defined), src,
        "the same 8,040 as pairs_compared, because an undefined row is "
        "dropped on both sides")
    checker.check(
        "(split, subset) slices the denominator differs across", 12,
        defined.groupby(["eval_split", "test_subset"]).ngroups, src,
        "the claim this replaces said 56 everywhere; it holds on the "
        "headline slice alone")
    checker.check(
        "distinct denominators among them", 10,
        defined.groupby(["eval_split", "test_subset"]).n_campaigns.min()
        .nunique(), src,
        "ten, not twelve: val/all and val/no_shared_accounts share 26, and "
        "the two stress equivalents share 76")
    slices = defined.groupby(["eval_split", "test_subset"]).n_campaigns
    for split, subset, lo, hi in (
        ("test", "all", 56, 56), ("val", "all", 26, 26),
        ("stress", "all", 76, 76), ("test", "fully_observed", 38, 38),
        ("test", "no_shared_accounts", 45, 45),
        ("stress", "fully_observed", 2, 2),
        ("test", "oracle_reachable", 6, 31),
        ("val", "oracle_reachable", 0, 15),
        ("stress", "oracle_reachable", 5, 25),
    ):
        got = slices.get_group((split, subset))
        checker.check(
            f"campaigns in {split}/{subset}, low", lo, float(got.min()), src,
            "n_campaigns is the denominator of campaign_recall in that slice")
        if hi != lo:
            checker.check(
                f"campaigns in {split}/{subset}, high", hi, float(got.max()),
                src, "varies per institution-cell in this subset")
    checker.check(
        "the union rows agree on 56 on the headline slice", 56,
        float(union[(union.eval_split == "test")
                    & (union.test_subset == "all")].n_campaigns.iloc[0]),
        "phase4_isolated_union.csv", "the union's own campaign count")
    checker.check(
        "the 0.0357 floor IS two campaigns on the headline slice", 2.0,
        (2.0 / 56.0) * 56.0, src, "the floor times that slice's denominator")
    checker.check(
        "and 0.93 campaigns on val/all", 0.929,
        (2.0 / 56.0) * 26.0, src, "the same floor, a different slice")
    checker.check(
        "and 0.07 campaigns on stress/fully_observed", 0.0714,
        (2.0 / 56.0) * 2.0, src,
        "two campaigns exist in that slice, so its resolution is 0.5")
    checker.check(
        "which is this many times below that slice's resolution", 14.0,
        0.5 / (2.0 / 56.0), src,
        "a floor a real change can never reach")
    defined["floor_campaigns"] = (2.0 / 56.0) * defined.n_campaigns
    checker.check(
        "defined rows where the RAW floor is under one campaign", 4648,
        int((defined.floor_campaigns < 1).sum()), src,
        "58% of the rows compare-conditions will produce")
    off = defined[~((defined.eval_split == "test")
                    & (defined.test_subset == "all"))]
    checker.check(
        "every one of them outside the headline slice", 4648,
        int((off.floor_campaigns < 1).sum()), src,
        "so the headline's raw flag is sound and the rest are not")

    # --- the ceiling weighting, per target -------------------------------
    means = primary.groupby("visibility_target").oracle_recall.mean()
    for target, claimed in ((1.0, 0.1910), (0.75, 0.3609),
                            (0.50, 0.4062), (0.25, 0.4353)):
        checker.check(
            f"target {target:.2f} mean ceiling", claimed,
            float(means.loc[target]), src,
            "mean oracle_recall over the primary-point rows")

    # The mean the weighting acts on is over the eight institutions of ONE
    # group, so the bounding spread is within-group, not pooled over seeds.
    grouped = primary.groupby(
        ["visibility_target", "seed", "operating_point"]).oracle_recall
    spread = (grouped.max() / grouped.min()).groupby(level=0)
    for target, lo, hi in ((1.0, 2.143, 2.667), (0.75, 1.625, 2.364),
                           (0.50, 1.421, 1.938), (0.25, 1.273, 1.667)):
        got = spread.get_group(target)
        checker.check(
            f"target {target:.2f} within-group ceiling spread, low end", lo,
            float(got.min()), src,
            "min over groups of max(ceiling)/min(ceiling) within the group")
        checker.check(
            f"target {target:.2f} within-group ceiling spread, high end", hi,
            float(got.max()), src,
            "max over groups of max(ceiling)/min(ceiling) within the group")

    checker.check(
        "the across-target factor the per-target rule forbids pooling over",
        2.28, float(means.loc[0.25] / means.loc[1.0]), src,
        "mean ceiling at target 0.25 divided by the one at target 1.0",
        tol=3e-3)

    # --- institution 0 is not favoured; total_10 rows only ---------------
    t10 = primary[primary.operating_point == "total_10"]
    t10_100 = t10[t10.visibility_target == 1.0]
    checker.check(
        "total_10 rows at target 1.0 (8 institutions x 3 seeds, balanced)",
        24, len(t10_100), src,
        "the balanced row set; the f1 point would give 46, not 48, because "
        "of the two VAL_UNREACHABLE exclusions")
    checker.check(
        "institution 0's mean ceiling at target 1.0, total_10 only", 0.1667,
        float(t10_100[t10_100.institution == 0].oracle_recall.mean()), src,
        "the hub holds the most training positives in all twelve cells and "
        "still sits below the panel mean, so the weighting does not favour it")
    checker.check(
        "the panel mean it sits below", 0.1882,
        float(t10_100.oracle_recall.mean()), src,
        "mean over all 24 balanced rows")
    per_inst = t10_100.groupby("institution").oracle_recall.mean()
    checker.check(
        "per-institution mean ceilings at target 1.0, lowest", 0.1310,
        float(per_inst.min()), src, "min over the eight institution means")
    checker.check(
        "per-institution mean ceilings at target 1.0, highest", 0.2321,
        float(per_inst.max()), src, "max over the eight institution means")

    # --- the relative floor is sub-resolution ----------------------------
    resolution = 1.0 / primary.reach
    checker.check(
        "relative recall's resolution, finest in the grid", 0.0323,
        float(resolution.min()), src,
        "1/(n_campaigns x ceiling) - one oracle-reachable campaign")
    checker.check(
        "relative recall's resolution, coarsest in the grid", 0.1667,
        float(resolution.max()), src, "the same at the starved end")

    floor_campaigns = 0.04 * primary.reach
    checker.check(
        "the flat 0.04 floor in campaign units, smallest", 0.24,
        float(floor_campaigns.min()), src,
        "0.04 x oracle-reachable campaigns; under one campaign is "
        "sub-resolution, which is the defect")
    checker.check(
        "the flat 0.04 floor in campaign units, largest", 1.24,
        float(floor_campaigns.max()), src, "the same at the richest end")
    checker.check(
        "primary-point rows where 0.04 is under one campaign", 146,
        int((floor_campaigns < 1).sum()), src,
        "count of rows where the floor cannot be reached by a one-campaign "
        "change, so the flag carries no information there")
    t100 = primary[primary.visibility_target == 1.0]
    checker.check(
        "of which at target 1.0, numerator", 46,
        int((0.04 * t100.reach < 1).sum()), src,
        "every defined primary-point row at target 1.0")
    checker.check(
        "of which at target 1.0, denominator", 46, len(t100), src,
        "46 not 48 because the two exclusions remove the f1 rows")
    checker.check(
        "smallest possible non-zero relative delta at target 1.0, low end",
        0.0625, float((1.0 / t100.reach).min()), src,
        "one campaign at the richest target-1.0 institution-cell; above the "
        "0.04 floor, so the flag fires on everything non-zero there")
    checker.check(
        "smallest possible non-zero relative delta at target 1.0, high end",
        0.1667, float((1.0 / t100.reach).max()), src,
        "one campaign at the poorest")
    checker.check(
        "the proposed two-campaign relative floor at target 1.0, low end",
        0.125, float((2.0 / t100.reach).min()), src,
        "2/(n_campaigns x ceiling); recorded as the coherent fix and NOT "
        "applied, because it changes a pre-registered quantity")
    checker.check(
        "the proposed two-campaign relative floor at target 1.0, high end",
        0.3333, float((2.0 / t100.reach).max()), src, "the same at the poorest")

    # --- the CORRECTED floor, applied 2026-11-30 -------------------------
    # The figures above are the defect as found. These are what the correction
    # does, re-derived from the same rows: README 4b quotes every one.
    from fraudcamp.federation import compare as compare_mod

    checker.check(
        "the floor is a COUNT of campaigns, not a recall",
        2, compare_mod.FLOOR_CAMPAIGNS, "federation/compare.py",
        "FLOOR_CAMPAIGNS; the pre-registered quantity is two campaigns and "
        "the correction is to its rendering, not to it")
    checker.check(
        "the raw floor on the headline slice, which the proposal named",
        0.0357142857,
        compare_mod.resolution_floor("campaign_recall", n_campaigns=56),
        "federation/compare.py",
        "resolution_floor at n_campaigns = 56; the headline slice must be "
        "numerically unchanged or this is a threshold moved mid-stage")
    checker.check(
        "the relative floor on the headline slice, same",
        0.04,
        compare_mod.resolution_floor(
            "recall_relative_to_ceiling", n_campaigns=56,
            oracle_recall=50 / 56),
        "federation/compare.py",
        "resolution_floor at 4.1's own test/all ceiling, 50 of 56")

    counts = sorted({int(n) for n in defined.n_campaigns.dropna() if n > 0})
    checker.check(
        "distinct campaign counts across 4.1's defined rows", 35,
        len(counts), src,
        "every denominator the floor has to render two campaigns at; the "
        "twelve slices give ten distinct MINIMA, but oracle_reachable varies "
        "per institution-cell, so the row-level set is larger")
    checker.check(
        "denominators where the floor is NOT two campaigns", 0,
        sum(1 for n in counts if round(
            compare_mod.resolution_floor("campaign_recall", n_campaigns=n) * n
        ) != 2), src,
        "the whole claim of the correction, over every denominator in the "
        "data rather than a table that could repeat the same mistake")

    # Direction, against the constant this replaced. Taken PER ROW and then
    # aggregated, not from a per-slice min(): `val`/`oracle_reachable`
    # contains cells where the oracle reaches nothing, so its minimum
    # denominator is 0 and `resolution_floor` rightly refuses it. Those 12
    # rows carry no value for either metric, so they can never reach a floor
    # - which is why the direction is measured over the 8,028 that can.
    live = defined[defined.n_campaigns.fillna(0) > 0].copy()
    checker.check(
        "defined rows with a positive denominator, which the direction is "
        "measured over", 8028, len(live), src,
        "8,040 minus the 12 val/oracle_reachable rows where the oracle "
        "reaches nothing, and where campaign_recall is null anyway")
    live["corrected"] = [
        compare_mod.resolution_floor("campaign_recall", n_campaigns=n)
        for n in live.n_campaigns
    ]
    def _direction(value):
        if abs(value - 2 / 56) < 1e-12:
            return "unchanged"
        return "stricter" if value > 2 / 56 else "looser"
    live["direction"] = live.corrected.map(_direction)
    by_slice = live.groupby(["eval_split", "test_subset"]).direction
    checker.check(
        "slices where the direction is not uniform across their rows", 0,
        int((by_slice.nunique() > 1).sum()), src,
        "a slice whose rows pulled both ways would make 'stricter in nine, "
        "looser in two' meaningless; none does")
    pure = by_slice.first().value_counts().to_dict()
    for label, claimed_slices, claimed_rows in (
        ("stricter", 9, 6018), ("unchanged", 1, 670), ("looser", 2, 1340),
    ):
        checker.check(
            f"slices the correction makes {label}", claimed_slices,
            int(pure.get(label, 0)), src,
            "per (eval_split, test_subset) slice, corrected floor against "
            "the 0.0357 constant")
        checker.check(
            f"rows the correction makes {label}", claimed_rows,
            int((live.direction == label).sum()), src,
            "the same at row level, which is where the floor is applied")
    checker.check(
        "the floor on the two LOOSER slices, which hold 76 campaigns",
        0.0263157895,
        compare_mod.resolution_floor("campaign_recall", n_campaigns=76), src,
        "stress/all and stress/no_shared_accounts; the old constant was "
        "worth 2.71 campaigns there and the floor is now 2.00")

    # what it corrects, over the real rows: move every institution by k
    # campaigns and compare the two floors over the 1,008 groups
    group = ("visibility_target", "seed", "operating_point", "eval_split",
             "test_subset")
    old_constant = 0.0357142857142857
    for k, flagged_now, flagged_then in ((1.0, 924, 420), (1.5, 924, 336),
                                         (2.5, 0, 168), (3.0, 0, 0)):
        moved = summary.copy()
        moved["condition"] = "fedavg"
        moved["campaign_recall"] = (
            moved.campaign_recall + k / moved.n_campaigns
        )
        merged, _ = compare_mod.paired(
            summary, moved, compare_mod.PER_INSTITUTION_KEYS,
            metrics=("campaign_recall",), label=f"uniform {k}-campaign move",
        )
        rows = pd.DataFrame(compare_mod.summarise_difference(
            merged, "campaign_recall", group, "per_institution"))
        checker.check(
            f"groups a uniform {k}-campaign move produces", 1008, len(rows),
            src, "12 cells x 7 operating points x 12 slices")
        checker.check(
            f"flagged under the CORRECTED floor at {k} campaigns, of the 924 "
            "DECIDABLE groups",
            flagged_now, int(rows.below_resolution_floor.eq(True).sum()),
            src,
            "a move of k campaigns must be flagged exactly when k < 2, in "
            "every slice that can express the question at all. Out of the "
            "decidable groups, not all 1,008: the other 84 carry no verdict")
        checker.check(
            f"undecidable at {k} campaigns, in neither direction", 84,
            int(rows.floor_decidable.eq(False).sum()), src,
            "the same 84 groups at every k, because undecidability is a "
            "property of the slice and not of the difference")
        checker.check(
            f"flagged under the 0.0357 CONSTANT at {k} campaigns, of all 1,008",
            flagged_then, int((rows.mean_difference.abs() < old_constant).sum()),
            src,
            "what the constant did on the same rows; it had no undecidable "
            "category, so its denominator is every group")
        if k == 2.0:
            continue

    # the zero-ceiling assertion, which is why NoResolution raises
    relative_absent = defined.recall_relative_to_ceiling.isna()
    checker.check(
        "defined rows carrying NO relative column at all", 718,
        int(relative_absent.sum()), src,
        "oracle_recall is 0 on 706 and n_campaigns is 0 on 12, and "
        "recall_relative_to_ceiling returns None at a zero ceiling, so there "
        "is no difference there to flag")
    checker.check(
        "defined rows with a METRIC VALUE and a non-positive denominator for it",
        0,
        int(((~defined.campaign_recall.isna())
             & (defined.n_campaigns.fillna(0) <= 0)).sum())
        + int(((~defined.recall_relative_to_ceiling.isna())
               & ((defined.n_campaigns.fillna(0) <= 0)
                  | (defined.oracle_recall.fillna(0) <= 0))).sum()),
        src,
        "the measurement that lets compare.NoResolution be an assertion "
        "rather than a guard: a guard would have to invent a floor")

    # --- UNDECIDABLE rows, added 2026-11-30 ------------------------------
    # Where the floor is not BELOW what the slice can express, every
    # difference is under it whatever any arm does, so "below the floor" is a
    # label no result could contradict. These re-derive the mark and every
    # count README 4b states, including the denominators.
    checker.check(
        "the largest difference campaign_recall can express, any row", 1.0,
        compare_mod.max_expressible_difference(
            "campaign_recall", n_campaigns=56),
        "federation/compare.py",
        "k / n_campaigns over k in 0..n_campaigns, so the range is "
        "n_campaigns steps of 1/n_campaigns")
    checker.check(
        "the largest difference the relative metric can express, val/fully_observed",
        13.3333333333,
        compare_mod.max_expressible_difference(
            "recall_relative_to_ceiling", n_campaigns=22,
            oracle_recall=1.65 / 22),
        "federation/compare.py",
        "1 / oracle_recall, NOT 1.0: the ratio is not bounded by 1 off the "
        "oracle_reachable subset, because a model can detect a campaign the "
        "oracle declines")
    naive = [
        n for n in counts
        if not compare_mod.resolution_floor("campaign_recall", n_campaigns=n)
        < compare_mod.max_expressible_difference(
            "campaign_recall", n_campaigns=n)
    ]
    checker.check(
        "denominators whose floor is the whole slice", [1, 2], naive, src,
        "the floor is 2 campaigns and the range is n campaigns, so the test "
        "reduces to n <= 2 in BOTH metrics - the denominator cancels")

    # the verdict, over the same 1,008 groups the k-move table uses
    moved = summary.copy()
    moved["condition"] = "fedavg"
    moved["campaign_recall"] = (
        moved.campaign_recall + 1.0 / moved.n_campaigns
    )
    merged, _ = compare_mod.paired(
        summary, moved, compare_mod.PER_INSTITUTION_KEYS,
        metrics=("campaign_recall",), label="one campaign, for the verdict",
    )
    verdict = pd.DataFrame(compare_mod.summarise_difference(
        merged, "campaign_recall", group, "per_institution"))
    undecided = verdict[verdict.floor_decidable.eq(False)]
    checker.check(
        "per-institution groups the floor cannot be cleared in", 84,
        len(undecided), src,
        "12 cells x 7 operating points on stress/fully_observed, which holds "
        "two campaigns in total")
    checker.check(
        "slices those groups come from", ["stress/fully_observed"],
        sorted({f"{a}/{b}" for a, b in zip(undecided.eval_split,
                                           undecided.test_subset)}), src,
        "undecidability is a property of the slice, not of any arm, so it "
        "will be the same list in 4.3 and 4.4")
    checker.check(
        "those groups' below_resolution_floor verdicts", 0,
        int(verdict[verdict.floor_decidable.eq(False)]
            .below_resolution_floor.notna().sum()), src,
        "an undecidable row carries NO verdict: True would read as 'no "
        "effect' and False as 'cleared the floor', and the slice supports "
        "neither")
    decidable = verdict[verdict.floor_decidable.eq(True)]
    checker.check(
        "decidable per-institution groups", 924, len(decidable), src,
        "the denominator every below-floor count uses; 1,008 - 84")
    tally = compare_mod._floor_decision_counts(verdict)["campaign_recall"]
    checker.check(
        "below_floor + at_or_above_floor, which must be the DECIDABLE count",
        924, tally["below_floor"] + tally["at_or_above_floor"], src,
        "if it summed to 1,008 an undecidable row would have landed in one "
        "of the two directions")
    checker.check(
        "a one-campaign move, flagged over the decidable groups", 924,
        tally["below_floor"], src,
        "the k-move table's first row, with its denominator named")
    checker.check(
        "union rows the floor cannot be cleared in", 84,
        int(pd.DataFrame(compare_mod.summarise_difference(
            merged, "campaign_recall",
            ("visibility_target", "seed", "operating_point", "eval_split",
             "test_subset"), "union")).floor_decidable.eq(False).sum()),
        src,
        "so D2's report should carry exactly 168 undecidable rows, 84 of "
        "each unit, and that is derivable before it runs")
    checker.check(
        "institution-cells holding two campaigns or fewer", 712,
        int((summary[summary.campaign_recall.notna()].n_campaigns <= 2).sum()),
        src,
        "670 on stress/fully_observed and 42 on val/oracle_reachable; the 42 "
        "sit INSIDE decidable groups, because the mark is computed on the "
        "reported row and the other cells there can express a difference")
    checker.check(
        "the closest a decidable group comes to its own range", 0.9833333333,
        float((decidable.resolution_floor
               / decidable.max_expressible_difference).max()), src,
        "val/oracle_reachable, where a difference would have to be 98% of "
        "everything the slice can express; decidable, and only just")

    # the relative metric, where a floor above 1.0 is NOT unclearable
    rel_moved = summary.copy()
    rel_moved["condition"] = "fedavg"
    rel_moved["recall_relative_to_ceiling"] = (
        rel_moved.recall_relative_to_ceiling
        + 1.0 / (rel_moved.n_campaigns * rel_moved.oracle_recall)
    )
    rel_merged, _ = compare_mod.paired(
        summary, rel_moved, compare_mod.PER_INSTITUTION_KEYS,
        metrics=("recall_relative_to_ceiling",), label="one oracle campaign",
    )
    rel = pd.DataFrame(compare_mod.summarise_difference(
        rel_merged, "recall_relative_to_ceiling", group, "per_institution"))
    checker.check(
        "relative groups the floor cannot be cleared in", 0,
        int(rel.floor_decidable.eq(False).sum()), src,
        "stress/fully_observed has no relative rows at all, and no other "
        "group's mean floor reaches its mean range")
    checker.check(
        "the widest relative range on 4.1's own rows", 13.2916666667,
        float(rel.max_expressible_difference.max()), src,
        "val/fully_observed, where the oracle reaches 1.65 of 22 campaigns; "
        "a flat range of 1.0 would understate it 13-fold")
    above_one = rel[rel.resolution_floor >= 1.0]
    checker.check(
        "relative groups whose floor exceeds 1.0 and is still clearable", 14,
        int(above_one.floor_decidable.eq(True).sum()), src,
        "val/fully_observed; a test of floor >= 1.0 would have called these "
        "undecidable, which is why the range is derived rather than assumed")
    checker.check(
        "their floor as a fraction of what they can express", 0.0909090909,
        float((above_one.resolution_floor
               / above_one.max_expressible_difference).max()), src,
        "2 campaigns of the 22 val/fully_observed holds - FLOOR_CAMPAIGNS / "
        "n_campaigns, which is what that ratio always is")

    # --- and the words, since the framing is the deliverable -------------
    checker.text(
        "4b records the headline as a DEVIATION, not a correction by the code",
        "**A DEVIATION from the proposal, decided on the merits",
        "README 4b", "the pre-registration must not be settled by the code")
    checker.text(
        "4b retracts 'the implementation wins' explicitly",
        '*"The implementation wins" is not a reason',
        "README 4b", "a retraction a reader can find, not a silent edit")
    checker.text(
        "4b dates the deviation to before any 4.2 number existed",
        "2026-11-30, while D1 was still running, so no 4.2 figure existed",
        "README 4b", "the date is the defence of the deviation")
    checker.text(
        "4b puts the headline slice being UNCHANGED first",
        "**The headline slice is numerically unchanged**", "README 4b",
        "it is what separates a correction from moving a threshold mid-stage, "
        "so it cannot be a footnote")
    checker.text(
        "4b frames it as a correction, not a re-specification",
        "**It is a correction, not a re-specification.**", "README 4b",
        "the pre-registered quantity is two campaigns and did not move")
    checker.text(
        "4b names the direction, including the slices it made LOOSER",
        "stricter in nine, unchanged in one, LOOSER in two", "README 4b",
        "a correction that only ever tightened would be indistinguishable "
        "from choosing a bar that flags more")
    checker.text(
        "4b marks an unclearable floor UNDECIDABLE rather than below-floor",
        "**A floor that is the whole slice is UNDECIDABLE, not below it.**",
        "README 4b",
        "every difference in such a slice is under the floor whatever any "
        "arm does, so the flag is not a finding about an arm")
    checker.text(
        "4b retracts the claim that the flag already reported this",
        "more than the code did", "README 4b",
        "the earlier paragraph said the flag reported an unclearable floor; "
        "it did not, and a reader must be able to find that")
    checker.text(
        "4b names the denominator of every below-floor count",
        "out of the **924 decidable** groups", "README 4b",
        "a proportion below the floor is meaningless without saying whether "
        "undecidable rows are in it")
    checker.text(
        "4b says a zero ceiling is asserted rather than guarded",
        "**A zero ceiling is asserted, not guarded.**", "README 4b",
        "a guard would have to invent a floor for a difference nobody "
        "measured")
    checker.text(
        "4b owns the false claim the check caught, rather than quietly fixing it",
        "*A false claim of mine, caught by the check written to pin it",
        "README 4b",
        "a corrected figure with no record of the correction is the defect "
        "this suite exists to make impossible")
    checker.text(
        "4b records the rename as the 2026-11-28 ticket being closed",
        "so it was renamed with the", "README 4b",
        "the name was imprecise before the correction and false after it")
    checker.text(
        "4b records the n_campaigns gap, which is independent of the floor",
        "And one gap closed that is independent of the floor", "README 4b",
        "two arms counting different campaigns was never checked")
    checker.text(
        "the pre-registered headline in 4 is marked rather than edited",
        "> **DEVIATED FROM, 2026-11-30,", "README 4",
        "editing a pre-registration in place destroys what it is for")
    checker.text(
        "the pre-registered floor sentence in 4 is marked CORRECTED, not edited",
        "> **CORRECTED 2026-11-30, before any 4.2 number existed", "README 4",
        "the pre-registered wording stays as written and the marker carries "
        "the correction")
    checker.text(
        "4a records the rename it logged on 2026-11-28 as done",
        "**Renamed 2026-11-30**, as logged here on 2026-11-28", "README 4a",
        "a logged ticket must either be closed in writing or still be open")
    checker.text(
        "4a says 2/56 is this floor on one slice and not anywhere else",
        "is not the floor anywhere else", "README 4a",
        "4a is where the floor is defined, so it is where the correction has "
        "to be visible")


PAPER = ROOT / "Jerin_Saji_Conference_Paper.tex"
PAGE = ROOT / "frontend" / "src" / "pages" / "ResultsPage.tsx"
GLOSSARY = ROOT / "frontend" / "src" / "lib" / "glossary.ts"


def lead_time_definition(checker: Checker) -> None:
    r"""One quantity, four documents, re-derived from the per-campaign record.

    `evaluation._lead_time` computes `lead_h = (end - t)`: hours from the
    detection time **forward to the campaign's last labelled transfer**. That
    is a lead - time an investigator still had - and every document quoting a
    lead has to mean it.

    The submitted paper did not. It defined
    `\Delta_c(\tau) = t^{det}_c(\tau) - t^{(0)}_c`, forward from onset, and
    called the result a lead and a warning, in five places, while quoting the
    completion-anchored figure. Measured the way the paper defined it the
    median is 18.5 h, not 67: the quantity was right and the definition was
    describing a lag.

    Nothing caught it, because nothing read the paper. `project_document`
    parses `docs/PROJECT_OVERVIEW.md`, `results_page` parses the payload and
    `tests/test_session_facts.py` parses the README; the `.tex` is a
    submission artifact that no mechanism had ever compared with the code.

    The rows come in two kinds and both are load-bearing. The **identity**
    rows establish from the committed outcomes which quantity the number is,
    so the documents are checked against the code rather than against each
    other - including the refutation of the onset reading, which is what
    makes this evidence instead of a preference. The **document** rows then
    parse each claim out of its own file, so a document edited away from the
    artifact fails here.

    Added 2026-12-17.
    """
    outcomes = REFERENCE / "evaluate_outcomes.csv"
    osrc = "docs/reference/evaluate_outcomes.csv"
    if not outcomes.exists():
        checker.skip("the lead-time identity", "all", osrc, "file missing")
        return

    frame = pd.read_csv(outcomes, usecols=[
        "detection_time", "lead_time_h", "normalized_lead_time", "end",
        "duration_h",
    ])
    d = frame[frame.detection_time.notna()].copy()
    d["detection_time"] = pd.to_datetime(d.detection_time)
    d["end"] = pd.to_datetime(d.end)
    # The record carries no onset column; onset is completion less duration,
    # which the `the two anchors sum to the duration` row below is what
    # identifies with the campaign's first labelled transfer.
    onset = d.end - pd.to_timedelta(d.duration_h, unit="h")
    to_completion = (d.end - d.detection_time).dt.total_seconds() / 3600.0
    from_onset = (d.detection_time - onset).dt.total_seconds() / 3600.0
    rows = f"over the {len(d)} detected rows of the per-campaign record"

    checker.check(
        "lead time IS the hours from detection to completion", 1.0,
        float((to_completion - d.lead_time_h).abs().le(1e-6).mean()), osrc,
        "share of rows where end - detection_time equals lead_time_h, " + rows,
    )
    checker.check(
        "lead time is NOT the hours from onset to detection", 0.0,
        float((from_onset - d.lead_time_h).abs().le(1e-6).mean()), osrc,
        "share of rows where detection_time - onset equals lead_time_h, "
        + rows + ". The paper's formula read this way, and it matches "
        "nothing, which is what settles the question rather than leaving it "
        "to whichever reading flatters the result",
    )
    checker.check(
        "detected campaigns with a negative lead", 0,
        int((d.lead_time_h < 0).sum()), osrc,
        "a detection after completion would make 'lead' the wrong word even "
        "with the right anchor, " + rows,
    )
    checker.check(
        "the two anchors sum to the campaign duration", 1.0,
        float((to_completion + from_onset - d.duration_h).abs()
              .le(1e-6).mean()), osrc,
        "share of rows where (end - detection) + (detection - onset) equals "
        "duration_h, " + rows + "; this is what identifies the derived onset "
        "as the campaign's first labelled transfer",
    )
    checker.check(
        "normalized lead is the lead over the campaign duration", 1.0,
        float((d.lead_time_h / d.duration_h - d.normalized_lead_time)
              .abs().le(1e-9).mean()), osrc,
        "share of rows where lead_time_h / duration_h equals "
        "normalized_lead_time, " + rows,
    )
    median_lead = float(d.lead_time_h.median())
    median_lag = float(from_onset.median())
    checker.check(
        "median hours from detection to completion (the lead)", 69.8667,
        round(median_lead, 4), osrc, "median lead_time_h, " + rows)
    checker.check(
        "median hours from onset to detection (the lag)", 18.5333,
        round(median_lag, 4), osrc,
        "median of detection_time - onset, " + rows + ". This is the number "
        "the paper's own formula defined, and the figure the paper now quotes "
        "to say why the anchor matters",
    )

    # --- the figures every document quotes ------------------------------
    base = REFERENCE / "evaluate_baseline.csv"
    bsrc = "docs/reference/evaluate_baseline.csv"
    if not base.exists():
        checker.skip("the quoted lead figures", "all", bsrc, "file missing")
        return
    b = pd.read_csv(base)
    b = b[(b.split == "test") & (b.variant == "xgboost_centralized")
          & (b.test_subset == "all")]
    mean = {L: float(b[b.lookback_h == L].median_lead_time_h.mean())
            for L in (24, 48)}
    observed = {L: float(b[b.lookback_h == L]
                         .median_frac_observed_at_detection.mean())
                for L in (24, 48)}
    how = ("five-seed mean of median_lead_time_h, test / all, "
           "xgboost_centralized")

    def quoted(name, text, source, pattern, wanted, how=how, tol=5e-4):
        """Figures parsed out of a document, against recomputed values.

        `wanted` is (suffix, value) per capture group, in group order. Driven
        by the document: a claim the pattern can no longer find is SKIPPED,
        not passed, because a figure this cannot read is a figure nobody is
        checking.
        """
        found = re.search(pattern, text)
        for index, (suffix, value) in enumerate(wanted, start=1):
            full = f"{name}, {suffix}"
            if found is None:
                checker.skip(
                    full, f"pattern {pattern!r}", source,
                    "the document no longer states this figure in the form "
                    "the check reads; update both or neither")
            else:
                checker.check(full, float(found.group(index)), value,
                              source, how, tol=tol)

    def both(values):
        """The same figure at each lookback, in Table IV's column order."""
        return ("L=24", values[24]), ("L=48", values[48])

    if not PAPER.exists():
        checker.skip("the conference paper's lead time", "all", PAPER.name,
                     "file missing")
    else:
        paper = PAPER.read_text(encoding="utf-8")
        psrc = PAPER.name

        checker.text(
            "the paper's lead formula is anchored to completion",
            r"\Delta_c(\tau) &= t^{(1)}_c - t^{\mathrm{det}}_c(\tau) .",
            psrc, "the definition in Section III has to be the one the code "
            "computes, measured back from completion", haystack=paper)
        checker.check(
            "the paper's onset-anchored lead formula is gone", 0,
            paper.count(r"t^{\mathrm{det}}_c(\tau) - t^{(0)}_c"), psrc,
            "occurrences of the formula that described a lag and called it a "
            "lead; this is the row that fails if the definition drifts back",
        )
        checker.text(
            "the paper defines campaign completion",
            r"t^{(1)}_c=\max_{e\in E_c} t_e", psrc,
            "a lead needs a symbol for the anchor it is measured to",
            haystack=paper)
        checker.check(
            "the paper quotes no single lead across both lookbacks", 0,
            paper.count(r"\multicolumn{2}{c}{67}"), psrc,
            "the lead is 67.2 h at L = 24 and 68.2 h at L = 48; one value "
            "spanning both columns of Table IV asserted they were equal",
        )

        quoted("the paper's abstract lead", paper, psrc,
               r"median discovery leads of \$([\d.]+)\$ and\s+\$([\d.]+)\$"
               r"\\,h\. A direction-aware", both(mean), tol=5e-3)
        quoted("the paper's contribution lead", paper, psrc,
               r"median discovery leads of \$([\d.]+)\$ and \$([\d.]+)\$"
               r"\\,h\.\s+Deleting", both(mean), tol=5e-3)
        quoted("the paper's Table IV lead", paper, psrc,
               r"Median discovery lead \(h\) & ([\d.]+) & ([\d.]+)",
               both(mean), tol=5e-3)
        quoted("the paper's baseline-section lead", paper, psrc,
               r"median lead of \$([\d.]+)\$\\,h at \$L=24\$ and\s+"
               r"\$([\d.]+)\$\\,h at \$L=48\$", both(mean), tol=5e-3)
        quoted("the paper's conclusion lead range", paper, psrc,
               r"median lead of \$(\d+)\$ to \$(\d+)\$\\,h",
               both(mean), tol=8e-3)
        quoted("the paper's observed share at detection", paper, psrc,
               r"a median of \$([\d.]+)\$ and \$([\d.]+)\$ of each",
               both(observed), tol=2e-2,
               how="five-seed mean of median_frac_observed_at_detection, "
                   "test / all, xgboost_centralized")
        quoted("the paper's figures for the two anchors", paper, psrc,
               r"\$([\d.]+)\$\\,h after a campaign's first labelled transfer"
               r" and \$([\d.]+)\$\\,h before its",
               (("the lag", median_lag), ("the lead", median_lead)),
               tol=1e-2, how="medians over the per-campaign record, as above")

    # --- the README, the report and the page ----------------------------
    checker.text(
        "the README's frozen definition names true completion",
        "Lead time vs. true completion time", "README.md",
        "the frozen definition is the authority the other three documents "
        "are restating")

    for lookback, pattern in (
        (24, r"\| `xgboost_centralized` \| 24 \|(?:[^|]*\|){3} ([\d.]+)h \|"),
        (48, r"\| `xgboost_centralized` \| \*{0,2}48\*{0,2} \|"
             r"(?:[^|]*\|){3} ([\d.]+)h \|"),
    ):
        found = re.findall(pattern, checker.readme)
        if not found:
            checker.skip(
                f"the README's quoted lead at L={lookback}",
                f"pattern {pattern!r}", "README.md",
                "the README no longer states this lead in the form the check "
                "reads; update both or neither")
            continue
        checker.check(
            f"README rows quoting the L={lookback} lead that disagree",
            0, len(set(found)) - 1, "README.md",
            f"the README states this lead in {len(found)} places; they are "
            "compared with each other before any is compared with the "
            "artifact, because two tables drifting apart is its own defect",
        )
        checker.check(
            f"the README's quoted lead at L={lookback}", float(found[0]),
            mean[lookback], bsrc, how, tol=5e-3)

    doc = ROOT / "docs" / "PROJECT_OVERVIEW.md"
    if doc.exists():
        checker.text(
            "the report's lead-time definition names completion",
            "How far ahead of a campaign's completion it was discovered",
            "docs/PROJECT_OVERVIEW.md",
            "the report's glossary row is where its reader meets the metric",
            haystack=doc.read_text(encoding="utf-8"))

    if PAGE.exists():
        checker.text(
            "the results page says the lead is before completion",
            "true completion at L = ", "frontend/src/pages/ResultsPage.tsx",
            "the page quotes the L = 48 mean and has to name what it is "
            "ahead of; the frontend states the figure, never computes it",
            haystack=PAGE.read_text(encoding="utf-8"))
    if GLOSSARY.exists():
        checker.text(
            "the glossary says the lead is before completion",
            "How far ahead of a campaign\u2019s true completion it was "
            "discovered", "frontend/src/lib/glossary.ts",
            "the glossary holds the definition a reader of the page sees",
            haystack=GLOSSARY.read_text(encoding="utf-8"))


SECTIONS = (
    "phase3_centralized", "session_a", "float32_grid", "sample_runs",
    "dry_run", "session_c1", "session_c2", "assembly_path",
    "twelve_cell_report", "relative_floor_and_weighting", "session_d1",
    "twelve_cell_fedavg", "comparison", "centralized", "centralized_proposal",
    "control_group", "results_page", "project_document",
    "lead_time_definition",
    "uncommitted_session_b",
)

MANIFEST = BACKEND / "scripts" / "verify_phase4_crosscheck_manifest.txt"

# A manifest line ending in this marker declares that the named check is
# EXPECTED to report SKIPPED. Written as a suffix so that a check being
# silenced, or un-silenced, shows up as a change to the line that already
# carries its name.
SKIP_MARKER = "  [skip]"

# The audit's own four rows. They are manifested like any others, but they are
# appended AFTER the audit has compared, so the audit counts them as produced
# by the fact of its running.
AUDIT_NAMES = (
    "manifest: every manifested check ran",
    "manifest: every executed check is manifested",
    "manifest: every skip is marked",
    "manifest: no skip marker outlived its skip",
)


def _read_manifest() -> list[tuple[str, str, bool]]:
    """The manifest as (section, check name, expected-to-skip) triples.

    The marker is read rather than inferred, because its whole value is that
    it disagrees with the run: the audit fails on a skip the manifest does
    not expect AND on a marker whose check has started reporting a verdict.
    """
    if not MANIFEST.exists():
        return []
    triples, section = [], "(before any section)"
    for line in io.open(MANIFEST, encoding="utf-8"):
        line = line.rstrip("\n")
        if line.startswith("## "):
            section = line[3:].strip()
        elif line.startswith("#") or not line.strip():
            continue
        else:
            marked = line.endswith(SKIP_MARKER)
            triples.append((section,
                            line[:-len(SKIP_MARKER)] if marked else line,
                            marked))
    return triples


def _write_manifest(by_section: dict[str, list[tuple[str, str]]]) -> None:
    """Write (check name, status) per section, marking the skips."""
    lines = [
        "# Expected check names for scripts/verify_phase4_crosscheck.py.",
        "#",
        "# Every check the suite is supposed to run, by name, in section",
        "# order. The script compares the names it actually produced against",
        "# this list on every run and FAILS on any difference in either",
        "# direction: a manifested name that did not run, and a name that ran",
        "# without being manifested.",
        "#",
        "# Why it exists, from two defects on 2026-11-28:",
        "#   * a section that RAISES takes its own checks and every later",
        "#     section's with it. Without this list the run exits 1 with a",
        "#     truncated summary, which looks like a suite that was never",
        "#     asked to run those checks. With it, every lost name is named.",
        "#   * commit 55f57af deleted four checks while adding 87. The total",
        "#     rose, so nothing in the output said anything was gone. A",
        "#     deletion is now a FAIL unless this file is edited in the same",
        "#     commit, which puts the removal in the diff where a reviewer",
        "#     sees it.",
        "#",
        "#   * a check whose evidence is missing reports SKIPPED, which was",
        "#     not a failure and did not have to be declared. A `figure()`",
        "#     whose regex stops matching skips, keeps its manifested name,",
        "#     and passed both rows above with nothing behind it. A line",
        "#     ending in `  [skip]` now declares an expected skip, and the",
        "#     audit fails BOTH ways: on a skip that is not declared, and on",
        "#     a declaration whose check has started reporting a verdict.",
        "#     Added 2026-12-17.",
        "#",
        "# Adding a check costs a line here as well as the check. That is",
        "# deliberate: removing coverage should cost a visible edit, and",
        "# adding it should not be free of one either. Silencing one costs the",
        "# same edit, and repairing it costs the edit back.",
        "#",
        "# Regenerate with `python scripts/verify_phase4_crosscheck.py",
        "# --write-manifest`, and read the diff before committing it: that",
        "# diff is the only record of what the suite stopped checking.",
        "",
    ]
    for section in SECTIONS + ("manifest_audit",):
        entries = by_section.get(section)
        if not entries:
            continue
        lines.append(f"## {section}")
        lines.extend(name + (SKIP_MARKER if status == "SKIPPED" else "")
                     for name, status in entries)
        lines.append("")
    io.open(MANIFEST, "w", encoding="utf-8", newline="\n").write(
        "\n".join(lines).rstrip("\n") + "\n"
    )


def manifest_audit(
    checker: Checker, executed: list[tuple[str, str, str]]
) -> None:
    """Compare the names AND the statuses that ran against the manifest.

    `executed` is (section, name, status) in run order. This is the one check
    that can fail because of something that did NOT happen, which is why it
    runs last and why its own four rows are in the manifest like any others.

    Statuses are compared because names alone were not enough. A check that
    skips keeps its manifested name, so a `figure()` whose regex stopped
    matching passed the two name rows while checking nothing - and the paper's
    Appendix B claims every reported figure is mapped by a table this suite
    runs. The marker makes that claim hold: a skip has to be declared, and a
    declaration has to be withdrawn once the check works again.
    """
    expected = _read_manifest()
    if not expected:
        checker.skip(
            "manifest: every manifested check ran", 0,
            "scripts/verify_phase4_crosscheck_manifest.txt",
            "the manifest is missing; regenerate it with --write-manifest "
            "and commit it, or this script cannot tell a check that was "
            "removed from one that died",
        )
        return
    status_of = {name: status for _, name, status in executed}
    for name in AUDIT_NAMES:
        status_of.setdefault(name, "PASS")
    ran = set(status_of)
    listed = {name for _, name, _ in expected}
    marked = {name for _, name, mark in expected if mark}
    missing = [(s, n) for s, n, _ in expected if n not in ran]
    extra = [(s, n) for s, n, _ in executed if n not in listed]
    unmarked = [(s, n) for s, n, status in executed
                if status == "SKIPPED" and n in listed and n not in marked]
    stale = [(s, f"{n} (now {status_of[n]})") for s, n, mark in expected
             if mark and status_of.get(n, "SKIPPED") != "SKIPPED"]

    def describe(pairs, limit=8):
        shown = ", ".join(f"{s}/{n}" for s, n in pairs[:limit])
        return shown + (f", and {len(pairs) - limit} more"
                        if len(pairs) > limit else "")

    checker.check(
        "manifest: every manifested check ran", 0, len(missing),
        "scripts/verify_phase4_crosscheck_manifest.txt",
        ("all " + str(len(listed)) + " manifested names were produced")
        if not missing else
        ("MISSING - a check was removed, renamed, or never reached because "
         "its section raised: " + describe(missing)),
    )
    checker.check(
        "manifest: every executed check is manifested", 0, len(extra),
        "scripts/verify_phase4_crosscheck_manifest.txt",
        "no unmanifested names" if not extra else
        ("UNMANIFESTED - add these to the manifest in the same commit as the "
         "check: " + describe(extra)),
    )
    checker.check(
        "manifest: every skip is marked", 0, len(unmarked),
        "scripts/verify_phase4_crosscheck_manifest.txt",
        (f"all {len(marked)} declared skips are the ones that skipped")
        if not unmarked else
        ("UNDECLARED SKIP - these reported SKIPPED while the manifest "
         "expects a verdict. A skip is how a check stops checking without "
         "failing, so it costs the same visible edit a deletion does - mark "
         "the line with `" + SKIP_MARKER.strip() + "` or fix the check: "
         + describe(unmarked)),
    )
    checker.check(
        "manifest: no skip marker outlived its skip", 0, len(stale),
        "scripts/verify_phase4_crosscheck_manifest.txt",
        "no declared skip has started reporting a verdict" if not stale else
        ("STALE MARKER - these are declared as skips but produced a verdict. "
         "A marker left on a working check hides the next time it breaks, "
         "so remove it in the same commit as the repair: " + describe(stale)),
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument(
        "--write-manifest", action="store_true",
        help="rewrite the expected-check-name manifest from this run and "
             "exit; the resulting diff is the record of what changed",
    )
    args = ap.parse_args()

    checker = Checker()
    executed: list[tuple[str, str, str]] = []
    crashed = None
    # ONE guard around the sequence, not one per section. Its only job is to
    # let `manifest_audit` run, so a section that raises is reported as every
    # name it and the sections after it failed to produce, instead of a
    # traceback and a truncated summary. Per-section wrapping - which would
    # continue past a bad section and keep a proper traceback - is a separate
    # change, deliberately not made here.
    try:
        for name in SECTIONS:
            before = len(checker.rows)
            globals()[name](checker)
            executed.extend(
                (name, row["figure"], row["status"])
                for row in checker.rows[before:]
            )
    except Exception as exc:  # noqa: BLE001
        # The guard buys the manifest audit; it must not buy it with the
        # stack. The full traceback goes to stderr the moment it happens, so
        # a crash here is exactly as debuggable as it was before the guard
        # existed, and it rides on the FAIL row too for --json consumers.
        trace = traceback.format_exc()
        crashed = (name, f"{type(exc).__name__}: {exc}")
        rule = "=" * 72
        print(
            f"{rule}\nSection {name} RAISED. Full traceback follows. The "
            f"run continues to the manifest audit, which names every "
            f"check lost with it.\n{rule}",
            file=sys.stderr,
        )
        print(trace, file=sys.stderr, flush=True)
        checker.rows.append({
            "figure": f"section {name} RAISED instead of failing",
            "claimed": "no exception", "recomputed": crashed[1],
            "status": "FAIL",
            "source": f"{name} in scripts/verify_phase4_crosscheck.py",
            "how": "every check this section and the ones after it would "
                   "have produced is reported missing by the manifest audit "
                   "below; the full traceback is on stderr and in this row's "
                   "`traceback` field",
            "traceback": trace,
        })

    if args.write_manifest:
        if crashed:
            print(f"REFUSING to write the manifest: section {crashed[0]} "
                  f"raised ({crashed[1]}). A manifest written from a crashed "
                  "run would record the truncated set as correct.")
            return 1
        by_section: dict[str, list[tuple[str, str]]] = {}
        for section, figure, status in executed:
            by_section.setdefault(section, []).append((figure, status))
        by_section["manifest_audit"] = [(name, "PASS") for name in AUDIT_NAMES]
        _write_manifest(by_section)
        marked = sum(1 for _, _, status in executed if status == "SKIPPED")
        print(f"wrote {MANIFEST.relative_to(ROOT)} with {len(executed)} "
              f"names over {len(by_section) - 1} sections, plus the audit's "
              f"own four. {marked} are marked `{SKIP_MARKER.strip()}`, which "
              "declares them expected to skip. Read the diff before "
              "committing it.")
        return 0

    before = len(checker.rows)
    manifest_audit(checker, executed)
    executed.extend(
        ("manifest_audit", row["figure"], row["status"])
        for row in checker.rows[before:]
    )

    # A reporter that cannot print a claim is a reporter that cannot report.
    # Windows consoles default to cp1252 and this suite pins sentences that
    # contain the characters the project writes them with - ">=", the minus
    # sign, the em dash. Added 2026-12-07, when a text pin containing U+2265
    # killed the run AFTER every check had already passed.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    frame = pd.DataFrame(checker.rows)
    if args.json:
        print(json.dumps(checker.rows, indent=2, default=str))
    else:
        for row in checker.rows:
            mark = {"PASS": "  ok  ", "FAIL": " FAIL ", "SKIPPED": " skip "}[
                row["status"]
            ]
            print(f"[{mark}] {row['figure']}: claimed {row['claimed']}, "
                  f"recomputed {row['recomputed']}")
            if row["status"] == "FAIL":
                print(f"          source: {row['source']} -- {row['how']}")

    counts = frame.status.value_counts().to_dict()
    skipped = counts.get("SKIPPED", 0)
    print()
    print(f"{counts.get('PASS', 0)} passed, {counts.get('FAIL', 0)} failed, "
          f"{skipped} skipped"
          f"{' (not committed yet)' if skipped else ''}")
    if skipped:
        print(
            "Skipped figures are the ones the README asserts on trust. They "
            "are not failures; they are the list of things to re-check when "
            "their evidence lands."
        )
    else:
        print(
            "Nothing is skipped: every Phase 4 figure in the README and in "
            "the stage 4.1 report is re-derived here from a committed file."
        )
    if crashed:
        print(f"\nSection {crashed[0]} raised: {crashed[1]}. The counts above "
              "are of the checks that DID run; the manifest audit names what "
              "did not. The full traceback was printed to stderr when it "
              "happened, above this report.")
    return 1 if counts.get("FAIL") else 0

if __name__ == "__main__":
    raise SystemExit(main())
