"""The Results page's payload: built from committed evidence, or absent.

The page this serves replaced a pre-experiment placeholder on 2026-12-10.
The placeholder's failure mode was promising figures that did not exist; the
rebuilt page's failure mode is the opposite one - showing a figure that no
artifact supports - so what is pinned here is the chain from the committed
CSVs to the served payload.

Four things:

1. **Every figure is a pooled statistic of a committed file**, and the
   pooling rules are the ones the research code uses: the isolated arm's own
   pooled statistic rather than a flat mean over institution rows, and
   contrasts averaged over the twelve paired cells rather than recomputed
   from two pooled levels. The second of each pair is measured here to be
   DIFFERENT, so a test that accidentally used the wrong one would fail.
2. **The payload round-trips.** `--check` must agree with what is committed,
   so a figure cannot move in an artifact without the payload going stale.
3. **An absent payload is a reported state**, never a page of zeros.
4. **A payload from an older script reads as absent**, because a page with a
   silently empty section is worse than one that says it has nothing.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.services import phase4 as phase4_service

BACKEND = Path(__file__).resolve().parents[1]
ROOT = BACKEND.parent
REFERENCE = ROOT / "docs" / "reference"
PAYLOAD_PATH = REFERENCE / "phase4_results_page.json"

pytestmark = pytest.mark.skipif(
    not PAYLOAD_PATH.exists(),
    reason="the Phase 4 results payload has not been built",
)


@pytest.fixture(scope="module")
def payload() -> dict:
    return json.loads(PAYLOAD_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(create_app())


# --- 1. the figures, against the files they came from ----------------------

def test_the_ladder_uses_each_arms_own_pooled_statistic(payload):
    """The isolated arm's level is the mean over institutions, per cell.

    The first version of this test compared against a flat mean over the 96
    institution rows and **silently skipped**, because
    `phase4_isolated_institutions.csv` carries training facts and taus and no
    per-institution recall at all - the cell-level statistics are already
    reduced in the pooled file. A test that goes quiet on an input it did not
    anticipate is the thing this suite exists to prevent, so the alternatives
    pinned here are ones that are actually in the file.

    `mean_over_trained_institutions` is deliberately NOT used as the
    discriminating alternative: 96 of 96 cells came out `normal` on the full
    data, so it is numerically identical here and could not tell the two
    apart.
    """
    pooled = pd.read_csv(REFERENCE / "phase4_isolated_pooled.csv")
    own = pooled[(pooled.metric == "recall_relative_to_own_ceiling")
                 & (pooled.eval_split == "test")
                 & (pooled.test_subset == "all")
                 & (pooled.operating_point == "total_10")]
    assert len(own) == 12, len(own)
    arms = {(row["arm"], row["reading"]): row for row in payload["ladder"]}
    served = arms[("isolated", "per_institution")]["total_10"]
    assert served == pytest.approx(
        float(own.mean_over_all_institutions.mean()), abs=5e-4)

    # An alternative pooling that IS in the same file and IS different.
    assert served != pytest.approx(
        float(own.median_over_institutions.mean()), abs=5e-3), (
        "the mean and the median over institutions agree, so this test can "
        "no longer tell one pooling from the other")

    # And the reading that matters most to a reader: the per-institution
    # level and the union are the same arm and must stay two numbers.
    union = arms[("isolated", "union")]["total_10"]
    assert union > served, (
        "the union pools eight alert streams, so it must exceed the mean of "
        f"one institution's own reach: {served} against {union}")
    assert "No bank can compute it" in arms[("isolated", "union")]["note"]


@pytest.mark.parametrize("arm,reading,filename", [
    ("isolated", "union", "phase4_isolated_union.csv"),
    ("fedavg", "union", "phase4_fedavg_union.csv"),
    ("centralized", "pooled_ledger", "phase4_centralized_summary.csv"),
])
def test_each_union_level_is_the_mean_over_the_twelve_cells(
    payload, arm, reading, filename
):
    frame = pd.read_csv(REFERENCE / filename)
    row = next(r for r in payload["ladder"]
               if r["arm"] == arm and r["reading"] == reading)
    for point in ("total_10", "f1"):
        k = frame[(frame.operating_point == point)
                  & (frame.eval_split == "test")
                  & (frame.test_subset == "all")]
        if "defined" in k.columns:
            k = k[k.defined.astype(str).str.lower() == "true"]
        assert len(k) == 12, (filename, point, len(k))
        assert row[point] == pytest.approx(
            float(k.recall_relative_to_ceiling.mean()), abs=5e-4)


def test_the_centralized_arms_spread_is_zero_by_construction(payload):
    """One measurement replicated into twelve cells.

    The page must never present that zero as agreement between runs, so the
    payload carries the note and the figure is checked to be a single value.
    """
    frame = pd.read_csv(REFERENCE / "phase4_centralized_summary.csv")
    k = frame[(frame.operating_point == "total_10")
              & (frame.eval_split == "test")
              & (frame.test_subset == "all")]
    assert k.recall_relative_to_ceiling.nunique() == 1
    row = next(r for r in payload["ladder"] if r["arm"] == "centralized")
    assert "BY" in row["note"] and "CONSTRUCTION" in row["note"]


@pytest.mark.parametrize("contrast", ["centralized - isolated",
                                      "centralized - fedavg"])
def test_the_headline_is_the_mean_of_paired_differences(payload, contrast):
    """Never a difference of two pooled levels.

    Those are not the same number, and the project's third comparison rule
    exists because reading one as the other produced a wrong claim once.
    """
    compare = pd.read_csv(REFERENCE / "phase4_compare.csv")
    rel = compare[(compare.metric == "recall_relative_to_ceiling")
                  & (compare.eval_split == "test")
                  & (compare.test_subset == "all")
                  & (compare.contrast == contrast)
                  & (compare.operating_point == "total_10")]
    row = next(r for r in payload["headline"]
               if r["contrast"] == contrast
               and r["operating_point"] == "total_10")
    assert row["cells"] == 12 == len(rel)
    assert row["mean_difference"] == pytest.approx(
        float(rel.mean_difference.mean()), abs=5e-4)
    assert row["n_positive"] == int((rel.mean_difference > 0).sum())
    assert row["cells_above_floor"] == int(
        (~rel.below_resolution_floor.astype(bool)).sum())
    assert row["range_low"] == pytest.approx(float(rel.mean_difference.min()))
    assert row["range_high"] == pytest.approx(float(rel.mean_difference.max()))


def test_the_primary_headline_lands_inside_its_pre_registered_range(payload):
    row = next(r for r in payload["headline"]
               if r["contrast"] == "centralized - isolated"
               and r["operating_point"] == "total_10")
    assert (row["pre_registered_low"], row["pre_registered_high"]) == (0.22,
                                                                       0.42)
    assert row["pre_registered_low"] <= round(row["range_low"], 2)
    assert round(row["range_high"], 2) <= row["pre_registered_high"]


def test_no_visibility_gradient_is_claimable_at_three_seeds(payload):
    """The placeholder page promised a widening gap. It is not resolvable.

    The seed spread at ONE target is wider than the spread between the four
    target means, so the ordering cannot be read, and the payload says so in
    a field the page reads rather than leaving it to a caption.
    """
    spreads = payload["headline_by_target"]["spreads"]
    for contrast, measured in spreads.items():
        assert measured["gradient_resolvable"] is False, contrast
        assert (measured["max_within_target_seed_spread"]
                > measured["between_target_spread_of_means"]), contrast
    points = payload["headline_by_target"]["points"]
    assert len(points) == 8
    assert {p["seeds"] for p in points} == {3}


def test_the_control_group_verdicts_are_the_committed_eighteen(payload):
    """8 D, 4 B, 6 C - re-derived here, because 6/4/6 was written once."""
    committed = json.loads(
        (REFERENCE / "phase4_control_group.json").read_text(encoding="utf-8"))
    counts: dict[str, int] = {}
    for row in committed["verdicts"]:
        counts[row["outcome"]] = counts.get(row["outcome"], 0) + 1
    assert counts == {"D_REVERSED": 8,
                      "B_NOT_SPECIFIC_TO_VISIBILITY": 4,
                      "C_NOT_RESOLVABLE": 6}
    assert payload["control_group"]["verdict_counts"] == counts
    assert sum(counts.values()) == 18 == len(payload["control_group"]["verdicts"])


def test_outcome_a_is_met_nowhere_and_the_field_says_so_that_way_round(payload):
    """A field named `..._met_anywhere` must be False, not True.

    Written because the first version computed `not any(...)` under that
    name, which reads as its own opposite.
    """
    control = payload["control_group"]
    assert control["outcome_a_met_anywhere"] is False
    assert not any(row["outcome"].startswith("A")
                   for row in control["verdicts"])


def test_the_headline_difference_of_differences_is_the_reversal(payload):
    did = payload["control_group"]["headline_did"]
    assert did["outcome"] == "D_REVERSED"
    assert did["did"] == pytest.approx(-0.1616, abs=1e-3)
    assert did["did_floor"] == pytest.approx(0.100, abs=1e-3)
    assert did["did_clears_floor"] is True
    assert did["did"] < 0, "the gap is LARGER on the control group"


def test_the_two_evidence_arms_are_named_as_not_run(payload):
    """Four contrasts, each with the question it would have answered."""
    not_run = payload["not_run"]
    assert not_run["conditions"] == ["evidence", "fedavg_evidence"]
    assert len(not_run["contrasts"]) == 4
    for row in not_run["contrasts"]:
        assert row["question"], row
        assert row["reason"] == "one arm not present"
        assert row["sample_rows"] > 0, (
            "each was exercised on the 1% sample; a zero here would mean the "
            'page\'s "verified on the reduced sample" claim is unsupported')
    assert "evidence" not in (not_run["conditions_present"] or [])


def test_lead_time_is_reported_as_measured_centrally_never_contrasted(payload):
    """Say what IS known, not only what is missing.

    A reader shown only "no figure" concludes lead time was never measured.
    It was - centrally, in Phase 3 - and the payload carries both that and
    the absence of any lead-time metric in the Phase 4 comparison.
    """
    lead = payload["lead_time"]
    assert set(lead["measured_centrally"]) == {"24", "48"}
    for horizon in lead["measured_centrally"].values():
        assert horizon["median_lead_time_h"] > 0
        assert horizon["seeds"] == 5
    assert lead["metrics_in_the_phase4_comparison"] == [
        "campaign_recall", "recall_relative_to_ceiling"]
    assert lead["lead_time_in_the_comparison"] is False
    assert "pre-registration" in lead["why_not_added"]

    base = pd.read_csv(REFERENCE / "evaluate_baseline.csv")
    rows = base[(base.split == "test")
                & (base.variant == "xgboost_centralized")
                & (base.lookback_h == 48)
                & (base.test_subset == "all")]
    assert lead["measured_centrally"]["48"]["median_lead_time_h"] == (
        pytest.approx(float(rows.median_lead_time_h.mean()), abs=5e-4))


def test_the_payload_declares_no_seed_and_says_why(payload):
    assert payload["seed"] is None
    assert payload["derived"] is True
    assert "no stochastic step" in payload["seed_note"]
    for name in payload["inputs"]:
        assert (ROOT / name).exists(), name


# --- 2. the payload round-trips -------------------------------------------

def test_rebuilding_the_payload_reproduces_the_committed_one():
    """`--check` is the drift alarm: a moved figure makes it exit 1."""
    result = subprocess.run(
        [sys.executable, "scripts/results_page.py", "--check"],
        cwd=BACKEND, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "up to date" in result.stdout


# --- 3 and 4. absence, and a payload from an older script -----------------

def test_an_absent_payload_is_a_reported_state_not_a_page_of_zeros(tmp_path):
    app = create_app(tmp_path, reference_dir=tmp_path)
    client = TestClient(app)
    response = client.get("/api/results/phase4")
    assert response.status_code == 404
    detail = response.json()["detail"]
    assert "results_page.py" in detail, "the empty state says how to fix it"
    assert "no models" in detail and "no dataset" in detail


def test_a_payload_missing_a_section_reads_as_absent(tmp_path):
    """Not as a page with one silently empty panel."""
    (tmp_path / phase4_service.PAYLOAD).write_text(
        json.dumps({"scope": {}, "ladder": []}), encoding="utf-8")
    assert phase4_service.load_results_payload(tmp_path) is None


def test_unreadable_json_reads_as_absent_rather_than_crashing(tmp_path):
    (tmp_path / phase4_service.PAYLOAD).write_text("{not json",
                                                   encoding="utf-8")
    assert phase4_service.load_results_payload(tmp_path) is None


def test_the_endpoint_serves_what_is_committed(client, payload):
    response = client.get("/api/results/phase4")
    assert response.status_code == 200
    served = response.json()
    for section in phase4_service.REQUIRED_SECTIONS:
        assert section in served, section
    assert served["ladder"] == payload["ladder"]
    assert served["headline"] == payload["headline"]
    assert served["control_group"]["verdict_counts"] == (
        payload["control_group"]["verdict_counts"])


def test_the_phase5_endpoints_no_longer_promise_a_phase_5(client):
    """Phase 5 was folded into Phase 4 as executed."""
    for path in ("/api/results/summary", "/api/results/detections"):
        response = client.get(path)
        assert response.status_code == 404, path
        detail = response.json()["detail"]
        assert "folded into Phase 4" in detail, detail
        assert "/api/results/phase4" in detail, (
            "the 404 points at the endpoint that does have the figures")
