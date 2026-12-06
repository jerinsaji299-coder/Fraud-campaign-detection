"""The two artifact-reading cross-check sections, verified by breaking the data.

`twelve_cell_fedavg` and `comparison` read committed artifacts rather than
recomputing from source, so **editing the code proves nothing about them** -
the way every earlier section was verified does not apply. The only honest
test is to perturb the files and watch the right check go red.

Each case builds a shadow of `docs/reference` (hard links, so it costs
nothing), replaces exactly one file with a perturbed copy, points the
cross-check's `REFERENCE` at the shadow, and runs the one section. The
assertion is not merely that *something* failed: it is that the named check
failed, because a suite that goes red for the wrong reason is not evidence.

This was a scratchpad harness on 2026-12-04. It is a test because
verification that lives in a scratchpad is unverified the moment the machine
is cleaned.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest

BACKEND = Path(__file__).resolve().parents[1]
ROOT = BACKEND.parent
REFERENCE = ROOT / "docs" / "reference"

if str(BACKEND / "scripts") not in sys.path:
    sys.path.insert(0, str(BACKEND / "scripts"))

import verify_phase4_crosscheck as V  # noqa: E402


def _shadow(destination: Path) -> Path:
    """`docs/reference` as hard links, so a case costs no copying.

    The artifacts run to ~100 MB, most of it two outcome files that every
    case reads and none perturbs. Linking keeps a case at the price of one
    file.
    """
    destination.mkdir(parents=True, exist_ok=True)
    for path in REFERENCE.iterdir():
        if not path.is_file() or path.suffix == ".gz":
            continue
        target = destination / path.name
        try:
            os.link(path, target)
        except OSError:                       # different volume, or no rights
            shutil.copy2(path, target)
    return destination


def _writable(shadow: Path, name: str) -> Path:
    """Break the hard link for one file, so perturbing it cannot touch the
    committed artifact."""
    path = shadow / name
    text = path.read_bytes()
    path.unlink()
    path.write_bytes(text)
    return path


# --- the perturbations ------------------------------------------------------
# Each returns the check name it must make fail. The name is the point: a
# case that goes red elsewhere has not demonstrated anything.

def a_ceiling_moved_between_the_arms(shadow: Path) -> str:
    path = _writable(shadow, "phase4_fedavg_ceilings.csv")
    frame = pd.read_csv(path)
    frame.loc[0, "oracle_recall"] = float(frame.loc[0, "oracle_recall"]) + 0.01
    frame.to_csv(path, index=False)
    return "4.2 ceiling rows where anything moved"


def the_reload_changed_one_of_d1s_rows(shadow: Path) -> str:
    path = _writable(shadow, "phase4_fedavg_summary.csv")
    frame = pd.read_csv(path)
    row = frame.index[(frame.visibility_target == 1.0) & (frame.seed == 0)][0]
    frame.loc[row, "campaign_recall"] = 0.123456
    frame.to_csv(path, index=False)
    return "columns where D1's rows changed on the reload path"


def a_tau_at_the_grid_floor_came_back(shadow: Path) -> str:
    path = _writable(shadow, "phase4_fedavg_institutions.csv")
    frame = pd.read_csv(path)
    frame.loc[0, "tau_f1"] = 0.1
    frame.to_csv(path, index=False)
    return "4.2 institution-cells with a tau below 0.4"


def the_published_41_arm_was_edited(shadow: Path) -> str:
    path = _writable(shadow, "phase4_isolated_summary.csv")
    frame = pd.read_csv(path)
    frame.loc[0, "campaign_recall"] = 0.999
    frame.to_csv(path, index=False)
    return "the published 4.1 summary, by sha256"


def the_excluded_cells_were_paired_anyway(shadow: Path) -> str:
    path = _writable(shadow, "phase4_compare.json")
    report = json.loads(path.read_text(encoding="utf-8"))
    for row in report["provenance"]:
        if row["unit"] == "per_institution":
            row["pairs_compared"] = 8064
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return "per_institution: pairs compared"


def an_undecidable_row_was_given_a_verdict(shadow: Path) -> str:
    path = _writable(shadow, "phase4_compare.csv")
    frame = pd.read_csv(path)
    blank = frame.index[frame.below_resolution_floor.isna()][0]
    frame.loc[blank, "below_resolution_floor"] = True
    frame.to_csv(path, index=False)
    return "rows with a floor verdict of neither kind"


def the_zero_ceiling_slice_produced_relative_rows(shadow: Path) -> str:
    path = _writable(shadow, "phase4_compare.csv")
    frame = pd.read_csv(path)
    extra = frame[(frame.metric == "campaign_recall")
                  & (frame.eval_split == "stress")
                  & (frame.test_subset == "fully_observed")].copy()
    extra["metric"] = "recall_relative_to_ceiling"
    pd.concat([frame, extra], ignore_index=True).to_csv(path, index=False)
    # The check's name gained its contrast on 2026-12-07, when the comparison
    # grew 4.4's two contrasts and a bare `per_institution` no longer named
    # one family. This test caught the rename, which is its other job.
    return "fedavg - isolated [per_institution]: relative-recall difference rows"


def a_denominator_disagreed_between_the_arms(shadow: Path) -> str:
    path = _writable(shadow, "phase4_compare.json")
    report = json.loads(path.read_text(encoding="utf-8"))
    for row in report["provenance"]:
        row["denominator_disagreement"]["n_campaigns"] = 2.0
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return "per_institution: n_campaigns disagreement between the arms"


CASES = {
    "twelve_cell_fedavg": [
        a_ceiling_moved_between_the_arms,
        the_reload_changed_one_of_d1s_rows,
        a_tau_at_the_grid_floor_came_back,
        the_published_41_arm_was_edited,
    ],
    "comparison": [
        the_excluded_cells_were_paired_anyway,
        an_undecidable_row_was_given_a_verdict,
        the_zero_ceiling_slice_produced_relative_rows,
        a_denominator_disagreed_between_the_arms,
    ],
}


def _run(section: str, shadow: Path):
    """Run one section against a shadow of the artifacts."""
    original = V.REFERENCE
    V.REFERENCE = shadow
    try:
        checker = V.Checker()
        getattr(V, section)(checker)
    finally:
        V.REFERENCE = original
    return checker.rows


@pytest.mark.parametrize("section", sorted(CASES))
def test_the_section_is_green_against_the_real_artifacts(section, tmp_path):
    rows = _run(section, _shadow(tmp_path / "reference"))
    failed = [r["figure"] for r in rows if r["status"] == "FAIL"]
    skipped = [r["figure"] for r in rows if r["status"] == "SKIPPED"]
    assert rows, f"{section} produced no checks at all"
    assert not failed, f"{section} is red on the committed artifacts: {failed}"
    assert not skipped, (
        f"{section} skipped {skipped} - a missing artifact makes this suite "
        "pass without checking anything, which is the failure mode to avoid"
    )


@pytest.mark.parametrize(
    "section,perturb",
    [(s, f) for s, fs in sorted(CASES.items()) for f in fs],
    ids=[f.__name__ for _, fs in sorted(CASES.items()) for f in fs],
)
def test_breaking_the_data_turns_the_right_check_red(section, perturb, tmp_path):
    shadow = _shadow(tmp_path / "reference")
    expected = perturb(shadow)
    failed = [r["figure"] for r in _run(section, shadow)
              if r["status"] == "FAIL"]
    assert expected in failed, (
        f"{perturb.__name__} did not fail {expected!r}. Red instead: "
        f"{failed}. A section that stays green on a broken artifact is not "
        "checking it; a section that goes red elsewhere is not checking THIS"
    )
