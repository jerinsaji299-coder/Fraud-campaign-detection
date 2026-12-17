"""The manifest's [skip] marker, verified in both directions.

The manifest compares the check names a run produced against a committed
list, and fails on a difference either way. That caught deletions and caught
a section that raised, but it compared names only - and a check whose
evidence is missing reports SKIPPED while keeping its name. So a `figure()`
whose regex stopped matching passed both name rows with nothing behind it,
and the paper's Appendix B claims every reported figure is mapped by a table
this suite runs.

A marker alone would not fix that; it would move the problem. A declared skip
that is never withdrawn is a check silenced forever, which is the same hole
with a tidier audit trail. So the marker is checked in both directions, and
so is this file:

  * `test_an_undeclared_skip_*` - a check that skips without the manifest
    saying so fails the audit.
  * `test_a_marker_that_outlived_*` - a declared skip whose check has started
    reporting a verdict fails the audit.

The last test is the one that matters most: it takes the real
`lead_time_definition` section, breaks the paper the way an edit would, and
shows the two name rows staying green while the new row goes red. That is the
failure mode stated as a run, not as a claim about one.

Added 2026-12-17, with the marker.
"""

from __future__ import annotations

import io
import re
import subprocess
import sys
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1]
ROOT = BACKEND.parent

if str(BACKEND / "scripts") not in sys.path:
    sys.path.insert(0, str(BACKEND / "scripts"))

import verify_phase4_crosscheck as V  # noqa: E402

NAME_ROWS = (
    "manifest: every manifested check ran",
    "manifest: every executed check is manifested",
)
MARKED = "manifest: every skip is marked"
STALE = "manifest: no skip marker outlived its skip"


@pytest.fixture
def manifest(tmp_path, monkeypatch):
    """A manifest of this test's own, in place of the committed one."""
    path = tmp_path / "manifest.txt"
    monkeypatch.setattr(V, "MANIFEST", path)
    return path


def write(entries: dict[str, list[tuple[str, str]]]) -> None:
    """Write a manifest from (name, status) pairs, as --write-manifest does."""
    V._write_manifest(entries)


def audit(executed: list[tuple[str, str, str]]) -> dict[str, str]:
    """Run the audit over one run's (section, name, status) triples."""
    checker = V.Checker()
    V.manifest_audit(checker, executed)
    return {row["figure"]: row["status"] for row in checker.rows}


# --- the marker itself -----------------------------------------------------

def test_the_marker_round_trips(manifest):
    write({"control_group": [("a passing check", "PASS"),
                             ("a skipped check", "SKIPPED")]})
    text = manifest.read_text(encoding="utf-8")
    assert "a passing check\n" in text
    assert "a skipped check" + V.SKIP_MARKER in text
    assert V._read_manifest() == [
        ("control_group", "a passing check", False),
        ("control_group", "a skipped check", True),
    ]


def test_a_run_matching_its_manifest_is_green(manifest):
    write({"control_group": [("a passing check", "PASS"),
                             ("a skipped check", "SKIPPED")]})
    rows = audit([("control_group", "a passing check", "PASS"),
                  ("control_group", "a skipped check", "SKIPPED")])
    assert set(rows.values()) == {"PASS"}, rows


def test_an_undeclared_skip_fails_the_audit(manifest):
    """The direction the name-only audit was blind to."""
    write({"control_group": [("a check with evidence", "PASS")]})
    rows = audit([("control_group", "a check with evidence", "SKIPPED")])
    assert rows[MARKED] == "FAIL", rows
    # The point of the case: the two rows that existed before stay green, so
    # the suite reported a silenced check as a clean run.
    assert all(rows[name] == "PASS" for name in NAME_ROWS), rows
    assert rows[STALE] == "PASS", rows


def test_a_marker_that_outlived_its_skip_fails_the_audit(manifest):
    """The other direction: a silenced check cannot stay silenced."""
    write({"control_group": [("a check with no evidence yet", "SKIPPED")]})
    rows = audit([("control_group", "a check with no evidence yet", "PASS")])
    assert rows[STALE] == "FAIL", rows
    assert all(rows[name] == "PASS" for name in NAME_ROWS), rows
    assert rows[MARKED] == "PASS", rows


def test_a_marker_on_a_check_that_now_fails_is_also_stale(manifest):
    """A marker asserts the check cannot run, which a FAIL disproves too.

    The FAIL already turns the suite red, so this row adds no alarm - it adds
    the reason the marker has to come off, which the next green run would
    otherwise keep.
    """
    write({"control_group": [("a check with no evidence yet", "SKIPPED")]})
    rows = audit([("control_group", "a check with no evidence yet", "FAIL")])
    assert rows[STALE] == "FAIL", rows


def test_a_declared_skip_that_never_ran_is_reported_once(manifest):
    """Missing and stale are different defects and must not be conflated."""
    write({"control_group": [("a check that vanished", "SKIPPED")]})
    rows = audit([])
    assert rows["manifest: every manifested check ran"] == "FAIL", rows
    assert rows[STALE] == "PASS", rows


# --- the real section, broken the way an edit would break it ---------------

def test_a_figure_whose_regex_stops_matching_is_caught(tmp_path):
    """The failure mode the marker exists for, on the live suite.

    `lead_time_definition` parses the paper's own numbers out of the `.tex`.
    Remove the row Table IV states the lead in - as a table edit would - and
    the two checks reading it SKIP while keeping their manifested names. The
    committed manifest expects a verdict from them, so the new row goes red
    and the two older rows do not.
    """
    paper = tmp_path / "paper.tex"
    text = io.open(V.PAPER, encoding="utf-8").read()
    broken, count = re.subn(r"Median discovery lead \(h\) & [\d.]+ & [\d.]+",
                            "Median discovery lead (h) & see text", text)
    assert count == 1, "the paper no longer states Table IV's lead row"
    paper.write_text(broken, encoding="utf-8")

    checker = V.Checker()
    original = V.PAPER
    V.PAPER = paper
    try:
        V.lead_time_definition(checker)
    finally:
        V.PAPER = original

    executed = [("lead_time_definition", row["figure"], row["status"])
                for row in checker.rows]
    skipped = [name for _, name, status in executed if status == "SKIPPED"]
    assert skipped == ["the paper's Table IV lead, L=24",
                       "the paper's Table IV lead, L=48"], skipped

    rows = audit(executed + [
        (section, name, "SKIPPED" if mark else "PASS")
        for section, name, mark in V._read_manifest()
        if section != "lead_time_definition"
    ])
    assert rows[MARKED] == "FAIL", rows
    assert all(rows[name] == "PASS" for name in NAME_ROWS), rows


def test_the_whole_checker_runs_green_as_part_of_this_suite():
    """Appendix B says the checker "is run as part of the test suite".

    It was not. Four of its twenty sections ran under pytest - two here and
    two in `test_crosscheck_injections.py` - and the other sixteen ran only
    when somebody typed the command. That is an intention written as a fact,
    which is the defect family this project keeps naming, so the sentence is
    made true here rather than softened in the paper.

    Run as a subprocess, because "executable" is half the claim. About 25 s.
    """
    done = subprocess.run(
        [sys.executable, str(BACKEND / "scripts"
                             / "verify_phase4_crosscheck.py")],
        cwd=BACKEND, capture_output=True, text=True, encoding="utf-8",
        errors="replace",
    )
    tail = "\n".join(done.stdout.strip().split("\n")[-6:])
    assert done.returncode == 0, f"{tail}\n--- stderr ---\n{done.stderr}"
    assert re.search(r"\d+ passed, 0 failed, 0 skipped", done.stdout), tail


def test_the_committed_manifest_declares_no_skip_that_is_not_one():
    """The suite's own state, so this file is not only about synthetic runs."""
    marked = [(section, name) for section, name, mark in V._read_manifest()
              if mark]
    assert marked == [], (
        "these lines declare an expected skip: either their evidence has "
        "landed and the marker is stale, or the README's §[the cross-check] "
        f"has to say what they are waiting for - {marked}")


def test_the_marker_survives_a_regeneration(tmp_path, monkeypatch):
    """`--write-manifest` must re-emit markers, not quietly drop them.

    Regeneration is the one operation that rewrites every line, so it is
    where a marker would be lost without anyone editing it away.
    """
    path = tmp_path / "manifest.txt"
    monkeypatch.setattr(V, "MANIFEST", path)
    write({"results_page": [("one", "PASS"), ("two", "SKIPPED")]})
    first = V._read_manifest()
    write({"results_page": [(name, "SKIPPED" if mark else "PASS")
                            for _, name, mark in first]})
    assert V._read_manifest() == first


def test_the_committed_manifest_is_what_the_script_produces(tmp_path):
    """A manifest edited by hand instead of regenerated drifts in format.

    Compares the committed file byte for byte against a fresh write of the
    same names, so a stray marker, a lost section heading or a hand-edited
    line is a failure here rather than a surprise on the next regeneration.
    """
    committed = io.open(
        BACKEND / "scripts" / "verify_phase4_crosscheck_manifest.txt",
        encoding="utf-8").read()
    rewritten = tmp_path / "manifest.txt"
    by_section: dict[str, list[tuple[str, str]]] = {}
    for section, name, mark in V._read_manifest():
        by_section.setdefault(section, []).append(
            (name, "SKIPPED" if mark else "PASS"))
    original = V.MANIFEST
    V.MANIFEST = rewritten
    try:
        V._write_manifest(by_section)
        assert io.open(rewritten, encoding="utf-8").read() == committed
    finally:
        V.MANIFEST = original
