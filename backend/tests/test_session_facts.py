"""A session's facts are stated twice, so something has to compare them.

On 2026-11-30 the run sheet's section 5p said its cells ran in the order
``a, b, b2, c, d, d2, e, f, g, h, i`` while the section had always carried
twelve, ``j`` being the archive. The README's own enumeration was right, which
is exactly how the slip survived: two documents disagreed and nothing looked
at both. A test for the four Kaggle notebook titles - the drift that was
noticed first - would not have caught it.

So what is pinned here is not a list of strings but the **session facts**, for
every session the run sheet describes with a settings table:

* the notebook title,
* the Add Input rows,
* the cell order, and the cells that are actually there,
* the exit codes the session pre-registers.

**The run sheet is the single source.** Every fact is parsed out of it, and
the README is then required to carry the same fact in a canonical form -
nothing is listed here twice, and adding a session to the sheet extends the
test with no edit at all. Two of the checks are internal to the sheet and need
no second document: the order line against the cells present, and the settings
table's `Inputs` row against the rows-to-tick table. The order check is the
one that would have caught the 2026-11-30 slip on its own.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1]
ROOT = BACKEND.parent
SHEET = BACKEND / "scripts" / "kaggle" / "run_on_kaggle.md"
README = ROOT / "README.md"


def _unmark(text: str) -> str:
    """A table cell's visible text, without markdown emphasis."""
    return text.replace("**", "").replace("`", "").strip()


class Session:
    """One session of the run sheet, as the sheet states it."""

    def __init__(self, anchor: str, heading: str, body: str):
        self.anchor = anchor                      # e.g. "5p"
        self.heading = heading
        self.body = body
        match = re.search(r"session (\w+)", heading)
        self.name = match.group(1) if match else anchor

        # --- the settings table ---------------------------------------
        self.settings: dict[str, str] = {}
        in_table = False
        for line in body.splitlines():
            if line.startswith("| Setting | Value |"):
                in_table = True
                continue
            if in_table:
                if not line.startswith("|"):
                    break
                cells = [c.strip() for c in line.strip("|").split("|")]
                if len(cells) == 2 and not set(cells[0]) <= {"-", ":"}:
                    self.settings[_unmark(cells[0])] = cells[1]

        # --- the rows to tick ------------------------------------------
        self.inputs: list[str] = []
        in_inputs = False
        for line in body.splitlines():
            if line.startswith("| Add Input row |"):
                in_inputs = True
                continue
            if in_inputs:
                if not line.startswith("|"):
                    break
                cells = [c.strip() for c in line.strip("|").split("|")]
                if cells and not set(cells[0]) <= {"-", ":"}:
                    self.inputs.append(_unmark(cells[0]))

        # --- the order line, and the cells that are really there -------
        order = re.search(r"\*\*Order: (.*?)\*\*", body, re.S)
        self.order = re.findall(r"`([a-z]\d?)`", order.group(1)) if order else []
        self.cells = [
            re.match(r"#\s*\w+?([a-z]\d?)\s", block.lstrip()).group(1)
            for block in re.findall(r"```python\n(.*?)```", body, re.S)
            if re.match(r"#\s*" + re.escape(self.name) + r"[a-z]", block.lstrip())
        ]

    @property
    def title(self) -> str | None:
        row = self.settings.get("Notebook title")
        if not row:
            return None
        found = re.search(r"`([^`]+)`", row)
        return found.group(1) if found else None

    @property
    def exits(self) -> list[tuple[str, str]]:
        for key, row in self.settings.items():
            if key.startswith("Expected exit"):
                return re.findall(r"`([\w-]+)`\s*\*\*(\d+)\*\*", row)
        return []

    @property
    def canonical_exits(self) -> str:
        return ", ".join(f"{cmd} {code}" for cmd, code in self.exits)

    def __repr__(self) -> str:
        return f"<{self.anchor} {self.name}>"


def _sessions() -> list[Session]:
    """Every sheet section that describes a session with a settings table."""
    text = SHEET.read_text(encoding="utf-8")
    parts = re.split(r"^## ", text, flags=re.M)[1:]
    out = []
    for part in parts:
        heading, _, body = part.partition("\n")
        if "| Setting | Value |" not in body:
            continue
        anchor = heading.split(".", 1)[0].strip()
        out.append(Session(anchor, heading, body))
    return out


SESSIONS = _sessions()
IDS = [s.anchor for s in SESSIONS]


def test_the_sheet_describes_the_sessions_this_file_expects():
    """A session losing its settings table would silently empty this file."""
    assert len(SESSIONS) >= 2, (
        "fewer sessions with a settings table than the two (D1, D2) that "
        f"exist: {SESSIONS}. A parametrised suite over an empty list passes "
        "without checking anything, which is the failure mode to avoid"
    )
    assert {s.name for s in SESSIONS} >= {"D1", "D2"}, [s.name for s in SESSIONS]


@pytest.mark.parametrize("session", SESSIONS, ids=IDS)
def test_the_order_line_lists_exactly_the_cells_that_are_there(session):
    """The 2026-11-30 slip, caught inside one document.

    `j` was in the section and not in the order line. Neither the README nor
    any string list was needed to see it - the sheet contradicted itself.
    """
    assert session.order, f"{session.anchor} has no **Order:** line"
    assert session.cells, f"{session.anchor} has no `{session.name}x` cells"
    assert session.order == session.cells, (
        f"{session.anchor} ({session.name}) says it runs "
        f"{session.order} and contains {session.cells}. One of the two is "
        "wrong, and the order line is what a reader pastes from"
    )


@pytest.mark.parametrize("session", SESSIONS, ids=IDS)
def test_the_settings_table_mentions_every_row_to_tick(session):
    assert session.inputs, f"{session.anchor} has no rows-to-tick table"
    row = session.settings.get("Inputs", "")
    for title in session.inputs:
        assert title in _unmark(row), (
            f"{session.anchor}'s Inputs row does not mention {title!r}, which "
            "its own rows-to-tick table says to attach"
        )


@pytest.mark.parametrize("session", SESSIONS, ids=IDS)
def test_the_session_has_a_notebook_title_and_pre_registered_exits(session):
    assert session.title, (
        f"{session.anchor} has no `Notebook title` row. A session identified "
        "by what its output contains is a row someone has to go and read "
        "before they can tick it"
    )
    assert session.exits, (
        f"{session.anchor}'s expected-exit row names no `command` **code** "
        "pair, so the code it pre-registers cannot be checked against the "
        "README or against the log"
    )


def _live_readme() -> str:
    """The README minus its historical record.

    The Changelog and the Decision log quote values that were *once* true,
    including values that were wrong - that is what they are for. Measured
    while writing this file: reinstating the 2026-11-30 order slip left the
    cross-document check green, because the changelog entry describing the
    slip contains the slip's own text. A check on what is true now must not
    be satisfiable by a record of what used to be, so the dated log rows and
    everything from the Changelog onwards are cut.
    """
    text = README.read_text(encoding="utf-8")
    text = text.split("\n## Changelog")[0]
    kept = "\n".join(
        line for line in text.splitlines()
        if not re.match(r"^\| 20\d\d-\d\d-\d\d \|", line)
    )
    # Prose wraps, so a cell list can straddle a line break. Compare on
    # collapsed whitespace or the check fails on the typesetting.
    return re.sub(r"\s+", " ", kept)


def _readme_session_rows() -> dict[str, list[str]]:
    """The README's session table, as {session: [backticked cells]}.

    One row per session, second column `title` - `exits`. Parsed rather than
    searched, because a *contradiction* is what a substring check cannot
    see: measured while writing this file, replacing this row's title with a
    wrong one left the search green, since the correct title still appeared
    in the prose two paragraphs above.
    """
    out = {}
    for line in README.read_text(encoding="utf-8").splitlines():
        # `\w+`, not `\w\d`: the first version assumed a session is named
        # like "D1" and session F - one letter - was invisible to it, so the
        # check passed by finding no row to compare. A mechanism that goes
        # quiet on an input it did not anticipate is the failure this file
        # exists to prevent, so it is written to match any session name.
        match = re.match(r"^\|\s*\*\*(\w+)\*\*\s*\|(.*)$", line)
        if match:
            cells = [c.strip() for c in match.group(2).split("|")]
            out[match.group(1)] = re.findall(r"`([^`]+)`", cells[0])
    return out


@pytest.mark.parametrize("session", SESSIONS, ids=IDS)
def test_the_readme_session_table_states_the_title_and_exits_the_sheet_does(
    session,
):
    rows = _readme_session_rows()
    assert session.name in rows, (
        f"the README's session table has no {session.name} row, so the "
        "notebook title and the exit codes it pre-registers are stated in "
        "prose only, where a wrong second statement cannot be detected"
    )
    stated = rows[session.name]
    assert stated[:2] == [session.title, session.canonical_exits], (
        f"the README's {session.name} row says {stated[:2]} where the run "
        f"sheet says {[session.title, session.canonical_exits]}"
    )


@pytest.mark.parametrize("session", SESSIONS, ids=IDS)
def test_the_readme_carries_the_same_session_facts(session):
    """Derived from the sheet, required of the README - never listed twice.

    This one is a presence check, and presence is weaker than agreement: it
    proves the README states the fact, not that it states it nowhere else
    differently. The two facts where that gap matters are covered
    structurally instead - the title and the exits by the session-table
    comparison above, the cell order by the sheet's own order-against-cells
    check, which needs no second document at all.
    """
    readme = _live_readme()
    missing = []
    if session.title not in readme:
        missing.append(f"notebook title {session.title!r}")
    if f"`{', '.join(session.order)}`" not in readme:
        missing.append(f"cell order `{', '.join(session.order)}`")
    for title in session.inputs:
        if title not in readme:
            missing.append(f"input row {title!r}")
    if session.canonical_exits and session.canonical_exits not in readme:
        missing.append(f"pre-registered exits {session.canonical_exits!r}")
    assert not missing, (
        f"the README does not carry {session.anchor} ({session.name})'s "
        f"facts as the run sheet states them: {missing}. The sheet is the "
        "source; quote it there rather than restating it, and if a fact "
        "changed, change it in the sheet and bring the README along in the "
        "same commit"
    )
