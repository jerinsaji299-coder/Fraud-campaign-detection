"""Session D2's cells are committed files, and the notebook only calls them.

Eight of D2's twelve cells moved out of `run_on_kaggle.md` and into
`scripts/kaggle/d2/` on 2026-11-30. The point of the move is that a pasted
cell cannot be reviewed, diffed or run, so these tests hold the three
properties that make the move worth anything:

1. **the notebook stops on failure** - each cell is one
   `subprocess.run([...], check=True)` of a committed file, and nothing in
   D2 uses IPython's `!python`, which does not raise on a nonzero exit;
2. **the files and the cells agree** - every file is invoked by exactly one
   cell and every invoked file exists, so a renamed script cannot leave a
   cell pointing at nothing;
3. **two of them actually run here**, against this checkout's committed
   artifacts, which is what a pasted cell could never offer.

`a`, `b`, `b2` and `j` stay pasted deliberately: they are the dataset path,
the clone, the capability probe that must run *before* the clone can be
trusted, and the archive - each one either cannot come from the clone or is
the thing being checked.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1]
ROOT = BACKEND.parent
D2 = BACKEND / "scripts" / "kaggle" / "d2"
SHEET = BACKEND / "scripts" / "kaggle" / "run_on_kaggle.md"

#: cell -> the file it must invoke, in the order the notebook runs them.
MIGRATED = {
    "D2c": "d2c_inputs.py",
    "D2d": "d2d_preflight.py",
    "D2d2": "d2d2_featurisation.py",
    "D2e": "d2e_signals.py",
    "D2f": "d2f_cells.py",
    "D2g": "d2g_soundness.py",
    "D2h": "d2h_compare.py",
    "D2i": "d2i_headline.py",
}

#: the four that stay pasted, and why they cannot be files.
PASTED = ("D2a", "D2b", "D2b2", "D2j")


def _cells() -> dict[str, str]:
    """D2's python cells, by cell id."""
    text = SHEET.read_text(encoding="utf-8")
    out = {}
    for block in re.findall(r"```python\n(.*?)```", text, re.S):
        first = block.lstrip().splitlines()[0]
        match = re.match(r"#\s*(D2\w*)\s", first)
        if match:
            out[match.group(1)] = block
    return out


def test_every_migrated_cell_is_one_checked_invocation():
    cells = _cells()
    for cell, filename in MIGRATED.items():
        assert cell in cells, f"{cell} is missing from the run sheet"
        body = cells[cell]
        code = [l for l in body.splitlines()
                if l.strip() and not l.lstrip().startswith("#")]
        assert code == [
            "import subprocess, sys",
            f'subprocess.run([sys.executable, "scripts/kaggle/d2/{filename}"],',
            '               cwd="/kaggle/temp/repo/backend", check=True)',
        ], (
            f"{cell} is no longer a single checked invocation of {filename}. "
            "If logic has crept back into the notebook it is unreviewable "
            "again; put it in the file."
        )


def test_no_d2_cell_uses_a_shell_escape_that_swallows_failure():
    for cell, body in _cells().items():
        for line in body.splitlines():
            stripped = line.strip()
            assert not stripped.startswith("!python"), (
                f"{cell} runs a script with IPython's `!`, which does NOT "
                "raise on a nonzero exit - the cell would print a traceback "
                "and the session would carry on. Use subprocess.run([...], "
                "check=True)."
            )


def test_the_four_pasted_cells_are_still_pasted():
    """Not an oversight: each is the thing that cannot come from the clone."""
    cells = _cells()
    for cell in PASTED:
        assert cell in cells, f"{cell} is missing from the run sheet"
        assert "scripts/kaggle/d2/" not in cells[cell], (
            f"{cell} now invokes a file in the clone. `a` is the dataset "
            "path, `b` IS the clone, `b2` checks the clone before it is "
            "trusted - a check of the clone that runs from inside it is "
            "circular - and `j` archives /kaggle/working."
        )


def test_the_files_and_the_cells_agree():
    on_disk = {p.name for p in D2.glob("*.py")} - {"paths.py"}
    invoked = set(MIGRATED.values())
    assert on_disk == invoked, (
        "scripts/kaggle/d2/ and the notebook have drifted apart: "
        f"only on disk {sorted(on_disk - invoked)}, "
        f"only invoked {sorted(invoked - on_disk)}"
    )
    for filename in invoked:
        assert (D2 / filename).exists(), filename


@pytest.mark.parametrize("filename", sorted(MIGRATED.values()))
def test_every_cell_compiles(filename):
    source = (D2 / filename).read_text(encoding="utf-8")
    compile(source, filename, "exec")
    assert source.startswith('"""D2'), (
        f"{filename} must open with the cell id it came from, so a reader of "
        "the notebook can find it and a reader of it can find the notebook"
    )


@pytest.mark.parametrize("filename", ["d2d_preflight.py", "d2e_signals.py"])
def test_the_two_self_contained_cells_run_against_this_checkout(filename):
    """The ones whose every input is committed, so they are runnable here.

    This is what the migration bought. `PHASE4_REPO` points `paths` at this
    checkout instead of `/kaggle/temp/repo`; the other six need attached
    datasets or a finished run, so they are compile-checked above and run on
    Kaggle.
    """
    env = dict(os.environ, PHASE4_REPO=str(ROOT), PYTHONIOENCODING="utf-8")
    done = subprocess.run(
        [sys.executable, f"scripts/kaggle/d2/{filename}"],
        cwd=str(BACKEND), env=env, capture_output=True, text=True,
    )
    assert done.returncode == 0, (
        f"{filename} failed against the committed artifacts:\n"
        f"{done.stdout[-3000:]}\n{done.stderr[-3000:]}"
    )
