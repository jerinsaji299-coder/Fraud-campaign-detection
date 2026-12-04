"""A session's cells are committed files, and the notebook only calls them.

Eight of D2's twelve cells moved out of `run_on_kaggle.md` and into
`scripts/kaggle/d2/` on 2026-11-30, and session F was written the same way on
2026-12-04. The point is that a pasted cell cannot be reviewed, diffed or run,
so these tests hold the three properties that make it worth anything:

1. **the notebook stops on failure** - each cell is one
   `subprocess.run([...], check=True)` of a committed file, and nothing in
   D2 uses IPython's `!python`, which does not raise on a nonzero exit;
2. **the files and the cells agree** - every file is invoked by exactly one
   cell and every invoked file exists, so a renamed script cannot leave a
   cell pointing at nothing;
3. **the self-contained ones actually run here**, against this checkout's
   committed artifacts, which is what a pasted cell could never offer.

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
KAGGLE = BACKEND / "scripts" / "kaggle"
SHEET = KAGGLE / "run_on_kaggle.md"

#: session -> {cell: the file it must invoke}, in notebook order. Adding a
#: session here is the whole of the work; nothing below is per-session.
MIGRATED = {
    "d2": {
        "D2c": "d2c_inputs.py",
        "D2d": "d2d_preflight.py",
        "D2d2": "d2d2_featurisation.py",
        "D2e": "d2e_signals.py",
        "D2f": "d2f_cells.py",
        "D2g": "d2g_soundness.py",
        "D2h": "d2h_compare.py",
        "D2i": "d2i_headline.py",
    },
    "f": {
        "Fc": "fc_inputs.py",
        "Fd": "fd_preflight.py",
        "Fd2": "fd2_environment.py",
        "Fe": "fe_signals.py",
        "Ff": "ff_centralized.py",
        "Fg": "fg_soundness.py",
        "Fh": "fh_compare.py",
        "Fi": "fi_headline.py",
    },
}

#: per session, the cells that stay pasted - and they cannot be files.
PASTED = {
    "d2": ("D2a", "D2b", "D2b2", "D2j"),
    "f": ("Fa", "Fb", "Fb2", "Fj"),
}

#: per session, the cells whose every input is committed, so they RUN here.
RUNNABLE = {
    "d2": ("d2d_preflight.py", "d2e_signals.py"),
    "f": ("fd_preflight.py", "fe_signals.py", "fd2_environment.py"),
}

#: cell id -> session, derived rather than listed twice.
OWNER = {cell: session for session, cells in MIGRATED.items()
         for cell in cells}
PAIRS = [(session, cell, filename)
         for session, cells in MIGRATED.items()
         for cell, filename in cells.items()]


def _cells() -> dict[str, str]:
    """Every python cell of every migrated session, by cell id."""
    text = SHEET.read_text(encoding="utf-8")
    wanted = set(OWNER) | {c for cs in PASTED.values() for c in cs}
    out = {}
    for block in re.findall(r"```python\n(.*?)```", text, re.S):
        first = block.lstrip().splitlines()[0]
        match = re.match(r"#\s*(\w+)\s", first)
        if match and match.group(1) in wanted:
            out[match.group(1)] = block
    return out


@pytest.mark.parametrize("session,cell,filename", PAIRS,
                         ids=[f"{c}" for _, c, _ in PAIRS])
def test_every_migrated_cell_is_one_checked_invocation(session, cell, filename):
    cells = _cells()
    assert cell in cells, f"{cell} is missing from the run sheet"
    body = cells[cell]
    code = [l for l in body.splitlines()
            if l.strip() and not l.lstrip().startswith("#")]
    assert code == [
            "import subprocess, sys",
            f'subprocess.run([sys.executable, '
            f'"scripts/kaggle/{session}/{filename}"],',
            '               cwd="/kaggle/temp/repo/backend", check=True)',
        ], (
            f"{cell} is no longer a single checked invocation of {filename}. "
            "If logic has crept back into the notebook it is unreviewable "
            "again; put it in the file."
        )


def test_no_migrated_cell_uses_a_shell_escape_that_swallows_failure():
    for cell, body in _cells().items():
        for line in body.splitlines():
            stripped = line.strip()
            assert not stripped.startswith("!python"), (
                f"{cell} runs a script with IPython's `!`, which does NOT "
                "raise on a nonzero exit - the cell would print a traceback "
                "and the session would carry on. Use subprocess.run([...], "
                "check=True)."
            )


@pytest.mark.parametrize("session", sorted(PASTED))
def test_the_four_pasted_cells_are_still_pasted(session):
    """Not an oversight: each is the thing that cannot come from the clone."""
    cells = _cells()
    for cell in PASTED[session]:
        assert cell in cells, f"{cell} is missing from the run sheet"
        assert f"scripts/kaggle/{session}/" not in cells[cell], (
            f"{cell} now invokes a file in the clone. `a` is the dataset "
            "path, `b` IS the clone, `b2` checks the clone before it is "
            "trusted - a check of the clone that runs from inside it is "
            "circular - and `j` archives /kaggle/working."
        )


@pytest.mark.parametrize("session", sorted(MIGRATED))
def test_the_files_and_the_cells_agree(session):
    directory = KAGGLE / session
    on_disk = {p.name for p in directory.glob("*.py")} - {"paths.py"}
    invoked = set(MIGRATED[session].values())
    assert on_disk == invoked, (
        f"scripts/kaggle/{session}/ and the notebook have drifted apart: "
        f"only on disk {sorted(on_disk - invoked)}, "
        f"only invoked {sorted(invoked - on_disk)}"
    )
    for filename in invoked:
        assert (directory / filename).exists(), filename
    assert (directory / "paths.py").exists(), (
        f"{session}/ has no paths.py, so its cells carry the Kaggle paths "
        "inline again and cannot be run against a checkout"
    )


@pytest.mark.parametrize("session,cell,filename", PAIRS,
                         ids=[f for _, _, f in PAIRS])
def test_every_cell_compiles(session, cell, filename):
    source = (KAGGLE / session / filename).read_text(encoding="utf-8")
    compile(source, filename, "exec")
    assert source.startswith(f'"""{cell} '), (
        f"{filename} must open with the cell id it came from ({cell}), so a "
        "reader of the notebook can find it and a reader of it can find the "
        "notebook"
    )


@pytest.mark.parametrize(
    "session,filename",
    [(s, f) for s, fs in sorted(RUNNABLE.items()) for f in fs],
    ids=[f for _, fs in sorted(RUNNABLE.items()) for f in fs],
)
def test_the_self_contained_cells_run_against_this_checkout(
    session, filename, tmp_path,
):
    """The ones whose every input is committed, so they are runnable here.

    This is what the migration bought. `PHASE4_REPO` points `paths` at this
    checkout instead of `/kaggle/temp/repo` and `PHASE4_OUT` at a temporary
    directory, so a cell that writes its record cannot write into the repo;
    the rest need attached datasets or a finished run, so they are
    compile-checked above and run on Kaggle.
    """
    env = dict(os.environ, PHASE4_REPO=str(ROOT), PHASE4_OUT=str(tmp_path),
               PYTHONIOENCODING="utf-8")
    done = subprocess.run(
        [sys.executable, f"scripts/kaggle/{session}/{filename}"],
        cwd=str(BACKEND), env=env, capture_output=True, text=True,
    )
    assert done.returncode == 0, (
        f"{filename} failed against the committed artifacts:\n"
        f"{done.stdout[-3000:]}\n{done.stderr[-3000:]}"
    )
