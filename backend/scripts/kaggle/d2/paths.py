"""Where session D2's files live, for every cell in this directory.

The defaults are the Kaggle paths the pasted cells carried inline, so a cell
moved here behaves exactly as it did in the notebook. The three environment
overrides exist for one reason: a cell that can only be read cannot be
checked, and these can now be **run against a local checkout** before they
are trusted on Kaggle. `tests/test_d2_cells.py` does that for the two cells
whose inputs are all committed.

    PHASE4_REPO   the clone            (default /kaggle/temp/repo)
    PHASE4_OUT    the session's output (default /kaggle/working)
    PHASE4_INPUT  attached datasets    (default /kaggle/input)

Importing this module also puts the clone's `backend/src` on `sys.path`,
which is what every cell's first two lines used to do.
"""
from __future__ import annotations

import os
import pathlib
import sys

REPO = pathlib.Path(os.environ.get("PHASE4_REPO", "/kaggle/temp/repo"))
OUT = pathlib.Path(os.environ.get("PHASE4_OUT", "/kaggle/working"))
INPUT = pathlib.Path(os.environ.get("PHASE4_INPUT", "/kaggle/input"))

#: The committed 4.1 arm and every other reference artifact.
REF = REPO / "docs" / "reference"

#: The package under test, which is also the compute path D2b2 pins.
SRC = REPO / "backend" / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

__all__ = ["INPUT", "OUT", "REF", "REPO", "SRC"]
