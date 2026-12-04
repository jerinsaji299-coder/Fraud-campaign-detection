"""Where session F's files live, for every cell in this directory.

A deliberate copy of `scripts/kaggle/d2/paths.py` rather than an import of
it. D2's files are the record of a run that happened on 2026-12-04, and
editing them to share a module would mean the committed file is no longer
exactly what executed. Four constants are cheaper to repeat than that.

    PHASE4_REPO   the clone            (default /kaggle/temp/repo)
    PHASE4_OUT    the session's output (default /kaggle/working)
    PHASE4_INPUT  attached datasets    (default /kaggle/input)

Importing this module also puts the clone's `backend/src` on `sys.path`.
"""
from __future__ import annotations

import os
import pathlib
import sys

REPO = pathlib.Path(os.environ.get("PHASE4_REPO", "/kaggle/temp/repo"))
OUT = pathlib.Path(os.environ.get("PHASE4_OUT", "/kaggle/working"))
INPUT = pathlib.Path(os.environ.get("PHASE4_INPUT", "/kaggle/input"))

#: The committed 4.1 arm, D2's twelve-cell report once it is filed, and the
#: Phase 3 record the environment gate reads.
REF = REPO / "docs" / "reference"

#: The package under test, which is also the compute path `b2` pins.
SRC = REPO / "backend" / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

__all__ = ["INPUT", "OUT", "REF", "REPO", "SRC"]
