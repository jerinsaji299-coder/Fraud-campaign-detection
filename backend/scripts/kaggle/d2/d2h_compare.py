"""D2h - THE COMPARISON.

The first and only place a 4.2 - 4.1 difference is computed. Exit 4 means a
pairing rule was violated, which is a stop condition and not a bad number.

Was a pasted notebook cell until 2026-11-30; the assertion it carried is
kept, as a `SystemExit` so the message survives `-O` and the exit code is
the script's own rather than a traceback's.
"""
from __future__ import annotations

import subprocess
import sys

from paths import REPO

code = subprocess.run(
    [sys.executable, "scripts/kaggle/kaggle_runner.py", "compare-conditions",
     "--config", "configs/kaggle.yaml"],
    cwd=str(REPO / "backend"),
).returncode
print("compare-conditions exit code:", code)

if code != 0:
    raise SystemExit(
        "compare-conditions did not exit 0. Exit 4 means a pairing rule was "
        "violated - read the STOPPING line above and find the run that did "
        "not finish. Do NOT relax the rule."
    )
