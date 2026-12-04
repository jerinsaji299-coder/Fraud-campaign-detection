"""Fh - THE COMPARISON, re-run with the centralized arm present.

`compare-conditions` reads whatever arms are on disk: `Fc` staged 4.1's two
files and D2's twelve-cell fedavg report, and `Ff` wrote the centralized one.
So this run reproduces the 2026-12-04 `fedavg - isolated` contrasts byte for
byte and ADDS `centralized - isolated` and `centralized - fedavg` at unit
`union_vs_centralized`. 4.3's four contrasts stay listed as skipped.

Exit 4 means a pairing rule was violated, which is a stop condition and not a
bad number.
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
        "violated - read the STOPPING line above and find the arm that does "
        "not pair. Do NOT relax the rule."
    )
