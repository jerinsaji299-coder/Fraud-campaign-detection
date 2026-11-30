"""D2f - D2's six cells, then the report over all twelve.

A plain `evaluate-fedavg` with no --targets: the six staged D1 cells are
RELOADED and this session evaluates the six that are missing. Exit 3 is
expected, because the report carries D1's two exclusions.

Was a pasted notebook cell until 2026-11-30. It already used
`subprocess.run` rather than `!python`, because `!python` does not raise on a
nonzero exit - but it only *printed* the code. It now **stops** on anything
outside the pre-registered set, which is what the notebook's own
`check=True` then propagates. Exit 0 is accepted here rather than judged:
it would mean the two exclusions did not recur, which is `D2g`'s assertion
to make with the reason in hand, not this cell's.
"""
from __future__ import annotations

import subprocess
import sys

from paths import REPO

#: 3 is the tau-at-grid-edge code, pre-registered in run_on_kaggle.md 5p.
EXPECTED = (0, 3)

code = subprocess.run(
    [sys.executable, "scripts/kaggle/kaggle_runner.py", "evaluate-fedavg",
     "--config", "configs/kaggle.yaml"],
    cwd=str(REPO / "backend"),
).returncode
print("evaluate-fedavg exit code:", code)

if code not in EXPECTED:
    raise SystemExit(
        f"evaluate-fedavg exited {code}, and only {EXPECTED} are "
        "pre-registered for this session. 2 means bad or missing inputs, "
        "which D2c should have caught; 4 means a violated pairing rule, "
        "which is a stop condition and not a bad number. Read the log above "
        "and do NOT run the comparison on this report."
    )
print(f"exit {code} is pre-registered; the twelve-cell report is written")
