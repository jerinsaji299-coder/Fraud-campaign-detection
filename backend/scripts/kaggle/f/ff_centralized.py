"""Ff - the train and the detection run.

`evaluate-centralized --retrain`: it loads Phase 3's booster if one is there
and refits it if not, and either way the report records which. `--retrain` is
passed because Fc established the booster is not attached; without the flag
the command refuses rather than guessing, which is the right default and the
reason the flag is explicit here.

**This command returns 0 only.** Unlike `evaluate-isolated` and
`evaluate-fedavg` it has no exit-3 path for a tau at a grid edge, so a
centralized f1 tau sitting at 0.05 or 0.9999999 would NOT show up in the exit
code. `Fg` checks it directly.

Measured cost, from Phase 3's own timing table on the full data: build
pipeline 35.7 s, build the L = 48 matrix 114.0 s, fit 234.5 s - a 6.4-minute
train leg - then one detection pass bracketed at 5-46 min. The bracket is a
WORKLOAD ratio, and the 2026-12-04 record is that workload ratios do not
transfer while clock ratios do, so the line this cell prints is the number to
act on rather than the bracket.
"""
from __future__ import annotations

import subprocess
import sys
import time

from paths import REPO

#: 0 is the only code this command returns. Anything else is a stop.
EXPECTED = (0,)

started = time.perf_counter()
code = subprocess.run(
    [sys.executable, "scripts/kaggle/kaggle_runner.py", "evaluate-centralized",
     "--config", "configs/kaggle.yaml", "--retrain"],
    cwd=str(REPO / "backend"),
).returncode
elapsed = time.perf_counter() - started
print(f"evaluate-centralized exit code: {code}")
print(f"CALIBRATION: the whole cell took {elapsed:.1f} s = {elapsed / 60:.1f} "
      f"min. Act on this, not on the 5-46 min bracket, which is a workload "
      f"ratio of the kind that has failed three times.")

if code not in EXPECTED:
    raise SystemExit(
        f"evaluate-centralized exited {code}, and only {EXPECTED} is "
        "pre-registered. 2 means bad or missing inputs, which Fc should have "
        "caught; a traceback above means the refit or the detection run "
        "failed. Do NOT run the comparison on this output."
    )
print("exit 0 as pre-registered; the centralized arm is written")
