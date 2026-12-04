"""Fd2 - THE ENVIRONMENT GATE, before anything is fit.

`D1d2` / `D2d2` stopped on the featurisation fast path. **That stop does not
apply to F**: `vocabularies_agree` is a question about eight specs disagreeing
inside one cell, and the centralized arm is `K = 1` - one booster, one spec,
nothing to disagree with. So this cell is something else.

4.4 refits Phase 3's centralized booster, because Phase 3's was written inside
the stage 3.3 session and never kept. A refit should be bit-identical and
"should" is not "is", so the reproduction gate decides whether it reproduced
Phase 3's number. That gate is only worth anything if the explanations for a
deviation are settled **before** the fit rather than argued about after it.
This cell settles the one that can be settled and records the two that cannot:

* **xgboost's version IS recorded** on both sides - `train_baseline.csv`
  carries it for all 20 Phase 3 boosters - so it is compared here. A match
  excludes a library change as the cause and makes a deviation more
  informative; a mismatch makes a deviation **attributable**, and that is
  stated now rather than discovered later;
* **numpy and pandas are NOT recorded** by Phase 3, so they cannot be
  compared. Recorded here, so the next session is not in this position;
* **the thread count is not recorded either**, and XGBoost's
  `booster_params()` never sets `nthread`, so the fit used however many
  threads the session had. Recorded here for the same reason;
* **memory**: the pooled L = 48 training matrix peaked at **15,907 MB** when
  Phase 3 built it, which is the largest single step in this session - larger
  than anything 4.1 or 4.2 ran, because those build per-institution views
  rather than one pooled matrix. This cell STOPS if the headroom is not
  there, because a session that dies inside a 234-second fit leaves no
  artifact and no traceback.

Nothing here is a judgement about whether to proceed on a version mismatch -
that is the user's call, and the proposal already says a mismatch makes the
deviation attributable rather than fatal. Only the memory check stops.
"""
from __future__ import annotations

import json
import os
import platform
import sys

import numpy as np
import pandas as pd
import xgboost as xgb

from paths import OUT, REF

#: Measured by Phase 3 on the full data: `train_baseline.md`'s timing table.
MATRIX_PEAK_MB = 15907
#: The peak plus ~13%. Below this the fit is not attempted.
REQUIRED_MB = 18000

record: dict[str, object] = {
    "python": sys.version.split()[0],
    "platform": platform.platform(),
    "installed": {
        "xgboost": xgb.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
    },
}

# --- 1. the version comparison, the one explanation that CAN be excluded --
train = pd.read_csv(REF / "train_baseline.csv")
version_columns = [c for c in train.columns if "version" in c.lower()]
recorded = {c.replace("_version", ""): sorted({str(v) for v in train[c]})
            for c in version_columns}
record["phase3_recorded"] = recorded
record["phase3_version_columns"] = version_columns

print("=" * 78)
print("LIBRARY VERSIONS: Phase 3's record against this session")
print("=" * 78)
verdicts = {}
for library, values in recorded.items():
    if len(values) != 1:
        raise SystemExit(
            f"Phase 3 recorded {len(values)} different {library} versions "
            f"{values}; the comparator's provenance is then not one thing."
        )
    was, now = values[0], record["installed"].get(library)
    same = str(was) == str(now)
    verdicts[library] = same
    print(f"  {library:8s} Phase 3 {was:12s} this session {now:12s}  "
          f"{'MATCH' if same else '*** DIFFERS ***'}")
for library in ("numpy", "pandas"):
    if library not in recorded:
        print(f"  {library:8s} Phase 3 NOT RECORDED{'':3s} this session "
              f"{record['installed'][library]:12s}  cannot be compared")
record["version_verdicts"] = verdicts

if all(verdicts.values()):
    print("\n  -> the library explanation is EXCLUDED for every version Phase 3")
    print("     recorded. A reproduction deviation cannot be a version change,")
    print("     which makes it more informative, not less.")
else:
    differing = sorted(k for k, v in verdicts.items() if not v)
    print(f"\n  -> {differing} DIFFER from what Phase 3 was fit under.")
    print("     Stated BEFORE the fit, as the proposal requires: a reproduction")
    print("     deviation is now ATTRIBUTABLE to the version change and is not")
    print("     a finding about the arm. Kaggle runs the latest container")
    print("     image, so this is expected rather than alarming - but it must")
    print("     be in the log before the number exists, not argued about after.")
print("  numpy and pandas remain unattributable wherever Phase 3 did not")
print("  record them, exactly as the thread count does.")

# --- 2. the threads, recorded because nothing recorded them before -------
affinity = (len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity") else None)
record["cpu_count"] = os.cpu_count()
record["sched_affinity"] = affinity
record["omp_num_threads"] = os.environ.get("OMP_NUM_THREADS")
record["xgboost_nthread_set"] = False     # booster_params() never sets it
print()
print("=" * 78)
print("THREADS, recorded for the first time in this project")
print("=" * 78)
print(f"  os.cpu_count()          {record['cpu_count']}")
print(f"  usable (affinity)       {affinity}")
print(f"  OMP_NUM_THREADS         {record['omp_num_threads'] or '(unset)'}")
print("  XGBParams sets nthread? no - so the fit uses all available threads,")
print("    which is also what Phase 3's fit did, under a count nobody wrote")
print("    down. This is why a sub-two-campaign reproduction deviation is")
print("    reported rather than attributed.")

# --- 3. memory, the only thing here that stops the session ---------------
available_mb = None
try:
    with open("/proc/meminfo", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("MemAvailable:"):
                available_mb = int(line.split()[1]) / 1024
                break
except OSError:
    pass
record["mem_available_mb"] = available_mb
record["matrix_peak_mb"] = MATRIX_PEAK_MB
record["required_mb"] = REQUIRED_MB

print()
print("=" * 78)
print("MEMORY HEADROOM for the pooled L = 48 training matrix")
print("=" * 78)
print(f"  Phase 3 measured its true peak at {MATRIX_PEAK_MB:,} MB")
print("  the largest single step in this session, and larger than anything")
print("  4.1 or 4.2 ran - they build per-institution views, not one pooled")
print("  matrix over 9,111,385 rows")
if available_mb is None:
    print("  MemAvailable: UNREADABLE on this platform - not stopping, but the")
    print("  headroom is unverified and the fit may die without a traceback")
else:
    print(f"  MemAvailable now: {available_mb:,.0f} MB "
          f"(need {REQUIRED_MB:,} = peak + ~13%)")
    if available_mb < REQUIRED_MB:
        raise SystemExit(
            f"STOP - {available_mb:,.0f} MB available against a measured peak "
            f"of {MATRIX_PEAK_MB:,} MB.\\n"
            "The matrix build is 114 s and the fit 234 s; dying inside either "
            "leaves no artifact, no traceback and a spent session. Restart "
            "the session to reclaim memory, or run the train leg alone and "
            "attach its output. Do NOT proceed on the assumption that it will "
            "fit."
        )
    print(f"  -> {available_mb - MATRIX_PEAK_MB:,.0f} MB of headroom, OK")

(OUT / "f_environment.json").write_text(
    json.dumps(record, indent=2, default=str), encoding="utf-8")
print(f"\nrecorded to {OUT / 'f_environment.json'} - archive it with the")
print("report, because it is the only record of what this refit ran under")
