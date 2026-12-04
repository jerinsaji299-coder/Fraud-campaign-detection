"""Fc - INPUT CHECK.

Two rows are attached: the IBM dataset and D2's output. Session A's 96
boosters are NOT needed - the centralized arm uses none of them, and
`compare-conditions` reads CSVs. The 4.1 arm is copied out of the CLONE, not
from an attached input, and its digests are asserted against the two recorded
on 2026-12-04, so the comparison this session extends is against exactly the
4.1 numbers the README publishes.

It also decides, and reports, which booster path this session is on. The
proposal established that Phase 3's centralized booster was written inside
the stage 3.3 session and never kept, so the expected path is a REFIT. If one
turns up anyway, it is loaded and the provenance says so - that is reported,
not asserted, because either path is sound as long as every row states which.
"""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys

import pandas as pd

from paths import INPUT, OUT, REF

# --- D2's twelve-cell report, which compare-conditions reads ------------
NEEDED = {
    "phase4_fedavg_summary.csv": 8064,
    "phase4_fedavg_union.csv": 1008,
}
found = sorted(subprocess.run(
    ["find", str(INPUT), "-maxdepth", "6", "-type", "f",
     "-name", "phase4_fedavg_summary.csv"],
    capture_output=True, text=True, check=True).stdout.split())
print("D2 report trees found:", found)
if not found:
    raise SystemExit(
        "no phase4_fedavg_summary.csv under /kaggle/input - attach session "
        "D2's output (4-2-d2-fedavg-t050-t025). Without 4.2's twelve-cell "
        "report, compare-conditions would compare centralized against 4.1 "
        "alone and the report would be missing half the contrasts it claims."
    )
source = max((p for p in found), key=len)
tree = source.rsplit("/", 1)[0]
for name, rows in NEEDED.items():
    src = f"{tree}/{name}"
    shutil.copy2(src, OUT / name)
    frame = pd.read_csv(OUT / name)
    cells = sorted({(float(t), int(s)) for t, s in
                    zip(frame.visibility_target, frame.seed)})
    print(f"  {name}: {len(frame)} rows, {len(cells)} cells")
    if len(frame) != rows:
        raise SystemExit(
            f"{name} has {len(frame)} rows, not {rows}. This is not the "
            "twelve-cell report; a six-cell one would make every centralized "
            "- fedavg contrast cover half the grid."
        )
    if len(cells) != 12:
        raise SystemExit(f"{name} covers {len(cells)} cells, not twelve: {cells}")

# --- the 4.1 arm, from the clone, pinned by digest ----------------------
ARM = {
    "phase4_isolated_summary.csv":
        "30f64f7b9228e694ea30eaaf0628e74b9f51bbc0032e9aa7087a0138207949cf",
    "phase4_isolated_union.csv":
        "140e7c6b4bab37d787f32562b2c3ec74116c3486d70903ea0e8d4dc8698427d9",
}
for name, digest in ARM.items():
    src = REF / name
    if not src.exists():
        raise SystemExit(f"{src} missing from the clone")
    got = hashlib.sha256(src.read_bytes()).hexdigest()
    if got != digest:
        raise SystemExit(
            f"{name} in this clone hashes to {got}, not the {digest} recorded "
            "on 2026-12-04. The published 4.1 arm has changed since the 4.2 "
            "comparison ran, so a centralized contrast built on it would not "
            "be against the same baseline. Do NOT proceed."
        )
    shutil.copy2(src, OUT / name)
    print(f"  4.1 arm: {name} matches its recorded digest, copied from the clone")

# --- which booster path, reported rather than assumed -------------------
boosters = sorted(subprocess.run(
    ["find", str(INPUT), "-maxdepth", "7", "-type", "d",
     "-name", "xgboost_centralized_L48_s0"],
    capture_output=True, text=True, check=True).stdout.split())
if boosters:
    print(f"\nPhase 3's centralized booster IS attached: {boosters}")
    print("  -> staging it; this session will LOAD it and every row will say "
          "'loaded, not retrained'.")
    dest = OUT / "models" / "xgboost_centralized_L48_s0"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        shutil.copytree(boosters[0], dest)
else:
    print("\nPhase 3's centralized booster is NOT attached, which is the "
          "expected path:")
    print("  it was written inside the stage 3.3 session and never kept - see "
          "README stage 4.4 section 5 for the seven records that establish "
          "it. This session REFITS it from the same configuration and model "
          "seed 0, and every row, the report's first paragraph and the "
          "reproduction gate all say so.")

sys.stdout.flush()
