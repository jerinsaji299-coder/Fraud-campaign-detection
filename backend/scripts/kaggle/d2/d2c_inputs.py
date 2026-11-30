"""D2c - INPUT CHECK. A's 96 boosters, the 48 this session scores, AND D1's
six staged cells - which are required, because D2 assembles the
report over all twelve and without them it would publish six.

Was a pasted notebook cell until 2026-11-30. The notebook now runs it
with one ``subprocess.run([...], check=True)`` line, so a failure stops
the session instead of printing a traceback and carrying on; see
``run_on_kaggle.md`` section 5p. The body below is the cell's own,
unchanged apart from the paths.
"""

import pathlib, shutil, subprocess
from paths import INPUT, OUT, REF

found = sorted(subprocess.run(
    ["find", str(INPUT), "-maxdepth", "6", "-type", "d",
     "-path", "*/models/isolated"],
    capture_output=True, text=True, check=True).stdout.split())
print("isolated model trees found:", found)
assert found, "no models/isolated under /kaggle/input - attach session A's output"

dest = OUT / "models" / "isolated"
dest.mkdir(parents=True, exist_ok=True)
for tree in found:
    for cell in sorted(pathlib.Path(tree).iterdir()):
        if not (dest / cell.name).exists():
            shutil.copytree(cell, dest / cell.name)
cells = sorted(d for d in dest.iterdir() if d.is_dir())
REQUIRED = ("xgb_model.json", "feature_spec.json", "model_meta.json")
broken = [
    c.name for c in cells
    if not (c / "untrained.json").exists()
    and any(not (c / n).exists() or (c / n).stat().st_size == 0 for n in REQUIRED)
]
print(f"{len(cells)} institution-cells, {len(broken)} broken")
assert len(cells) == 96, f"expected 96, found {len(cells)}"
assert not broken, f"{len(broken)} booster(s) incomplete - re-run session A"

# the 48 this session scores: 2 targets x 3 seeds x 8 institutions. Every one
# must be trained, because the average is over all eight and
# `participating()` silently drops an untrained institution.
from fraudcamp.models import xgb_baseline
from fraudcamp.federation import isolated
loaded = 0
for target in (0.5, 0.25):
    for seed in (0, 1, 2):
        for i in range(8):
            name = isolated.cell_name(target, seed, i)
            directory = dest / name
            assert not (directory / "untrained.json").exists(), (
                f"{name} is UNTRAINED - the fedavg mean would be over fewer "
                "than eight boosters in that cell, a different condition")
            model = xgb_baseline.TrainedBaseline.load(directory)
            assert model.lookback_h == 48, (name, model.lookback_h)
            assert len(model.feature_names) == 66, (name, len(model.feature_names))
            loaded += 1
print(f"loaded all {loaded} boosters for targets 0.50 and 0.25, L = 48, "
      "66 features")

# D1's six cells, staged so `evaluate-fedavg` reloads rather than re-runs them
staged_dir = OUT / "evaluate_fedavg_cells"
staged_dir.mkdir(parents=True, exist_ok=True)
incoming = sorted(subprocess.run(
    ["find", str(INPUT), "-maxdepth", "6", "-type", "d",
     "-name", "evaluate_fedavg_cells"],
    capture_output=True, text=True, check=True).stdout.split())
print("D1 cell trees found:", incoming)
assert incoming, (
    "no evaluate_fedavg_cells under /kaggle/input - attach session D1's "
    "output. Without it this session would assemble a report over six cells "
    "and call it twelve.")
for tree in incoming:
    for f in sorted(pathlib.Path(tree).glob("*.csv")):
        if not (staged_dir / f.name).exists():
            shutil.copy2(f, staged_dir / f.name)

SUFFIXES = ("institutions", "ceilings", "taus", "summary", "pooled", "union",
            "outcomes")
expected = [f"fedavg_{isolated.cell_name(t, s)}" for t in (1.0, 0.75)
            for s in (0, 1, 2)]
missing = [f"{stem}_{suffix}.csv" for stem in expected for suffix in SUFFIXES
           if not (staged_dir / f"{stem}_{suffix}.csv").exists()]
print(f"D1 cells staged: {len(expected)} expected, {len(missing)} file(s) missing")
assert not missing, f"D1's output is incomplete: {missing[:8]}"

staged = sorted(p.name.replace("_summary.csv", "")
                for p in staged_dir.glob("*_summary.csv"))
print("staged cells:", staged)
assert staged == sorted(expected), (
    "the staged set is not exactly D1's six cells. Extra cells would be "
    "reloaded instead of evaluated, and this session must evaluate its own "
    "six for real", staged)

# 4.1's arm, from the COMMITTED twelve-cell report - not from a re-run
for suffix in ("summary", "union"):
    src = REF / f"phase4_isolated_{suffix}.csv"
    assert src.exists(), f"{src} missing from the clone"
    shutil.copy2(src, OUT / f"phase4_isolated_{suffix}.csv")
    print(f"isolated arm: copied committed phase4_isolated_{suffix}.csv")
