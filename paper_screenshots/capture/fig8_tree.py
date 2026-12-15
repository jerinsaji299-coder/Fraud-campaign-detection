#!/usr/bin/env python
"""Print the repository tree, built from `git ls-files`.

Figure 8 of the paper shows this script's output. The shape of the tree --
which directories are opened and which are summarised -- is a layout choice
made here; every file name and every count is read from what git actually
tracks, and a directory that is not opened still carries its true file count,
so the figure never implies the tree ends where it is cut.

    python paper_screenshots/capture/fig8_tree.py
"""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WIDTH = 72
COL = 30  # column the annotations start in


def tracked() -> list[str]:
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, check=True,
                         capture_output=True, text=True)
    return out.stdout.splitlines()


PATHS = tracked()


def own_files(d: str, drop_init: bool = True) -> list[str]:
    names = sorted(p[len(d) + 1:] for p in PATHS
                   if p.startswith(d + "/") and "/" not in p[len(d) + 1:])
    return [n for n in names if not (drop_init and n == "__init__.py")]


def n_under(d: str) -> int:
    return sum(1 for p in PATHS if p.startswith(d + "/"))


def row(label: str, note: str = "") -> None:
    print(f"{label:<{COL}}{note}".rstrip())


def spill(names: list[str], gutter: str) -> None:
    """Wrap a directory's file names under it, inside the width budget."""
    line = ""
    for n in names:
        if len(gutter) + len(line) + len(n) + 2 > WIDTH and line:
            print(gutter + line.rstrip())
            line = ""
        line += n + "  "
    if line.strip():
        print(gutter + line.rstrip())


def main() -> None:
    print("$ python capture/fig8_tree.py   # names and counts from git")
    print()
    print(f"fraud-campaign-detection/     {len(PATHS)} tracked files")
    print("|")

    print("|-- backend/")
    row("|   |-- src/fraudcamp/", "the research code")
    spill(own_files("backend/src/fraudcamp"), "|   |   |   ")
    for sub, mark in (("models", "|"), ("evaluation", "|"),
                      ("federation", "`")):
        d = f"backend/src/fraudcamp/{sub}"
        names = own_files(d)
        row(f"|   |   {mark}-- {sub}/")
        spill(names, "|   |   " + ("|" if mark == "|" else " ") + "     ")
    row("|   |-- app/", f"{n_under('backend/app'):>3} files   "
        "FastAPI service")
    row("|   |-- scripts/", f"{n_under('backend/scripts'):>3} files   "
        "experiments and verification")
    row("|   `-- tests/", f"{n_under('backend/tests'):>3} files   "
        "pytest suite")

    print("|-- docs/")
    row("|   |-- reference/", f"{n_under('docs/reference'):>3} files   "
        "committed Kaggle run records")
    row("|   `-- PROJECT_OVERVIEW.md")
    row("|-- frontend/src/", f"{n_under('frontend/src'):>3} files   "
        "React + TypeScript dashboard")

    top = sorted(p for p in PATHS if "/" not in p and not p.startswith("."))
    for i, name in enumerate(top):
        print(f"{'`--' if i == len(top) - 1 else '|--'} {name}")


if __name__ == "__main__":
    main()
