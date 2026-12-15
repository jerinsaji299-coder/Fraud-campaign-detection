#!/usr/bin/env python
"""Build every figure in paper_screenshots/ that is not a capture of the
running web app. Run from the repository root:

    python paper_screenshots/capture/build_figures.py

Panels hold one of two things and nothing else: source read verbatim out of
this repository (by line range, so it cannot drift), or the stdout of a
sibling script in this folder, captured by running it.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from render import ROOT, esc, page, render  # noqa: E402

def _project_python() -> str:
    """The interpreter that has the project's dependencies. The sibling
    scripts import pandas and fraudcamp; this file itself only needs Pillow,
    for trimming, so the two may be different interpreters."""
    import os
    env = os.environ.get("FRAUDCAMP_PYTHON")
    if env:
        return env
    for rel in ("backend/.venv/Scripts/python.exe", "backend/.venv/bin/python"):
        cand = ROOT / rel
        if cand.exists():
            return str(cand)
    return sys.executable


PY_EXE = _project_python()


def lines_of(rel: str, first: int, last: int) -> str:
    """Verbatim lines [first, last] (1-indexed) of a repository file."""
    text = (ROOT / rel).read_text(encoding="utf-8").splitlines()
    return "\n".join(text[first - 1:last])


def dedent(block: str, n: int) -> str:
    return "\n".join(line[n:] if line[:n].isspace() else line
                     for line in block.splitlines())


def run(script: str) -> str:
    out = subprocess.run([PY_EXE, "-I", str(HERE / script)],
                         capture_output=True, text=True, check=True,
                         cwd=ROOT)
    return out.stdout.replace("\r\n", "\n").rstrip("\n")


def colour(code: str) -> str:
    """Minimal highlighting. The tags carry no attributes, so a later rule
    cannot match a word inside markup an earlier rule already inserted."""
    out = esc(code)
    out = re.sub(r"(&quot;.*?&quot;)", r"<em>\1</em>", out)
    out = re.sub(r"(#[^<\n]*)", r"<i>\1</i>", out)
    out = re.sub(r"\b(def|return|import|from|for|in|if|not|and|or)\b",
                 r"<b>\1</b>", out)
    return out


def panel(caption: str, body: str, term: bool = False) -> str:
    cls = "term" if term else ""
    return (f"<div class='panel'><div class='cap'>{caption}</div>"
            f"<pre class='{cls}'>{body}</pre></div>")


def src_cap(rel: str, first: int, last: int, note: str = "") -> str:
    extra = f" <span class='note'>{esc(note)}</span>" if note else ""
    return f"<span class='path'>{rel}</span>  lines {first}&ndash;{last}{extra}"


# ---------------------------------------------------------------- figure 4
def fig4() -> Path:
    load = dedent(lines_of("backend/src/fraudcamp/load_data.py", 33, 41), 4)
    slice_ = dedent(lines_of("backend/src/fraudcamp/windows.py", 181, 189), 4)
    feat = dedent(lines_of("backend/src/fraudcamp/features.py", 216, 239), 4)

    left = (
        panel(src_cap("fraudcamp/features.py", 216, 239,
                      "- the edge feature block"), colour(feat))
        + panel(src_cap("fraudcamp/windows.py", 181, 189,
                        "- the causal window"), colour(slice_))
    )
    right = (
        panel(src_cap("fraudcamp/load_data.py", 33, 41,
                      "- load the ledger"), colour(load))
        + panel("<span class=&#x27;path&#x27;>capture/fig4_pipeline_run.py"
                "</span>  <span class=&#x27;note&#x27;>- executed on the 1% "
                "sample</span>",
                esc(run("fig4_pipeline_run.py")), term=True)
    )
    foot = ("<div class='foot'>66 model inputs per edge: the 54 edge features "
            "above (7 named, 7 day-of-week, and the currency and payment-format "
            "one-hots fitted on training windows only), plus 6 window features "
            "for each of the two accounts.</div>")
    body = f"<div class='cols'><div>{left}</div><div>{right}</div></div>{foot}"
    return render(page(body, 2200, 1400, mono=22, lh=1.40),
                  "fig4_pipeline.png", 2200, 1400, scale=3)


# ---------------------------------------------------------------- figure 5
def fig5() -> Path:
    body = panel(
        "<span class='path'>capture/fig5_training_eval.py</span>  "
        "<span class='note'>- reads the committed Kaggle run records; "
        "trains nothing</span>",
        esc(run("fig5_training_eval.py")), term=True)
    return render(page(body, 1420, 1400, mono=28, lh=1.40),
                  "fig5_training_eval.png", 1420, 1400, scale=3)


# ---------------------------------------------------------------- figure 8
def fig8() -> Path:
    body = panel(
        "<span class='path'>capture/fig8_tree.py</span>  "
        "<span class='note'>- the tracked repository, from git ls-files"
        "</span>",
        esc(run("fig8_tree.py")), term=True)
    return render(page(body, 1500, 1400, mono=27, lh=1.40),
                  "fig8_project_structure.png", 1500, 1400, scale=3)


if __name__ == "__main__":
    for fn in (fig4, fig5, fig8):
        print("wrote", fn())
