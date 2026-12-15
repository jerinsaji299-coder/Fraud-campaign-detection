#!/usr/bin/env python
"""Render a figure panel to PNG with headless Chrome.

The figures are built from HTML rather than captured from a desktop so that
no part of the author's machine -- window titles, other tabs, notifications,
home-directory paths -- can leak into a published image. Everything inside a
panel is either source read verbatim from this repository or the stdout of a
script in this folder; nothing is typeset to look like output it is not.

Pillow is needed only to trim the rendered page down to its content. Without
it the figures are still written, with whatever empty page is left over.
"""

from __future__ import annotations

import html
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper_screenshots"

CHROME_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
]

CSS = """
*{box-sizing:border-box;margin:0;padding:0}
html,body{background:#ffffff;color:#121212;
  font-family:'Segoe UI','Helvetica Neue',Arial,sans-serif;
  -webkit-font-smoothing:antialiased}
body{padding:22px 24px;width:%(w)spx;height:%(h)spx;overflow:hidden}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:20px;align-items:start}
.panel{border:3px solid #c8ccd2;border-radius:10px;overflow:hidden;
  margin-bottom:22px}
.panel:last-child{margin-bottom:0}
.cap{background:#eef1f5;border-bottom:3px solid #c8ccd2;
  padding:10px 18px;font-size:%(cap)spx;font-weight:600;color:#2b3240;
  letter-spacing:.2px}
.cap .path{font-family:Consolas,'DejaVu Sans Mono',monospace;font-weight:600}
.cap .note{font-weight:400;color:#5d6678}
pre{font-family:Consolas,'DejaVu Sans Mono',monospace;font-size:%(mono)spx;
  line-height:%(lh)s;padding:14px 18px;white-space:pre;color:#17202c;
  tab-size:4}
pre.term{background:#fbfbfc}
pre b{color:#9b1d7a;font-weight:600}
pre em{color:#0a6b3d;font-style:normal}
pre i{color:#6a737d;font-style:italic}
.foot{font-size:%(cap)spx;color:#5d6678;padding:4px 6px 0}
.title{font-size:%(title)spx;font-weight:700;margin:0 0 16px 2px;
  color:#121212}
.sub{font-size:%(cap)spx;color:#5d6678;margin:-10px 0 18px 2px}
"""


def chrome() -> str:
    for c in CHROME_CANDIDATES:
        if os.path.exists(c):
            return c
    raise SystemExit("No Chrome or Edge found for headless rendering.")


def page(body: str, w: int, h: int, mono: int, lh: float = 1.36,
         cap: int | None = None, title: int | None = None) -> str:
    css = CSS % {"w": w, "h": h, "mono": mono, "lh": lh,
                 "cap": cap or int(mono * 0.95),
                 "title": title or int(mono * 1.5)}
    return f"<!doctype html><html><head><meta charset='utf-8'>" \
           f"<style>{css}</style></head><body>{body}</body></html>"


def esc(text: str) -> str:
    return html.escape(text)


def render(doc: str, name: str, w: int, h: int, scale: int = 2) -> Path:
    OUT.mkdir(exist_ok=True)
    target = OUT / name
    tmp = Path(tempfile.mkdtemp(prefix="figrender_"))
    try:
        src = tmp / "page.html"
        src.write_text(doc, encoding="utf-8")
        subprocess.run(
            [chrome(), "--headless=new", "--disable-gpu", "--no-first-run",
             "--no-default-browser-check", "--hide-scrollbars",
             f"--force-device-scale-factor={scale}",
             f"--window-size={w},{h}",
             f"--user-data-dir={tmp / 'profile'}",
             "--virtual-time-budget=4000",
             f"--screenshot={target}", src.as_uri()],
            check=True, capture_output=True,
        )
        trim(target, margin=14 * scale)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return target


def trim(path: Path, margin: int) -> None:
    """Crop the white page down to its content, so the panel height does not
    have to be guessed exactly and no figure carries a band of empty page."""
    try:
        from PIL import Image, ImageChops
    except ImportError:
        return
    im = Image.open(path).convert("RGB")
    bg = Image.new("RGB", im.size, (255, 255, 255))
    box = ImageChops.difference(im, bg).getbbox()
    if box:
        left, top, right, bottom = box
        im = im.crop((max(0, left - margin), max(0, top - margin),
                      min(im.width, right + margin),
                      min(im.height, bottom + margin)))
        im.save(path)
    im.close()
