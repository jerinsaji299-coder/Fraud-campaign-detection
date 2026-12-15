#!/usr/bin/env python
"""Capture the running demo app into paper_screenshots/.

Start both servers first:

    cd backend  && python -m uvicorn app.main:app --port 8000
    cd frontend && npm run dev          # http://localhost:5173

then, from the repository root:

    python paper_screenshots/capture/capture_app.py

Chrome is driven headless with its own throwaway profile and the light colour
scheme forced, so the image contains the application and nothing else: no
window chrome, no other tabs, no notifications, and no path from the machine
it ran on. The app itself never renders a filesystem path (`artifacts_dir` is
carried in the API type but shown nowhere), so there is nothing to redact.

Cropping needs Pillow. If it is not importable the full frames are still
written, uncropped, and the script says so.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper_screenshots"
BASE = os.environ.get("FRAUDCAMP_FRONTEND", "http://localhost:5173")

CHROME_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    "/usr/bin/google-chrome",
    "/usr/bin/chromium",
]

# name -> (route, css width, css height, device scale, crop box in device px)
SHOTS = {
    "fig6_demo.png": ("/campaigns/4", 1500, 1250, 3, (840, 328, 4440, 2912)),
    "fig7_federated.png": ("/results", 1500, 3000, 2, (592, 1070, 2920, 2470)),
    "fig9_live_panel.png": ("/live", 1400, 2000, 2, (560, 1380, 2760, 2760)),
}


def chrome() -> str:
    for c in CHROME_CANDIDATES:
        if os.path.exists(c):
            return c
    raise SystemExit("No Chrome or Edge found.")


def shoot(route: str, w: int, h: int, scale: int, target: Path) -> None:
    tmp = Path(tempfile.mkdtemp(prefix="appshot_"))
    try:
        subprocess.run(
            [chrome(), "--headless=new", "--disable-gpu", "--no-first-run",
             "--no-default-browser-check", "--hide-scrollbars",
             f"--force-device-scale-factor={scale}",
             f"--window-size={w},{h}",
             f"--user-data-dir={tmp / 'profile'}",
             # The app falls back to prefers-color-scheme, and this profile is
             # new every time, so forcing light here is what picks the theme.
             "--blink-settings=preferredColorScheme=1",
             "--virtual-time-budget=30000",
             f"--screenshot={target}", BASE + route],
            check=True, capture_output=True,
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    try:
        from PIL import Image
    except ImportError:
        Image = None
        print("Pillow not available - writing uncropped frames.")

    for name, (route, w, h, scale, box) in SHOTS.items():
        target = OUT / name
        shoot(route, w, h, scale, target)
        if box and Image is not None:
            im = Image.open(target)
            im.crop(box).save(target)
            im.close()
        size = Image.open(target).size if Image else "?"
        print(f"{name:<24} {route:<16} {size}")


if __name__ == "__main__":
    main()
