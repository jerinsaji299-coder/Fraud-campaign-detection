"""The Phase 4 results payload, loaded once at startup.

This service does **no arithmetic**. Every figure it serves was pooled by
`scripts/results_page.py` from the committed files under `docs/reference/`
and written to one payload, so there is exactly one place where a Phase 4
figure is computed and the cross-check re-derives all of them from the
underlying CSVs.

Why that matters here and not only in the script: an API that pools would
be a second implementation of the pooling rules - the isolated arm's own
pooled statistic, the twelve-cell pairing, the centralized arm's
by-construction zero spread - and two implementations of a research rule
are two chances to disagree about a published number.

Absent payload is a reported state, not an error. A fresh clone before the
script has run, or a checkout of a commit before Phase 4, gets a labelled
empty state on the page rather than a broken one.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from fastapi import HTTPException, Request

logger = logging.getLogger(__name__)

PAYLOAD = "phase4_results_page.json"

NO_PAYLOAD = (
    "The Phase 4 results payload has not been built. Run "
    "`python scripts/results_page.py` from `backend/` to build it from the "
    "committed artifacts in docs/reference/; it runs no models and needs no "
    "dataset."
)

#: The sections the page needs. A payload missing one of these is a payload
#: built by an older version of the script, which must read as absent rather
#: than render a page with a silently empty section.
REQUIRED_SECTIONS = (
    "scope",
    "ladder",
    "fedavg_null",
    "thresholds",
    "headline",
    "headline_by_target",
    "control_group",
    "not_run",
    "lead_time",
)


def load_results_payload(reference_dir: str | Path) -> dict | None:
    """Read the committed payload, or None with a logged reason."""
    path = Path(reference_dir) / PAYLOAD
    if not path.exists():
        logger.info("no Phase 4 results payload at %s", path)
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Phase 4 results payload at %s is unreadable: %s",
                       path, exc)
        return None
    missing = [name for name in REQUIRED_SECTIONS if name not in payload]
    if missing:
        logger.warning(
            "Phase 4 results payload at %s is missing %s - treating it as "
            "absent, because a page with a silently empty section is worse "
            "than a page that says it has nothing", path, missing)
        return None
    payload["source"] = str(path)
    return payload


def get_results_payload(request: Request) -> dict:
    payload = getattr(request.app.state, "results_payload", None)
    if payload is None:
        raise HTTPException(status_code=404, detail=NO_PAYLOAD)
    return payload


__all__ = [
    "NO_PAYLOAD",
    "PAYLOAD",
    "REQUIRED_SECTIONS",
    "get_results_payload",
    "load_results_payload",
]
