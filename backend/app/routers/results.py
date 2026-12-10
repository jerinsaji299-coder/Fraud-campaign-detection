"""/results/* — Phase 4's figures, and the Phase 5 endpoints that never came.

`/results/phase4` serves the committed Phase 4 payload: the figures the
dashboard's Results page renders. It is the live endpoint.

`/results/summary` and `/results/detections` were written for a Phase 5 that
was folded into Phase 4 as executed. They still 404, and their message says
so rather than promising a phase that no longer exists.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query

from app.services.artifacts import ArtifactStore, get_store, to_records
from app.services.phase4 import get_results_payload

router = APIRouter()

NOT_YET = (
    "Per-run result tables are not available. They were specified for a "
    "Phase 5 that was folded into Phase 4 as executed, so nothing writes "
    "artifacts/results/. The Phase 4 figures are at /api/results/phase4."
)


@router.get("/results/phase4", tags=["results"])
def results_phase4(payload: dict = Depends(get_results_payload)) -> dict:
    """Stage 4's figures, pooled once and committed.

    Every number here came from `docs/reference/`, was pooled by
    `scripts/results_page.py`, and is re-derived from the underlying CSVs by
    `verify_phase4_crosscheck.py` section `results_page`. This endpoint
    computes nothing.
    """
    return payload


@router.get("/results/summary", tags=["results"])
def results_summary(store: ArtifactStore = Depends(get_store)) -> dict:
    if store.results_runs is None:
        raise HTTPException(status_code=404, detail=NOT_YET)
    return {"items": to_records(store.results_runs), "total": len(store.results_runs)}


@router.get("/results/detections", tags=["results"])
def results_detections(
    campaign_id: int | None = Query(None), store: ArtifactStore = Depends(get_store)
) -> dict:
    if store.results_detections is None:
        raise HTTPException(status_code=404, detail=NOT_YET)
    df = store.results_detections
    if campaign_id is not None:
        df = df[df["campaign_id"] == campaign_id]
    return {"items": to_records(df), "total": len(df)}
