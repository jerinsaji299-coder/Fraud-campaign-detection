"""FastAPI app serving the exported artifacts.

Never loads the raw dataset — everything comes from backend/artifacts/, read
once at startup and cached. See README "API reference".

**One router computes rather than serves:** `/demo/*`, the live panel, scores a
cached demo window with the stage 4.1 boosters and extracts clusters on every
request. It still never opens the dataset — it reads the small bundle
`scripts/make_demo_bundle.py` wrote — and every quantity it returns comes from
`fraudcamp`'s own functions, so it cannot show a number the research code
would not agree with. It 404s with an explanation when the bundle is absent.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routers import campaigns, demo, meta, results, visibility
from app.services.artifacts import (
    ArtifactStore,
    default_artifacts_dir,
    default_reference_dir,
)
from app.services.demo import load_bundle
from app.services.phase4 import load_results_payload

FRONTEND_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]

DESCRIPTION = """
Read-only API over the precomputed research artifacts for *Early Discovery
of Emerging Fraud Campaigns from Fragmented Cross-Institution Evidence*.

The research pipeline is the single source of truth: every number here was
computed by `fraudcamp` and exported to disk. This server does no analysis
of its own and never reads the raw transaction dataset.
"""


def create_app(
    artifacts_dir: str | Path | None = None,
    reference_dir: str | Path | None = None,
) -> FastAPI:
    app = FastAPI(
        title="Fraud Campaign Discovery API",
        description=DESCRIPTION,
        version="0.1.0",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=FRONTEND_ORIGINS,
        allow_credentials=False,
        allow_methods=["GET"],
        allow_headers=["*"],
    )
    root = Path(artifacts_dir or default_artifacts_dir())
    app.state.store = ArtifactStore(root).load()
    # The live demo bundle is optional: without it `/demo/*` 404s with an
    # explanation and the panel shows an empty state, which is what the
    # frontend rule requires instead of placeholder numbers.
    app.state.demo = load_bundle(root / "demo_panel")
    # The FULL-SCALE comparison. From 2026-11-16 to 2026-12-10 this pointed
    # at `artifacts/phase4/phase4_compare.csv`, a path the finished sweep was
    # expected to write, and the aggregate card showed a deliberate empty
    # state because nothing was there.
    #
    # The sweep finished and its comparison was committed on 2026-12-06, so
    # the reason for that empty state has EXPIRED. This is not the 2026-11-16
    # refusal being relaxed - that rule was "sample runs are not results",
    # and it still holds exactly as written: `aggregate_table` still refuses
    # any `*_dev` path, and `phase4_dev/` is still never served. The rule
    # simply no longer applies, because what is served now is the full
    # ledger's comparison, 7,728 rows over twelve cells.
    #
    # It is read from `docs/reference/`, not from `artifacts/`, because that
    # is where the committed evidence lives; `artifacts/` is gitignored and a
    # fresh clone has none of it.
    #
    # `reference_dir` is injectable so the EMPTY STATE stays testable through
    # the app and not only through the service function. An expired empty
    # state that can no longer be exercised end to end is an empty state
    # nothing is stopping from breaking.
    reference = Path(reference_dir or default_reference_dir())
    app.state.reference_dir = reference
    app.state.demo_compare_csv = reference / "phase4_compare.csv"

    # Stage 4's results, pooled once by `scripts/results_page.py` into one
    # committed payload. The API does not pool and the frontend does not
    # compute: both read this. Absent, `/results/phase4` reports its own
    # absence and the page shows a labelled empty state.
    app.state.results_payload = load_results_payload(reference)

    app.include_router(meta.router, prefix="/api")
    app.include_router(campaigns.router, prefix="/api")
    app.include_router(visibility.router, prefix="/api")
    app.include_router(results.router, prefix="/api")
    app.include_router(demo.router, prefix="/api")
    return app


app = create_app()
