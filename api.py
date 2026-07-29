"""
api.py — FastAPI web server for the Event Probability Engine

Wraps orchestrator.EventProbabilityFramework in an HTTP API so it can be
hosted behind a public link (Render, Railway, PythonAnywhere, Fly.io, etc.)
and queried from anywhere — curl, a frontend, another service, whatever.

Run locally:
    uvicorn api:app --reload

Then open http://127.0.0.1:8000/docs for interactive Swagger UI (auto-generated
from this file — every endpoint below is testable there with no extra code).
"""

import os
import shutil
import tempfile
from typing import List, Optional

from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from orchestrator import EventProbabilityFramework
from synthetic_data import generate_dataset

app = FastAPI(
    title="Event Probability Engine API",
    description="Estimate single / joint / conditional / union probabilities "
                "of timestamped events, with dependency discovery and "
                "confidence intervals.",
    version="1.0.0",
)

# Allow browser-based clients (e.g. a frontend on another domain) to call this API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# In-memory framework registry. Each uploaded/generated dataset gets a
# session_id; the fitted framework is kept in memory under that id so
# repeated queries don't re-run the (expensive) build step.
# For a single-user demo this is fine. For multi-user production use, swap
# this dict for a proper cache (Redis) or persist per-user on disk.
# ---------------------------------------------------------------------------
_SESSIONS: dict[str, EventProbabilityFramework] = {}
_DEFAULT_SESSION = "default"


def _get_framework(session_id: str) -> EventProbabilityFramework:
    if session_id not in _SESSIONS:
        raise HTTPException(
            status_code=404,
            detail=f"No built session '{session_id}'. Call /build or /demo first.",
        )
    return _SESSIONS[session_id]


# ---------------------------------------------------------------------------
# Setup endpoints
# ---------------------------------------------------------------------------

@app.get("/")
def root():
    return {
        "status": "ok",
        "message": "Event Probability Engine API is running.",
        "docs": "/docs",
        "quick_start": "POST /demo to build a session on synthetic data, "
                        "then GET /probability/{event_id}",
    }


@app.post("/demo")
def build_demo_session(session_id: str = _DEFAULT_SESSION):
    """Builds a session using the built-in synthetic dataset (100 events, 1 year).
    Good for testing the API without uploading your own data."""
    df, _meta = generate_dataset()
    tmp_path = os.path.join(tempfile.gettempdir(), f"{session_id}_synthetic.csv")
    df.to_csv(tmp_path, index=False)

    fw = EventProbabilityFramework(verbose=False)
    fw.load_csv(tmp_path).build()
    _SESSIONS[session_id] = fw

    return {
        "session_id": session_id,
        "n_events": len(fw.models),
        "n_dependencies_found": len(fw.dependency_edges),
        "summary": fw.ingestion_result.summary(),
    }


@app.post("/build")
async def build_from_csv(
    file: UploadFile = File(...),
    session_id: str = _DEFAULT_SESSION,
    id_col: Optional[str] = None,
    time_col: Optional[str] = None,
    dependency_window_days: int = 3,
    fdr_alpha: float = 0.05,
    min_occurrences_for_dependency: int = 5,
):
    """Upload a CSV (long format: event_id, timestamp columns) and build a
    session from it. This is the expensive step (fits all models, tests all
    pairs) — run it once, then query freely."""
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a .csv file")

    tmp_path = os.path.join(tempfile.gettempdir(), f"{session_id}_upload.csv")
    with open(tmp_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    fw = EventProbabilityFramework(verbose=False)
    try:
        fw.load_csv(tmp_path, id_col=id_col, time_col=time_col).build(
            dependency_window_days=dependency_window_days,
            fdr_alpha=fdr_alpha,
            min_occurrences_for_dependency=min_occurrences_for_dependency,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Build failed: {e}")

    _SESSIONS[session_id] = fw

    return {
        "session_id": session_id,
        "n_events": len(fw.models),
        "n_dependencies_found": len(fw.dependency_edges),
        "summary": fw.ingestion_result.summary(),
    }


@app.get("/events")
def list_events(session_id: str = _DEFAULT_SESSION):
    """Lists every event_id available in this session, so callers can discover
    what's queryable."""
    fw = _get_framework(session_id)
    return {"session_id": session_id, "event_ids": sorted(fw.models.keys())}


# ---------------------------------------------------------------------------
# Query endpoints
# ---------------------------------------------------------------------------

@app.get("/probability/{event_id}")
def probability(
    event_id: str,
    days: int = 30,
    with_confidence: bool = False,
    session_id: str = _DEFAULT_SESSION,
):
    """P(event occurs at least once within `days` days)."""
    fw = _get_framework(session_id)
    try:
        return fw.probability(event_id, days=days, with_confidence=with_confidence)
    except (KeyError, ValueError) as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/joint")
def joint_probability(
    event_a: str,
    event_b: str,
    days: int = 30,
    session_id: str = _DEFAULT_SESSION,
):
    """P(event_a AND event_b both occur within `days` days)."""
    fw = _get_framework(session_id)
    try:
        return fw.joint_probability(event_a, event_b, days=days)
    except (KeyError, ValueError) as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/conditional")
def conditional_probability(
    event_a: str,
    event_b: str,
    days: int = 30,
    session_id: str = _DEFAULT_SESSION,
):
    """P(event_a occurs within `days` days | event_b occurred)."""
    fw = _get_framework(session_id)
    try:
        return fw.conditional_probability(event_a, event_b, days=days)
    except (KeyError, ValueError) as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/union")
def union_probability(
    event_ids: List[str] = Query(...),
    days: int = 30,
    session_id: str = _DEFAULT_SESSION,
):
    """P(at least one of the given events occurs within `days` days).
    Pass event_ids multiple times, e.g.
    /union?event_ids=event_000&event_ids=event_005&days=14"""
    fw = _get_framework(session_id)
    try:
        return fw.union_probability(event_ids, days=days)
    except (KeyError, ValueError) as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/relationship")
def relationship(event_a: str, event_b: str, session_id: str = _DEFAULT_SESSION):
    """Returns 'dependent', 'mutually_exclusive', or 'independent'."""
    fw = _get_framework(session_id)
    return {"event_a": event_a, "event_b": event_b, "relationship": fw.relationship(event_a, event_b)}


@app.get("/report/{event_id}")
def event_report(event_id: str, session_id: str = _DEFAULT_SESSION):
    """Full diagnostic text report for a single event."""
    fw = _get_framework(session_id)
    try:
        return {"report": fw.event_report(event_id)}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/top-events")
def top_events(days: int = 30, top_n: int = 10, session_id: str = _DEFAULT_SESSION):
    """Ranks all events by P(occurs within `days`), descending."""
    fw = _get_framework(session_id)
    ranked = fw.top_events_by_probability(days=days, top_n=top_n)
    return {"days": days, "ranking": [{"event_id": e, "probability": p} for e, p in ranked]}


@app.get("/dependency-summary")
def dependency_summary(session_id: str = _DEFAULT_SESSION):
    """Human-readable summary of all detected dependency relationships."""
    fw = _get_framework(session_id)
    return {"summary": fw.dependency_summary()}


@app.delete("/session/{session_id}")
def delete_session(session_id: str):
    """Frees memory used by a built session."""
    if session_id in _SESSIONS:
        del _SESSIONS[session_id]
        return {"deleted": session_id}
    raise HTTPException(status_code=404, detail=f"No session '{session_id}'")
