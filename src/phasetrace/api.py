"""HTTP API and static UI for PHASETRACE."""

from __future__ import annotations

import json
import logging
import secrets
import threading
import time
from collections import defaultdict, deque
from dataclasses import asdict

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import adapter as adapter_service
from .config import ROOT, SOFTWARE_VERSION, api_key, settings
from .dataset import check_sufficiency, dataset_counts
from .missions import (
    CapacityError,
    MissionConflict,
    MissionError,
    MissionService,
    NotFound,
    live_status,
)
from .storage import Store

logging.basicConfig(
    level=settings.log_level.upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

store = Store(settings.db_path)
missions = MissionService(store)
FRONTEND = ROOT / "frontend"

app = FastAPI(
    title="PHASETRACE AI Agent Reliability Platform",
    version=SOFTWARE_VERSION,
    description="Observe agent trajectories, assess recovery vs escalation, intervene, and verify.",
)
if FRONTEND.exists():
    app.mount("/static", StaticFiles(directory=FRONTEND), name="static")


# --------------------------------------------------------------------------- middleware
@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    if request.url.path in {"/docs", "/redoc"}:
        return response  # FastAPI's interactive docs load their assets from a CDN
    response.headers.setdefault(
        "Content-Security-Policy",
        "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
        "connect-src 'self'; frame-ancestors 'none'",
    )
    return response


@app.exception_handler(NotFound)
async def not_found(_: Request, exc: NotFound):
    return JSONResponse({"detail": str(exc.args[0]) if exc.args else "not found"}, status_code=404)


@app.exception_handler(MissionError)
async def bad_request(_: Request, exc: MissionError):
    return JSONResponse({"detail": str(exc)}, status_code=400)


@app.exception_handler(MissionConflict)
async def conflict(_: Request, exc: MissionConflict):
    return JSONResponse({"detail": str(exc)}, status_code=409)


@app.exception_handler(CapacityError)
async def capacity(_: Request, exc: CapacityError):
    return JSONResponse({"detail": str(exc)}, status_code=429)


# --------------------------------------------------------------------------- security
def require_api_key(request: Request) -> None:
    """When PHASETRACE_API_KEY is set, every data endpoint requires it."""
    expected = api_key()
    if not expected:
        return
    header = request.headers.get("Authorization", "")
    token = header[7:].strip() if header.startswith("Bearer ") else ""
    token = token or request.headers.get("X-API-Key", "").strip()
    if not token or not secrets.compare_digest(token, expected):
        raise HTTPException(401, "Unauthorized: invalid or missing PHASETRACE API key")


class RateLimiter:
    """Sliding-window limit on expensive operations, per client address."""

    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def __call__(self, request: Request) -> None:
        if self.per_minute <= 0:
            return
        client = request.client.host if request.client else "unknown"
        now = time.monotonic()
        with self._lock:
            hits = self._hits[client]
            while hits and now - hits[0] > 60:
                hits.popleft()
            if len(hits) >= self.per_minute:
                raise HTTPException(429, "Too many requests; slow down and retry shortly.")
            hits.append(now)


mission_rate_limit = RateLimiter(settings.mission_rate_limit_per_minute)
api = APIRouter(prefix="/api/v1", dependencies=[Depends(require_api_key)])
legacy = APIRouter(dependencies=[Depends(require_api_key)], include_in_schema=False)


# --------------------------------------------------------------------------- models
class MissionCreate(BaseModel):
    task_id: str | None = Field(default=None, max_length=64)
    mission_text: str | None = Field(default=None, max_length=2000)
    mode: str = "demo"
    policy: str = "CHANGE_STRATEGY"
    confidence_threshold: float = Field(0.65, ge=0, le=1)


class InterventionRequest(BaseModel):
    action: str = Field(max_length=32)
    approved: bool = False
    user_input: str | None = Field(default=None, max_length=4000)


class AdapterSession(BaseModel):
    task_id: str = Field(default="EXTERNAL", min_length=1, max_length=64)
    metadata: dict = Field(default_factory=dict)


class AdapterEvent(BaseModel):
    session_id: str = Field(max_length=64)
    event: adapter_service.AdapterEventPayload


class AdapterCompletion(BaseModel):
    execution_status: str = Field(max_length=32)
    evidence: dict = Field(min_length=1)


# --------------------------------------------------------------------------- public
@app.get("/health")
def health():
    live_available, live_reason = live_status()
    return {
        "status": "ok",
        "software_version": SOFTWARE_VERSION,
        "provider": settings.provider,
        "executor": settings.executor,
        "benchmark_version": settings.benchmark_version,
        "target_definition_version": settings.target_definition_version,
        "feature_version": settings.feature_version,
        "evaluator": "ready",
        "auth_required": bool(api_key()),
        "live": {"available": live_available, "reason": live_reason, "model": settings.groq_model},
    }


@app.get("/", include_in_schema=False)
def index():
    page = FRONTEND / "index.html"
    if not page.exists():
        raise HTTPException(404, "frontend unavailable")
    return FileResponse(page)


# --------------------------------------------------------------------------- tasks
@api.get("/tasks")
def list_tasks():
    return [t.model_dump(mode="json") for t in missions.tasks()]


@api.get("/tasks/{task_id}")
def get_task(task_id: str):
    task = missions.task(task_id)
    if task is None:
        raise HTTPException(404, "task not found")
    return task.model_dump(mode="json")


# --------------------------------------------------------------------------- missions
@api.post("/missions", dependencies=[Depends(mission_rate_limit)])
def create_mission(req: MissionCreate):
    return missions.create(
        req.task_id,
        mission_text=req.mission_text,
        mode=req.mode,
        policy=req.policy,
        confidence_threshold=req.confidence_threshold,
    )


@api.get("/missions")
def list_missions(
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    status: str | None = Query(None, max_length=32),
):
    return store.list_missions(limit=limit, offset=offset, status=status)


@api.get("/missions/{mission_id}")
def get_mission(mission_id: str):
    return missions.detail(mission_id)


@api.delete("/missions/{mission_id}", status_code=204)
def delete_mission(mission_id: str):
    missions.delete(mission_id)
    return Response(status_code=204)


@api.get("/missions/{mission_id}/export")
def export_mission(mission_id: str):
    detail = missions.detail(mission_id)
    payload = {
        "exported_by": f"PHASETRACE {SOFTWARE_VERSION}",
        "versions": {
            "benchmark": settings.benchmark_version,
            "lifecycle": settings.lifecycle_version,
            "feature": settings.feature_version,
            "target_definition": settings.target_definition_version,
        },
        **detail,
    }
    return Response(
        json.dumps(payload, indent=2, default=str),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="phasetrace-{mission_id}.json"'},
    )


@api.post("/missions/{mission_id}/start")
def start_mission(mission_id: str):
    return missions.start(mission_id)


@api.post("/missions/{mission_id}/continue")
def continue_mission(mission_id: str):
    return missions.intervene(mission_id, "CONTINUE", approved=True)


@api.post("/missions/{mission_id}/pause")
def pause_mission(mission_id: str):
    return missions.intervene(mission_id, "ASK_USER", approved=False)


@api.post("/missions/{mission_id}/intervene")
def intervene(mission_id: str, req: InterventionRequest):
    return missions.intervene(mission_id, req.action, req.approved, user_input=req.user_input)


@api.post("/missions/{mission_id}/stop")
def stop_mission(mission_id: str):
    return missions.intervene(mission_id, "STOP", approved=True)


@api.get("/missions/{mission_id}/events")
def mission_events(mission_id: str):
    return missions.detail(mission_id)["events"]


@api.get("/missions/{mission_id}/trajectory")
def mission_trajectory(mission_id: str):
    return missions.detail(mission_id)["events"]


@api.get("/missions/{mission_id}/analysis")
def mission_analysis(mission_id: str):
    detail = missions.detail(mission_id)
    return {
        key: detail[key]
        for key in ("episodes", "predictions", "runtime_predictions", "interventions")
    }


@api.get("/missions/{mission_id}/evaluation")
def mission_evaluation(mission_id: str):
    return missions.detail(mission_id)["evaluations"]


# --------------------------------------------------------------------------- adapter
@api.post("/adapter/sessions", dependencies=[Depends(mission_rate_limit)])
def adapter_session(req: AdapterSession):
    return adapter_service.create_session(store, req.task_id, req.metadata)


@api.post("/adapter/events")
def adapter_event(req: AdapterEvent):
    return adapter_service.add_event(store, req.session_id, req.event)


@api.post("/adapter/sessions/{session_id}/complete")
def adapter_complete(session_id: str, req: AdapterCompletion):
    try:
        return adapter_service.complete_session(
            store, session_id, req.execution_status, req.evidence
        )
    except MissionError:
        raise
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


# --------------------------------------------------------------------------- analytics
@api.get("/reliability/summary")
def reliability_summary():
    return missions.summary()


@api.get("/failures")
def prediction_failures():
    return store.query(
        "SELECT p.*, e.target, e.phase, e.prediction_step, e.mission_id, e.task_id "
        "FROM predictions p JOIN episodes e ON p.episode_id = e.episode_id "
        "WHERE (p.predicted_outcome='escalation' AND e.target='recovery') "
        "OR (p.predicted_outcome='recovery' AND e.target='escalation')"
    )


@api.get("/experiments")
def list_experiments():
    return store.query("SELECT * FROM experiments ORDER BY created_at DESC")


@api.get("/research/status")
def research_status():
    sufficiency = check_sufficiency(store)
    experiments = store.query("SELECT * FROM experiments ORDER BY created_at DESC LIMIT 1")
    latest = None
    if experiments:
        exp = experiments[0]
        latest = {
            "experiment_id": exp["experiment_id"],
            "created_at": exp["created_at"],
            "manifest": json.loads(exp["manifest_json"]),
            "metrics": store.query(
                "SELECT model_id, metric, value FROM metrics WHERE experiment_id=? "
                "ORDER BY model_id, metric",
                (exp["experiment_id"],),
            ),
        }
    return {
        "counts": dataset_counts(store),
        "sufficiency": {**asdict(sufficiency), "reasons": list(sufficiency.reasons)},
        "requirements": {
            "task_groups": settings.min_task_groups,
            "executions_per_task": settings.min_executions_per_task,
            "recovery_episodes": settings.min_recovery_episodes,
            "escalation_episodes": settings.min_escalation_episodes,
            "recovery_task_groups": settings.min_recovery_task_groups,
            "escalation_task_groups": settings.min_escalation_task_groups,
        },
        "latest_experiment": latest,
    }


# --------------------------------------------------------------------------- legacy research observatory
@legacy.get("/tasks")
def legacy_tasks():
    return store.query(
        "SELECT task_id, task_family, difficulty, version FROM tasks ORDER BY task_id"
    )


@legacy.get("/runs")
def legacy_runs():
    return store.query(
        "SELECT mission_id, task_id, provider, provider_model, execution_mode, data_provenance, "
        "benchmark_version, started_at, finished_at, status FROM benchmark_runs "
        "ORDER BY started_at DESC"
    )


@legacy.get("/runs/{mission_id}")
def legacy_run(mission_id: str):
    run = store.query("SELECT * FROM benchmark_runs WHERE mission_id=?", (mission_id,))
    if not run:
        raise HTTPException(404, "run not found")
    args = (mission_id,)
    return {
        "run": run[0],
        "events": store.query(
            "SELECT * FROM trajectory_events WHERE mission_id=? ORDER BY step_index", args
        ),
        "evaluations": store.query("SELECT * FROM evaluations WHERE mission_id=?", args),
        "episodes": store.query(
            "SELECT * FROM episodes WHERE mission_id=? ORDER BY prediction_step", args
        ),
    }


@legacy.get("/episodes")
def legacy_episodes():
    return store.query(
        "SELECT e.*, b.data_provenance, b.provider, b.provider_model FROM episodes e "
        "JOIN benchmark_runs b ON e.mission_id = b.mission_id ORDER BY e.mission_id, e.prediction_step"
    )


@legacy.get("/episodes/{episode_id}")
def legacy_episode(episode_id: str):
    episode = store.query("SELECT * FROM episodes WHERE episode_id=?", (episode_id,))
    if not episode:
        raise HTTPException(404, "episode not found")
    args = (episode_id,)
    return {
        "episode": episode[0],
        "features": store.query("SELECT * FROM features WHERE episode_id=?", args),
        "predictions": store.query("SELECT * FROM predictions WHERE episode_id=?", args),
    }


@legacy.get("/experiments")
def legacy_experiments():
    return list_experiments()


@legacy.get("/metrics")
def legacy_metrics():
    return store.query("SELECT * FROM metrics ORDER BY model_id, metric")


@legacy.get("/failures")
def legacy_failures():
    return prediction_failures()


app.include_router(api)
app.include_router(legacy)
