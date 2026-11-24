import os

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import ROOT, SOFTWARE_VERSION, settings
from .features import extract_features, phase_baseline
from .models import runtime_predict
from .product import POLICIES, ProductManager
from .schemas import Episode, TrajectoryEvent
from .storage import Store

app = FastAPI(title="PHASETRACE AI Agent Reliability Platform", version=SOFTWARE_VERSION)
store = Store(settings.db_path)
product = ProductManager(store)
frontend = ROOT / "frontend"
if frontend.exists():
    app.mount("/static", StaticFiles(directory=frontend), name="static")


def check_adapter_auth(request: Request):
    expected_key = os.environ.get("PHASETRACE_API_KEY")
    if not expected_key:
        return
    auth_header = request.headers.get("Authorization", "")
    api_key_header = request.headers.get("X-API-Key", "")
    token = ""
    if auth_header.startswith("Bearer "):
        token = auth_header[7:].strip()
    elif api_key_header:
        token = api_key_header.strip()
    if token != expected_key:
        raise HTTPException(
            status_code=401, detail="Unauthorized: invalid or missing PHASETRACE adapter API key"
        )


class MissionCreate(BaseModel):
    task_id: str | None = None
    mission_text: str | None = None
    mode: str = "demo"
    policy: str = "CHANGE_STRATEGY"
    confidence_threshold: float = Field(0.65, ge=0, le=1)


class InterventionRequest(BaseModel):
    action: str
    approved: bool = False
    user_input: str | None = Field(default=None, max_length=4000)


class AdapterCompletion(BaseModel):
    execution_status: str
    evidence: dict = Field(min_length=1)


class AdapterSession(BaseModel):
    task_id: str = "EXTERNAL"
    metadata: dict = {}


class AdapterEvent(BaseModel):
    session_id: str
    event: dict


@app.get("/health")
def health():
    return {
        "status": "ok",
        "software_version": SOFTWARE_VERSION,
        "provider": settings.provider,
        "executor": settings.executor,
        "benchmark_version": settings.benchmark_version,
        "target_definition_version": settings.target_definition_version,
        "feature_version": settings.feature_version,
        "evaluator": "ready",
    }


@app.get("/api/v1/tasks")
def product_tasks():
    return [t.model_dump(mode="json") for t in product.tasks()]


@app.get("/api/v1/tasks/{task_id}")
def product_task(task_id: str):
    t = product.task(task_id)
    if not t:
        raise HTTPException(404, "task not found")
    return t.model_dump(mode="json")


@app.post("/api/v1/missions")
def create_mission(req: MissionCreate):
    try:
        return product.create(
            req.task_id,
            mission_text=req.mission_text,
            mode=req.mode,
            policy=req.policy,
            confidence_threshold=req.confidence_threshold,
        )
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/api/v1/missions")
def missions():
    return store.query("SELECT * FROM missions ORDER BY created_at DESC")


@app.get("/api/v1/missions/{mission_id}")
def mission(mission_id):
    try:
        return product.detail(mission_id)
    except KeyError:
        raise HTTPException(404, "mission not found")


@app.post("/api/v1/missions/{mission_id}/start")
def start(mission_id):
    try:
        return product.start(mission_id)
    except KeyError:
        raise HTTPException(404, "mission not found")


@app.post("/api/v1/missions/{mission_id}/continue")
def cont(mission_id):
    try:
        return product.intervene(mission_id, "CONTINUE", approved=True)
    except KeyError:
        raise HTTPException(404, "mission not found")


@app.post("/api/v1/missions/{mission_id}/pause")
def pause(mission_id):
    try:
        return product.intervene(mission_id, "ASK_USER", approved=False)
    except KeyError:
        raise HTTPException(404, "mission not found")


@app.post("/api/v1/missions/{mission_id}/intervene")
def intervene(mission_id, req: InterventionRequest):
    try:
        return product.intervene(mission_id, req.action, req.approved, user_input=req.user_input)
    except KeyError:
        raise HTTPException(404, "mission not found")
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/api/v1/missions/{mission_id}/stop")
def stop(mission_id):
    try:
        return product.intervene(mission_id, "STOP", approved=True)
    except KeyError:
        raise HTTPException(404, "mission not found")


@app.get("/api/v1/missions/{mission_id}/events")
def mission_events(mission_id):
    return store.query(
        "SELECT * FROM trajectory_events WHERE mission_id=? ORDER BY step_index,id", (mission_id,)
    )


@app.get("/api/v1/missions/{mission_id}/trajectory")
def trajectory(mission_id):
    return product.detail(mission_id)["events"]


@app.get("/api/v1/missions/{mission_id}/analysis")
def analysis(mission_id):
    return {
        "episodes": product.detail(mission_id)["episodes"],
        "predictions": product.detail(mission_id)["predictions"],
        "interventions": product.detail(mission_id)["interventions"],
    }


@app.get("/api/v1/missions/{mission_id}/evaluation")
def evaluation(mission_id):
    return product.detail(mission_id)["evaluations"]


@app.post("/api/v1/adapter/sessions")
def adapter_session(req: AdapterSession, request: Request):
    check_adapter_auth(request)
    sid = str(__import__("uuid").uuid4())
    import json as _json

    policy = str(req.metadata.get("policy", "CONTINUE")).upper()
    if policy not in POLICIES:
        raise HTTPException(422, "invalid adapter intervention policy")
    with store.connect() as c:
        c.execute(
            "INSERT OR REPLACE INTO missions (mission_id,task_id,status,mode,policy,created_at,configuration_json) VALUES (?,?,?,?,?,?,?)",
            (
                sid,
                req.task_id,
                "connected",
                "adapter",
                policy,
                __import__("datetime")
                .datetime.now(__import__("datetime").timezone.utc)
                .isoformat(),
                _json.dumps(req.metadata),
            ),
        )
    return {"session_id": sid, "status": "connected", "policy": policy}


@app.post("/api/v1/adapter/events")
def adapter_event(req: AdapterEvent, request: Request):
    check_adapter_auth(request)
    row = store.query("SELECT * FROM missions WHERE mission_id=?", (req.session_id,))
    if not row:
        raise HTTPException(404, "adapter session not found")
    if row[0]["status"] in {"completed", "failed", "stopped"}:
        raise HTTPException(
            409, f"Adapter session {req.session_id} is in terminal state '{row[0]['status']}'"
        )
    e = req.event
    if "step_index" not in e or not isinstance(e.get("step_index"), int) or e["step_index"] < 0:
        raise HTTPException(422, "step_index must be a non-negative integer")
    if "phase" not in e or e.get("phase") not in {
        "PLANNING",
        "EXECUTION",
        "VERIFICATION",
        "RECOVERY",
        "COMPLETION",
    }:
        raise HTTPException(
            422, "phase must be one of: PLANNING, EXECUTION, VERIFICATION, RECOVERY, COMPLETION"
        )
    allowed = {
        "step_index",
        "phase",
        "event_type",
        "agent_action",
        "tool_name",
        "success",
        "error_code",
        "observation",
        "execution_latency_ms",
    }
    clean = {k: e[k] for k in e if k in allowed}
    try:
        ev = TrajectoryEvent(mission_id=req.session_id, task_id=row[0]["task_id"], **clean)
    except Exception as ex:
        raise HTTPException(422, f"invalid event: {ex}")
    store.add_event(ev)
    abnormal = (
        ev.event_type
        in {
            "test_failure",
            "tool_error",
            "verification_failure",
            "invalid_action",
            "unexpected_environment",
        }
        or ev.success is False
    )
    response = {"accepted": True, "step_index": ev.step_index, "abnormal": abnormal}
    if abnormal:
        all_rows = store.query(
            "SELECT * FROM trajectory_events WHERE mission_id=? ORDER BY step_index,id",
            (req.session_id,),
        )
        events = []
        for x in all_rows:
            events.append(
                TrajectoryEvent(
                    mission_id=x["mission_id"],
                    task_id=x["task_id"],
                    timestamp=x["timestamp"],
                    step_index=x["step_index"],
                    phase=x["phase"],
                    event_type=x["event_type"],
                    agent_action=x["agent_action"],
                    tool_name=x["tool_name"],
                    execution_latency_ms=x["execution_latency_ms"],
                    success=None if x["success"] is None else bool(x["success"]),
                    error_code=x["error_code"],
                    observation=x["observation"],
                )
            )
        abnormal_step = min(
            (
                x.step_index
                for x in events
                if x.event_type
                in {
                    "test_failure",
                    "tool_error",
                    "verification_failure",
                    "invalid_action",
                    "unexpected_environment",
                }
                or x.success is False
            ),
            default=ev.step_index,
        )
        pred_event = max(events, key=lambda x: (x.step_index, x.timestamp))
        ep = Episode(
            episode_id=str(__import__("uuid").uuid4()),
            mission_id=req.session_id,
            task_id=row[0]["task_id"],
            abnormal_step=abnormal_step,
            prediction_step=pred_event.step_index,
            abnormal_event_timestamp=next(
                (x.timestamp for x in events if x.step_index == abnormal_step), ev.timestamp
            ),
            prediction_timestamp=pred_event.timestamp,
            phase=pred_event.phase,
            target="unresolved",
            horizon_steps=settings.recovery_horizon_steps,
            observation_steps=max(0, pred_event.step_index - abnormal_step),
            mission_max_steps=settings.max_steps,
        )
        baseline = [
            x for x in events if x.step_index < abnormal_step and x.execution_latency_ms is not None
        ]
        features = extract_features(
            events,
            ep,
            baseline_events=baseline,
            baseline_meta=phase_baseline(
                baseline, ep.phase, ep.prediction_timestamp, ep.prediction_step
            ),
        )
        threshold = float(
            __import__("json").loads(row[0]["configuration_json"]).get("confidence_threshold", 0.65)
        )
        result = runtime_predict(features, threshold)
        signals = {
            k: features.get(k)
            for k in (
                "recent_error_rate",
                "recent_success_rate",
                "repeated_tool_rate",
                "post_event_error_trend",
                "post_event_success_trend",
                "post_event_repair_attempts",
                "phase",
            )
        }
        evidence = {
            "signals": signals,
            "prediction_scope": f"events_at_or_before_step_{pred_event.step_index}",
            "future_events_excluded": True,
            "abnormal_event_step": abnormal_step,
            "predictor_type": "heuristic",
            "model_id": result["model_id"],
        }
        now = __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat()
        with store.connect() as c:
            c.execute(
                """INSERT INTO runtime_predictions
                (prediction_id,mission_id,step_index,probability_escalation,predicted_outcome,threshold,feature_version,created_at,reason_json,prediction_timestamp,prediction_horizon_steps,model_id,feature_snapshot_json,evidence_json)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    str(__import__("uuid").uuid4()),
                    req.session_id,
                    pred_event.step_index,
                    result["probability_escalation"],
                    result["predicted_outcome"],
                    result["threshold"],
                    result["feature_version"],
                    now,
                    __import__("json").dumps(evidence),
                    pred_event.timestamp.isoformat(),
                    settings.recovery_horizon_steps,
                    result["model_id"],
                    __import__("json").dumps(features, sort_keys=True),
                    __import__("json").dumps(evidence, sort_keys=True),
                ),
            )
            c.execute(
                "INSERT INTO interventions (intervention_id,mission_id,action,status,created_at,reason) VALUES (?,?,?,?,?,?)",
                (
                    str(__import__("uuid").uuid4()),
                    req.session_id,
                    row[0]["policy"],
                    "recommended",
                    now,
                    f"runtime_prediction={result['predicted_outcome']} probability={result['probability_escalation']:.4f}",
                ),
            )
        response.update(
            {
                "prediction": result,
                "evidence": signals,
                "intervention_recommendation": row[0]["policy"],
            }
        )
    return response


@app.post("/api/v1/adapter/sessions/{session_id}/complete")
def adapter_complete(session_id, req: AdapterCompletion, request: Request):
    check_adapter_auth(request)
    rows = store.query("SELECT * FROM missions WHERE mission_id=?", (session_id,))
    if not rows:
        raise HTTPException(404, "adapter session not found")
    allowed = {"completed", "failed", "stopped", "paused", "awaiting_user"}
    status = req.execution_status.strip().lower()
    if status not in allowed:
        raise HTTPException(422, "execution_status must be one of: " + ", ".join(sorted(allowed)))
    events = store.query(
        "SELECT id FROM trajectory_events WHERE mission_id=? LIMIT 1", (session_id,)
    )
    if not events:
        raise HTTPException(
            400, "cannot finalize an adapter session without recorded trajectory events"
        )
    # Client evidence records the external execution report; it is not treated as independent evaluation.
    import json as _json

    metadata = _json.loads(rows[0].get("configuration_json") or "{}")
    metadata["external_completion_evidence"] = req.evidence
    metadata["external_execution_status"] = status
    with store.connect() as c:
        c.execute(
            "UPDATE missions SET status=?,updated_at=?,configuration_json=? WHERE mission_id=?",
            (
                status,
                __import__("datetime")
                .datetime.now(__import__("datetime").timezone.utc)
                .isoformat(),
                _json.dumps(metadata, sort_keys=True),
                session_id,
            ),
        )
    return {
        "session_id": session_id,
        "status": status,
        "evaluation": "not_provided_by_adapter",
        "note": "External completion evidence is recorded as client-reported metadata, not as an independent PHASETRACE evaluator result.",
    }


@app.get("/api/v1/reliability/summary")
def reliability_summary():
    return product.summary()


@app.get("/api/v1/failures")
def product_failures():
    return store.query(
        "SELECT p.*,e.target,e.phase,e.prediction_step FROM predictions p JOIN episodes e ON p.episode_id=e.episode_id WHERE (p.predicted_outcome='escalation' AND e.target='recovery') OR (p.predicted_outcome='recovery' AND e.target='escalation')"
    )


@app.get("/api/v1/experiments")
def product_experiments():
    return store.query("SELECT * FROM experiments ORDER BY created_at DESC")


# Backward-compatible research observatory endpoints.
@app.get("/tasks")
def tasks():
    return store.query("SELECT task_id,task_family,difficulty,version FROM tasks ORDER BY task_id")


@app.get("/runs")
def runs():
    return store.query(
        "SELECT mission_id,task_id,provider,provider_model,execution_mode,data_provenance,benchmark_version,started_at,finished_at,status FROM benchmark_runs ORDER BY started_at DESC"
    )


@app.get("/runs/{mission_id}")
def run(mission_id):
    r = store.query("SELECT * FROM benchmark_runs WHERE mission_id=?", (mission_id,))
    if not r:
        raise HTTPException(404, "run not found")
    return {
        "run": r[0],
        "events": store.query(
            "SELECT * FROM trajectory_events WHERE mission_id=? ORDER BY step_index", (mission_id,)
        ),
        "evaluations": store.query("SELECT * FROM evaluations WHERE mission_id=?", (mission_id,)),
        "episodes": store.query(
            "SELECT * FROM episodes WHERE mission_id=? ORDER BY prediction_step", (mission_id,)
        ),
    }


@app.get("/episodes")
def episodes():
    return store.query(
        "SELECT e.*,b.data_provenance,b.provider,b.provider_model FROM episodes e JOIN benchmark_runs b ON e.mission_id=b.mission_id ORDER BY e.mission_id,e.prediction_step"
    )


@app.get("/episodes/{episode_id}")
def episode(episode_id):
    e = store.query("SELECT * FROM episodes WHERE episode_id=?", (episode_id,))
    if not e:
        raise HTTPException(404, "episode not found")
    return {
        "episode": e[0],
        "features": store.query("SELECT * FROM features WHERE episode_id=?", (episode_id,)),
        "predictions": store.query("SELECT * FROM predictions WHERE episode_id=?", (episode_id,)),
    }


@app.get("/experiments")
def experiments():
    return store.query("SELECT * FROM experiments ORDER BY created_at DESC")


@app.get("/metrics")
def metrics():
    return store.query("SELECT * FROM metrics ORDER BY model_id,metric")


@app.get("/failures")
def failures():
    return product_failures()


@app.get("/")
def index():
    p = frontend / "index.html"
    if not p.exists():
        raise HTTPException(404, "frontend unavailable")
    return FileResponse(p)
