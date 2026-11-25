"""Mission controller: creates, runs, pauses, redirects and finalises agent missions."""

from __future__ import annotations

import logging
import shutil
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

from .abnormal import abnormal_type, detect_abnormal
from .agent import AgentHooks, AgentRunner, StopMission
from .benchmark import _prepare, load_tasks
from .config import settings
from .episodes import build_episodes
from .evaluator import IndependentEvaluator
from .execution import docker_available, get_executor
from .models import RUNTIME_MODEL_VERSION
from .providers import GroqProvider, ReferenceProvider
from .reference import has_reference_repair
from .reliability import assess, record
from .schemas import TaskSpec, TrajectoryEvent

log = logging.getLogger("phasetrace.missions")

POLICIES = {"CONTINUE", "CHANGE_STRATEGY", "ASK_USER", "STOP"}
MODES = {"demo", "live"}
TERMINAL_STATUSES = {"completed", "failed", "stopped", "interrupted"}
ACTIVE_STATUSES = {"running", "awaiting_user"}
REASSESS_GAP_STEPS = 3
ASK_USER_TIMEOUT_SECONDS = 1800

POLICY_GUIDANCE = {
    "CHANGE_STRATEGY": (
        "PHASETRACE detected an abnormal event. Use a materially different strategy: re-read the "
        "failing output, reconsider your assumptions, then repair and re-run the tests."
    ),
    "CONTINUE": "PHASETRACE detected an abnormal event. Continue carefully and verify with the tests.",
}

# Keyword hints used to bind a free-text mission objective to a supported task.
TASK_KEYWORDS = {
    "PYFIX-001": ["normalize", "name", "lower", "strip", "normalization", "failing test"],
    "PYFIX-002": ["moving", "window", "rolling", "pipeline", "width"],
    "PYFIX-003": ["validate", "age", "adult", "validator", "check age"],
    "PYFIX-004": ["parse", "lines", "split", "parser", "key=value"],
    "API-001": ["api", "status", "status_for_code", "404", "status helper", "endpoint"],
    "API-002": ["response", "private", "public_response", "record", "prefix"],
    "CONFIG-001": ["config", "loader", "deploy", "deployment", "timeout", "load_config"],
    "DATA-001": ["clean", "integer", "convert", "transform", "data clean"],
    "DATA-002": ["aggregate", "sum", "total", "null", "none", "aggregation"],
    "TEXT-001": ["normalize_text", "whitespace", "regex", "spacing", "clean text"],
}


class NotFound(KeyError):
    """Unknown mission or session (HTTP 404)."""


class MissionError(ValueError):
    """Invalid request (HTTP 400)."""


class MissionConflict(RuntimeError):
    """Request not valid in the mission's current state (HTTP 409)."""


class CapacityError(RuntimeError):
    """Too many missions running (HTTP 429)."""


_docker_state: dict = {"ok": None, "checked": 0.0, "refreshing": False}
_docker_lock = threading.Lock()
DOCKER_CHECK_INTERVAL = 30


def _refresh_docker_state() -> None:
    try:
        _docker_state["ok"] = docker_available()
        _docker_state["checked"] = time.monotonic()
    finally:
        _docker_state["refreshing"] = False


def _docker_ready() -> bool | None:
    """Last known Docker availability; refreshed in the background so callers never block."""
    with _docker_lock:
        stale = time.monotonic() - _docker_state["checked"] > DOCKER_CHECK_INTERVAL
        first = _docker_state["ok"] is None and not _docker_state["refreshing"]
        if (stale or first) and not _docker_state["refreshing"]:
            _docker_state["refreshing"] = True
            threading.Thread(target=_refresh_docker_state, daemon=True).start()
    return _docker_state["ok"]


def live_status() -> tuple[bool, str]:
    """Whether LIVE (Groq) missions can run on this server, and why not if they cannot."""
    if not settings.groq_api_key:
        return False, "GROQ_API_KEY is not configured on the server."
    if settings.executor.lower() == "docker":
        ready = _docker_ready()
        if ready is None:
            return False, "Checking the Docker sandbox; retry in a few seconds."
        if ready:
            return True, "ready (Docker sandbox)"
        return False, "PHASETRACE_EXECUTOR=docker but the Docker daemon is not reachable."
    if settings.allow_local_live:
        return True, "ready (local subprocess sandbox - development only)"
    return (
        False,
        "Live missions run model-written code, so they require PHASETRACE_EXECUTOR=docker "
        "(or PHASETRACE_ALLOW_LOCAL_LIVE=1 for local development).",
    )


@dataclass
class MissionRuntime:
    mission_id: str
    task: TaskSpec
    policy: str
    mode: str
    threshold: float = 0.65
    thread: threading.Thread | None = None
    resume_event: threading.Event = field(default_factory=threading.Event)
    stop_requested: bool = False
    pause_requested: bool = False
    awaiting_user: bool = False
    user_response: str | None = None
    pending_guidance: list[str] = field(default_factory=list)
    last_assessment_step: int | None = None
    first_abnormal_step: int | None = None

    @property
    def alive(self) -> bool:
        return bool(self.thread and self.thread.is_alive())


class MissionHooks(AgentHooks):
    """Connects the agent loop to PHASETRACE assessment and intervention policy."""

    def __init__(self, service: MissionService, rt: MissionRuntime):
        self.service, self.rt = service, rt

    def before_step(self, runner: AgentRunner) -> str | None:
        rt = self.rt
        if rt.stop_requested:
            raise StopMission()
        guidance = []
        if rt.pause_requested:
            rt.pause_requested = False
            guidance.append(self._await_user())
        while rt.pending_guidance:
            guidance.append(rt.pending_guidance.pop(0))
        return " ".join(g for g in guidance if g) or None

    def on_abnormal(self, runner: AgentRunner, event: TrajectoryEvent) -> str | None:
        rt, store = self.rt, self.service.store
        last = rt.last_assessment_step
        if last is not None and event.step_index - last < REASSESS_GAP_STEPS:
            return None
        rt.last_assessment_step = event.step_index
        if rt.first_abnormal_step is None:
            rt.first_abnormal_step = event.step_index
        prediction_step = event.step_index + 1
        # Anchor every reassessment on the episode's first abnormal event (as the research
        # targets and the adapter do) so post-event evidence accumulates across failures.
        assessment = assess(
            runner.events,
            mission_id=rt.mission_id,
            task_id=rt.task.task_id,
            abnormal_step=rt.first_abnormal_step,
            prediction_step=prediction_step,
            threshold=rt.threshold,
        )
        summary = (
            f"runtime_prediction={assessment.predicted_outcome} "
            f"probability={assessment.escalation_risk:.4f}"
        )
        runner.emit(
            "intervention_recommendation",
            phase="RECOVERY",
            success=True,
            agent_action=rt.policy,
            observation=(
                f"Abnormal {event.event_type} at step {event.step_index}. "
                f"Escalation risk {assessment.escalation_risk:.0%} "
                f"({assessment.predicted_outcome}); policy {rt.policy}."
            ),
        )
        record(store, rt.mission_id, assessment, event.timestamp)

        if rt.policy == "STOP":
            store.add_intervention(rt.mission_id, "STOP", "applied", summary)
            rt.stop_requested = True
            raise StopMission()
        if rt.policy == "ASK_USER":
            store.add_intervention(rt.mission_id, "ASK_USER", "pending", summary)
            return self._await_user()
        store.add_intervention(rt.mission_id, rt.policy, "applied", summary)
        return POLICY_GUIDANCE[rt.policy]

    def _await_user(self) -> str:
        rt, store = self.rt, self.service.store
        rt.awaiting_user = True
        rt.resume_event.clear()
        store.update_mission(rt.mission_id, status="awaiting_user")
        deadline = time.monotonic() + ASK_USER_TIMEOUT_SECONDS
        while not rt.resume_event.wait(timeout=0.5):
            if rt.stop_requested or time.monotonic() > deadline:
                break
        rt.awaiting_user = False
        if rt.stop_requested or not rt.resume_event.is_set():
            rt.stop_requested = True
            raise StopMission()
        store.update_mission(rt.mission_id, status="running")
        response, rt.user_response = rt.user_response, None
        return f"Operator guidance: {response}" if response else "Operator approved continuing."


class MissionService:
    def __init__(self, store):
        self.store = store
        self._runtimes: dict[str, MissionRuntime] = {}
        self._lock = threading.Lock()
        self._tasks = {t.task_id: t for t in load_tasks()}
        self.recover_interrupted()

    # ------------------------------------------------------------------ tasks
    def tasks(self) -> list[TaskSpec]:
        return list(self._tasks.values())

    def task(self, task_id: str) -> TaskSpec | None:
        return self._tasks.get(task_id)

    def match_task_from_text(self, text: str | None) -> TaskSpec | None:
        """Bind a free-text objective to the best-matching supported task (or ``None``)."""
        if not text:
            return None
        cleaned = text.strip().lower()
        for task in self._tasks.values():
            if cleaned.startswith(task.task_id.lower()):
                return task
        best, best_score = None, 0
        for task in self._tasks.values():
            score = 3 * sum(kw in cleaned for kw in TASK_KEYWORDS.get(task.task_id, []))
            score += sum(
                1 for w in set(task.description.lower().split()) if len(w) > 3 and w in cleaned
            )
            score += 2 * (task.task_family.lower() in cleaned)
            if score > best_score:
                best, best_score = task, score
        if best_score >= 2:
            return best
        if any(w in cleaned for w in ("test", "fail", "fix")):
            return self._tasks.get("PYFIX-001")
        if any(w in cleaned for w in ("api", "debug")):
            return self._tasks.get("API-001")
        if any(w in cleaned for w in ("deploy", "config", "infra")):
            return self._tasks.get("CONFIG-001")
        return None

    # ------------------------------------------------------------------ lifecycle
    def create(
        self,
        task_id: str | None = None,
        *,
        mission_text: str | None = None,
        mode: str = "demo",
        policy: str = "CHANGE_STRATEGY",
        confidence_threshold: float = 0.65,
    ) -> dict:
        task = self.task(task_id) if task_id else None
        if task is None:
            task = self.match_task_from_text(mission_text or task_id)
        if task is None:
            raise MissionError(
                "Unknown task or unsupported mission description. PHASETRACE executes supported "
                "benchmark tasks (e.g. PYFIX-001, API-001, CONFIG-001). Please choose a supported "
                "task or describe a related scenario."
            )
        mode, policy = mode.lower(), policy.upper()
        if mode not in MODES:
            raise MissionError("mode must be 'demo' or 'live'")
        if policy not in POLICIES:
            raise MissionError("invalid intervention policy")
        if mode == "live":
            available, reason = live_status()
            if not available:
                raise MissionError(f"Live mode unavailable: {reason}")
        elif not has_reference_repair(task.task_id):
            raise MissionError(f"No reference run is available for {task.task_id}; use live mode.")
        mission_id = str(uuid.uuid4())
        config = {
            "mode": mode,
            "policy": policy,
            "confidence_threshold": confidence_threshold,
            "provider": "groq" if mode == "live" else "reference",
            "provider_model": settings.groq_model if mode == "live" else "reference",
            "executor": settings.executor if mode == "live" else "local",
            "recovery_horizon_steps": settings.recovery_horizon_steps,
            "prediction_offsets": list(settings.prediction_offsets),
            "max_steps": settings.max_steps,
            "mission_prompt": mission_text or task.description,
            "bound_task_id": task.task_id,
        }
        self.store.create_mission(mission_id, task.task_id, "created", mode, policy, config)
        with self._lock:
            self._runtimes[mission_id] = MissionRuntime(
                mission_id, task, policy, mode, threshold=confidence_threshold
            )
        return self.detail(mission_id)

    def _runtime(self, mission_id: str) -> MissionRuntime:
        row = self.store.mission(mission_id)
        if row is None:
            raise NotFound("mission not found")
        rt = self._runtimes.get(mission_id)
        if rt is None:
            task = self.task(row["task_id"])
            if task is None:
                raise MissionConflict("mission is not backed by a runnable task")
            config = self.store.mission_config(mission_id)
            rt = MissionRuntime(
                mission_id,
                task,
                row["policy"],
                row["mode"],
                threshold=float(config.get("confidence_threshold", 0.65)),
            )
            with self._lock:
                self._runtimes[mission_id] = rt
        return rt

    def start(self, mission_id: str) -> dict:
        row = self.store.mission(mission_id)
        if row is None:
            raise NotFound("mission not found")
        if row["mode"] == "adapter":
            raise MissionConflict("adapter sessions are driven by the external agent")
        rt = self._runtime(mission_id)
        with self._lock:
            if rt.alive:
                return self.detail(mission_id)
            if row["status"] != "created":
                raise MissionConflict(f"mission already {row['status']}; create a new mission")
            running = sum(1 for r in self._runtimes.values() if r.alive)
            if running >= settings.max_concurrent_missions:
                raise CapacityError(
                    f"{running} missions are already running (limit "
                    f"{settings.max_concurrent_missions}); try again shortly."
                )
            self.store.update_mission(mission_id, status="running")
            rt.thread = threading.Thread(
                target=self._run, args=(rt,), name=f"mission-{mission_id[:8]}", daemon=True
            )
            rt.thread.start()
        return self.detail(mission_id)

    def intervene(
        self, mission_id: str, action: str, approved: bool = False, user_input: str | None = None
    ) -> dict:
        action = action.upper()
        if action not in POLICIES:
            raise MissionError("invalid intervention")
        row = self.store.mission(mission_id)
        if row is None:
            raise NotFound("mission not found")
        status = row["status"]
        if status in TERMINAL_STATUSES:
            raise MissionConflict(f"mission is already {status}")
        rt = self._runtimes.get(mission_id)
        note = (user_input or "").strip()[:4000] or None

        if action == "STOP":
            self.store.add_intervention(mission_id, "STOP", "applied", "operator_requested_stop")
            if rt:
                rt.stop_requested = True
                rt.resume_event.set()
            if not (rt and rt.alive):
                self.store.update_mission(mission_id, status="stopped")
            return self.detail(mission_id)

        if not (rt and rt.alive):
            raise MissionConflict("mission is not running; start it first")

        if action == "ASK_USER" and not approved:
            self.store.add_intervention(
                mission_id, "ASK_USER", "pending", "operator_requested_pause"
            )
            rt.pause_requested = True
            return self.detail(mission_id)

        if rt.awaiting_user:
            rt.user_response = note
            if action == "CHANGE_STRATEGY":
                rt.pending_guidance.append(POLICY_GUIDANCE["CHANGE_STRATEGY"])
            self.store.add_intervention(mission_id, action, "applied", note or "operator_resumed")
            rt.resume_event.set()
            return self.detail(mission_id)

        if action == "ASK_USER":
            raise MissionConflict("mission is not awaiting user input")
        rt.pending_guidance.append(note or POLICY_GUIDANCE[action])
        self.store.add_intervention(mission_id, action, "applied", note or "operator_guidance")
        return self.detail(mission_id)

    # ------------------------------------------------------------------ worker
    def _run(self, rt: MissionRuntime) -> None:
        mission_id, task = rt.mission_id, rt.task
        workspace = _prepare(task)
        final_status, error = "failed", None
        try:
            executor = get_executor(settings.executor if rt.mode == "live" else "local")
            executor.prepare()
            provider = GroqProvider() if rt.mode == "live" else ReferenceProvider(task.task_id)
            runner = AgentRunner(
                provider,
                self.store,
                workspace,
                max_steps=settings.max_steps,
                executor=executor,
                benchmark_version=settings.benchmark_version,
            )
            stopped = False
            try:
                runner.run(
                    task,
                    mission_id=mission_id,
                    hooks=MissionHooks(self, rt),
                    metadata={"product": True, "mode": rt.mode, "policy": rt.policy},
                )
            except StopMission:
                stopped = True
            evaluation = self._finalise(rt, runner.events, workspace, executor)
            final_status = "stopped" if stopped else "completed" if evaluation.success else "failed"
        except Exception as exc:
            log.exception("mission %s failed", mission_id)
            error = f"{type(exc).__name__}: {exc}"[:1000]
        finally:
            # Clean up before publishing the terminal status so observers never see a
            # finished mission whose workspace still exists.
            if not settings.preserve_workspaces:
                shutil.rmtree(workspace, ignore_errors=True)
            config = self.store.mission_config(mission_id)
            if error:
                config["error"] = error
            self.store.update_mission(mission_id, status=final_status, config=config)
            self.store.finish_run(mission_id, final_status)
            log.info("mission %s finished: %s", mission_id, final_status)

    def _finalise(self, rt: MissionRuntime, events, workspace, executor):
        """Independent evaluation, abnormal-event log, episodes and prediction linkage."""
        mission_id, task = rt.mission_id, rt.task
        evaluation = IndependentEvaluator(self.store, executor).evaluate(
            mission_id, task, workspace, events
        )
        abnormal = detect_abnormal(events)
        index = {id(e): i for i, e in enumerate(events)}
        with self.store.connect() as c:
            for event in abnormal:
                c.execute(
                    "INSERT INTO abnormal_events (mission_id, task_id, step_index, event_type, "
                    "rule_version) VALUES (?,?,?,?,?)",
                    (
                        mission_id,
                        task.task_id,
                        event.step_index,
                        abnormal_type(events, index[id(event)]),
                        "1.0.0",
                    ),
                )
        episodes = build_episodes(
            events,
            evaluation,
            settings.recovery_horizon_steps,
            settings.prediction_offsets,
            task=task,
            data_provenance="REAL_GROQ" if rt.mode == "live" else "DEMO",
            dataset_version=settings.dataset_version,
            mission_max_steps=settings.max_steps,
        )
        for episode in episodes:
            self.store.add_episode(episode)
            runtime = self.store.query(
                "SELECT * FROM runtime_predictions WHERE mission_id=? AND step_index=? "
                "ORDER BY created_at DESC LIMIT 1",
                (mission_id, episode.prediction_step),
            )
            if runtime:
                rp = runtime[0]
                with self.store.connect() as c:
                    c.execute(
                        "INSERT INTO predictions (experiment_id, episode_id, model_id, "
                        "probability_escalation, predicted_outcome, threshold, feature_version) "
                        "VALUES (?,?,?,?,?,?,?)",
                        (
                            f"mission:{mission_id}",
                            episode.episode_id,
                            rp["model_id"] or RUNTIME_MODEL_VERSION,
                            rp["probability_escalation"],
                            rp["predicted_outcome"],
                            rp["threshold"],
                            rp["feature_version"],
                        ),
                    )
        return evaluation

    def recover_interrupted(self) -> None:
        """Missions that were active when the server stopped cannot resume their thread."""
        for row in self.store.query(
            "SELECT mission_id FROM missions WHERE status IN ('running','awaiting_user') "
            "AND mode != 'adapter'"
        ):
            self.store.update_mission(row["mission_id"], status="interrupted")
            self.store.finish_run(row["mission_id"], "interrupted")
        cutoff = datetime.now(UTC) - timedelta(hours=1)
        if settings.workspace_dir.exists():
            for path in settings.workspace_dir.iterdir():
                modified = datetime.fromtimestamp(path.stat().st_mtime, UTC)
                if path.is_dir() and modified < cutoff:
                    shutil.rmtree(path, ignore_errors=True)

    # ------------------------------------------------------------------ queries
    def detail(self, mission_id: str) -> dict:
        mission = self.store.mission(mission_id)
        if mission is None:
            raise NotFound("mission not found")
        q, args = self.store.query, (mission_id,)
        task = self.task(mission["task_id"])
        return {
            "mission": mission,
            "config": self.store.mission_config(mission_id),
            "task": task.model_dump(mode="json") if task else None,
            "events": q(
                "SELECT * FROM trajectory_events WHERE mission_id=? ORDER BY step_index, id", args
            ),
            "predictions": q(
                "SELECT * FROM predictions WHERE episode_id IN "
                "(SELECT episode_id FROM episodes WHERE mission_id=?)",
                args,
            ),
            "runtime_predictions": q(
                "SELECT * FROM runtime_predictions WHERE mission_id=? ORDER BY step_index", args
            ),
            "episodes": q(
                "SELECT * FROM episodes WHERE mission_id=? ORDER BY prediction_step", args
            ),
            "evaluations": q(
                "SELECT * FROM evaluations WHERE mission_id=? ORDER BY evaluation_timestamp DESC",
                args,
            ),
            "interventions": q(
                "SELECT * FROM interventions WHERE mission_id=? ORDER BY created_at", args
            ),
        }

    def delete(self, mission_id: str) -> None:
        row = self.store.mission(mission_id)
        if row is None:
            raise NotFound("mission not found")
        rt = self._runtimes.get(mission_id)
        if row["status"] in ACTIVE_STATUSES or (rt and rt.alive):
            raise MissionConflict("stop the mission before deleting it")
        self.store.delete_mission(mission_id)
        with self._lock:
            self._runtimes.pop(mission_id, None)

    def summary(self) -> dict:
        q = self.store.query

        def n(sql: str) -> int:
            return q(sql)[0]["n"]

        by_status = {
            r["status"]: r["n"]
            for r in q("SELECT status, COUNT(*) n FROM missions GROUP BY status")
        }
        by_mode = {
            r["mode"]: r["n"] for r in q("SELECT mode, COUNT(*) n FROM missions GROUP BY mode")
        }
        linked = q(
            "SELECT p.probability_escalation AS p, p.predicted_outcome AS predicted, e.target AS target "
            "FROM predictions p JOIN episodes e ON p.episode_id = e.episode_id "
            "WHERE e.target IN ('recovery','escalation')"
        )
        agree = sum(1 for r in linked if r["predicted"] == r["target"])
        brier = (
            sum((r["p"] - (r["target"] == "escalation")) ** 2 for r in linked) / len(linked)
            if linked
            else None
        )
        return {
            "missions": self.store.count("missions"),
            "running": by_status.get("running", 0),
            "completed": by_status.get("completed", 0),
            "by_status": by_status,
            "by_mode": by_mode,
            "interventions": self.store.count("interventions"),
            "evaluated": self.store.count("evaluations"),
            "evaluation_success": n("SELECT COUNT(*) n FROM evaluations WHERE success=1"),
            "recovery": n("SELECT COUNT(*) n FROM episodes WHERE target='recovery'"),
            "escalation": n("SELECT COUNT(*) n FROM episodes WHERE target='escalation'"),
            "unresolved": n("SELECT COUNT(*) n FROM episodes WHERE target='unresolved'"),
            "prediction_agreement": {
                "labelled": len(linked),
                "agree": agree,
                "disagree": len(linked) - agree,
                "brier": brier,
            },
        }
