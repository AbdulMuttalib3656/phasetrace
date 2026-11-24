from __future__ import annotations

import json
import shutil
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from .abnormal import detect_abnormal
from .benchmark import _prepare, load_tasks
from .config import settings
from .episodes import build_episodes
from .evaluator import IndependentEvaluator
from .execution import get_executor
from .features import extract_features, phase_baseline
from .models import RUNTIME_MODEL_VERSION, runtime_predict
from .providers import GroqProvider
from .schemas import Episode, TaskSpec, TrajectoryEvent

POLICIES = {"CONTINUE", "CHANGE_STRATEGY", "ASK_USER", "STOP"}

# Deterministic, real tool-driven demo repairs. This is not prerecorded telemetry:
# each action is executed against a fresh task workspace and then independently evaluated.
FIXES = {
    "PYFIX-001": (
        "solution.py",
        """def normalize_name(name):\n    return name.strip().lower()\n""",
    ),
    "PYFIX-002": (
        "pipeline.py",
        """def moving_total(values, width=2):\n    return [sum(values[i:i+width]) for i in range(len(values)-width+1)]\n""",
    ),
    "PYFIX-003": (
        "validator.py",
        """def validate_age(age):\n    if not isinstance(age, int): return False\n    return age >= 18\n""",
    ),
    "PYFIX-004": (
        "parser.py",
        """def parse_lines(text):\n    return [line.split('=',1) for line in text.splitlines() if '=' in line]\n""",
    ),
    "API-001": (
        "api_helper.py",
        """def status_for_code(code):\n    return {200:"ok", 404:"not_found", 500:"error"}.get(code,"unknown")\n""",
    ),
    "API-002": (
        "response.py",
        """def public_response(record):\n    return {k:v for k,v in record.items() if not k.startswith("_")}\n""",
    ),
    "DATA-001": (
        "transform.py",
        """def clean(values):\n    return [int(v.strip()) for v in values]\n""",
    ),
    "DATA-002": (
        "aggregate.py",
        """def total(values):\n    return sum(v for v in values if v is not None)\n""",
    ),
    "CONFIG-001": (
        "config_loader.py",
        """def load_config(values):\n    out = dict(values)\n    out.setdefault('timeout', 30)\n    return out\n""",
    ),
    "TEXT-001": (
        "normalize.py",
        """def normalize_text(value):\n    import re\n    return re.sub(r"\\s+", " ", value).strip()\n""",
    ),
}


@dataclass
class MissionRuntime:
    mission_id: str
    task: TaskSpec
    policy: str
    mode: str
    status: str = "created"
    intervention: str | None = None
    thread: threading.Thread | None = None
    waiting_for_approval: bool = False
    approval_event: threading.Event = None
    workspace: Path | None = None
    stop_requested: bool = False
    resume_requested: bool = False
    last_step: int = -1
    abnormal_step: int | None = None
    prediction_recorded: bool = False
    confidence_threshold: float = 0.65
    user_response: str | None = None


class ProductManager:
    def __init__(self, store):
        self.store = store
        self._runtimes: dict[str, MissionRuntime] = {}
        self._lock = threading.Lock()

    def tasks(self):
        return load_tasks()

    def task(self, task_id):
        return next((t for t in self.tasks() if t.task_id == task_id), None)

    def match_task_from_text(self, text: str) -> TaskSpec | None:
        if not text:
            return None
        cleaned = text.strip().lower()
        all_tasks = self.tasks()
        # 1. Exact or prefix task_id match
        for t in all_tasks:
            if t.task_id.lower() == cleaned or cleaned.startswith(t.task_id.lower()):
                return t

        keywords = {
            "PYFIX-001": [
                "normalize",
                "name",
                "lower",
                "strip",
                "pyfix-001",
                "normalization",
                "failing test",
            ],
            "PYFIX-002": ["moving", "total", "window", "rolling", "pipeline", "width"],
            "PYFIX-003": ["validate", "age", "adult", "validator", "boolean", "check age"],
            "PYFIX-004": ["parse", "lines", "split", "parser", "key=value", "kv"],
            "API-001": [
                "api",
                "status",
                "status_for_code",
                "404",
                "200",
                "500",
                "helper",
                "status helper",
                "endpoint",
            ],
            "API-002": ["response", "private", "public_response", "record", "prefix", "filter"],
            "CONFIG-001": [
                "config",
                "loader",
                "deploy",
                "deployment",
                "timeout",
                "default",
                "load_config",
            ],
            "DATA-001": ["clean", "values", "integer", "convert", "transform", "data clean"],
            "DATA-002": ["aggregate", "sum", "total", "null", "none", "aggregation"],
            "TEXT-001": ["normalize_text", "whitespace", "regex", "spacing", "clean text"],
        }
        best_task = None
        best_score = 0
        for t in all_tasks:
            score = 0
            for kw in keywords.get(t.task_id, []):
                if kw in cleaned:
                    score += 3
            for word in t.description.lower().split():
                if len(word) > 3 and word in cleaned:
                    score += 1
            if t.task_family.lower() in cleaned:
                score += 2
            if score > best_score:
                best_score = score
                best_task = t

        if best_score >= 2:
            return best_task

        # Semantic intent fallbacks for primary scenarios
        if "test" in cleaned or "fail" in cleaned or "fix" in cleaned:
            return next((t for t in all_tasks if t.task_id == "PYFIX-001"), None)
        if "api" in cleaned or "debug" in cleaned:
            return next((t for t in all_tasks if t.task_id == "API-001"), None)
        if "deploy" in cleaned or "config" in cleaned or "infra" in cleaned:
            return next((t for t in all_tasks if t.task_id == "CONFIG-001"), None)
        return None

    def create(
        self,
        task_id: str | None = None,
        *,
        mission_text: str | None = None,
        mode="demo",
        policy="CHANGE_STRATEGY",
        confidence_threshold=0.65,
    ):
        task = None
        if task_id:
            task = self.task(task_id)
            if not task and not mission_text:
                task = self.match_task_from_text(task_id)
        if not task and mission_text:
            task = self.match_task_from_text(mission_text)
        if not task:
            raise ValueError(
                "Unknown task or unsupported mission description. PHASETRACE executes supported benchmark tasks (e.g. PYFIX-001, API-001, CONFIG-001). Please choose a supported task or describe a related scenario."
            )
        policy = policy.upper()
        if policy not in POLICIES:
            raise ValueError("invalid intervention policy")
        mission_id = str(uuid.uuid4())
        cfg = {
            "mode": mode,
            "policy": policy,
            "confidence_threshold": confidence_threshold,
            "provider": ("groq" if mode == "live" else "mock"),
            "executor": settings.executor,
            "recovery_horizon_steps": settings.recovery_horizon_steps,
            "prediction_offsets": list(settings.prediction_offsets),
            "mission_prompt": mission_text or task.description,
            "bound_task_id": task.task_id,
        }
        with self.store.connect() as c:
            c.execute(
                "INSERT OR REPLACE INTO missions (mission_id,task_id,status,mode,policy,created_at,configuration_json) VALUES (?,?,?,?,?,?,?)",
                (
                    mission_id,
                    task.task_id,
                    "created",
                    mode,
                    policy,
                    time.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    json.dumps(cfg, sort_keys=True),
                ),
            )
        rt = MissionRuntime(mission_id, task, policy, mode, approval_event=threading.Event())
        rt.confidence_threshold = confidence_threshold
        with self._lock:
            self._runtimes[mission_id] = rt
        return self.detail(mission_id)

    def start(self, mission_id):
        rt = self._runtimes.get(mission_id)
        if not rt:
            row = self.store.query("SELECT * FROM missions WHERE mission_id=?", (mission_id,))
            if not row:
                raise KeyError("mission not found")
            task = self.task(row[0]["task_id"])
            rt = MissionRuntime(
                mission_id, task, row[0]["policy"], row[0]["mode"], approval_event=threading.Event()
            )
            self._runtimes[mission_id] = rt
            try:
                rt.confidence_threshold = float(
                    json.loads(row[0]["configuration_json"]).get("confidence_threshold", 0.65)
                )
            except Exception:
                pass
        if rt.thread and rt.thread.is_alive():
            return self.detail(mission_id)
        rt.status = "running"
        self._update_status(mission_id, "running")
        rt.thread = threading.Thread(target=self._execute, args=(rt,), daemon=True)
        rt.thread.start()
        return self.detail(mission_id)

    def _update_status(self, mission_id, status):
        with self.store.connect() as c:
            c.execute(
                "UPDATE missions SET status=?,updated_at=? WHERE mission_id=?",
                (status, time.strftime("%Y-%m-%dT%H:%M:%SZ"), mission_id),
            )

    def intervene(self, mission_id, action, approved=False, user_input=None):
        action = action.upper()
        if action not in POLICIES:
            raise ValueError("invalid intervention")
        row = self.store.query("SELECT * FROM missions WHERE mission_id=?", (mission_id,))
        if not row:
            raise KeyError("mission not found")
        rt = self._runtimes.get(mission_id)
        current = row[0]["status"]

        if action == "ASK_USER" and not approved:
            with self.store.connect() as c:
                c.execute(
                    "INSERT INTO interventions (intervention_id,mission_id,action,status,created_at,reason) VALUES (?,?,?,?,?,?)",
                    (
                        str(uuid.uuid4()),
                        mission_id,
                        action,
                        "pending",
                        time.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "user_input_required",
                    ),
                )
                c.execute(
                    "UPDATE missions SET status=?,updated_at=?,policy=? WHERE mission_id=?",
                    ("awaiting_user", time.strftime("%Y-%m-%dT%H:%M:%SZ"), action, mission_id),
                )
            if rt:
                rt.waiting_for_approval = True
                rt.intervention = action
            return self.detail(mission_id)

        intervention_status = "applied" if (approved or action != "ASK_USER") else "pending"
        with self.store.connect() as c:
            c.execute(
                "INSERT INTO interventions (intervention_id,mission_id,action,status,created_at,reason) VALUES (?,?,?,?,?,?)",
                (
                    str(uuid.uuid4()),
                    mission_id,
                    action,
                    intervention_status,
                    time.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "user_or_policy_request",
                ),
            )

        was_alive = bool(rt and rt.thread and rt.thread.is_alive())

        if rt:
            # ASK_USER approval is a resume signal; keep the recorded action as ASK_USER,
            # while the runtime control path resumes as CONTINUE.
            rt.intervention = "CONTINUE" if action == "ASK_USER" and approved else action
            if action == "ASK_USER" and approved and user_input:
                rt.user_response = user_input.strip()[:4000]
            rt.waiting_for_approval = False
            if action == "STOP":
                rt.stop_requested = True
                rt.resume_requested = False
            elif action in {"CONTINUE", "CHANGE_STRATEGY"}:
                rt.stop_requested = False
                rt.resume_requested = True

            if approved and rt.approval_event:
                rt.approval_event.set()

        if action == "STOP":
            self._update_status(mission_id, "stopped")
            try:
                self.store.finish_run(mission_id, "stopped")
            except Exception:
                pass
        elif action == "ASK_USER" and approved:
            self._update_status(mission_id, "running")
            if was_alive and rt.mode == "demo":
                # Demo execution resumed; wait for completion in this thread
                rt.thread.join(timeout=max(30, rt.task.timeout_seconds))
            elif not was_alive and rt:
                if rt.mode == "demo":
                    self._execute(rt)
                else:
                    rt.thread = threading.Thread(target=self._execute, args=(rt,), daemon=True)
                    rt.thread.start()
        elif action in {"CONTINUE", "CHANGE_STRATEGY"}:
            self._update_status(mission_id, "running")
            if current == "awaiting_user" and rt and not was_alive:
                rt.thread = threading.Thread(target=self._execute, args=(rt,), daemon=True)
                rt.thread.start()
        return self.detail(mission_id)

    def _emit(
        self,
        mission_id,
        task,
        step,
        phase,
        event_type,
        *,
        tool=None,
        success=None,
        observation=None,
        action=None,
        error=None,
    ):
        e = TrajectoryEvent(
            mission_id=mission_id,
            task_id=task.task_id,
            step_index=step,
            phase=phase,
            event_type=event_type,
            agent_action=action,
            tool_name=tool,
            success=success,
            observation=observation,
            error_code=error,
        )
        self.store.add_event(e)
        return e

    def _record_runtime_prediction(
        self, mission_id, task, events, abnormal_step, prediction_step, threshold
    ):
        visible = [e for e in events if e.step_index <= prediction_step]
        if not visible:
            return None
        pred_event = max(visible, key=lambda e: (e.step_index, e.timestamp))
        ep = Episode(
            episode_id=str(uuid.uuid4()),
            mission_id=mission_id,
            task_id=task.task_id,
            abnormal_step=abnormal_step,
            prediction_step=prediction_step,
            abnormal_event_timestamp=next(
                (e.timestamp for e in visible if e.step_index == abnormal_step), None
            ),
            prediction_timestamp=pred_event.timestamp,
            phase=pred_event.phase,
            target="unresolved",
            horizon_steps=settings.recovery_horizon_steps,
            observation_steps=max(0, prediction_step - abnormal_step),
            mission_max_steps=settings.max_steps,
        )
        baseline = [
            e
            for e in visible
            if e.step_index < abnormal_step and e.execution_latency_ms is not None
        ]
        baseline_meta = phase_baseline(
            baseline, ep.phase, ep.prediction_timestamp, ep.prediction_step
        )
        features = extract_features(
            visible, ep, baseline_events=baseline, baseline_meta=baseline_meta
        )
        result = runtime_predict(features, threshold)
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ")
        evidence = {
            "abnormal_event_step": abnormal_step,
            "prediction_step": prediction_step,
            "signals": {
                "recent_error_rate": features.get("recent_error_rate", 0.0),
                "recent_success_rate": features.get("recent_success_rate", 0.0),
                "repeated_tool_rate": features.get("repeated_tool_rate", 0.0),
                "post_event_error_trend": features.get("post_event_error_trend", 0.0),
                "post_event_success_trend": features.get("post_event_success_trend", 0.0),
                "repair_attempts": features.get("post_event_repair_attempts", 0),
                "phase": features.get("phase"),
            },
            "prediction_scope": f"events_at_or_before_step_{prediction_step}",
            "future_events_excluded": True,
        }
        with self.store.connect() as c:
            c.execute(
                """INSERT INTO runtime_predictions
                (prediction_id,mission_id,step_index,probability_escalation,predicted_outcome,threshold,feature_version,created_at,reason_json,
                 prediction_timestamp,prediction_horizon_steps,model_id,feature_snapshot_json,evidence_json)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    str(uuid.uuid4()),
                    mission_id,
                    prediction_step,
                    result["probability_escalation"],
                    result["predicted_outcome"],
                    result["threshold"],
                    result["feature_version"],
                    now,
                    json.dumps(evidence),
                    pred_event.timestamp.isoformat(),
                    settings.recovery_horizon_steps,
                    result["model_id"],
                    json.dumps(features, sort_keys=True),
                    json.dumps(evidence, sort_keys=True),
                ),
            )
        return result, features, evidence

    def _execute(self, rt: MissionRuntime):
        mission, task = rt.mission_id, rt.task
        workspace = rt.workspace or _prepare(rt.task)
        rt.workspace = workspace
        executor = get_executor(settings.executor if rt.mode == "live" else "local")
        events = []
        provider = GroqProvider() if rt.mode == "live" else None
        try:
            # Demo mode executes the same tools and evaluator as the benchmark, with a deterministic recovery path.
            if rt.mode == "live":
                # Product-native Groq loop: same constrained tools and evaluator boundary,
                # but the product owns the mission ID and intervention checkpoints.

                from .agent import SYSTEM_PROMPT_VERSION, AgentRunner

                meta = {
                    "product": True,
                    "mode": "live",
                    "protocol_version": "1.0.0",
                    "system_prompt_version": SYSTEM_PROMPT_VERSION,
                    "task_version": task.task_version,
                    "benchmark_version": settings.benchmark_version,
                    "target_definition_version": settings.target_definition_version,
                    "feature_version": settings.feature_version,
                    "dataset_version": settings.dataset_version,
                    "recovery_horizon_steps": settings.recovery_horizon_steps,
                    "prediction_offsets": list(settings.prediction_offsets),
                    "execution_mode": "docker" if executor.is_isolated else "local",
                    "docker_image": getattr(executor, "image", None),
                    "provider": "GroqProvider",
                    "provider_model": provider.model,
                    "temperature": settings.temperature,
                    "max_tokens": settings.max_tokens,
                }
                self.store.start_run(
                    mission,
                    task.task_id,
                    "GroqProvider",
                    provider.model,
                    meta,
                    execution_mode="docker" if executor.is_isolated else "local",
                    data_provenance="REAL_GROQ",
                    benchmark_version=settings.benchmark_version,
                )
                parser = AgentRunner(provider, self.store, workspace, executor=executor)
                context = f"Task: {task.description}\nSuccess criteria: {task.success_criteria}\nUse only the supplied tools. Return JSON with action, tool, arguments, rationale."
                abnormal_seen = False
                for step in range(settings.max_steps):
                    if rt.stop_requested:
                        return
                    try:
                        action = parser.decide(context)
                        tool = action.get("tool")
                        args = action.get("arguments", {})
                        if tool not in task.allowed_tools:
                            raise PermissionError(f"tool not allowed for task: {tool}")
                        result = executor.execute(
                            workspace, tool, args, min(30, task.timeout_seconds)
                        )
                        ok = (
                            result.get("returncode", 0) == 0
                            if tool in {"run_command", "run_tests"}
                            else "error" not in result
                        )
                        et = (
                            "test_failure"
                            if tool in {"run_command", "run_tests"} and not ok
                            else "test_run"
                            if tool == "run_tests"
                            else "tool_error"
                            if not ok
                            else "tool_call"
                        )
                        self._emit(
                            mission,
                            task,
                            step,
                            "RECOVERY" if abnormal_seen else "EXECUTION",
                            et,
                            tool=tool,
                            success=ok,
                            observation=json.dumps(result)[:10000],
                            action=action.get("action"),
                            error=None if ok else "TOOL_FAILURE",
                        )
                        events.append(self.store_event_last(mission))
                        context += "\nLast result: " + json.dumps(result)[:10000]
                        if not ok and not abnormal_seen:
                            abnormal_seen = True
                            self._emit(
                                mission,
                                task,
                                step + 1,
                                "RECOVERY",
                                "intervention_recommendation",
                                success=True,
                                observation="Abnormal execution detected; reliability assessment frozen at this prediction point.",
                                action=rt.policy,
                            )
                            events.append(self.store_event_last(mission))
                            self._record_runtime_prediction(
                                mission,
                                task,
                                events,
                                step,
                                step,
                                rt.confidence_threshold
                                if hasattr(rt, "confidence_threshold")
                                else 0.65,
                            )
                            if rt.policy == "STOP":
                                self.intervene(mission, "STOP", approved=True)
                                break
                            if rt.policy == "ASK_USER":
                                rt.waiting_for_approval = True
                                self._update_status(mission, "awaiting_user")
                                if rt.approval_event:
                                    rt.approval_event.wait()
                                if rt.waiting_for_approval:
                                    return
                                if rt.user_response:
                                    context += "\nUser guidance: " + rt.user_response
                                    rt.user_response = None
                            else:
                                self.intervene(mission, rt.policy, approved=True)
                            context += (
                                "\nPHASETRACE intervention: use a materially different recovery strategy and verify the result."
                                if rt.intervention == "CHANGE_STRATEGY"
                                else "\nPHASETRACE intervention: continue carefully and verify the result."
                            )
                        if tool == "run_tests" and ok and abnormal_seen:
                            break
                    except Exception as ex:
                        abnormal_seen = True
                        self._emit(
                            mission,
                            task,
                            step,
                            "RECOVERY",
                            "tool_error",
                            success=False,
                            observation=str(ex),
                            error=type(ex).__name__,
                        )
                        events.append(self.store_event_last(mission))
                        context += (
                            "\nThe previous action failed. Recover with a different approach."
                        )
                if rt.stop_requested or rt.waiting_for_approval:
                    return
                # final status is committed after independent evaluation
            else:
                # Register a product execution record with the same provenance contract.
                meta = {
                    "product": True,
                    "mode": "demo",
                    "protocol_version": "1.0.0",
                    "task_version": task.task_version,
                    "benchmark_version": settings.benchmark_version,
                    "target_definition_version": settings.target_definition_version,
                    "feature_version": settings.feature_version,
                    "dataset_version": settings.dataset_version,
                    "recovery_horizon_steps": settings.recovery_horizon_steps,
                    "prediction_offsets": list(settings.prediction_offsets),
                    "execution_mode": "local",
                }
                self.store.start_run(
                    mission,
                    task.task_id,
                    "DemoProvider",
                    "demo",
                    meta,
                    execution_mode="local",
                    data_provenance="DEMO",
                    benchmark_version=settings.benchmark_version,
                )
                if rt.stop_requested:
                    return
                self._emit(
                    mission, task, 0, "PLANNING", "agent_start", observation=task.description
                )
                events.append(self.store_event_last(mission))
                self._emit(
                    mission,
                    task,
                    1,
                    "EXECUTION",
                    "tool_call",
                    tool="list_files",
                    success=True,
                    observation=json.dumps(executor.execute(workspace, "list_files", {}, 10)),
                    action="inspect",
                )
                events.append(self.store_event_last(mission))
                artifact, _ = FIXES.get(
                    task.task_id,
                    (task.expected_artifacts[0] if task.expected_artifacts else "solution.py", ""),
                )
                self._emit(
                    mission,
                    task,
                    2,
                    "EXECUTION",
                    "tool_call",
                    tool="read_file",
                    success=True,
                    observation=executor.execute(
                        workspace, "read_file", {"path": artifact}, 10
                    ).get("content", ""),
                    action="inspect",
                )
                events.append(self.store_event_last(mission))
                # Force a genuine failed test before recovery to demonstrate T0.
                failed = executor.execute(workspace, "run_tests", {}, 30)
                self._emit(
                    mission,
                    task,
                    3,
                    "VERIFICATION",
                    "test_failure",
                    tool="run_tests",
                    success=False,
                    observation=json.dumps(failed)[:10000],
                    error="TEST_FAILURE",
                    action="verify",
                )
                events.append(self.store_event_last(mission))
                self._emit(
                    mission,
                    task,
                    4,
                    "RECOVERY",
                    "intervention_recommendation",
                    success=True,
                    observation="Abnormal test failure detected; recovery trajectory is deteriorating.",
                    action="CHANGE_STRATEGY",
                )
                events.append(self.store_event_last(mission))
                self._record_runtime_prediction(
                    mission,
                    task,
                    events,
                    3,
                    4,
                    rt.confidence_threshold if hasattr(rt, "confidence_threshold") else 0.65,
                )
                if rt.policy == "STOP":
                    self.intervene(mission, "STOP", approved=True)
                    return
                if rt.policy == "ASK_USER":
                    rt.waiting_for_approval = True
                    self._update_status(mission, "awaiting_user")
                    if rt.approval_event:
                        rt.approval_event.wait()
                    if rt.waiting_for_approval:
                        return
                    if rt.intervention not in {"CONTINUE", "CHANGE_STRATEGY"}:
                        return
                else:
                    self.intervene(mission, rt.policy, approved=True)
                if not FIXES.get(task.task_id):
                    raise RuntimeError("No deterministic demo repair for task")
                executor.execute(
                    workspace,
                    "write_file",
                    {"path": artifact, "content": FIXES[task.task_id][1]},
                    20,
                )
                self._emit(
                    mission,
                    task,
                    5,
                    "RECOVERY",
                    "tool_call",
                    tool="write_file",
                    success=True,
                    observation=f"Repaired {artifact}",
                    action="change_strategy",
                )
                events.append(self.store_event_last(mission))
                good = executor.execute(workspace, "run_tests", {}, 30)
                self._emit(
                    mission,
                    task,
                    6,
                    "VERIFICATION",
                    "test_run",
                    tool="run_tests",
                    success=good.get("returncode") == 0,
                    observation=json.dumps(good)[:10000],
                    action="verify",
                )
                events.append(self.store_event_last(mission))
                if rt.stop_requested or rt.waiting_for_approval:
                    return
            evaluation = IndependentEvaluator(self.store, executor).evaluate(
                mission, task, workspace, events
            )
            abnormal = detect_abnormal(events)
            for ae in abnormal:
                with self.store.connect() as c:
                    c.execute(
                        "INSERT INTO abnormal_events (mission_id,task_id,step_index,event_type,rule_version) VALUES (?,?,?,?,?)",
                        (mission, task.task_id, ae.step_index, "test_failure", "1.0.0"),
                    )
            eps = build_episodes(
                events,
                evaluation,
                settings.recovery_horizon_steps,
                settings.prediction_offsets,
                task=task,
                data_provenance="DEMO" if rt.mode == "demo" else "REAL_GROQ",
                dataset_version=settings.dataset_version,
                mission_max_steps=settings.max_steps,
            )
            for ep in eps:
                self.store.add_episode(ep)
                runtime = self.store.query(
                    "SELECT * FROM runtime_predictions WHERE mission_id=? AND step_index=? ORDER BY created_at DESC LIMIT 1",
                    (mission, ep.prediction_step),
                )
                if runtime:
                    rp = runtime[0]
                    with self.store.connect() as c:
                        c.execute(
                            "INSERT INTO predictions (experiment_id,episode_id,model_id,probability_escalation,predicted_outcome,threshold,feature_version) VALUES (?,?,?,?,?,?,?)",
                            (
                                f"mission:{mission}",
                                ep.episode_id,
                                rp["model_id"] or RUNTIME_MODEL_VERSION,
                                rp["probability_escalation"],
                                rp["predicted_outcome"],
                                rp["threshold"],
                                rp["feature_version"],
                            ),
                        )
            if not rt.stop_requested and not rt.waiting_for_approval:
                final_status = "completed" if evaluation.success else "failed"
                self._update_status(mission, final_status)
                self.store.finish_run(mission, final_status)
        except Exception:
            if not rt.stop_requested and not rt.waiting_for_approval:
                self._update_status(mission, "failed")
                try:
                    self.store.finish_run(mission, "failed")
                except Exception:
                    pass
        finally:
            status = self.store.query("SELECT status FROM missions WHERE mission_id=?", (mission,))
            if (
                status
                and status[0]["status"] not in {"awaiting_user", "paused", "running"}
                and workspace.exists()
            ):
                shutil.rmtree(workspace, ignore_errors=True)

    def store_event_last(self, mission):
        row = self.store.query(
            "SELECT * FROM trajectory_events WHERE mission_id=? ORDER BY id DESC LIMIT 1",
            (mission,),
        )[0]
        return TrajectoryEvent(
            mission_id=row["mission_id"],
            task_id=row["task_id"],
            timestamp=row["timestamp"],
            step_index=row["step_index"],
            phase=row["phase"],
            event_type=row["event_type"],
            agent_action=row["agent_action"],
            tool_name=row["tool_name"],
            success=None if row["success"] is None else bool(row["success"]),
            error_code=row["error_code"],
            observation=row["observation"],
        )

    def detail(self, mission_id):
        rows = self.store.query("SELECT * FROM missions WHERE mission_id=?", (mission_id,))
        if not rows:
            raise KeyError("mission not found")
        m = rows[0]
        return {
            "mission": m,
            "events": self.store.query(
                "SELECT * FROM trajectory_events WHERE mission_id=? ORDER BY step_index,id",
                (mission_id,),
            ),
            "predictions": self.store.query(
                "SELECT * FROM predictions WHERE episode_id IN (SELECT episode_id FROM episodes WHERE mission_id=?)",
                (mission_id,),
            ),
            "runtime_predictions": self.store.query(
                "SELECT * FROM runtime_predictions WHERE mission_id=? ORDER BY step_index",
                (mission_id,),
            ),
            "episodes": self.store.query(
                "SELECT * FROM episodes WHERE mission_id=? ORDER BY prediction_step", (mission_id,)
            ),
            "evaluations": self.store.query(
                "SELECT * FROM evaluations WHERE mission_id=? ORDER BY evaluation_timestamp DESC",
                (mission_id,),
            ),
            "interventions": self.store.query(
                "SELECT * FROM interventions WHERE mission_id=? ORDER BY created_at", (mission_id,)
            ),
        }

    def summary(self):
        return {
            "missions": self.store.count("missions"),
            "running": self.store.query("SELECT COUNT(*) n FROM missions WHERE status='running'")[
                0
            ]["n"],
            "completed": self.store.query(
                "SELECT COUNT(*) n FROM missions WHERE status='completed'"
            )[0]["n"],
            "interventions": self.store.count("interventions"),
            "evaluated": self.store.count("evaluations"),
            "recovery": self.store.query("SELECT COUNT(*) n FROM episodes WHERE target='recovery'")[
                0
            ]["n"],
            "escalation": self.store.query(
                "SELECT COUNT(*) n FROM episodes WHERE target='escalation'"
            )[0]["n"],
            "unresolved": self.store.query(
                "SELECT COUNT(*) n FROM episodes WHERE target='unresolved'"
            )[0]["n"],
        }
