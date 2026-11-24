"""SQLite persistence for missions, trajectories, predictions and research records."""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from .schemas import Episode, EvaluationResult, TrajectoryEvent

PROVENANCES = {"REAL_GROQ", "MOCK", "SYNTHETIC", "DEMO"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
    task_id TEXT PRIMARY KEY, task_family TEXT, difficulty TEXT,
    spec_json TEXT NOT NULL, version TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS benchmark_runs (
    mission_id TEXT PRIMARY KEY, task_id TEXT NOT NULL, provider TEXT, provider_model TEXT,
    execution_mode TEXT NOT NULL DEFAULT 'unknown', data_provenance TEXT NOT NULL DEFAULT 'MOCK',
    benchmark_version TEXT NOT NULL DEFAULT '1.0.0', started_at TEXT, finished_at TEXT,
    status TEXT, metadata_json TEXT
);
CREATE TABLE IF NOT EXISTS trajectory_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT, mission_id TEXT NOT NULL, task_id TEXT NOT NULL,
    timestamp TEXT NOT NULL, step_index INTEGER NOT NULL, phase TEXT NOT NULL,
    event_type TEXT NOT NULL, agent_action TEXT, tool_name TEXT, tool_input_metadata TEXT,
    tool_output_metadata TEXT, execution_latency_ms REAL, success INTEGER, error_code TEXT,
    observation TEXT, evidence_changes TEXT, state_context TEXT
);
CREATE TABLE IF NOT EXISTS abnormal_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT, mission_id TEXT, task_id TEXT, step_index INTEGER,
    event_type TEXT, rule_version TEXT
);
CREATE TABLE IF NOT EXISTS evaluations (
    evaluation_id TEXT PRIMARY KEY, mission_id TEXT, task_id TEXT, final_status TEXT,
    success INTEGER, failure_reason TEXT, tests_passed INTEGER, tests_failed INTEGER,
    timeout INTEGER, evaluation_timestamp TEXT
);
CREATE TABLE IF NOT EXISTS episodes (
    episode_id TEXT PRIMARY KEY, mission_id TEXT, task_id TEXT, abnormal_step INTEGER,
    prediction_step INTEGER, abnormal_event_timestamp TEXT, prediction_timestamp TEXT,
    observation_window_start TEXT, observation_window_end TEXT, phase TEXT, target TEXT,
    horizon_steps INTEGER, observation_steps INTEGER DEFAULT 0, mission_max_steps INTEGER DEFAULT 40,
    target_status TEXT DEFAULT 'UNRESOLVED', target_confidence TEXT DEFAULT 'censored',
    target_evaluation_id TEXT NOT NULL, target_definition_version TEXT DEFAULT '3.1.0',
    feature_version TEXT DEFAULT '2.3.0', dataset_version TEXT DEFAULT '1.0.0',
    data_provenance TEXT DEFAULT 'MOCK'
);
CREATE TABLE IF NOT EXISTS features (
    episode_id TEXT PRIMARY KEY, feature_version TEXT, values_json TEXT NOT NULL,
    feature_metadata_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS experiments (
    experiment_id TEXT PRIMARY KEY, manifest_json TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT, experiment_id TEXT, episode_id TEXT, model_id TEXT,
    probability_escalation REAL, predicted_outcome TEXT, threshold REAL, feature_version TEXT
);
CREATE TABLE IF NOT EXISTS metrics (
    experiment_id TEXT, model_id TEXT, metric TEXT, value REAL, metadata_json TEXT
);
CREATE TABLE IF NOT EXISTS missions (
    mission_id TEXT PRIMARY KEY, task_id TEXT NOT NULL, status TEXT NOT NULL, mode TEXT NOT NULL,
    policy TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT,
    configuration_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS interventions (
    intervention_id TEXT PRIMARY KEY, mission_id TEXT NOT NULL, action TEXT NOT NULL,
    status TEXT NOT NULL, created_at TEXT NOT NULL, reason TEXT
);
CREATE TABLE IF NOT EXISTS runtime_predictions (
    prediction_id TEXT PRIMARY KEY, mission_id TEXT NOT NULL, step_index INTEGER NOT NULL,
    probability_escalation REAL NOT NULL, predicted_outcome TEXT NOT NULL, threshold REAL NOT NULL,
    feature_version TEXT NOT NULL, created_at TEXT NOT NULL, reason_json TEXT,
    prediction_timestamp TEXT, prediction_horizon_steps INTEGER, model_id TEXT,
    feature_snapshot_json TEXT, evidence_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_mission ON trajectory_events(mission_id, step_index);
CREATE INDEX IF NOT EXISTS idx_episodes_mission ON episodes(mission_id);
CREATE INDEX IF NOT EXISTS idx_evaluations_mission ON evaluations(mission_id);
CREATE INDEX IF NOT EXISTS idx_interventions_mission ON interventions(mission_id);
CREATE INDEX IF NOT EXISTS idx_runtime_predictions_mission ON runtime_predictions(mission_id);
CREATE INDEX IF NOT EXISTS idx_missions_created ON missions(created_at);
"""

# Columns added after the first schema release; applied to existing databases on start-up.
_MIGRATIONS: dict[str, list[tuple[str, str, str | None]]] = {
    "benchmark_runs": [
        ("execution_mode", "TEXT", "'unknown'"),
        ("data_provenance", "TEXT", "'MOCK'"),
        ("benchmark_version", "TEXT", "'1.0.0'"),
    ],
    "episodes": [
        ("observation_steps", "INTEGER", "0"),
        ("mission_max_steps", "INTEGER", "40"),
        ("target_evaluation_id", "TEXT", "''"),
        ("abnormal_event_timestamp", "TEXT", None),
        ("prediction_timestamp", "TEXT", None),
        ("observation_window_start", "TEXT", None),
        ("observation_window_end", "TEXT", None),
        ("target_status", "TEXT", "'UNRESOLVED'"),
        ("target_definition_version", "TEXT", "'3.1.0'"),
        ("target_confidence", "TEXT", "'censored'"),
        ("feature_version", "TEXT", "'2.3.0'"),
        ("dataset_version", "TEXT", "'1.0.0'"),
        ("data_provenance", "TEXT", "'MOCK'"),
    ],
    "runtime_predictions": [
        ("prediction_timestamp", "TEXT", None),
        ("prediction_horizon_steps", "INTEGER", None),
        ("model_id", "TEXT", None),
        ("feature_snapshot_json", "TEXT", None),
        ("evidence_json", "TEXT", None),
    ],
}

# Tables holding per-mission records, used when deleting a mission.
_MISSION_TABLES = (
    "trajectory_events",
    "abnormal_events",
    "evaluations",
    "interventions",
    "runtime_predictions",
    "benchmark_runs",
)


def utc_now() -> str:
    """Current time as an ISO-8601 UTC timestamp."""
    return datetime.now(UTC).isoformat()


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value else None


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.init()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Open a connection, commit on success, roll back on error, always close."""
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 30000")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init(self) -> None:
        with self.connect() as c:
            c.execute("PRAGMA journal_mode = WAL")
            c.executescript(SCHEMA)
            self._migrate(c)

    @staticmethod
    def _migrate(c: sqlite3.Connection) -> None:
        for table, columns in _MIGRATIONS.items():
            existing = {row[1] for row in c.execute(f"PRAGMA table_info({table})")}
            for name, typ, default in columns:
                if name in existing:
                    continue
                suffix = f" NOT NULL DEFAULT {default}" if default is not None else ""
                c.execute(f"ALTER TABLE {table} ADD COLUMN {name} {typ}{suffix}")

    # ------------------------------------------------------------------ generic
    def query(self, sql: str, args: tuple = ()) -> list[dict]:
        with self.connect() as c:
            return [dict(r) for r in c.execute(sql, args).fetchall()]

    def count(self, table: str) -> int:
        return self.query(f"SELECT COUNT(*) AS n FROM {table}")[0]["n"]

    # ------------------------------------------------------------------ tasks / runs
    def add_task(self, spec) -> None:
        with self.connect() as c:
            c.execute(
                "INSERT OR REPLACE INTO tasks VALUES (?,?,?,?,?)",
                (
                    spec.task_id,
                    spec.task_family,
                    spec.difficulty,
                    spec.model_dump_json(),
                    spec.task_version,
                ),
            )

    def start_run(
        self,
        mission_id,
        task_id,
        provider,
        model,
        metadata=None,
        *,
        execution_mode="unknown",
        data_provenance="MOCK",
        benchmark_version="1.0.0",
    ) -> None:
        if data_provenance not in PROVENANCES:
            raise ValueError("invalid data provenance")
        with self.connect() as c:
            c.execute(
                "INSERT OR REPLACE INTO benchmark_runs VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    mission_id,
                    task_id,
                    provider,
                    model,
                    execution_mode,
                    data_provenance,
                    benchmark_version,
                    utc_now(),
                    None,
                    "running",
                    json.dumps(metadata or {}),
                ),
            )

    def finish_run(self, mission_id, status) -> None:
        with self.connect() as c:
            c.execute(
                "UPDATE benchmark_runs SET finished_at=?, status=? WHERE mission_id=?",
                (utc_now(), status, mission_id),
            )

    # ------------------------------------------------------------------ trajectory
    def add_event(self, e: TrajectoryEvent) -> None:
        with self.connect() as c:
            c.execute(
                """INSERT INTO trajectory_events
                (mission_id, task_id, timestamp, step_index, phase, event_type, agent_action,
                 tool_name, tool_input_metadata, tool_output_metadata, execution_latency_ms,
                 success, error_code, observation, evidence_changes, state_context)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    e.mission_id,
                    e.task_id,
                    e.timestamp.isoformat(),
                    e.step_index,
                    e.phase,
                    e.event_type,
                    e.agent_action,
                    e.tool_name,
                    json.dumps(e.tool_input_metadata),
                    json.dumps(e.tool_output_metadata),
                    e.execution_latency_ms,
                    None if e.success is None else int(e.success),
                    e.error_code,
                    e.observation,
                    json.dumps(e.evidence_changes),
                    json.dumps(e.state_context),
                ),
            )

    def events(self, mission_id: str) -> list[TrajectoryEvent]:
        """Load a mission trajectory as validated ``TrajectoryEvent`` objects."""
        rows = self.query(
            "SELECT * FROM trajectory_events WHERE mission_id=? ORDER BY step_index, id",
            (mission_id,),
        )
        return [_event_from_row(r) for r in rows]

    def add_evaluation(self, e: EvaluationResult) -> None:
        with self.connect() as c:
            c.execute(
                "INSERT OR REPLACE INTO evaluations VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    e.evaluation_id,
                    e.mission_id,
                    e.task_id,
                    e.final_status,
                    int(e.success),
                    e.failure_reason,
                    e.tests_passed,
                    e.tests_failed,
                    int(e.timeout),
                    e.evaluation_timestamp.isoformat(),
                ),
            )

    def add_episode(self, e: Episode) -> None:
        with self.connect() as c:
            c.execute(
                """INSERT OR REPLACE INTO episodes
                (episode_id, mission_id, task_id, abnormal_step, prediction_step,
                 abnormal_event_timestamp, prediction_timestamp, observation_window_start,
                 observation_window_end, phase, target, horizon_steps, observation_steps,
                 mission_max_steps, target_status, target_definition_version, target_confidence,
                 target_evaluation_id, feature_version, dataset_version, data_provenance)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    e.episode_id,
                    e.mission_id,
                    e.task_id,
                    e.abnormal_step,
                    e.prediction_step,
                    _iso(e.abnormal_event_timestamp),
                    _iso(e.prediction_timestamp),
                    _iso(e.observation_window_start),
                    _iso(e.observation_window_end),
                    e.phase,
                    e.target,
                    e.horizon_steps,
                    e.observation_steps,
                    e.mission_max_steps,
                    e.target_status,
                    e.target_definition_version,
                    e.target_confidence,
                    e.target_evaluation_id,
                    e.feature_version,
                    e.dataset_version,
                    e.data_provenance,
                ),
            )

    def add_features(self, episode_id, version, values, metadata) -> None:
        with self.connect() as c:
            c.execute(
                "INSERT OR REPLACE INTO features VALUES (?,?,?,?)",
                (episode_id, version, json.dumps(values), json.dumps(metadata)),
            )

    # ------------------------------------------------------------------ missions
    def create_mission(
        self, mission_id: str, task_id: str, status: str, mode: str, policy: str, config: dict
    ) -> None:
        with self.connect() as c:
            c.execute(
                """INSERT INTO missions
                (mission_id, task_id, status, mode, policy, created_at, updated_at,
                 configuration_json)
                VALUES (?,?,?,?,?,?,?,?)""",
                (
                    mission_id,
                    task_id,
                    status,
                    mode,
                    policy,
                    utc_now(),
                    None,
                    json.dumps(config, sort_keys=True),
                ),
            )

    def mission(self, mission_id: str) -> dict | None:
        rows = self.query("SELECT * FROM missions WHERE mission_id=?", (mission_id,))
        return rows[0] if rows else None

    def mission_config(self, mission_id: str) -> dict:
        row = self.mission(mission_id)
        return json.loads(row["configuration_json"] or "{}") if row else {}

    def list_missions(
        self, *, limit: int = 50, offset: int = 0, status: str | None = None
    ) -> list[dict]:
        sql = "SELECT * FROM missions"
        args: tuple = ()
        if status:
            sql += " WHERE status=?"
            args = (status,)
        sql += " ORDER BY created_at DESC LIMIT ? OFFSET ?"
        return self.query(sql, (*args, limit, offset))

    def update_mission(
        self,
        mission_id: str,
        *,
        status: str | None = None,
        policy: str | None = None,
        config: dict | None = None,
    ) -> None:
        assignments, args = ["updated_at=?"], [utc_now()]
        if status is not None:
            assignments.append("status=?")
            args.append(status)
        if policy is not None:
            assignments.append("policy=?")
            args.append(policy)
        if config is not None:
            assignments.append("configuration_json=?")
            args.append(json.dumps(config, sort_keys=True))
        with self.connect() as c:
            c.execute(
                f"UPDATE missions SET {', '.join(assignments)} WHERE mission_id=?",
                (*args, mission_id),
            )

    def delete_mission(self, mission_id: str) -> None:
        with self.connect() as c:
            episode_ids = [
                r[0]
                for r in c.execute(
                    "SELECT episode_id FROM episodes WHERE mission_id=?", (mission_id,)
                )
            ]
            for episode_id in episode_ids:
                c.execute("DELETE FROM features WHERE episode_id=?", (episode_id,))
                c.execute("DELETE FROM predictions WHERE episode_id=?", (episode_id,))
            c.execute("DELETE FROM episodes WHERE mission_id=?", (mission_id,))
            for table in _MISSION_TABLES:
                c.execute(f"DELETE FROM {table} WHERE mission_id=?", (mission_id,))
            c.execute("DELETE FROM missions WHERE mission_id=?", (mission_id,))

    def add_intervention(
        self, mission_id: str, action: str, status: str, reason: str | None = None
    ) -> str:
        intervention_id = str(uuid.uuid4())
        with self.connect() as c:
            c.execute(
                """INSERT INTO interventions
                (intervention_id, mission_id, action, status, created_at, reason)
                VALUES (?,?,?,?,?,?)""",
                (intervention_id, mission_id, action, status, utc_now(), reason),
            )
        return intervention_id

    def add_runtime_prediction(
        self,
        mission_id: str,
        step_index: int,
        result: dict,
        *,
        prediction_timestamp: datetime,
        horizon_steps: int,
        features: dict,
        evidence: dict,
    ) -> str:
        prediction_id = str(uuid.uuid4())
        with self.connect() as c:
            c.execute(
                """INSERT INTO runtime_predictions
                (prediction_id, mission_id, step_index, probability_escalation, predicted_outcome,
                 threshold, feature_version, created_at, reason_json, prediction_timestamp,
                 prediction_horizon_steps, model_id, feature_snapshot_json, evidence_json)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    prediction_id,
                    mission_id,
                    step_index,
                    result["probability_escalation"],
                    result["predicted_outcome"],
                    result["threshold"],
                    result["feature_version"],
                    utc_now(),
                    json.dumps(evidence),
                    prediction_timestamp.isoformat(),
                    horizon_steps,
                    result["model_id"],
                    json.dumps(features, sort_keys=True),
                    json.dumps(evidence, sort_keys=True),
                ),
            )
        return prediction_id


def _event_from_row(row: dict) -> TrajectoryEvent:
    def _json(value):
        try:
            return json.loads(value) if value else {}
        except (TypeError, ValueError):
            return {}

    return TrajectoryEvent(
        mission_id=row["mission_id"],
        task_id=row["task_id"],
        timestamp=row["timestamp"],
        step_index=row["step_index"],
        phase=row["phase"],
        event_type=row["event_type"],
        agent_action=row["agent_action"],
        tool_name=row["tool_name"],
        tool_input_metadata=_json(row.get("tool_input_metadata")),
        tool_output_metadata=_json(row.get("tool_output_metadata")),
        execution_latency_ms=row["execution_latency_ms"],
        success=None if row["success"] is None else bool(row["success"]),
        error_code=row["error_code"],
        observation=row["observation"],
        evidence_changes=_json(row.get("evidence_changes")),
        state_context=_json(row.get("state_context")),
    )
