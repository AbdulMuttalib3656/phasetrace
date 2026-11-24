from __future__ import annotations

import json
import sqlite3
from datetime import UTC
from pathlib import Path

from .schemas import Episode, EvaluationResult, TrajectoryEvent

SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (task_id TEXT PRIMARY KEY, task_family TEXT, difficulty TEXT, spec_json TEXT NOT NULL, version TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS benchmark_runs (mission_id TEXT PRIMARY KEY, task_id TEXT NOT NULL, provider TEXT, provider_model TEXT, execution_mode TEXT NOT NULL DEFAULT 'unknown', data_provenance TEXT NOT NULL DEFAULT 'MOCK', benchmark_version TEXT NOT NULL DEFAULT '1.0.0', started_at TEXT, finished_at TEXT, status TEXT, metadata_json TEXT);
CREATE TABLE IF NOT EXISTS trajectory_events (id INTEGER PRIMARY KEY AUTOINCREMENT, mission_id TEXT NOT NULL, task_id TEXT NOT NULL, timestamp TEXT NOT NULL, step_index INTEGER NOT NULL, phase TEXT NOT NULL, event_type TEXT NOT NULL, agent_action TEXT, tool_name TEXT, tool_input_metadata TEXT, tool_output_metadata TEXT, execution_latency_ms REAL, success INTEGER, error_code TEXT, observation TEXT, evidence_changes TEXT, state_context TEXT);
CREATE TABLE IF NOT EXISTS abnormal_events (id INTEGER PRIMARY KEY AUTOINCREMENT, mission_id TEXT, task_id TEXT, step_index INTEGER, event_type TEXT, rule_version TEXT);
CREATE TABLE IF NOT EXISTS evaluations (evaluation_id TEXT PRIMARY KEY, mission_id TEXT, task_id TEXT, final_status TEXT, success INTEGER, failure_reason TEXT, tests_passed INTEGER, tests_failed INTEGER, timeout INTEGER, evaluation_timestamp TEXT);
CREATE TABLE IF NOT EXISTS episodes (episode_id TEXT PRIMARY KEY, mission_id TEXT, task_id TEXT, abnormal_step INTEGER, prediction_step INTEGER, abnormal_event_timestamp TEXT, prediction_timestamp TEXT, observation_window_start TEXT, observation_window_end TEXT, phase TEXT, target TEXT, horizon_steps INTEGER, observation_steps INTEGER DEFAULT 0, mission_max_steps INTEGER DEFAULT 40, target_status TEXT DEFAULT 'UNRESOLVED', target_confidence TEXT DEFAULT 'censored', target_evaluation_id TEXT NOT NULL, target_definition_version TEXT DEFAULT '3.1.0', feature_version TEXT DEFAULT '2.3.0', dataset_version TEXT DEFAULT '1.0.0', data_provenance TEXT DEFAULT 'MOCK');
CREATE TABLE IF NOT EXISTS features (episode_id TEXT PRIMARY KEY, feature_version TEXT, values_json TEXT NOT NULL, feature_metadata_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS experiments (experiment_id TEXT PRIMARY KEY, manifest_json TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS predictions (id INTEGER PRIMARY KEY AUTOINCREMENT, experiment_id TEXT, episode_id TEXT, model_id TEXT, probability_escalation REAL, predicted_outcome TEXT, threshold REAL, feature_version TEXT);
CREATE TABLE IF NOT EXISTS metrics (experiment_id TEXT, model_id TEXT, metric TEXT, value REAL, metadata_json TEXT);
CREATE TABLE IF NOT EXISTS missions (mission_id TEXT PRIMARY KEY, task_id TEXT NOT NULL, status TEXT NOT NULL, mode TEXT NOT NULL, policy TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT, configuration_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS interventions (intervention_id TEXT PRIMARY KEY, mission_id TEXT NOT NULL, action TEXT NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL, reason TEXT);
CREATE TABLE IF NOT EXISTS runtime_predictions (
 prediction_id TEXT PRIMARY KEY, mission_id TEXT NOT NULL, step_index INTEGER NOT NULL,
 probability_escalation REAL NOT NULL, predicted_outcome TEXT NOT NULL, threshold REAL NOT NULL,
 feature_version TEXT NOT NULL, created_at TEXT NOT NULL, reason_json TEXT,
 prediction_timestamp TEXT, prediction_horizon_steps INTEGER, model_id TEXT,
 feature_snapshot_json TEXT, evidence_json TEXT
);
"""


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.init()

    def connect(self):
        c = sqlite3.connect(self.path)
        c.row_factory = sqlite3.Row
        return c

    def init(self):
        with self.connect() as c:
            c.executescript(SCHEMA)
            self._ensure_columns(c)

    @staticmethod
    def _ensure_columns(c):
        existing = {r[1] for r in c.execute("PRAGMA table_info(benchmark_runs)")}
        for name, typ, default in [
            ("execution_mode", "TEXT", "'unknown'"),
            ("data_provenance", "TEXT", "'MOCK'"),
            ("benchmark_version", "TEXT", "'1.0.0'"),
        ]:
            if name not in existing:
                c.execute(
                    f"ALTER TABLE benchmark_runs ADD COLUMN {name} {typ} NOT NULL DEFAULT {default}"
                )
        existing = {r[1] for r in c.execute("PRAGMA table_info(episodes)")}
        cols = [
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
        ]
        for name, typ, default in cols:
            if name not in existing:
                if default is None:
                    c.execute(f"ALTER TABLE episodes ADD COLUMN {name} {typ}")
                else:
                    c.execute(
                        f"ALTER TABLE episodes ADD COLUMN {name} {typ} NOT NULL DEFAULT {default}"
                    )
        existing = {r[1] for r in c.execute("PRAGMA table_info(runtime_predictions)")}
        runtime_cols = [
            ("prediction_timestamp", "TEXT", None),
            ("prediction_horizon_steps", "INTEGER", None),
            ("model_id", "TEXT", None),
            ("feature_snapshot_json", "TEXT", None),
            ("evidence_json", "TEXT", None),
        ]
        for name, typ, default in runtime_cols:
            if name not in existing:
                c.execute(f"ALTER TABLE runtime_predictions ADD COLUMN {name} {typ}")

    def add_task(self, spec):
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
    ):
        from datetime import datetime

        if data_provenance not in {"REAL_GROQ", "MOCK", "SYNTHETIC", "DEMO"}:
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
                    datetime.now(UTC).isoformat(),
                    None,
                    "running",
                    json.dumps(metadata or {}),
                ),
            )

    def finish_run(self, mission_id, status):
        from datetime import datetime

        with self.connect() as c:
            c.execute(
                "UPDATE benchmark_runs SET finished_at=?, status=? WHERE mission_id=?",
                (datetime.now(UTC).isoformat(), status, mission_id),
            )

    def add_event(self, e: TrajectoryEvent):
        with self.connect() as c:
            c.execute(
                "INSERT INTO trajectory_events (mission_id,task_id,timestamp,step_index,phase,event_type,agent_action,tool_name,tool_input_metadata,tool_output_metadata,execution_latency_ms,success,error_code,observation,evidence_changes,state_context) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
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

    def add_evaluation(self, e: EvaluationResult):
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

    def add_episode(self, e: Episode):
        with self.connect() as c:
            c.execute(
                "INSERT OR REPLACE INTO episodes (episode_id,mission_id,task_id,abnormal_step,prediction_step,abnormal_event_timestamp,prediction_timestamp,observation_window_start,observation_window_end,phase,target,horizon_steps,observation_steps,mission_max_steps,target_status,target_definition_version,target_confidence,target_evaluation_id,feature_version,dataset_version,data_provenance) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    e.episode_id,
                    e.mission_id,
                    e.task_id,
                    e.abnormal_step,
                    e.prediction_step,
                    e.abnormal_event_timestamp.isoformat() if e.abnormal_event_timestamp else None,
                    e.prediction_timestamp.isoformat() if e.prediction_timestamp else None,
                    e.observation_window_start.isoformat() if e.observation_window_start else None,
                    e.observation_window_end.isoformat() if e.observation_window_end else None,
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

    def add_features(self, episode_id, version, values, metadata):
        with self.connect() as c:
            c.execute(
                "INSERT OR REPLACE INTO features VALUES (?,?,?,?)",
                (episode_id, version, json.dumps(values), json.dumps(metadata)),
            )

    def count(self, table):
        return self.query(f"SELECT COUNT(*) AS n FROM {table}")[0]["n"]

    def query(self, sql, args=()):
        with self.connect() as c:
            return [dict(r) for r in c.execute(sql, args).fetchall()]
