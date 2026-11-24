from __future__ import annotations
from datetime import datetime, timezone
from typing import Any, Literal
from pydantic import BaseModel, Field, ConfigDict

Phase = Literal["PLANNING", "EXECUTION", "VERIFICATION", "RECOVERY", "COMPLETION"]
Outcome = Literal["recovery", "escalation", "unresolved"]
DataProvenance = Literal["REAL_GROQ", "MOCK", "SYNTHETIC", "DEMO"]

class TaskSpec(BaseModel):
    task_id: str
    task_family: str
    difficulty: str
    description: str
    allowed_tools: list[str]
    success_criteria: list[str]
    evaluation_method: str
    timeout_seconds: int = 120
    expected_artifacts: list[str] = Field(default_factory=list)
    version: str = "1.0.0"
    task_version: str = "1.0.0"
    benchmark_version: str = "1.0.0"
    environment_image: str | None = None
    visible_artifacts: list[str] = Field(default_factory=list)
    evaluator_spec: dict[str, Any] = Field(default_factory=dict)
    hidden_evaluator_assets: str | None = None
    resource_limits: dict[str, Any] = Field(default_factory=dict)

class TrajectoryEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mission_id: str
    task_id: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    step_index: int
    phase: Phase
    event_type: str
    agent_action: str | None = None
    tool_name: str | None = None
    tool_input_metadata: dict[str, Any] = Field(default_factory=dict)
    tool_output_metadata: dict[str, Any] = Field(default_factory=dict)
    execution_latency_ms: float | None = None
    success: bool | None = None
    error_code: str | None = None
    observation: str | None = None
    evidence_changes: dict[str, Any] = Field(default_factory=dict)
    state_context: dict[str, Any] = Field(default_factory=dict)

class EvaluationResult(BaseModel):
    evaluation_id: str
    mission_id: str
    task_id: str
    final_status: str
    success: bool
    failure_reason: str | None = None
    tests_passed: int = 0
    tests_failed: int = 0
    timeout: bool = False
    evaluation_timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

class Episode(BaseModel):
    episode_id: str
    mission_id: str
    task_id: str
    abnormal_step: int
    prediction_step: int
    abnormal_event_timestamp: datetime | None = None
    prediction_timestamp: datetime | None = None
    observation_window_start: datetime | None = None
    observation_window_end: datetime | None = None
    phase: Phase
    target: Outcome
    horizon_steps: int
    observation_steps: int = 0
    mission_max_steps: int = 40
    target_status: str = "UNRESOLVED"
    target_confidence: str = "censored"
    target_evaluation_id: str = "unknown"
    target_definition_version: str = "3.1.0"
    feature_version: str = "2.3.0"
    dataset_version: str = "1.0.0"
    data_provenance: DataProvenance = "MOCK"

class Prediction(BaseModel):
    episode_id: str
    model_id: str
    probability_escalation: float
    predicted_outcome: Literal["recovery", "escalation"]
    threshold: float
    feature_version: str

def utc_now() -> datetime:
    return datetime.now(timezone.utc)
