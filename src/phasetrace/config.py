"""Runtime configuration.

All settings come from environment variables (optionally loaded from a local
``.env`` file) plus the versioned research configuration in ``configs/``.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv


def _project_root() -> Path:
    explicit = os.getenv("PHASETRACE_PROJECT_ROOT")
    if explicit:
        return Path(explicit)
    source_root = Path(__file__).resolve().parents[2]
    return source_root if (source_root / "benchmark").exists() else Path.cwd()


ROOT = _project_root()
load_dotenv(ROOT / ".env")

_DEFAULT_CONFIG_PATH = ROOT / "configs" / "default.json"
_cfg: dict = json.loads(_DEFAULT_CONFIG_PATH.read_text()) if _DEFAULT_CONFIG_PATH.exists() else {}

SOFTWARE_VERSION = "1.0.0"
DATASET_VERSION = _cfg.get("dataset_version", "1.0.0")
EXPERIMENT_CONFIG_PATH = ROOT / "configs" / "experiment.json"


def experiment_config() -> dict:
    if not EXPERIMENT_CONFIG_PATH.exists():
        raise RuntimeError("Research result unavailable: missing configs/experiment.json")
    return json.loads(EXPERIMENT_CONFIG_PATH.read_text())


def experiment_group_key() -> str:
    key = experiment_config().get("group_key")
    if key != "task_id":
        raise RuntimeError(
            f"Research result unavailable: unsupported experiment group_key={key!r}; expected task_id"
        )
    return key


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


def _env_bool(name: str, default: bool = False) -> bool:
    return os.getenv(name, "1" if default else "0").strip().lower() in {"1", "true", "yes", "on"}


def _data_dir() -> Path:
    return Path(_env("PHASETRACE_DATA_DIR", str(ROOT / "data")))


@dataclass(frozen=True)
class Settings:
    # Storage
    data_dir: Path = field(default_factory=_data_dir)
    db_path: Path = field(
        default_factory=lambda: Path(_env("PHASETRACE_DB", str(_data_dir() / "phasetrace.sqlite3")))
    )
    workspace_dir: Path = field(default_factory=lambda: _data_dir() / "workspaces")

    # Agent provider
    groq_api_key: str | None = field(default_factory=lambda: os.getenv("GROQ_API_KEY") or None)
    groq_model: str = field(default_factory=lambda: _env("GROQ_MODEL", "openai/gpt-oss-120b"))
    provider: str = field(default_factory=lambda: _env("PHASETRACE_PROVIDER", "mock"))
    executor: str = field(default_factory=lambda: _env("PHASETRACE_EXECUTOR", "local"))
    max_tokens: int = field(default_factory=lambda: _env_int("PHASETRACE_MAX_TOKENS", 2048))
    timeout_seconds: int = field(
        default_factory=lambda: _env_int("PHASETRACE_TIMEOUT_SECONDS", 120)
    )
    temperature: float = field(default_factory=lambda: float(_env("PHASETRACE_TEMPERATURE", "0")))
    agent_history_steps: int = field(
        default_factory=lambda: _env_int("PHASETRACE_AGENT_HISTORY_STEPS", 8)
    )

    # Benchmark collection
    max_runs: int = field(default_factory=lambda: _env_int("PHASETRACE_MAX_RUNS", 100))
    provider_retries: int = field(
        default_factory=lambda: _env_int("PHASETRACE_PROVIDER_RETRIES", 6)
    )
    concurrency: int = field(default_factory=lambda: _env_int("PHASETRACE_CONCURRENCY", 1))
    seed: int = field(default_factory=lambda: _env_int("PHASETRACE_SEED", 42))
    bootstrap_iterations: int = field(
        default_factory=lambda: _env_int("PHASETRACE_BOOTSTRAP_ITERATIONS", 1000)
    )
    preserve_workspaces: bool = field(
        default_factory=lambda: _env_bool("PHASETRACE_PRESERVE_WORKSPACES")
    )

    # Web service / deployment
    log_level: str = field(default_factory=lambda: _env("PHASETRACE_LOG_LEVEL", "INFO"))
    max_concurrent_missions: int = field(
        default_factory=lambda: _env_int("PHASETRACE_MAX_CONCURRENT_MISSIONS", 4)
    )
    mission_rate_limit_per_minute: int = field(
        default_factory=lambda: _env_int("PHASETRACE_MISSION_RATE_LIMIT", 20)
    )
    allow_local_live: bool = field(default_factory=lambda: _env_bool("PHASETRACE_ALLOW_LOCAL_LIVE"))

    # Versioned research configuration
    benchmark_version: str = _cfg.get("benchmark_version", "1.0.0")
    lifecycle_version: str = _cfg.get("lifecycle_version", "1.1.0")
    abnormal_event_version: str = _cfg.get("abnormal_event_version", "1.0.0")
    target_definition_version: str = _cfg.get("target_definition_version", "3.1.0")
    feature_version: str = _cfg.get("feature_version", "2.3.0")
    model_version: str = _cfg.get("model_version", "1.0.0")
    dataset_version: str = _cfg.get("dataset_version", "1.0.0")
    recovery_horizon_steps: int = field(
        default_factory=lambda: _env_int("PHASETRACE_RECOVERY_HORIZON", 12)
    )
    max_steps: int = field(
        default_factory=lambda: _env_int("PHASETRACE_MAX_STEPS", _cfg.get("max_steps", 40))
    )
    prediction_offsets: tuple[int, ...] = tuple(_cfg.get("prediction_offsets", [1, 3, 5]))

    # Research dataset sufficiency gates
    min_task_groups: int = field(default_factory=lambda: _env_int("PHASETRACE_MIN_TASK_GROUPS", 10))
    min_executions_per_task: int = field(
        default_factory=lambda: _env_int("PHASETRACE_MIN_EXECUTIONS_PER_TASK", 3)
    )
    min_recovery_episodes: int = field(
        default_factory=lambda: _env_int("PHASETRACE_MIN_RECOVERY_EPISODES", 20)
    )
    min_escalation_episodes: int = field(
        default_factory=lambda: _env_int("PHASETRACE_MIN_ESCALATION_EPISODES", 20)
    )
    min_recovery_task_groups: int = field(
        default_factory=lambda: _env_int("PHASETRACE_MIN_RECOVERY_TASK_GROUPS", 5)
    )
    min_escalation_task_groups: int = field(
        default_factory=lambda: _env_int("PHASETRACE_MIN_ESCALATION_TASK_GROUPS", 5)
    )
    min_test_groups: int = field(default_factory=lambda: _env_int("PHASETRACE_MIN_TEST_GROUPS", 3))
    min_bootstrap_groups: int = field(
        default_factory=lambda: _env_int("PHASETRACE_MIN_BOOTSTRAP_GROUPS", 5)
    )


settings = Settings()


def api_key() -> str:
    """The access key protecting the HTTP API (read per request so it can be rotated)."""
    return os.getenv("PHASETRACE_API_KEY", "").strip()
