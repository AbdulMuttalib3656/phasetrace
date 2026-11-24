import json

import pytest

from phasetrace.config import ROOT, experiment_group_key
from phasetrace.dataset import check_configuration_consistency
from phasetrace.evaluator import IndependentEvaluator
from phasetrace.schemas import TaskSpec


def _real_metadata(**overrides):
    base = {
        "executor": "DockerWorkspaceExecutor",
        "execution_mode": "docker",
        "protocol_version": "1.0.0",
        "system_prompt_version": "1.0.0",
        "temperature": 0,
        "max_tokens": 4096,
        "docker_image": "phasetrace-task:1.0",
        "task_version": "1.0.0",
        "task_definition_digest": "placeholder",
        "benchmark_version": "1.0.0",
        "target_definition_version": "3.1.0",
        "feature_version": "2.3.0",
        "dataset_version": "1.0.0",
        "recovery_horizon_steps": 12,
        "prediction_offsets": [1, 3, 5],
        "abnormal_event_version": "1.0.0",
        "lifecycle_version": "1.0.0",
        "provider": "GroqProvider",
        "provider_model": "llama-3.3-70b-versatile",
    }
    base.update(overrides)
    return base


def _seed_real_run(store, mission, task="PYFIX-001", metadata=None):
    store.start_run(
        mission,
        task,
        "GroqProvider",
        "llama-3.3-70b-versatile",
        metadata=_real_metadata(**(metadata or {})),
        execution_mode="docker",
        data_provenance="REAL_GROQ",
        benchmark_version="1.0.0",
    )


def test_experiment_configuration_uses_task_id():
    cfg = json.loads((ROOT / "configs/experiment.json").read_text())
    assert cfg["group_key"] == "task_id"
    assert experiment_group_key() == "task_id"


def test_collection_configuration_temperature_mismatch_is_detected(store):
    _seed_real_run(store, "m1", metadata={"task_definition_digest": "same", "temperature": 0})
    _seed_real_run(store, "m2", metadata={"task_definition_digest": "same", "temperature": 0.2})
    assert any("temperatures" in x for x in check_configuration_consistency(store))


def test_collection_configuration_max_tokens_mismatch_is_detected(store):
    _seed_real_run(store, "m1", metadata={"task_definition_digest": "same", "max_tokens": 4096})
    _seed_real_run(store, "m2", metadata={"task_definition_digest": "same", "max_tokens": 2048})
    assert any("max output tokens" in x for x in check_configuration_consistency(store))


def test_collection_configuration_system_prompt_mismatch_is_detected(store):
    _seed_real_run(
        store, "m1", metadata={"task_definition_digest": "same", "system_prompt_version": "1.0.0"}
    )
    _seed_real_run(
        store, "m2", metadata={"task_definition_digest": "same", "system_prompt_version": "2.0.0"}
    )
    assert any("system prompt versions" in x for x in check_configuration_consistency(store))


def test_collection_configuration_docker_image_mismatch_is_detected(store):
    _seed_real_run(
        store,
        "m1",
        metadata={"task_definition_digest": "same", "docker_image": "phasetrace-task:1.0"},
    )
    _seed_real_run(
        store,
        "m2",
        metadata={"task_definition_digest": "same", "docker_image": "phasetrace-task:2.0"},
    )
    assert any(
        "Docker images" in x or "unexpected Docker image" in x
        for x in check_configuration_consistency(store)
    )


def test_collection_configuration_execution_mode_mismatch_is_detected(store):
    _seed_real_run(
        store, "m1", metadata={"task_definition_digest": "same", "execution_mode": "docker"}
    )
    store.start_run(
        "m2",
        "PYFIX-001",
        "GroqProvider",
        "llama-3.3-70b-versatile",
        metadata=_real_metadata(task_definition_digest="same", execution_mode="local"),
        execution_mode="local",
        data_provenance="REAL_GROQ",
        benchmark_version="1.0.0",
    )
    issues = check_configuration_consistency(store)
    assert any("execution modes" in x or "must use Docker" in x for x in issues)


def test_incompatible_configuration_blocks_research_result(store):
    _seed_real_run(store, "m1", metadata={"task_definition_digest": "same", "temperature": 0})
    _seed_real_run(store, "m2", metadata={"task_definition_digest": "same", "temperature": 0.5})
    from phasetrace.experiments import run_experiment

    with pytest.raises(RuntimeError, match="Research result unavailable"):
        run_experiment(store)


def test_evaluator_allowlists_only_expected_artifacts(tmp_path, store):
    task = TaskSpec(**json.loads((ROOT / "benchmark/tasks/definitions/PYFIX-001.json").read_text()))
    (tmp_path / "solution.py").write_text(
        "def normalize_name(value): return value.strip().lower()\n"
    )
    (tmp_path / "conftest.py").write_text('raise RuntimeError("agent conftest executed")\n')
    (tmp_path / "pytest.ini").write_text("[pytest]\naddopts = --collect-only\n")
    (tmp_path / "setup.cfg").write_text("[tool:pytest]\naddopts = --collect-only\n")
    (tmp_path / "sitecustomize.py").write_text(
        'raise RuntimeError("agent sitecustomize executed")\n'
    )
    (tmp_path / "evil.py").write_text('raise RuntimeError("agent arbitrary import executed")\n')
    ev = IndependentEvaluator(store).evaluate("malicious", task, tmp_path, [])
    assert ev.success


def test_evaluator_requires_allowlisted_artifact(tmp_path, store):
    task = TaskSpec(**json.loads((ROOT / "benchmark/tasks/definitions/PYFIX-001.json").read_text()))
    ev = IndependentEvaluator(store).evaluate("missing", task, tmp_path, [])
    assert not ev.success
    assert "expected evaluation artifact missing" in (ev.failure_reason or "")


def test_research_protocol_records_allowlist_rule():
    text = (ROOT / "docs/research/data_collection_protocol.md").read_text()
    assert "allowlisted task artifacts" in text
    assert "Arbitrary agent-created files" in text
