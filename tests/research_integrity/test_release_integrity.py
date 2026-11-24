import json,tomllib
from pathlib import Path
from phasetrace import __version__
from phasetrace.api import app
from phasetrace.config import ROOT,SOFTWARE_VERSION
from phasetrace.evaluator import IndependentEvaluator
from phasetrace.schemas import TaskSpec
from phasetrace.storage import Store
from phasetrace.statistics import grouped_bootstrap_metric
import pytest

def test_software_versions_are_synchronized():
    project=tomllib.loads((ROOT/'pyproject.toml').read_text())['project']['version']
    assert project==__version__==SOFTWARE_VERSION=='0.2.0'
    assert app.version==SOFTWARE_VERSION

def test_grouped_bootstrap_requires_independent_groups():
    with pytest.raises(ValueError): grouped_bootstrap_metric([0,1],[.1,.9],lambda y,p:1.0,['one','one'])

def test_evaluator_assets_are_integrity_checked(tmp_path,store):
    task=TaskSpec(**json.loads((ROOT/'benchmark/tasks/definitions/PYFIX-001.json').read_text()))
    import shutil
    shutil.copytree(ROOT/'benchmark/tasks/fixtures/PYFIX-001',tmp_path,dirs_exist_ok=True)
    (tmp_path/'solution.py').write_text('def normalize_name(value): return value.strip().lower()\n')
    ev=IndependentEvaluator(store)
    asset=ROOT/'benchmark/evaluator/PYFIX-001/test_hidden_solution.py'; original=asset.read_bytes()
    asset.write_bytes(b'')
    try:
        with pytest.raises(RuntimeError,match='integrity failure'): ev._assets(task)
    finally: asset.write_bytes(original)

def test_repository_has_no_legacy_memory_file():
    assert not (ROOT/'Memory.md').exists()

def test_ablation_threshold_protocol_is_validation_based():
    from pathlib import Path
    text=(ROOT/'src/phasetrace/ablation.py').read_text()
    assert 'select_threshold(yva,pva)' in text and "'threshold_selection':'validation_f1'" in text

def test_research_script_requires_real_provider_and_docker():
    text=(ROOT/'scripts/run_research_pipeline.sh').read_text()
    assert 'GROQ_API_KEY' in text and 'PHASETRACE_PROVIDER=groq' in text and 'PHASETRACE_EXECUTOR=docker' in text

def test_a7_is_applied_per_split_not_across_train_test():
    from phasetrace.ablation import transform_rows
    rows=[{'values':{'recent_error_rate':float(i),'phase':'EXECUTION'},'target':'recovery','group':str(i)} for i in range(4)]
    train=transform_rows(rows[:2],'A7_temporal_shuffle',42); test=transform_rows(rows[2:],'A7_temporal_shuffle',43)
    assert sorted(x['values']['recent_error_rate'] for x in train)==[0.0,1.0]
    assert sorted(x['values']['recent_error_rate'] for x in test)==[2.0,3.0]

def test_experiment_pipeline_refuses_mock_dataset(store):
    from phasetrace.experiments import run_experiment
    from phasetrace.schemas import Episode
    from datetime import datetime, timezone
    store.start_run('m','t','MockProvider','mock',data_provenance='MOCK',execution_mode='local',benchmark_version='1.0.0')
    with pytest.raises(RuntimeError,match='REAL_GROQ'):
        run_experiment(store)


def test_release_packager_forbids_runtime_artifacts(tmp_path):
    import zipfile, subprocess, sys
    subprocess.run([sys.executable,str(ROOT/'scripts/package_release.py')],check=True,cwd=ROOT)
    archive=ROOT.parent/'PHASETRACE_READY.zip'
    with zipfile.ZipFile(archive) as z:
        names=z.namelist()
    forbidden=[n for n in names if n.endswith(('.pyc','.sqlite3','.db','.log')) or '/__pycache__/' in n or n.startswith('__pycache__/') or n.endswith('/.env') or n=='.env' or '/phasetrace.sqlite3' in n]
    assert not forbidden, forbidden


def test_dataset_sufficiency_is_configurable_and_not_label_only(store):
    from phasetrace.dataset import check_sufficiency
    s=check_sufficiency(store)
    assert not s.eligible
    assert any('task groups' in r or 'executions' in r or 'episodes' in r for r in s.reasons)

def test_collection_interface_has_explicit_execution_controls():
    import inspect
    from phasetrace.benchmark import collect
    sig=inspect.signature(collect)
    assert 'runs_per_task' in sig.parameters and 'runs' in sig.parameters
