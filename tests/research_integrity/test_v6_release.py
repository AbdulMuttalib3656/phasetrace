from pathlib import Path
import json, zipfile
from phasetrace.config import ROOT
from phasetrace.dataset import check_configuration_consistency

def test_ten_distinct_controlled_task_groups_exist():
    assert len(list((ROOT/'benchmark/tasks/definitions').glob('*.json'))) >= 10

def test_data_collection_protocol_exists():
    assert (ROOT/'docs/research/data_collection_protocol.md').exists()

def test_research_script_uses_explicit_repeated_execution():
    text=(ROOT/'scripts/run_research_pipeline.sh').read_text()
    assert '--runs-per-task' in text and 'PHASETRACE_RUNS_PER_TASK' in text

def test_release_packager_excludes_runtime_artifacts():
    text=(ROOT/'scripts/package_release.py').read_text()
    for token in ['__pycache__','*.pyc','phasetrace.sqlite3','.env','reports/generated','data/workspaces']:
        assert token in text

def test_a6_preserves_non_lifecycle_features():
    from phasetrace.ablation import transform_rows
    rows=[{'values':{'phase':'EXECUTION','phase_time_steps':1,'phase_latency_z':2,'phase_latency_deviation':3,'recent_error_rate':.1,'recent_tool_calls':4},'target':'recovery','group':'a'}, {'values':{'phase':'RECOVERY','phase_time_steps':7,'phase_latency_z':-1,'phase_latency_deviation':5,'recent_error_rate':.9,'recent_tool_calls':8},'target':'escalation','group':'b'}]
    out=transform_rows(rows,'A6_phase_permutation',42)
    assert [r['values']['recent_error_rate'] for r in out] == [.1,.9]
    assert [r['values']['recent_tool_calls'] for r in out] == [4,8]

def test_manifest_template_contains_required_fields():
    p=ROOT/'data/manifests/dataset_manifest.json'
    if p.exists():
        d=json.loads(p.read_text())
        for k in ['dataset_version','benchmark_version','target_definition_version','feature_version','execution_count','recovery_count','escalation_count','unresolved_count','software_version']:
            assert k in d
