from __future__ import annotations
import os,json
from dataclasses import dataclass,field
from pathlib import Path
from dotenv import load_dotenv
_source_root=Path(__file__).resolve().parents[2]
ROOT=Path(os.getenv('PHASETRACE_PROJECT_ROOT','')) if os.getenv('PHASETRACE_PROJECT_ROOT') else (_source_root if (_source_root/'benchmark').exists() else Path.cwd())
load_dotenv(ROOT/'.env')
_cfg=json.loads((ROOT/'configs/default.json').read_text()) if (ROOT/'configs/default.json').exists() else {}
SOFTWARE_VERSION='0.2.0'
DATASET_VERSION=_cfg.get('dataset_version','1.0.0')
EXPERIMENT_CONFIG_PATH=ROOT/'configs'/'experiment.json'

def experiment_config():
    if not EXPERIMENT_CONFIG_PATH.exists():
        raise RuntimeError('Research result unavailable: missing configs/experiment.json')
    return json.loads(EXPERIMENT_CONFIG_PATH.read_text())

def experiment_group_key():
    key=experiment_config().get('group_key')
    if key != 'task_id':
        raise RuntimeError(f'Research result unavailable: unsupported experiment group_key={key!r}; expected task_id')
    return key
@dataclass(frozen=True)
class Settings:
    data_dir: Path=field(default_factory=lambda: Path(os.getenv('PHASETRACE_DATA_DIR',str(ROOT/'data'))))
    db_path: Path=field(default_factory=lambda: Path(os.getenv('PHASETRACE_DB',str(ROOT/'data/phasetrace.sqlite3'))))
    groq_api_key: str|None=os.getenv('GROQ_API_KEY') or None
    groq_model: str=os.getenv('GROQ_MODEL','llama-3.3-70b-versatile')
    provider: str=os.getenv('PHASETRACE_PROVIDER','mock')
    executor: str=os.getenv('PHASETRACE_EXECUTOR','local')
    max_runs: int=int(os.getenv('PHASETRACE_MAX_RUNS','100'))
    max_tokens: int=int(os.getenv('PHASETRACE_MAX_TOKENS','4096'))
    timeout_seconds: int=int(os.getenv('PHASETRACE_TIMEOUT_SECONDS','120'))
    concurrency:int=int(os.getenv('PHASETRACE_CONCURRENCY','1'))
    temperature:float=float(os.getenv('PHASETRACE_TEMPERATURE','0'))
    log_level:str=os.getenv('PHASETRACE_LOG_LEVEL','INFO')
    benchmark_version:str=_cfg.get('benchmark_version','1.0.0')
    lifecycle_version:str=_cfg.get('lifecycle_version','1.0.0')
    abnormal_event_version:str=_cfg.get('abnormal_event_version','1.0.0')
    target_definition_version:str=_cfg.get('target_definition_version','3.1.0')
    feature_version:str=_cfg.get('feature_version','2.3.0')
    model_version:str=_cfg.get('model_version','1.0.0')
    recovery_horizon_steps:int=int(os.getenv('PHASETRACE_RECOVERY_HORIZON','12'))
    max_steps:int=int(os.getenv('PHASETRACE_MAX_STEPS',str(_cfg.get('max_steps',40))))
    prediction_offsets:tuple[int,...]=tuple(_cfg.get('prediction_offsets',[1,3,5]))
    seed:int=int(os.getenv('PHASETRACE_SEED','42'))
    bootstrap_iterations:int=int(os.getenv('PHASETRACE_BOOTSTRAP_ITERATIONS','1000'))
    dataset_version:str=_cfg.get('dataset_version','1.0.0')
    min_task_groups:int=int(os.getenv('PHASETRACE_MIN_TASK_GROUPS','10'))
    min_executions_per_task:int=int(os.getenv('PHASETRACE_MIN_EXECUTIONS_PER_TASK','3'))
    min_recovery_episodes:int=int(os.getenv('PHASETRACE_MIN_RECOVERY_EPISODES','20'))
    min_escalation_episodes:int=int(os.getenv('PHASETRACE_MIN_ESCALATION_EPISODES','20'))
    min_recovery_task_groups:int=int(os.getenv('PHASETRACE_MIN_RECOVERY_TASK_GROUPS','5'))
    min_escalation_task_groups:int=int(os.getenv('PHASETRACE_MIN_ESCALATION_TASK_GROUPS','5'))
    min_test_groups:int=int(os.getenv('PHASETRACE_MIN_TEST_GROUPS','3'))
    min_bootstrap_groups:int=int(os.getenv('PHASETRACE_MIN_BOOTSTRAP_GROUPS','5'))
    preserve_workspaces:bool=os.getenv('PHASETRACE_PRESERVE_WORKSPACES','0').lower() in {'1','true','yes'}
settings=Settings()
