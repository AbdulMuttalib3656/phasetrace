from __future__ import annotations
import shutil, tempfile, zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT.parent/'PHASETRACE_READY.zip'
FORBIDDEN_NAMES={'.env','phasetrace.sqlite3'}
FORBIDDEN_DIRS={'.git','.venv','venv','__pycache__','node_modules','.pytest_cache','build','*.egg-info'}
FORBIDDEN_SUFFIXES={'.pyc','.sqlite3','.db','.log'}
GENERATED_DIRS={'data/workspaces','data/raw','data/processed','experiments/runs','experiments/results','reports/generated','reports/figures','artifacts/workspaces'}

def forbidden(rel:Path)->bool:
    if rel.name in FORBIDDEN_NAMES or rel.suffix in FORBIDDEN_SUFFIXES: return True
    if any(part in {'.git','.venv','venv','__pycache__','node_modules','.pytest_cache','build'} for part in rel.parts): return True
    if any(part.endswith('.egg-info') for part in rel.parts): return True
    if any(str(rel).startswith(d) for d in GENERATED_DIRS): return True
    return False

def package():
    if OUT.exists(): OUT.unlink()
    with tempfile.TemporaryDirectory(prefix='phasetrace-release-') as td:
        stage=Path(td)/'PHASETRACE'
        for src in ROOT.iterdir():
            rel=src.relative_to(ROOT)
            if forbidden(rel): continue
            if src.is_dir(): shutil.copytree(src,stage/rel,ignore=shutil.ignore_patterns('__pycache__','.pytest_cache','*.pyc','.env','*.sqlite3','*.db','*.log','build','*.egg-info'))
            else: (stage/rel).parent.mkdir(parents=True,exist_ok=True); shutil.copy2(src,stage/rel)
        # Preserve intentional empty structure without runtime artifacts.
        for rel in ['data/raw/.gitkeep','data/processed/.gitkeep','data/workspaces/.gitkeep','experiments/runs/.gitkeep','experiments/results/.gitkeep','reports/generated/.gitkeep','reports/figures/.gitkeep','artifacts/.gitkeep']:
            p=stage/rel; p.parent.mkdir(parents=True,exist_ok=True); p.touch(exist_ok=True)
        with zipfile.ZipFile(OUT,'w',zipfile.ZIP_DEFLATED) as z:
            for p in sorted(stage.rglob('*')):
                if p.is_file(): z.write(p,p.relative_to(stage).as_posix())
    return OUT

if __name__=='__main__': print(package())
