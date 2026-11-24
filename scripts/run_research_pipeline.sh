#!/usr/bin/env bash
set -euo pipefail
: "${GROQ_API_KEY:?GROQ_API_KEY is required for research collection}"
command -v docker >/dev/null 2>&1 || { echo 'RESEARCH RESULT UNAVAILABLE: Docker is required.' >&2; exit 2; }
export PHASETRACE_PROVIDER=groq
export PHASETRACE_EXECUTOR=docker
RUNS_PER_TASK="${PHASETRACE_RUNS_PER_TASK:-3}"
python -m phasetrace init
python -m phasetrace benchmark collect --runs-per-task "$RUNS_PER_TASK" --provider groq
python -m phasetrace data validate-data
python -m phasetrace data build-episodes
python -m phasetrace data extract-features
python -m phasetrace data audit-leakage
python -m phasetrace data make-splits
python -m phasetrace experiments run
python -m phasetrace experiments ablate
python -m phasetrace experiments analyze
python -m phasetrace experiments report
