#!/usr/bin/env bash
set -euo pipefail
export PHASETRACE_PROVIDER=mock
export PHASETRACE_EXECUTOR=local
python -m phasetrace init
python -m phasetrace benchmark collect --runs-per-task "${PHASETRACE_MOCK_RUNS_PER_TASK:-1}" --provider mock
python -m phasetrace data validate-data || true
python -m phasetrace data extract-features
python -m phasetrace data audit-leakage
