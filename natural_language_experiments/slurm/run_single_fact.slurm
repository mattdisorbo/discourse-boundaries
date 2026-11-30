#!/bin/bash
#SBATCH -J lmmu-sfact
#SBATCH -o logs/single_fact_%x_%j.out
#SBATCH -e logs/single_fact_%x_%j.err
#SBATCH -p mi2101x
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 02:00:00

# One-config single-fact run. Set LMMU_MODEL via `sbatch --export`.
# Output: results/single_fact_2026-09-24/{safe_model}.json
# Log:    logs/single_fact_<jobname>_<jobid>.{out,err}

set -euo pipefail
: "${LMMU_MODEL:?set LMMU_MODEL=<repo/name>}"

cd "${WORK}/lmmu/cluster"
source ../.venv/bin/activate
export PYTHONUNBUFFERED=1
export PYTHONHASHSEED=0
export HF_HOME="${HF_HOME:-${WORK}/.cache/huggingface}"
export TMPDIR="${TMPDIR:-${WORK}/.cache/tmp}"
export LMMU_CLEAN_CACHE=1
if [ -f "$HOME/.cache/huggingface/token" ]; then
    export HF_TOKEN="$(cat "$HOME/.cache/huggingface/token")"
fi
mkdir -p "$TMPDIR" results logs "results/single_fact_2026-09-24"

echo "==== $(date -u +%Y-%m-%dT%H:%M:%SZ) start single-fact $LMMU_MODEL on $(hostname)"
rocm-smi 2>/dev/null || nvidia-smi 2>/dev/null || true
python single_fact_runner.py
echo "==== $(date -u +%Y-%m-%dT%H:%M:%SZ) done"
