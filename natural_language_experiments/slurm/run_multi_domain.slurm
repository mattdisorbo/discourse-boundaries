#!/bin/bash
#SBATCH -J lmmu-multi-domain
#SBATCH -o logs/multi_domain.%j.out
#SBATCH -e logs/multi_domain.%j.err
#SBATCH -p mi2101x
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 12:00:00

# Full boundary sweep across all MODELS in multi_domain_boundary.py.
# Locally-completed models are skipped by the runner's "all domains present"
# check, provided the current results/multi_domain_boundary.json is present.

cd "${WORK}/lmmu/cluster"
source ../.venv/bin/activate
export PYTHONUNBUFFERED=1
export PYTHONHASHSEED=0
export HF_HOME="${HF_HOME:-${WORK}/.cache/huggingface}"
export TMPDIR="${TMPDIR:-${WORK}/.cache/tmp}"
export LMMU_CLEAN_CACHE=1
# Pick up an HF token from the standard location if present (needed for
# gated Gemma / Llama pulls).
if [ -f "$HOME/.cache/huggingface/token" ]; then
    export HF_TOKEN="$(cat "$HOME/.cache/huggingface/token")"
fi
mkdir -p "$TMPDIR" results logs

echo "==== $(date) starting multi_domain_boundary.py on $(hostname)"
nvidia-smi 2>/dev/null || rocm-smi 2>/dev/null || true

python multi_domain_boundary.py
echo "==== $(date) done"
