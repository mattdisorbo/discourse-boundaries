#!/bin/bash
#SBATCH -J lmmu-md-wrap
#SBATCH -o logs/multi_domain_wrap.%j.out
#SBATCH -e logs/multi_domain_wrap.%j.err
#SBATCH -p mi2101x
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 06:00:00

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
mkdir -p "$TMPDIR" results logs

echo "==== $(date) starting multi_domain_boundary_wrap.py on $(hostname)"
python multi_domain_boundary_wrap.py
echo "==== $(date) done"
