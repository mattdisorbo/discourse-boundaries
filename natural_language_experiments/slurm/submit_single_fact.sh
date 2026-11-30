#!/usr/bin/env bash
# Submit single-fact runs on the 32 abstract-cited configurations.
# Usage:  bash cluster/submit_single_fact.sh

set -euo pipefail

MODELS=(
    # Pythia
    "EleutherAI/pythia-2.8b"
    # Qwen 2.5 (base + instruct)
    "Qwen/Qwen2.5-1.5B"
    "Qwen/Qwen2.5-1.5B-Instruct"
    "Qwen/Qwen2.5-3B"
    "Qwen/Qwen2.5-3B-Instruct"
    "Qwen/Qwen2.5-7B"
    "Qwen/Qwen2.5-7B-Instruct"
    # SmolLM2
    "HuggingFaceTB/SmolLM2-135M"
    "HuggingFaceTB/SmolLM2-135M-Instruct"
    "HuggingFaceTB/SmolLM2-360M"
    "HuggingFaceTB/SmolLM2-360M-Instruct"
    "HuggingFaceTB/SmolLM2-1.7B"
    "HuggingFaceTB/SmolLM2-1.7B-Instruct"
    # Falcon 3
    "tiiuae/Falcon3-1B-Base"
    "tiiuae/Falcon3-1B-Instruct"
    "tiiuae/Falcon3-3B-Base"
    "tiiuae/Falcon3-3B-Instruct"
    "tiiuae/Falcon3-7B-Base"
    "tiiuae/Falcon3-7B-Instruct"
    "tiiuae/Falcon3-10B-Base"
    "tiiuae/Falcon3-10B-Instruct"
    # OLMo 2
    "allenai/OLMo-2-0425-1B"
    "allenai/OLMo-2-0425-1B-Instruct"
    "allenai/OLMo-2-1124-7B"
    "allenai/OLMo-2-1124-7B-Instruct"
    "allenai/OLMo-2-1124-13B"
    "allenai/OLMo-2-1124-13B-Instruct"
    # Gemma 4 (base + instruct)
    "google/gemma-4-E2B"
    "google/gemma-4-E2B-it"
    "google/gemma-4-E4B"
    "google/gemma-4-E4B-it"
    # Llama 3.1
    "meta-llama/Llama-3.1-8B-Instruct"
)

echo "==> Syncing code to cluster"
tar czf - --exclude .venv --exclude .git --exclude results --exclude __pycache__ . \
    | ssh "${LMMU_CLUSTER:-<cluster-ssh-alias>}" "mkdir -p \$WORK/lmmu && cd \$WORK/lmmu && tar xzf -"

echo "==> Ensuring dirs exist on cluster"
ssh "${LMMU_CLUSTER:-<cluster-ssh-alias>}" "mkdir -p \$WORK/lmmu/logs \$WORK/lmmu/results/single_fact_2026-09-24"

echo "==> Submitting ${#MODELS[@]} jobs"
for m in "${MODELS[@]}"; do
    safe="${m//\//__}"
    echo "  submit: $m  (jobname=$safe)"
    ssh "${LMMU_CLUSTER:-<cluster-ssh-alias>}" "cd \$WORK/lmmu && sbatch -J '$safe' --export=ALL,LMMU_MODEL='$m' cluster/run_single_fact.slurm"
done
echo "==> Submitted. Check with: ssh "${LMMU_CLUSTER:-<cluster-ssh-alias>}" 'squeue --me'"
