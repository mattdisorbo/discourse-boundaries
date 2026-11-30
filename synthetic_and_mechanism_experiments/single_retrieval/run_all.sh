#!/bin/bash
# Boundary scan for every model in the scatter figure, then the figure.
# ~45 min total on one 24 GB GPU. Run from the repository root.
set -e
for M in gpt2 neo pythia_base pythia_sft qwen_base qwen_inst \
         smollm2_base smollm2_inst olmo2_base olmo2_sft olmo2_inst gemma4_e2b_it; do
  python single_retrieval/boundary_scan.py --model "$M" --n 512 --k 1 --f1 32 --f2 128
done
python single_retrieval/plot_boundary_scan.py
