#!/bin/bash
# Newline scan, 5 models x |K| in {1,3,6} at F1=32, F2=F3=128, then the figure.
# ~12 h total on one 24 GB GPU (GPT-2 ~12 min per cell, Gemma-4 up to ~1.8 h).
# Run from the repository root.
set -e
for M in gpt2 pythia14 qwen_base olmo2_inst gemma4_e2b_it; do
  for K in 1 3 6; do
    python dual_retrieval/newline_scan.py --model "$M" --n 512 --k "$K" \
        --f1 32 --f2 128 --f3 128
  done
done
python dual_retrieval/plot_newline_grid.py
