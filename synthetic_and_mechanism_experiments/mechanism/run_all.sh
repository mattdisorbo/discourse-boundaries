#!/bin/bash
# The GPT-2 mechanism figure: attention scans, fixed-recipe path patches, and the two
# greedy searches. Run from the repository root.
#
# The greedy searches dominate the cost. One step re-measures all 576 remaining units
# at n = 2048, about 20 min on a 24 GB GPU, so 20 steps is roughly 7 h per direction.
# They checkpoint after every step and --resume continues from a checkpoint, so they
# can be stopped and picked up later; the released restore path was produced that way,
# which is why it arrives as three files.
set -e

# ---- a: attention scans, every head, every offset            (~15 min)
python mechanism/attention_scan.py --setting forward  --n 256
python mechanism/attention_scan.py --setting backward --n 256

# ---- b: fixed channel x source recipes, all 144 heads        (~5 min)
python mechanism/path_patch.py --combos --direction restore  --tag combos_restore
python mechanism/path_patch.py --combos --direction knockout --tag combos_knockout

# ---- c: greedy over 576 units, both directions               (~7 h each)
# the plot merges every pathpatch_gpt2_<direction>_*.json, so clear the shipped
# segments first rather than interleaving them with a fresh run
rm -f results/mechanism/pathpatch_gpt2_restore_*.json
python mechanism/path_patch.py --greedy-full --direction restore \
    --max-units 20 --budget 999999 --tag restore_01to20

rm -f results/mechanism/pathpatch_gpt2_knockout_*.json
python mechanism/path_patch.py --greedy-full --direction knockout \
    --max-units 15 --budget 999999 --tag knockout_01to15

python mechanism/plot_mechanism.py
