# Revision 1 additions

This folder is new in the revised submission. The original two halves
(`natural_language_experiments/` and `synthetic_and_mechanism_experiments/`)
are unchanged.

## What this adds

The revised manuscript introduces one new experiment (the 7-point
boundary-strength spectrum, Section 4.3) and swaps the main-text
normalization metric (now proportion-of-range, denominator = fixed
per-domain bucket range, not model-specific single-fact gap). This
folder ships the code, launchers, run logs, and scored data for both
additions so the new figures and the raw-swings appendix table can be
reproduced without re-running on a GPU.

## Layout

```
revision1_additions/
├── README.md              (this file)
├── scripts/
│   ├── multi_domain_boundary_r1.py   7-variant runner
│                                      (single, split, single_nobound,
│                                       single_filler, single_newline,
│                                       split_okay, split_ack)
│   ├── fig_setups.py                  Fig 7 (prompt-variant illustrations)
│   ├── fig_spectrum.py                Fig 8 (bar chart of swings per variant)
│   ├── fig_por_cross_model.py         Fig 6 (cross-model scatter, new metric)
│   ├── fig_por_by_domain.py           Fig 5 + 31 per-config appendix grids
│   └── gen_raw_swings_table.py        raw-swings appendix table
├── results/
│   └── revision1_2026-11/             scored JSON per (model, variant)
├── launchers/
│   └── r1_*.sh                        shell scripts used to drive the runs
└── logs/
    └── r1_local_*.log                 run logs
```

## Reproducing the paper's new figures and table

The `scripts/` entries expect to be run from a repo root that also
contains the original-submission code (specifically
`natural_language_experiments/multi_domain_boundary.py` and
`natural_language_experiments/domain_meta.py`), because the variant
runner imports from those. The shipped JSONs in `results/` are enough
to redraw the figures and regenerate the appendix table without a GPU:

```bash
# Figures 5, 6, and the 31 per-config appendix grids
python scripts/fig_por_by_domain.py
python scripts/fig_por_cross_model.py

# Figures 7 and 8 (7-variant spectrum)
python scripts/fig_setups.py
python scripts/fig_spectrum.py

# Raw-swings appendix table (LaTeX source)
python scripts/gen_raw_swings_table.py
```

## Re-running the 7 variants (requires GPU)

The 7-variant runner reads the same `DOMAINS` as the main NL experiment
and writes one JSON per `(model, variant)` under
`results/revision1_2026-11/`.

```bash
LMMU_MODEL="Qwen/Qwen2.5-1.5B-Instruct" \
LMMU_VARIANT="single_nobound" \
python scripts/multi_domain_boundary_r1.py
```

The shell scripts in `launchers/` are the exact commands used during
the revision round (sequential OLMo runs, Gemma split_ack CPU
fallback).

## Anonymization

User-identifying paths in launcher scripts have been replaced with
`<path>` placeholders, matching the convention used in the original
supplementary.
