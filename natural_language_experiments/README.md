# Natural-language boundary experiments

Code and data for the natural-language sweep of the LMMU ICLR 2027 paper
(see `../paper/iclr2027/iclr2027_conference.tex` for the manuscript).

## Environment

Python 3.12; deps pinned in `requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproduce the figures

The paper's Section 4.2 figures are produced by the scripts below. Run
from this `cluster/` directory (they read from `results/` here):

```bash
# Fig 5 (per-domain scatter, Qwen 2.5 1.5B-Instruct) + all 31 per-config
# grids -> results/norm_by_domain_2026-09-24/
python fig_norm_swing_by_domain.py

# Fig 6 (per-model aggregate scatter)
python fig_norm_swing.py

# Fig 4 diagram (Qwen greedy on the Adult Census example)
python fig_main_experiment_diagram.py

# Robustness appendix figure
python fig_robustness_formats.py

# Paper LaTeX snippets
python gen_paper_snippets.py
python gen_models_appendix.py
```

Dated snapshots of the paper's four main figures are in
`results/figures/`. To update the paper, copy the produced PNG/TeX
files into `../paper/iclr2027/`.

## Rerun the sweeps

Two runners produce the source data:

- `multi_domain_boundary.py` — main runner: for each configuration and
  each (domain, fact-pair) score four conditions (single/split-turn x
  LOW-first/HIGH-first) via joint-token log-probability over the domain's
  bucket set. Emits `single_swing` and `split_swing` per pair.
- `single_fact_runner.py` — single-fact runner: same scoring, but each
  prompt contains only the HIGH or only the LOW fact (no boundary, no
  competing fact). Emits `E_high` and `E_low` used in the normalized
  swing.
- `robustness_formats.py` — main runner under four answer-elicitation
  formats (bare / wrapped / mc / more_or_less). Set `LMMU_FORMAT` per
  run.

Configuration lives in `multi_domain_boundary.py` (`MODELS`, `DOMAINS`).
`domain_meta.py` holds the human-readable metadata plus
`DROPPED = {er_wait_time, election_vote_share, stock_price,
legal_settlement, bike_share_real, moral_machine}` -- the six domains
excluded from paper reporting (`kept_domains()` returns the paper's 14).

## Cluster jobs

SLURM launchers used on the AMD MI210 cluster live under `slurm/`. They
read `$WORK` (workspace root), `$HF_HOME` (HuggingFace cache), and
`$LMMU_CLUSTER` (ssh alias for the dispatcher script). All scripts set
`PYTHONHASHSEED=0` so the MC-format randomized letter mapping is
deterministic across reruns.

- `slurm/submit_single_fact.sh` — dispatcher for the single-fact sweep
  (31 configs).
- `slurm/run_single_fact.slurm` — per-config single-fact template.
- `slurm/run_multi_domain.slurm` — main sweep template.
- `slurm/run_multi_domain_wrap.slurm` — main sweep under one
  answer-elicitation format (used for the robustness appendix).

## Data provenance and caveats

- `results/multi_domain_boundary.json` accumulates over history: it
  contains 46 configurations x 20 domains, but the paper reads only 31
  configurations (listed in `fig_norm_swing.py::CONFIGS`) and 14 domains
  (filtered via `DROPPED`). Non-paper configs and domains are ignored.
- 4 of the 31 paper configurations were not re-run in the current dated
  folder; their JSONs and provenance point at
  `results/reverify_2026-09-19/`, which is included here for
  completeness.
- The MC (`multiple choice`) robustness file used a random letter-to-
  bucket mapping keyed on Python's non-deterministic `hash()` at
  original run time; setting `PYTHONHASHSEED=0` (as the SLURM does now)
  makes future re-runs deterministic, but they will not exactly match
  the shipped MC numbers.
- `results/robustness_2026-09-20/bare/*` is an independent re-run of the
  main sweep under the bare format. It is close but not byte-identical
  to the same-config entries in `multi_domain_boundary.json`.

## Files

Python (all under `cluster/`):

- `domain_meta.py` — 20-domain metadata + `DROPPED` + `kept_domains()`.
- `multi_domain_boundary.py` — main runner (MODELS, DOMAINS,
  expected_value, build_prompt).
- `single_fact_runner.py` — HIGH-only / LOW-only single-fact runner.
- `robustness_formats.py` — main runner under one of the four
  answer-elicitation formats.
- `fig_norm_swing.py` — Fig 6 (one dot per model).
- `fig_norm_swing_by_domain.py` — Fig 5 (Qwen 2.5 1.5B-Instruct) + all
  31 per-config appendix grids.
- `fig_main_experiment_diagram.py` — Fig 4 diagram source.
- `fig_robustness_formats.py` — robustness appendix figure.
- `gen_paper_snippets.py` — writes `paper_domain_table.tex`,
  `paper_domain_appendix.tex`, `paper_amp_appendix.tex`.
- `gen_models_appendix.py` — writes `paper_models_appendix.tex`.
- `gen_openended_samples.py` — diagnostic greedy completions on the four
  real-data domains.
- `gen_diagram_qwen.py` — the specific Qwen greedy call whose output
  appears in Fig 4.
- `robustness_answer_wrap.py` — wrapped-answer scoring variant.

Data (under `cluster/results/`):

- `multi_domain_boundary.json` — main-run scored outputs (46 configs).
- `single_fact_2026-09-24/*.json` — single-fact outputs (31 configs).
- `norm_swing_summary.json` — per-config aggregated normalized swing.
- `norm_by_domain_2026-09-24/*.png` — 31 per-config domain grids.
- `robustness_2026-09-20/{bare,wrapped,mc,more_or_less}/*.json` —
  robustness sweep per (format, config).
- `reverify_2026-09-19/*.json` — provenance for the four log-covered
  paper configs.
- `figures/` — dated snapshots of the four paper figures.
