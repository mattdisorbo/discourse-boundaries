# Boundary tokens and induction retrieval

Code to reproduce two experiments:

| figure | experiment | code |
|---|---|---|
| `bdryscan_scatter.png` | **single-context retrieval**: effect of 26 boundary conditions, written just before the first occurrence of a cue or just before the query, on log P(continuation), across 12 checkpoints | `single_retrieval/` |
| `nlkgrid.png` | **dual-context retrieval**: effect of a single newline at every filler position on log P of each of two competing continuations, for 5 models × cue length \|K\| ∈ {1, 3, 6} | `dual_retrieval/` |

## Setup

```bash
pip install -r requirements.txt
```

A CUDA GPU is required to run the experiments (all results were produced on a single 24 GB GPU). All models
are downloaded from the Hugging Face Hub at the commits pinned in `common.py`.
`google/gemma-4-E2B-it` is gated, so you must accept its license on the Hub and log in
(`huggingface-cli login`) before running it.

## Figures from the included results

The per-model results behind both figures are included in `results/`, so the figures
can be redrawn without a GPU:

```bash
python single_retrieval/plot_boundary_scan.py    # -> figures/bdryscan_scatter.png
python dual_retrieval/plot_newline_grid.py       # -> figures/nlkgrid.png
```

## Reproducing

Run everything from the repository root. Re-running an experiment overwrites the
matching file in `results/`.

```bash
bash single_retrieval/run_all.sh     # ~45 min  -> figures/bdryscan_scatter.png
bash dual_retrieval/run_all.sh       # ~12 h    -> figures/nlkgrid.png
```

Each run writes one JSON per model (or per model × |K|) to `results/`, and the plot
scripts read from there. You can also run a single model:

```bash
python single_retrieval/boundary_scan.py --model qwen_base
python dual_retrieval/newline_scan.py   --model qwen_base --k 3
```

## Task construction

**Token pool.** Filler, cue and continuation tokens are drawn from a mid-frequency
pool built for each tokenizer (`common.token_pool`). Tokens are ranked by unigram count
over the first 20,000 documents of a pinned OpenWebText sample, and ranks 1000–19999
are kept, after removing special tokens, incomplete UTF-8 byte pieces, BOS and the
newline token. The counts ship in `unigram_counts/`. To rebuild them:
`python build_unigram_counts.py`.

**Sequences.** In each item every token is drawn without replacement, so the repeated
cue `K` (|K| tokens) is the only repeated content. Boundaries **replace** filler tokens
rather than being inserted, so the length and the position of every other token are
unchanged. All effects are paired within-item differences against the same item with
no boundary. We report the mean ± SE over n = 512 items. Items are generated from
seed 0, so they are identical across conditions and runs.

**Single retrieval** (`single_retrieval/boundary_scan.py`):

```
<BOS> F1(32) K X F2(128) K         read at the final K, score log P(X)
            ^pre1       ^pre2      boundary slot: the filler token just before each K
```

There are 22 single-token boundaries (punctuation, whitespace, words). There are also
four length-matched chat-template conditions: the family's own user→assistant
boundary, the same tokens shuffled, shuffled with the final `\n` held in place, and
fresh random filler of the same length as a null. The template is taken from the
family's instruction-tuned tokenizer, as the longest common suffix of two chat-template
renderings. Families without a chat template (GPT-2, GPT-Neo, Pythia) use
`"\n\nAssistant:\n\nHuman:"`.

**Dual retrieval** (`dual_retrieval/newline_scan.py`):

```
<BOS> F1(32) K X F2(128) K Y F3(128) K      read at the final K, score log P(X), log P(Y)
```

One newline at a time replaces the token at BOS or at a single position in F1, F2 or
F3, and every such position is scanned.

**Precision.** GPT-2 runs in float32 and all other models in bfloat16 (see
`common.MODELS`). Batch size is 32 throughout. Batch composition can change bfloat16
results in the last digits.

## Layout

```
common.py                   model registry (hub ids + pinned revisions), token pool, loading
build_unigram_counts.py     regenerates unigram_counts/*.npy
unigram_counts/             unigram counts per tokenizer
results/                    the results behind both figures (JSON, one per model / model x |K|)
single_retrieval/           boundary_scan.py, plot_boundary_scan.py, run_all.sh
dual_retrieval/             newline_scan.py, plot_newline_grid.py, run_all.sh
```
