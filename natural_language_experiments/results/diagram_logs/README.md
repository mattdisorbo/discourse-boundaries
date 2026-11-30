# Fig 1 (main-experiment diagram) provenance logs

Verbatim greedy-decoded Qwen 2.5 1.5B-Instruct outputs that appear in
Figure 1 of the paper, plus the diagnostic probes I ran while picking
the example.

- **`qwen_diagram_survey.log`** -- the run that produced the outputs
  used in the shipped diagram. Grep for `adult_income_real p3
  (capital gains vs 5th/6th grade)`; the four blocks (HL/LH x
  single/split) contain the verbatim responses that the diagram
  quotes (with `[...]` marking elided middle sentences).
- **`qwen_diagram_reproduction.log`** -- earlier reproduction log
  against the MovieLens example (before we switched to Adult Census).
  Kept for provenance of the intermediate diagram iterations.
- **`qwen_recall_probe.log`** -- follow-up probe showing that after
  every split-turn response the model recalls both facts verbatim
  when asked, confirming the boundary shifts weighting during
  generation rather than destroying earlier context. Not reported in
  the paper.

Reproduce with `python gen_diagram_qwen.py` and
`python gen_diagram_qwen_survey.py` from `cluster/`. Greedy decoding
at temperature 0 is deterministic, so future runs byte-match these
logs.
