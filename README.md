# Discourse Boundaries Shape Context Retrieval in Language Models

Code, data, and logs for the paper:

> **Discourse Boundaries Shape Context Retrieval in Language Models.**
> Matthew DosSantos DiSorbo, Kieran Murphy, Harang Ju. arXiv, 2026.

Reproduces the three experimental sections of the paper.

## Layout

```
.
├── natural_language_experiments/        # Section 4.2 + related appendices
│   ├── README.md                        (start here for the NL experiments)
│   ├── requirements.txt                 pinned deps for the NL half
│   ├── *.py                             runners + figure/LaTeX generators
│   ├── slurm/                           SLURM launchers
│   └── results/                         scored JSONs, per-config figures,
│                                        dated snapshots of paper figures,
│                                        recall-probe and diagram provenance logs
│
├── synthetic_and_mechanism_experiments/ # Section 4.1
│   ├── README.md                        (start here for the synthetic experiments)
│   ├── requirements.txt                 pinned deps for this half
│   ├── common.py                        model registry + pinned HF revisions
│   ├── build_unigram_counts.py
│   ├── unigram_counts/                  per-tokenizer unigram counts
│   ├── single_retrieval/                boundary_scan.py + plot script
│   ├── dual_retrieval/                  newline_scan.py + plot script
│   ├── mechanism/                       attention scan + path-patching code
│   └── results/                         per-model JSONs + mechanism data
│
└── revision1_additions/                 # Section 4.3 (new in revision 1)
    ├── README.md                        (start here for the 7-variant experiment)
    ├── scripts/                         7-variant runner + figure/table generators
    ├── results/revision1_2026-11/       scored JSON per (model, variant)
    ├── launchers/                       shell scripts used to drive the runs
    └── logs/                            run logs
```

The three parts are independent; each has its own README,
`requirements.txt`, and reproduction commands. All scored data is shipped
so every figure in the paper can be redrawn without a GPU.

## License

Released under the MIT License. See [LICENSE](LICENSE).

## Citation

```bibtex
@article{disorbo2026discourse,
  title={Discourse Boundaries Shape Context Retrieval in Language Models},
  author={DosSantos DiSorbo, Matthew and Murphy, Kieran and Ju, Harang},
  year={2026},
  journal={arXiv preprint}
}
```
