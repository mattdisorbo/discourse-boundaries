"""Generate the raw-swings appendix table.

For every (model, domain) cell, output a row with:
  mean single swing = mean(E_single[LH] - E_single[HL])
  mean split swing  = mean(E_split[LH]  - E_split[HL])
  mean single-fact gap  = mean(E_H - E_L)
  +/- 1 SE across the 10 fact-pairs per cell, for all three quantities.
  n = number of fact-pairs with valid values (nominally 10).

Writes a self-contained appendix file at
revision1/paper/iclr2027/paper_raw_swings_appendix.tex that an \\input
line in each main tex file picks up.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from domain_meta import DROPPED, CODE_TO_TITLE, kept_domains  # type: ignore

MAIN_JSON   = Path("results/multi_domain_boundary.json")
SFACT_DIR   = Path("results/single_fact_2026-09-24")
OUT         = Path("revision1/paper/iclr2027/paper_raw_swings_appendix.tex")

CONFIGS = [
    ("Pythia 2.8B",            "EleutherAI/pythia-2.8b"),
    ("Qwen 2.5 1.5B",          "Qwen/Qwen2.5-1.5B"),
    ("Qwen 2.5 1.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"),
    ("Qwen 2.5 3B",            "Qwen/Qwen2.5-3B"),
    ("Qwen 2.5 3B-Instruct",   "Qwen/Qwen2.5-3B-Instruct"),
    ("Qwen 2.5 7B",            "Qwen/Qwen2.5-7B"),
    ("Qwen 2.5 7B-Instruct",   "Qwen/Qwen2.5-7B-Instruct"),
    ("SmolLM2 135M",           "HuggingFaceTB/SmolLM2-135M"),
    ("SmolLM2 135M-Instruct",  "HuggingFaceTB/SmolLM2-135M-Instruct"),
    ("SmolLM2 360M",           "HuggingFaceTB/SmolLM2-360M"),
    ("SmolLM2 360M-Instruct",  "HuggingFaceTB/SmolLM2-360M-Instruct"),
    ("SmolLM2 1.7B",           "HuggingFaceTB/SmolLM2-1.7B"),
    ("SmolLM2 1.7B-Instruct",  "HuggingFaceTB/SmolLM2-1.7B-Instruct"),
    ("Falcon 3 1B-Base",       "tiiuae/Falcon3-1B-Base"),
    ("Falcon 3 1B-Instruct",   "tiiuae/Falcon3-1B-Instruct"),
    ("Falcon 3 3B-Base",       "tiiuae/Falcon3-3B-Base"),
    ("Falcon 3 3B-Instruct",   "tiiuae/Falcon3-3B-Instruct"),
    ("Falcon 3 7B-Base",       "tiiuae/Falcon3-7B-Base"),
    ("Falcon 3 7B-Instruct",   "tiiuae/Falcon3-7B-Instruct"),
    ("Falcon 3 10B-Base",      "tiiuae/Falcon3-10B-Base"),
    ("Falcon 3 10B-Instruct",  "tiiuae/Falcon3-10B-Instruct"),
    ("OLMo 2 1B",              "allenai/OLMo-2-0425-1B"),
    ("OLMo 2 1B-Instruct",     "allenai/OLMo-2-0425-1B-Instruct"),
    ("OLMo 2 7B",              "allenai/OLMo-2-1124-7B"),
    ("OLMo 2 7B-Instruct",     "allenai/OLMo-2-1124-7B-Instruct"),
    ("OLMo 2 13B",             "allenai/OLMo-2-1124-13B"),
    ("OLMo 2 13B-Instruct",    "allenai/OLMo-2-1124-13B-Instruct"),
    ("Gemma 4 E2B",            "google/gemma-4-E2B"),
    ("Gemma 4 E2B-it",         "google/gemma-4-E2B-it"),
    ("Gemma 4 E4B",            "google/gemma-4-E4B"),
    ("Gemma 4 E4B-it",         "google/gemma-4-E4B-it"),
]


def safe(m): return m.replace("/", "__")


def _mean_se(vals):
    a = np.asarray(vals, dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return None, None, 0
    m  = float(a.mean())
    se = float(a.std(ddof=1) / np.sqrt(a.size)) if a.size > 1 else 0.0
    return m, se, int(a.size)


def _fmt(m, se):
    """LaTeX-friendly 'mean +/- se' with 3 significant figures."""
    if m is None:
        return "---"
    av = max(abs(m), abs(se) if se is not None else 0.0, 1e-30)
    exp = int(np.floor(np.log10(av)))
    # Use scientific when |mean| >= 1e4 or < 1e-2, otherwise fixed.
    if abs(m) >= 1e4 or (abs(m) > 0 and abs(m) < 1e-2):
        return f"${m:.2e} \\pm {se:.1e}$".replace("e+0", "e+").replace("e-0", "e-")
    # Choose decimals so SE shows 2 sig figs.
    if se > 0:
        se_exp = int(np.floor(np.log10(se)))
        decimals = max(0, 1 - se_exp)
    else:
        decimals = 3
    decimals = min(decimals, 4)
    return f"${m:.{decimals}f} \\pm {se:.{decimals}f}$"


def main():
    main_data = json.loads(MAIN_JSON.read_text())
    domains = kept_domains()

    rows = []  # (model_label, domain_title, single_m, single_se,
               #   split_m, split_se, gap_m, gap_se, n)
    for mlabel, mname in CONFIGS:
        if mname not in main_data:
            continue
        sf_path = SFACT_DIR / f"{safe(mname)}.json"
        sf_data = json.loads(sf_path.read_text()) if sf_path.exists() else {}
        for dcode in domains:
            if dcode not in main_data[mname] or "items" not in main_data[mname][dcode]:
                continue
            items = main_data[mname][dcode]["items"]
            singles = [it["single_swing"] for it in items]
            splits  = [it["split_swing"]  for it in items]
            sf_items = sf_data.get(dcode, {}).get("items", [])
            gaps = [sp["e_high"] - sp["e_low"] for sp in sf_items]
            s_m, s_se, s_n = _mean_se(singles)
            p_m, p_se, _   = _mean_se(splits)
            g_m, g_se, g_n = _mean_se(gaps)
            rows.append((mlabel, CODE_TO_TITLE.get(dcode, dcode),
                         s_m, s_se, p_m, p_se, g_m, g_se, s_n))

    # Build LaTeX
    lines = [
        r"\subsection{Raw single- and split-turn swings, single-fact gaps}",
        r"\label{app:raw-swings}",
        r"",
        r"Table~\ref{tab:raw-swings} reports per-(configuration, domain) means"
        r" and $\pm 1$~SE across the 10 fact-pairs per cell for three raw"
        r" quantities: the single-turn order swing"
        r" $\overline{E_{\text{single}}[LH] - E_{\text{single}}[HL]}$, the"
        r" split-turn order swing"
        r" $\overline{E_{\text{split}}[LH] - E_{\text{split}}[HL]}$, and the"
        r" single-fact gap $\overline{E_H - E_L}$ (from single-fact HIGH-only"
        r" / LOW-only prompts). The two raw swings are the numerators of the"
        r" proportion-of-range metric used in the main text; the single-fact"
        r" gap was the denominator of the prior normalized-swing metric and"
        r" is reported here for completeness and to enable comparison with"
        r" earlier analyses. Units are the native scale of each domain"
        r" (e.g.\ dollars for income). $n$ is the number of fact-pairs with"
        r" valid values in that cell.",
        r"",
        r"\begingroup",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\renewcommand{\arraystretch}{1.05}",
        r"\begin{longtable}{p{1.5in} p{1.1in} r r r r}",
        r"\caption{Per-cell raw swings and single-fact gaps "
        r"(mean $\pm 1$~SE across the 10 fact-pairs per cell).} "
        r"\label{tab:raw-swings} \\",
        r"\toprule",
        r"Configuration & Domain & Single swing & Split swing & $E_H - E_L$ & $n$ \\",
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        r"Configuration & Domain & Single swing & Split swing & $E_H - E_L$ & $n$ \\",
        r"\midrule",
        r"\endhead",
        r"\midrule",
        r"\multicolumn{6}{r}{\textit{continued on next page}} \\",
        r"\endfoot",
        r"\bottomrule",
        r"\endlastfoot",
    ]
    prev_model = None
    for (mlabel, dtitle, s_m, s_se, p_m, p_se, g_m, g_se, n) in rows:
        model_cell = mlabel if mlabel != prev_model else ""
        if model_cell == "" and prev_model is not None:
            pass  # keep clean -- no horizontal separator between domains
        if mlabel != prev_model and prev_model is not None:
            lines.append(r"\midrule")
        lines.append(
            f"{model_cell} & {dtitle} & "
            f"{_fmt(s_m, s_se)} & {_fmt(p_m, p_se)} & "
            f"{_fmt(g_m, g_se)} & {n} \\\\"
        )
        prev_model = mlabel
    lines += [
        r"\end{longtable}",
        r"\endgroup",
        r"",
    ]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines))
    print(f"wrote {OUT} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
