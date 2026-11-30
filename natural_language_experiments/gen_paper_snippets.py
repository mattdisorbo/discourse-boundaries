"""Generate LaTeX snippets for the paper:
 - paper_domain_table.tex        : compact table of the 14 kept domains
   (title, description, source with hyperref link)
 - paper_domain_appendix.tex     : full 10-pair-per-domain fact set
 - paper_amp_appendix.tex        : per-configuration normalized-swing grids

Also prints a code->title mapping so the JSON key <-> paper title mapping is
preserved.
"""
from __future__ import annotations

import json
from pathlib import Path

from domain_meta import DOMAINS_META, CODE_TO_META, DROPPED

DOMAINS_META = [d for d in DOMAINS_META if d["code"] not in DROPPED]

MAIN_JSON = Path("results/multi_domain_boundary.json")

FAMILY_LABELS = [
    ("qwen",    "Qwen 2.5"),
    ("smollm",  "SmolLM2"),
    ("falcon",  "Falcon 3"),
    ("olmo",    "OLMo 2"),
    ("gemma4",  "Gemma 4"),
    ("pythia",  "Pythia"),
]


def latex_escape(s: str) -> str:
    out = s
    out = out.replace("\\", "\\textbackslash{}")
    out = out.replace("&", "\\&")
    out = out.replace("%", "\\%")
    out = out.replace("$", "\\$")
    out = out.replace("#", "\\#")
    out = out.replace("_", "\\_")
    out = out.replace("{", "\\{")
    out = out.replace("}", "\\}")
    out = out.replace("~", "\\textasciitilde{}")
    out = out.replace("^", "\\textasciicircum{}")
    return out


def category_label(cat: str) -> str:
    return {
        "synthetic": "Synthetic",
        "real-styled": "Real datasets (styled fact-pairs)",
        "real-same-entity": "Real datasets (both facts from the same row)",
    }.get(cat, cat)


def source_cell(d: dict) -> str:
    """Return LaTeX for the source cell: citation + hyperref link, or em-dash
    for synthetic domains."""
    if "citation" not in d:
        return "---"
    cite = latex_escape(d["citation"])
    url = d.get("source_url")
    if url:
        return f"{cite} \\href{{{url}}}{{[link]}}"
    return cite


def make_domain_table() -> str:
    """3-column table: Title / Description / Source. Verbatim first-pair
    examples are shown in the appendix fact-pair listings."""
    lines = []
    lines.append(r"\begin{table}[h]")
    lines.append(r"\centering")
    lines.append(r"\small")
    lines.append(r"\caption{The 14 quantitative domains used in the natural-language experiments. Each domain has 10 fact-pairs; verbatim listings are in Appendix~\ref{app:domain-facts}.}")
    lines.append(r"\label{tab:domains}")
    lines.append(r"\begin{tabularx}{\textwidth}{@{}p{3.2cm} X p{3.6cm}@{}}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Title} & \textbf{Description} & \textbf{Source} \\")
    lines.append(r"\midrule")

    for cat in ["real-same-entity", "real-styled", "synthetic"]:
        rows = [d for d in DOMAINS_META if d["category"] == cat]
        if not rows: continue
        lines.append(r"\multicolumn{3}{l}{\emph{" + category_label(cat) + r"}} \\")
        for d in rows:
            lines.append(
                f"{latex_escape(d['title'])} & "
                f"{latex_escape(d['description'])} & "
                f"{source_cell(d)} \\\\"
            )
        lines.append(r"\midrule")
    if lines[-1] == r"\midrule":
        lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabularx}")
    lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"


def make_facts_appendix() -> str:
    """One subsection per domain, with all 10 verbatim fact-pairs pulled from
    the actual runner JSON. Ordering: real-same-entity, real-styled, synthetic."""
    data = json.loads(MAIN_JSON.read_text())
    ref_config = "Qwen/Qwen2.5-1.5B-Instruct"
    if ref_config not in data:
        ref_config = next(k for k in data if k != "_meta")
    ref = data[ref_config]

    lines = []
    lines.append(r"\subsection{Full fact-pair listings per domain}")
    lines.append(r"\label{app:domain-facts}")
    lines.append("")
    lines.append(r"Each domain has 10 (HIGH, LOW) fact-pairs. HIGH facts suggest an answer at the upper end of the domain's value range; LOW facts suggest an answer at the lower end. The pairs below are the exact strings scored by our runner.")
    lines.append("")
    lines.append(r"\paragraph{Construction of fact-pairs for real-data domains.} For each of the four real-data domains (Adult Census, MovieLens users, California Housing, Wine Quality) we identify pairs of features in the source dataset that push predictions in opposite directions. For example, for Adult Census we treat education levels of `Bachelors', `Masters', and `Doctorate' as high-income signals and `Preschool' through 12th grade as low-income signals; `Exec-managerial' and `Prof-specialty' occupations as high vs.\ `Handlers-cleaners' and `Other-service' as low; and hours-per-week $\geq 55$ as high vs.\ $\leq 25$ as low. For each instance in the dataset that carries \emph{both} a high-signal and a low-signal feature simultaneously, we use those two features as the (HIGH, LOW) fact-pair.")
    lines.append("")

    # Order: real-same-entity, then real-styled, then synthetic.
    ordered = ([d for d in DOMAINS_META if d["category"] == "real-same-entity"] +
               [d for d in DOMAINS_META if d["category"] == "real-styled"] +
               [d for d in DOMAINS_META if d["category"] == "synthetic"])

    for d in ordered:
        code = d["code"]
        if code not in ref or "items" not in ref[code]:
            continue
        lines.append(r"\subsubsection{" + latex_escape(d["title"]) + r" (\texttt{" + latex_escape(code) + r"})}")
        lines.append(latex_escape(d["description"]))
        lines.append("")
        lines.append(r"\begin{tabularx}{\textwidth}{@{}p{0.4cm} X X@{}}")
        lines.append(r"\toprule")
        lines.append(r"\# & \textbf{HIGH fact} & \textbf{LOW fact} \\")
        lines.append(r"\midrule")
        for i, item in enumerate(ref[code]["items"], 1):
            lines.append(f"{i} & {latex_escape(item['high'])} & {latex_escape(item['low'])} \\\\")
        lines.append(r"\bottomrule")
        lines.append(r"\end{tabularx}")
        lines.append(r"\vspace{0.5em}")
        lines.append("")
    return "\n".join(lines) + "\n"


CONFIGS_BY_FAMILY = {
    "qwen":   [("Qwen 2.5 1.5B", "Qwen/Qwen2.5-1.5B"),
               ("Qwen 2.5 1.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"),
               ("Qwen 2.5 3B", "Qwen/Qwen2.5-3B"),
               ("Qwen 2.5 3B-Instruct", "Qwen/Qwen2.5-3B-Instruct"),
               ("Qwen 2.5 7B", "Qwen/Qwen2.5-7B"),
               ("Qwen 2.5 7B-Instruct", "Qwen/Qwen2.5-7B-Instruct")],
    "smollm": [("SmolLM2 135M", "HuggingFaceTB/SmolLM2-135M"),
               ("SmolLM2 135M-Instruct", "HuggingFaceTB/SmolLM2-135M-Instruct"),
               ("SmolLM2 360M", "HuggingFaceTB/SmolLM2-360M"),
               ("SmolLM2 360M-Instruct", "HuggingFaceTB/SmolLM2-360M-Instruct"),
               ("SmolLM2 1.7B", "HuggingFaceTB/SmolLM2-1.7B"),
               ("SmolLM2 1.7B-Instruct", "HuggingFaceTB/SmolLM2-1.7B-Instruct")],
    "falcon": [("Falcon 3 1B-Base", "tiiuae/Falcon3-1B-Base"),
               ("Falcon 3 1B-Instruct", "tiiuae/Falcon3-1B-Instruct"),
               ("Falcon 3 3B-Base", "tiiuae/Falcon3-3B-Base"),
               ("Falcon 3 3B-Instruct", "tiiuae/Falcon3-3B-Instruct"),
               ("Falcon 3 7B-Base", "tiiuae/Falcon3-7B-Base"),
               ("Falcon 3 7B-Instruct", "tiiuae/Falcon3-7B-Instruct"),
               ("Falcon 3 10B-Base", "tiiuae/Falcon3-10B-Base"),
               ("Falcon 3 10B-Instruct", "tiiuae/Falcon3-10B-Instruct")],
    "olmo":   [("OLMo 2 1B", "allenai/OLMo-2-0425-1B"),
               ("OLMo 2 1B-Instruct", "allenai/OLMo-2-0425-1B-Instruct"),
               ("OLMo 2 7B", "allenai/OLMo-2-1124-7B"),
               ("OLMo 2 7B-Instruct", "allenai/OLMo-2-1124-7B-Instruct"),
               ("OLMo 2 13B", "allenai/OLMo-2-1124-13B"),
               ("OLMo 2 13B-Instruct", "allenai/OLMo-2-1124-13B-Instruct")],
    "gemma4": [("Gemma 4 E2B", "google/gemma-4-E2B"),
               ("Gemma 4 E2B-it", "google/gemma-4-E2B-it"),
               ("Gemma 4 E4B", "google/gemma-4-E4B"),
               ("Gemma 4 E4B-it", "google/gemma-4-E4B-it")],
    "pythia": [("Pythia 2.8B", "EleutherAI/pythia-2.8b")],
}


def make_norm_appendix() -> str:
    """One subsection per family, listing the per-config domain-grid figures.
    Each config gets its own figure (14 domain panels)."""
    lines = []
    lines.append(r"\subsection{Per-configuration normalized-swing grids}")
    lines.append(r"\label{app:per-config-norm}")
    lines.append("")
    lines.append(r"For every configuration we plot the 14 domains as a grid. Each panel shows the domain's 10 fact-pairs as $(x, y) = (\widetilde{\Delta}_{\text{single}}, \widetilde{\Delta}_{\text{split}})$: the single-turn and split-turn order swings, both divided by that pair's own single-fact gap $E_H - E_L$. Filled markers are pairs where the model discriminates HIGH from LOW (single-fact gap is at least 5\% of the domain's bucket range); hollow markers are `weak' pairs where the normalization is unstable; triangles are pairs clipped to $\pm 1.5$. Points above $y=x$ show boundary amplification.")
    lines.append("")
    for slug, family_name in FAMILY_LABELS:
        lines.append(r"\subsubsection{" + latex_escape(family_name) + r"}")
        lines.append("")
        for label, mname in CONFIGS_BY_FAMILY.get(slug, []):
            safe = mname.replace("/", "__")
            lines.append(r"\begin{figure}[h]")
            lines.append(r"\centering")
            lines.append(r"\includegraphics[width=\textwidth]{figures/norm_by_domain/" + safe + r".png}")
            lines.append(r"\caption{" + latex_escape(label) + r": per-domain normalized-swing scatter.}")
            lines.append(r"\label{fig:norm_" + safe.lower() + r"}")
            lines.append(r"\end{figure}")
            lines.append(r"\clearpage")
            lines.append("")
    return "\n".join(lines) + "\n"


make_amp_appendix = make_norm_appendix  # keep the include line stable


def main():
    Path("paper_domain_table.tex").write_text(make_domain_table())
    print("wrote paper_domain_table.tex")

    Path("paper_domain_appendix.tex").write_text(make_facts_appendix())
    print("wrote paper_domain_appendix.tex")

    Path("paper_amp_appendix.tex").write_text(make_amp_appendix())
    print("wrote paper_amp_appendix.tex")

    print()
    print("Code -> Title mapping:")
    for d in DOMAINS_META:
        cite = f"  [{d.get('citation', '-')}]" if 'citation' in d else ""
        print(f"  {d['code']:<22}  {d['title']}{cite}")


if __name__ == "__main__":
    main()
