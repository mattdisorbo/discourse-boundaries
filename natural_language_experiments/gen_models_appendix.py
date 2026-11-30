"""Generate a paper appendix listing:
 - every config we run, with its HuggingFace repo ID and chat-template family
 - the per-domain system prompts used across all configs (identical prompts
   for all configs by design; the same string is scored under every chat
   template).

Writes:
    paper_models_appendix.tex

Family label -> chat-template description used at runtime (see
multi_domain_boundary.build_prompt).
"""
from __future__ import annotations

from pathlib import Path

from multi_domain_boundary import MODELS, DOMAINS
from domain_meta import DOMAINS_META, DROPPED

# Only include configs we actually ship results for in the paper.
CONFIG_ORDER = [
    "Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-3B",  "Qwen/Qwen2.5-3B-Instruct",
    "Qwen/Qwen2.5-7B",  "Qwen/Qwen2.5-7B-Instruct",
    "HuggingFaceTB/SmolLM2-135M",  "HuggingFaceTB/SmolLM2-135M-Instruct",
    "HuggingFaceTB/SmolLM2-360M",  "HuggingFaceTB/SmolLM2-360M-Instruct",
    "HuggingFaceTB/SmolLM2-1.7B",  "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    "tiiuae/Falcon3-1B-Base",  "tiiuae/Falcon3-1B-Instruct",
    "tiiuae/Falcon3-3B-Base",  "tiiuae/Falcon3-3B-Instruct",
    "tiiuae/Falcon3-7B-Base",  "tiiuae/Falcon3-7B-Instruct",
    "tiiuae/Falcon3-10B-Base", "tiiuae/Falcon3-10B-Instruct",
    "allenai/OLMo-2-0425-1B",  "allenai/OLMo-2-0425-1B-Instruct",
    "allenai/OLMo-2-1124-7B",  "allenai/OLMo-2-1124-7B-Instruct",
    "allenai/OLMo-2-1124-13B", "allenai/OLMo-2-1124-13B-Instruct",
    "google/gemma-4-E2B",  "google/gemma-4-E2B-it",
    "google/gemma-4-E4B",  "google/gemma-4-E4B-it",
    "EleutherAI/pythia-2.8b",
]

# Human-readable description of the chat-template branch used at runtime.
FAMILY_TEMPLATE_DESC = {
    "qwen":   "ChatML via the tokenizer's built-in \\texttt{chat\\_template}: \\texttt{<|im\\_start|>role} / \\texttt{<|im\\_end|>} markers. Used by the Qwen 2.5, SmolLM2, Falcon 3, and OLMo 2 configurations.",
    "gemma":  "Gemma chat template via the tokenizer's built-in \\texttt{chat\\_template}: \\texttt{<start\\_of\\_turn>role} / \\texttt{<end\\_of\\_turn>} markers, with the system string prepended to the first user turn (Gemma's template does not accept a separate system role). Falls back to the plain-text format below if the tokenizer ships without a \\texttt{chat\\_template}.",
    "pythia": "Plain text: \\texttt{System: ...\\textbackslash n\\textbackslash nHuman: ...\\textbackslash n\\textbackslash nAssistant:} -- used for Pythia 2.8B, which is a pretrained base model with no chat template.",
}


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


def build_config_table() -> str:
    spec_by_name = {m["name"]: m for m in MODELS}
    lines = []
    lines.append(r"\begin{table}[h]")
    lines.append(r"\centering")
    lines.append(r"\small")
    lines.append(r"\caption{Configurations included in the paper: HuggingFace repository IDs and the chat-template family applied at inference. All configurations are scored with the same system prompts (Table~\ref{tab:system-prompts}). The chat-template branch is chosen from the \texttt{family} field in our config; family details are given below the table.}")
    lines.append(r"\label{tab:configs}")
    lines.append(r"\begin{tabularx}{\textwidth}{@{}X l@{}}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{HuggingFace repository} & \textbf{Chat-template family} \\")
    lines.append(r"\midrule")
    for mname in CONFIG_ORDER:
        spec = spec_by_name.get(mname)
        if spec is None:
            continue
        fam = spec["family"]
        lines.append(f"\\texttt{{{latex_escape(mname)}}} & {latex_escape(fam)} \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabularx}")
    lines.append(r"\end{table}")
    lines.append("")
    lines.append(r"\paragraph{Chat-template branches.} We construct the prompt string with the tokenizer's built-in \texttt{apply\_chat\_template} where available, plus one plain-text fallback for pretrained bases without a template:")
    lines.append(r"\begin{itemize}")
    for fam, desc in FAMILY_TEMPLATE_DESC.items():
        lines.append(f"\\item \\textbf{{{fam}}}: {desc}")
    lines.append(r"\end{itemize}")
    return "\n".join(lines) + "\n"


def build_system_prompts_table() -> str:
    """One row per domain: title + system prompt string."""
    title_by_code = {d["code"]: d["title"] for d in DOMAINS_META}
    lines = []
    lines.append(r"\begin{table}[h]")
    lines.append(r"\centering")
    lines.append(r"\small")
    lines.append(r"\caption{System prompts, one per domain. The same string is passed to every configuration in Table~\ref{tab:configs} (rendered through that configuration's chat template).}")
    lines.append(r"\label{tab:system-prompts}")
    lines.append(r"\begin{tabularx}{\textwidth}{@{}p{3.2cm} X@{}}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Domain} & \textbf{System prompt} \\")
    lines.append(r"\midrule")
    for dcode, dspec in DOMAINS.items():
        if dcode in DROPPED:
            continue
        title = title_by_code.get(dcode, dcode)
        prompt = dspec["system"]
        lines.append(f"{latex_escape(title)} & {latex_escape(prompt)} \\\\")
        lines.append(r"\addlinespace")
    if lines[-1] == r"\addlinespace":
        lines.pop()
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabularx}")
    lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"


def main() -> None:
    lines = []
    lines.append(r"\subsection{Configurations, chat templates, and system prompts}")
    lines.append(r"\label{app:models}")
    lines.append("")
    lines.append(build_config_table())
    lines.append("")
    lines.append(build_system_prompts_table())
    Path("paper_models_appendix.tex").write_text("\n".join(lines) + "\n")
    print("wrote paper_models_appendix.tex")


if __name__ == "__main__":
    main()
