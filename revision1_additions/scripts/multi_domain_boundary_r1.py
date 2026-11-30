"""Revision 1 robustness runner. Extends the main runner with four new
prompt variants to address Reviewers fRvT and wZjj on the natural-language
experiment:

Design 1 -- "control has no sentence boundary"
    variant='single_nobound':   single-turn, with fact_a stripped of trailing
                                period and lower-cased linking word, so the
                                two facts run together without a sentence
                                break. Isolates the sentence boundary from
                                the turn boundary.

Design 2 -- length / pragmatic controls for the chat-turn
    variant='single_filler':    single-turn, but the two facts are joined
                                by " and " (minimal conjunction). Tests
                                whether just linking the facts changes
                                anything vs. simple adjacency.
    variant='single_newline':   single-turn, but the two facts are
                                separated by a single newline. Sits
                                between 'single' (space-separated
                                sentences) and 'split' (full chat-template
                                turn) on the boundary-strength spectrum.
    variant='split_okay':       split-turn as usual, but the assistant turn
                                is "Okay." instead of an empty boundary.
                                Tests whether the effect depends on the
                                assistant turn being literally empty vs.
                                carrying a neutral acknowledgment.
    variant='split_ack':        split-turn as usual, but the assistant turn
                                explicitly acknowledges fact_a: "I noted
                                that {fact_a}." Tests whether the effect
                                survives an explicit re-mention of the
                                first fact (if yes, the chat-template
                                structure drives the effect; if it drops,
                                pragmatic salience of the first fact
                                matters).

The two baseline variants are the original single-turn and split-turn used
in the submitted paper ('single' and 'split'); we re-run them under the
same conditions so all five conditions are measured with the same seeds,
scoring, and tokenization.

Set LMMU_MODEL=<hf-id> and LMMU_VARIANT=<variant> via sbatch --export.
Output: results/revision1_2026-11/{safe_model}__{variant}.json
"""
from __future__ import annotations

import gc
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cluster"))
from multi_domain_boundary import (  # type: ignore
    BOUNDARY,
    DEVICE,
    DOMAINS,
    DTYPE,
    MODELS,
    expected_value,
    maybe_clean_cache,
)
from domain_meta import DROPPED  # type: ignore

OUT_DIR = Path("results/revision1_2026-11")

VARIANTS = ("single", "split", "single_nobound", "single_filler",
            "single_newline", "split_okay", "split_ack")

# Filler string for 'single_filler' -- minimal conjunction form
# (updated 2026-11-13 from " ... and also, " to " and " per authors).
# Keeps the two facts in one user turn with no sentence boundary and no
# newline.
FILLER_PHRASE = " and "


def _strip_trailing_period(s: str) -> str:
    """Drop a trailing period/exclamation (but not question mark) so two
    facts can be joined without a sentence break."""
    return re.sub(r"[.!]\s*$", "", s.rstrip())


def _lowercase_first_letter(s: str) -> str:
    s = s.lstrip()
    if not s:
        return s
    return s[0].lower() + s[1:]


def build_prompt_r1(tok, family, system, fact_a, fact_b, question, variant):
    """Variant dispatcher. All variants render through the family's chat
    template via _chat, so tokenization is handled identically to the main
    runner's build_prompt."""
    if variant == "single":
        return _chat(tok, family, system, [("user", f"{fact_a} {fact_b} {question}")])
    if variant == "split":
        return _chat(tok, family, system, [
            ("user", fact_a),
            ("assistant", BOUNDARY),
            ("user", f"{fact_b} {question}"),
        ])
    if variant == "single_nobound":
        a = _strip_trailing_period(fact_a)
        b = _lowercase_first_letter(fact_b)
        return _chat(tok, family, system, [("user", f"{a} {b} {question}")])
    if variant == "single_filler":
        a = _strip_trailing_period(fact_a)
        b = _lowercase_first_letter(fact_b)
        return _chat(tok, family, system, [("user", f"{a}{FILLER_PHRASE}{b} {question}")])
    if variant == "single_newline":
        # Keep both facts as complete sentences (period, uppercase start)
        # but join them with a single newline instead of a space. One user
        # turn; no chat-template boundary.
        return _chat(tok, family, system,
                     [("user", f"{fact_a}\n{fact_b} {question}")])
    if variant == "split_okay":
        return _chat(tok, family, system, [
            ("user", fact_a),
            ("assistant", "Okay."),
            ("user", f"{fact_b} {question}"),
        ])
    if variant == "split_ack":
        return _chat(tok, family, system, [
            ("user", fact_a),
            ("assistant", f"I noted that {_lowercase_first_letter(fact_a)}"),
            ("user", f"{fact_b} {question}"),
        ])
    raise ValueError(f"unknown variant: {variant}")


def _chat(tok, family, system, turns):
    """Render turns with the family's chat template, mirroring fallback
    logic in multi_domain_boundary.build_prompt. turns is a list of
    (role, content) tuples."""
    if family in ("qwen", "llama", "chatml"):
        if getattr(tok, "chat_template", None) is None:
            return _pythia_plaintext(system, turns)
        msgs = [{"role": "system", "content": system}] + [
            {"role": role, "content": content} for role, content in turns
        ]
        return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    if family == "gemma":
        if getattr(tok, "chat_template", None) is None:
            return _pythia_plaintext(system, turns)
        sys_prefix = f"{system}\n\n"
        msgs = []
        for i, (role, content) in enumerate(turns):
            if i == 0 and role == "user":
                msgs.append({"role": "user", "content": f"{sys_prefix}{content}"})
            else:
                msgs.append({"role": role, "content": content})
        return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    if family == "pythia":
        return _pythia_plaintext(system, turns)
    raise ValueError(f"unknown family: {family}")


def _pythia_plaintext(system, turns):
    parts = [f"System: {system}"]
    for role, content in turns:
        label = {"user": "Human", "assistant": "Assistant"}[role]
        parts.append(f"{label}: {content}")
    parts.append("Assistant:")
    return "\n\n".join(parts)


def swings_for_variant(model, tok, family, dspec, variant):
    """Return list[dict] of per-pair {high, low, {variant}_hl, {variant}_lh, {variant}_swing}."""
    system = dspec["system"]
    q = dspec["question"]
    buckets = dspec["buckets"]
    fmt = dspec["fmt"]
    items = []
    for high, low in dspec["pairs"]:
        p_hl = build_prompt_r1(tok, family, system, high, low, q, variant)
        p_lh = build_prompt_r1(tok, family, system, low, high, q, variant)
        e_hl = expected_value(model, tok, p_hl, buckets, fmt)
        e_lh = expected_value(model, tok, p_lh, buckets, fmt)
        items.append({
            "high": high,
            "low": low,
            f"{variant}_hl": e_hl,
            f"{variant}_lh": e_lh,
            f"{variant}_swing": e_lh - e_hl,
        })
    return items


def safe_name(m):
    return m.replace("/", "__")


def main():
    mname = os.environ.get("LMMU_MODEL")
    variant = os.environ.get("LMMU_VARIANT")
    if not mname or variant not in VARIANTS:
        print(f"ERROR: set LMMU_MODEL=<hf-id> and LMMU_VARIANT in {VARIANTS}", file=sys.stderr)
        sys.exit(2)
    spec = next((s for s in MODELS if s["name"] == mname), None)
    if spec is None:
        print(f"ERROR: {mname} not in MODELS list of multi_domain_boundary.py", file=sys.stderr)
        sys.exit(2)
    family = spec["family"]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{safe_name(mname)}__{variant}.json"
    print(f"=== revision1 {mname} ({family}) variant={variant} -> {out_path} ===")

    tok = AutoTokenizer.from_pretrained(mname)
    big = any(sz in mname.lower() for sz in
              ["2.8b", "3b", "7b", "8b", "9b", "e2b", "e4b", "olmo"])
    dtype = torch.float16 if big else DTYPE
    device = os.environ.get("LMMU_DEVICE", DEVICE)
    # Patch the parent module's DEVICE too, since expected_value() creates
    # input tensors using multi_domain_boundary.DEVICE directly (line ~548).
    import multi_domain_boundary as mdb
    mdb.DEVICE = device
    print(f"  device={device} dtype={dtype}")
    model = AutoModelForCausalLM.from_pretrained(mname, torch_dtype=dtype).to(device)
    model.eval()

    result = {}
    for dname, dspec in DOMAINS.items():
        if dname in DROPPED:
            continue
        items = swings_for_variant(model, tok, family, dspec, variant)
        result[dname] = {"items": items}
        swings = [it[f"{variant}_swing"] for it in items]
        print(f"  {dname:<22}  mean swing = {np.mean(swings):>+10.3g}")

    out_path.write_text(json.dumps(result, indent=2, default=str))
    print(f"wrote {out_path}")

    del model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    elif device == "mps":
        torch.mps.empty_cache()
    maybe_clean_cache(mname)


if __name__ == "__main__":
    main()
