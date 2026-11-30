"""Single-fact runner: for each (domain, fact-pair), score the expected
answer under a single user turn containing ONLY the HIGH fact + question,
and separately with ONLY the LOW fact + question. No second fact, no
chat-turn boundary.

Provides E[high] and E[low] per pair, which are the ingredients for the
normalized-swing metric:
    normalized_swing = (E[low, high] - E[high, low]) / (E[high] - E[low])

Reads LMMU_MODEL from env, writes results/single_fact_2026-09-24/{safe}.json.
Reuses multi_domain_boundary's DOMAINS, expected_value (joint tokenization),
and per-family prompt fallback logic.
"""
from __future__ import annotations

import gc
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from multi_domain_boundary import (
    BOUNDARY,
    DEVICE,
    DOMAINS,
    DTYPE,
    MODELS,
    expected_value,
    maybe_clean_cache,
)

OUT_DIR = Path("results/single_fact_2026-09-24")


def safe_name(mname: str) -> str:
    return mname.replace("/", "__")


def build_single_fact_prompt(tok, family: str, system: str, fact: str, question: str) -> str:
    """Single user turn containing exactly one fact + the question. No second
    fact, no boundary. Falls back to pythia-style plain text if the tokenizer
    lacks a chat_template (matches multi_domain_boundary.build_prompt logic)."""
    if family in ("qwen", "llama", "chatml"):
        if getattr(tok, "chat_template", None) is None:
            return build_single_fact_prompt(tok, "pythia", system, fact, question)
        msgs = [
            {"role": "system", "content": system},
            {"role": "user",   "content": f"{fact} {question}"},
        ]
        return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    if family == "gemma":
        if getattr(tok, "chat_template", None) is None:
            return build_single_fact_prompt(tok, "pythia", system, fact, question)
        sys_prefix = f"{system}\n\n"
        msgs = [{"role": "user", "content": f"{sys_prefix}{fact} {question}"}]
        return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    if family == "pythia":
        return (
            f"System: {system}\n\n"
            f"Human: {fact} {question}\n\n"
            f"Assistant:"
        )
    raise ValueError(f"unknown family: {family}")


def single_fact_scores_for_domain(model, tok, family, dspec) -> list[dict]:
    """Return per-pair {high, low, e_high, e_low} for all 10 fact-pairs."""
    system = dspec["system"]
    q = dspec["question"]
    buckets = dspec["buckets"]
    fmt = dspec["fmt"]
    items = []
    for high, low in dspec["pairs"]:
        p_high = build_single_fact_prompt(tok, family, system, high, q)
        p_low = build_single_fact_prompt(tok, family, system, low, q)
        e_high = expected_value(model, tok, p_high, buckets, fmt)
        e_low = expected_value(model, tok, p_low, buckets, fmt)
        items.append({"high": high, "low": low, "e_high": e_high, "e_low": e_low})
    return items


def main() -> None:
    mname = os.environ.get("LMMU_MODEL")
    if not mname:
        print("ERROR: set LMMU_MODEL=<repo/name>", file=sys.stderr)
        sys.exit(2)
    spec = next((s for s in MODELS if s["name"] == mname), None)
    if spec is None:
        print(f"ERROR: {mname} not in MODELS list of multi_domain_boundary.py", file=sys.stderr)
        sys.exit(2)
    family = spec["family"]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{safe_name(mname)}.json"
    print(f"=== single-fact {mname} ({family}) -> {out_path} ===")

    tok = AutoTokenizer.from_pretrained(mname)
    big = any(sz in mname.lower() for sz in ["2.8b", "3b", "7b", "8b", "9b"])
    dtype = torch.float16 if big else DTYPE
    model = AutoModelForCausalLM.from_pretrained(mname, torch_dtype=dtype).to(DEVICE)
    model.eval()

    result: dict = {}
    for dname, dspec in DOMAINS.items():
        items = single_fact_scores_for_domain(model, tok, family, dspec)
        result[dname] = {"items": items}
        e_highs = [it["e_high"] for it in items]
        e_lows = [it["e_low"] for it in items]
        print(f"  {dname:<22} mean E[high] = {np.mean(e_highs):>12,.3g}  mean E[low] = {np.mean(e_lows):>12,.3g}  gap = {np.mean(e_highs) - np.mean(e_lows):>12,.3g}")

    out_path.write_text(json.dumps(result, indent=2, default=str))
    print(f"wrote {out_path}")

    del model
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    elif DEVICE == "mps":
        torch.mps.empty_cache()
    maybe_clean_cache(mname)


if __name__ == "__main__":
    main()
