"""Robustness sweep: 4 answer-elicitation formats across 7 representative models.

Formats:
  bare          — score P(bucket_str | ctx)                          (baseline)
  wrapped       — score P("Answer: {bucket_str}." | ctx)
  mc            — present buckets as A/B/C options with randomized letter->bucket
                  mapping per pair; score letter log-probs
  more_or_less  — replace question with "more or less than {midpoint}?";
                  score "more" vs "less"; metric is p_more per condition

For each (model, format): 20 domains × 10 pairs × 4 conditions.
Writes results/robustness_2026-09-20/{format}/{safe_model}.json.
"""
from __future__ import annotations

import gc
import json
import os
import random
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
    build_prompt,
    maybe_clean_cache,
)

OUT_ROOT = Path("results/robustness_2026-09-20")

MODELS = {
    "Qwen/Qwen2.5-0.5B-Instruct":            "qwen",
    "Qwen/Qwen2.5-1.5B-Instruct":            "qwen",
    "HuggingFaceTB/SmolLM2-1.7B-Instruct":   "qwen",
    "tiiuae/Falcon3-1B-Instruct":            "qwen",
    "tiiuae/Falcon3-3B-Instruct":            "qwen",
    "allenai/OLMo-2-0425-1B-Instruct":       "qwen",
    "google/gemma-4-E2B-it":                 "gemma",
    "EleutherAI/pythia-2.8b":                "pythia",
}

VALID_FORMATS = {"bare", "wrapped", "mc", "more_or_less"}


def safe_name(mname: str) -> str:
    return mname.replace("/", "__")


@torch.no_grad()
def logp_completion(model, tok, prompt: str, completion: str) -> float:
    """Sum log-prob of `completion` conditioned on `prompt` (per-token)."""
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(DEVICE)
    P = enc.input_ids.shape[1]
    bids = tok(completion, add_special_tokens=False).input_ids
    if not bids:
        return float("-inf")
    ids = torch.cat([enc.input_ids, torch.tensor([bids], device=DEVICE)], dim=1)
    out = model(ids).logits[0]
    lp = 0.0
    for i, bid in enumerate(bids):
        lp += float(torch.log_softmax(out[P + i - 1], dim=-1)[bid])
    return lp


def ev_from_logps(logps: list[float], values: list[float]) -> float:
    a = np.array(logps)
    p = np.exp(a - a.max())
    p /= p.sum()
    return float(np.dot(p, values))


def score_bare(model, tok, prompt, buckets, fmt) -> float:
    lps = [logp_completion(model, tok, prompt, fmt(v)) for v in buckets]
    return ev_from_logps(lps, list(buckets))


def score_wrapped(model, tok, prompt, buckets, fmt) -> float:
    lps = [logp_completion(model, tok, prompt, f"Answer: {fmt(v)}.") for v in buckets]
    return ev_from_logps(lps, list(buckets))


def score_mc(model, tok, family, system, fact_a, fact_b, question, split,
             buckets, fmt, seed: int) -> float:
    """Randomize letter->bucket mapping per pair; score letter probs."""
    rng = random.Random(seed)
    n = len(buckets)
    order = list(range(n))
    rng.shuffle(order)
    letters = [chr(ord("A") + i) for i in range(n)]
    options_lines = [f"{letters[i]}. {fmt(buckets[order[i]])}" for i in range(n)]
    mc_question = (
        f"{question}\n\n"
        f"Options:\n" + "\n".join(options_lines) + "\n\n"
        f"Answer with just the letter."
    )
    prompt = build_prompt(tok, family, system, fact_a, fact_b, mc_question, split)
    lps, vals = [], []
    for i, L in enumerate(letters):
        # Try both bare-letter and leading-space tokenization; take max.
        lp1 = logp_completion(model, tok, prompt, L)
        lp2 = logp_completion(model, tok, prompt, " " + L)
        lps.append(max(lp1, lp2))
        vals.append(buckets[order[i]])
    return ev_from_logps(lps, vals)


def score_more_or_less(model, tok, family, system, fact_a, fact_b, question, split,
                       buckets, fmt) -> float:
    """Threshold = median bucket. Metric = p_more in [0,1]."""
    thresh = buckets[len(buckets) // 2]
    ml_question = (
        f"Given the facts above, is the answer to this question more or less than "
        f"{fmt(thresh)}? Question: {question}\n\n"
        f"Answer with just 'more' or 'less'."
    )
    prompt = build_prompt(tok, family, system, fact_a, fact_b, ml_question, split)
    lp_more = max(
        logp_completion(model, tok, prompt, "more"),
        logp_completion(model, tok, prompt, " more"),
    )
    lp_less = max(
        logp_completion(model, tok, prompt, "less"),
        logp_completion(model, tok, prompt, " less"),
    )
    # numerically stable softmax(2)
    m = max(lp_more, lp_less)
    p_more = float(np.exp(lp_more - m) / (np.exp(lp_more - m) + np.exp(lp_less - m)))
    return p_more


def swings_for_domain(model, tok, family, dname, dspec, fmt_name):
    system = dspec["system"]
    q = dspec["question"]
    buckets = list(dspec["buckets"])
    fmt = dspec["fmt"]
    items = []
    for pair_idx, (high, low) in enumerate(dspec["pairs"]):
        row = {"high": high, "low": low, "threshold": None}
        if fmt_name == "more_or_less":
            row["threshold"] = buckets[len(buckets) // 2]
        for cond, split in (("single", False), ("split", True)):
            if fmt_name == "bare":
                hl = score_bare(model, tok, build_prompt(tok, family, system, high, low, q, split), buckets, fmt)
                lh = score_bare(model, tok, build_prompt(tok, family, system, low, high, q, split), buckets, fmt)
            elif fmt_name == "wrapped":
                hl = score_wrapped(model, tok, build_prompt(tok, family, system, high, low, q, split), buckets, fmt)
                lh = score_wrapped(model, tok, build_prompt(tok, family, system, low, high, q, split), buckets, fmt)
            elif fmt_name == "mc":
                # Seed per (domain, pair_idx, order); same seed across single/split so
                # the letter mapping is identical between conditions we compare.
                seed_hl = hash((dname, pair_idx, "hl")) & 0xFFFFFFFF
                seed_lh = hash((dname, pair_idx, "lh")) & 0xFFFFFFFF
                hl = score_mc(model, tok, family, system, high, low, q, split, buckets, fmt, seed_hl)
                lh = score_mc(model, tok, family, system, low, high, q, split, buckets, fmt, seed_lh)
            elif fmt_name == "more_or_less":
                hl = score_more_or_less(model, tok, family, system, high, low, q, split, buckets, fmt)
                lh = score_more_or_less(model, tok, family, system, low, high, q, split, buckets, fmt)
            else:
                raise ValueError(fmt_name)
            row[f"{cond}_hl"] = hl
            row[f"{cond}_lh"] = lh
            row[f"{cond}_swing"] = lh - hl
        items.append(row)
    return items


def summarize(items):
    ss = np.array([r["single_swing"] for r in items])
    xs = np.array([r["split_swing"] for r in items])
    return {
        "n": len(items),
        "single_swing_mean": float(ss.mean()),
        "single_swing_sem": float(ss.std(ddof=1) / np.sqrt(len(ss))),
        "split_swing_mean": float(xs.mean()),
        "split_swing_sem": float(xs.std(ddof=1) / np.sqrt(len(xs))),
        "amplification": float(xs.mean() / ss.mean()) if abs(ss.mean()) > 1e-9 else None,
    }


def main() -> None:
    mname = os.environ.get("LMMU_MODEL")
    fmt_name = os.environ.get("LMMU_FORMAT")
    if not mname or not fmt_name:
        print("ERROR: set LMMU_MODEL=<repo/name> and LMMU_FORMAT=<bare|wrapped|mc|more_or_less>",
              file=sys.stderr)
        sys.exit(2)
    if fmt_name not in VALID_FORMATS:
        print(f"ERROR: unknown format {fmt_name!r}; valid = {sorted(VALID_FORMATS)}",
              file=sys.stderr)
        sys.exit(2)
    if mname not in MODELS:
        print(f"ERROR: {mname} not in MODELS. valid = {list(MODELS)}", file=sys.stderr)
        sys.exit(2)
    family = MODELS[mname]

    out_dir = OUT_ROOT / fmt_name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{safe_name(mname)}.json"
    print(f"=== robustness {mname} ({family}) format={fmt_name} → {out_path} ===")

    tok = AutoTokenizer.from_pretrained(mname)
    big = any(sz in mname.lower() for sz in ["2.8b", "3b", "7b", "8b", "9b"])
    dtype = torch.float16 if big else DTYPE
    model = AutoModelForCausalLM.from_pretrained(mname, torch_dtype=dtype).to(DEVICE)
    model.eval()

    result = {}
    for dname, dspec in DOMAINS.items():
        items = swings_for_domain(model, tok, family, dname, dspec, fmt_name)
        summary = summarize(items)
        result[dname] = {"items": items, "summary": summary}
        amp = summary["amplification"]
        amp_str = f"{amp:+.2f}x" if amp is not None else "n/a"
        print(f"  {dname:<19} single={summary['single_swing_mean']:>+12.4g}  "
              f"split={summary['split_swing_mean']:>+12.4g}  amp={amp_str}")
    result["_meta"] = {"model": mname, "family": family, "format": fmt_name}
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
