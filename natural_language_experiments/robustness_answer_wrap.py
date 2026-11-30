"""Robustness check for the wrapped-answer format: score log P('Answer: {bucket}.' | ctx)
instead of log P('{bucket}' | ctx), and compare per-domain amp.

Small sweep: 1-2 workhorse models. Writes to results/robustness_answer_wrap.json.
Existing bare-bucket results are read from results/multi_domain_boundary.json for
side-by-side comparison at print time.
"""
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from multi_domain_boundary import (
    DEVICE, DOMAINS, DTYPE, build_prompt, swings_for_domain, summarize,
)

MODELS = [
    {"name": "Qwen/Qwen2.5-1.5B-Instruct", "family": "qwen"},
]
COMPLETION_WRAP = "Answer: {}."
BASELINE = Path("results/multi_domain_boundary.json")
OUT = Path("results/robustness_answer_wrap.json")


def main():
    baseline = json.loads(BASELINE.read_text()) if BASELINE.exists() else {}
    all_results = json.loads(OUT.read_text()) if OUT.exists() else {}

    for spec in MODELS:
        mname, family = spec["name"], spec["family"]
        existing = all_results.setdefault(mname, {})
        to_run = [d for d in DOMAINS if d not in existing]
        if not to_run:
            print(f"skipping {mname} (all {len(DOMAINS)} domains present)")
            continue

        print(f"\n=== {mname} ({family}) — wrap={COMPLETION_WRAP!r}, {len(to_run)} domains ===")
        tok = AutoTokenizer.from_pretrained(mname)
        big = any(sz in mname.lower() for sz in ["2.8b", "3b", "4b", "7b", "8b", "9b"])
        dtype = torch.float16 if big else DTYPE
        model = AutoModelForCausalLM.from_pretrained(mname, torch_dtype=dtype).to(DEVICE)
        model.eval()

        for dname in to_run:
            dspec = DOMAINS[dname]
            items = swings_for_domain(model, tok, family, dspec, completion_wrap=COMPLETION_WRAP)
            summary = summarize(items)
            existing[dname] = {"items": items, "summary": summary}

            base = baseline.get(mname, {}).get(dname, {}).get("summary", {})
            amp_wrap = summary["amplification"]
            amp_base = base.get("amplification")
            aw = f"{amp_wrap:.2f}×" if amp_wrap is not None else "n/a"
            ab = f"{amp_base:.2f}×" if amp_base is not None else "n/a"
            print(f"  {dname:<19} amp_wrap={aw:>8}  amp_base={ab:>8}")

        OUT.write_text(json.dumps(all_results, indent=2, default=str))
        print(f"  saved {OUT}")


if __name__ == "__main__":
    main()
