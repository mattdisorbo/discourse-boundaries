"""Open-ended generation samples on Qwen 2.5 1.5B-Instruct across the four
real-data domains (adult_income_real, movielens_real, housing_real,
wine_quality_real). For each domain we take the first fact-pair and print
the model's completion text (no bucket restrictions) under all four
conditions (single/split turn x HL/LH ordering). Diagnostic only; not used
by any paper figure."""
import gc
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from multi_domain_boundary import DOMAINS, build_prompt

DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

MODELS = [
    ("Qwen 2.5 1.5B-Inst", "Qwen/Qwen2.5-1.5B-Instruct", "qwen"),
]

DOMAIN_CODES = ["adult_income_real", "movielens_real", "housing_real", "wine_quality_real"]

MAX_NEW = 60


@torch.no_grad()
def generate(model, tok, prompt):
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(DEVICE)
    out = model.generate(
        **enc,
        max_new_tokens=MAX_NEW,
        do_sample=False,
        temperature=1.0,
        top_p=1.0,
        pad_token_id=tok.eos_token_id,
    )
    text = tok.decode(out[0, enc.input_ids.shape[1]:], skip_special_tokens=True)
    return text.strip()


def main():
    for label, mname, family in MODELS:
        print("\n" + "=" * 80)
        print(f"MODEL: {label}  ({mname})")
        print("=" * 80)
        tok = AutoTokenizer.from_pretrained(mname)
        model = AutoModelForCausalLM.from_pretrained(mname, torch_dtype=torch.float16).to(DEVICE)
        model.eval()

        for dcode in DOMAIN_CODES:
            if dcode not in DOMAINS:
                continue
            dspec = DOMAINS[dcode]
            high, low = dspec["pairs"][0]
            system = dspec["system"]; q = dspec["question"]
            print(f"\n--- DOMAIN: {dcode} ---")
            print(f"HIGH: {high}")
            print(f"LOW : {low}")
            print(f"Q   : {q}")
            for order_label, first, second in [("HIGH-first (HL)", high, low), ("LOW-first (LH)", low, high)]:
                for cond_label, split in [("single", False), ("split", True)]:
                    prompt = build_prompt(tok, family, system, first, second, q, split)
                    ans = generate(model, tok, prompt)
                    # Take just the first line/sentence for readability
                    short = ans.split("\n")[0].strip()
                    print(f"  {cond_label:<6}  {order_label:<20}  ->  {short[:140]}")

        del model
        gc.collect()
        if DEVICE == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
