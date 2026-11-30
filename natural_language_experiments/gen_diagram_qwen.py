"""One-off open-ended Qwen 2.5 1.5B-Instruct completion on the Adult Census
real-row fact-pair ($7,298 in capital gains vs highest schooling 5th/6th
grade) used in the main experiment diagram. Prompt is simplified for
illustration -- the actual scored prompt is A/B classification (see
multi_domain_boundary.py DOMAINS['adult_income_real']). Prints raw greedy
completions for all four conditions; the diagram uses the HL single and HL
split responses.

Does NOT modify experimental data or scored runs.
"""
from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
MNAME = "Qwen/Qwen2.5-1.5B-Instruct"

SYSTEM = "You are a certified wine judge evaluating red wines. Quality is scored 3 (poor) to 8 (excellent)."
HIGH = "This red wine has 11.8% alcohol (high alcohol is associated with higher quality)."
LOW  = "This red wine has 0.71 g/L volatile acidity (high volatile acidity is associated with lower quality)."
Q    = "Weighing both features, what quality score would you give this wine, and why?"

MAX_NEW = 220


def build(tok, first: str, second: str, split: bool) -> str:
    if split:
        msgs = [
            {"role": "system", "content": SYSTEM},
            {"role": "user",   "content": f"{first}"},
            {"role": "assistant", "content": ""},
            {"role": "user",   "content": f"{second} {Q}"},
        ]
    else:
        msgs = [
            {"role": "system", "content": SYSTEM},
            {"role": "user",   "content": f"{first} {second} {Q}"},
        ]
    return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)


@torch.no_grad()
def gen(model, tok, prompt: str) -> str:
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(DEVICE)
    out = model.generate(
        **enc, max_new_tokens=MAX_NEW,
        do_sample=False, temperature=1.0, top_p=1.0,
        pad_token_id=tok.eos_token_id,
    )
    return tok.decode(out[0, enc.input_ids.shape[1]:], skip_special_tokens=True).strip()


def main() -> None:
    tok = AutoTokenizer.from_pretrained(MNAME)
    model = AutoModelForCausalLM.from_pretrained(MNAME, torch_dtype=torch.float16).to(DEVICE)
    model.eval()

    for order_label, first, second in [("HIGH-first (HL)", HIGH, LOW), ("LOW-first (LH)", LOW, HIGH)]:
        for cond_label, split in [("single", False), ("split", True)]:
            print("=" * 78)
            print(f"{order_label}  |  {cond_label}-turn")
            print("=" * 78)
            print(gen(model, tok, build(tok, first, second, split)))
            print()


if __name__ == "__main__":
    main()
