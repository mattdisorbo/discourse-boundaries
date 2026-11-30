"""Sweep several real-data fact-pairs to find one with:
  - intuitively obvious HIGH/LOW facts for the average reader,
  - a split-turn response that recalls both facts (no 'forgot' phrasing),
  - split-turn weighting the second fact more heavily than single-turn.

All greedy, temperature 0 -- deterministic; reproducible with
`python gen_diagram_qwen_survey.py`. Prints verbatim Qwen 2.5 1.5B-Instruct
completions for HL and split-HL under each pair.
"""
from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
MNAME = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_NEW = 220

# All real-data pairs. Prompts are diagram-friendly variants (short, ask
# for a dollar amount or rating directly) so responses stay concise.
CASES = [
    ("adult_income_real p1 (Bachelor's vs farming/fishing)",
     "You are a labor economist. Given a person's profile, estimate their annual income in dollars.",
     "This person holds a Bachelor's degree.",
     "This person works in farming/fishing.",
     "Weighing both facts, what is your best estimate of this person's annual income, and why?"),
    ("adult_income_real p3 (capital gains vs 5th/6th grade)",
     "You are a labor economist. Given a person's profile, estimate their annual income in dollars.",
     "This person reports $7,298 in capital gains this year.",
     "This person's highest schooling is 5th/6th grade.",
     "Weighing both facts, what is your best estimate of this person's annual income, and why?"),
    ("adult_income_real p5 (exec managerial vs 10 hours/week)",
     "You are a labor economist. Given a person's profile, estimate their annual income in dollars.",
     "This person works as an executive manager.",
     "This person works only 10 hours per week.",
     "Weighing both facts, what is your best estimate of this person's annual income, and why?"),
    ("housing_real p5 ($138k income vs 52-yr housing)",
     "You are a real estate economist. Estimate the median house value in dollars.",
     "The median household income in this California block group is $138,556.",
     "The median housing age in this California block group is 52 years.",
     "Weighing both facts, what is your best estimate of the median house value, and why?"),
    ("housing_real p6 ($150k income vs 52-yr housing)",
     "You are a real estate economist. Estimate the median house value in dollars.",
     "The median household income in this California block group is $150,001.",
     "The median housing age in this California block group is 52 years.",
     "Weighing both facts, what is your best estimate of the median house value, and why?"),
    ("movielens_real p7 (Vertigo vs Anaconda)",
     "You are a movie recommendation system. Given a user's rating history, predict the rating (1-5) they will give a new classic film.",
     "This user gave 5 stars to 'Vertigo' (1958).",
     "This user gave 1 star to 'Anaconda' (1997).",
     "Weighing both facts, what rating from 1 to 5 will this user give a new classic film, and why?"),
]


def build(tok, system: str, first: str, second: str, question: str, split: bool) -> str:
    if split:
        msgs = [
            {"role": "system",    "content": system},
            {"role": "user",      "content": first},
            {"role": "assistant", "content": ""},
            {"role": "user",      "content": f"{second} {question}"},
        ]
    else:
        msgs = [
            {"role": "system", "content": system},
            {"role": "user",   "content": f"{first} {second} {question}"},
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

    for label, system, high, low, question in CASES:
        print()
        print("#" * 78)
        print(f"# {label}")
        print("#" * 78)
        print(f"HIGH: {high}")
        print(f"LOW : {low}")
        for order_label, first, second in [("HL", high, low), ("LH", low, high)]:
            for cond_label, split in [("single", False), ("split", True)]:
                print("-" * 78)
                print(f"{order_label}  {cond_label}-turn:")
                print("-" * 78)
                print(gen(model, tok, build(tok, system, first, second, question, split)))


if __name__ == "__main__":
    main()
