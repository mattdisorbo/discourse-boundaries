"""Shared machinery: the model registry, tokenisation, the token pool, model loading."""
import os
from dataclasses import dataclass

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.abspath(__file__))
COUNTS_DIR = os.path.join(ROOT, "unigram_counts")


# ---------------------------------------------------------------------- models
@dataclass(frozen=True)
class Model:
    hub_id: str
    revision: str        # pinned Hugging Face commit
    counts: str          # unigram-count file for THIS tokenizer (unigram_counts/<x>.npy)
    dtype: str           # "fp32" or "bf16"
    provenance: str      # native / sibling / unseen: how the model relates to the
                         # chat template its family uses (see single_retrieval/)
    template_src: str    # tag of the model whose chat template is used; "" = generic


MODELS = {
    "gpt2":          Model("openai-community/gpt2",
                           "607a30d783dfa663caf39e06633721c8d4cfcd7e",
                           "gpt2", "fp32", "unseen", ""),
    "neo":           Model("EleutherAI/gpt-neo-1.3B",
                           "dbe59a7f4a88d01d1ba9798d78dbe3fe038792c8",
                           "gpt2", "bf16", "unseen", ""),
    "pythia14":      Model("EleutherAI/pythia-1.4b",
                           "fedc38a16eea3bd36a96b906d78d11d2ce18ed79",
                           "neox", "bf16", "sibling", ""),
    "pythia_base":   Model("EleutherAI/pythia-2.8b",
                           "2a259cdd96a4beb1cdf467512e3904197345f6a9",
                           "neox", "bf16", "sibling", ""),
    "pythia_sft":    Model("lomahony/eleuther-pythia2.8b-hh-sft",
                           "7ad2c14cae2e1f0d582a11d4b03015e71bab0c6e",
                           "neox", "bf16", "native", ""),
    "qwen_base":     Model("Qwen/Qwen2.5-1.5B",
                           "8faed761d45a263340a0528343f099c05c9a4323",
                           "qwen", "bf16", "sibling", "qwen_inst"),
    "qwen_inst":     Model("Qwen/Qwen2.5-1.5B-Instruct",
                           "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
                           "qwen", "bf16", "native", "qwen_inst"),
    "olmo2_base":    Model("allenai/OLMo-2-0425-1B",
                           "a1847dff35000b4271fa70afc5db10fd29fedbdf",
                           "olmo2", "bf16", "sibling", "olmo2_inst"),
    "olmo2_sft":     Model("allenai/OLMo-2-0425-1B-SFT",
                           "0d85a3d037876ce6ac7d4311d994400fc66ac27f",
                           "olmo2", "bf16", "native", "olmo2_inst"),
    "olmo2_inst":    Model("allenai/OLMo-2-0425-1B-Instruct",
                           "48d788eca847d4d7548f375ad03d3c9312f6139e",
                           "olmo2", "bf16", "native", "olmo2_inst"),
    "smollm2_base":  Model("HuggingFaceTB/SmolLM2-1.7B",
                           "effd688a12921b4cc83e3312b6feb579f70f9c71",
                           "smollm2", "bf16", "sibling", "smollm2_inst"),
    "smollm2_inst":  Model("HuggingFaceTB/SmolLM2-1.7B-Instruct",
                           "31b70e2e869a7173562077fd711b654946d38674",
                           "smollm2", "bf16", "native", "smollm2_inst"),
    "gemma4_e2b_it": Model("google/gemma-4-E2B-it",
                           "3e22461f65e89153144f8adb70e3b8c2cc9845a7",
                           "gemma4", "bf16", "native", "gemma4_e2b_it"),
}

DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}


# ------------------------------------------------------------------ tokenisation
def get_tok(tag):
    m = MODELS[tag]
    return AutoTokenizer.from_pretrained(m.hub_id, revision=m.revision)


def ids(tok, s):
    return tok(s, add_special_tokens=False).input_ids


def bos_id(tok):
    """The tokenizer's declared BOS, falling back to <|endoftext|> for tokenizers that
    declare none (Qwen)."""
    b = tok.bos_token_id
    return tok.convert_tokens_to_ids("<|endoftext|>") if b is None else b


def token_pool(tok, counts, lo_rank=1000, hi_rank=20000):
    """Mid-frequency tokens.

    Dropping the top `lo_rank` removes function words and punctuation whose unigram
    priors would swamp the induction signal; dropping past `hi_rank` removes the
    undertrained tail. Special tokens and incomplete UTF-8 byte pieces are excluded.
    """
    cnt = np.load(os.path.join(COUNTS_DIR, f"{counts}.npy"))
    order = np.argsort(cnt)[::-1]
    special = set(tok.all_special_ids)
    return [int(i) for i in order[lo_rank:hi_rank]
            if int(i) not in special and "�" not in tok.decode([int(i)])]


# ------------------------------------------------------------------------ models
def load_model(tag, dtype, device="cuda", attn=None):
    """`attn="eager"` is required to read attention probabilities back out."""
    m = MODELS[tag]
    kw = {} if attn is None else {"attn_implementation": attn}
    return AutoModelForCausalLM.from_pretrained(
        m.hub_id, revision=m.revision, dtype=DTYPES[dtype], **kw).to(device).eval()


# ------------------------------------------------------------------------- stats
def mean_se(d):
    d = np.asarray(d, dtype=float)
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
