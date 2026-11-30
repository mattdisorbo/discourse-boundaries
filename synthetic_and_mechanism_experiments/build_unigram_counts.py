"""Unigram token counts over OpenWebText, one file per tokenizer.

Used to build the mid-frequency token pool (common.token_pool). Counts are taken over
the first 20,000 documents of a fixed, pinned 100k-document OpenWebText sample.

Usage:
    python build_unigram_counts.py            # all tokenizers
    python build_unigram_counts.py --only gpt2
"""
import argparse, os
import numpy as np, pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

import common as C

# counts file -> a model whose tokenizer it is built with
TOKENIZERS = {"gpt2": "gpt2", "neox": "pythia_base", "qwen": "qwen_inst",
              "olmo2": "olmo2_base", "smollm2": "smollm2_base", "gemma4": "gemma4_e2b_it"}

ap = argparse.ArgumentParser()
ap.add_argument("--only", default="", help="comma-separated counts names")
ap.add_argument("--docs", type=int, default=20000)
ap.add_argument("--outdir", default=C.COUNTS_DIR)
A = ap.parse_args()

P = hf_hub_download("Elriggs/openwebtext-100k", repo_type="dataset",
                    revision="2b7bfd980d5227806de62ac735f40712a4881273",
                    filename="data/train-00000-of-00001-10a4de027237eace.parquet")
t = pq.read_table(P)
col = [c for c in t.schema.names if c.lower() in ("text", "content")][0]
docs = t.column(col).to_pylist()[:A.docs]

os.makedirs(A.outdir, exist_ok=True)
for name, tag in TOKENIZERS.items():
    if A.only and name not in A.only.split(","):
        continue
    tok = C.get_tok(tag)
    V = max(tok.get_vocab().values()) + 1
    cnt = np.zeros(V, dtype=np.int64)
    for i in range(0, len(docs), 500):
        for ids in tok(docs[i:i + 500], add_special_tokens=False).input_ids:
            np.add.at(cnt, ids, 1)
    out = os.path.join(A.outdir, f"{name}.npy")
    np.save(out, cnt)
    print(f"{out}: total {cnt.sum()} tokens, {(cnt > 0).sum()} types of {V}")
