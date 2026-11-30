"""Single-context retrieval: which boundary tokens raise induction, at two slots.

    <BOS> F1(32) K X F2(128) K        -> read at the final K, score log P(X)

A boundary is written into ONE of two slots, both immediately before a K:

    pre1   the last token of F1, just before the first occurrence
    pre2   the last token of F2, just before the query

Single-token boundaries REPLACE that one filler token. Multi-token boundaries (chat
templates) replace the last L tokens of the block, so every condition keeps the same
length and the same layout; only the tokens in that slot differ. The control is the
untouched sequence, and every effect is a within-item difference against it.

Chat-template conditions, all length-matched to that model's own template:

    template        the family's user->assistant boundary
    scramble        its tokens permuted, a fresh permutation per item
    scramble_fix    permuted except the final token, which every family's template
                    ends with ("\\n") -- separates "the marker" from "its last token"
    randfill        the same length of fresh random filler: a null, since the control
                    already holds random filler there

Template provenance is recorded per model: `native` (the checkpoint was tuned on it),
`sibling` (its family's tuned variant was), or `unseen` (no family convention).

Notes on the controls:
  * `randfill` is length-matched to the TEMPLATE, so it is the null for the template
    conditions only; the single-token boundaries are compared against the untouched
    sequence.
  * Base sequences have every token distinct. The `randfill` redraw is distinct within
    itself but does not exclude tokens already in the sequence, so a small fraction of
    items (~0.1% at these lengths) can acquire a token that collides with X or K.

Usage:
    python single_retrieval/boundary_scan.py --model qwen_base
"""
import argparse, json, os, sys, time
import numpy as np, torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, choices=list(C.MODELS))
ap.add_argument("--n", type=int, default=512)
ap.add_argument("--k", type=int, default=1)
ap.add_argument("--f1", type=int, default=32)
ap.add_argument("--f2", type=int, default=128)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--dtype", default=None, help="default: the model's registry dtype")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--outdir", default="results/boundary_scan")
A = ap.parse_args()
os.makedirs(A.outdir, exist_ok=True)

M = C.MODELS[A.model]
DTYPE = A.dtype or M.dtype
tok = C.get_tok(A.model)
BOS = C.bos_id(tok)

# ---- single-token boundaries. `build` writes only ids[0], so each must be a single
# token in this tokenizer; checked below rather than trusted.
SINGLE = [".", ",", ";", ":", "!", "?", "-", "—", "(", ")", '"', "'", "/", "*", "#",
          "\n", "\n\n", " ", "the", "and", " the", " and"]


def template_ids():
    """The family's user -> assistant boundary: the longest common suffix of two
    renderings of the chat template, i.e. the boundary free of any user content."""
    if not M.template_src:               # no family chat convention
        return C.ids(tok, "\n\nAssistant:\n\nHuman:"), "generic"
    t = C.get_tok(M.template_src) if M.template_src != A.model else tok

    def enc(c):
        r = t.apply_chat_template([{"role": "user", "content": c}],
                                  tokenize=True, add_generation_prompt=True)
        return r["input_ids"] if hasattr(r, "keys") else r
    a, b = enc("alpha"), enc("omega bravo")
    j = 0
    while j < min(len(a), len(b)) and a[-1 - j] == b[-1 - j]:
        j += 1
    ids = a[len(a) - j:]
    if t is not tok:                     # re-encode through THIS model's tokenizer
        ids = C.ids(tok, t.decode(ids))
    return ids, "chat_template"


_split = {s: C.ids(tok, s) for s in SINGLE if len(C.ids(tok, s)) != 1}
if _split:
    raise SystemExit(f"[{A.model}] these boundaries are not single tokens: "
                     + ", ".join(f"{s!r}->{v}" for s, v in _split.items()))

TPL, TPL_SRC = template_ids()
NLT = C.ids(tok, "\n")[0]
pool = np.array([t for t in C.token_pool(tok, M.counts) if t not in (BOS, NLT)])
k, f1, f2 = A.k, A.f1, A.f2

# ---------------------------------------------------------------- layout
P_K1 = 1 + f1                 # first K block
P_X = P_K1 + k
P_F2 = P_X + 1
P_K2 = P_F2 + f2              # the query K block
TOT = P_K2 + k
P_Q = TOT - 1                 # read here
SLOTS = {"pre1": P_K1, "pre2": P_K2}      # boundary ENDS just before each K

rng = np.random.default_rng(A.seed)
base = np.zeros((A.n, TOT), dtype=np.int64)
for i in range(A.n):
    t_ = pool[rng.choice(len(pool), TOT, replace=False)]
    K = t_[:k]
    base[i] = np.concatenate([[BOS], t_[k:k + f1], K, [t_[k + f1]],
                              t_[k + f1 + 1:k + f1 + 1 + f2], K])
TX = base[:, P_X].copy()

model = C.load_model(A.model, DTYPE)
print(f"[{A.model}] {M.hub_id}   provenance={M.provenance}  template={TPL_SRC} "
      f"({len(TPL)} tok: {[tok.decode([i]) for i in TPL]})")
print(f"  layout: BOS@0 F1@1-{P_K1-1} K@{P_K1} X@{P_X} F2@{P_F2}-{P_K2-1} "
      f"K@{P_K2}  total {TOT}   read@{P_Q}")

CONDS = [("single", s) for s in SINGLE] + \
        [("tpl", m) for m in ("template", "scramble", "scramble_fix", "randfill")]
print(f"  {len(CONDS)} boundaries x 2 slots x {A.n} items "
      f"= {(len(CONDS)*2+1)*A.n} forward seqs", flush=True)


def build(kind, name, end):
    """Write the boundary so that it ENDS at index `end`-1, i.e. just before the K."""
    a = base.copy()
    if kind == "single":
        a[:, end - 1] = C.ids(tok, name)[0]
        return a
    L = len(TPL)
    if name == "template":
        a[:, end - L:end] = np.array(TPL)
    elif name == "randfill":
        for i in range(A.n):
            a[i, end - L:end] = pool[rng.choice(len(pool), L, replace=False)]
    else:
        hold = 1 if name == "scramble_fix" else 0      # keep the final token in place
        for i in range(A.n):
            head = np.array(TPL[:L - hold])[rng.permutation(L - hold)]
            a[i, end - L:end] = np.concatenate([head, TPL[L - hold:]])
    return a


@torch.no_grad()
def logp(a):
    out = np.empty(A.n)
    for b in range(0, A.n, A.batch):
        x = torch.from_numpy(a[b:b + A.batch]).cuda()
        lg = torch.log_softmax(
            model(input_ids=x, logits_to_keep=1).logits[:, -1].float(), -1).cpu().numpy()
        out[b:b + len(x)] = lg[np.arange(len(x)), TX[b:b + A.batch]]
    return out


t0 = time.time()
b0 = logp(base)
res = {}
for ci, (kind, name) in enumerate(CONDS):
    for slot, end in SLOTS.items():
        d = logp(build(kind, name, end)) - b0
        res[f"{slot}|{name}"] = [float(d.mean()), float(d.std(ddof=1) / np.sqrt(A.n))]
    print(f"  [{ci+1:>2}/{len(CONDS)}] {name!r:<15} "
          f"pre1={res[f'pre1|{name}'][0]:+.4f}  pre2={res[f'pre2|{name}'][0]:+.4f}"
          f"   {time.time()-t0:.0f}s", flush=True)

out = os.path.join(A.outdir, f"bdryscan_{A.model}")
json.dump({"args": {**vars(A), "dtype": DTYPE}, "model": M.hub_id,
           "revision": M.revision, "provenance": M.provenance,
           "template_src": TPL_SRC, "template_len": len(TPL),
           "template_toks": [tok.decode([i]) for i in TPL],
           "singles": SINGLE, "slots": list(SLOTS), "total_len": TOT,
           "base_logp": [float(b0.mean()), float(b0.std(ddof=1) / np.sqrt(A.n))],
           "res": res}, open(out + ".json", "w"), indent=1)
print(f"\nbaseline logP(X) = {b0.mean():+.3f}")
print(f"wrote {out}.json   ({time.time()-t0:.0f}s)")
