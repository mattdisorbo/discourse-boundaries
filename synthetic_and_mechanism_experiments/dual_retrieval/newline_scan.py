"""Dual-context retrieval: where does a newline have to sit to move each continuation?

    <BOS> F1(32) K X F2(128) K Y F3(128) K      -> read at the final K

One newline at a time REPLACES the filler token at a single position, so every
condition has identical length and identical structure; only that one token differs.
Every filler position (all of F1, F2, F3) is scanned, plus <BOS> itself as a reference
point.

Reported per position: d log P(X) and d log P(Y) against the no-newline baseline of
the SAME item. Because each delta compares a token against itself, the token's
unigram prior cancels exactly.

Usage:
    python dual_retrieval/newline_scan.py --model qwen_base --k 3
"""
import argparse, json, os, sys, time
import numpy as np, torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, choices=list(C.MODELS))
ap.add_argument("--n", type=int, default=512)
ap.add_argument("--k", type=int, default=3)
ap.add_argument("--f1", type=int, default=32)
ap.add_argument("--f2", type=int, default=128)
ap.add_argument("--f3", type=int, default=128)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--dtype", default=None, help="default: the model's registry dtype")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--outdir", default="results/newline_scan")
A = ap.parse_args()
os.makedirs(A.outdir, exist_ok=True)

M = C.MODELS[A.model]
DTYPE = A.dtype or M.dtype
tok = C.get_tok(A.model)
BOS = C.bos_id(tok)
NLT = C.ids(tok, "\n")[0]
pool = [t for t in C.token_pool(tok, M.counts) if t not in (BOS, NLT)]
k, f1, f2, f3 = A.k, A.f1, A.f2, A.f3

# ---------------------------------------------------------------- layout
LAYOUT, pos = [], 0
def span(name, ln):
    global pos
    LAYOUT.append((name, pos, pos + ln)); pos += ln
span("BOS", 1); span("F1", f1); span("K1", k); span("X", 1)
span("F2", f2); span("K2", k); span("Y", 1); span("F3", f3); span("K3", k)
TOT = pos
SP = {n: (a, b) for n, a, b in LAYOUT}
P_X, P_Y = SP["X"][0], SP["Y"][0]
SCAN = [0] + [p for n in ("F1", "F2", "F3") for p in range(*SP[n])]

# ---------------------------------------------------------------- items
# every token in a sequence is distinct, so the repeated K is the only repeat
rng = np.random.default_rng(A.seed)
arr = np.zeros((A.n, TOT), dtype=np.int64)
for i in range(A.n):
    t = [pool[j] for j in rng.choice(len(pool), TOT, replace=False)]
    K = t[:k]
    arr[i] = ([BOS] + t[k:k + f1] + K + [t[k + f1]]
              + t[k + f1 + 1:k + f1 + 1 + f2] + K + [t[k + f1 + 1 + f2]]
              + t[k + f1 + 2 + f2:k + f1 + 2 + f2 + f3] + K)
TX, TY = arr[:, P_X].copy(), arr[:, P_Y].copy()

model = C.load_model(A.model, DTYPE)
print(f"[{A.model}] {M.hub_id}  dtype={DTYPE}  newline={NLT}  BOS={BOS}")
print("  layout: " + "  ".join(f"{n}@{a}" + (f"-{b-1}" if b - a > 1 else "")
                               for n, a, b in LAYOUT) + f"   total {TOT}")
print(f"  scanning {len(SCAN)} positions x {A.n} items "
      f"= {(len(SCAN) + 1)*A.n} forward seqs", flush=True)


@torch.no_grad()
def run(p):
    """log P(X), log P(Y) at the final position, with a newline forced at p."""
    a = arr if p < 0 else np.concatenate([arr[:, :p], np.full((A.n, 1), NLT),
                                          arr[:, p + 1:]], 1)
    lx, ly = np.empty(A.n), np.empty(A.n)
    for b in range(0, A.n, A.batch):
        x = torch.from_numpy(a[b:b + A.batch]).cuda()
        lg = torch.log_softmax(
            model(input_ids=x, logits_to_keep=1).logits[:, -1].float(), -1).cpu().numpy()
        j = np.arange(len(x))
        lx[b:b + len(x)] = lg[j, TX[b:b + A.batch]]
        ly[b:b + len(x)] = lg[j, TY[b:b + A.batch]]
    return lx, ly


t0 = time.time()
bx, by = run(-1)
res = {}
for i, p in enumerate(SCAN):
    lx, ly = run(p)
    dx, dy = lx - bx, ly - by
    res[str(p)] = {"dX": C.mean_se(dx), "dY": C.mean_se(dy)}
    if i % 20 == 0 or i == len(SCAN) - 1:
        el = time.time() - t0
        print(f"  [{i+1:>3}/{len(SCAN)}] pos {p:>3}  dX={dx.mean():+.4f} "
              f"dY={dy.mean():+.4f}   {el:.0f}s elapsed, "
              f"ETA {el/(i+1)*(len(SCAN)-i-1):.0f}s", flush=True)

tag = f"{A.model}_f{f2}_k{k}"
out = os.path.join(A.outdir, f"results_nlscan_{tag}.json")
json.dump({"args": {**vars(A), "dtype": DTYPE}, "model": M.hub_id,
           "revision": M.revision, "layout": LAYOUT, "scan": SCAN,
           "total_len": TOT, "newline_id": NLT,
           "base": {"X": C.mean_se(bx), "Y": C.mean_se(by)}, "res": res},
          open(out, "w"))
print(f"\nbaseline logP  X={bx.mean():+.3f}  Y={by.mean():+.3f}")
print(f"wrote {out}   ({time.time()-t0:.0f}s)")
