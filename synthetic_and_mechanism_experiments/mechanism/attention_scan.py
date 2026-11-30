"""Where does a boundary send attention? Per-head attention mass, by distance.

Two settings, both asking what a boundary does to the attention a query pays to an
earlier copy of itself. The boundary is a single newline; the control is the SAME item
with that one position holding a random filler token instead, so every comparison is
within-item and the layout, length and all other tokens are identical.

  forward   <BOS> F1(32) B F2(128) Q
            B sits at a fixed position; the query Q at the end is a copy of the token
            at B + offset. offset < 0 puts the source before the boundary, offset > 0
            between boundary and query. Read attention AT Q, which never moves.

  backward  <BOS> F1(32) C1 F2(128) B F3(32)
            the source C1 is fixed before the boundary and the query C2 moves through
            F3, i.e. the boundary sits between them at a growing distance. C2 replaces
            the filler at its position. Read attention AT C2, which moves with offset.

`offset` is a position difference, so offset 1 means the copy is immediately next to
the boundary. The figure plots the GAP, offset - 1, so that 0 is adjacency.

The two settings are not the same manipulation, and the difference matters when
reading their curves against each other: in `forward` the copy pair moves and the
read position is fixed, so the distance between the two copies SHRINKS as the offset
grows (129 - offset). In `backward` the copy pair is fixed and the read position
moves, so that distance GROWS (129 + offset). Within one offset the boundary and
control sequences are identical apart from the one token, so geometry cancels exactly
in the plotted difference; it is only the comparison ACROSS settings that inherits the
opposing distance trends.

Recorded per (offset, layer, head): the post-softmax attention probability from the
query onto the first copy and onto copy+1 -- the induction target -- in both
conditions, plus the paired difference and its SE.

GPT-2 parks a large, variable share of every head's attention on position 0. A
boundary that changes that share rescales every other position mechanically, which
shows up as "change" that is nothing to do with retrieval. So the same quantities are
also recorded after renormalising each row over positions >= 1, i.e. conditional on
not attending to the sink, together with:

  tv        total-variation distance between the two sink-excluded distributions --
            one scalar per (offset, layer, head) for how much attention moved at all
  tv_nb     the same with the boundary slot ALSO excluded, so a head that simply
            looks at the newline itself does not count as redistribution
  sink      attention on position 0 in each condition, to show what was removed
  at_bdry   attention on the boundary slot in each condition

The figure uses only `delta`; the rest is recorded for diagnostics.

Sequences hold DISTINCT tokens apart from the deliberate copy, so the only repeat in
the context is the one the query is meant to retrieve.

Usage:
    python mechanism/attention_scan.py --setting forward
"""
import argparse, json, os, sys, time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="gpt2", choices=list(C.MODELS))
ap.add_argument("--setting", choices=["forward", "backward"], default="forward")
ap.add_argument("--n", type=int, default=256)
ap.add_argument("--f1", type=int, default=32)
ap.add_argument("--f2", type=int, default=128)
ap.add_argument("--f3", type=int, default=32, help="backward only: query filler block")
ap.add_argument("--dmin", type=int, default=-31, help="backward only: lowest offset")
ap.add_argument("--dmax", type=int, default=32, help="backward only: highest offset")
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--dtype", default=None, help="default: the model's registry dtype")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--outdir", default="results/mechanism")
A = ap.parse_args()
os.makedirs(A.outdir, exist_ok=True)

M = C.MODELS[A.model]
DTYPE = A.dtype or M.dtype
tok = C.get_tok(A.model)
BOS = C.bos_id(tok)
NLT = C.ids(tok, "\n")[0]
pool = np.array([t for t in C.token_pool(tok, M.counts) if t not in (BOS, NLT)])

# ---------------------------------------------------------------- layout
f1, f2, f3 = A.f1, A.f2, A.f3
if A.setting == "forward":
    P_B = 1 + f1                      # the boundary slot
    F2A = P_B + 1                     # first token after the boundary
    P_Q = F2A + f2                    # the query, at the very end
    TOT = P_Q + 1
    # source = P_B + d; need it inside F1 or F2, and source+1 strictly before the query
    # d == 0 would copy the boundary; d == -1 would put copy+1 ON the boundary,
    # overwriting the induction target rather than sitting beside it
    DELTAS = [d for d in range(-f1, f2)
              if d not in (0, -1) and 1 <= P_B + d and P_B + d + 1 < P_Q]
    LAYOUT = [("BOS", 0, 1), ("F1", 1, P_B), ("B", P_B, F2A), ("F2", F2A, P_Q),
              ("Q", P_Q, TOT)]
else:
    P_C1 = 1 + f1                     # the source copy, fixed
    F2A = P_C1 + 1
    P_B = F2A + f2                    # the boundary, after the second filler
    F3A = P_B + 1
    TOT = F3A + f3
    # query position measured from the boundary; negative puts the query BEFORE it,
    # i.e. inside F2, so the boundary no longer separates query from source. offset 0
    # is excluded because the query would overwrite the boundary itself.
    DELTAS = [d for d in range(A.dmin, A.dmax + 1)
              if d != 0 and F2A + 1 <= P_B + d < TOT]
    LAYOUT = [("BOS", 0, 1), ("F1", 1, P_C1), ("C1", P_C1, F2A), ("F2", F2A, P_B),
              ("B", P_B, F3A), ("F3", F3A, TOT)]

# ---------------------------------------------------------------- items
rng = np.random.default_rng(A.seed)
base = np.zeros((A.n, TOT), dtype=np.int64)
for i in range(A.n):
    base[i] = np.concatenate([[BOS], pool[rng.choice(len(pool), TOT - 1, replace=False)]])
# one extra distinct token per item to stand in for the boundary in the control
spare = np.array([rng.choice(np.setdiff1d(pool, base[i])) for i in range(A.n)])

model = C.load_model(A.model, DTYPE, attn="eager")
NL, NH = model.config.n_layer, model.config.n_head
print(f"[{A.model} {A.setting}] {M.hub_id}  {NL}L x {NH}H  newline={NLT}  BOS={BOS}")
print("  layout: " + "  ".join(f"{n}@{a}" + (f"-{b-1}" if b - a > 1 else "")
                               for n, a, b in LAYOUT) + f"   total {TOT}")
print(f"  {len(DELTAS)} offsets x {A.n} items x 2 conditions "
      f"= {len(DELTAS)*A.n*2} forward seqs", flush=True)


def build(d, boundary):
    """One condition: offset `d`, boundary token on or off."""
    a = base.copy()
    if A.setting == "forward":
        src = P_B + d
        a[:, P_B] = NLT if boundary else spare
        a[:, P_Q] = a[:, src]                    # query copies the source token
        return a, src
    else:
        q = P_B + d
        a[:, P_B] = NLT if boundary else spare
        a[:, q] = a[:, P_C1]                     # second copy replaces that filler
        return a, P_C1


@torch.no_grad()
def rows(a, qpos):
    """Attention rows from `qpos`, (n, L, H, S)."""
    out = torch.empty((A.n, NL, NH, a.shape[1]), dtype=torch.float32, device="cuda")
    for b in range(0, A.n, A.batch):
        x = torch.from_numpy(a[b:b + A.batch]).cuda()
        att = model(input_ids=x, output_attentions=True).attentions
        out[b:b + len(x)] = torch.stack([L[:, :, qpos, :] for L in att], 1).float()
    return out


def summarise(rB, rC, targets):
    """Raw and sink-excluded comparisons between the two conditions."""
    o = {}
    o["bdry"] = torch.stack([rB[..., P] for P in targets])        # (2, n, L, H)
    o["ctrl"] = torch.stack([rC[..., P] for P in targets])
    o["sink_b"], o["sink_c"] = rB[..., 0], rC[..., 0]
    o["at_bdry_b"], o["at_bdry_c"] = rB[..., P_B], rC[..., P_B]
    # renormalise over positions >= 1: attention conditional on leaving the sink
    nB = rB[..., 1:] / (1 - rB[..., :1]).clamp_min(1e-6)
    nC = rC[..., 1:] / (1 - rC[..., :1]).clamp_min(1e-6)
    o["bdry_rn"] = torch.stack([nB[..., P - 1] for P in targets])
    o["ctrl_rn"] = torch.stack([nC[..., P - 1] for P in targets])
    o["tv"] = .5 * (nB - nC).abs().sum(-1)                        # (n, L, H)
    keep = [i for i in range(nB.shape[-1]) if i != P_B - 1]       # drop the slot itself
    o["tv_nb"] = .5 * (nB[..., keep] - nC[..., keep]).abs().sum(-1)
    return o


t0 = time.time()
T2, T1 = (len(DELTAS), 2, NL, NH), (len(DELTAS), NL, NH)
PAIR = ["bdry", "ctrl", "delta", "se", "bdry_rn", "ctrl_rn", "delta_rn", "se_rn"]
SOLO = ["tv", "tv_se", "tv_nb", "tv_nb_se", "sink_b", "sink_c", "at_bdry_b",
        "at_bdry_c"]
R = {k: np.zeros(T2, np.float32) for k in PAIR}
R.update({k: np.zeros(T1, np.float32) for k in SOLO})
rt = np.sqrt(A.n)
for i, d in enumerate(DELTAS):
    qpos = P_Q if A.setting == "forward" else P_B + d
    aB, src = build(d, True)
    aC, _ = build(d, False)
    tg = (src, src + 1)
    with torch.no_grad():
        o = summarise(rows(aB, qpos), rows(aC, qpos), tg)
    dd = o["bdry"] - o["ctrl"]
    dr = o["bdry_rn"] - o["ctrl_rn"]
    R["bdry"][i] = o["bdry"].mean(1).cpu().numpy()
    R["ctrl"][i] = o["ctrl"].mean(1).cpu().numpy()
    R["bdry_rn"][i] = o["bdry_rn"].mean(1).cpu().numpy()
    R["ctrl_rn"][i] = o["ctrl_rn"].mean(1).cpu().numpy()
    R["delta"][i] = dd.mean(1).cpu().numpy()
    R["se"][i] = (dd.std(1) / rt).cpu().numpy()
    R["delta_rn"][i] = dr.mean(1).cpu().numpy()
    R["se_rn"][i] = (dr.std(1) / rt).cpu().numpy()
    for k in ("tv", "tv_nb"):
        R[k][i] = o[k].mean(0).cpu().numpy()
        R[k + "_se"][i] = (o[k].std(0) / rt).cpu().numpy()
    for k in ("sink_b", "sink_c", "at_bdry_b", "at_bdry_c"):
        R[k][i] = o[k].mean(0).cpu().numpy()
    if i % 20 == 0 or i == len(DELTAS) - 1:
        el = time.time() - t0
        print(f"  [{i+1:>3}/{len(DELTAS)}] offset {d:>4}  "
              f"d(copy+1)={dd[1].mean():+.4f}  rn={dr[1].mean():+.4f}  "
              f"tv={o['tv'].mean():.4f}  sink {o['sink_c'].mean():.3f}->"
              f"{o['sink_b'].mean():.3f}"
              f"   {el:.0f}s, ETA {el/(i+1)*(len(DELTAS)-i-1):.0f}s", flush=True)

out = os.path.join(A.outdir, f"attnscan_{A.model}_{A.setting}")
np.savez_compressed(out + ".npz", deltas=np.array(DELTAS), **R)
json.dump({"args": vars(A), "model": M.hub_id, "setting": A.setting, "layout": LAYOUT,
           "total_len": TOT, "offsets": DELTAS, "n_layer": NL, "n_head": NH,
           "newline_id": int(NLT), "targets": ["first copy", "copy+1"]},
          open(out + ".json", "w"), indent=1)
print(f"\nwrote {out}.npz + .json   ({time.time()-t0:.0f}s)")
