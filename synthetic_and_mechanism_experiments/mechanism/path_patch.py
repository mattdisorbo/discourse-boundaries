"""Path patching: the direct edge from the keys/values at K,X into the readout.

    <BOS> F1(32) K@33 X@34 F2(32) K@67      boundary written at 32, just before K

Patching a key on `c_attn`'s output exposes the altered key to EVERY query that
attends to that source -- positions 35..66 included -- so their attention, residuals
and their own keys all move too, and the effect reaches 67 by many indirect routes.
That is not an edge, it is a subgraph.

Here only position 67's attention, at one layer and head, sees the donor's k (and
optionally v) at the source positions. Everything else in the forward pass stays
clean. Concretely, for the target head:

    row   = softmax( q_clean[67] . k'^T / sqrt(d) )      k' = clean k, donor at src
    z[67] = row @ v'                                      v' = clean v, donor at src

and z[67] is spliced into `c_proj`'s input, so the change propagates onward from 67 --
which is the path being measured -- but never sideways into any other position.

Directions:

    restore    run on the clean sequence, donate boundary activations, and select the
               unit that MAXIMISES log P(X). Asks what is sufficient.
    knockout   run on the boundary sequence, donate clean activations, and select the
               unit that MINIMISES it. Asks what is necessary. A minimising greedy
               does not stop at zero, so read such a curve only as far as its first
               crossing -- later picks are damaging, not necessary.

Both directions report the effect against the same baseline (unpatched clean), so
restore climbs from 0 toward the ceiling and knockout falls from the ceiling to 0.

A no-op control patches the CLEAN k/v through the same code path on the clean
sequence; it must return 0. If the recomputation were subtly wrong -- wrong scale,
wrong slice, a missing mask -- that control would not vanish.

Every reported number is a measured JOINT effect of the whole patched set. Nothing
assumes additivity, which matters: summed one-at-a-time marginals were wrong by a
factor of 4 in one direction and 1.7x in the other.

This script reaches into GPT-2's module names (`transformer.h[L].attn.c_attn`), so it
is GPT-2 only.

Usage:
    python mechanism/path_patch.py --combos --tag combos_restore
    python mechanism/path_patch.py --greedy-full --max-units 20 --tag restore_01to20
"""
import argparse, json, math, os, sys, time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="gpt2", choices=["gpt2"])
ap.add_argument("--delim", default="\n")
ap.add_argument("--src", default="33,34", help="source positions donating k/v")
ap.add_argument("--direction", choices=["restore", "knockout"], default="restore")
ap.add_argument("--combos", action="store_true",
                help="joint all-head patches for each channel x source crossing, "
                     "no search")
ap.add_argument("--greedy-full", action="store_true",
                help="greedy over 576 units: head x channel x source position")
ap.add_argument("--greedy-chan", action="store_true",
                help="greedy over 288 units: each head's k and v are separate "
                     "candidates, so the search picks the channel but not the source")
ap.add_argument("--greedy", action="store_true",
                help="greedy over 144 head-level units, patching k and v at every "
                     "source position together")
ap.add_argument("--marginal", action="store_true",
                help="score every head ALONE; the sum of these only equals the joint "
                     "effect under additivity, which does not hold here")
ap.add_argument("--vmode", choices=["k", "kv", "both"], default="both",
                help="for the head-level modes: keys only, keys+values, or both")
ap.add_argument("--budget", type=float, default=600, help="seconds for the search")
ap.add_argument("--max-units", type=int, default=0,
                help="stop after this many units regardless of remaining budget")
ap.add_argument("--resume", default="",
                help="json checkpoint whose `chosen` units are taken as the starting "
                     "set, so a stopped search continues instead of restarting")
ap.add_argument("--bslot", type=int, default=-1,
                help="absolute boundary position; default is immediately before K")
ap.add_argument("--tag", default="gpt2")
ap.add_argument("--n", type=int, default=2048)
ap.add_argument("--k", type=int, default=1)
ap.add_argument("--f1", type=int, default=32)
ap.add_argument("--f2", type=int, default=32)
ap.add_argument("--batch", type=int, default=256)
ap.add_argument("--dtype", default="fp32",
                help="fp32 by design: the measured quantity is a within-item "
                     "difference of order 0.01 and bf16 rounding is a real fraction "
                     "of that")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--outdir", default="results/mechanism")
A = ap.parse_args()
os.makedirs(A.outdir, exist_ok=True)

M = C.MODELS[A.model]
tok = C.get_tok(A.model)
BOS = C.bos_id(tok)
NLT = C.ids(tok, "\n")[0]
pool = np.array([t for t in C.token_pool(tok, M.counts) if t not in (BOS, NLT)])
k, f1, f2 = A.k, A.f1, A.f2
P_K1 = 1 + f1; P_X = P_K1 + k; P_K2 = P_X + 1 + f2; TOT = P_K2 + k
BSLOT = P_K1 - 1 if A.bslot < 0 else A.bslot
PQ = TOT - 1
SRC = [int(v) for v in A.src.split(",")]

# every token distinct, so the repeated cue is the only duplicated content
rng = np.random.default_rng(A.seed)
clean = np.zeros((A.n, TOT), dtype=np.int64)
for i in range(A.n):
    t_ = pool[rng.choice(len(pool), TOT, replace=False)]
    K = t_[:k]
    clean[i] = np.concatenate([[BOS], t_[k:k + f1], K, [t_[k + f1]],
                               t_[k + f1 + 1:k + f1 + 1 + f2], K])
TX = torch.from_numpy(clean[:, P_X].copy()).cuda()
# the boundary REPLACES one filler, so both sequences have identical length and
# identical absolute positions for every other token
donor = clean.copy(); donor[:, BSLOT] = C.ids(tok, A.delim)[0]
CL = torch.from_numpy(clean).cuda(); DN = torch.from_numpy(donor).cuda()

model = C.load_model(A.model, A.dtype)
NL, NH = model.config.n_layer, model.config.n_head
HD = model.config.n_embd // NH; D = model.config.n_embd
SCALE = 1.0 / math.sqrt(HD)        # GPT-2's scale_attn_by_inverse_layer_idx is False

QKV = {}                      # layer -> c_attn output for the batch in flight
ST = {"on": False, "heads": {}, "src": None, "b": 0}


def cap_hook(L):
    def fn(_m, _i, out):
        QKV[L] = out
        return out
    return fn


def proj_pre(L):
    """Recompute position PQ's output for each patched head at this layer.

    No causal mask is needed because PQ is the LAST position, so every key is
    legitimately visible. Any other query position would need one.
    """
    def fn(_m, args):
        z = args[0]
        hs = ST["heads"].get(L)
        if not ST["on"] or not hs:
            return (z,)
        B = z.shape[0]; qkv = QKV[L]; z = z.clone()
        for H, (kps, vps) in hs.items():
            q = qkv[:, PQ, H * HD:(H + 1) * HD]
            kk = qkv[:, :, D + H * HD: D + (H + 1) * HD].clone()
            vv = qkv[:, :, 2 * D + H * HD: 2 * D + (H + 1) * HD].clone()
            for p in kps:
                kk[:, p] = ST["src"]["k"][p][ST["b"]:ST["b"] + B, L, H]
            for p in vps:
                vv[:, p] = ST["src"]["v"][p][ST["b"]:ST["b"] + B, L, H]
            row = torch.softmax((q.unsqueeze(1) * kk).sum(-1) * SCALE, dim=-1)
            z[:, PQ, H * HD:(H + 1) * HD] = (row.unsqueeze(-1) * vv).sum(1)
        return (z,)
    return fn


for L in range(NL):
    model.transformer.h[L].attn.c_attn.register_forward_hook(cap_hook(L))
    model.transformer.h[L].attn.c_proj.register_forward_pre_hook(proj_pre(L))


@torch.no_grad()
def logp(seqs):
    o = torch.empty(A.n, device="cuda")
    for b in range(0, A.n, A.batch):
        ST["b"] = b
        lg = torch.log_softmax(model(input_ids=seqs[b:b + A.batch],
                                     logits_to_keep=1).logits[:, -1].float(), -1)
        o[b:b + len(lg)] = lg.gather(1, TX[b:b + A.batch, None]).squeeze(1)
    return o


@torch.no_grad()
def stash(seqs):
    """k and v at the source positions, per layer and head, for every item."""
    out = {"k": {p: [] for p in SRC}, "v": {p: [] for p in SRC}}
    for b in range(0, A.n, A.batch):
        model(input_ids=seqs[b:b + A.batch], logits_to_keep=1)
        kk = torch.stack([QKV[L][:, :, D:2 * D] for L in range(NL)], 1)
        vv = torch.stack([QKV[L][:, :, 2 * D:] for L in range(NL)], 1)
        B = kk.shape[0]
        for p in SRC:
            out["k"][p].append(kk[:, :, p].view(B, NL, NH, HD).clone())
            out["v"][p].append(vv[:, :, p].view(B, NL, NH, HD).clone())
    return {s: {p: torch.cat(v, 0) for p, v in d.items()} for s, d in out.items()}


t0 = time.time()
ST["on"] = False
b0 = logp(CL)
CEIL = float((logp(DN) - b0).mean())
SRC_D = stash(DN)                       # boundary-run k/v at the source positions
SRC_C = stash(CL)                       # clean k/v
# restore: run on clean, donate boundary activations. knockout: the reverse.
BASE_SEQ, DONATE = ((CL, SRC_D) if A.direction == "restore" else (DN, SRC_C))
print(f"[{A.tag}] {M.hub_id}  path patch: k/v at {SRC} -> attention at {PQ}")
print(f"  boundary@{BSLOT}   baseline logP(X) = {b0.mean():+.3f}   ceiling {CEIL:+.4f}")


def run(srcd, heads, with_v, with_k=True, base=None):
    """Units may be (L,H), (L,H,ch) or (L,H,ch,pos); shorter forms take all of SRC."""
    hd = {}
    for u in heads:
        L, H = u[0], u[1]
        e = hd.setdefault(L, {}).setdefault(H, (set(), set()))
        if len(u) == 4:
            (e[0] if u[2] == "k" else e[1]).add(u[3])
        elif len(u) == 3:
            (e[0] if u[2] == "k" else e[1]).update(SRC)
        else:
            if with_k: e[0].update(SRC)
            if with_v: e[1].update(SRC)
    ST.update(on=True, heads=hd, src=srcd)
    d = logp(BASE_SEQ if base is None else base) - b0
    ST.update(on=False, heads={})
    return float(d.mean()), float(d.std(unbiased=True).item() / np.sqrt(A.n))


m, se = run(SRC_C, [(5, 0)], True, base=CL)
print(f"  no-op control (clean k/v through the same path): {m:+.5f} ±{se:.5f}"
      f"   {'OK' if abs(m) < 5e-3 else 'FAILED'}\n", flush=True)

OUT = os.path.join(A.outdir, f"pathpatch_{A.model}_{A.tag}.json")


def save(extra=None):
    d = {"args": vars(A), "ceiling": CEIL, "baseline": float(b0.mean()),
         "src": SRC, "qpos": PQ, "direction": A.direction, "res": res}
    d.update(extra or {})
    json.dump(d, open(OUT, "w"), indent=1)


res = {}
ALL = [(L, H) for L in range(NL) for H in range(NH)]
if A.combos:
    a, b = SRC[0], SRC[-1]
    COMBOS = [(f"k@{a} v@{a}", [(a, a)]), (f"k@{b} v@{b}", [(b, b)]),
              (f"k@{a} v@{b}", [(a, b)]), (f"k@{b} v@{a}", [(b, a)]),
              (f"k@{a},{b} v@{a},{b}", [(a, a), (b, b), (a, b), (b, a)])]
    print(f"  joint effect, ALL {len(ALL)} heads, by channel x source position:")
    print(f"  {'condition':<22}{'Δ logP(X)':>12}{'SE':>8}{'% ceiling':>11}")
    for lab, pairs in COMBOS:
        units = []
        for L, H in ALL:
            for kp, vp in pairs:
                units += [(L, H, "k", kp), (L, H, "v", vp)]
        mm, ss = run(DONATE, units, True)
        res[f"combo|{lab}"] = [mm, ss]
        print(f"  {lab:<22}{mm:>+12.4f}{ss:>8.4f}{100*mm/CEIL:>10.1f}%", flush=True)
    save()
    print(f"\nwrote {OUT}")
    sys.exit(0)

print(f"  ALL {len(ALL)} heads' edges patched ({A.direction}), by channel:")
for wk, wv, lab in ((True, False, "k only"), (False, True, "v only"),
                    (True, True, "k and v")):
    mm, ss = run(DONATE, ALL, wv, wk)
    res[f"alljoint|{lab}"] = [mm, ss]
    print(f"     {lab:<10}{mm:+.4f} ±{ss:.4f}   {100*mm/CEIL:5.1f}% of ceiling")
print(flush=True)

chosen, UNITS = [], []
if A.greedy_full or A.greedy_chan:
    if A.greedy_full:
        UNITS = [(L, H, ch, p) for L in range(NL) for H in range(NH)
                 for ch in ("k", "v") for p in SRC]
    else:
        UNITS = [(L, H, ch) for L in range(NL) for H in range(NH) for ch in ("k", "v")]
    if A.resume:
        ck = json.load(open(A.resume))
        chosen = [(int(c[0]), int(c[1]), c[2], int(c[3])) for c in ck["chosen"]]
        print(f"     resuming from {len(chosen)} units in {A.resume}")
    rest = [u for u in UNITS if u not in chosen]
    prev, t_step = (0.0 if A.direction == "restore" else CEIL), None
    if chosen:
        prev, _ = run(DONATE, chosen, True)
        print(f"     starting joint {prev:+.4f}  ({100*prev/CEIL:.1f}% of ceiling)",
              flush=True)
    print(f"  === GREEDY over {len(UNITS)} units, joint effect")
    while rest:
        if A.max_units and len(chosen) >= A.max_units:
            print(f"     stopping: reached {A.max_units} units", flush=True)
            break
        # all-or-nothing: the budget is checked BEFORE a step, against the previous
        # step's duration, so no recorded pick is the best of a truncated scan
        if t_step is not None and time.time() - t0 + t_step > A.budget:
            print(f"     stopping: a full scan needs ~{t_step:.0f}s", flush=True)
            break
        t1 = time.time(); best, bu = None, None
        for cand in rest:
            mm, _ = run(DONATE, chosen + [cand], True)
            if best is None or ((mm > best) if A.direction == "restore"
                                else (mm < best)):
                best, bu = mm, cand
        t_step = time.time() - t1
        rest.remove(bu); chosen.append(bu)
        mm, ss = run(DONATE, chosen, True)
        nm = f"{bu[2]}:L{bu[0]}H{bu[1]}" + (f"@{bu[3]}" if len(bu) == 4 else "")
        res[f"chan_greedy{len(chosen)}"] = [nm, mm, ss]
        save({"n_units": len(UNITS),                       # checkpoint every step
              "chosen": [list(map(str, c)) for c in chosen]})
        sgn = "+" if A.direction == "restore" else "-"
        lab2 = "joint" if A.direction == "restore" else "remaining"
        print(f"     {len(chosen):>2}. {sgn}{nm:<10} {lab2} {mm:+.4f} ±{ss:.4f}"
              f"   step {mm-prev:+.4f}   {100*mm/CEIL:5.1f}% of ceiling"
              f"   {time.time()-t0:.0f}s", flush=True)
        prev = mm
    VMODES = []
else:
    VMODES = {"k": [(False, "k only")], "kv": [(True, "k and v")],
              "both": [(False, "k only"), (True, "k and v")]}[A.vmode]
for with_v, lab in VMODES:
    if A.greedy:
        chosen, rest, prev, t_step = [], list(ALL), 0.0, None
        print(f"  === {lab}: GREEDY over {len(ALL)} head-level units")
        while rest:
            if t_step is not None and time.time() - t0 + t_step > A.budget:
                print(f"     stopping: a full scan needs ~{t_step:.0f}s", flush=True)
                break
            t1 = time.time(); best, bh = None, None
            for cand in rest:
                mm, _ = run(DONATE, chosen + [cand], with_v)
                if best is None or ((mm > best) if A.direction == "restore"
                                    else (mm < best)):
                    best, bh = mm, cand
            t_step = time.time() - t1
            rest.remove(bh); chosen.append(bh)
            mm, ss = run(DONATE, chosen, with_v)
            res[f"{lab}|greedy{len(chosen)}"] = [f"L{bh[0]}H{bh[1]}", mm, ss]
            print(f"     {len(chosen):>2}. +L{bh[0]}H{bh[1]:<4} joint {mm:+.4f} "
                  f"±{ss:.4f}   step {mm-prev:+.4f}   {100*mm/CEIL:5.1f}% of ceiling"
                  f"   {time.time()-t0:.0f}s", flush=True)
            prev = mm
    elif A.marginal:
        rows_ = []
        for L, H in ALL:
            mm, ss = run(DONATE, [(L, H)], with_v)
            res[f"{lab}|L{L}H{H}"] = [mm, ss]
            rows_.append((f"L{L}H{H}", mm, ss))
        rows_.sort(key=lambda r: -r[1])
        allm, _ = run(DONATE, ALL, with_v)
        print(f"  === {lab}: sum of one-at-a-time marginals "
              f"{sum(r[1] for r in rows_):+.4f}  vs JOINT all-{len(ALL)} {allm:+.4f}"
              f" ({100*allm/CEIL:.0f}% of ceiling)   top 10:")
        for nmh, mm, ss in rows_[:10]:
            print(f"     {nmh:<8}{mm:+.4f} ±{ss:.4f}   {100*mm/CEIL:5.1f}%")
    print(flush=True)

save({"n_units": len(UNITS), "chosen": [list(map(str, c)) for c in chosen]})
print(f"\nwrote {OUT}   ({time.time()-t0:.0f}s)")
