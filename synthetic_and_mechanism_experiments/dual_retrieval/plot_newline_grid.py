"""Newline scan across |K|: models as rows, |K| as columns, F2 = F3 = 128.

y is shared within a row, so the columns of one model are directly comparable; x is
each cell's own token index, since the sequence grows with |K|.

Usage:
    python dual_retrieval/plot_newline_grid.py [--pdf]
"""
import argparse, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

# (model tag, row label)
ROWS = [
    ("gpt2",           "GPT-2 124M"),
    ("pythia14",       "Pythia 1.4B"),
    ("qwen_base",      "Qwen2.5 1.5B"),
    ("olmo2_inst",     "OLMo-2 1B\nInstruct"),
    ("gemma4_e2b_it",  "Gemma-4 E2B\nInstruct"),
]

ap = argparse.ArgumentParser()
ap.add_argument("--datadir", default="results/newline_scan")
ap.add_argument("--outdir", default="figures")
ap.add_argument("--ks", default="1,3,6")
ap.add_argument("--rowin", type=float, default=1.30)
ap.add_argument("--colin", type=float, default=3.45)
ap.add_argument("--pdf", action="store_true", help="also write a PDF")
A = ap.parse_args()
os.makedirs(A.outdir, exist_ok=True)
KS = [int(v) for v in A.ks.split(",")]

T = dict(bg="#ffffff", ink="#141a1c", mut="#5f6f75", grid="#dde1e3",
         band="#e9edee", xy=["#b0562a", "#136f77"])
SER = [("dX", "eX", 0, "X  ·  continuation of the 1st context"),
       ("dY", "eY", 1, "Y  ·  continuation of the 2nd context")]


def load(tag, k):
    p = os.path.join(A.datadir, f"results_nlscan_{tag}_f128_k{k}.json")
    if not os.path.exists(p):
        raise SystemExit(f"missing {p}")
    B = json.load(open(p))
    T_ = B["total_len"]
    M = {s: np.full(T_, np.nan) for s in ("dX", "dY", "eX", "eY")}
    for q, v in B["res"].items():
        q = int(q)
        M["dX"][q], M["eX"][q] = v["dX"]
        M["dY"][q], M["eY"][q] = v["dY"]
    # unscanned runs (K blocks, X, Y) become shaded bands; the K1/K2 blocks are
    # tinted with the colour of the continuation that follows them
    bands, run = [], []
    for q in sorted(set(range(T_)) - set(B["scan"])):
        if run and q == run[-1] + 1: run.append(q)
        else:
            if run: bands.append((run[0], run[-1]))
            run = [q]
    if run: bands.append((run[0], run[-1]))
    SP = {nm: (a, b) for nm, a, b in B["layout"]}
    role = {SP["K1"][0]: 0, SP["K2"][0]: 1}
    bands = [(a, b, role.get(a)) for a, b in bands]
    sel = np.ones(T_, bool)
    sel[0] = False                         # BOS is excluded from the y range
    return dict(M=M, T=T_, bands=bands, n=B["args"]["n"], sel=sel)


D = {(tag, k): load(tag, k) for tag, _ in ROWS for k in KS}


def render():
    t = T
    fig, axes = plt.subplots(len(ROWS), len(KS), squeeze=False,
                             figsize=(A.colin * len(KS) + 1.3,
                                      A.rowin * len(ROWS) + 1.0))
    fig.patch.set_facecolor(t["bg"])
    for r, (tag, lab) in enumerate(ROWS):
        row = [D[(tag, k)] for k in KS]
        # shared y down the row, BOS excluded from the range
        lo = min(min(np.nanmin((d["M"][m] - d["M"][e])[d["sel"]])
                     for m, e in (("dX", "eX"), ("dY", "eY"))) for d in row)
        hi = max(max(np.nanmax((d["M"][m] + d["M"][e])[d["sel"]])
                     for m, e in (("dX", "eX"), ("dY", "eY"))) for d in row)
        pad = .10 * (hi - lo); YL = (lo - pad, hi + pad)
        for c, (k, d) in enumerate(zip(KS, row)):
            ax = axes[r][c]
            ax.set_facecolor(t["bg"])
            ax.tick_params(colors=t["mut"], labelsize=7)
            ax.grid(color=t["grid"], lw=.5, alpha=.5); ax.set_axisbelow(True)
            for s in ("top", "right"): ax.spines[s].set_visible(False)
            for s in ("left", "bottom"): ax.spines[s].set_color(t["grid"])
            if r == 0:
                ax.set_title(f"|K| = {k}", fontsize=9.5, color=t["ink"], pad=7)
            ax.axhline(0, color=t["mut"], lw=.7, alpha=.7, zorder=1)
            for a, b, ci in d["bands"]:
                if ci is None:
                    ax.axvspan(a - .5, b + .5, color=t["band"], lw=0, zorder=0)
                else:
                    ax.axvspan(a - .5, b + .5, color=t["xy"][ci], alpha=.20,
                               lw=0, zorder=0)
            X = np.arange(d["T"])
            for key, ekey, ci, _ in SER:
                m, e = d["M"][key], d["M"][ekey]
                ax.fill_between(X, m - e, m + e, color=t["xy"][ci], alpha=.22,
                                lw=0, zorder=2)
                ax.plot(X, m, color=t["xy"][ci], lw=1.1, zorder=3,
                        solid_capstyle="round")
                # points outside the row's y range (BOS is excluded from it) are
                # drawn as clipped arrows with their value printed
                off = np.where(~np.isnan(m) & ((m < YL[0]) | (m > YL[1])))[0]
                for q in off:
                    below = m[q] < YL[0]
                    ax.plot([q], [YL[0] if below else YL[1]],
                            marker="v" if below else "^", color=t["xy"][ci],
                            ms=4, clip_on=False, zorder=6)
                    ax.annotate(f"{m[q]:+.1f}", (q, YL[0] if below else YL[1]),
                                xytext=(3, 3 if not below else -8),
                                textcoords="offset points", fontsize=6,
                                color=t["xy"][ci], ha="left", clip_on=False, zorder=6)
            ax.set_xlim(-.5, d["T"] - .5); ax.set_ylim(*YL)
            ax.set_xticks(list(range(0, d["T"], 96)))
            ax.text(.985, .04, f"n={d['n']}", transform=ax.transAxes, ha="right",
                    va="bottom", fontsize=6.3, color=t["mut"])
            if c != 0: ax.tick_params(labelleft=False)
            if r != len(ROWS) - 1: ax.tick_params(labelbottom=False)
        axes[r][0].annotate(lab, (0, .5), xycoords="axes fraction", xytext=(-42, 0),
                            textcoords="offset points", ha="right", va="center",
                            fontsize=8.5, color=t["ink"], linespacing=1.35)
    fig.supxlabel("position of the newline (token index in the sequence)",
                  fontsize=9, color=t["mut"], y=.022)
    fig.supylabel("Δ log P  vs. no newline", fontsize=9, color=t["ink"],
                  x=.16 / fig.get_figwidth())
    h = [plt.Line2D([], [], color=t["xy"][ci], lw=2, label=lab)
         for _, _, ci, lab in SER]
    lg = fig.legend(handles=h, loc="upper right", frameon=False, fontsize=8.5,
                    ncol=2, bbox_to_anchor=(.995, .998), columnspacing=1.8)
    for tx in lg.get_texts(): tx.set_color(t["ink"])
    # the left gutter is reserved in inches so the row labels never collide with
    # the y-axis title
    W = fig.get_figwidth()
    fig.subplots_adjust(left=1.75 / W, right=1 - .12 / W, top=.885, bottom=.085,
                        wspace=.07, hspace=.26)
    out = os.path.join(A.outdir, "nlkgrid")
    fig.savefig(out + ".png", dpi=170, facecolor=t["bg"])
    if A.pdf: fig.savefig(out + ".pdf", facecolor=t["bg"])
    plt.close(fig)
    print("wrote", out + ".png" + (" + .pdf" if A.pdf else ""))


render()
