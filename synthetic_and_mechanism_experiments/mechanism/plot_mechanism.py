"""The GPT-2 mechanism figure. Panels run left to right by intervention complexity.

  a  observational (`attention_scan.py`): attention mass delivered to K and to X vs
     the boundary's proximity, every head. Delta is the GAP -- the number of filler
     tokens between the boundary and K -- so 0 is adjacency. The scan itself indexes
     by an offset with the boundary at 0, and offsets 0 and -1 are unscanned (they
     would overwrite the copy or the induction target); as a gap those sit at -1 and
     -2, off the left edge, so the plotted range is contiguous. The 4 heads with the
     largest mean-square departure from zero are drawn dark; the rest are hairlines.
     Columns share y between rows.
  b  fixed recipe (`path_patch.py --combos`): every head's edge patched, choosing
     which stream donates the key and which the value. Top restores from 0, bottom
     knocks out from 1; the dashed line is the target in each direction.
  c  greedy search (`path_patch.py --greedy-full`), one unit (layer, head, channel,
     source) added per step. Top restores boundary k/v into a clean run; bottom knocks
     clean k/v into the boundary run. Read the knockout only as far as its first
     crossing of zero (unit 13): a minimising greedy keeps going into net harm.

Note on b, knockout row: keys from X with values from K leaves 0.11 of the effect,
*less* than patching every stream at once (0.16). That is not an error -- the joint
patch is measurably non-additive, as the channel decomposition also shows (k alone
leaves 0.08, v alone 0.20, k and v together 0.16). Each bar is a separate measured
forward pass; nothing here is a sum of marginals.

Colour = which stream donated (K = cue at 33, X = target at 34);
marker shape / hatch = which channel (key or value).

Usage (from the repository root):
    python mechanism/plot_mechanism.py
"""
import argparse, glob, json, os

import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

ap = argparse.ArgumentParser()
ap.add_argument("--datadir", default="results/mechanism")
ap.add_argument("--outdir", default="figures")
ap.add_argument("--model", default="gpt2")
A = ap.parse_args()
os.makedirs(A.outdir, exist_ok=True)
J = lambda f: json.load(open(os.path.join(A.datadir, f)))

T = dict(bg="#fcfcfb", ink="#0b0b0b", mut="#52514e", grid="#e4e8ea", zero="#b8c2c6",
         gray="#8d9296", dark="#3f464a")
POSCOL = {"33": "#2a78d6", "34": "#eb6834"}
PNAME = {"33": "K", "34": "X"}
HATCH = {"k": "", "v": "///"}


def mstyle(ch, col):
    """'+' is drawn by its edge, so it takes the colour there and no bg outline.
    A stroked plus reads as a different shape from the filled triangle; a filled X
    did not."""
    if ch == "k":
        return dict(marker="+", ms=8.5, mec=col, mfc="none", mew=1.15)
    return dict(marker="v", ms=8, color=col, mec=T["bg"], mew=.7)


OFF_RANGE, OFF_TO_GAP = (1, 32), 1      # plot the gap, not the scan's raw offset
XLIM, XTICKS, N_THICK, LW_THICK = (0, 31), [0, 15, 30], 4, 1.15
FS_TICK, FS_AX, FS_TITLE, FS_SMALL, FS_LEG = 7, 8, 8.5, 6.5, 7
LABELPAD = 3
DASH = (0, (4, 3))              # one dash pattern for every target reference line
YLIM_FRAC = (-.12, 1.12)        # shared by b and c: both are fractions of the effect

fig = plt.figure(figsize=(11.6, 4.9))
fig.patch.set_facecolor(T["bg"])
gs = fig.add_gridspec(2, 3, width_ratios=[1.25, .66, .80], height_ratios=[1, 1],
                      left=.058, right=.99, top=.895, bottom=.125,
                      wspace=.13, hspace=.18)


def style(ax, fs=FS_TICK):
    ax.set_facecolor(T["bg"])
    ax.tick_params(colors=T["mut"], labelsize=fs, pad=1.5, length=2.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(T["grid"])


# ---------------------------------------------------------------- a
BOLD = r"$\mathbf{\backslash n\ \leftarrow\Delta\rightarrow\ K}$"
SCANS = [(f"attnscan_{A.model}_forward.npz", "F1   " + BOLD + " X   F2   K"),
         (f"attnscan_{A.model}_backward.npz", "F1   K X   F2   " + BOLD)]
TARGETS = ["K", "X"]
gsa = gs[:, 0].subgridspec(2, 2, wspace=.20, hspace=.34)
axa = [[fig.add_subplot(gsa[r, c]) for c in range(2)] for r in range(2)]
DATA = {}
for r, (f, rtitle) in enumerate(SCANS):
    z = np.load(os.path.join(A.datadir, f))
    dl = z["deltas"]; keep = (dl >= OFF_RANGE[0]) & (dl <= OFF_RANGE[1])
    DATA[r] = (dl[keep] - OFF_TO_GAP,
               {"K": z["delta"][keep][:, 0], "X": z["delta"][keep][:, 1]})
YL = {}                                     # one y range per column, across both rows
for c, tgt in enumerate(TARGETS):
    lo = min(DATA[r][1][tgt].min() for r in (0, 1))
    hi = max(DATA[r][1][tgt].max() for r in (0, 1))
    pad = .06 * (hi - lo)
    YL[tgt] = (lo - pad, hi + pad)
for r, (f, rtitle) in enumerate(SCANS):
    x, series = DATA[r]
    for c, tgt in enumerate(TARGETS):
        ax = axa[r][c]; style(ax)
        D = series[tgt]
        flat = (D ** 2).mean(0).ravel()
        top = set(np.argsort(-flat)[:N_THICK].tolist())
        ax.axhline(0, color=T["zero"], lw=.6, zorder=1)
        for L in range(D.shape[1]):
            for H in range(D.shape[2]):
                if L * D.shape[2] + H not in top:
                    ax.plot(x, D[:, L, H], color=T["gray"], lw=.35, alpha=.45, zorder=2)
        for idx in top:
            L, H = divmod(int(idx), D.shape[2])
            ax.plot(x, D[:, L, H], color=T["dark"], lw=LW_THICK, alpha=.9, zorder=3)
        ax.set_xlim(*XLIM); ax.set_xticks(XTICKS); ax.set_ylim(*YL[tgt])
        if c == 0:                       # one y label per row, on the left column
            ax.set_ylabel("Δ attention", fontsize=FS_AX, color=T["ink"],
                          labelpad=LABELPAD)
        if tgt == "X":                   # sparser ticks, no thousandths
            ax.set_yticks([-.05, 0, .05, .10])
            ax.set_yticklabels([f"{v:.2f}" for v in (-.05, 0, .05, .10)])
        if r == 0:
            ax.tick_params(labelbottom=False)
for r, (_f, rtitle) in enumerate(SCANS):          # one schematic per row, centred
    q0, q1 = axa[r][0].get_position(), axa[r][1].get_position()
    fig.text((q0.x0 + q1.x1) / 2, q0.y1 + .010, rtitle, ha="center", va="bottom",
             fontsize=FS_TITLE, color=T["ink"])


# ---------------------------------------------------------------- b
CEIL = J(f"pathpatch_{A.model}_combos_restore.json")["ceiling"]
ORDER = ["k@33 v@33", "k@33 v@34", "k@34 v@33", "k@34 v@34", "k@33,34 v@33,34"]
BARS = [(f"pathpatch_{A.model}_combos_restore.json", False,
         "Restore from boundary seq."),
        (f"pathpatch_{A.model}_combos_knockout.json", True,
         "Knockout to baseline seq.")]
axb = []
for row, (f, invert, title) in enumerate(BARS):
    ax = fig.add_subplot(gs[row, 1]); style(ax); axb.append(ax)
    CB = J(f)
    ax.axhline(1 if invert else 0, color=T["zero"], lw=.8, zorder=1)   # bar anchor
    ax.axhline(0 if invert else 1, color=T["zero"], lw=.7, ls=DASH, zorder=1)
    for i, lab in enumerate(ORDER):
        v = CB["res"][f"combo|{lab}"][0] / CB["ceiling"]
        base, hgt = (v, 1 - v) if invert else (0.0, v)
        ks = lab.split()[0][2:].split(","); vs = lab.split()[1][2:].split(",")
        parts = [("k", p) for p in ks] + [("v", p) for p in vs]
        w = .80 / len(parts)
        for j, (c_, p) in enumerate(parts):
            ax.bar(i - .40 + w * (j + .5), hgt, bottom=base, width=w * .90,
                   color=POSCOL[p], hatch=HATCH[c_], edgecolor=T["bg"],
                   linewidth=.5, zorder=3)
        if invert:
            ax.text(i, v - .05, f"{v:.2f}", ha="center", va="top",
                    fontsize=FS_SMALL, color=T["ink"])
        else:
            ax.text(i, (v + .045) if v >= 0 else .045, f"{v:.2f}", ha="center",
                    va="bottom", fontsize=FS_SMALL, color=T["ink"])
    ax.set_xticks(range(len(ORDER)))
    ax.set_xticklabels([f"keys: {PNAME[a]}\nvals: {PNAME[b]}" for a, b in
                        (("33", "33"), ("33", "34"), ("34", "33"), ("34", "34"))]
                       + ["keys: K,X\nvals: K,X"], fontsize=FS_SMALL,
                       color=T["mut"], linespacing=1.15)
    ax.set_ylim(*YLIM_FRAC); ax.set_yticks([0, .5, 1.0])
    ax.set_title(title, fontsize=FS_TITLE, color=T["ink"], pad=3)
    ax.set_ylabel("fraction of effect", fontsize=FS_AX, color=T["ink"],
                  labelpad=LABELPAD)
    if row == 0:
        ax.tick_params(labelbottom=False)
hb = [Patch(facecolor="#d8dcde", edgecolor=T["mut"], lw=.5, label="key"),
      Patch(facecolor="#d8dcde", hatch="///", edgecolor=T["mut"], lw=.5, label="value")]
lgb = axb[0].legend(handles=hb, loc="center left", frameon=False, fontsize=FS_LEG,
                    handlelength=1.1, handletextpad=.35, labelspacing=.2,
                    borderaxespad=.4)
for tx in lgb.get_texts():
    tx.set_color(T["ink"])


# ---------------------------------------------------------------- c
def curve(pattern):
    """One greedy path, reassembled from however many segments it was run in.

    A long search is checkpointed and resumed, so its steps can be spread over
    several result files; each step is keyed by its index, so they merge cleanly.
    """
    steps = {}
    for f in sorted(glob.glob(os.path.join(A.datadir, pattern))):
        for k, v in json.load(open(f))["res"].items():
            if k.startswith("chan_greedy"):
                steps[int(k.replace("chan_greedy", ""))] = v
    if not steps:
        raise SystemExit(f"no greedy steps matched {pattern} in {A.datadir}")
    return [steps[i] for i in sorted(steps)]


PATHS = [("restore", f"pathpatch_{A.model}_restore_*.json", 0.0, 10,
          "Greedy restore from boundary seq."),
         ("knockout", f"pathpatch_{A.model}_knockout_*.json", 1.0, 5,
          "Greedy knockout to baseline seq.")]
REF = {}
for row, (key, pattern, start, nlab, title) in enumerate(PATHS):
    ax = fig.add_subplot(gs[row, 2]); style(ax); REF[key] = ax
    rows = curve(pattern)
    # only the target is marked; the starting point needs no line
    ax.axhline(1 if key == "restore" else 0, color=T["zero"], lw=.7, ls=DASH,
               zorder=1)
    ax.plot([0] + list(range(1, len(rows) + 1)),
            [start] + [r[1] / CEIL for r in rows],
            color=T["zero"], lw=1.0, zorder=2)
    for i, r in enumerate(rows):
        ch, rest = r[0].split(":")
        head, p = rest.split("@")
        ax.plot(i + 1, r[1] / CEIL, ls="", zorder=4, clip_on=False,
                **mstyle(ch, POSCOL[p]))
        if i < nlab:
            ax.annotate(head, (i + 1, r[1] / CEIL), xytext=(0, 9),
                        textcoords="offset points", ha="center", va="bottom",
                        rotation=90, fontsize=FS_SMALL, color=POSCOL[p],
                        zorder=5)
    ax.set_xlim(0, 20); ax.set_ylim(*YLIM_FRAC)
    ax.set_yticks([0, .25, .5, .75, 1.0])
    ax.set_title(title, fontsize=FS_TITLE, color=T["ink"], pad=3)
    ax.set_ylabel("fraction of effect", fontsize=FS_AX, color=T["ink"],
                  labelpad=LABELPAD)
    if row == 0:
        ax.tick_params(labelbottom=False)
REF["knockout"].set_xlabel("Number of patches", fontsize=FS_AX, color=T["ink"],
                           labelpad=LABELPAD)
h2 = [Line2D([], [], ls="", label="key", **mstyle("k", T["mut"])),
      Line2D([], [], ls="", label="value", **mstyle("v", T["mut"])),
      Line2D([], [], marker="s", ls="", ms=7, color=POSCOL["33"], label="from K"),
      Line2D([], [], marker="s", ls="", ms=7, color=POSCOL["34"], label="from X")]
lg = REF["restore"].legend(handles=h2, loc="lower right", frameon=False,
                           fontsize=FS_LEG,
                           ncol=2, handletextpad=.4, labelspacing=.25,
                           columnspacing=.9, borderaxespad=.5)
for tx in lg.get_texts():
    tx.set_color(T["ink"])

for ax, lab in ((axa[0][0], "a"), (axb[0], "b"), (REF["restore"], "c")):
    ax.annotate(lab, (0, 1), xycoords="axes fraction", xytext=(-28, 13),
                textcoords="offset points", fontsize=12, fontweight="bold",
                color=T["ink"], va="top")
# a spans two columns, so its x label is figure text -- align it with c's axis label
fig.canvas.draw()
_yl = REF["knockout"].xaxis.label.get_window_extent()
_p0, _p1 = axa[1][0].get_position(), axa[1][1].get_position()
fig.text((_p0.x0 + _p1.x1) / 2, _yl.y0 / fig.bbox.height,
         r"Δ   (gap between the \n and K, tokens)", ha="center", va="bottom",
         fontsize=FS_AX, color=T["ink"])

for ext in ("png", "svg"):
    out = os.path.join(A.outdir, f"mech_{A.model}.{ext}")
    fig.savefig(out, dpi=200, facecolor=T["bg"])
    print("wrote", out)
