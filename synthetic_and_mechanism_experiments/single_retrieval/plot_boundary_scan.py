"""Boundary scan scatter: effect at pre1 against effect at pre2, one panel per model.

One point per boundary, +/-1 SE on both axes, labelled in place. The y = x diagonal is
drawn, so distance from it is the asymmetry between the two slots.

Usage:
    python single_retrieval/plot_boundary_scan.py [--pdf]
"""
import argparse, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import matplotlib.colors as mcolors

# Pairs sit side by side: base, then its tuned model. The last row is the
# leftovers (no tuned twin, a second OLMo finetune, and Gemma instruct only).
ORDER = ["qwen_base", "qwen_inst", "smollm2_base", "smollm2_inst",
         "pythia_base", "pythia_sft", "olmo2_base", "olmo2_inst",
         "gpt2", "neo", "olmo2_sft", "gemma4_e2b_it"]
TITLE = {
    "gpt2": "GPT-2\nbase",
    "neo": "GPT-Neo 1.3B\nbase",
    "pythia_base": "Pythia 2.8B\nbase",
    "pythia_sft": "Pythia 2.8B\nfinetuned",
    "qwen_base": "Qwen 1.5B\nbase",
    "qwen_inst": "Qwen 1.5B\ninstruct",
    "smollm2_base": "SmolLM2 1.7B\nbase",
    "smollm2_inst": "SmolLM2 1.7B\ninstruct",
    "olmo2_base": "OLMo 2 1B\nbase",
    "olmo2_sft": "OLMo 2 1B\nfinetuned",
    "olmo2_inst": "OLMo 2 1B\ninstruct",
    "gemma4_e2b_it": "Gemma 4 E2B\ninstruct",
}

ap = argparse.ArgumentParser()
ap.add_argument("--datadir", default="results/boundary_scan")
ap.add_argument("--outdir", default="figures")
ap.add_argument("--models", default=",".join(ORDER), help="comma-separated tags")
ap.add_argument("--ncol", type=int, default=4)
ap.add_argument("--nolabel", action="store_true",
                help="omit the token name on each point; the legend still names the kind")
ap.add_argument("--pdf", action="store_true", help="also write a PDF")
A = ap.parse_args()
os.makedirs(A.outdir, exist_ok=True)

DISP = {" ": "␣", "\n": "\\n", "\n\n": "\\n\\n", " the": "␣the", " and": "␣and",
        "template": "template", "scramble": "shuffled",
        "scramble_fix": "shuffled, \\n fixed", "randfill": "random ctrl"}
# category -> colour + marker (composite encoding, so identity never rests on hue alone)
CAT = {"punct": (0, "o"), "space": (1, "s"), "word": (2, "^"), "tpl": (3, "D")}
TPL_CONDS = ["template", "scramble", "scramble_fix", "randfill"]
# the template conditions are told apart by marker FILL, not by a text label:
# solid = intact, hollow = shuffled, shaded = shuffled with the final \n held.
# `randfill` is the null, so it gets a mark that reads as "not a boundary".
TPL_STYLE = {"template": ("D", "solid"), "scramble": ("D", "hollow"),
             "scramble_fix": ("D", "shaded"), "randfill": ("x", "solid")}
T = dict(bg="#fcfcfb", ink="#0b0b0b", mut="#52514e", grid="#e4e8ea", zero="#b8c2c6",
         cat=["#2a78d6", "#eb6834", "#1baf7a", "#5f6f75"])


def category(name):
    if name in TPL_CONDS: return "tpl"
    if name.strip() in ("the", "and"): return "word"
    if not name.strip(): return "space"
    return "punct"


tags = A.models.split(",")
M = {}
for tg in tags:
    p = os.path.join(A.datadir, f"bdryscan_{tg}.json")
    if not os.path.exists(p):
        print("missing, skipped:", tg); continue
    M[tg] = json.load(open(p))
if not M:
    raise SystemExit("no runs found")
NAMES = next(iter(M.values()))["singles"] + TPL_CONDS
print(f"{len(M)} model(s): {', '.join(M)}   {len(NAMES)} boundaries")


def val(b, slot, name):
    return b["res"].get(f"{slot}|{name}", [np.nan, np.nan])


def scatter():
    t = T
    keys = list(M)
    ncol = min(A.ncol, len(keys)); nrow = int(np.ceil(len(keys) / ncol))
    # --nolabel uses square panels. A wide cell plus equal aspect leaves empty
    # strips beside every plot, which is where the extra whitespace came from.
    if A.nolabel:
        panel, wsp, hsp = 1.85, 0.18, 0.42
        left_in, right_in, top_in, bottom_in = 0.82, 0.10, 0.52, 1.12
        fw = left_in + right_in + panel * (ncol + (ncol - 1) * wsp)
        fh = top_in + bottom_in + panel * (nrow + (nrow - 1) * hsp)
    else:
        fw, fh = 2.42 * ncol + .55, 2.42 * nrow + .62
    fig, axes = plt.subplots(nrow, ncol, squeeze=False, figsize=(fw, fh))
    fig.patch.set_facecolor(t["bg"])
    for ax in axes.ravel()[len(keys):]:
        ax.axis("off")
    for mi, tag in enumerate(keys):
        b = M[tag]
        ax = axes[mi // ncol][mi % ncol]
        ax.set_facecolor(t["bg"])
        tick_fs = 11 if A.nolabel else 6.2
        ax.tick_params(colors=t["mut"], labelsize=tick_fs, pad=1, length=2)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"): ax.spines[sp].set_color(t["grid"])
        X = np.array([val(b, "pre1", n) for n in NAMES])
        Y = np.array([val(b, "pre2", n) for n in NAMES])
        lo = min(np.nanmin(X[:, 0]), np.nanmin(Y[:, 0]))
        hi = max(np.nanmax(X[:, 0]), np.nanmax(Y[:, 0]))
        pad = .17 * (hi - lo); L = (lo - pad, hi + pad)
        ax.plot(L, L, color=t["zero"], lw=.7, ls=(0, (4, 3)), zorder=1)
        ax.axhline(0, color=t["zero"], lw=.6, zorder=1)
        ax.axvline(0, color=t["zero"], lw=.6, zorder=1)
        cx, cy = np.nanmean(X[:, 0]), np.nanmean(Y[:, 0])
        for i, n in enumerate(NAMES):
            ci, mk = CAT[category(n)]
            col = t["cat"][ci]
            mfc, ms = col, 3.4
            if n in TPL_CONDS:
                mk, fill = TPL_STYLE[n]
                ms = 4.4
                mfc = {"solid": col, "hollow": t["bg"],
                       "shaded": mcolors.to_rgba(col, .38)}[fill]
            if A.nolabel:
                ms = 6.2 if n in TPL_CONDS else 5.0
            ax.errorbar(X[i, 0], Y[i, 0], xerr=X[i, 1], yerr=Y[i, 1], fmt=mk,
                        ms=ms, color=col, mfc=mfc, mec=col, mew=1.0, ecolor=col,
                        elinewidth=.7, capsize=0, lw=0, zorder=3)
            if A.nolabel or n in TPL_CONDS:
                # fill carries the template identity; --nolabel drops every name
                continue
            # label pushed radially away from the panel's centroid
            vx, vy = X[i, 0] - cx, Y[i, 0] - cy
            r = float(np.hypot(vx, vy)) or 1.0
            dx, dy = 6.0 * vx / r, 6.0 * vy / r
            ax.annotate(DISP.get(n, n), (X[i, 0], Y[i, 0]), xytext=(dx, dy),
                        textcoords="offset points", fontsize=5.6, color=col,
                        zorder=4, annotation_clip=False,
                        ha="left" if dx >= 0 else "right",
                        va="bottom" if dy >= 0 else "top",
                        path_effects=[pe.withStroke(linewidth=1.4,
                                                    foreground=t["bg"])])
        ax.set_xlim(*L); ax.set_ylim(*L)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(TITLE.get(tag, tag),
                     fontsize=11 if A.nolabel else 7.6,
                     color=t["ink"], pad=3)
    tc = t["cat"][CAT["tpl"][0]]
    h = [plt.Line2D([], [], color=t["cat"][ci], marker=mk, ls="", ms=4.2, label=lab)
         for lab, (ci, mk) in [("punctuation", CAT["punct"]),
                               ("whitespace", CAT["space"]), ("word", CAT["word"])]]
    h += [plt.Line2D([], [], color=tc, marker=mk, ls="", ms=5, mec=tc, mew=1.0,
                     mfc={"solid": tc, "hollow": t["bg"],
                          "shaded": mcolors.to_rgba(tc, .38)}[fill], label=lab)
          for lab, (mk, fill) in [("template", TPL_STYLE["template"]),
                                  ("shuffled", TPL_STYLE["scramble"]),
                                  ("shuffled, final \\n fixed", TPL_STYLE["scramble_fix"]),
                                  ("random ctrl", TPL_STYLE["randfill"])]]
    lg = fig.legend(handles=h, loc="lower center", frameon=False,
                    fontsize=12 if A.nolabel else 7,
                    ncol=4 if A.nolabel else 7, bbox_to_anchor=(.5, .001),
                    columnspacing=1.3, handletextpad=.4)
    for tx in lg.get_texts(): tx.set_color(t["ink"])
    W, Hf = fig.get_figwidth(), fig.get_figheight()
    axis_fs = 12 if A.nolabel else 8
    fig.supxlabel("Δ log P(X)   ·   boundary before the 1st occurrence",
                  fontsize=axis_fs, color=t["mut"],
                  y=(0.70 if A.nolabel else .30) / Hf)
    fig.supylabel("Δ log P(X)   ·   boundary before the query",
                  fontsize=axis_fs, color=t["ink"],
                  x=(0.28 if A.nolabel else .12) / W)
    if A.nolabel:
        fig.subplots_adjust(left=left_in / W, right=1 - right_in / W,
                            top=1 - top_in / Hf, bottom=bottom_in / Hf,
                            wspace=wsp, hspace=hsp)
    else:
        fig.subplots_adjust(left=.40 / W, right=1 - .06 / W, top=1 - .12 / Hf,
                            bottom=.52 / Hf, wspace=.20, hspace=.22)
    out = os.path.join(A.outdir, "bdryscan_scatter")
    fig.savefig(out + ".png", dpi=220, facecolor=t["bg"],
                bbox_inches="tight", pad_inches=0.04)
    if A.pdf: fig.savefig(out + ".pdf", facecolor=t["bg"],
                          bbox_inches="tight", pad_inches=0.04)
    plt.close(fig); print(f"wrote {out}.png  ({len(keys)} panels, {nrow}x{ncol})")


scatter()
