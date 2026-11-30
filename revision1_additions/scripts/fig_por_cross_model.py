"""Cross-model proportion-of-bucket-range scatter (replaces the old
fig_norm_swing cross-model figure). Saves to
revision1/paper/iclr2027/figures/fig_norm_swing.png so the paper's
\\includegraphics path keeps working unchanged.

Metric (per fact-pair, per domain):

    por_c = (E_c[LH] - E_c[HL]) / (max_bucket - min_bucket)

The denominator is a fixed per-domain constant, not a model-dependent
single-fact gap, so the ratio cannot be inflated by small or near-zero
model gaps. Each point is one model-configuration: x = mean |por_single|,
y = mean |por_split|, averaged over 14 kept domains x 10 fact-pairs.

Base configurations are drawn in green, Instruct configurations in
orange (the paper's palette).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from domain_meta import DROPPED  # type: ignore
from multi_domain_boundary import DOMAINS  # type: ignore

PAPER_MAIN = Path("results/multi_domain_boundary.json")
OUT        = Path("revision1/paper/iclr2027/figures/fig_norm_swing.png")

GREEN  = "#136F77"
ORANGE = "#B0562A"

# (size_label, full hf name, family, is_instruct)
CONFIGS = [
    ("2.8B",     "EleutherAI/pythia-2.8b",                    "Pythia",  False),
    ("1.5B",     "Qwen/Qwen2.5-1.5B",                         "Qwen",    False),
    ("1.5B",     "Qwen/Qwen2.5-1.5B-Instruct",                "Qwen",    True),
    ("3B",       "Qwen/Qwen2.5-3B",                           "Qwen",    False),
    ("3B",       "Qwen/Qwen2.5-3B-Instruct",                  "Qwen",    True),
    ("7B",       "Qwen/Qwen2.5-7B",                           "Qwen",    False),
    ("7B",       "Qwen/Qwen2.5-7B-Instruct",                  "Qwen",    True),
    ("135M",     "HuggingFaceTB/SmolLM2-135M",                "SmolLM2", False),
    ("135M",     "HuggingFaceTB/SmolLM2-135M-Instruct",       "SmolLM2", True),
    ("360M",     "HuggingFaceTB/SmolLM2-360M",                "SmolLM2", False),
    ("360M",     "HuggingFaceTB/SmolLM2-360M-Instruct",       "SmolLM2", True),
    ("1.7B",     "HuggingFaceTB/SmolLM2-1.7B",                "SmolLM2", False),
    ("1.7B",     "HuggingFaceTB/SmolLM2-1.7B-Instruct",       "SmolLM2", True),
    ("1B",       "tiiuae/Falcon3-1B-Base",                    "Falcon",  False),
    ("1B",       "tiiuae/Falcon3-1B-Instruct",                "Falcon",  True),
    ("3B",       "tiiuae/Falcon3-3B-Base",                    "Falcon",  False),
    ("3B",       "tiiuae/Falcon3-3B-Instruct",                "Falcon",  True),
    ("7B",       "tiiuae/Falcon3-7B-Base",                    "Falcon",  False),
    ("7B",       "tiiuae/Falcon3-7B-Instruct",                "Falcon",  True),
    ("10B",      "tiiuae/Falcon3-10B-Base",                   "Falcon",  False),
    ("10B",      "tiiuae/Falcon3-10B-Instruct",               "Falcon",  True),
    ("1B",       "allenai/OLMo-2-0425-1B",                    "OLMo",    False),
    ("1B",       "allenai/OLMo-2-0425-1B-Instruct",           "OLMo",    True),
    ("7B",       "allenai/OLMo-2-1124-7B",                    "OLMo",    False),
    ("7B",       "allenai/OLMo-2-1124-7B-Instruct",           "OLMo",    True),
    ("13B",      "allenai/OLMo-2-1124-13B",                   "OLMo",    False),
    ("13B",      "allenai/OLMo-2-1124-13B-Instruct",          "OLMo",    True),
    ("E2B",      "google/gemma-4-E2B",                        "Gemma",   False),
    ("E2B",      "google/gemma-4-E2B-it",                     "Gemma",   True),
    ("E4B",      "google/gemma-4-E4B",                        "Gemma",   False),
    ("E4B",      "google/gemma-4-E4B-it",                     "Gemma",   True),
]

# One marker shape per family. Chosen from matplotlib's standard set to
# be visually distinct at small sizes.
FAMILY_MARKER = {
    "Pythia":  "o",   # circle
    "Qwen":    "s",   # square
    "SmolLM2": "D",   # diamond
    "Falcon":  "^",   # triangle up
    "OLMo":    "v",   # triangle down
    "Gemma":   "P",   # filled plus
}


def bucket_ranges():
    out = {}
    for dc, dspec in DOMAINS.items():
        if dc in DROPPED:
            continue
        b = [x for x in dspec["buckets"] if isinstance(x, (int, float))]
        out[dc] = (max(b) - min(b)) if b else 1.0
    return out


def per_model(paper, mname, ranges):
    sing, split = [], []
    for dc, db in paper[mname].items():
        if dc in DROPPED or "items" not in db:
            continue
        rng = ranges[dc]
        for it in db["items"]:
            sing.append(it["single_swing"] / rng)
            split.append(it["split_swing"] / rng)
    sp = np.array(sing); xp = np.array(split)
    return {
        "mean_single": float(np.mean(np.abs(sp))),
        "mean_split":  float(np.mean(np.abs(xp))),
        "frac_split_bigger": float((np.abs(xp) > np.abs(sp)).mean()),
        "n_split_bigger": int((np.abs(xp) > np.abs(sp)).sum()),
        "n_total": int(len(sp)),
    }


def main():
    paper = json.loads(PAPER_MAIN.read_text())
    ranges = bucket_ranges()
    rows = []
    for size_lbl, mname, family, is_inst in CONFIGS:
        if mname not in paper:
            print(f"  missing paper data: {mname}")
            continue
        s = per_model(paper, mname, ranges)
        s["size_lbl"]  = size_lbl
        s["family"]    = family
        s["is_inst"]   = is_inst
        s["color"]     = ORANGE if is_inst else GREEN
        s["marker"]    = FAMILY_MARKER[family]
        rows.append(s)

    print(f"{'model':<40}  {'single':>8}  {'split':>8}   frac bigger")
    for r in rows:
        tag = f"{r['family']} {r['size_lbl']}{'-I' if r['is_inst'] else ''}"
        print(f"{tag:<40}  {r['mean_single']:>8.4f}  {r['mean_split']:>8.4f}   "
              f"{r['n_split_bigger']:>3d}/{r['n_total']} "
              f"({r['frac_split_bigger']*100:>5.1f}%)")

    # Zoomed axes: data maxes are ~0.23 single and ~0.54 split, so limits
    # of 0.25 x 0.6 use the plot area efficiently without cropping any
    # points. Aspect no longer equal, but the y=x reference line is still
    # drawn over the common sub-range.
    fig, ax = plt.subplots(figsize=(9, 8))
    XLIM = (0.0, 0.25)
    YLIM = (0.0, 0.60)
    diag_max = min(XLIM[1], YLIM[1])
    ax.plot([0, diag_max], [0, diag_max],
            color="#555", linestyle="--", linewidth=1, zorder=1)
    ax.axhline(0, color="#bbb", linewidth=0.6, zorder=0)
    ax.axvline(0, color="#bbb", linewidth=0.6, zorder=0)

    # Data markers: shape = family, facecolor = (orange filled for Instruct,
    # white filled + colored edge for Base).
    text_handles = []
    scatter_handles = []
    for r in rows:
        x = float(np.clip(r["mean_single"], *XLIM))
        y = float(np.clip(r["mean_split"],  *YLIM))
        face = r["color"] if r["is_inst"] else "white"
        edge = r["color"]
        scatter_handles.append(
            ax.scatter([x], [y], marker=r["marker"], s=110, c=face,
                       edgecolors=edge, linewidths=1.4, zorder=3)
        )
        # Size label: initial position nudged slightly to the right in
        # axes coords so the label doesn't start on top of the marker.
        text_handles.append(
            ax.text(x + 0.004, y, r["size_lbl"], fontsize=8.5,
                    color="#333", va="center", ha="left", zorder=4)
        )

    # Spread overlapping labels (text-text only; no annotate/arrow so
    # positions don't fly far from their anchors).
    try:
        from adjustText import adjust_text
        adjust_text(text_handles, ax=ax,
                    expand=(1.2, 1.2),
                    force_text=(0.3, 0.4),
                    only_move={"text": "y"},
                    arrowprops=dict(arrowstyle="-", color="#999",
                                    lw=0.5, alpha=0.6))
    except ImportError:
        pass

    ax.set_xlim(*XLIM); ax.set_ylim(*YLIM)
    ax.set_xlabel(r"Single-turn mean $|\widetilde{\Delta}| "
                  r"= |E_{LH} - E_{HL}| / \mathrm{BR}_d$",
                  fontsize=13)
    ax.set_ylabel(r"Split-turn mean $|\widetilde{\Delta}| "
                  r"= |E_{LH} - E_{HL}| / \mathrm{BR}_d$",
                  fontsize=13)
    ax.tick_params(labelsize=11)
    ax.grid(alpha=0.2)

    # Legend: 6 family shapes + 2 fill-style entries for base/instruct.
    from matplotlib.lines import Line2D
    family_handles = [
        Line2D([0], [0], marker=FAMILY_MARKER[f], color="none",
               markerfacecolor="#777", markeredgecolor="#333",
               markersize=10, label=f)
        for f in ["Pythia", "Qwen", "SmolLM2", "Falcon", "OLMo", "Gemma"]
    ]
    style_handles = [
        Line2D([0], [0], marker="o", color="none",
               markerfacecolor="white", markeredgecolor=GREEN,
               markersize=10, markeredgewidth=1.4, label="Base"),
        Line2D([0], [0], marker="o", color="none",
               markerfacecolor=ORANGE, markeredgecolor=ORANGE,
               markersize=10, label="Instruct"),
    ]
    fam_legend = ax.legend(handles=family_handles, loc="upper left",
                           title="Family", frameon=True, fontsize=10,
                           title_fontsize=11)
    ax.add_artist(fam_legend)
    ax.legend(handles=style_handles, loc="lower right",
              title="Type", frameon=True, fontsize=10, title_fontsize=11)

    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"\nsaved {OUT}")


if __name__ == "__main__":
    main()
