"""Per-domain normalized-swing scatter grid.

For each configuration we render one grid: 14 panels (one per kept domain).
Each panel plots the 10 fact-pairs of that domain as (x, y) = (single-turn
normalized swing, split-turn normalized swing), both divided by the model's
own single-fact gap E[HIGH alone] - E[LOW alone]. y = x line is drawn; points
above it show boundary amplification of the same-signed order effect.

Marker legend per panel:
  * filled: |single-fact gap| >= 5% of the domain's bucket range
  * hollow: single-fact gap is < 5% of the range (model barely discriminates
    HIGH vs LOW; normalization is unstable, shown for completeness)
  * triangle: point clipped to +/-1.5 for legibility

Panel title lists median gap/range and the number of "weak" pairs (out of 10).
Colors: orange = single-turn/split-turn dots per the paper palette.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from domain_meta import CODE_TO_TITLE, DROPPED, kept_domains
from multi_domain_boundary import DOMAINS

MAIN_JSON = Path("results/multi_domain_boundary.json")
SFACT_DIR = Path("results/single_fact_2026-09-24")
OUT_DIR   = Path("results/norm_by_domain_2026-09-24")

CLIP = 1.5
WEAK_FRAC = 0.05

ORANGE = "#B0562A"
GREEN  = "#136F77"

CONFIGS = [
    ("Qwen 2.5 1.5B",           "Qwen/Qwen2.5-1.5B"),
    ("Qwen 2.5 1.5B-Instruct",  "Qwen/Qwen2.5-1.5B-Instruct"),
    ("Qwen 2.5 3B",             "Qwen/Qwen2.5-3B"),
    ("Qwen 2.5 3B-Instruct",    "Qwen/Qwen2.5-3B-Instruct"),
    ("Qwen 2.5 7B",             "Qwen/Qwen2.5-7B"),
    ("Qwen 2.5 7B-Instruct",    "Qwen/Qwen2.5-7B-Instruct"),
    ("SmolLM2 135M",            "HuggingFaceTB/SmolLM2-135M"),
    ("SmolLM2 135M-Instruct",   "HuggingFaceTB/SmolLM2-135M-Instruct"),
    ("SmolLM2 360M",            "HuggingFaceTB/SmolLM2-360M"),
    ("SmolLM2 360M-Instruct",   "HuggingFaceTB/SmolLM2-360M-Instruct"),
    ("SmolLM2 1.7B",            "HuggingFaceTB/SmolLM2-1.7B"),
    ("SmolLM2 1.7B-Instruct",   "HuggingFaceTB/SmolLM2-1.7B-Instruct"),
    ("Falcon 3 1B-Base",        "tiiuae/Falcon3-1B-Base"),
    ("Falcon 3 1B-Instruct",    "tiiuae/Falcon3-1B-Instruct"),
    ("Falcon 3 3B-Base",        "tiiuae/Falcon3-3B-Base"),
    ("Falcon 3 3B-Instruct",    "tiiuae/Falcon3-3B-Instruct"),
    ("Falcon 3 7B-Base",        "tiiuae/Falcon3-7B-Base"),
    ("Falcon 3 7B-Instruct",    "tiiuae/Falcon3-7B-Instruct"),
    ("Falcon 3 10B-Base",       "tiiuae/Falcon3-10B-Base"),
    ("Falcon 3 10B-Instruct",   "tiiuae/Falcon3-10B-Instruct"),
    ("OLMo 2 1B",               "allenai/OLMo-2-0425-1B"),
    ("OLMo 2 1B-Instruct",      "allenai/OLMo-2-0425-1B-Instruct"),
    ("OLMo 2 7B",               "allenai/OLMo-2-1124-7B"),
    ("OLMo 2 7B-Instruct",      "allenai/OLMo-2-1124-7B-Instruct"),
    ("OLMo 2 13B",              "allenai/OLMo-2-1124-13B"),
    ("OLMo 2 13B-Instruct",     "allenai/OLMo-2-1124-13B-Instruct"),
    ("Gemma 4 E2B",             "google/gemma-4-E2B"),
    ("Gemma 4 E2B-it",          "google/gemma-4-E2B-it"),
    ("Gemma 4 E4B",             "google/gemma-4-E4B"),
    ("Gemma 4 E4B-it",          "google/gemma-4-E4B-it"),
    ("Pythia 2.8B",             "EleutherAI/pythia-2.8b"),
]

DOMAIN_ORDER = kept_domains()

# Bucket ranges from DOMAINS (max - min of the bucket list). Used to detect
# "weak" gaps as a fraction of the natural domain scale.
BUCKET_RANGE = {}
for dcode, dspec in DOMAINS.items():
    b = dspec["buckets"]
    numeric = [x for x in b if isinstance(x, (int, float))]
    if numeric:
        BUCKET_RANGE[dcode] = max(numeric) - min(numeric)
    else:
        BUCKET_RANGE[dcode] = 1.0  # categorical (A/B); use 1.0 as denominator


def safe(m): return m.replace("/", "__")


def render_config(label, mname, main_data, sfact_data):
    n = len(DOMAIN_ORDER)
    ncols = 5
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.2 * nrows),
                             sharex=True, sharey=True, squeeze=False)

    for idx, dcode in enumerate(DOMAIN_ORDER):
        r, c = divmod(idx, ncols)
        ax = axes[r, c]
        title = CODE_TO_TITLE.get(dcode, dcode)

        main_items = main_data.get(dcode, {}).get("items", [])
        sfact_items = sfact_data.get(dcode, {}).get("items", [])
        if not main_items or not sfact_items:
            ax.axis("off")
            continue

        rng = BUCKET_RANGE.get(dcode, 1.0) or 1.0

        gap_ratios = []
        xs_strong, ys_strong = [], []
        xs_weak, ys_weak = [], []
        xs_clip, ys_clip = [], []

        for mp, sp in zip(main_items, sfact_items):
            gap = sp["e_high"] - sp["e_low"]
            if not np.isfinite(gap) or abs(gap) < 1e-12:
                continue
            gap_ratios.append(gap / rng)
            x = mp["single_swing"] / gap
            y = mp["split_swing"]  / gap
            x_clip = np.clip(x, -CLIP, CLIP)
            y_clip = np.clip(y, -CLIP, CLIP)
            was_clipped = (x != x_clip) or (y != y_clip)
            weak = abs(gap) / rng < WEAK_FRAC
            if was_clipped:
                xs_clip.append(x_clip); ys_clip.append(y_clip)
            elif weak:
                xs_weak.append(x_clip); ys_weak.append(y_clip)
            else:
                xs_strong.append(x_clip); ys_strong.append(y_clip)

        # Diagonal + axes lines
        ax.plot([-CLIP, CLIP], [-CLIP, CLIP], "--", color="#555", linewidth=0.8, zorder=1)
        ax.axhline(0, color="#ccc", linewidth=0.5, zorder=0)
        ax.axvline(0, color="#ccc", linewidth=0.5, zorder=0)

        ax.scatter(xs_strong, ys_strong, s=40, c=ORANGE,
                   edgecolors="white", linewidth=0.6, zorder=3)
        ax.scatter(xs_weak, ys_weak, s=40, facecolors="none",
                   edgecolors=ORANGE, linewidth=1.0, zorder=3)
        ax.scatter(xs_clip, ys_clip, s=45, c=ORANGE, marker="^",
                   edgecolors="white", linewidth=0.6, zorder=3)

        med = float(np.median(gap_ratios)) if gap_ratios else float("nan")
        weak_ct = sum(1 for g in gap_ratios if abs(g) < WEAK_FRAC)
        ax.set_title(f"{title}\nmedian gap/range={med:+.2f}, weak={weak_ct}/{len(gap_ratios)}",
                     fontsize=8.5)
        ax.set_xlim(-CLIP, CLIP); ax.set_ylim(-CLIP, CLIP)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.2)

    # Hide any unused panels
    for j in range(n, nrows * ncols):
        r, c = divmod(j, ncols)
        axes[r, c].axis("off")

    fig.suptitle(f"{label}: single-turn vs split-turn order swing, normalized by the model's own single-fact gap "
                 f"$(E_H - E_L)$", fontsize=11, y=1.00)
    fig.supxlabel("Single-turn swing / $(E_H - E_L)$", fontsize=10)
    fig.supylabel("Split-turn swing / $(E_H - E_L)$", fontsize=10)
    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{safe(mname)}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def main():
    main = json.loads(MAIN_JSON.read_text())
    for label, mname in CONFIGS:
        sf_path = SFACT_DIR / f"{safe(mname)}.json"
        if not sf_path.exists() or mname not in main:
            print(f"  skip {mname} (missing data)")
            continue
        sfact = json.loads(sf_path.read_text())
        out = render_config(label, mname, main[mname], sfact)
        print(f"saved {out}")


if __name__ == "__main__":
    main()
