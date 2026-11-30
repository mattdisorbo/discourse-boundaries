"""Per-domain proportion-of-bucket-range grids.

For each model configuration, render one grid with 14 domain panels.
Each panel plots the 10 fact-pairs as (x, y) = (por_single, por_split)
where

    por_c = (E_c[LH] - E_c[HL]) / (max_bucket - min_bucket).

The denominator is a fixed per-domain constant, so there is no
"weak pair" / "clipped pair" distinction -- every pair is on the same
scale, uses one marker style, and no normalization can blow up.

Saves two things:
  1. The grid for the main-text reference configuration (Qwen 2.5
     1.5B-Instruct) to
     revision1/paper/iclr2027/figures/fig_norm_by_domain_main.png
  2. All 31 per-config grids to
     revision1/paper/iclr2027/figures/norm_by_domain/{safe_model}.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from domain_meta import CODE_TO_TITLE, DROPPED, kept_domains  # type: ignore
from multi_domain_boundary import DOMAINS  # type: ignore

MAIN_JSON = Path("results/multi_domain_boundary.json")
OUT_DIR   = Path("revision1/paper/iclr2027/figures/norm_by_domain")
MAIN_OUT  = Path("revision1/paper/iclr2027/figures/fig_norm_by_domain_main.png")
MAIN_REF  = "Qwen/Qwen2.5-1.5B-Instruct"

ORANGE = "#B0562A"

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

BUCKET_RANGE = {}
for dcode, dspec in DOMAINS.items():
    b = dspec["buckets"]
    numeric = [x for x in b if isinstance(x, (int, float))]
    BUCKET_RANGE[dcode] = (max(numeric) - min(numeric)) if numeric else 1.0


def safe(m): return m.replace("/", "__")


def render_config(label, mname, main_data, out_path):
    """Render one 14-panel grid for a single configuration."""
    n = len(DOMAIN_ORDER)
    ncols = 5
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.8 * ncols, 2.8 * nrows),
                             sharex=True, sharey=True, squeeze=False)

    LIM = 0.75   # typical por swing values fit well within +/- 0.75

    for idx, dcode in enumerate(DOMAIN_ORDER):
        r, c = divmod(idx, ncols)
        ax = axes[r, c]
        title = CODE_TO_TITLE.get(dcode, dcode)

        items = main_data.get(dcode, {}).get("items", [])
        if not items:
            ax.axis("off")
            continue

        rng = BUCKET_RANGE.get(dcode, 1.0) or 1.0

        xs, ys = [], []
        for mp in items:
            s = mp.get("single_swing")
            x = mp.get("split_swing")
            if s is None or x is None: continue
            if not (np.isfinite(s) and np.isfinite(x)): continue
            xs.append(s / rng)
            ys.append(x / rng)

        ax.plot([-LIM, LIM], [-LIM, LIM], "--", color="#555",
                linewidth=0.8, zorder=1)
        ax.axhline(0, color="#ccc", linewidth=0.5, zorder=0)
        ax.axvline(0, color="#ccc", linewidth=0.5, zorder=0)

        # Clip values to the panel bounds for display; mark clipped points
        # with a triangle so readers see which pairs are extreme.
        xs_strong, ys_strong, xs_clip, ys_clip = [], [], [], []
        for x, y in zip(xs, ys):
            xc = float(np.clip(x, -LIM, LIM))
            yc = float(np.clip(y, -LIM, LIM))
            if (x != xc) or (y != yc):
                xs_clip.append(xc); ys_clip.append(yc)
            else:
                xs_strong.append(xc); ys_strong.append(yc)

        ax.scatter(xs_strong, ys_strong, s=40, c=ORANGE,
                   edgecolors="white", linewidth=0.6, zorder=3)
        ax.scatter(xs_clip, ys_clip, s=45, c=ORANGE, marker="^",
                   edgecolors="white", linewidth=0.6, zorder=3)

        ax.set_title(title, fontsize=13)
        ax.set_xlim(-LIM, LIM); ax.set_ylim(-LIM, LIM)
        ax.tick_params(labelsize=11)
        ax.grid(alpha=0.2)

    for j in range(n, nrows * ncols):
        r, c = divmod(j, ncols)
        axes[r, c].axis("off")

    fig.suptitle(
        f"{label}: single-turn vs split-turn order swing, "
        "expressed as a fraction of the domain's bucket range",
        fontsize=22, y=1.00,
    )
    fig.supxlabel("Single-turn swing / bucket range", fontsize=20)
    fig.supylabel("Split-turn swing / bucket range",  fontsize=20)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    main = json.loads(MAIN_JSON.read_text())
    for label, mname in CONFIGS:
        if mname not in main:
            print(f"  skip {mname} (missing)")
            continue
        out = OUT_DIR / f"{safe(mname)}.png"
        render_config(label, mname, main[mname], out)
        print(f"  wrote {out}")
        if mname == MAIN_REF:
            render_config(label, mname, main[mname], MAIN_OUT)
            print(f"  wrote {MAIN_OUT} (main-text reference)")


if __name__ == "__main__":
    main()
