"""7-point boundary-strength spectrum comparison across the 3 rebuttal
models. Addresses Reviewers fRvT & wZjj: does the effect scale with how
strongly the prompt signals a turn boundary, or is it a step function at
the chat template?

Spectrum order (weakest -> strongest boundary):
  1. single_nobound   -- facts share one sentence (just a space)
  2. single_filler    -- facts linked by " and " (minimal conjunction)
  3. single           -- two sentences, same user turn  (paper baseline)
  4. single_newline   -- two sentences, same user turn, split by \n
  5. split_okay       -- chat-template boundary, assistant says "Okay."
  6. split            -- chat-template boundary, empty assistant turn
                        (paper baseline)
  7. split_ack        -- chat-template boundary, assistant restates fact 1

Y-axis: mean |swing| / bucket_range, averaged across 14 kept domains and
10 fact pairs per domain. Denominator is the fixed per-domain bucket
range -- the same reviewer-proof metric used in fig_proportion_of_range.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from domain_meta import DROPPED  # type: ignore
from multi_domain_boundary import DOMAINS  # type: ignore

R = Path("revision1/results/revision1_2026-11")
PAPER_MAIN = Path("results/multi_domain_boundary.json")

GREEN  = "#136F77"
ORANGE = "#B0562A"

MODELS = [
    ("Qwen 1.5B-I",   "Qwen/Qwen2.5-1.5B-Instruct",  "Qwen__Qwen2.5-1.5B-Instruct",  "#136F77"),
    ("Gemma E2B-it",  "google/gemma-4-E2B-it",       "google__gemma-4-E2B-it",       "#B0562A"),
    ("OLMo 2 1B",     "allenai/OLMo-2-0425-1B",      "allenai__OLMo-2-0425-1B",      "#6a51a3"),
]

VARIANTS = [
    ("single_nobound",  "No boundary"),
    ("single_filler",   "Facts joined\nby ' and '"),
    ("single",          "Facts split\nby sentence"),
    ("single_newline",  "Facts split\nby newline"),
    ("split",           "Asst turn\n= ' '"),
    ("split_okay",      "Asst turn\n= 'Okay.'"),
    ("split_ack",       "Asst turn\n= restates\nfact 1"),
]


def bucket_ranges():
    out = {}
    for dc, dspec in DOMAINS.items():
        if dc in DROPPED:
            continue
        b = [x for x in dspec["buckets"] if isinstance(x, (int, float))]
        out[dc] = (max(b) - min(b)) if b else 1.0
    return out


def _mean_se(vals):
    """Return (mean, standard error of the mean) over the sample."""
    a = np.asarray(vals, dtype=float)
    if a.size == 0:
        return None, None
    m = float(a.mean())
    se = float(a.std(ddof=1) / np.sqrt(a.size)) if a.size > 1 else 0.0
    return m, se


def mean_por_from_r1(safe, variant, ranges):
    """Return (mean, SE, n) of |swing|/bucket_range over all (domain, pair)
    in the revision1 JSON for (safe_model, variant)."""
    p = R / f"{safe}__{variant}.json"
    if not p.exists():
        return None, None, 0
    data = json.loads(p.read_text())
    vals = []
    for dcode, dblock in data.items():
        if dcode in DROPPED or "items" not in dblock:
            continue
        rng = ranges[dcode]
        for it in dblock["items"]:
            s = it.get(f"{variant}_swing")
            if s is None or not np.isfinite(s):
                continue
            vals.append(abs(s) / rng)
    m, se = _mean_se(vals)
    return m, se, len(vals)


def mean_por_from_paper(paper, mname, variant, ranges):
    """(mean, SE, n) for the baseline single/split cells drawn from the
    paper's main-run JSON."""
    if mname not in paper:
        return None, None, 0
    vals = []
    for dcode, dblock in paper[mname].items():
        if dcode in DROPPED or "items" not in dblock:
            continue
        rng = ranges[dcode]
        for it in dblock["items"]:
            s = it.get(f"{variant}_swing")
            if s is None or not np.isfinite(s):
                continue
            vals.append(abs(s) / rng)
    m, se = _mean_se(vals)
    return m, se, len(vals)


def main():
    ranges = bucket_ranges()
    paper = json.loads(PAPER_MAIN.read_text())

    rows = []
    for mlabel, mname, safe, color in MODELS:
        row = {"label": mlabel, "color": color}
        for vkey, _ in VARIANTS:
            if vkey in ("single", "split"):
                m, se, n = mean_por_from_paper(paper, mname, vkey, ranges)
            else:
                m, se, n = mean_por_from_r1(safe, vkey, ranges)
            row[vkey] = m
            row[f"{vkey}_se"] = se
            row[f"{vkey}_n"] = n
        rows.append(row)

    # Print numeric table (mean, with SE in parens)
    print(f"{'model':<14}" + "".join(f"{v:>14}" for v, _ in VARIANTS))
    for r in rows:
        print(f"{r['label']:<14}" + "".join(
            f"  {r[v]:>5.3f}±{r[f'{v}_se']:>4.3f}"
            if r[v] is not None else f"{'—':>14}"
            for v, _ in VARIANTS
        ))

    # -- Figure: grouped bars with +/-1 SE whiskers
    fig, ax = plt.subplots(figsize=(13, 5.5))
    n_variants = len(VARIANTS)
    n_models = len(rows)
    x = np.arange(n_variants)
    bar_w = 0.25

    for i, r in enumerate(rows):
        ys  = [r[v]           if r[v] is not None else np.nan
               for v, _ in VARIANTS]
        es  = [r[f"{v}_se"]   if r[f"{v}_se"] is not None else 0.0
               for v, _ in VARIANTS]
        offset = (i - (n_models - 1) / 2) * bar_w
        ax.bar(x + offset, ys, bar_w, yerr=es,
               label=r["label"], color=r["color"],
               edgecolor="#333", linewidth=0.5,
               error_kw=dict(ecolor="#333", elinewidth=1.0, capsize=3))

    # Dashed vertical line marking the single->split transition (between
    # positions 3 'single_newline' and 4 'split' (paper baseline)).
    ax.axvline(3.5, color="#999", linestyle="--", lw=1, zorder=0)

    # Reserve ~12% headroom above the tallest bar so the "single-turn" /
    # "split-turn" labels sit cleanly above the data.
    ymax = ax.get_ylim()[1]
    ax.set_ylim(0, ymax * 1.14)
    label_y = ymax * 1.05
    ax.text(1.5, label_y, "single-turn", color="#555", fontsize=15,
            fontweight="bold", ha="center", va="center")
    ax.text(5.0, label_y, "split-turn",  color="#555", fontsize=15,
            fontweight="bold", ha="center", va="center")

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in VARIANTS], fontsize=13)
    ax.tick_params(axis="y", labelsize=12)
    ax.set_ylabel(r"Mean proportion-of-range swing  "
                  r"$|E_{LH} - E_{HL}| / \mathrm{BR}_d$",
                  fontsize=14)
    ax.legend(loc="upper left", frameon=True, fontsize=13)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    fig.tight_layout()
    out = Path("revision1/results/fig_spectrum.png")
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
