"""Normalized-swing scatter.

For each (config, domain, pair) compute:
    norm_single = single_swing / (e_high - e_low)
    norm_split  = split_swing  / (e_high - e_low)
where single_swing = E_single[LH] - E_single[HL] (analogously for split),
and E[high], E[low] are the expected answers under a single-fact prompt
(HIGH-only or LOW-only, with no boundary).

Bounded [-1, 1] when the boundary/order effect is bounded by the total
high-vs-low information gap; sign preserved (unlike |x|/|s|).

Main figure: per-config mean scatter (x = mean norm_single, y = mean
norm_split) across all 14 domains x 10 pairs. Base configs in green,
Instruct configs in orange (the paper palette). Diagonal y=x line for
reference (points above the line show boundary amplification of the
existing swing).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from domain_meta import DROPPED

MAIN_JSON = Path("results/multi_domain_boundary.json")
SFACT_DIR = Path("results/single_fact_2026-09-24")

# Config metadata: (label, model_name, family, is_instruct)
CONFIGS = [
    # (short_label, full_name, family, is_instruct)
    ("Pythia 2.8B",       "EleutherAI/pythia-2.8b",                    "pythia", False),
    ("Qwen 1.5B",         "Qwen/Qwen2.5-1.5B",                         "qwen",   False),
    ("Qwen 1.5B-I",       "Qwen/Qwen2.5-1.5B-Instruct",                "qwen",   True),
    ("Qwen 3B",           "Qwen/Qwen2.5-3B",                           "qwen",   False),
    ("Qwen 3B-I",         "Qwen/Qwen2.5-3B-Instruct",                  "qwen",   True),
    ("Qwen 7B",           "Qwen/Qwen2.5-7B",                           "qwen",   False),
    ("Qwen 7B-I",         "Qwen/Qwen2.5-7B-Instruct",                  "qwen",   True),
    ("SmolLM2 135M",      "HuggingFaceTB/SmolLM2-135M",                "smollm", False),
    ("SmolLM2 135M-I",    "HuggingFaceTB/SmolLM2-135M-Instruct",       "smollm", True),
    ("SmolLM2 360M",      "HuggingFaceTB/SmolLM2-360M",                "smollm", False),
    ("SmolLM2 360M-I",    "HuggingFaceTB/SmolLM2-360M-Instruct",       "smollm", True),
    ("SmolLM2 1.7B",      "HuggingFaceTB/SmolLM2-1.7B",                "smollm", False),
    ("SmolLM2 1.7B-I",    "HuggingFaceTB/SmolLM2-1.7B-Instruct",       "smollm", True),
    ("Falcon 1B",         "tiiuae/Falcon3-1B-Base",                    "falcon", False),
    ("Falcon 1B-I",       "tiiuae/Falcon3-1B-Instruct",                "falcon", True),
    ("Falcon 3B",         "tiiuae/Falcon3-3B-Base",                    "falcon", False),
    ("Falcon 3B-I",       "tiiuae/Falcon3-3B-Instruct",                "falcon", True),
    ("Falcon 7B",         "tiiuae/Falcon3-7B-Base",                    "falcon", False),
    ("Falcon 7B-I",       "tiiuae/Falcon3-7B-Instruct",                "falcon", True),
    ("Falcon 10B",        "tiiuae/Falcon3-10B-Base",                   "falcon", False),
    ("Falcon 10B-I",      "tiiuae/Falcon3-10B-Instruct",               "falcon", True),
    ("OLMo 1B",           "allenai/OLMo-2-0425-1B",                    "olmo",   False),
    ("OLMo 1B-I",         "allenai/OLMo-2-0425-1B-Instruct",           "olmo",   True),
    ("OLMo 7B",           "allenai/OLMo-2-1124-7B",                    "olmo",   False),
    ("OLMo 7B-I",         "allenai/OLMo-2-1124-7B-Instruct",           "olmo",   True),
    ("OLMo 13B",          "allenai/OLMo-2-1124-13B",                   "olmo",   False),
    ("OLMo 13B-I",        "allenai/OLMo-2-1124-13B-Instruct",          "olmo",   True),
    ("Gemma E2B",         "google/gemma-4-E2B",                        "gemma4", False),
    ("Gemma E2B-I",       "google/gemma-4-E2B-it",                     "gemma4", True),
    ("Gemma E4B",         "google/gemma-4-E4B",                        "gemma4", False),
    ("Gemma E4B-I",       "google/gemma-4-E4B-it",                     "gemma4", True),
]

GREEN  = "#136F77"
ORANGE = "#B0562A"
EPS = 1e-9


def safe(mname: str) -> str:
    return mname.replace("/", "__")


def norm_swings_for_config(main_data, sfact_data):
    """Aggregate at (config, domain) level, then across domains.
    For each domain: mean_gap = mean(e_high - e_low across 10 pairs),
    mean_swing = mean(swing across 10 pairs), norm = mean_swing / mean_gap.
    Domains where mean_gap <= 0 (model doesn't distinguish HIGH>LOW on average)
    are skipped -- the normalized swing is undefined there.
    Returns (norm_single_per_domain, norm_split_per_domain) arrays."""
    ns, np_ = [], []
    for dcode, dblock in main_data.items():
        if dcode.startswith("_") or dcode in DROPPED:
            continue
        if "items" not in dblock: continue
        sf = sfact_data.get(dcode)
        if sf is None or "items" not in sf: continue

        gaps = [sp["e_high"] - sp["e_low"] for sp in sf["items"]]
        mean_gap = float(np.mean(gaps))
        if not np.isfinite(mean_gap) or mean_gap <= EPS:
            continue  # model doesn't discriminate HIGH>LOW on this domain

        mean_ss = float(np.mean([mp["single_swing"] for mp in dblock["items"]]))
        mean_sp = float(np.mean([mp["split_swing"]  for mp in dblock["items"]]))
        ns.append(mean_ss / mean_gap)
        np_.append(mean_sp / mean_gap)
    return np.array(ns), np.array(np_)


def load_all():
    main = json.loads(MAIN_JSON.read_text())
    rows = []
    for label, mname, family, is_inst in CONFIGS:
        sf_path = SFACT_DIR / f"{safe(mname)}.json"
        if not sf_path.exists():
            print(f"  MISSING single-fact: {mname}")
            continue
        if mname not in main:
            print(f"  MISSING main-run: {mname}")
            continue
        sfact = json.loads(sf_path.read_text())
        ns, np_ = norm_swings_for_config(main[mname], sfact)
        if len(ns) == 0:
            print(f"  NO VALID PAIRS: {mname}")
            continue
        n = len(ns)
        mean_s = float(np.mean(ns)); se_s = float(np.std(ns, ddof=1) / np.sqrt(n))
        mean_p = float(np.mean(np_)); se_p = float(np.std(np_, ddof=1) / np.sqrt(n))
        rows.append({
            "label": label, "mname": mname, "family": family, "is_inst": is_inst,
            "n": n,
            "mean_single": mean_s, "se_single": se_s,
            "mean_split":  mean_p, "se_split":  se_p,
        })
    return rows


def make_scatter(rows):
    fig, ax = plt.subplots(figsize=(9, 9))

    LIM = (-1.0, 3.5)   # square axes to keep y=x at a true 45deg

    ax.plot(LIM, LIM, color="#555", linestyle="--", linewidth=1, zorder=1)
    ax.axhline(0, color="#bbb", linewidth=0.6, zorder=0)
    ax.axvline(0, color="#bbb", linewidth=0.6, zorder=0)

    for r in rows:
        x = float(np.clip(r["mean_single"], *LIM))
        y = float(np.clip(r["mean_split"],  *LIM))
        ax.text(x, y, r["label"], fontsize=10.5, color=ORANGE,
                ha="center", va="center", zorder=3)

    ax.set_xlim(*LIM); ax.set_ylim(*LIM)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Single-turn normalized swing  $(E_{LH} - E_{HL}) / (E_H - E_L)$", fontsize=12)
    ax.set_ylabel("Split-turn normalized swing", fontsize=12)
    ax.tick_params(labelsize=11)
    ax.grid(alpha=0.2)

    fig.tight_layout()
    out = Path("results/fig_norm_swing_2026-09-24.png")
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")


def main():
    rows = load_all()
    print()
    print(f"loaded {len(rows)} configs")
    # Print a compact summary table
    print(f"{'label':<32} {'single':>10} {'split':>10}   ratio")
    for r in sorted(rows, key=lambda r: r["mean_split"] / max(r["mean_single"], EPS), reverse=True):
        s = r["mean_single"]; p = r["mean_split"]
        ratio = p / s if abs(s) > EPS else float("nan")
        print(f"{r['label']:<32} {s:>+10.3f} {p:>+10.3f}   {ratio:>+6.2f}")
    Path("results/norm_swing_summary.json").write_text(json.dumps(rows, indent=2))
    print("wrote results/norm_swing_summary.json")
    make_scatter(rows)


if __name__ == "__main__":
    main()
