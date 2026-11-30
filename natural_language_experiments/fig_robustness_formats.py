"""Robustness figure: per-model amplification under 4 answer-elicitation
formats. Uses the SAME estimator as the main text:

  Per-domain amp = exp(mean(r_i)) where r_i = log|x_i| - log|s_i| across the
  10 fact-pairs. Then per-model amp (per format) = geometric mean of the 14
  kept per-domain amps (dropping the 6 domains in domain_meta.DROPPED).
  Error bar = back-transformed +/- 1 SE of that geo mean from the log-scale
  SD across the kept domains.

No chart title (caption belongs in the .tex).
Y-axis label: 'Amplification'.
X-axis labels: model names (paper-facing short names).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from domain_meta import DROPPED

ROOT = Path("results/robustness_2026-09-20")
FORMATS = ["bare", "wrapped", "mc", "more_or_less"]
FORMAT_LABEL = {
    "bare": "Bare",
    "wrapped": "Wrapped",
    "mc": "Multiple choice",
    "more_or_less": "More-or-less",
}
FMT_COLOR = {
    "bare":         "#136F77",   # green (dark)   -- baseline
    "wrapped":      "#4a9ba3",   # green (light)
    "mc":           "#B0562A",   # orange (dark)
    "more_or_less": "#d38255",   # orange (light)
}
EPS = 1e-9


def per_domain_amp(items) -> float:
    """Per-domain amp using the per-pair log-amp mean estimator."""
    ss = np.asarray([r["single_swing"] for r in items], dtype=float)
    xs = np.asarray([r["split_swing"] for r in items], dtype=float)
    mask = (np.abs(ss) > EPS) & (np.abs(xs) > EPS)
    if mask.sum() < 2:
        return float("nan")
    r = np.log(np.abs(xs[mask])) - np.log(np.abs(ss[mask]))
    return float(np.exp(np.mean(r)))


def model_amp_and_ci(model_data: dict) -> tuple[float, float, float]:
    """Per-model amp for one format: geometric mean of per-domain amps across
    the 14 kept domains, with +/- 1 SE back-transformed from log-scale SD."""
    amps = []
    for k, v in model_data.items():
        if k in ("_meta", "_provenance") or k in DROPPED or "items" not in v:
            continue
        a = per_domain_amp(v["items"])
        if not np.isnan(a) and a > 0:
            amps.append(a)
    if len(amps) < 2:
        return (float("nan"), float("nan"), float("nan"))
    log_amps = np.log(amps)
    n = len(log_amps)
    m = float(np.mean(log_amps))
    se = float(np.std(log_amps, ddof=1) / np.sqrt(n))
    return (float(np.exp(m)), float(np.exp(m - se)), float(np.exp(m + se)))


def load_all() -> dict:
    """Return dict[model][format] = (point, lo, hi)."""
    out: dict = {}
    for fmt in FORMATS:
        fdir = ROOT / fmt
        if not fdir.exists():
            continue
        for jf in sorted(fdir.glob("*.json")):
            mname = jf.stem.replace("__", "/")
            d = json.loads(jf.read_text())
            out.setdefault(mname, {})[fmt] = model_amp_and_ci(d)
    return out


def short_label(mname: str) -> str:
    """Paper-facing short label for a model repo id."""
    fam_map = {
        "Qwen/Qwen2.5-":                   "Qwen 2.5 ",
        "HuggingFaceTB/SmolLM2-":           "SmolLM2 ",
        "tiiuae/Falcon3-":                 "Falcon 3 ",
        "allenai/OLMo-2-0425-":            "OLMo 2 ",
        "allenai/OLMo-2-1124-":            "OLMo 2 ",
        "google/gemma-4-":                 "Gemma 4 ",
        "meta-llama/Llama-3.1-":           "Llama 3.1 ",
        "EleutherAI/pythia-":              "Pythia ",
    }
    for prefix, short in fam_map.items():
        if mname.startswith(prefix):
            tail = mname[len(prefix):]
            return short + tail
    return mname.split("/")[-1]


def main() -> None:
    data = load_all()
    if not data:
        raise SystemExit("no data found under results/robustness_2026-09-20/")

    # Order models by cross-format geo mean of their amps (descending).
    def avg_amp(m: str) -> float:
        vals = [data[m][f][0] for f in FORMATS if f in data[m] and not np.isnan(data[m][f][0])]
        return float(np.exp(np.mean(np.log(vals)))) if vals else float("nan")

    models = sorted(data.keys(), key=lambda m: -avg_amp(m))

    n_m = len(models)
    n_f = len(FORMATS)
    w = 0.18
    x = np.arange(n_m)

    fig, ax = plt.subplots(figsize=(14, 6))
    for i, fmt in enumerate(FORMATS):
        heights = np.array([data[m].get(fmt, (np.nan,)*3)[0] for m in models])
        los     = np.array([data[m].get(fmt, (np.nan,)*3)[1] for m in models])
        his     = np.array([data[m].get(fmt, (np.nan,)*3)[2] for m in models])
        yerr = np.vstack([
            np.maximum(heights - los, 0),
            np.maximum(his - heights, 0),
        ])
        ax.bar(x + (i - n_f / 2 + 0.5) * w, heights, w, yerr=yerr, capsize=2,
               color=FMT_COLOR[fmt], edgecolor="white", linewidth=0.5,
               label=FORMAT_LABEL[fmt], error_kw={"elinewidth": 0.9})

    ax.axhline(1.0, color="black", linestyle="--", linewidth=1, alpha=0.7)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([short_label(m) for m in models], rotation=25, ha="right", fontsize=10)
    ax.set_ylabel("Amplification")
    ax.legend(loc="upper right", fontsize=9, ncol=2, framealpha=0.95)
    ax.grid(axis="y", which="both", alpha=0.3)
    ax.set_axisbelow(True)
    plt.tight_layout()
    out = Path("results/fig_robustness_formats_2026-09-24.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
