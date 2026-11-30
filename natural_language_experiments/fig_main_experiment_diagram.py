"""Main-experiment diagram in the style of the CoT paper's Figure 1: two
columns (single-turn vs split-turn), each with a `Model Input' rounded box
and a `Model Output' rounded box. Uses Qwen 2.5 1.5B-Instruct greedy
completions on an Adult Census fact-pair (\$7,298 in capital gains vs 5th/6th
grade schooling) as the concrete example. The diagram uses a simplified
illustrative prompt; the actual scored prompt is A/B classification (see the
paper's models appendix and multi_domain_boundary.py).

Colors: paper palette (green #136F77 for Input tab, orange #B0562A for
Output tab). HIGH fact tinted pale green, LOW fact tinted pale purple, the
chat-template boundary tinted red. Box heights hug their content.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# --- Content: Wine Quality fact-pair (HIGH = 11.8% alcohol, LOW = 0.71 g/L
# volatile acidity) scored under Qwen 2.5 1.5B-Instruct greedy decoding
# for the diagram only. HIGH-first ordering; the same pair in LOW-first
# ordering gives the other two conditions of the four-condition design.
# Prompts here drop the word "real" for readability -- the actual scored
# experiments use the exact strings in the appendix.
HIGH = "This red wine has 11.8% alcohol (high alcohol is associated with higher quality)."
LOW  = "This red wine has 0.71 g/L volatile acidity (high volatile acidity is associated with lower quality)."
Q    = "Weighing both features, what quality score would you give this wine, and why?"

# Verbatim Qwen 2.5 1.5B-Instruct greedy completions (trimmed to opening +
# conclusion sentence to keep the boxes readable; middle discussion
# sentences elided with [...]). Both responses recall both facts, but the
# split-turn response weights the second-mentioned (LOW) feature more
# heavily and gives a lower score.
ANS_SINGLE = ("I would rate this red wine as 6 out of 8. The high alcohol "
              "content at 11.8% suggests that it may be robust or full-bodied "
              "[...] the wine's quality falls short of excellent standards.")
ANS_SPLIT  = ("I would rate this red wine as 4 out of 8. The high alcohol "
              "content suggests robustness and complexity [...] the high level "
              "of volatile acidity indicates that there may be an off-putting "
              "sour or acidic character, which could detract from overall "
              "quality.")

# --- Style ---
GREEN         = "#136F77"
ORANGE        = "#B0562A"
HIGH_TINT     = "#d3e5e7"   # pale green (HIGH fact)
LOW_TINT      = "#f2d6be"   # pale orange (LOW fact)
BOUNDARY_TINT = "#fff2b8"   # pale yellow (chat-template boundary)
EDGE          = "#555555"

FS_TAB      = 12
FS_HEADER   = 16
FS_CONTENT  = 12.5

LINE_H     = 0.032   # axis-frac height per text line at FS_CONTENT
HIGHL_PAD  = 0.012   # top/bot padding inside a highlighted block
TOP_PAD    = 0.062   # from box top edge to first content line
BOT_PAD    = 0.020   # from last content line to box bottom edge
BLOCK_GAP  = 0.012   # vertical gap between successive content blocks


def wrap(text: str, width: int = 42) -> str:
    words = text.split()
    lines, cur = [], ""
    for w in words:
        if not cur:
            cur = w
        elif len(cur) + 1 + len(w) <= width:
            cur += " " + w
        else:
            lines.append(cur); cur = w
    if cur: lines.append(cur)
    return "\n".join(lines)


def block_height(text: str, highlight) -> float:
    n = text.count("\n") + 1
    if highlight is not None:
        return HIGHL_PAD + LINE_H * n + HIGHL_PAD
    return LINE_H * n


def draw_labeled_box(ax, x, y_top, w, label, tab_color, content_blocks):
    """Rounded box sized to content, with a colored tab label overlapping the
    top-left edge.

    content_blocks: list of (text, highlight_color_or_None).
    Returns the height used (so caller can lay out the next box below).
    """
    total_content = sum(block_height(t, h) for t, h in content_blocks)
    total_content += BLOCK_GAP * (len(content_blocks) - 1)
    h = TOP_PAD + total_content + BOT_PAD

    # Main box
    ax.add_patch(FancyBboxPatch(
        (x, y_top - h), w, h,
        boxstyle="round,pad=0.005,rounding_size=0.018",
        facecolor="white", edgecolor=EDGE, linewidth=1.3,
    ))

    # Tab
    tab_w = 0.19
    tab_h = 0.048
    tab_x = x + 0.020
    tab_y = y_top - tab_h / 2
    ax.add_patch(FancyBboxPatch(
        (tab_x, tab_y), tab_w, tab_h,
        boxstyle="round,pad=0.004,rounding_size=0.018",
        facecolor=tab_color, edgecolor=EDGE, linewidth=1.0,
    ))
    ax.text(tab_x + tab_w / 2, tab_y + tab_h / 2, label,
            ha="center", va="center",
            fontsize=FS_TAB, fontweight="bold", color="white")

    # Content
    text_x = x + 0.028
    y_cursor = y_top - TOP_PAD
    for i, (text, highlight) in enumerate(content_blocks):
        bh = block_height(text, highlight)
        if highlight is not None:
            block_w = w - 0.056
            ax.add_patch(FancyBboxPatch(
                (text_x - 0.010, y_cursor - bh), block_w, bh,
                boxstyle="round,pad=0.003,rounding_size=0.010",
                facecolor=highlight, edgecolor="none",
            ))
            ax.text(text_x, y_cursor - HIGHL_PAD, text,
                    ha="left", va="top", fontsize=FS_CONTENT, color="#111")
        else:
            ax.text(text_x, y_cursor, text,
                    ha="left", va="top", fontsize=FS_CONTENT, color="#111")
        y_cursor -= bh
        if i < len(content_blocks) - 1:
            y_cursor -= BLOCK_GAP

    return h


def render_column(ax, title: str, split: bool):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.5, 0.985, title, ha="center", va="top",
            fontsize=FS_HEADER, fontweight="bold", color="#111")

    x = 0.04
    w = 0.76

    if not split:
        input_blocks = [
            (wrap(HIGH), HIGH_TINT),
            (wrap(LOW),  LOW_TINT),
            (wrap(Q),    None),
        ]
    else:
        input_blocks = [
            (wrap(HIGH), HIGH_TINT),
            ("(empty assistant turn: chat-template boundary)", BOUNDARY_TINT),
            (wrap(LOW), LOW_TINT),
            (wrap(Q),    None),
        ]

    y_top = 0.94
    in_h = draw_labeled_box(ax, x, y_top, w,
                            "Model Input", GREEN, input_blocks)

    out_y_top = y_top - in_h - 0.045
    ans = ANS_SINGLE if not split else ANS_SPLIT
    draw_labeled_box(ax, x, out_y_top, w,
                     "Model Output", ORANGE,
                     [(wrap(ans), None)])


def main() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 8))
    render_column(axes[0], "Single-turn", split=False)
    render_column(axes[1], "Split-turn",  split=True)
    plt.tight_layout()
    out = Path("results/fig_main_experiment_diagram_2026-09-24.png")
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
