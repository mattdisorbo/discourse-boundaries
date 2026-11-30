"""Rebuttal setup diagram -- same style as the paper's Fig 1, but shows the
two NEW experimental setups introduced in Revision 1 alongside their
baselines so reviewers can see exactly how we probe the chat-template.

Fidelity: the prompt content shown in every Model-Input box is the exact
string that the revision1 runner (`multi_domain_boundary_r1.build_prompt_r1`)
passes to the tokenizer for the adult_income_real domain, pair 3 (capital
gains vs 5th/6th grade schooling). We render each turn as the chat template
does (`User:` / `Assistant:` labels), but the fact / question / system
strings and the HIGH-first ordering are copied verbatim from the runner.

The four panels are:
  Row 1 (Design 1): Single-turn baseline   |  Single-turn, no sentence boundary
  Row 2 (Design 2): Split-turn baseline    |  Split-turn, with 'Okay.' ack
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from multi_domain_boundary import DOMAINS  # noqa: E402
from revision1.multi_domain_boundary_r1 import (  # noqa: E402
    _strip_trailing_period, _lowercase_first_letter, FILLER_PHRASE,
)

# -- Content: adult_income_real pair 3 (same pair as paper Fig 1) ----
DOM = DOMAINS["adult_income_real"]
HIGH, LOW = DOM["pairs"][2]  # ("$7,298 in capital gains", "5th 6th grade")
Q = DOM["question"]

# -- Style (matches paper Fig 1) ----
GREEN         = "#136F77"
ORANGE        = "#B0562A"
HIGH_TINT     = "#d3e5e7"   # pale green (HIGH)
LOW_TINT      = "#dcc4e8"   # pale purple (LOW)
BOUNDARY_TINT = "#f7b5b5"   # red (chat-template boundary)
FILLER_TINT   = "#f0e2c6"   # pale sand (inert filler, Design 1)
ACK_TINT      = "#c7e2ff"   # pale blue (pragmatic ack, Design 2)
EDGE          = "#555555"

FS_TAB       = 11
FS_HEADER    = 13
FS_PANEL_TAG = 10
FS_CONTENT   = 11.5

# line_h is now computed per-panel from the renderer because axes in
# different gridspec rows have different pixel heights (so a fixed value
# in axes-coords makes the taller row's boxes look over-padded).
HIGHL_PAD = 0.010
TOP_PAD   = 0.085
BOT_PAD   = 0.020
BLOCK_GAP = 0.014


def wrap(text: str, width: int = 50) -> str:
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


def block_height(block, line_h) -> float:
    text, highlight = block[0], block[1]
    n = text.count("\n") + 1
    if highlight is not None:
        return HIGHL_PAD + line_h * n + HIGHL_PAD
    return line_h * n


def _measure_line_h(ax) -> float:
    """Height of one line of FS_CONTENT text in axes y-units.

    Axes with different gridspec row heights cover different numbers of
    pixels, so a fixed-in-axes-coords line height mis-sizes the taller
    row's boxes. We derive line_h analytically from the axes' assigned
    figure-relative position (via get_position(), which is correct as
    soon as the subplot is created -- no canvas draw needed)."""
    fig = ax.figure
    fig_px_h = fig.get_size_inches()[1] * fig.dpi
    ax_frac_h = ax.get_position().height
    ax_px_h = ax_frac_h * fig_px_h
    px_per_line = FS_CONTENT * 1.35 * fig.dpi / 72.0
    return px_per_line / ax_px_h


USER_TAG_COLOR = "#5a7fa3"
ASST_TAG_COLOR = "#777"


def _sub_height(sub) -> float:
    """sub = ('user'|'assistant', [(text, tint_or_None), ...]).
    Content height + tag + a bit of inner padding."""
    tag_h = 0.038
    inner = sum(block_height(b) for b in sub[1]) + BLOCK_GAP * (len(sub[1]) - 1)
    return tag_h + inner + 0.022


def _block_is_inline(block) -> bool:
    """Flow blocks encode flowing wrapped text whose background tint
    changes partway through (e.g. "fact A. fact B" with A in HIGH_TINT
    and B in LOW_TINT). Encoded as `(dict, None)` where the dict has
    keys {"flow": True, "parts": [(text, tint), ...], "sep": "."}."""
    return isinstance(block[0], dict) and block[0].get("flow")


# Rough chars that fit at FS_CONTENT per axes-x unit inside a role box.
# Tuned so flow-wrapped lines push close to the right edge of the box.
CHARS_PER_AX = 52


def _flow_wrap(parts, sep, max_chars):
    """Wrap `parts[0].text + sep + " " + parts[1].text + ...` by words,
    tagging each wrapped word with the originating part index so we know
    which tint to paint behind it. Returns list of lines, each a list of
    (word, part_idx).

    The separator character (e.g. ".") is attached to the last word of
    the preceding part so it inherits that part's tint."""
    tagged = []
    for pi, (text, _tint) in enumerate(parts):
        ws = text.split()
        if pi < len(parts) - 1:
            ws[-1] = ws[-1] + sep
        tagged += [(w, pi) for w in ws]

    lines = []
    cur, cur_len = [], 0
    for w, pi in tagged:
        extra = 1 if cur else 0
        if cur and cur_len + extra + len(w) > max_chars:
            lines.append(cur)
            cur, cur_len = [], 0
            extra = 0
        cur.append((w, pi))
        cur_len += extra + len(w)
    if cur:
        lines.append(cur)
    return lines


def _flow_block_height(block, avail_w, line_h) -> float:
    d = block[0]
    max_chars = max(8, int(avail_w * CHARS_PER_AX) - 2)
    lines = _flow_wrap(d["parts"], d["sep"], max_chars)
    return HIGHL_PAD * 2 + line_h * len(lines)


def draw_role_box(ax, x, y_top, w, role, blocks, line_h):
    tag_color = USER_TAG_COLOR if role == "user" else ASST_TAG_COLOR
    label = "User" if role == "user" else "Assistant"
    inner_text_w = w - 0.036
    inner = sum(
        _flow_block_height(b, inner_text_w, line_h) if _block_is_inline(b)
        else block_height(b, line_h)
        for b in blocks
    ) + BLOCK_GAP * (len(blocks) - 1)
    tag_h = 0.038
    h = tag_h + inner + 0.022

    # Outer rounded container
    ax.add_patch(FancyBboxPatch(
        (x, y_top - h), w, h,
        boxstyle="round,pad=0.003,rounding_size=0.012",
        facecolor="white", edgecolor="#bbb", linewidth=1.0,
    ))
    # Role tag strip (left-top). Width is big enough to hold the longer
    # "Assistant" label without clipping.
    tag_w = 0.16
    ax.add_patch(FancyBboxPatch(
        (x + 0.006, y_top - tag_h + 0.004), tag_w, tag_h - 0.004,
        boxstyle="round,pad=0.002,rounding_size=0.008",
        facecolor=tag_color, edgecolor="none",
    ))
    ax.text(x + 0.006 + tag_w / 2, y_top - tag_h / 2 + 0.002, label,
            ha="center", va="center", fontsize=9.5,
            fontweight="bold", color="white")

    text_x = x + 0.018
    y_cursor = y_top - tag_h - 0.006
    for i, block in enumerate(blocks):
        if _block_is_inline(block):
            d = block[0]
            parts = d["parts"]
            sep = d["sep"]
            avail_w = w - 0.036
            max_chars = max(8, int(avail_w * CHARS_PER_AX) - 2)
            lines = _flow_wrap(parts, sep, max_chars)
            n_lines = len(lines)
            bh = HIGHL_PAD * 2 + line_h * n_lines
            box_left = text_x - 0.008
            # Per-line: measure each run's actual rendered text width using
            # matplotlib's renderer, then draw a tight background patch
            # behind each run and the text on top of it.
            fig = ax.figure
            renderer = fig.canvas.get_renderer()
            inv = ax.transData.inverted()
            for li, line_words in enumerate(lines):
                line_y_top = y_cursor - HIGHL_PAD - line_h * li
                # Compose runs by merging consecutive same-part words
                runs = []  # list of (visible_text, part_idx)
                for w_txt, pi in line_words:
                    if runs and runs[-1][1] == pi:
                        runs[-1] = (runs[-1][0] + " " + w_txt, pi)
                    else:
                        runs.append((w_txt, pi))
                cur_x = box_left + 0.003
                for ri, (run_txt, pi) in enumerate(runs):
                    # Render a hidden text to measure width, then draw the
                    # tint patch beneath, then the visible text on top.
                    txt_obj = ax.text(cur_x, line_y_top - line_h / 2,
                                      run_txt, ha="left", va="center",
                                      fontsize=FS_CONTENT, color="#111")
                    bbox_px = txt_obj.get_window_extent(renderer=renderer)
                    (x0, _), (x1, _) = inv.transform(bbox_px.corners()[[0, 2]])
                    text_w = x1 - x0
                    tint = parts[pi][1]
                    if tint is not None:
                        ax.add_patch(FancyBboxPatch(
                            (cur_x - 0.004, line_y_top - line_h),
                            text_w + 0.008, line_h,
                            boxstyle="round,pad=0.0,rounding_size=0.004",
                            facecolor=tint, edgecolor="none", zorder=1,
                        ))
                    txt_obj.set_zorder(2)
                    # Advance past this run's text plus a single word-space
                    cur_x += text_w + 0.012
            y_cursor -= bh
        else:
            text, highlight = block
            bh = block_height((text, highlight), line_h)
            if highlight is not None:
                block_w = w - 0.036
                ax.add_patch(FancyBboxPatch(
                    (text_x - 0.008, y_cursor - bh), block_w, bh,
                    boxstyle="round,pad=0.002,rounding_size=0.008",
                    facecolor=highlight, edgecolor="none",
                ))
                ax.text(text_x, y_cursor - HIGHL_PAD, text,
                        ha="left", va="top", fontsize=FS_CONTENT, color="#111")
            else:
                ax.text(text_x, y_cursor, text,
                        ha="left", va="top", fontsize=FS_CONTENT, color="#111")
            y_cursor -= bh
        if i < len(blocks) - 1:
            y_cursor -= BLOCK_GAP

    return h


def panel(ax, tag, header, turns):
    """turns = list of (role, [(text, tint_or_None), ...]) in chronological order,
    followed by an implicit empty assistant 'generate here' marker.
    `tag` is kept in the signature for callsite stability but no longer drawn."""
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.5, 0.985, header, ha="center", va="top",
            fontsize=FS_HEADER, fontweight="bold", color="#111")

    line_h = _measure_line_h(ax)
    # Keep the pixel gap between the panel title and the first role box
    # consistent across rows by scaling it to the measured line height.
    y = 0.985 - 1.1 * line_h
    x = 0.06; w = 0.88
    for role, blocks in turns:
        h = draw_role_box(ax, x, y, w, role, blocks, line_h)
        y -= h + 0.014
    # Final "Assistant: (model generates here)" marker. Floor at y=0.02 so
    # it never clips below the axes when content is tall.
    marker_y = max(y, 0.025)
    ax.text(x + 0.018, marker_y, "Assistant: (model generates here)",
            ha="left", va="top", fontsize=9.5, color=ASST_TAG_COLOR,
            style="italic")
    # Crop the panel's y-range down to just the content so each panel
    # fills its allotted gridspec space, without empty axes below the
    # marker. Leaves a small bottom padding under the italic marker.
    ax.set_ylim(marker_y - line_h * 1.2, 1.0)


def main():
    # 2 rows (single-turn on top, split-turn on bottom).
    # Use an 8-column gridspec: top row has 4 panels (each 2 cols wide),
    # bottom row has 3 panels (each 2 cols wide) offset by one half-col so
    # they're centered under the top row.
    # Give the split-turn row more vertical space since it has 3 role
    # boxes vs. the single-turn row's 1, but not so much that the
    # single-turn panels look smushed.
    fig = plt.figure(figsize=(22, 8))
    gs = fig.add_gridspec(2, 8, hspace=0.12, wspace=0.08,
                          height_ratios=[0.6, 1.0],
                          top=0.94, bottom=0.04, left=0.05, right=0.985)
    axes_top = [fig.add_subplot(gs[0, 2 * i:2 * i + 2]) for i in range(4)]
    axes_bot = [fig.add_subplot(gs[1, 2 * i + 1:2 * i + 3]) for i in range(3)]

    # Precomputed strings used by multiple panels
    hi_nb = _strip_trailing_period(HIGH)
    lo_nb = _lowercase_first_letter(LOW)
    joined = hi_nb + " " + lo_nb
    hi_ack = _lowercase_first_letter(HIGH)

    # ==== Top row: single-turn spectrum (weakest -> strongest boundary) ====
    panel(axes_top[0],
          "",
          "No boundary",
          [
              ("user", [
                  ({"flow": True,
                    "parts": [(hi_nb, HIGH_TINT), (lo_nb, LOW_TINT)],
                    "sep": ""}, None),
                  (wrap(Q, 36), None),
              ]),
          ])

    hi_f = _strip_trailing_period(HIGH)
    lo_f = _lowercase_first_letter(LOW)
    panel(axes_top[1],
          "",
          "Facts joined by ' and '",
          [
              ("user", [
                  # "and" is the explicit connector -- give it no tint so it
                  # visually reads as the separator between the two facts.
                  ({"flow": True,
                    "parts": [(hi_f, HIGH_TINT),
                              ("and", None),
                              (lo_f, LOW_TINT)],
                    "sep": ""}, None),
                  (wrap(Q, 36), None),
              ]),
          ])

    panel(axes_top[2],
          "",
          "Facts split by sentence",
          [
              ("user", [
                  # Facts flow as one wrapped paragraph; background tint
                  # switches partway through at the sentence boundary.
                  ({"flow": True,
                    "parts": [(HIGH, HIGH_TINT), (LOW, LOW_TINT)],
                    "sep": ""}, None),
                  (wrap(Q, 36), None),
              ]),
          ])

    panel(axes_top[3],
          "",
          "Facts split by newline",
          [
              ("user", [
                  (wrap(HIGH, 36), HIGH_TINT),
                  ("--- \\n ---", None),
                  (wrap(LOW,  36), LOW_TINT),
                  (wrap(Q,    36), None),
              ]),
          ])

    # ==== Bottom row: split-turn spectrum
    # Order: blank assistant -> 'Okay.' -> restates fact 1.
    # All assistant turns use the same tint (BOUNDARY_TINT red).
    panel(axes_bot[0],
          "",
          "Assistant turn = ' '",
          [
              ("user",      [(wrap(HIGH, 36), HIGH_TINT)]),
              ("assistant", [("' '  (single space)", BOUNDARY_TINT)]),
              ("user",      [(wrap(LOW, 36), LOW_TINT),
                             (wrap(Q,   36), None)]),
          ])

    panel(axes_bot[1],
          "",
          "Assistant turn = 'Okay.'",
          [
              ("user",      [(wrap(HIGH, 36), HIGH_TINT)]),
              ("assistant", [("Okay.", BOUNDARY_TINT)]),
              ("user",      [(wrap(LOW, 36), LOW_TINT),
                             (wrap(Q,   36), None)]),
          ])

    panel(axes_bot[2],
          "",
          "Assistant turn = restates fact 1",
          [
              ("user",      [(wrap(HIGH, 36), HIGH_TINT)]),
              ("assistant", [(wrap(f"I noted that {hi_ack}", 36), BOUNDARY_TINT)]),
              ("user",      [(wrap(LOW, 36), LOW_TINT),
                             (wrap(Q,   36), None)]),
          ])

    # Row labels. Y positions are the row content centres (tuned so the
    # labels sit visually middle-aligned on the drawn boxes, not on the
    # raw axes bounds -- the top row's content doesn't fill its axes).
    fig.text(0.015, 0.77, "single-turn", rotation=90, fontsize=14,
             fontweight="bold", color=GREEN, va="center", ha="left")
    fig.text(0.015, 0.32, "split-turn",  rotation=90, fontsize=14,
             fontweight="bold", color=ORANGE, va="center", ha="left")

    fig.suptitle(
        "7 prompt variants",
        fontsize=14, y=0.985,
    )
    out = Path("revision1/results/fig_setups.png")
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
