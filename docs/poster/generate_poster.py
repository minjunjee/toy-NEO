#!/usr/bin/env python3
"""Generate the A0 portrait (841 x 1189 mm) KAIST MLML research poster.

Outputs `docs/poster/poster.pdf` (tracked) and local preview `poster.png` / `poster.html` (gitignored).
Run from anywhere inside the repository:
    python3 docs/poster/generate_poster.py
"""
from __future__ import annotations

import base64
import re
import shutil
import subprocess
from pathlib import Path

POSTER_DIR = Path(__file__).resolve().parent
KAIST_B64 = base64.b64encode((POSTER_DIR / "kaist_logo.svg").read_bytes()).decode("ascii")

# Disciplined 4-tone Swiss editorial palette
INK = "#0F172A"         # Headlines & primary labels
BODY = "#1E293B"        # Body copy
MUTED = "#475569"       # Secondary annotations
RULE = "#CBD5E1"        # Structural hairlines
GRID = "#E2E8F0"        # Chart gridlines
PAPER_TINT = "#F8FAFC"  # Subtle editorial tint

BLUE = "#004191"        # KAIST Deep Blue — Ours / Breakthrough
BLUE_MID = "#3B73C4"    # Secondary Ours / Joint modular
BLUE_TINT = "#EEF4FC"   # Soft blue highlight

RED = "#B83227"         # Shortcuts / Collapse / Failures
RED_TINT = "#FDF2F2"    # Soft failure tint

TEAL = "#136355"        # Open Frontier / Where-What / Invitation
TEAL_MID = "#3D9A8B"    # Secondary Teal (Crops)
TEAL_TINT = "#EEF7F5"   # Soft frontier tint

SLATE = "#64748B"       # Baselines dark
SLATE_LIGHT = "#94A3B8" # Baselines light

FONT_SANS = "'TeXGyreHeros', 'Liberation Sans', Helvetica, Arial, sans-serif"
FONT_SERIF = "'Linux Libertine O', 'TeXGyrePagella', Georgia, serif"


def mini_grid(
    x0: float,
    y0: float,
    size: float,
    n: int,
    cells: list[tuple[int, int, str]],
    border: str = INK,
    bg: str = "#FFFFFF",
) -> str:
    c = size / n
    out = [
        f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{size:.1f}" height="{size:.1f}" '
        f'fill="{bg}" stroke="{border}" stroke-width="1.35"/>'
    ]
    for i in range(1, n):
        out.append(
            f'<line x1="{x0 + i * c:.1f}" y1="{y0:.1f}" x2="{x0 + i * c:.1f}" '
            f'y2="{y0 + size:.1f}" stroke="{GRID}" stroke-width="0.75"/>'
        )
        out.append(
            f'<line x1="{x0:.1f}" y1="{y0 + i * c:.1f}" x2="{x0 + size:.1f}" '
            f'y2="{y0 + i * c:.1f}" stroke="{GRID}" stroke-width="0.75"/>'
        )
    for col_i, row_i, fill in cells:
        out.append(
            f'<rect x="{x0 + col_i * c + 1.0:.1f}" y="{y0 + row_i * c + 1.0:.1f}" '
            f'width="{c - 2.0:.1f}" height="{c - 2.0:.1f}" fill="{fill}"/>'
        )
    return "".join(out)


def svg_fig1_cut_one_wire() -> str:
    """Act 1 top schematic: Shortcut #1 (peeking at x0) vs. Cutting one wire (Markov rollout)."""
    g0 = [(0, 1, BLUE), (0, 2, BLUE), (0, 3, BLUE), (1, 3, BLUE)]
    g1 = [(1, 1, BLUE), (1, 2, BLUE), (1, 3, BLUE), (0, 3, BLUE)]
    g2 = [(3, 1, BLUE), (3, 2, BLUE), (3, 3, BLUE), (2, 3, BLUE)]
    g_bad = [(1, 1, RED), (2, 2, RED), (0, 3, RED), (3, 2, RED)]

    out = [f"""<svg viewBox="0 0 780 230" xmlns="http://www.w3.org/2000/svg" font-family="{FONT_SANS}">
  <defs>
    <marker id="arr-k" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse">
      <path d="M0 1 L9 5 L0 9 z" fill="{INK}"/>
    </marker>
    <marker id="arr-r" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse">
      <path d="M0 1 L9 5 L0 9 z" fill="{RED}"/>
    </marker>
    <marker id="arr-b" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse">
      <path d="M0 1 L9 5 L0 9 z" fill="{BLUE}"/>
    </marker>
  </defs>

  <!-- LEFT PANEL: SHORTCUT #1 -->
  <rect x="1" y="2" width="374" height="226" rx="4" fill="{RED_TINT}" stroke="{RED}" stroke-width="1.35"/>
  <rect x="1" y="2" width="374" height="31" rx="4" fill="{RED}"/>
  <rect x="1" y="23" width="374" height="10" fill="{RED}"/>
  <text x="14" y="22.5" fill="#FFFFFF" font-size="13.0" font-weight="700">SHORTCUT #1: Step 2 peeks back at original input x₀</text>
"""]
    out.append(mini_grid(14, 80, 56, 5, g0, border=INK))
    out.append(f'<text x="42" y="153" text-anchor="middle" fill="{INK}" font-size="12.0" font-weight="700">x₀ (input)</text>')

    out.append(f'<line x1="74" y1="108" x2="96" y2="108" stroke="{INK}" stroke-width="1.8" marker-end="url(#arr-k)"/>')
    out.append(f'<rect x="100" y="86" width="60" height="44" rx="3" fill="#FFFFFF" stroke="{SLATE}" stroke-width="1.2"/>')
    out.append(f'<text x="130" y="105" text-anchor="middle" fill="{INK}" font-size="11.8" font-weight="700">Step 1</text>')
    out.append(f'<text x="130" y="121" text-anchor="middle" fill="{MUTED}" font-size="11.0">c₃ (flip)</text>')
    out.append(f'<line x1="164" y1="108" x2="186" y2="108" stroke="{INK}" stroke-width="1.8" marker-end="url(#arr-k)"/>')

    out.append(f'<rect x="190" y="86" width="66" height="44" rx="3" fill="#FFFFFF" stroke="{RED}" stroke-width="1.5"/>')
    out.append(f'<text x="223" y="105" text-anchor="middle" fill="{INK}" font-size="11.8" font-weight="700">Step 2</text>')
    out.append(f'<text x="223" y="121" text-anchor="middle" fill="{RED}" font-size="11.0" font-weight="700">c₇ + x₀!</text>')

    out.append(f'<path d="M 42 77 L 42 51 L 223 51 L 223 82" fill="none" stroke="{RED}" stroke-width="2.4" stroke-dasharray="5 3" marker-end="url(#arr-r)"/>')
    out.append(f'<rect x="86" y="40" width="96" height="20" rx="2" fill="{RED_TINT}"/>')
    out.append(f'<text x="134" y="54.5" text-anchor="middle" fill="{RED}" font-size="11.6" font-weight="700">shortcut leak</text>')

    out.append(f'<line x1="260" y1="108" x2="294" y2="108" stroke="{RED}" stroke-width="1.8" marker-end="url(#arr-r)"/>')
    out.append(mini_grid(298, 80, 56, 5, g_bad, border=RED))
    out.append(f'<text x="326" y="153" text-anchor="middle" fill="{RED}" font-size="12.0" font-weight="700">Unseen ✗</text>')

    out.append(f'<line x1="14" y1="169" x2="362" y2="169" stroke="#E5B8B4" stroke-width="1.0"/>')
    out.append(f'<text x="14" y="189" fill="{BODY}" font-size="11.8">Executor memorizes <tspan fill="{RED}" font-weight="700">x₀→y shortcuts</tspan> instead of reusable skills.</text>')
    out.append(f'<text x="14" y="210" fill="{RED}" font-size="12.2" font-weight="700">COGITAO: 16.6%  ·  C-ARC selector: 83.0% (±38%)</text>')

    # RIGHT PANEL: CUT ONE WIRE
    out.append(f"""
  <rect x="394" y="2" width="385" height="226" rx="4" fill="{BLUE_TINT}" stroke="{BLUE}" stroke-width="1.5"/>
  <rect x="394" y="2" width="385" height="31" rx="4" fill="{BLUE}"/>
  <rect x="394" y="23" width="385" height="10" fill="{BLUE}"/>
  <text x="408" y="22.5" fill="#FFFFFF" font-size="13.0" font-weight="700">FIX: Cut that wire — strict Markov grid-only state</text>
""")
    out.append(mini_grid(406, 80, 54, 5, g0, border=INK))
    out.append(f'<text x="433" y="151" text-anchor="middle" fill="{INK}" font-size="11.8" font-weight="700">x̃₀</text>')

    out.append(f'<line x1="463" y1="107" x2="481" y2="107" stroke="{BLUE}" stroke-width="1.9" marker-end="url(#arr-b)"/>')
    out.append(f'<rect x="484" y="87" width="48" height="40" rx="3" fill="{BLUE}"/>')
    out.append(f'<text x="508" y="105" text-anchor="middle" fill="#FFFFFF" font-family="{FONT_SERIF}" font-style="italic" font-size="13.2" font-weight="700">c₃</text>')
    out.append(f'<text x="508" y="120" text-anchor="middle" fill="#DBEAFE" font-size="10.4">flip</text>')
    out.append(f'<line x1="535" y1="107" x2="553" y2="107" stroke="{BLUE}" stroke-width="1.9" marker-end="url(#arr-b)"/>')

    out.append(mini_grid(556, 80, 54, 5, g1, border=BLUE))
    out.append(f'<text x="583" y="151" text-anchor="middle" fill="{BLUE}" font-size="11.8" font-weight="700">ĝ₁ only</text>')

    out.append(f'<line x1="613" y1="107" x2="631" y2="107" stroke="{BLUE}" stroke-width="1.9" marker-end="url(#arr-b)"/>')
    out.append(f'<rect x="634" y="87" width="48" height="40" rx="3" fill="{TEAL}"/>')
    out.append(f'<text x="658" y="105" text-anchor="middle" fill="#FFFFFF" font-family="{FONT_SERIF}" font-style="italic" font-size="13.2" font-weight="700">c₇</text>')
    out.append(f'<text x="658" y="120" text-anchor="middle" fill="#CCFBF1" font-size="10.4">shift</text>')
    out.append(f'<line x1="685" y1="107" x2="703" y2="107" stroke="{BLUE}" stroke-width="1.9" marker-end="url(#arr-b)"/>')

    out.append(mini_grid(706, 80, 54, 5, g2, border=BLUE))
    out.append(f'<text x="733" y="151" text-anchor="middle" fill="{BLUE}" font-size="11.8" font-weight="700">Exact ✓</text>')

    out.append(f'<path d="M 433 76 L 433 51 L 525 51" fill="none" stroke="{SLATE_LIGHT}" stroke-width="1.8" stroke-dasharray="4 3"/>')
    out.append(f'<path d="M 571 51 L 658 51 L 658 83" fill="none" stroke="{SLATE_LIGHT}" stroke-width="1.8" stroke-dasharray="4 3"/>')
    out.append(f'<circle cx="548" cy="51" r="12.5" fill="#FFFFFF" stroke="{RED}" stroke-width="2.0"/>')
    out.append(f'<line x1="541" y1="44" x2="555" y2="58" stroke="{RED}" stroke-width="2.6"/>')
    out.append(f'<line x1="555" y1="44" x2="541" y2="58" stroke="{RED}" stroke-width="2.6"/>')
    out.append(f'<text x="580" y="47" fill="{RED}" font-size="11.4" font-weight="700">x₀ blocked</text>')

    out.append(f'<line x1="406" y1="169" x2="766" y2="169" stroke="#B7CFE9" stroke-width="1.0"/>')
    out.append(f'<text x="406" y="189" fill="{BODY}" font-size="11.8">Forces each discrete code to be a <tspan fill="{BLUE}" font-weight="700">true Markov operator</tspan>.</text>')
    out.append(f'<text x="406" y="210" fill="{BLUE}" font-size="12.2" font-weight="700">COGITAO: 81.5% (+65)  ·  C-ARC: 98.3% (±0.6% max std)</text>')
    out.append("</svg>")
    return "".join(out)


def svg_fig1_benchmarks() -> str:
    """Act 1 bottom data chart: Compositional-ARC (4-split avg) + COGITAO (size-matched)."""
    parts = [f'<svg viewBox="0 0 780 288" xmlns="http://www.w3.org/2000/svg" font-family="{FONT_SANS}">']

    # --- Panel (a): Compositional-ARC ---
    parts.append(f'<text x="2" y="16" fill="{INK}" font-size="13.2" font-weight="700">(a) Compositional-ARC — unseen 3-rule combos (no TTT)</text>')
    parts.append(f'<text x="2" y="32" fill="{MUTED}" font-size="10.8">4 official splits × 3 seeds (8.5k–10k test/split); 1-rule data unless noted</text>')

    lx0, lx1 = 154, 356
    ly_top = 48
    row_h = 32
    c_rows = [
        ("Frontier LLMs [2]", 2.7, "≤2.7%", RED, False),
        ("MLC (1-rule only)*", 0.68, "0.68%", RED, False),
        ("ARC Prize '24 (8B+TTT)", 78.2, "78.2%", SLATE_LIGHT, False),
        ("MLC (full 1+2-rule) [2]", 86.7, "86.7%", SLATE, False),
        ("Modular (+x₀ leak)", 83.0, "83.0%", BLUE_MID, False),
        ("Ours (grid-only, 8M)", 98.3, "98.3%", BLUE, True),
    ]
    axis_bot = ly_top + len(c_rows) * row_h - 4
    for tick in (0, 50, 100):
        tx = lx0 + (tick / 100.0) * (lx1 - lx0)
        parts.append(f'<line x1="{tx:.1f}" y1="{ly_top - 4}" x2="{tx:.1f}" y2="{axis_bot}" stroke="{GRID}" stroke-width="0.9"/>')
        parts.append(f'<text x="{tx:.1f}" y="{axis_bot + 14}" text-anchor="middle" fill="{MUTED}" font-size="10.6">{tick}%</text>')

    for i, (lbl, val, txt, col, is_ours) in enumerate(c_rows):
        yc = ly_top + i * row_h + 12
        w = max(3.5, (val / 100.0) * (lx1 - lx0))
        if is_ours:
            parts.append(f'<rect x="0" y="{yc - 13:.1f}" width="398" height="26" rx="2" fill="{BLUE_TINT}"/>')
        parts.append(f'<text x="{lx0 - 8}" y="{yc + 4:.1f}" text-anchor="end" fill="{INK if is_ours else BODY}" font-size="11.2" font-weight="{"700" if is_ours else "400"}">{lbl}</text>')
        parts.append(f'<rect x="{lx0}" y="{yc - 8:.1f}" width="{w:.1f}" height="16" rx="1.5" fill="{col}"/>')
        parts.append(f'<text x="{lx0 + w + 6:.1f}" y="{yc + 4:.1f}" fill="{col if col != SLATE_LIGHT else BODY}" font-size="11.4" font-weight="700">{txt}</text>')

    parts.append(f'<line x1="{lx0}" y1="{ly_top - 4}" x2="{lx0}" y2="{axis_bot}" stroke="{INK}" stroke-width="1.3"/>')
    parts.append(f'<text x="2" y="274" fill="{MUTED}" font-size="10.4">*MLC 1-rule: <tspan fill="{INK}" font-weight="700">96.6%</tspan> seen → <tspan fill="{RED}" font-weight="700">0.68%</tspan> unseen. Ours: 96.9–99.5% (hand-cut 98.7%).</text>')

    # Divider
    parts.append(f'<line x1="412" y1="6" x2="412" y2="280" stroke="{RULE}" stroke-width="1.0"/>')

    # --- Panel (b): COGITAO ---
    parts.append(f'<text x="426" y="16" fill="{INK}" font-size="13.2" font-weight="700">(b) COGITAO [3] — raw full grids</text>')
    parts.append(f'<text x="426" y="32" fill="{MUTED}" font-size="10.8">5 runs/setting · same 8M backbone without rollout = 0.0%</text>')

    leg = [
        (426, SLATE, "8.15M E2E"),
        (498, SLATE_LIGHT, "~1M Base"),
        (566, RED, "+x₀ leak"),
        (630, BLUE_MID, "0.96M Ours"),
        (706, BLUE, "8.05M Ours"),
    ]
    for lx, col, name in leg:
        parts.append(f'<rect x="{lx}" y="42" width="9" height="9" fill="{col}"/>')
        parts.append(f'<text x="{lx + 11.5}" y="50.5" fill="{INK if col == BLUE else BODY}" font-size="10.2" font-weight="{"700" if col == BLUE else "400"}">{name}</text>')

    bx0, bx1, by0, by1 = 460, 774, 68, 228
    def by(v: float) -> float:
        return by1 - (v / 100.0) * (by1 - by0)

    for tick in (0, 50, 100):
        yy = by(tick)
        parts.append(f'<line x1="{bx0}" y1="{yy:.1f}" x2="{bx1}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="0.9"/>')
        parts.append(f'<text x="{bx0 - 6}" y="{yy + 4:.1f}" text-anchor="end" fill="{MUTED}" font-size="10.6">{tick}%</text>')

    g1x = 540
    for off, val, col, vt in (
        (-56, 0.0, SLATE, "0.0"),
        (-28, 0.1, SLATE_LIGHT, "0.1"),
        (0, 16.6, RED, "16.6"),
        (28, 56.0, BLUE_MID, "56.0"),
        (56, 81.5, BLUE, "81.5"),
    ):
        h = max(3.0, (val / 100.0) * (by1 - by0))
        parts.append(f'<rect x="{g1x + off - 11:.1f}" y="{by1 - h:.1f}" width="22" height="{h:.1f}" rx="1.2" fill="{col}"/>')
        parts.append(f'<text x="{g1x + off:.1f}" y="{by1 - h - 4.5:.1f}" text-anchor="middle" fill="{col if col != SLATE_LIGHT else BODY}" font-size="10.6" font-weight="700">{vt}</text>')
    parts.append(f'<text x="{g1x}" y="{by1 + 17}" text-anchor="middle" fill="{INK}" font-size="11.6" font-weight="700">Unseen 2-rule</text>')

    parts.append(f'<line x1="622" y1="{by0}" x2="622" y2="{by1}" stroke="{RULE}" stroke-width="1.0" stroke-dasharray="3 3"/>')

    g2x = 700
    for off, val, col, vt in (
        (-42, 0.3, SLATE, "0.3"),
        (-14, 8.3, SLATE_LIGHT, "≤8.3"),
        (14, 71.3, BLUE_MID, "71.3"),
        (42, 70.4, BLUE, "70.4"),
    ):
        h = max(3.0, (val / 100.0) * (by1 - by0))
        parts.append(f'<rect x="{g2x + off - 11:.1f}" y="{by1 - h:.1f}" width="22" height="{h:.1f}" rx="1.2" fill="{col}"/>')
        parts.append(f'<text x="{g2x + off:.1f}" y="{by1 - h - 4.5:.1f}" text-anchor="middle" fill="{col if col != SLATE_LIGHT else BODY}" font-size="10.6" font-weight="700">{vt}</text>')
    parts.append(f'<text x="{g2x}" y="{by1 + 17}" text-anchor="middle" fill="{INK}" font-size="11.6" font-weight="700">Unseen 3-rule</text>')

    parts.append(f'<line x1="{bx0}" y1="{by0}" x2="{bx0}" y2="{by1}" stroke="{INK}" stroke-width="1.3"/>')
    parts.append(f'<line x1="{bx0}" y1="{by1}" x2="{bx1}" y2="{by1}" stroke="{INK}" stroke-width="1.3"/>')
    parts.append(f'<text x="426" y="274" fill="{MUTED}" font-size="10.4">8.15M E2E: <tspan fill="{INK}" font-weight="700">99.9%</tspan> seen → <tspan fill="{RED}" font-weight="700">0.0%</tspan> unseen. No 1-rule cues (Set. 2): 0.0%.</text>')

    parts.append("</svg>")
    return "".join(parts)


def svg_fig2_continual_paradox() -> str:
    """Act 2 main chart: (a) Replay Budget Cliff + (b) 2x2 Non-Additive Interaction (ZERO overlaps!)."""
    parts = [f'<svg viewBox="0 0 780 292" xmlns="http://www.w3.org/2000/svg" font-family="{FONT_SANS}">']

    # --- Panel (a): Replay Budget Cliff ---
    parts.append(f'<text x="2" y="16" fill="{INK}" font-size="13.2" font-weight="700">(a) Replay budget cliff (4 stages, 0 combos, 3 seeds)</text>')
    parts.append(f'<text x="2" y="32" fill="{MUTED}" font-size="10.8">Same learned-selector model (K=16, 8,546 test); stored examples per rule</text>')

    ax0, ax1, ay0, ay1 = 46, 376, 60, 230
    def ay(v: float) -> float:
        return ay1 - (v / 106.0) * (ay1 - ay0)

    for tick in (0, 25, 50, 75, 100):
        yy = ay(tick)
        parts.append(f'<line x1="{ax0}" y1="{yy:.1f}" x2="{ax1}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="0.9"/>')
        parts.append(f'<text x="{ax0 - 6}" y="{yy + 4:.1f}" text-anchor="end" fill="{MUTED}" font-size="10.6">{tick}%</text>')

    xs = [ax0 + 28, ax0 + 122, ax0 + 216, ax0 + 304]
    xlbls = ["2,000", "200", "50", "20"]
    ours_y = [97.7, 96.3, 83.4, 33.8]
    der_y = [94.6, 57.2, 13.7, 6.0]

    poly_pts = " ".join(
        [f"{xs[i]:.1f},{ay(ours_y[i]):.1f}" for i in range(4)]
        + [f"{xs[i]:.1f},{ay(der_y[i]):.1f}" for i in range(3, -1, -1)]
    )
    parts.append(f'<polygon points="{poly_pts}" fill="{RED}" fill-opacity="0.09"/>')

    parts.append(f'<line x1="{xs[1]:.1f}" y1="{ay(96.3)+5:.1f}" x2="{xs[1]:.1f}" y2="{ay(57.2)-5:.1f}" stroke="{RED}" stroke-width="1.3" stroke-dasharray="3 2"/>')
    parts.append(f'<rect x="{xs[1]-26:.1f}" y="{ay(77)-9:.1f}" width="52" height="17" rx="2" fill="#FFFFFF" stroke="{RED}" stroke-width="0.9"/>')
    parts.append(f'<text x="{xs[1]:.1f}" y="{ay(77)+3.5:.1f}" text-anchor="middle" fill="{RED}" font-size="10.6" font-weight="700">+39 pts</text>')

    parts.append(f'<line x1="{xs[2]:.1f}" y1="{ay(83.4)+5:.1f}" x2="{xs[2]:.1f}" y2="{ay(13.7)-5:.1f}" stroke="{RED}" stroke-width="1.5" stroke-dasharray="3 2"/>')
    parts.append(f'<rect x="{xs[2]-28:.1f}" y="{ay(48)-9:.1f}" width="56" height="18" rx="2" fill="{RED}"/>')
    parts.append(f'<text x="{xs[2]:.1f}" y="{ay(48)+4:.1f}" text-anchor="middle" fill="#FFFFFF" font-size="10.8" font-weight="700">+70 pts</text>')

    ours_path = " ".join(f"{'M' if i == 0 else 'L'} {xs[i]:.1f} {ay(ours_y[i]):.1f}" for i in range(4))
    der_path = " ".join(f"{'M' if i == 0 else 'L'} {xs[i]:.1f} {ay(der_y[i]):.1f}" for i in range(4))
    parts.append(f'<path d="{der_path}" fill="none" stroke="{SLATE}" stroke-width="2.4" stroke-dasharray="6 4"/>')
    parts.append(f'<path d="{ours_path}" fill="none" stroke="{BLUE}" stroke-width="3.2"/>')

    for i in range(4):
        parts.append(f'<circle cx="{xs[i]:.1f}" cy="{ay(ours_y[i]):.1f}" r="4.6" fill="{BLUE}" stroke="#FFFFFF" stroke-width="1.4"/>')
        parts.append(f'<text x="{xs[i]:.1f}" y="{ay(ours_y[i]) - 9:.1f}" text-anchor="middle" fill="{BLUE}" font-size="11.2" font-weight="700">{ours_y[i]:.1f}</text>')

        parts.append(f'<circle cx="{xs[i]:.1f}" cy="{ay(der_y[i]):.1f}" r="4.2" fill="{SLATE}" stroke="#FFFFFF" stroke-width="1.3"/>')
        dy_off = -9 if i == 3 else 15
        parts.append(f'<text x="{xs[i]:.1f}" y="{ay(der_y[i]) + dy_off:.1f}" text-anchor="middle" fill="{SLATE}" font-size="10.8" font-weight="700">{der_y[i]:.1f}</text>')

        parts.append(f'<text x="{xs[i]:.1f}" y="{ay1 + 16}" text-anchor="middle" fill="{INK}" font-size="11.4" font-weight="700">{xlbls[i]}</text>')

    parts.append(f'<text x="{(ax0+ax1)/2:.1f}" y="{ay1 + 32}" text-anchor="middle" fill="{MUTED}" font-size="10.6">Replay memory per transform (shrinking →)</text>')

    parts.append(f'<line x1="56" y1="46" x2="78" y2="46" stroke="{BLUE}" stroke-width="3.0"/><text x="83" y="50" fill="{INK}" font-size="10.8" font-weight="700">Ours (Hard-EM + Mask Keep)</text>')
    parts.append(f'<line x1="242" y1="46" x2="264" y2="46" stroke="{SLATE}" stroke-width="2.2" stroke-dasharray="5 3"/><text x="269" y="50" fill="{SLATE}" font-size="10.8" font-weight="700">DER++</text>')

    parts.append(f'<rect x="2" y="269" width="386" height="21" rx="2" fill="{BLUE_TINT}"/>')
    parts.append(f'<text x="8" y="283" fill="{INK}" font-size="10.5"><tspan fill="{BLUE}" font-weight="700">Twist:</tspan> Under oracle masks, DER++ executor is still <tspan fill="{BLUE}" font-weight="700">98–100%</tspan>! (EWC: 0.3%)</text>')

    parts.append(f'<line x1="{ax0}" y1="{ay0}" x2="{ax0}" y2="{ay1}" stroke="{INK}" stroke-width="1.3"/>')
    parts.append(f'<line x1="{ax0}" y1="{ay1}" x2="{ax1}" y2="{ay1}" stroke="{INK}" stroke-width="1.3"/>')

    # Divider
    parts.append(f'<line x1="398" y1="6" x2="398" y2="288" stroke="{RULE}" stroke-width="1.0"/>')

    # --- Panel (b): 2x2 Non-Additive Interaction ---
    parts.append(f'<text x="412" y="16" fill="{INK}" font-size="13.2" font-weight="700">(b) 2×2 interaction: why DER++ + Mask Keep FAILS</text>')
    parts.append(f'<text x="412" y="32" fill="{MUTED}" font-size="10.8">Stage-4 test (3-seed avg); factors are synergistic, NOT additive</text>')

    bx0, bx1, by0, by1 = 448, 774, 62, 230
    def by(v: float) -> float:
        return by1 - (v / 110.0) * (by1 - by0)

    b_leg = [
        (412, SLATE_LIGHT, "E-step only"),
        (488, BLUE, "Ours (+Mask)"),
        (578, SLATE, "DER++ only"),
        (660, RED, "DER++ (+Mask)"),
    ]
    for lx, col, name in b_leg:
        parts.append(f'<rect x="{lx}" y="42" width="9" height="9" fill="{col}"/>')
        parts.append(f'<text x="{lx + 11.5}" y="50.5" fill="{INK if col in (BLUE, RED) else BODY}" font-size="10.4" font-weight="{"700" if col in (BLUE, RED) else "400"}">{name}</text>')

    for tick in (0, 25, 50, 75, 100):
        yy = by(tick)
        parts.append(f'<line x1="{bx0}" y1="{yy:.1f}" x2="{bx1}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="0.9"/>')
        parts.append(f'<text x="{bx0 - 6}" y="{yy + 4:.1f}" text-anchor="end" fill="{MUTED}" font-size="10.6">{tick}%</text>')

    m50_x = 532
    for off, val, col, vt in (
        (-51, 10.8, SLATE_LIGHT, "10.8"),
        (-17, 83.4, BLUE, "83.4"),
        (17, 13.7, SLATE, "13.7"),
        (51, 60.0, RED, "60.0"),
    ):
        h = max(3.5, (val / 110.0) * (by1 - by0))
        parts.append(f'<rect x="{m50_x + off - 14:.1f}" y="{by1 - h:.1f}" width="28" height="{h:.1f}" rx="1.5" fill="{col}"/>')
        parts.append(f'<text x="{m50_x + off:.1f}" y="{by1 - h - 5:.1f}" text-anchor="middle" fill="{col if col != SLATE_LIGHT else BODY}" font-size="10.8" font-weight="700">{vt}</text>')
    parts.append(f'<text x="{m50_x}" y="{by1 + 17}" text-anchor="middle" fill="{INK}" font-size="11.6" font-weight="700">Memory = 50 / rule</text>')
    parts.append(f'<text x="{m50_x}" y="{by1 + 31}" text-anchor="middle" fill="{BLUE}" font-size="10.4" font-weight="700">Hard-EM +73 pts · DER++ +46</text>')

    parts.append(f'<line x1="612" y1="{by0}" x2="612" y2="{by1}" stroke="{RULE}" stroke-width="1.0" stroke-dasharray="3 3"/>')

    m200_x = 694
    for off, val, col, vt in (
        (-51, 57.6, SLATE_LIGHT, "57.6"),
        (-17, 96.3, BLUE, "96.3"),
        (17, 57.2, SLATE, "57.2"),
        (51, 45.8, RED, "45.8"),
    ):
        h = max(3.5, (val / 110.0) * (by1 - by0))
        parts.append(f'<rect x="{m200_x + off - 14:.1f}" y="{by1 - h:.1f}" width="28" height="{h:.1f}" rx="1.5" fill="{col}"/>')
        parts.append(f'<text x="{m200_x + off:.1f}" y="{by1 - h - 5:.1f}" text-anchor="middle" fill="{col if col != SLATE_LIGHT else BODY}" font-size="10.8" font-weight="700">{vt}</text>')

    # Place -11 pts! badge high above the 45.8 bar with crisp pointer line so 57.2 is 100% clear!
    drop_x = m200_x + 51
    badge_y = by(88)
    parts.append(f'<line x1="{drop_x:.1f}" y1="{badge_y + 20:.1f}" x2="{drop_x:.1f}" y2="{by(45.8) - 18:.1f}" stroke="{RED}" stroke-width="1.5" stroke-dasharray="2.5 2"/>')
    parts.append(f'<rect x="{drop_x - 32:.1f}" y="{badge_y:.1f}" width="62" height="20" rx="2.5" fill="{RED}"/>')
    parts.append(f'<text x="{drop_x - 1:.1f}" y="{badge_y + 13.5:.1f}" text-anchor="middle" fill="#FFFFFF" font-size="10.4" font-weight="700">−11 pts ↓</text>')

    parts.append(f'<text x="{m200_x}" y="{by1 + 17}" text-anchor="middle" fill="{INK}" font-size="11.6" font-weight="700">Memory = 200 / rule</text>')
    parts.append(f'<text x="{m200_x}" y="{by1 + 31}" text-anchor="middle" fill="{RED}" font-size="10.4" font-weight="700">DER++ locks slots (mirror 0%)</text>')

    parts.append(f'<rect x="412" y="269" width="366" height="21" rx="2" fill="{RED_TINT}"/>')
    parts.append(f'<text x="418" y="283" fill="{INK}" font-size="10.5"><tspan fill="{RED}" font-weight="700">Why:</tspan> Logit pinning blocks new skills; <tspan fill="{BLUE}" font-weight="700">Hard-EM reallocates</tspan> freely.</text>')

    parts.append(f'<line x1="{bx0}" y1="{by0}" x2="{bx0}" y2="{by1}" stroke="{INK}" stroke-width="1.3"/>')
    parts.append(f'<line x1="{bx0}" y1="{by1}" x2="{bx1}" y2="{by1}" stroke="{INK}" stroke-width="1.3"/>')
    parts.append("</svg>")
    return "".join(parts)


def svg_fig3_steganography() -> str:
    """Act 2 bottom visual: SHORTCUT #2 — Soft-Mask Steganography -> Straight-Through Binary."""
    soft_cells = [(1, 1, "#E7C5C2"), (1, 2, "#F2DEDC"), (2, 2, "#E7C5C2")]
    hard_cells = [(1, 1, BLUE), (1, 2, BLUE), (1, 3, BLUE), (2, 3, BLUE)]

    out = [f'<svg viewBox="0 0 780 158" xmlns="http://www.w3.org/2000/svg" font-family="{FONT_SANS}">']
    out.append(f'<rect x="1" y="2" width="778" height="154" rx="4" fill="{PAPER_TINT}" stroke="{RULE}" stroke-width="1.2"/>')
    out.append(f'<rect x="1" y="2" width="4.5" height="154" fill="{RED}"/>')

    out.append(f'<text x="16" y="23" fill="{RED}" font-size="12.4" font-weight="700">SHORTCUT #2: Soft-Mask Steganography (Reversed Order: Color 1st)</text>')
    out.append(mini_grid(16, 36, 66, 5, soft_cells, border=RED))
    out.append(f'<text x="49" y="118" text-anchor="middle" fill="{RED}" font-size="10.8" font-weight="700">0.5% active!</text>')
    out.append(f'<text x="49" y="133" text-anchor="middle" fill="{MUTED}" font-size="9.8">(w ≈ 0.005)</text>')

    out.append(f'<text x="94" y="50" fill="{INK}" font-size="11.6" font-weight="700">Soft sigmoid mask cheats:</text>')
    out.append(f'<text x="94" y="68" fill="{BODY}" font-size="11.0">Smuggles color via ~0.005 weights →</text>')
    out.append(f'<text x="94" y="86" fill="{BODY}" font-size="11.2"><tspan fill="{INK}" font-weight="700">100% train</tspan> yet <tspan fill="{RED}" font-weight="700">0.0% test</tspan> when binarized!</text>')
    out.append(f'<text x="94" y="114" fill="{BLUE}" font-size="11.6" font-weight="700">Fix: Straight-Through Binary Mask</text>')
    out.append(
        f'<text x="94" y="135" fill="{INK}" font-family="{FONT_SERIF}" font-size="12.0">'
        f'<tspan font-style="italic">m</tspan><tspan dy="2.5" font-size="8.8">ST</tspan><tspan dy="-2.5"> = </tspan>'
        f'<tspan font-weight="700">1</tspan>[<tspan font-style="italic">σ</tspan>(<tspan font-style="italic">s</tspan>) &gt; 0.5] + '
        f'<tspan font-style="italic">σ</tspan>(<tspan font-style="italic">s</tspan>) − sg(<tspan font-style="italic">σ</tspan>(<tspan font-style="italic">s</tspan>))'
        f'</text>'
    )

    out.append(f'<line x1="322" y1="70" x2="344" y2="70" stroke="{BLUE}" stroke-width="2.4"/>')
    out.append(f'<polygon points="344,64 356,70 344,76" fill="{BLUE}"/>')
    out.append(mini_grid(364, 36, 66, 5, hard_cells, border=BLUE))
    out.append(f'<text x="397" y="118" text-anchor="middle" fill="{BLUE}" font-size="10.8" font-weight="700">Crisp 0 / 1</text>')
    out.append(f'<text x="397" y="133" text-anchor="middle" fill="{MUTED}" font-size="9.8">zero leak</text>')

    out.append(f'<line x1="442" y1="14" x2="442" y2="144" stroke="{RULE}" stroke-width="1.0"/>')

    out.append(f'<text x="456" y="23" fill="{INK}" font-size="12.4" font-weight="700">Straight-Through Binary Results (3 seeds)</text>')
    res_rows = [
        ("Reversed order (Color 1st)", 92.9, "0% → 92.9%", BLUE, True),
        ("Normal 4-stage order", 98.1, "98.1% (±0.3)", BLUE, False),
        ("Color-in-test split", 98.6, "98.6% (soft 98.9)", BLUE, False),
        ("20-rule 4-stage (89.6 joint)", 95.9, "95.9% gated", TEAL, True),
    ]
    rx0, rx1 = 602, 682
    for idx, (lbl, val, txt, col, bold) in enumerate(res_rows):
        yy = 50 + idx * 27.5
        w = (val / 100.0) * (rx1 - rx0)
        out.append(f'<text x="{rx0 - 7}" y="{yy + 4}" text-anchor="end" fill="{INK if bold else BODY}" font-size="10.6" font-weight="{"700" if bold else "400"}">{lbl}</text>')
        out.append(f'<rect x="{rx0}" y="{yy - 6.5}" width="{rx1 - rx0}" height="13" rx="1.5" fill="#E2E8F0"/>')
        out.append(f'<rect x="{rx0}" y="{yy - 6.5}" width="{w:.1f}" height="13" rx="1.5" fill="{col}"/>')
        out.append(f'<text x="{rx1 + 6}" y="{yy + 4}" fill="{col}" font-size="10.6" font-weight="700">{txt}</text>')

    out.append("</svg>")
    return "".join(out)


def svg_fig4_thinking_loop() -> str:
    """Act 3 top micro-schematic: System-2 execution-guided planning over frozen stacked simulator."""
    g0 = [(0, 1, BLUE), (0, 2, BLUE), (1, 2, BLUE)]
    g1 = [(1, 1, BLUE), (1, 2, BLUE), (0, 2, BLUE)]
    g2 = [(2, 1, BLUE), (2, 2, BLUE), (1, 2, BLUE)]

    out = [f"""<svg viewBox="0 0 780 98" xmlns="http://www.w3.org/2000/svg" font-family="{FONT_SANS}">
  <defs>
    <marker id="arr-b3" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.8" markerHeight="5.8" orient="auto-start-reverse">
      <path d="M0 1 L9 5 L0 9 z" fill="{BLUE}"/>
    </marker>
    <marker id="arr-t3" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.8" markerHeight="5.8" orient="auto-start-reverse">
      <path d="M0 1 L9 5 L0 9 z" fill="{TEAL}"/>
    </marker>
  </defs>
  <rect x="1" y="2" width="778" height="94" rx="4" fill="{BLUE_TINT}" stroke="#B7CFE9" stroke-width="1.15"/>
  <text x="14" y="21" fill="{BLUE}" font-size="11.6" font-weight="700">SYSTEM-2 IMAGINATION OVER STACKED SKILLS (weights frozen · trained purely on self-generated dreams)</text>
"""]
    out.append(mini_grid(16, 31, 46, 4, g0, border=INK))
    out.append(f'<text x="39" y="89" text-anchor="middle" fill="{INK}" font-size="10.2" font-weight="700">Start x̃₀</text>')

    out.append(f'<line x1="65" y1="54" x2="82" y2="54" stroke="{BLUE}" stroke-width="1.8" marker-end="url(#arr-b3)"/>')
    out.append(f'<rect x="85" y="33" width="114" height="42" rx="3" fill="{BLUE}"/>')
    out.append(f'<text x="142" y="51" text-anchor="middle" fill="#FFFFFF" font-size="10.8" font-weight="700">Thinking Prog.</text>')
    out.append(f'<text x="142" y="66" text-anchor="middle" fill="#DBEAFE" font-size="9.6">reads (ĝ₀, target) → cₐ</text>')

    out.append(f'<line x1="202" y1="54" x2="219" y2="54" stroke="{BLUE}" stroke-width="1.8" marker-end="url(#arr-b3)"/>')
    out.append(f'<rect x="222" y="35" width="84" height="38" rx="3" fill="#FFFFFF" stroke="{BLUE}" stroke-width="1.3"/>')
    out.append(f'<text x="264" y="52" text-anchor="middle" fill="{BLUE}" font-size="10.4" font-weight="700">Frozen</text>')
    out.append(f'<text x="264" y="65" text-anchor="middle" fill="{MUTED}" font-size="9.6">20-skill sim</text>')

    out.append(f'<line x1="309" y1="54" x2="326" y2="54" stroke="{BLUE}" stroke-width="1.8" marker-end="url(#arr-b3)"/>')
    out.append(mini_grid(329, 31, 46, 4, g1, border=BLUE))
    out.append(f'<text x="352" y="89" text-anchor="middle" fill="{BLUE}" font-size="10.2" font-weight="700">See ĝ₁!</text>')

    out.append(f'<line x1="378" y1="54" x2="404" y2="54" stroke="{BLUE}" stroke-width="1.8" marker-end="url(#arr-b3)"/>')
    out.append(f'<rect x="407" y="35" width="102" height="38" rx="3" fill="#FFFFFF" stroke="{BLUE}" stroke-width="1.3" stroke-dasharray="4 2"/>')
    out.append(f'<text x="458" y="51" text-anchor="middle" fill="{INK}" font-size="10.6" font-weight="700">Repeat up to</text>')
    out.append(f'<text x="458" y="65" text-anchor="middle" fill="{BLUE}" font-size="10.4" font-weight="700">L = 8 steps</text>')

    out.append(f'<line x1="512" y1="54" x2="532" y2="54" stroke="{TEAL}" stroke-width="1.8" marker-end="url(#arr-t3)"/>')
    out.append(mini_grid(535, 31, 46, 4, g2, border=TEAL))
    out.append(f'<text x="558" y="89" text-anchor="middle" fill="{TEAL}" font-size="10.2" font-weight="700">Verify ĝ<tspan dy="2" font-size="7.5">L</tspan></text>')

    out.append(f'<line x1="596" y1="27" x2="596" y2="85" stroke="#B7CFE9" stroke-width="1.0"/>')
    out.append(f'<text x="608" y="46" fill="{INK}" font-size="10.8" font-weight="700">Why it beats blind search:</text>')
    out.append(f'<text x="608" y="62" fill="{BODY}" font-size="10.2">Inspects every intermediate grid</text>')
    out.append(f'<text x="608" y="78" fill="{BLUE}" font-size="10.2" font-weight="700">→ 68.5% at L=8 (Beam: 34.5%)</text>')

    out.append("</svg>")
    return "".join(out)


def svg_fig4_deep_planning() -> str:
    """Act 3 data chart: (a) Solve rate vs. Depth L=2..8 & (b) Compute Scaling 1k->16k (ZERO overlaps!)."""
    parts = [f'<svg viewBox="0 0 780 292" xmlns="http://www.w3.org/2000/svg" font-family="{FONT_SANS}">']

    # --- Panel (a): Solve Rate vs Depth ---
    parts.append(f'<text x="2" y="16" fill="{INK}" font-size="13.2" font-weight="700">(a) Deep composition vs. length (20-rule sim, 16k calls)</text>')
    parts.append(f'<text x="2" y="32" fill="{MUTED}" font-size="10.8">Mean of seeds 0 &amp; 2 (all 20 rules active); study-verified solve rate</text>')

    ax0, ax1, ay0, ay1 = 44, 412, 62, 230
    def ay(v: float) -> float:
        return ay1 - (v / 115.0) * (ay1 - ay0)

    for tick in (0, 25, 50, 75, 100):
        yy = ay(tick)
        parts.append(f'<line x1="{ax0}" y1="{yy:.1f}" x2="{ax1}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="0.9"/>')
        parts.append(f'<text x="{ax0 - 6}" y="{yy + 4:.1f}" text-anchor="end" fill="{MUTED}" font-size="10.6">{tick}%</text>')

    xs = [ax0 + 28, ax0 + 132, ax0 + 236, ax0 + 340]
    depths = ["L = 2", "L = 4", "L = 6", "L = 8"]

    ceil_y = [100.0, 100.0, 99.5, 94.5]
    stack_y = [100.0, 98.5, 99.0, 68.5]
    joint_y = [100.0, 97.5, 92.5, 58.0]
    beam_y = [100.0, 81.0, 49.5, 34.5]

    def draw_curve(vals: list[float], col: str, width: float, dash: str = "") -> None:
        d = " ".join(f"{'M' if i == 0 else 'L'} {xs[i]:.1f} {ay(vals[i]):.1f}" for i in range(4))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{width}"{da}/>')

    draw_curve(ceil_y, SLATE_LIGHT, 1.8, "3 3")
    draw_curve(beam_y, SLATE, 2.2, "6 4")
    draw_curve(joint_y, BLUE_MID, 2.4, "")
    draw_curve(stack_y, BLUE, 3.3, "")

    for i in range(4):
        parts.append(f'<circle cx="{xs[i]:.1f}" cy="{ay(beam_y[i]):.1f}" r="3.8" fill="{SLATE}" stroke="#FFFFFF" stroke-width="1.1"/>')
        parts.append(f'<circle cx="{xs[i]:.1f}" cy="{ay(joint_y[i]):.1f}" r="4.0" fill="{BLUE_MID}" stroke="#FFFFFF" stroke-width="1.2"/>')
        parts.append(f'<circle cx="{xs[i]:.1f}" cy="{ay(stack_y[i]):.1f}" r="4.8" fill="{BLUE}" stroke="#FFFFFF" stroke-width="1.4"/>')
        parts.append(f'<text x="{xs[i]:.1f}" y="{ay1 + 16}" text-anchor="middle" fill="{INK}" font-size="11.4" font-weight="700">{depths[i]}</text>')

    # ZERO-OVERLAP LABELS: 99% placed cleanly left-aligned above L=6 dot, Ceiling placed strictly over L=8!
    parts.append(f'<text x="{xs[2] - 6:.1f}" y="{ay(99.0) - 9:.1f}" text-anchor="end" fill="{BLUE}" font-size="11.0" font-weight="700">99%</text>')
    parts.append(f'<text x="{xs[3] + 10:.1f}" y="{ay(94.5) - 9:.1f}" text-anchor="end" fill="{SLATE}" font-size="10.2" font-weight="700">Ceiling 95%</text>')
    parts.append(f'<text x="{xs[2]:.1f}" y="{ay(92.5) + 16:.1f}" text-anchor="middle" fill="{BLUE_MID}" font-size="10.6" font-weight="700">92.5%</text>')
    parts.append(f'<text x="{xs[2]:.1f}" y="{ay(49.5) + 15:.1f}" text-anchor="middle" fill="{SLATE}" font-size="10.6" font-weight="700">50%</text>')

    parts.append(f'<rect x="{xs[3] - 66:.1f}" y="{ay(68.5) - 25:.1f}" width="88" height="19" rx="2.5" fill="{BLUE}"/>')
    parts.append(f'<text x="{xs[3] - 22:.1f}" y="{ay(68.5) - 12:.1f}" text-anchor="middle" fill="#FFFFFF" font-size="10.4" font-weight="700">68.5% (+10.5!)</text>')
    parts.append(f'<text x="{xs[3] + 4:.1f}" y="{ay(58.0) + 14:.1f}" text-anchor="end" fill="{BLUE_MID}" font-size="10.6" font-weight="700">Joint 58.0%</text>')
    parts.append(f'<text x="{xs[3] + 4:.1f}" y="{ay(34.5) + 14:.1f}" text-anchor="end" fill="{SLATE}" font-size="10.6" font-weight="700">Beam 34.5%</text>')

    parts.append(f'<line x1="48" y1="47" x2="68" y2="47" stroke="{BLUE}" stroke-width="3.2"/><text x="72" y="51" fill="{INK}" font-size="10.4" font-weight="700">Stacked + Thinking</text>')
    parts.append(f'<line x1="180" y1="47" x2="200" y2="47" stroke="{BLUE_MID}" stroke-width="2.4"/><text x="204" y="51" fill="{BODY}" font-size="10.4">Joint + Thinking</text>')
    parts.append(f'<line x1="296" y1="47" x2="316" y2="47" stroke="{SLATE}" stroke-width="2.2" stroke-dasharray="5 3"/><text x="320" y="51" fill="{SLATE}" font-size="10.4">Pixel Beam-8</text>')

    parts.append(f'<line x1="{ax0}" y1="{ay0}" x2="{ax0}" y2="{ay1}" stroke="{INK}" stroke-width="1.3"/>')
    parts.append(f'<line x1="{ax0}" y1="{ay1}" x2="{ax1}" y2="{ay1}" stroke="{INK}" stroke-width="1.3"/>')
    parts.append(f'<text x="2" y="266" fill="{MUTED}" font-size="10.3">L=8 query exact: <tspan fill="{BLUE}" font-weight="700">55.0–57.5%</tspan> (stacked) vs. 46.0–55.5% (joint).</text>')
    parts.append(f'<text x="2" y="282" fill="{MUTED}" font-size="10.3">True-prog ceiling through L=8: <tspan fill="{INK}" font-weight="700">87–100%</tspan> (bottleneck is search).</text>')

    # Divider
    parts.append(f'<line x1="428" y1="6" x2="428" y2="286" stroke="{RULE}" stroke-width="1.0"/>')

    # --- Panel (b): Test-Time Compute Scaling at Depth L=8 ---
    parts.append(f'<text x="442" y="16" fill="{INK}" font-size="13.2" font-weight="700">(b) Depth-8 scaling with search budget</text>')
    parts.append(f'<text x="442" y="32" fill="{MUTED}" font-size="10.8">Beam stalls flat; Thinking Programmer scales cleanly</text>')

    bx0, bx1, by0, by1 = 476, 772, 62, 230
    def by(v: float) -> float:
        return by1 - (v / 82.0) * (by1 - by0)

    for tick in (0, 20, 40, 60, 80):
        yy = by(tick)
        parts.append(f'<line x1="{bx0}" y1="{yy:.1f}" x2="{bx1}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="0.9"/>')
        parts.append(f'<text x="{bx0 - 6}" y="{yy + 4:.1f}" text-anchor="end" fill="{MUTED}" font-size="10.6">{tick}%</text>')

    bxs = [bx0 + 36, bx0 + 148, bx0 + 260]
    blbls = ["1,024", "4,096", "16,384"]
    b_stack = [40.0, 54.0, 68.5]
    b_joint = [34.5, 49.0, 58.0]
    b_beam = [0.0, 34.5, 34.5]

    for vals, col, w, dash in (
        (b_beam, SLATE, 2.2, "6 4"),
        (b_joint, BLUE_MID, 2.4, ""),
        (b_stack, BLUE, 3.2, ""),
    ):
        d = " ".join(f"{'M' if i == 0 else 'L'} {bxs[i]:.1f} {by(vals[i]):.1f}" for i in range(3))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{w}"{da}/>')

    for i in range(3):
        parts.append(f'<circle cx="{bxs[i]:.1f}" cy="{by(b_stack[i]):.1f}" r="4.6" fill="{BLUE}" stroke="#FFFFFF" stroke-width="1.3"/>')
        parts.append(f'<text x="{bxs[i]:.1f}" y="{by(b_stack[i]) - 9:.1f}" text-anchor="middle" fill="{BLUE}" font-size="11.0" font-weight="700">{b_stack[i]:.1f}%</text>')

        parts.append(f'<circle cx="{bxs[i]:.1f}" cy="{by(b_joint[i]):.1f}" r="3.8" fill="{BLUE_MID}" stroke="#FFFFFF" stroke-width="1.1"/>')
        parts.append(f'<text x="{bxs[i]:.1f}" y="{by(b_joint[i]) + 15:.1f}" text-anchor="middle" fill="{BLUE_MID}" font-size="10.4" font-weight="700">{b_joint[i]:.1f}%</text>')

        parts.append(f'<circle cx="{bxs[i]:.1f}" cy="{by(b_beam[i]):.1f}" r="3.6" fill="{SLATE}" stroke="#FFFFFF" stroke-width="1.1"/>')
        if i == 0:
            # Clean white pill clearly below/right of the rising dashed line!
            parts.append(f'<rect x="{bxs[i] + 18:.1f}" y="{by(0) - 15:.1f}" width="54" height="13" rx="1.5" fill="#FFFFFF"/>')
            parts.append(f'<text x="{bxs[i] + 20:.1f}" y="{by(0) - 5:.1f}" fill="{SLATE}" font-size="10.2" font-weight="700">Beam: 0%</text>')
        elif i == 2:
            parts.append(f'<text x="{bxs[i]:.1f}" y="{by(34.5) - 8:.1f}" text-anchor="middle" fill="{SLATE}" font-size="10.2" font-weight="700">flat 34.5%</text>')

        parts.append(f'<text x="{bxs[i]:.1f}" y="{by1 + 16}" text-anchor="middle" fill="{INK}" font-size="11.2" font-weight="700">{blbls[i]}</text>')

    parts.append(f'<text x="{(bx0 + bx1)/2:.1f}" y="{by1 + 33}" text-anchor="middle" fill="{MUTED}" font-size="10.4">Executor expansion calls (test-time compute →)</text>')
    parts.append(f'<line x1="{bx0}" y1="{by0}" x2="{bx0}" y2="{by1}" stroke="{INK}" stroke-width="1.3"/>')
    parts.append(f'<line x1="{bx0}" y1="{by1}" x2="{bx1}" y2="{by1}" stroke="{INK}" stroke-width="1.3"/>')
    parts.append(f'<text x="442" y="282" fill="{MUTED}" font-size="10.3">At L=6, Stacked climbs <tspan fill="{BLUE}" font-weight="700">81% → 92% → 99%</tspan> (Beam flat at 50%).</text>')

    parts.append("</svg>")
    return "".join(parts)


def svg_fig5_arc_audit_and_deadends() -> str:
    """Act 4 top: (a) 400 ARC-AGI-1 Eval Structural Audit + (b) Ruled-Out Dead Ends."""
    out = [f'<svg viewBox="0 0 780 184" xmlns="http://www.w3.org/2000/svg" font-family="{FONT_SANS}">']

    out.append(f'<text x="2" y="16" fill="{INK}" font-size="13.2" font-weight="700">(a) Audit of all 400 ARC-AGI-1 Evaluation tasks: 85% match Select (Where) + Transform (What)</text>')

    bx0, bw, by, bh = 2, 774, 34, 35
    w_part = bw * 0.615
    w_crop = bw * 0.235
    w_rest = bw - w_part - w_crop

    out.append(f'<rect x="{bx0:.1f}" y="{by}" width="{w_part:.1f}" height="{bh}" rx="2" fill="{TEAL}"/>')
    out.append(f'<text x="{bx0 + w_part/2:.1f}" y="{by + 22}" text-anchor="middle" fill="#FFFFFF" font-size="12.4" font-weight="700">61.5% Same-size partial edit (246 / 400 tasks, &lt;50% cells changed)</text>')

    out.append(f'<rect x="{bx0 + w_part + 2:.1f}" y="{by}" width="{w_crop - 2:.1f}" height="{bh}" rx="2" fill="{TEAL_MID}"/>')
    out.append(f'<text x="{bx0 + w_part + w_crop/2:.1f}" y="{by + 22}" text-anchor="middle" fill="#FFFFFF" font-size="11.8" font-weight="700">23.5% Crops (94)</text>')

    out.append(f'<rect x="{bx0 + w_part + w_crop + 2:.1f}" y="{by}" width="{w_rest - 2:.1f}" height="{bh}" rx="2" fill="#CBD5E1"/>')
    out.append(f'<text x="{bx0 + w_part + w_crop + w_rest/2:.1f}" y="{by + 22}" text-anchor="middle" fill="{INK}" font-size="11.0" font-weight="700">15% Other</text>')

    b_end = bx0 + w_part + w_crop
    out.append(f'<path d="M {bx0+2:.1f} 74 L {bx0+2:.1f} 82 L {b_end-2:.1f} 82 L {b_end-2:.1f} 74" fill="none" stroke="{TEAL}" stroke-width="1.6"/>')
    out.append(f'<rect x="{(bx0 + b_end)/2 - 154:.1f}" y="73" width="308" height="17" fill="#FFFFFF"/>')
    out.append(f'<text x="{(bx0 + b_end)/2:.1f}" y="85.5" text-anchor="middle" fill="{TEAL}" font-size="11.8" font-weight="700">85.0% (340 / 400): Where + What structure!</text>')

    out.append(f'<rect x="2" y="103" width="380" height="78" rx="3" fill="{PAPER_TINT}" stroke="{RULE}" stroke-width="1.1"/>')
    out.append(f'<rect x="2" y="103" width="4.5" height="78" fill="{RED}"/>')
    out.append(f'<text x="16" y="122" fill="{INK}" font-size="11.8" font-weight="700">Dead End A — Monolithic neural codes (ARC-16, 210 eval)</text>')
    out.append(f'<text x="16" y="141" fill="{BODY}" font-size="11.0">With 100-step TTT: 34.3% · <tspan fill="{RED}" font-weight="700">Frozen partial edits: 3.7%</tspan> (108 tasks)</text>')
    out.append(f'<text x="16" y="159" fill="{MUTED}" font-size="10.6">Code sharing across tasks = <tspan fill="{RED}" font-weight="700">0.7%</tspan> (each code memorizes a task ID).</text>')
    out.append(f'<text x="16" y="174" fill="{MUTED}" font-size="10.0">Pure object-only edits (26 tasks): 7.7% frozen (vs. 50.0% w/ 100-step TTT).</text>')

    out.append(f'<rect x="396" y="103" width="382" height="78" rx="3" fill="{PAPER_TINT}" stroke="{RULE}" stroke-width="1.1"/>')
    out.append(f'<rect x="396" y="103" width="4.5" height="78" fill="{SLATE}"/>')
    out.append(f'<text x="410" y="122" fill="{INK}" font-size="11.8" font-weight="700">Dead End B — Explicit typed-state DSL + 4B–32B LLMs</text>')
    out.append(f'<text x="410" y="141" fill="{BODY}" font-size="11.0">Typed memory lifts neural execution 9.8% → <tspan fill="{INK}" font-weight="700">25.0%</tspan> (100/400 train),</text>')
    out.append(f'<text x="410" y="159" fill="{BODY}" font-size="11.0">yet frozen eval stalls at <tspan fill="{RED}" font-weight="700">4.8–5.2%</tspan> (10–11/210, all ≤5 steps)</text>')
    out.append(f'<text x="410" y="174" fill="{MUTED}" font-size="10.0">even with Qwen-4B/9B/32B hints &amp; 740× wider beam (closed DSL wall).</text>')

    out.append("</svg>")
    return "".join(out)


def svg_fig6_where_what_wall() -> str:
    """Act 4 surgical Where/What diagnostic chart + visual Topmost-vs-Leftmost concrete illustration."""
    out = [f'<svg viewBox="0 0 780 288" xmlns="http://www.w3.org/2000/svg" font-family="{FONT_SANS}">']

    out.append(f'<text x="2" y="16" fill="{INK}" font-size="13.2" font-weight="700">(b) Surgical Where / What decomposition (6 selection × 6 change rules, 8 unseen pairs)</text>')
    out.append(f'<text x="2" y="32" fill="{MUTED}" font-size="10.8">Modular execution works; object-property selection works; ONLY relational position hits a wall</text>')

    bx0, bx1 = 236, 558
    y_start = 46
    rh = 33

    rows = [
        ("1. What (Hard-EM K=32, oracle mask)", 91.9, "91.9%", BLUE, "Modular execution composes!", False),
        ("2. Where: Color & Size (unsupervised)", 95.0, "100% / 80–100%", TEAL, "Object properties solved", False),
        ("3a. Where: Position (raw Δ pixels)", 7.0, "93% / 87% flipped!", RED, "SHORTCUT #3: transform footprint!", True),
        ("3b. Where: Position (object-only)", 49.5, "43–56% (E2E 46.4%)", RED, "Cheat killed → signal wall", True),
        ("4. Same reader WITH rule labels", 91.5, "85% / 98%", BLUE_MID, "Capacity exists — signal missing!", False),
    ]

    axis_bot = y_start + len(rows) * rh - 5
    for tick in (0, 50, 100):
        tx = bx0 + (tick / 100.0) * (bx1 - bx0)
        out.append(f'<line x1="{tx:.1f}" y1="{y_start - 4}" x2="{tx:.1f}" y2="{axis_bot}" stroke="{GRID}" stroke-width="0.9"/>')
        out.append(f'<text x="{tx:.1f}" y="{axis_bot + 12}" text-anchor="middle" fill="{MUTED}" font-size="10.2">{tick}%</text>')

    for i, (lbl, val, val_txt, col, note, is_alert) in enumerate(rows):
        yc = y_start + i * rh + 12
        if is_alert:
            out.append(f'<rect x="0" y="{yc - 14:.1f}" width="778" height="28" rx="2" fill="{RED_TINT}"/>')
        elif i == 4:
            out.append(f'<rect x="0" y="{yc - 14:.1f}" width="778" height="28" rx="2" fill="{BLUE_TINT}"/>')

        out.append(f'<text x="{bx0 - 8}" y="{yc + 4:.1f}" text-anchor="end" fill="{INK if (is_alert or i in (0, 4)) else BODY}" font-size="11.0" font-weight="{"700" if (is_alert or i in (0, 4)) else "400"}">{lbl}</text>')
        w = max(6.0, (val / 100.0) * (bx1 - bx0))
        if i == 4:
            out.append(f'<rect x="{bx0}" y="{yc - 8.5:.1f}" width="{w:.1f}" height="17" rx="2" fill="{BLUE_MID}" fill-opacity="0.25" stroke="{BLUE}" stroke-width="1.6" stroke-dasharray="4 2"/>')
        else:
            out.append(f'<rect x="{bx0}" y="{yc - 8.5:.1f}" width="{w:.1f}" height="17" rx="2" fill="{col}"/>')

        if val > 62:
            out.append(f'<text x="{bx0 + w - 7:.1f}" y="{yc + 4:.1f}" text-anchor="end" fill="{"#FFFFFF" if i != 4 else BLUE}" font-size="10.6" font-weight="700">{val_txt}</text>')
        else:
            out.append(f'<text x="{bx0 + w + 6:.1f}" y="{yc + 4:.1f}" fill="{col}" font-size="10.6" font-weight="700">{val_txt}</text>')

        out.append(f'<text x="{bx1 + 12}" y="{yc + 4:.1f}" fill="{col if is_alert else INK}" font-size="10.6" font-weight="{"700" if (is_alert or i in (0, 4)) else "600"}">{note}</text>')

    out.append(f'<line x1="{bx0}" y1="{y_start - 4}" x2="{bx0}" y2="{axis_bot}" stroke="{INK}" stroke-width="1.3"/>')

    # --- Concrete 2-grid mini-illustration of the exact Topmost vs Leftmost mystery ---
    out.append(f'<rect x="2" y="227" width="776" height="59" rx="3" fill="{PAPER_TINT}" stroke="{RULE}" stroke-width="1.0"/>')

    ga = [(0, 0, TEAL), (1, 0, TEAL), (3, 2, SLATE_LIGHT), (3, 3, SLATE_LIGHT)]
    out.append(mini_grid(12, 234, 45, 5, ga, border=TEAL))
    out.append(f'<text x="68" y="249" fill="{INK}" font-size="10.8" font-weight="700">Why pixel loss stalls (~36% overlap):</text>')
    out.append(f'<text x="68" y="265" fill="{BODY}" font-size="10.2">Same object is often <tspan fill="{TEAL}" font-weight="700">both</tspan> topmost &amp; leftmost;</text>')
    out.append(f'<text x="68" y="279" fill="{MUTED}" font-size="9.8">only comparing across demos separates them.</text>')

    out.append(f'<line x1="338" y1="235" x2="338" y2="278" stroke="{RULE}" stroke-width="1.0"/>')

    gb = [(2, 0, BLUE), (2, 1, RED), (0, 2, SLATE_LIGHT), (0, 3, SLATE_LIGHT)]
    out.append(mini_grid(350, 234, 45, 5, gb, border=RED))
    out.append(f'<text x="406" y="249" fill="{RED}" font-size="10.8" font-weight="700">Why raw Δ pixels cheated (93% / 87% flipped):</text>')
    out.append(f'<text x="406" y="265" fill="{BODY}" font-size="10.2">Down-shift’s red trail leaked “leftmost” from training pairs,</text>')
    out.append(f'<text x="406" y="279" fill="{MUTED}" font-size="9.8">so the selector ignored object coordinates entirely!</text>')

    out.append("</svg>")
    return "".join(out)


def build_html() -> str:
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Learning Skills One by One, Composing Them Zero-Shot — MLML KAIST</title>
<style>
@page {{
  size: 841mm 1189mm;
  margin: 0;
}}
* {{
  box-sizing: border-box;
  margin: 0;
  padding: 0;
}}
html, body {{
  width: 841mm;
  height: 1189mm;
  background: #FFFFFF;
  color: {INK};
  font-family: {FONT_SANS};
  -webkit-print-color-adjust: exact;
  print-color-adjust: exact;
  overflow: hidden;
}}
.sheet {{
  width: 841mm;
  height: 1189mm;
  display: grid;
  grid-template-rows: auto auto 1fr auto;
  background: #FFFFFF;
}}

/* ==================== HEADER ==================== */
header {{
  padding: 18mm 24mm 12mm;
  border-top: 6.5mm solid {BLUE};
  border-bottom: 1.1mm solid {INK};
  display: grid;
  grid-template-columns: 1fr auto;
  gap: 14mm;
  align-items: center;
}}
.eyebrow {{
  font-size: 7.7mm;
  font-weight: 700;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: {BLUE};
  margin-bottom: 3.2mm;
}}
header h1 {{
  font-size: 27.0mm;
  line-height: 1.03;
  font-weight: 700;
  letter-spacing: -0.025em;
  color: {INK};
  margin-bottom: 4.2mm;
}}
.subtitle {{
  font-family: {FONT_SERIF};
  font-size: 12.1mm;
  line-height: 1.28;
  color: {BODY};
  max-width: 635mm;
  margin-bottom: 4.6mm;
}}
.subtitle b {{ color: {INK}; }}
.authors {{
  font-size: 10.2mm;
  color: {BODY};
  display: flex;
  align-items: baseline;
  gap: 5.5mm;
}}
.authors b {{ color: {INK}; font-weight: 700; }}
.authors span {{ color: {MUTED}; }}

.inst-block {{
  display: flex;
  align-items: center;
  gap: 5.8mm;
  padding-left: 10.5mm;
  border-left: 0.55mm solid {RULE};
}}
.kaist-seal {{
  height: 23.5mm;
  width: auto;
  display: block;
}}
.lab-name {{
  font-size: 15.2mm;
  font-weight: 700;
  letter-spacing: 0.04em;
  color: {BLUE};
  line-height: 1.0;
}}
.lab-sub {{
  font-size: 7.6mm;
  color: {MUTED};
  line-height: 1.3;
  margin-top: 1.6mm;
}}

/* ==================== 3-METER SHOCK STRIP ==================== */
.shock-strip {{
  margin: 10mm 24mm 0;
  display: grid;
  grid-template-columns: 1fr 1fr 1fr;
  gap: 8.5mm;
}}
.shock-card {{
  background: {PAPER_TINT};
  border: 0.45mm solid {RULE};
  border-top: 2.5mm solid {BLUE};
  border-radius: 2mm;
  padding: 6.2mm 7.4mm 6.4mm;
}}
.shock-card.red-top {{ border-top-color: {RED}; }}
.shock-card.teal-top {{ border-top-color: {TEAL}; }}
.shock-kicker {{
  font-size: 7.2mm;
  font-weight: 700;
  letter-spacing: 0.09em;
  text-transform: uppercase;
  color: {MUTED};
  margin-bottom: 2.0mm;
}}
.shock-stat {{
  font-family: {FONT_SERIF};
  font-size: 17.6mm;
  font-weight: 700;
  line-height: 1.02;
  color: {BLUE};
  margin-bottom: 2.4mm;
}}
.shock-stat .vs {{
  font-family: {FONT_SANS};
  font-size: 9.0mm;
  font-weight: 700;
  color: {RED};
  margin-left: 1.8mm;
}}
.shock-stat.teal {{ color: {TEAL}; }}
.shock-stat .tag-b {{
  font-family: {FONT_SANS};
  font-size: 8.6mm;
  font-weight: 700;
  color: {BLUE};
  margin-left: 1.8mm;
}}
.shock-copy {{
  font-size: 8.6mm;
  line-height: 1.34;
  color: {BODY};
}}
.shock-copy b {{ color: {INK}; }}

/* ==================== TWO-COLUMN BODY ==================== */
.cols {{
  margin: 10.5mm 24mm 7.5mm;
  display: grid;
  grid-template-columns: 1fr 0.45mm 1fr;
  gap: 0 11mm;
  align-items: stretch;
}}
.gutter-rule {{
  background: {RULE};
  width: 0.45mm;
  height: 100%;
}}
.col {{
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  gap: 10mm;
}}

/* ==================== SECTIONS ==================== */
.sec {{
  display: flex;
  flex-direction: column;
  gap: 5.5mm;
}}
.sec-head {{
  display: flex;
  align-items: center;
  gap: 4.0mm;
  padding-bottom: 2.8mm;
  border-bottom: 1.15mm solid {INK};
}}
.sec-head.frontier {{
  border-bottom-color: {TEAL};
}}
.sec-badge {{
  font-family: {FONT_SERIF};
  font-size: 13.0mm;
  font-weight: 700;
  color: #FFFFFF;
  background: {BLUE};
  padding: 1.1mm 3.6mm 1.4mm;
  border-radius: 1.5mm;
  line-height: 1.0;
  flex-shrink: 0;
}}
.sec-head.frontier .sec-badge {{
  background: {TEAL};
}}
.sec-head h2 {{
  font-size: 12.9mm;
  font-weight: 700;
  letter-spacing: -0.02em;
  color: {INK};
  line-height: 1.08;
  white-space: nowrap;
}}

.hook-p {{
  font-size: 9.2mm;
  line-height: 1.39;
  color: {BODY};
}}
.hook-p b {{ color: {INK}; }}
.hook-p .hi {{ color: {BLUE}; font-weight: 700; }}
.hook-p .bad {{ color: {RED}; font-weight: 700; }}
.hook-p .tl {{ color: {TEAL}; font-weight: 700; }}

.svg-wrap {{
  width: 100%;
}}
.svg-wrap svg {{
  width: 100%;
  height: auto;
  display: block;
}}

/* Compact 1-line-per-equation strip with guaranteed zero overlap */
.eq-strip {{
  background: {PAPER_TINT};
  border-left: 1.8mm solid {BLUE};
  padding: 4.2mm 5.4mm;
  display: flex;
  flex-direction: column;
  gap: 2.8mm;
}}
.eq-row {{
  display: grid;
  grid-template-columns: max-content 1fr;
  gap: 5.5mm;
  align-items: baseline;
}}
.eq-lbl {{
  font-size: 8.1mm;
  font-weight: 700;
  color: {INK};
  white-space: nowrap;
}}
.eq-math {{
  font-family: {FONT_SERIF};
  font-size: 8.7mm;
  color: {INK};
  line-height: 1.24;
}}
.eq-math i {{ font-style: italic; }}
.eq-note {{
  font-family: {FONT_SANS};
  font-size: 7.2mm;
  color: {MUTED};
  margin-left: 1.8mm;
}}

/* Self-contained Wake-Sleep 2-pill strip for outsiders */
.ws-strip {{
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 4.5mm;
}}
.ws-pill {{
  background: {PAPER_TINT};
  border: 0.45mm solid {RULE};
  border-left: 1.6mm solid {BLUE};
  border-radius: 1.8mm;
  padding: 3.0mm 4.6mm;
  font-size: 8.0mm;
  line-height: 1.32;
  color: {BODY};
}}
.ws-pill.sleep {{
  border-left-color: {TEAL};
}}
.ws-pill b {{ color: {INK}; }}
.ws-pill .tag {{
  display: inline-block;
  font-size: 7.0mm;
  font-weight: 700;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: {BLUE};
  margin-right: 1.8mm;
}}
.ws-pill.sleep .tag {{ color: {TEAL}; }}

/* Honest boundary callout */
.honest-strip {{
  border-top: 0.45mm solid {RULE};
  border-bottom: 0.45mm solid {RULE};
  padding: 3.8mm 0;
  font-size: 8.4mm;
  line-height: 1.37;
  color: {BODY};
}}
.honest-strip b {{ color: {INK}; }}
.honest-strip .hi {{ color: {BLUE}; font-weight: 700; }}
.honest-strip .bad {{ color: {RED}; font-weight: 700; }}

/* ==================== GRAND FINALE: OPEN FRONTIER INVITATION ==================== */
.frontier-box {{
  background: {TEAL_TINT};
  border: 0.95mm solid {TEAL};
  border-left: 3.8mm solid {TEAL};
  border-radius: 2.5mm;
  padding: 6.4mm 7.8mm 6.6mm;
  display: flex;
  flex-direction: column;
  gap: 3.8mm;
}}
.frontier-kicker {{
  font-size: 7.8mm;
  font-weight: 700;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: {TEAL};
}}
.frontier-title {{
  font-size: 12.2mm;
  font-weight: 700;
  line-height: 1.2;
  color: {INK};
}}
.frontier-grid {{
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 6.5mm;
  padding-top: 2.0mm;
  border-top: 0.45mm solid #A9D4CC;
}}
.frontier-col h3 {{
  font-size: 8.7mm;
  font-weight: 700;
  color: {TEAL};
  margin-bottom: 1.6mm;
}}
.frontier-col p {{
  font-size: 8.3mm;
  line-height: 1.37;
  color: {BODY};
}}
.frontier-col p b {{ color: {INK}; }}
.frontier-ask {{
  background: {TEAL};
  color: #FFFFFF;
  padding: 4.0mm 5.5mm;
  border-radius: 1.8mm;
  font-size: 9.2mm;
  font-weight: 700;
  line-height: 1.28;
  text-align: center;
}}

/* ==================== FOOTER ==================== */
footer {{
  margin: 0 24mm 6.8mm;
  padding-top: 2.8mm;
  border-top: 0.75mm solid {INK};
  font-size: 7.1mm;
  color: {MUTED};
  display: flex;
  justify-content: space-between;
  align-items: baseline;
}}
footer b {{ color: {INK}; }}
</style>
</head>
<body>
<div class="sheet">

<!-- ==================== HEADER ==================== -->
<header>
  <div>
    <div class="eyebrow">Compositional World Models · Continual Learning · ARC-AGI</div>
    <h1>Learning Skills One by One,<br>Composing Them Zero-Shot</h1>
    <p class="subtitle">
      Neural networks are relentless shortcut machines. Closing <b>three hidden shortcuts</b> unlocks frozen composition, continual stacking, and 8-step planning—leaving <b>one open relational wall</b> before ARC-AGI.
    </p>
    <div class="authors"><b>Daehan Won, Minjun Jee</b> <span>MLML, KAIST</span></div>
  </div>
  <div class="inst-block">
    <img class="kaist-seal" src="data:image/svg+xml;base64,{KAIST_B64}" alt="KAIST">
    <div>
      <div class="lab-name">MLML</div>
      <div class="lab-sub">KAIST<br>Daejeon, Korea</div>
    </div>
  </div>
</header>

<!-- ==================== 3-METER SHOCK STRIP ==================== -->
<div class="shock-strip">
  <div class="shock-card">
    <div class="shock-kicker">1 · Zero-Shot Composition</div>
    <div class="shock-stat">98.3% <span class="vs">vs. 0.68% MLC</span></div>
    <p class="shock-copy"><b>Cut ONE wire</b> (block original input <i>x</i><sub>0</sub>): unlocks frozen C-ARC composition &amp; lifts COGITAO <b>16.6% → 81.5%</b> (matched E2E: <b>0.0%</b>).</p>
  </div>
  <div class="shock-card red-top">
    <div class="shock-kicker">2 · The Continual Paradox</div>
    <div class="shock-stat">83.4% <span class="vs">vs. 13.7% DER++</span></div>
    <p class="shock-copy"><b>Skills weren’t forgotten (98–100% intact)—the selector drifted.</b> At 200 mem, adding mask-keeping to DER++ <i>drops</i> it to <b>45.8%</b> (ours: <b>96.3%</b>).</p>
  </div>
  <div class="shock-card teal-top">
    <div class="shock-kicker">3 · Depth &amp; Open ARC Frontier</div>
    <div class="shock-stat teal">99% <span class="tag-b">L6 · 70% L8 (+10 vs Joint)</span></div>
    <p class="shock-copy"><b>Stacked 20-rule skills beat joint training</b> at 8-step planning—yet on <b>ARC-AGI (85% Where+What)</b>, one relational puzzle stops us cold.</p>
  </div>
</div>

<!-- ==================== TWO-COLUMN EDITORIAL BODY ==================== -->
<div class="cols">

  <!-- ========== LEFT COLUMN: ACTS 1 & 2 ========== -->
  <div class="col left">

    <!-- ACT 1 -->
    <section class="sec">
      <div class="sec-head">
        <span class="sec-badge">01</span>
        <h2>Cut One Wire: Re-reading <i>x</i><sub>0</sub> Breaks Composition</h2>
      </div>
      <p class="hook-p">
        Standard models memorize seen transitions (<span class="bad">8.15M E2E: 99.9% seen → 0.0% unseen</span>; <span class="bad">1-rule MLC: 96.6% → 0.68%</span>). Even in a modular wake-sleep executor (NEO [1]), peeking back at <i>x</i><sub>0</sub> lets steps memorize shortcuts. <b>Blocking <i>x</i><sub>0</sub></b> forces pure Markov operators—opening zero-shot composition on two benchmarks.
      </p>
      <div class="ws-strip">
        <div class="ws-pill"><span class="tag">Awake (frozen <i style="text-transform:none;font-family:{FONT_SERIF}">θ</i>)</span>Search shortest code sequence matching task demos, then replay it zero-shot on the unseen query.</div>
        <div class="ws-pill sleep"><span class="tag">Sleep (updates <i style="text-transform:none;font-family:{FONT_SERIF}">θ</i>)</span>Learn discrete executable codes &amp; object masks from observations alone via execution Hard-EM.</div>
      </div>
      <div class="svg-wrap">{svg_fig1_cut_one_wire()}</div>
      <div class="svg-wrap">{svg_fig1_benchmarks()}</div>
      <div class="eq-strip">
        <div class="eq-row">
          <div class="eq-lbl">Markov rollout</div>
          <div class="eq-math"><i>ĝ</i><sub><i>t</i>+1</sub> = argmax <i>f</i><sub><i>θ</i></sub>(<i>ĝ</i><sub><i>t</i></sub>, <i>c</i><sub><i>t</i></sub>) <span class="eq-note"><i>ĝ</i><sub>0</sub> = <i>m</i> ⊙ <i>x</i><sub>0</sub>; no skip wire from <i>x</i><sub>0</sub> to <i>t</i> ≥ 1.</span></div>
        </div>
        <div class="eq-row">
          <div class="eq-lbl">Hard-EM sleep</div>
          <div class="eq-math"><i>k</i>* = argmin<sub><i>k</i>∈𝒞</sub> ∑<sub><i>i</i></sub> ℒ<sub>CE</sub>(<i>f</i><sub><i>θ</i></sub>(<i>x̃</i><sub><i>i</i></sub>, <i>k</i>), <i>y</i><sub><i>i</i></sub>) + <i>α</i>(<i>u</i><sub><i>k</i></sub><i>K</i>−1) − <i>b</i><sub><i>k</i></sub> <span class="eq-note">Execution assigns codes.</span></div>
        </div>
      </div>
      <div class="honest-strip">
        <b>Grounding requirement:</b> Zero-shot composition still needs single-rule experience. Without single-rule cues, COGITAO Setting 2 fails (<span class="bad">0.0%</span>) and unlabeled C-ARC splits ambiguous 1–2 cell objects across 14–16 codes (56–65%).
      </div>
    </section>

    <!-- ACT 2 -->
    <section class="sec">
      <div class="sec-head">
        <span class="sec-badge">02</span>
        <h2>Continual Paradox: Selector Drift &amp; Steganography</h2>
      </div>
      <p class="hook-p">
        Stack 4 skill families sequentially (0 combo examples): <span class="bad">DER++ plunges to 13.7%</span> at 50 examples/rule—yet under oracle masks, <b>its executor still retains 98–100% of old skills!</b> Perception drifted, not the skills. Bolting mask-keeping onto DER++ <i>hurts</i> at 200 memory (<span class="bad">57.2% → 45.8%</span>) by locking code slots; only <b>mask keeping + Hard-EM reallocation</b> works together.
      </p>
      <div class="svg-wrap">{svg_fig2_continual_paradox()}</div>
      <div class="svg-wrap">{svg_fig3_steganography()}</div>
      <div class="honest-strip">
        <b>Mechanism &amp; buffer-free limit:</b> Mask keeping optimizes ℒ<sub>mask</sub> = 𝔼<sub>replay</sub>[CE(<i>m</i><sub><i>φ</i></sub>, sg(<i>m</i><sub>old</sub>))] under a two-sided sleep gate. Buffer-free dream replay (0 stored examples) hits <b>61–85%</b> Stage 4—proving the reallocation principle, though small replay (200/rule → <span class="hi">96.3%</span>) remains far stronger.
      </div>
    </section>

  </div>

  <div class="gutter-rule"></div>

  <!-- ========== RIGHT COLUMN: ACTS 3 & 4 ========== -->
  <div class="col right">

    <!-- ACT 3 -->
    <section class="sec">
      <div class="sec-head">
        <span class="sec-badge">03</span>
        <h2>Deep Planning: Stacked Skills Beat Joint at Depth 8</h2>
      </div>
      <p class="hook-p">
        Do sequentially stacked skills degrade in long chains? We froze our <b>20-skill sequentially stacked world model</b> as a simulator and trained an execution-guided <b>Thinking Programmer</b> via self-generated dreams. Pixel-diff beam stalls flat at 4k→16k calls; our Thinking Programmer scales cleanly with compute and <b>beats the jointly trained simulator by +10 pts at depth 8</b>.
      </p>
      <div class="svg-wrap">{svg_fig4_thinking_loop()}</div>
      <div class="svg-wrap">{svg_fig4_deep_planning()}</div>
      <div class="honest-strip">
        <b>What accumulation buys (and doesn’t):</b> Prior skills do <b>not</b> accelerate gradient learning of an isolated new rule—but the moment a new rule is learned, it <b>composes zero-shot with every prior skill</b> (<span class="hi">86–90%</span> unseen combos on 128-group rotation; <span class="hi">94–98%</span> on 32–128-group 2-cell shift).
      </div>
    </section>

    <!-- ACT 4: THE CLIMAX -->
    <section class="sec">
      <div class="sec-head frontier">
        <span class="sec-badge">04</span>
        <h2>The ARC-AGI Wall: 85% <i>Where + What</i>, One Puzzle Left</h2>
      </div>
      <p class="hook-p">
        Auditing all <b>400 ARC-AGI-1 Evaluation tasks</b> reveals <span class="tl">85% share the Select (Where) + Transform (What) structure</span>—yet monolithic neural codes hit <span class="bad">3.7% frozen</span> (0.7% sharing) and closed typed-state DSLs stall at <span class="bad">4.8–5.2%</span> even with 32B LLMs. Our surgical <b>6×6 Where/What probe</b> (8 unseen combos) cornered the exact last wall.
      </p>
      <div class="svg-wrap">{svg_fig5_arc_audit_and_deadends()}</div>
      <div class="svg-wrap">{svg_fig6_where_what_wall()}</div>

      <!-- GRAND FINALE INVITATION BOX -->
      <div class="frontier-box">
        <div class="frontier-kicker">Open Frontier · Where We Are Stuck Right Now</div>
        <div class="frontier-title">One unsupervised signal separates 91.9% modular composition from 61.5% of ARC-AGI-1.</div>
        <div class="frontier-grid">
          <div class="frontier-col">
            <h3>The exact remaining gap</h3>
            <p>
              Modular <b>What</b> composes at <b>91.9%</b>, and object-property <b>Where</b> nails Color (<b>100%</b>) &amp; Size (<b>80–100%</b>). Only relational position (<b>topmost / leftmost</b>) stalls at <b>43–56%</b>—yet with rule labels, the exact same reader hits <b>85–98%</b>!
            </p>
          </div>
          <div class="frontier-col">
            <h3>Our live bet (running right now)</h3>
            <p>
              <b>Episode-split contrastive invariance</b> on object-only inputs: force two demo halves of the same task to agree on latent <i>Where</i> vector <i>z</i> while separating other tasks—then transfer <i>Where+What</i> onto ARC-16 partial edits (vs. <b>3.7% / 7.7%</b> frozen floor).
            </p>
          </div>
        </div>
        <div class="frontier-ask">
          How would YOU teach relational “Where” purely from demonstrations—with zero labels and zero footprint shortcuts? Let’s brainstorm!
        </div>
      </div>
    </section>

  </div>

</div>

<!-- ==================== FOOTER ==================== -->
<footer>
  <div><b>References:</b> &nbsp;[1] Baek et al., <i>Learning to Theorize the World from Observation (NEO)</i> (ICML 2026) · [2] Mondorf et al., <i>Compositional-ARC</i> (ICLR 2026) · [3] Taoudi-Benchekroun et al., <i>COGITAO</i> (2026) · [4] Chollet, <i>ARC-AGI</i> (2019).</div>
</footer>

</div>
</body>
</html>
"""


def find_chrome() -> str:
    for name in ("google-chrome", "chromium", "chromium-browser"):
        found = shutil.which(name)
        if found:
            return found
    raise FileNotFoundError("Chrome/Chromium binary not found on PATH")


def main() -> None:
    html = build_html()
    out_html = POSTER_DIR / "poster.html"
    out_pdf = POSTER_DIR / "poster.pdf"
    out_png = POSTER_DIR / "poster.png"
    out_html.write_text(html, encoding="utf-8")
    print(f"Wrote {out_html} ({len(html)/1024:.1f} KB)")

    profile = Path("/tmp/mlml_poster_chrome_profile")
    profile.mkdir(parents=True, exist_ok=True)
    cmd = [
        find_chrome(),
        "--headless=new",
        "--no-sandbox",
        "--disable-gpu",
        f"--user-data-dir={profile}",
        "--no-pdf-header-footer",
        f"--print-to-pdf={out_pdf}",
        out_html.as_uri(),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
    pages = len(re.findall(rb"/Type\s*/Page[^s]", out_pdf.read_bytes()))
    print(f"Rendered {out_pdf}: {pages} page(s), {out_pdf.stat().st_size/1024:.1f} KB")

    if shutil.which("pdftoppm"):
        png_prefix = POSTER_DIR / "poster_page"
        subprocess.run(["pdftoppm", "-png", "-r", "120", str(out_pdf), str(png_prefix)], check=True)
        page1 = POSTER_DIR / "poster_page-1.png"
        if page1.exists():
            page1.replace(out_png)
            print(f"Rendered {out_png} ({out_png.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
