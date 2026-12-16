#!/usr/bin/env python3
"""Generate the A0 portrait (841 x 1189 mm) KAIST MLML research poster.

Outputs `docs/poster/poster.pdf` (tracked) and local preview `poster.png` / `poster.html` (gitignored).
Run from anywhere inside the repository:
    python3 docs/poster/generate_poster.py
"""
from __future__ import annotations

import base64
import json
import re
import shutil
import subprocess
from pathlib import Path

POSTER_DIR = Path(__file__).resolve().parent
REPO = POSTER_DIR.parents[1]

ROUNDS = json.loads((REPO / "docs/reports/2026-11-27-memory/rounds.json").read_text())
KAIST_B64 = base64.b64encode((POSTER_DIR / "kaist_logo.svg").read_bytes()).decode("ascii")

# High-contrast editorial palette
INK = "#0F172A"        # Deep crisp ink
BODY = "#1F2937"       # Darker, easier-to-read body ink
MUTED = "#4B5563"      # Higher-contrast secondary text
RULE = "#B8C2CE"
GRID = "#E2E8F0"
TINT = "#F6F8FB"       # Whisper-soft paper tint for math blocks only
BLUE = "#004191"       # Official KAIST Blue (Ours)
BLUE_MID = "#4A7EC7"   # Secondary Ours
BLUE_TINT = "#EEF4FC"
RED = "#B53324"        # Failure ONLY
GRAY_DARK = "#475569"
GRAY_BAR = "#94A3B8"
TEAL = "#1D6B5A"       # Second primitive accent inside diagrams ONLY

FONT_SANS = "'TeXGyreHeros', 'Liberation Sans', Helvetica, Arial, sans-serif"
FONT_SERIF = "'Linux Libertine O', 'TeXGyrePagella', Georgia, serif"


def mini_grid(x0: float, y0: float, size: float, n: int, cells: list[tuple[int, int, str]], border: str = INK) -> str:
    c = size / n
    out = [f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{size:.1f}" height="{size:.1f}" fill="#FFFFFF" stroke="{border}" stroke-width="1.35"/>']
    for i in range(1, n):
        out.append(f'<line x1="{x0 + i*c:.1f}" y1="{y0:.1f}" x2="{x0 + i*c:.1f}" y2="{y0 + size:.1f}" stroke="{GRID}" stroke-width="0.8"/>')
        out.append(f'<line x1="{x0:.1f}" y1="{y0 + i*c:.1f}" x2="{x0 + size:.1f}" y2="{y0 + i*c:.1f}" stroke="{GRID}" stroke-width="0.8"/>')
    for col_i, row_i, fill in cells:
        out.append(f'<rect x="{x0 + col_i*c + 1.0:.1f}" y="{y0 + row_i*c + 1.0:.1f}" width="{c - 2.0:.1f}" height="{c - 2.0:.1f}" fill="{fill}"/>')
    return "".join(out)


def svg_task_and_awake_v11() -> str:
    """Crisp, high-contrast academic figure with larger grids & legible labels."""
    distract = [(4, 4, GRAY_BAR), (5, 4, GRAY_BAR), (4, 5, GRAY_BAR), (5, 5, GRAY_BAR)]
    L_a_in  = [(0, 1, BLUE), (0, 2, BLUE), (0, 3, BLUE), (1, 3, BLUE)] + distract
    L_a_out = [(1, 1, BLUE), (1, 2, BLUE), (1, 3, BLUE), (0, 3, BLUE)] + distract
    L_b_in  = [(0, 1, BLUE), (0, 2, BLUE), (0, 3, BLUE), (1, 3, BLUE)] + distract
    L_b_out = [(2, 1, BLUE), (2, 2, BLUE), (2, 3, BLUE), (3, 3, BLUE)] + distract
    F_in    = [(0, 0, TEAL), (1, 0, TEAL), (0, 1, TEAL), (1, 1, TEAL), (0, 2, TEAL)] + distract
    F_ans   = [(3, 0, TEAL), (2, 0, TEAL), (3, 1, TEAL), (2, 1, TEAL), (3, 2, TEAL)] + distract

    sL0 = [(0, 1, BLUE), (0, 2, BLUE), (0, 3, BLUE), (1, 3, BLUE)]
    sL1 = [(1, 1, BLUE), (1, 2, BLUE), (1, 3, BLUE), (0, 3, BLUE)]
    sL2 = [(3, 1, BLUE), (3, 2, BLUE), (3, 3, BLUE), (2, 3, BLUE)]

    sF0 = [(0, 1, TEAL), (1, 1, TEAL), (0, 2, TEAL), (1, 2, TEAL), (0, 3, TEAL)]
    sF1 = [(1, 1, TEAL), (0, 1, TEAL), (1, 2, TEAL), (0, 2, TEAL), (1, 3, TEAL)]
    sF2 = [(3, 1, TEAL), (2, 1, TEAL), (3, 2, TEAL), (2, 2, TEAL), (3, 3, TEAL)]

    out = [f"""<svg viewBox="0 0 760 444" xmlns="http://www.w3.org/2000/svg" font-family="{FONT_SANS}">
  <defs>
    <marker id="arw" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.8" markerHeight="6.8" orient="auto-start-reverse">
      <path d="M0 1 L9 5 L0 9 z" fill="{INK}"/>
    </marker>
    <marker id="arw-b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.8" markerHeight="6.8" orient="auto-start-reverse">
      <path d="M0 1 L9 5 L0 9 z" fill="{BLUE}"/>
    </marker>
  </defs>

  <!-- (a) Example Task -->
  <text x="2" y="17" fill="{INK}" font-size="13.8" font-weight="700">(a) Compositional-ARC task: see single rules alone, solve unseen combo</text>
  <line x1="2" y1="25" x2="758" y2="25" stroke="{RULE}" stroke-width="1.0"/>

  <text x="116" y="46" text-anchor="middle" fill="{INK}" font-size="13.2" font-weight="700">1. Seen alone: flip</text>"""]
    out.append(mini_grid(14, 55, 66, 6, L_a_in))
    out.append(f'<line x1="86" y1="88" x2="144" y2="88" stroke="{INK}" stroke-width="2.0" marker-end="url(#arw)"/>')
    out.append(mini_grid(150, 55, 66, 6, L_a_out))

    out.append(f'<line x1="244" y1="36" x2="244" y2="126" stroke="{GRID}" stroke-width="1.0"/>')
    out.append(f'<text x="374" y="46" text-anchor="middle" fill="{INK}" font-size="13.2" font-weight="700">2. Seen alone: shift right</text>')
    out.append(mini_grid(272, 55, 66, 6, L_b_in))
    out.append(f'<line x1="344" y1="88" x2="402" y2="88" stroke="{INK}" stroke-width="2.0" marker-end="url(#arw)"/>')
    out.append(mini_grid(408, 55, 66, 6, L_b_out))

    out.append(f'<line x1="502" y1="36" x2="502" y2="126" stroke="{GRID}" stroke-width="1.0"/>')
    out.append(f'<text x="636" y="46" text-anchor="middle" fill="{BLUE}" font-size="13.2" font-weight="700">3. Query: unseen combo</text>')
    out.append(mini_grid(534, 55, 66, 6, F_in))
    out.append(f'<line x1="606" y1="88" x2="664" y2="88" stroke="{BLUE}" stroke-width="2.0" marker-end="url(#arw-b)"/>')
    out.append(f'<text x="635" y="79" text-anchor="middle" fill="{BLUE}" font-size="14.5" font-weight="700">?</text>')
    out.append(mini_grid(670, 55, 66, 6, F_ans, border=BLUE))

    out.append(f'<text x="2" y="144" fill="{MUTED}" font-size="12.0">Simplified: full task gives 1-rule &amp; 2-rule pairs, then tests unseen 3-rule combos (gray = distractor).</text>')

    # (b) Awake Frozen Rollout
    out.append(f"""
  <text x="2" y="176" fill="{INK}" font-size="13.8" font-weight="700">(b) Awake inference (weights <tspan font-family="{FONT_SERIF}" font-style="italic">θ</tspan> frozen): search codebook, execute decoded grids, replay</text>
  <line x1="2" y1="184" x2="758" y2="184" stroke="{RULE}" stroke-width="1.0"/>

  <text x="2" y="206" fill="{BLUE}" font-size="13.0" font-weight="700">1. Find shortest verified program <tspan font-family="{FONT_SERIF}" font-style="italic">p</tspan>*</text>
  <text x="524" y="206" fill="{INK}" font-size="12.8" font-weight="700">Shared Codebook <tspan font-family="{FONT_SERIF}" font-style="italic">C</tspan> (<tspan font-family="{FONT_SERIF}" font-style="italic">K</tspan> primitives)</text>""")

    for ci in range(8):
        cx = 524 + ci * 29.0
        is_c3 = ci == 2
        is_c7 = ci == 6
        fill = BLUE if is_c3 else (TEAL if is_c7 else "#FFFFFF")
        tcol = "#FFFFFF" if (is_c3 or is_c7) else BODY
        out.append(f'<rect x="{cx:.1f}" y="216" width="25.5" height="24" fill="{fill}" stroke="{BODY}" stroke-width="0.9"/>')
        out.append(f'<text x="{cx + 12.7:.1f}" y="232.5" text-anchor="middle" fill="{tcol}" font-family="{FONT_SERIF}" font-style="italic" font-size="13.0" font-weight="700">c<tspan dy="2" font-size="9.0">{ci+1}</tspan></text>')

    out.append(mini_grid(6, 218, 64, 5, sL0))
    out.append(f'<text x="38" y="298" text-anchor="middle" fill="{INK}" font-size="12.6" font-weight="700">x̃ = m⊙x</text>')

    out.append(f'<line x1="74" y1="250" x2="94" y2="250" stroke="{INK}" stroke-width="1.9" marker-end="url(#arw)"/>')
    out.append(f'<rect x="98" y="222" width="104" height="56" fill="{BLUE_TINT}" stroke="{BLUE}" stroke-width="1.3"/>')
    out.append(f'<text x="150" y="245" text-anchor="middle" fill="{INK}" font-size="12.8" font-weight="700">Executor <tspan font-family="{FONT_SERIF}" font-style="italic">f</tspan><tspan dy="2.5" font-family="{FONT_SERIF}" font-style="italic" font-size="9.2">θ</tspan></text>')
    out.append(f'<text x="150" y="266" text-anchor="middle" fill="{BLUE}" font-size="12.8" font-weight="700">c₃ ("flip")</text>')
    out.append(f'<line x1="202" y1="250" x2="222" y2="250" stroke="{INK}" stroke-width="1.9" marker-end="url(#arw)"/>')

    out.append(mini_grid(226, 218, 64, 5, sL1, border=BLUE))
    out.append(f'<text x="258" y="298" text-anchor="middle" fill="{BLUE}" font-size="12.4" font-weight="700">ĝ₁ only</text>')
    out.append(f'<text x="258" y="314" text-anchor="middle" fill="{RED}" font-size="11.4" font-weight="700">(x₀ blocked*)</text>')

    out.append(f'<line x1="294" y1="250" x2="314" y2="250" stroke="{INK}" stroke-width="1.9" marker-end="url(#arw)"/>')
    out.append(f'<rect x="318" y="222" width="104" height="56" fill="#EFF7F5" stroke="{TEAL}" stroke-width="1.3"/>')
    out.append(f'<text x="370" y="245" text-anchor="middle" fill="{INK}" font-size="12.8" font-weight="700">Executor <tspan font-family="{FONT_SERIF}" font-style="italic">f</tspan><tspan dy="2.5" font-family="{FONT_SERIF}" font-style="italic" font-size="9.2">θ</tspan></text>')
    out.append(f'<text x="370" y="266" text-anchor="middle" fill="{TEAL}" font-size="12.8" font-weight="700">c₇ ("shift")</text>')
    out.append(f'<line x1="422" y1="250" x2="442" y2="250" stroke="{INK}" stroke-width="1.9" marker-end="url(#arw)"/>')

    out.append(mini_grid(446, 218, 64, 5, sL2))
    out.append(f'<text x="478" y="298" text-anchor="middle" fill="{BLUE}" font-size="12.6" font-weight="700">Match ✓</text>')

    out.append(f'<line x1="524" y1="254" x2="754" y2="254" stroke="{GRID}" stroke-width="1.0"/>')
    out.append(f'<text x="524" y="276" fill="{INK}" font-size="13.6" font-weight="700">Program <tspan font-family="{FONT_SERIF}" font-style="italic">p</tspan>* = [ <tspan fill="{BLUE}" font-family="{FONT_SERIF}" font-style="italic">c</tspan><tspan fill="{BLUE}" dy="2" font-size="9.5">3</tspan><tspan dy="-2">, </tspan><tspan fill="{TEAL}" font-family="{FONT_SERIF}" font-style="italic">c</tspan><tspan fill="{TEAL}" dy="2" font-size="9.5">7</tspan><tspan dy="-2"> ]</tspan></text>')
    out.append(f'<text x="524" y="296" fill="{MUTED}" font-size="12.2">Shortest verified sequence</text>')

    out.append(f'<line x1="2" y1="328" x2="758" y2="328" stroke="{GRID}" stroke-width="1.0" stroke-dasharray="4 3"/>')

    out.append(f'<text x="2" y="350" fill="{INK}" font-size="13.0" font-weight="700">2. Replay exact program <tspan font-family="{FONT_SERIF}" font-style="italic">p</tspan>* on unseen query (zero weight updates)</text>')
    out.append(mini_grid(6, 362, 64, 5, sF0))
    out.append(f'<line x1="74" y1="394" x2="124" y2="394" stroke="{INK}" stroke-width="1.9" marker-end="url(#arw)"/>')
    out.append(f'<rect x="80" y="367" width="38" height="21" fill="{BLUE}"/><text x="99" y="382" text-anchor="middle" fill="#FFFFFF" font-family="{FONT_SERIF}" font-style="italic" font-size="13.4" font-weight="700">c₃</text>')

    out.append(mini_grid(128, 362, 64, 5, sF1, border=BLUE))
    out.append(f'<line x1="196" y1="394" x2="246" y2="394" stroke="{INK}" stroke-width="1.9" marker-end="url(#arw)"/>')
    out.append(f'<rect x="202" y="367" width="38" height="21" fill="{TEAL}"/><text x="221" y="382" text-anchor="middle" fill="#FFFFFF" font-family="{FONT_SERIF}" font-style="italic" font-size="13.4" font-weight="700">c₇</text>')

    out.append(mini_grid(250, 362, 64, 5, sF2, border=BLUE))
    out.append(f'<text x="324" y="388" fill="{INK}" font-size="13.0" font-weight="700">Predicted</text>')
    out.append(f'<text x="324" y="406" fill="{INK}" font-size="13.0" font-weight="700">answer</text>')

    out.append(f'<line x1="402" y1="362" x2="402" y2="426" stroke="{RULE}" stroke-width="1.1"/>')
    out.append(f'<text x="418" y="385" fill="{BODY}" font-size="12.6"><tspan fill="{INK}" font-weight="700">Learned Prior (1M):</tspan> picks active codes/object.</text>')
    out.append(f'<text x="418" y="410" fill="{BODY}" font-size="12.2"><tspan fill="{RED}" font-weight="700">*x₀ blocked</tspan> on zero-rule selector &amp; COGITAO.</text>')
    out.append("</svg>")
    return "".join(out)


def svg_bottleneck_v11() -> str:
    """Section 2 clean, high-contrast 2-panel charts with larger legible numbers."""
    parts = []
    ax0, ax1, ay0, ay1 = 50, 368, 56, 250
    def ay(v: float) -> float: return ay1 - (v / 112.0) * (ay1 - ay0)

    parts.append(f'<text x="2" y="17" fill="{INK}" font-size="13.4" font-weight="700">(a) C-ARC (joint): zero-combo &amp; x₀ bottleneck</text>')
    parts.append(f'<rect x="{ax0}" y="27" width="10" height="10" fill="{RED}"/><text x="{ax0+13}" y="36" fill="{RED}" font-size="11.2">MLC 1-rule</text>')
    parts.append(f'<rect x="{ax0+82}" y="27" width="10" height="10" fill="{GRAY_BAR}"/><text x="{ax0+95}" y="36" fill="{BODY}" font-size="11.2">Base/raw</text>')
    parts.append(f'<rect x="{ax0+156}" y="27" width="10" height="10" fill="{BLUE_MID}"/><text x="{ax0+169}" y="36" fill="{BODY}" font-size="11.2">+x₀ leak</text>')
    parts.append(f'<rect x="{ax0+224}" y="27" width="10" height="10" fill="{BLUE}"/><text x="{ax0+237}" y="36" fill="{INK}" font-size="11.2" font-weight="700">NEO (ours)</text>')

    for tick in (0, 50, 100):
        yy = ay(tick)
        parts.append(f'<line x1="{ax0}" y1="{yy:.1f}" x2="{ax1}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="0.9"/>')
        parts.append(f'<text x="{ax0-7}" y="{yy+4:.1f}" text-anchor="end" fill="{MUTED}" font-size="12.0">{tick}%</text>')

    g1 = [(ax0 + 25, 0.7, RED, "0.7%", "MLC\n1-rule"),
          (ax0 + 72, 78.1, GRAY_BAR, "78.1%", "Raw\ngrid"),
          (ax0 + 119, 84.6, BLUE_MID, "84.6%", "Sel.\n+x₀"),
          (ax0 + 166, 97.7, BLUE, "97.7%", "Sel.\ngrid-only")]
    for cx, val, col, vt, lbl in g1:
        h = max(3.5, (val / 112.0) * (ay1 - ay0))
        parts.append(f'<rect x="{cx-17:.1f}" y="{ay1-h:.1f}" width="34" height="{h:.1f}" fill="{col}"/>')
        parts.append(f'<text x="{cx:.1f}" y="{ay1-h-5:.1f}" text-anchor="middle" fill="{col if col!=GRAY_BAR else BODY}" font-size="11.6" font-weight="700">{vt}</text>')
        for li, ln in enumerate(lbl.split("\n")):
            parts.append(f'<text x="{cx:.1f}" y="{ay1+16+li*13.5}" text-anchor="middle" fill="{INK if li==0 else MUTED}" font-size="10.8" font-weight="{"700" if (col==BLUE and li==0) else "400"}">{ln}</text>')

    parts.append(f'<line x1="{ax0+196}" y1="{ay0}" x2="{ax0+196}" y2="{ay1}" stroke="{RULE}" stroke-width="1" stroke-dasharray="4 3"/>')

    g2 = [(ax0 + 230, 88.1, GRAY_DARK, "88.1%", "MLC\n20-rule"),
          (ax0 + 284, 97.4, BLUE, "97.4%", "NEO K=32\n20-rule")]
    for cx, val, col, vt, lbl in g2:
        h = (val / 112.0) * (ay1 - ay0)
        parts.append(f'<rect x="{cx-21:.1f}" y="{ay1-h:.1f}" width="42" height="{h:.1f}" fill="{col}"/>')
        parts.append(f'<text x="{cx:.1f}" y="{ay1-h-5:.1f}" text-anchor="middle" fill="{col}" font-size="12.0" font-weight="700">{vt}</text>')
        for li, ln in enumerate(lbl.split("\n")):
            parts.append(f'<text x="{cx:.1f}" y="{ay1+16+li*13.5}" text-anchor="middle" fill="{INK if li==0 else MUTED}" font-size="10.8" font-weight="{"700" if col==BLUE else "400"}">{ln}</text>')

    parts.append(f'<line x1="{ax0}" y1="{ay0}" x2="{ax0}" y2="{ay1}" stroke="{INK}" stroke-width="1.3"/>')
    parts.append(f'<line x1="{ax0}" y1="{ay1}" x2="{ax1}" y2="{ay1}" stroke="{INK}" stroke-width="1.3"/>')

    # Panel (b): COGITAO (matched down to 0.96M & matched up to 8.15M E2E)
    bx0, bx1, by0, by1 = 428, 754, 56, 250
    def by(v: float) -> float: return by1 - (v / 112.0) * (by1 - by0)

    parts.append(f'<text x="394" y="17" fill="{INK}" font-size="13.4" font-weight="700">(b) COGITAO [3] (raw grids, size-matched)</text>')
    parts.append(f'<rect x="394" y="27" width="10" height="10" fill="{GRAY_DARK}"/><text x="407" y="36" fill="{BODY}" font-size="10.8">8.15M E2E</text>')
    parts.append(f'<rect x="467" y="27" width="10" height="10" fill="{GRAY_BAR}"/><text x="480" y="36" fill="{BODY}" font-size="10.8">~1M</text>')
    parts.append(f'<rect x="510" y="27" width="10" height="10" fill="{RED}"/><text x="523" y="36" fill="{RED}" font-size="10.8">+x₀ leak</text>')
    parts.append(f'<rect x="574" y="27" width="10" height="10" fill="{BLUE_MID}"/><text x="587" y="36" fill="{INK}" font-size="10.8" font-weight="700">0.96M</text>')
    parts.append(f'<rect x="628" y="27" width="10" height="10" fill="{BLUE}"/><text x="641" y="36" fill="{INK}" font-size="10.8" font-weight="700">8.05M NEO</text>')

    for tick in (0, 50, 100):
        yy = by(tick)
        parts.append(f'<line x1="{bx0}" y1="{yy:.1f}" x2="{bx1}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="0.9"/>')
        parts.append(f'<text x="{bx0-7}" y="{yy+4:.1f}" text-anchor="end" fill="{MUTED}" font-size="12.0">{tick}%</text>')

    cg1 = 514
    for off, val, col, vt in ((-64, 0.0, GRAY_DARK, "0.0"), (-32, 0.1, GRAY_BAR, "0.1"), (0, 16.6, RED, "16.6"), (32, 56.0, BLUE_MID, "56.0"), (64, 81.5, BLUE, "81.5")):
        h = max(3.5, (val / 112.0) * (by1 - by0))
        parts.append(f'<rect x="{cg1 + off - 12:.1f}" y="{by1 - h:.1f}" width="24" height="{h:.1f}" fill="{col}"/>')
        parts.append(f'<text x="{cg1 + off:.1f}" y="{by1 - h - 5:.1f}" text-anchor="middle" fill="{col if col not in (GRAY_BAR, GRAY_DARK) else BODY}" font-size="11.2" font-weight="700">{vt}</text>')
    parts.append(f'<text x="{cg1}" y="{by1 + 17}" text-anchor="middle" fill="{INK}" font-size="12.0" font-weight="700">Unseen 2-rule</text>')
    parts.append(f'<text x="{cg1}" y="{by1 + 31}" text-anchor="middle" fill="{MUTED}" font-size="11.0">(5 experiments)</text>')

    parts.append(f'<line x1="600" y1="{by0}" x2="600" y2="{by1}" stroke="{RULE}" stroke-width="1" stroke-dasharray="4 3"/>')

    cg2 = 682
    for off, val, col, vt in ((-48, 0.3, GRAY_DARK, "0.3"), (-16, 8.3, GRAY_BAR, "≤8.3"), (16, 71.3, BLUE_MID, "71.3"), (48, 70.4, BLUE, "70.4")):
        h = max(3.5, (val / 112.0) * (by1 - by0))
        parts.append(f'<rect x="{cg2 + off - 12:.1f}" y="{by1 - h:.1f}" width="24" height="{h:.1f}" fill="{col}"/>')
        parts.append(f'<text x="{cg2 + off:.1f}" y="{by1 - h - 5:.1f}" text-anchor="middle" fill="{col if col not in (GRAY_BAR, GRAY_DARK) else BODY}" font-size="11.2" font-weight="700">{vt}</text>')
    parts.append(f'<text x="{cg2}" y="{by1 + 17}" text-anchor="middle" fill="{INK}" font-size="12.0" font-weight="700">Unseen 3-rule</text>')
    parts.append(f'<text x="{cg2}" y="{by1 + 31}" text-anchor="middle" fill="{MUTED}" font-size="11.0">(5 experiments)</text>')

    parts.append(f'<line x1="{bx0}" y1="{by0}" x2="{bx0}" y2="{by1}" stroke="{INK}" stroke-width="1.3"/>')
    parts.append(f'<line x1="{bx0}" y1="{by1}" x2="{bx1}" y2="{by1}" stroke="{INK}" stroke-width="1.3"/>')
    return f'<svg viewBox="0 0 760 290" xmlns="http://www.w3.org/2000/svg" font-family="{FONT_SANS}">{"".join(parts)}</svg>'


def svg_sleep_v11() -> str:
    """Clean academic Sleep schematic with larger legible labels & exact <= 2 nats/pair."""
    old_in  = [(0, 1, BLUE), (0, 2, BLUE), (1, 2, BLUE)]
    old_out = [(2, 1, BLUE), (2, 2, BLUE), (1, 2, BLUE)]
    new_in  = [(1, 0, TEAL), (1, 1, TEAL), (2, 1, TEAL)]
    new_out = [(2, 1, TEAL), (1, 1, TEAL), (1, 2, TEAL)]

    out = [f"""<svg viewBox="0 0 760 164" xmlns="http://www.w3.org/2000/svg" font-family="{FONT_SANS}">
  <defs>
    <marker id="arw-s" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M0 1 L9 5 L0 9 z" fill="{INK}"/>
    </marker>
    <marker id="arw-sb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M0 1 L9 5 L0 9 z" fill="{BLUE}"/>
    </marker>
    <marker id="arw-sr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M0 1 L9 5 L0 9 z" fill="{RED}"/>
    </marker>
  </defs>

  <text x="2" y="16" fill="{INK}" font-size="13.4" font-weight="700">Sleep consolidation (weights <tspan font-family="{FONT_SERIF}" font-style="italic">θ</tspan> updated here): replay + mask keeping (and slot guard) + anchor gate</text>
  <line x1="2" y1="24" x2="758" y2="24" stroke="{RULE}" stroke-width="1.0"/>

  <!-- 1. Replay + New -->
  <rect x="2" y="33" width="218" height="126" fill="#FFFFFF" stroke="{RULE}" stroke-width="1.1"/>
  <text x="12" y="52" fill="{INK}" font-size="12.6" font-weight="700">1. Balanced Replay + New</text>
  <text x="12" y="70" fill="{BLUE}" font-size="12.0" font-weight="700">Old rules (replay, 50%)</text>"""]
    out.append(mini_grid(12, 75, 29, 4, old_in, border=BLUE))
    out.append(f'<line x1="44" y1="89.5" x2="64" y2="89.5" stroke="{BLUE}" stroke-width="1.6" marker-end="url(#arw-sb)"/>')
    out.append(mini_grid(67, 75, 29, 4, old_out, border=BLUE))
    out.append(f'<text x="104" y="94" fill="{BODY}" font-size="12.0">marks <tspan font-family="{FONT_SERIF}" font-style="italic" font-weight="700">M</tspan><tspan dy="2" font-size="8.6">old</tspan></text>')

    out.append(f'<text x="12" y="121" fill="{TEAL}" font-size="12.0" font-weight="700">New-stage pairs (50%)</text>')
    out.append(mini_grid(12, 126, 29, 4, new_in, border=TEAL))
    out.append(f'<line x1="44" y1="140.5" x2="64" y2="140.5" stroke="{INK}" stroke-width="1.6" marker-end="url(#arw-s)"/>')
    out.append(mini_grid(67, 126, 29, 4, new_out, border=TEAL))
    out.append(f'<text x="104" y="145" fill="{BODY}" font-size="12.0">new rules</text>')

    out.append(f'<line x1="220" y1="96" x2="244" y2="96" stroke="{INK}" stroke-width="1.8" marker-end="url(#arw-s)"/>')

    # 2. Dual Protection (Code Slots + Replay Masks)
    out.append(f"""
  <rect x="248" y="33" width="238" height="126" fill="{BLUE_TINT}" stroke="{BLUE}" stroke-width="1.3"/>
  <text x="260" y="52" fill="{BLUE}" font-size="12.2" font-weight="700">2. Dual Protection (Codes + Masks)</text>
  <text x="260" y="69" fill="{BODY}" font-size="11.6">Held <tspan font-family="{FONT_SERIF}" font-style="italic" font-weight="700">M</tspan><tspan dy="2" font-size="8.2">old</tspan><tspan dy="-2"> vs. free </tspan><tspan font-family="{FONT_SERIF}" font-style="italic" font-weight="700">C</tspan> ∖ <tspan font-family="{FONT_SERIF}" font-style="italic" font-weight="700">M</tspan><tspan dy="2" font-size="8.2">old</tspan><tspan dy="-2">:</tspan></text>""")

    for ci in range(6):
        cx = 260 + ci * 35.8
        if ci == 2:
            fill, bcol, tcol, dash = BLUE, INK, "#FFFFFF", ""
        elif ci == 4:
            fill, bcol, tcol, dash = TEAL, TEAL, "#FFFFFF", ' stroke-dasharray="3 2"'
        else:
            fill, bcol, tcol, dash = "#FFFFFF", BODY, BODY, ""
        out.append(f'<rect x="{cx:.1f}" y="76" width="30.5" height="21" fill="{fill}" stroke="{bcol}" stroke-width="{"1.5" if ci==2 else "1.0"}"{dash}/>')
        out.append(f'<text x="{cx + 15.2:.1f}" y="90.5" text-anchor="middle" fill="{tcol}" font-family="{FONT_SERIF}" font-style="italic" font-size="12.2" font-weight="700">c<tspan dy="2" font-size="8.4">{ci+1}</tspan></text>')

    out.append(f"""
  <line x1="367" y1="98" x2="367" y2="110" stroke="{BLUE}" stroke-width="1.6" marker-end="url(#arw-sb)"/>
  <text x="367" y="128" text-anchor="middle" fill="{INK}" font-size="11.6" font-weight="700">Codes: reuse <tspan font-family="{FONT_SERIF}" font-style="italic">M</tspan><tspan dy="2" font-size="8.2">old</tspan><tspan dy="-2"> iff loss ≤ 2 nats</tspan></text>
  <text x="367" y="146" text-anchor="middle" fill="{BLUE}" font-size="11.4" font-weight="700">Masks: keep <tspan font-family="{FONT_SERIF}" font-style="italic">m</tspan><tspan dy="2" font-size="8.2">φ</tspan><tspan dy="-2"> ≈ </tspan><tspan font-family="{FONT_SERIF}" font-style="italic">m</tspan><tspan dy="2" font-size="8.2">φ</tspan><tspan dy="0" font-size="7.4">old</tspan><tspan dy="-2"> on replay</tspan></text>

  <line x1="486" y1="96" x2="512" y2="96" stroke="{INK}" stroke-width="1.8" marker-end="url(#arw-s)"/>
  <text x="499" y="88" text-anchor="middle" fill="{INK}" font-family="{FONT_SERIF}" font-style="italic" font-size="13.5" font-weight="700">θ′</text>

  <!-- 3. Anchor Gate -->
  <rect x="516" y="33" width="242" height="126" fill="#FFFFFF" stroke="{INK}" stroke-width="1.3" stroke-dasharray="5 3"/>
  <text x="528" y="52" fill="{INK}" font-size="12.6" font-weight="700">3. Anchor Acceptance Gate</text>

  <rect x="526" y="62" width="84" height="64" fill="{TINT}" stroke="{RULE}" stroke-width="1.0"/>
  <text x="568" y="81" text-anchor="middle" fill="{INK}" font-size="11.8" font-weight="700">Held-out</text>
  <text x="568" y="98" text-anchor="middle" fill="{INK}" font-size="11.8" font-weight="700">prior rules</text>
  <text x="568" y="115" text-anchor="middle" fill="{BLUE}" font-size="11.6" font-weight="700">vs. anchor</text>

  <path d="M 610 82 L 626 82 L 626 76 L 642 76" fill="none" stroke="{BLUE}" stroke-width="1.7" marker-end="url(#arw-sb)"/>
  <rect x="646" y="61" width="102" height="30" fill="{BLUE_TINT}" stroke="{BLUE}" stroke-width="1.2"/>
  <text x="697" y="80" text-anchor="middle" fill="{BLUE}" font-size="12.0" font-weight="700">Pass ✓ Keep θ′</text>

  <path d="M 610 107 L 626 107 L 626 113 L 642 113" fill="none" stroke="{RED}" stroke-width="1.7" stroke-dasharray="4 2" marker-end="url(#arw-sr)"/>
  <rect x="646" y="98" width="102" height="30" fill="#FAF1F0" stroke="{RED}" stroke-width="1.2"/>
  <text x="697" y="117" text-anchor="middle" fill="{RED}" font-size="12.0" font-weight="700">Fail ✗ Revert θ</text>

  <text x="637" y="148" text-anchor="middle" fill="{INK}" font-family="{FONT_SERIF}" font-size="12.8" font-weight="700">Acc(<tspan font-style="italic">θ′</tspan>) ≥ Acc<tspan dy="2" font-size="8.6">anchor</tspan><tspan dy="-2"> − </tspan><tspan font-style="italic">δ</tspan></text>
</svg>""")
    return "".join(out)


def svg_continual_v11() -> str:
    """Section 3 high-contrast 2-panel charts (direct visual match to Table 2)."""
    parts = []
    ax0, ax1, ay0, ay1 = 48, 376, 48, 178
    def ay(v: float) -> float: return ay1 - (v / 114.0) * (ay1 - ay0)

    parts.append(f'<text x="2" y="16" fill="{INK}" font-size="13.2" font-weight="700">(a) 4-stage sequential (all CL rows on SAME NEO)</text>')
    parts.append(f'<rect x="{ax0}" y="26" width="10" height="10" fill="{BLUE}"/><text x="{ax0+13}" y="35" fill="{INK}" font-size="10.8" font-weight="700">NEO+Ours</text>')
    parts.append(f'<rect x="{ax0+78}" y="26" width="10" height="10" fill="{BLUE_MID}"/><text x="{ax0+91}" y="35" fill="{BODY}" font-size="10.8">NEO+DER++</text>')
    parts.append(f'<rect x="{ax0+164}" y="26" width="10" height="10" fill="{GRAY_DARK}"/><text x="{ax0+177}" y="35" fill="{BODY}" font-size="10.8">NEO+Base</text>')
    parts.append(f'<rect x="{ax0+242}" y="26" width="10" height="10" fill="{RED}"/><text x="{ax0+255}" y="35" fill="{RED}" font-size="10.8" font-weight="700">Fail</text>')

    for tick in (0, 50, 100):
        yy = ay(tick)
        parts.append(f'<line x1="{ax0}" y1="{yy:.1f}" x2="{ax1}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="0.9"/>')
        parts.append(f'<text x="{ax0-7}" y="{yy+4:.1f}" text-anchor="end" fill="{MUTED}" font-size="11.4">{tick}%</text>')

    bars = [
        ("MLC\njoint*", 0.7, RED, "0.7%"),
        ("NEO\n+EWC", 0.3, RED, "0.3%"),
        ("NEO\n+Replay", 75.3, GRAY_BAR, "75.3"),
        ("NEO\n+Freeze", 82.5, GRAY_DARK, "82.5"),
        ("NEO\n+DER++", 94.6, BLUE_MID, "94.6"),
        ("Ours\nK=16", 97.7, BLUE, "97.7"),
        ("Ours\nK=12", 98.1, BLUE, "98.1"),
    ]
    for i, (lbl, val, col, vtxt) in enumerate(bars):
        cx = ax0 + 25 + i * 46.2
        h = max(3.5, (val / 114.0) * (ay1 - ay0))
        parts.append(f'<rect x="{cx - 16:.1f}" y="{ay1 - h:.1f}" width="32" height="{h:.1f}" fill="{col}"/>')
        parts.append(f'<text x="{cx:.1f}" y="{ay1 - h - 4.5:.1f}" text-anchor="middle" fill="{col if col!=GRAY_BAR else BODY}" font-size="11.0" font-weight="700">{vtxt}</text>')
        for li, line in enumerate(lbl.split("\n")):
            parts.append(f'<text x="{cx:.1f}" y="{ay1 + 15 + li*13.0}" text-anchor="middle" fill="{INK if li==0 else MUTED}" font-size="10.2" font-weight="{"700" if (col==BLUE and li==0) else "400"}">{line}</text>')

    parts.append(f'<text x="2" y="220" fill="{MUTED}" font-size="10.5">*Non-NEO MLC joint upper bound (0.68%); NEO+No replay: 0.0%.</text>')
    parts.append(f'<line x1="{ax0}" y1="{ay0}" x2="{ax0}" y2="{ay1}" stroke="{INK}" stroke-width="1.3"/>')
    parts.append(f'<line x1="{ax0}" y1="{ay1}" x2="{ax1}" y2="{ay1}" stroke="{INK}" stroke-width="1.3"/>')

    # Panel (b): Controlled Grid World
    m = ROUNDS["mean"]
    seeds = ROUNDS["seeds"]
    bx0, bx1, by0, by1 = 434, 696, 48, 178
    def bx(i: int) -> float: return bx0 + i * (bx1 - bx0) / 3
    def by(v: float) -> float: return by1 - v * (by1 - by0)

    parts.append(f'<text x="394" y="16" fill="{INK}" font-size="13.2" font-weight="700">(b) Controlled grid world (3 seeds, 28 new)</text>')
    parts.append(f'<line x1="394" y1="30" x2="412" y2="30" stroke="{GRAY_DARK}" stroke-width="2.4"/><text x="417" y="34" fill="{BODY}" font-size="11.2">Known 24</text>')
    parts.append(f'<line x1="494" y1="30" x2="512" y2="30" stroke="{BLUE}" stroke-width="3.0"/><text x="517" y="34" fill="{INK}" font-size="11.2" font-weight="700">All 28 new</text>')
    parts.append(f'<line x1="598" y1="30" x2="616" y2="30" stroke="{BLUE_MID}" stroke-width="2.2" stroke-dasharray="5 3"/><text x="621" y="34" fill="{BODY}" font-size="11.2">New op</text>')

    for tick in (0.0, 0.5, 1.0):
        yy = by(tick)
        parts.append(f'<line x1="{bx0}" y1="{yy:.1f}" x2="{bx1}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="0.9"/>')
        parts.append(f'<text x="{bx0-7}" y="{yy+4:.1f}" text-anchor="end" fill="{MUTED}" font-size="11.4">{int(tick*100)}%</text>')
    for i in range(4):
        xx = bx(i)
        parts.append(f'<line x1="{xx:.1f}" y1="{by1}" x2="{xx:.1f}" y2="{by1+5}" stroke="{INK}" stroke-width="1.2"/>')
        parts.append(f'<text x="{xx:.1f}" y="{by1+18}" text-anchor="middle" fill="{INK}" font-size="11.6">{i}</text>')

    for sdata in seeds.values():
        pts = " ".join(f"{bx(i):.1f},{by(sdata[i]['all new primitives']):.1f}" for i in range(4))
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{BLUE}" stroke-width="1.2" opacity="0.25"/>')

    for key, col, sw, dash in (
        ("known 24", GRAY_DARK, 2.4, ""),
        ("all new primitives", BLUE, 3.2, ""),
        ("needing a new computation", BLUE_MID, 2.2, ' stroke-dasharray="6 3"'),
    ):
        vals = m[key]
        pts = " ".join(f"{bx(i):.1f},{by(vals[i]):.1f}" for i in range(4))
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{sw}"{dash}/>')
        for i, v in enumerate(vals):
            parts.append(f'<circle cx="{bx(i):.1f}" cy="{by(v):.1f}" r="3.8" fill="{col}" stroke="#FFFFFF" stroke-width="1.0"/>')

    parts.append(f'<text x="{bx(3)+8:.1f}" y="{by(0.995)+4:.1f}" fill="{GRAY_DARK}" font-size="12.0" font-weight="700">99.5%</text>')
    parts.append(f'<text x="{bx(3)+8:.1f}" y="{by(0.85)+4:.1f}" fill="{BLUE}" font-size="12.4" font-weight="700">85.0%</text>')
    parts.append(f'<text x="{bx(3)+8:.1f}" y="{by(0.658)+4:.1f}" fill="{BLUE_MID}" font-size="12.0" font-weight="700">65.8%</text>')
    parts.append(f'<text x="{bx(0)+8:.1f}" y="{by(0.505)+15:.1f}" fill="{BLUE}" font-size="12.0" font-weight="700">50.5%</text>')
    parts.append(f'<text x="{bx(1)+4:.1f}" y="{by(0.824)+17:.1f}" fill="{BLUE}" font-size="12.0" font-weight="700">82.4%</text>')

    arw_g = f'<tspan font-family="{FONT_SERIF}" font-size="13.0">→</tspan>'
    parts.append(f'<text x="{(bx0+bx1)/2:.1f}" y="{by(0.11):.1f}" text-anchor="middle" fill="{INK}" font-size="11.8" font-weight="700">New wake codes: 150 {arw_g} 33 (−78%)</text>')
    parts.append(f'<text x="{(bx0+bx1)/2:.1f}" y="{by1+34}" text-anchor="middle" fill="{MUTED}" font-size="11.2">Sleeps completed before wake</text>')

    parts.append(f'<line x1="{bx0}" y1="{by0}" x2="{bx0}" y2="{by1}" stroke="{INK}" stroke-width="1.3"/>')
    parts.append(f'<line x1="{bx0}" y1="{by1}" x2="{bx1}" y2="{by1}" stroke="{INK}" stroke-width="1.3"/>')
    return f'<svg viewBox="0 0 760 226" xmlns="http://www.w3.org/2000/svg" font-family="{FONT_SANS}">{"".join(parts)}</svg>'


def svg_arc_pure_v11() -> str:
    """Section 4 2-panel chart: (a) ARC-AGI-1 grid-only vs typed-state neural chain, (b) Deep thinking search."""
    parts = []
    # Panel (a): ARC-AGI-1 (400 train tasks)
    ax0, ax1, ay0, ay1 = 48, 376, 48, 178
    def ay(v: float) -> float: return ay1 - (v / 56.0) * (ay1 - ay0)

    parts.append(f'<text x="2" y="16" fill="{INK}" font-size="13.2" font-weight="700">(a) State wall broken (400 ARC train): count vs. neural</text>')
    parts.append(f'<rect x="{ax0}" y="26" width="10" height="10" fill="{GRAY_BAR}"/><text x="{ax0+14}" y="35" fill="{BODY}" font-size="11.0">Counted share</text>')
    parts.append(f'<rect x="{ax0+104}" y="26" width="10" height="10" fill="{BLUE}"/><text x="{ax0+118}" y="35" fill="{INK}" font-size="11.0" font-weight="700">Typed neural chain (actual)</text>')

    for tick in (0, 20, 40):
        yy = ay(tick)
        parts.append(f'<line x1="{ax0}" y1="{yy:.1f}" x2="{ax1}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="0.9"/>')
        parts.append(f'<text x="{ax0-7}" y="{yy+4:.1f}" text-anchor="end" fill="{MUTED}" font-size="11.4">{tick}%</text>')

    abars = [
        ("Grid-only\ncount", 9.8, GRAY_BAR, "9.8%"),
        ("+Mask/Val\n(66/400)", 16.5, BLUE_MID, "16.5%"),
        ("+Obj. loop\n(89/400)", 22.3, BLUE, "22.3%"),
        ("≤12 steps\n+macros", 24.5, GRAY_DARK, "24.5%"),
        ("Loops\nunbound", 48.0, GRAY_DARK, "48.0%"),
    ]
    for i, (lbl, val, col, vtxt) in enumerate(abars):
        cx = ax0 + 34 + i * 64.5
        h = (val / 56.0) * (ay1 - ay0)
        parts.append(f'<rect x="{cx - 21:.1f}" y="{ay1 - h:.1f}" width="42" height="{h:.1f}" fill="{col}"/>')
        parts.append(f'<text x="{cx:.1f}" y="{ay1 - h - 5:.1f}" text-anchor="middle" fill="{col if col not in (GRAY_BAR, GRAY_DARK) else INK}" font-size="11.8" font-weight="700">{vtxt}</text>')
        for li, line in enumerate(lbl.split("\n")):
            parts.append(f'<text x="{cx:.1f}" y="{ay1 + 15 + li*13.5}" text-anchor="middle" fill="{BLUE if (i==2 and li==0) else (INK if li==0 else MUTED)}" font-size="10.8" font-weight="{"700" if li==0 else "400"}">{line}</text>')

    parts.append(f'<line x1="{ax0}" y1="{ay0}" x2="{ax0}" y2="{ay1}" stroke="{INK}" stroke-width="1.3"/>')
    parts.append(f'<line x1="{ax0}" y1="{ay1}" x2="{ax1}" y2="{ay1}" stroke="{INK}" stroke-width="1.3"/>')

    # Panel (b): Deep Thinking Search (20-rule K=32, frozen grid-only Executor)
    bx0, bx1, by0, by1 = 434, 754, 48, 178
    def by(v: float) -> float: return by1 - (v / 112.0) * (by1 - by0)

    parts.append(f'<text x="394" y="16" fill="{INK}" font-size="13.2" font-weight="700">(b) Depth wall broken (20-rule testbed; 1,024 vs. 4,096)</text>')
    parts.append(f'<rect x="394" y="26" width="10" height="10" fill="{RED}"/><text x="408" y="35" fill="{RED}" font-size="10.6">Blind (1,024)</text>')
    parts.append(f'<rect x="478" y="26" width="10" height="10" fill="{GRAY_BAR}"/><text x="492" y="35" fill="{BODY}" font-size="10.6">Diff-beam (4,096)</text>')
    parts.append(f'<rect x="590" y="26" width="10" height="10" fill="{BLUE}"/><text x="604" y="35" fill="{INK}" font-size="10.6" font-weight="700">Thinking (1,024)</text>')

    for tick in (0, 50, 100):
        yy = by(tick)
        parts.append(f'<line x1="{bx0}" y1="{yy:.1f}" x2="{bx1}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="0.9"/>')
        parts.append(f'<text x="{bx0-7}" y="{yy+4:.1f}" text-anchor="end" fill="{MUTED}" font-size="11.4">{tick}%</text>')

    groups = [
        (488, "L = 4", (52, 76, 96)),
        (594, "L = 6", (1, 27, 61)),
        (700, "L = 8", (0, 8, 31)),
    ]
    for gcx, glbl, (v_bl, v_df, v_th) in groups:
        for off, val, col in ((-28, v_bl, RED), (0, v_df, GRAY_BAR), (28, v_th, BLUE)):
            h = max(3.0, (val / 112.0) * (by1 - by0))
            parts.append(f'<rect x="{gcx + off - 11:.1f}" y="{by1 - h:.1f}" width="22" height="{h:.1f}" fill="{col}"/>')
            parts.append(f'<text x="{gcx + off:.1f}" y="{by1 - h - 4:.1f}" text-anchor="middle" fill="{col if col!=GRAY_BAR else BODY}" font-size="11.2" font-weight="700">{val}%</text>')
        parts.append(f'<text x="{gcx}" y="{by1 + 16}" text-anchor="middle" fill="{INK}" font-size="11.8" font-weight="700">{glbl}</text>')

    parts.append(f'<text x="394" y="{by1 + 31}" fill="{MUTED}" font-size="10.2">Round 2 peak L=8: 35% (22 exact 8-step); 64 calls: 14% &gt; 4,096 beam.</text>')
    parts.append(f'<line x1="{bx0}" y1="{by0}" x2="{bx0}" y2="{by1}" stroke="{INK}" stroke-width="1.3"/>')
    parts.append(f'<line x1="{bx0}" y1="{by1}" x2="{bx1}" y2="{by1}" stroke="{INK}" stroke-width="1.3"/>')
    return f'<svg viewBox="0 0 760 218" xmlns="http://www.w3.org/2000/svg" font-family="{FONT_SANS}">{"".join(parts)}</svg>'


def build_html() -> str:
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Theories That Accumulate - KAIST MLML</title>
<style>
@page {{ size: 841mm 1189mm; margin: 0; }}
* {{ box-sizing: border-box; margin: 0; padding: 0; border-radius: 0; }}
html, body {{ width: 841mm; height: 1189mm; background: #FFFFFF; overflow: hidden; }}
body {{
  font-family: {FONT_SANS};
  color: {INK};
  -webkit-font-smoothing: antialiased;
}}

.sheet {{
  width: 841mm;
  height: 1189mm;
  display: flex;
  flex-direction: column;
  background: #FFFFFF;
  border-top: 6mm solid {BLUE};
}}

/* ============ HEADER ============ */
header {{
  padding: 10.5mm 24mm 7.8mm;
  border-bottom: 1.4mm solid {INK};
  display: grid;
  grid-template-columns: 1fr auto;
  gap: 14mm;
  align-items: center;
}}
h1 {{
  font-family: {FONT_SERIF};
  font-size: 27.6mm;
  font-weight: 700;
  line-height: 1.03;
  letter-spacing: -0.3mm;
  color: {INK};
  margin-bottom: 2.8mm;
}}
.authors {{
  font-size: 9.6mm;
  color: {INK};
}}
.authors b {{ font-weight: 700; }}
.authors span {{ color: {MUTED}; margin-left: 3.5mm; }}

.inst-block {{
  display: flex;
  align-items: center;
  padding-left: 10mm;
  border-left: 0.45mm solid {RULE};
}}
.kaist-group {{
  display: flex;
  align-items: center;
  gap: 5.5mm;
}}
.kaist-seal {{
  width: 39mm;
  height: 39mm;
  display: block;
}}
.lab-meta {{
  display: flex;
  flex-direction: column;
  gap: 1.4mm;
}}
.lab-meta .lab-name {{
  font-family: {FONT_SERIF};
  font-size: 13.0mm;
  font-weight: 700;
  color: {BLUE};
  line-height: 1.02;
  white-space: nowrap;
}}
.lab-meta .lab-sub {{
  font-size: 7.6mm;
  color: {BODY};
  line-height: 1.26;
  white-space: nowrap;
}}

/* ============ MAIN BODY ============ */
.main {{
  flex: 1;
  padding: 7.5mm 24mm 6.0mm;
  display: flex;
  flex-direction: column;
  gap: 7.5mm;
  min-height: 0;
}}

/* ============ EDITORIAL THESIS LEDE (PURE PAPER, ULTRA SCANNABLE) ============ */
.thesis-band {{
  display: flex;
  flex-direction: column;
  gap: 5.0mm;
  padding-bottom: 5.8mm;
  border-bottom: 0.6mm solid {INK};
}}
.thesis-lede {{
  font-family: {FONT_SERIF};
  font-size: 12.6mm;
  line-height: 1.28;
  color: {INK};
}}
.thesis-lede b {{
  color: {BLUE};
  font-weight: 700;
}}

.hero-strip {{
  display: grid;
  grid-template-columns: 1fr 0.4mm 1fr 0.4mm 1fr;
  gap: 8mm;
  align-items: start;
  padding-top: 4.5mm;
  border-top: 0.35mm solid {RULE};
}}
.hero-vrule {{
  background: {RULE};
  width: 0.4mm;
  height: 25mm;
}}
.hero-item {{
  display: flex;
  flex-direction: column;
  gap: 1.2mm;
}}
.hero-top {{
  display: flex;
  align-items: baseline;
  gap: 3.2mm;
}}
.hero-num {{
  font-family: {FONT_SERIF};
  font-size: 22.0mm;
  font-weight: 700;
  color: {BLUE};
  line-height: 0.92;
}}
.hero-vs {{
  font-size: 8.8mm;
  font-weight: 700;
  color: {BODY};
}}
.hero-vs.fail {{ color: {RED}; }}
.hero-desc {{
  font-size: 8.4mm;
  color: {BODY};
  line-height: 1.28;
}}
.hero-desc b {{ color: {INK}; }}

/* ============ TWO-COLUMN SWISS GRID ============ */
.cols {{
  display: grid;
  grid-template-columns: 1fr 0.4mm 1fr;
  gap: 12mm;
  flex: 1;
  min-height: 0;
}}
.gutter-rule {{
  background: {RULE};
  width: 0.4mm;
  height: 100%;
}}
.col {{
  display: flex;
  flex-direction: column;
  justify-content: flex-start;
  gap: 8.5mm;
  min-width: 0;
  min-height: 0;
}}
.col.right {{
  gap: 4.8mm;
}}

/* ============ SECTIONS (HIGH-CONTRAST HEADERS) ============ */
section.sec {{
  display: flex;
  flex-direction: column;
  gap: 3.4mm;
}}
.col.left section.sec {{
  gap: 3.8mm;
}}
.col.right section.sec {{
  gap: 2.5mm;
}}
.sec-head {{
  border-top: 1.35mm solid {INK};
  padding-top: 2.2mm;
  padding-bottom: 1.4mm;
  border-bottom: 0.35mm solid {RULE};
  display: flex;
  align-items: baseline;
  gap: 3.0mm;
}}
.sec-num {{
  font-family: {FONT_SERIF};
  font-size: 13.0mm;
  font-weight: 700;
  color: {BLUE};
  white-space: nowrap;
}}
.sec-head h2 {{
  font-family: {FONT_SERIF};
  font-size: 12.4mm;
  font-weight: 700;
  color: {INK};
  letter-spacing: -0.1mm;
  line-height: 1.12;
}}
.claim-lead {{
  font-size: 8.6mm;
  line-height: 1.30;
  color: {BODY};
  padding: 0.2mm 0 1.6mm;
  border-bottom: 0.3mm solid {RULE};
}}
.claim-lead .ctag {{
  color: {BLUE};
  font-weight: 700;
  font-size: 7.4mm;
  letter-spacing: 0.2mm;
  text-transform: uppercase;
  margin-right: 2.0mm;
}}
.claim-lead b {{ color: {INK}; font-weight: 700; }}
.claim-lead .hi {{ color: {BLUE}; font-weight: 700; }}
.claim-lead .bad {{ color: {RED}; font-weight: 700; }}

.svg-wrap svg {{
  width: 100%;
  height: auto;
  display: block;
}}

/* ============ WHISPER-TINT DISPLAY EQUATIONS (ZERO SIDE-BARS!) ============ */
.eq-list {{
  background: {TINT};
  display: flex;
  flex-direction: column;
  gap: 2.2mm;
  padding: 2.8mm 4.0mm;
  border-top: 0.35mm solid {RULE};
  border-bottom: 0.35mm solid {RULE};
}}
.eq-line {{
  display: grid;
  grid-template-columns: 50mm 1fr auto;
  gap: 3.2mm;
  align-items: baseline;
}}
.eq-line.wide {{
  grid-template-columns: 54mm 1fr auto;
}}
.eq-name {{
  font-size: 7.9mm;
  font-weight: 700;
  color: {INK};
}}
.eq-expr {{
  font-family: {FONT_SERIF};
  font-size: 8.9mm;
  color: {INK};
  line-height: 1.24;
}}
.eq-expr i {{ font-style: italic; }}
.eq-sub {{
  display: block;
  font-family: {FONT_SANS};
  font-size: 7.1mm;
  color: {MUTED};
  margin-top: 0.35mm;
}}
.eq-tag {{
  font-family: {FONT_SERIF};
  font-size: 8.2mm;
  color: {MUTED};
  white-space: nowrap;
}}

/* ============ CLASSIC BOOKTABS TABLES (HIGH LEGIBILITY) ============ */
.table-cap {{
  font-size: 8.1mm;
  color: {INK};
  margin-bottom: -1.4mm;
}}
.table-cap b {{ font-weight: 700; }}
table.booktabs {{
  width: 100%;
  border-collapse: collapse;
  font-size: 7.6mm;
  line-height: 1.26;
  border-top: 0.65mm solid {INK};
  border-bottom: 0.65mm solid {INK};
}}
table.booktabs th {{
  text-align: left;
  padding: 2.4mm 2.0mm;
  font-weight: 700;
  color: {INK};
  border-bottom: 0.4mm solid {INK};
  white-space: nowrap;
}}
table.booktabs th.num, table.booktabs td.num {{
  text-align: right;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}}
table.booktabs td {{
  padding: 2.2mm 2.0mm;
  color: {BODY};
}}
.col.left table.booktabs th {{
  padding: 2.3mm 1.9mm;
}}
.col.left table.booktabs td {{
  padding: 2.1mm 1.9mm;
}}
.col.right table.booktabs th {{
  padding: 1.7mm 1.7mm;
}}
.col.right table.booktabs td {{
  padding: 1.5mm 1.7mm;
}}
table.booktabs tr.ours td {{
  background: {BLUE_TINT};
  color: {INK};
  font-weight: 700;
}}
table.booktabs tr.ours td.hi {{
  color: {BLUE};
}}
table.booktabs tr.fail td.fail {{
  color: {RED};
  font-weight: 700;
}}
table.booktabs tr.sep td {{
  border-top: 0.35mm solid {RULE};
}}

/* ============ SCANNABLE SHORT BULLETS (ZERO WALLS OF TEXT!) ============ */
ul.pts {{
  list-style: none;
  display: flex;
  flex-direction: column;
  gap: 3.4mm;
}}
ul.pts li {{
  font-size: 9.0mm;
  line-height: 1.40;
  color: {BODY};
  padding-left: 5.2mm;
  position: relative;
}}
ul.pts li::before {{
  content: "";
  position: absolute;
  left: 0;
  top: 3.4mm;
  width: 2.2mm;
  height: 2.2mm;
  background: {BLUE};
}}
ul.pts li b {{ color: {INK}; font-weight: 700; }}
ul.pts li .hi {{ color: {BLUE}; font-weight: 700; }}
ul.pts li .bad {{ color: {RED}; font-weight: 700; }}

.metric-line {{
  display: grid;
  grid-template-columns: 1fr 0.35mm 1fr 0.35mm 1fr;
  gap: 5.0mm;
  padding: 3.0mm 0;
  border-top: 0.4mm solid {RULE};
  border-bottom: 0.4mm solid {RULE};
  align-items: start;
}}
.metric-sep {{
  background: {RULE};
  width: 0.35mm;
  height: 100%;
}}
.m-val {{
  font-family: {FONT_SERIF};
  font-size: 11.6mm;
  font-weight: 700;
  color: {BLUE};
  line-height: 1.06;
  margin-bottom: 0.8mm;
}}
.m-val.bad {{ color: {RED}; }}
.m-val.ink {{ color: {INK}; }}
.m-lbl {{
  font-size: 7.7mm;
  color: {BODY};
  line-height: 1.28;
}}
.m-lbl b {{ color: {INK}; }}

.col.right .metric-line {{
  padding: 2.2mm 0;
}}
ol.concl {{
  list-style: none;
  display: flex;
  flex-direction: column;
  gap: 2.3mm;
}}
ol.concl li {{
  display: grid;
  grid-template-columns: 7.2mm 1fr;
  gap: 2.0mm;
  font-size: 8.7mm;
  line-height: 1.34;
  color: {BODY};
}}
ol.concl li .num {{
  font-family: {FONT_SERIF};
  font-weight: 700;
  color: {BLUE};
  font-size: 9.6mm;
}}
ol.concl li b {{ color: {INK}; }}

.note-line {{
  font-size: 7.1mm;
  color: {MUTED};
  line-height: 1.34;
}}
.note-line b {{ color: {BODY}; }}

/* ============ FOOTER (>=18pt) ============ */
footer {{
  margin: 0 24mm 6.2mm;
  padding-top: 2.6mm;
  border-top: 0.6mm solid {INK};
  display: flex;
  flex-direction: column;
  gap: 1.3mm;
  font-size: 6.6mm;
  color: {BODY};
}}
.foot-row {{
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 8mm;
}}
footer b {{ color: {INK}; }}
.ack-accent {{ color: {BLUE}; font-weight: 700; }}
</style>
</head>
<body>
<div class="sheet">

<!-- ==================== HEADER ==================== -->
<header>
  <div>
    <h1>Theories that accumulate: composable primitives in wake-sleep world models</h1>
    <div class="authors"><b>Daehan Won, Minjun Jee</b> <span>MLML, KAIST</span></div>
  </div>
  <div class="inst-block">
    <div class="kaist-group">
      <img class="kaist-seal" src="data:image/svg+xml;base64,{KAIST_B64}" alt="KAIST">
      <div class="lab-meta">
        <div class="lab-name">MLML</div>
        <div class="lab-sub">KAIST<br>Daejeon, Korea</div>
      </div>
    </div>
  </div>
</header>

<div class="main">

<!-- ==================== EDITORIAL THESIS LEDE ==================== -->
<div class="thesis-band">
  <p class="thesis-lede">
    Standard models memorize transitions (LLMs ≤2.7%; 8.15M COGITAO E2E 0.0%) or retrain billions of weights per task.
    Building on wake-sleep world models (NEO [1]: frozen program search while <b>awake</b>, updates during <b>sleep</b>), we introduce <b>execution-selected Hard-EM</b>, a <b>strict grid-only rollout with learned selection</b>, <b>replay mask keeping &amp; anchor gating</b> against compositional forgetting, and a <b>typed-state &amp; thinking-programmer</b> architecture for ARC-AGI.
  </p>
  <div class="hero-strip">
    <div class="hero-item">
      <div class="hero-top"><span class="hero-num">98.3%</span><span class="hero-vs fail">vs. 0.7% MLC (1-rule)</span></div>
      <div class="hero-desc"><b>Joint training:</b> Learned selector on C-ARC (full MLC 86.7%; hand-cut <b>98.7%</b>; COGITAO <b>81.5%</b> vs. 0.0% 8.15M E2E)</div>
    </div>
    <div class="hero-vrule"></div>
    <div class="hero-item">
      <div class="hero-top"><span class="hero-num">97.7%</span><span class="hero-vs">vs. 0.3% EWC · 94.6% DER++</span></div>
      <div class="hero-desc"><b>Sequential 4-stage:</b> Same NEO (<b>K=12: 98.1%</b>; 1.4-pt spread vs. NEO+DER++ 10-pt spread; non-NEO MLC: <b>0.68%</b>)</div>
    </div>
    <div class="hero-vrule"></div>
    <div class="hero-item">
      <div class="hero-top"><span class="hero-num">22.3%</span><span class="hero-vs">vs. 9.8% grid-only</span></div>
      <div class="hero-desc"><b>Scaling to ARC-AGI:</b> Typed-state neural chain hits <b>89/400</b> (<b>82</b> test); thinking search hits <b>61% / 31–35%</b> at L=6, 8</div>
    </div>
  </div>
</div>

<!-- ==================== TWO-COLUMN SWISS BODY ==================== -->
<div class="cols">

  <!-- ========== LEFT COLUMN ========== -->
  <div class="col left">

    <!-- SECTION 1 -->
    <section class="sec">
      <div class="sec-head"><span class="sec-num">1.</span><h2>Execution-selected Hard-EM &amp; grid-only rollout</h2></div>
      <p class="claim-lead"><span class="ctag">Key idea</span>Keep weights <b>frozen while awake</b> (shortest verified program search over discrete codes) and update primitives only during <b>sleep</b> via execution-selected Hard-EM and a strict grid-only state bottleneck.</p>
      <div class="svg-wrap">{svg_task_and_awake_v11()}</div>
      <div class="eq-list">
        <div class="eq-line">
          <div class="eq-name">Hard-EM (E/M-step)</div>
          <div class="eq-expr"><i>k</i>* = argmin<sub><i>k</i> ∈ 𝒞</sub> ∑<sub><i>i</i></sub> ℒ<sub>CE</sub>(<i>f</i><sub><i>θ</i></sub>(<i>x̃</i><sub><i>i</i></sub>, <i>k</i>), <i>y</i><sub><i>i</i></sub>) + <i>α</i>(<i>u</i><sub><i>k</i></sub><i>K</i> − 1) − <i>b</i><sub><i>k</i></sub> <span class="eq-sub">Replaces VQ encoder assignment: picks code by execution loss + usage price − dead-code bonus; M-step trains <i>f</i><sub><i>θ</i></sub> on <i>k</i>*.</span></div>
          <div class="eq-tag">(1)</div>
        </div>
        <div class="eq-line">
          <div class="eq-name">Markov rollout</div>
          <div class="eq-expr"><i>ĝ</i><sub><i>t</i>+1</sub> = argmax <i>f</i><sub><i>θ</i></sub>(<i>ĝ</i><sub><i>t</i></sub>, <i>c</i><sub><i>t</i></sub>), &nbsp;<i>ĝ</i><sub>0</sub> = <i>x̃</i> <span class="eq-sub">Blocks <i>x</i><sub>0</sub> on COGITAO &amp; learned selector to stop shortcut re-reading.</span></div>
          <div class="eq-tag">(2)</div>
        </div>
        <div class="eq-line">
          <div class="eq-name">Zero-rule selector</div>
          <div class="eq-expr"><i>m</i> = <i>σ</i>(<i>s</i><sub><i>φ</i></sub>(<i>x</i>, &#123;<i>x</i><sub><i>j</i></sub>&#125;)), &nbsp;<i>x̃</i> = <i>m</i> ⊙ <i>x</i>, &nbsp;ℒ = ℒ<sub>CE</sub>(<i>ŷ</i>, <i>y</i>) + <i>λ</i>‖<i>m</i>‖<sub>1</sub> <span class="eq-sub"><i>λ</i> = 0.02; isolates active objects with zero rules or mask labels.</span></div>
          <div class="eq-tag">(3)</div>
        </div>
        <div class="eq-line">
          <div class="eq-name">Frozen wake search</div>
          <div class="eq-expr"><i>p</i>* = argmin<sub><i>p</i> ∈ 𝒞<sup>≤<i>L</i></sup></sub> |<i>p</i>| &nbsp;s.t.&nbsp; <i>F</i><sub><i>θ</i></sub>(<i>x̃</i><sub><i>i</i></sub>, <i>p</i>) = <i>y</i><sub><i>i</i></sub> &nbsp;∀<i>i</i> <span class="eq-sub">Zero test-time weight updates; 1M Prior picks active rules per object.</span></div>
          <div class="eq-tag">(4)</div>
        </div>
      </div>
    </section>

    <!-- SECTION 2 -->
    <section class="sec">
      <div class="sec-head"><span class="sec-num">2.</span><h2>Joint training: blocking <i>x</i><sub>0</sub> enables zero-shot composition</h2></div>
      <p class="claim-lead"><span class="ctag">Joint result</span>Trained jointly (no forgetting), standard models fail unseen combos (<span class="bad">MLC 0.68%</span>, <span class="bad">8.15M E2E 0.0%</span>); blocking <i>x</i><sub>0</sub> lifts learned-selector NEO to <span class="hi">98.3%</span> and COGITAO to <span class="hi">81.5%</span>.</p>
      <div class="table-cap"><b>Table 1. Joint training (all rules at once; no forgetting)</b> — External models vs. NEO on C-ARC (4 splits, 8,546–9,983 test/split).</div>
      <table class="booktabs">
        <thead>
          <tr>
            <th>Model / Setting</th>
            <th class="num">Params</th>
            <th class="num">TTT</th>
            <th class="num">1860</th>
            <th class="num">1870</th>
            <th class="num">1880</th>
            <th class="num">1890</th>
            <th class="num">4-Avg</th>
            <th class="num">20-rule</th>
          </tr>
        </thead>
        <tbody>
          <tr class="fail">
            <td>GPT-4o / Gemini 2.0 / o3-mini [2]</td>
            <td class="num">—</td>
            <td class="num">No</td>
            <td class="num fail">≤2.7</td>
            <td class="num">—</td>
            <td class="num">—</td>
            <td class="num">—</td>
            <td class="num">—</td>
            <td class="num">—</td>
          </tr>
          <tr>
            <td>ARC Prize '24 [2]</td>
            <td class="num">8B</td>
            <td class="num">Yes</td>
            <td class="num">78.2</td>
            <td class="num">—</td>
            <td class="num">—</td>
            <td class="num">—</td>
            <td class="num">—</td>
            <td class="num">—</td>
          </tr>
          <tr class="fail">
            <td>ICLR 2026 MLC (1-rule data only, 3 seeds)</td>
            <td class="num">5.7M</td>
            <td class="num">No</td>
            <td class="num fail">0.68<sup>a</sup></td>
            <td class="num">—</td>
            <td class="num">—</td>
            <td class="num">—</td>
            <td class="num">—</td>
            <td class="num">—</td>
          </tr>
          <tr>
            <td>ICLR 2026 MLC (full 1+2-rule data) [2]</td>
            <td class="num">5.7M</td>
            <td class="num">No</td>
            <td class="num">78.3</td>
            <td class="num">—</td>
            <td class="num">—</td>
            <td class="num">—</td>
            <td class="num">86.7</td>
            <td class="num">88.1</td>
          </tr>
          <tr class="ours sep">
            <td>NEO + Prior (hand-cut, +<i>x</i><sub>0</sub>)</td>
            <td class="num">9.0M</td>
            <td class="num">No</td>
            <td class="num hi">97.9</td>
            <td class="num hi">99.8</td>
            <td class="num hi">99.4</td>
            <td class="num hi">97.7</td>
            <td class="num hi">98.7</td>
            <td class="num hi">97.4<sup>b</sup></td>
          </tr>
          <tr>
            <td>NEO compact + Prior (hand-cut, +<i>x</i><sub>0</sub>)</td>
            <td class="num">4.45M</td>
            <td class="num">No</td>
            <td class="num">97.7</td>
            <td class="num">—</td>
            <td class="num">—</td>
            <td class="num">—</td>
            <td class="num">—</td>
            <td class="num">—</td>
          </tr>
          <tr class="sep">
            <td>NEO learned selector (+<i>x</i><sub>0</sub> leak)</td>
            <td class="num">8.0M</td>
            <td class="num">No</td>
            <td class="num">84.6±5.9</td>
            <td class="num">85.4</td>
            <td class="num">97.5</td>
            <td class="num">64.6</td>
            <td class="num">83.0</td>
            <td class="num">—</td>
          </tr>
          <tr class="ours">
            <td>NEO learned selector (grid-only, 1-rule)</td>
            <td class="num">8.0M</td>
            <td class="num">No</td>
            <td class="num hi">97.7±0.6</td>
            <td class="num hi">99.2±0.1</td>
            <td class="num hi">99.5±0.1</td>
            <td class="num hi">96.9±0.2</td>
            <td class="num hi">98.3</td>
            <td class="num">—</td>
          </tr>
        </tbody>
      </table>
      <div class="svg-wrap">{svg_bottleneck_v11()}</div>
      <ul class="pts">
        <li><b>Same bottleneck on two benchmarks:</b> Blocking original input <i>x</i><sub>0</sub> lifts <b>COGITAO [3]</b> <span class="bad">16.6%</span>→<span class="hi">81.5%</span> (matched <b>8.15M E2E</b>: <span class="bad">0.0% / 0.3%</span> despite 99.9% seen; <b>0.96M NEO</b>: <b>56.0 / 71.3%</b> vs. ≤0.1 / ≤8.3%) and lifts learned-selector C-ARC <b>83.0%</b>→<span class="hi">98.3%</span> across all 4 splits (means <b>96.9–99.5%</b>; max std <b>0.6%</b> vs. <b>38.0%</b>).</li>
        <li><b>Zero-combo generalization &amp; grounding limit:</b> On 1-rule data, MLC reaches <b>96.6%</b> 1-rule val yet collapses to <span class="bad">0.68%</span> on unseen combos (vs. NEO <b>96.7%</b> / <b>97.6%</b> grid-only). Without single-rule indicators, COGITAO Setting 2 fails (<span class="bad">0.0%</span>) and unlabeled C-ARC splits rules by ambiguous 1–2 cell objects (<b>56.3–64.6%</b> val, 14–16 codes).</li>
      </ul>
      <p class="note-line"><b>Notes:</b> <sup>a</sup>MLC (60 ep, author 300-ep LR schedule, 3 seeds): 96.56% 1-rule val, 0.88 / 0.42 / 0.75% unseen 3-rule test (color 98.9%, shape/pos 1.7%). <sup>b</sup>20-rule K=32 (8.0M, no prior, +<i>x</i><sub>0</sub>), 3-seed test 97.39% (grid-only seed 0: 98.0%). COGITAO 8.15M E2E uses same AdaLN backbone without rollout (5 experiments/setting; Exp. 4: 100 test pairs).</p>
    </section>

  </div>

  <!-- VERTICAL HAIRLINE GUTTER -->
  <div class="gutter-rule"></div>

  <!-- ========== RIGHT COLUMN ========== -->
  <div class="col right">

    <!-- SECTION 3 -->
    <section class="sec">
      <div class="sec-head"><span class="sec-num">3.</span><h2>Continual learning: 4-stage sequential accumulation</h2></div>
      <p class="claim-lead"><span class="ctag">Continual result</span>On the <b>same NEO</b> in 4 stages (0 combos), Replay + Gate + Mask keep matches joint accuracy (<span class="hi">97.7% K=16</span>, <span class="hi">98.1% K=12</span>), beating EWC (<span class="bad">0.3%</span>) &amp; NEO+DER++ (94.6%).</p>
      <div class="svg-wrap">{svg_sleep_v11()}</div>
      <div class="eq-list">
        <div class="eq-line wide">
          <div class="eq-name">Replay mask keeping</div>
          <div class="eq-expr">ℒ<sub>mask</sub> = 𝔼<sub>replay</sub>[ CE(<i>m</i><sub><i>φ</i></sub>(<i>x</i>), sg(<i>m</i><sub><i>φ</i><sub>old</sub></sub>(<i>x</i>))) ] <span class="eq-sub"><i>λ</i><sub>mask</sub> = 1.0; stops shared selector drift on prior rules (Stage 4: 0–1/3 → 3/3 pass, 97.7–98.1%).</span></div>
          <div class="eq-tag">(5)</div>
        </div>
        <div class="eq-line wide">
          <div class="eq-name">Anchor gate</div>
          <div class="eq-expr">Accept <i>θ</i>′ &nbsp;iff&nbsp; Acc<sub>anchor</sub>(<i>θ</i>′) ≥ Acc<sub>anchor</sub>(<i>θ</i>) − <i>δ</i> <span class="eq-sub"><i>δ</i> = 2% on held-out prior rules; otherwise revert to <i>θ</i>.</span></div>
          <div class="eq-tag">(6)</div>
        </div>
        <div class="eq-line wide">
          <div class="eq-name">Code-slot guard</div>
          <div class="eq-expr"><i>k</i>*(<i>x</i>, <i>y</i>) ∈ ℳ<sub>old</sub> &nbsp;iff&nbsp; ℒ<sub>CE</sub>(<i>x</i>, <i>y</i>; <i>k</i>*) ≤ <i>τ</i>; &nbsp;else <i>k</i>* ∈ 𝒞 ∖ ℳ<sub>old</sub> <span class="eq-sub"><i>τ</i> = 2 nats/pair; aids hand-cut tight K=16 (94.3 vs. 81.0%), redundant once mask keeping is active.</span></div>
          <div class="eq-tag">(7)</div>
        </div>
      </div>
      <div class="svg-wrap">{svg_continual_v11()}</div>

      <div class="metric-line">
        <div>
          <div class="m-val">0.7% → 97.7%</div>
          <div class="m-lbl"><b>NEO vs. non-NEO:</b> MLC gets 0.68% even jointly; all Table 2 CL rows run on our NEO selector.</div>
        </div>
        <div class="metric-sep"></div>
        <div>
          <div class="m-val bad">1.4 vs. 10.0 pts</div>
          <div class="m-lbl"><b>Why Mask keep beats DER++:</b> DER++ distills logits only; fixing selector drift tightens every seed.</div>
        </div>
        <div class="metric-sep"></div>
        <div>
          <div class="m-val">98.1% at K=12</div>
          <div class="m-lbl"><b>No spare slots needed:</b> holds at K=12; 1-step intact (99–100%) can hide 2-step drift (12/12 runs).</div>
        </div>
      </div>

      <div class="table-cap"><b>Table 2. Sequential 4-stage training</b> (Shift+Grow→Mirror→Rotate→Color) — <b>All CL rows use the SAME NEO selector</b> (K=16, split 1860, 3 seeds).</div>
      <table class="booktabs">
        <thead>
          <tr>
            <th>Model &amp; Continual Method (3 seeds each)</th>
            <th class="num">Stage-4 Pass</th>
            <th class="num">3-Seed Range</th>
            <th class="num">Stage-4 Test</th>
          </tr>
        </thead>
        <tbody>
          <tr class="fail">
            <td>Baseline (non-NEO, joint 1-rule, no forgetting): MLC</td>
            <td class="num">—</td>
            <td class="num">0.4–0.9</td>
            <td class="num fail">0.68%</td>
          </tr>
          <tr class="fail sep">
            <td>NEO + No replay  /  NEO + EWC (no replay, λ=1e11)</td>
            <td class="num">—</td>
            <td class="num">0.0 · 0.0–0.7</td>
            <td class="num fail">0.0% · 0.3%</td>
          </tr>
          <tr>
            <td>NEO + Replay only (no gate, no mask keep)</td>
            <td class="num">—</td>
            <td class="num">51.4–88.7</td>
            <td class="num">75.3%</td>
          </tr>
          <tr>
            <td>NEO + Codebook freeze (replay, M<sub>old</sub> frozen)</td>
            <td class="num">—</td>
            <td class="num">80.5–85.9</td>
            <td class="num">82.5%</td>
          </tr>
          <tr>
            <td>NEO + Replay + Anchor gate (no mask keep)</td>
            <td class="num">1/3<sup>†</sup></td>
            <td class="num">89.0–97.3</td>
            <td class="num">93.5%<sup>†</sup></td>
          </tr>
          <tr>
            <td>NEO + DER++ (replay + 1-step logit distillation)</td>
            <td class="num">—</td>
            <td class="num">88.4–98.4</td>
            <td class="num">94.6%</td>
          </tr>
          <tr class="ours sep">
            <td>NEO + Replay + Gate + Mask keep (Ours, K=16)</td>
            <td class="num hi">3/3</td>
            <td class="num hi">96.8–98.2</td>
            <td class="num hi">97.7%</td>
          </tr>
          <tr class="ours">
            <td>NEO + Ours + Code guard (K=16) / Ours at K=12</td>
            <td class="num hi">3/3</td>
            <td class="num hi">97.0–98.4</td>
            <td class="num hi">97.7% · 98.1%<sup>§</sup></td>
          </tr>
          <tr class="fail sep">
            <td>Limit — Reversed order (base / +chained / +LoRA)<sup>‡</sup></td>
            <td class="num">3/3</td>
            <td class="num">plasticity loss</td>
            <td class="num fail">65.0 · 20.6 · 23.1%</td>
          </tr>
        </tbody>
      </table>
      <p class="note-line"><b>Notes:</b> <sup>†</sup>Gate rejects Stage 4 on 2/3 seeds (color unlearned). <sup>§</sup>K=12: 98.3, 97.5, 98.4% (matches joint split 1860: 97.7%); 20-rule K=32 96.6%; split 1870 color-last 97.9%. <sup>‡</sup>Hand-cut K=16 Color-first; pinning old weights (chained replay 20.6%, per-code LoRA 23.1%) reduces late spatial plasticity.</p>
    </section>

    <!-- SECTION 4 -->
    <section class="sec">
      <div class="sec-head"><span class="sec-num">4.</span><h2>Scaling to ARC-AGI-1: typed state &amp; thinking search</h2></div>
      <p class="claim-lead"><span class="ctag">ARC scaling</span>Typed state <b>(2 grids, 2 masks, 2 values, object loops)</b> lifts ARC execution past 9.8% to <span class="hi">22.3% (89/400)</span>; thinking search solves <span class="hi">L=6: 61%</span>, <span class="hi">L=8: 31–35%</span>.</p>
      <div class="svg-wrap">{svg_arc_pure_v11()}</div>
      <div class="metric-line">
        <div>
          <div class="m-val">89 / 400 (22.3%)</div>
          <div class="m-lbl"><b>State wall broken (ARC train):</b> typed-state neural chain (<b>82</b> test exact; shared ops 97.5–99.0%).</div>
        </div>
        <div class="metric-sep"></div>
        <div>
          <div class="m-val">61% / 31–35%</div>
          <div class="m-lbl"><b>Depth wall broken (L=6, 8):</b> execution-guided beam beats blind (1/0%) &amp; 4,096 diff-beam (16–64× fewer calls).</div>
        </div>
        <div class="metric-sep"></div>
        <div>
          <div class="m-val ink">8–9 / 210 eval</div>
          <div class="m-lbl"><b>Active frontier (unseen ARC):</b> family &amp; pointer ~rank 1, but 849-op ranking (28–274) &amp; non-grid scoring remain open.</div>
        </div>
      </div>
    </section>

    <!-- SECTION 5 -->
    <section class="sec">
      <div class="sec-head"><span class="sec-num">5.</span><h2>Takeaways</h2></div>
      <ol class="concl">
        <li><span class="num">1.</span><div><b>Joint (Table 1):</b> Blocking <i>x</i><sub>0</sub> stops shortcut re-reading (<b>COGITAO 0.0% E2E / 16.6% leak → 81.5%</b>; <b>C-ARC 83.0 → 98.3%</b> vs. <b>0.68%</b> MLC).</div></li>
        <li><span class="num">2.</span><div><b>Sequential (Table 2):</b> On the same NEO model, Replay + Gate + Mask keep hits <b>97.7% (K=16)</b> &amp; <b>98.1% (K=12)</b> vs. <b>EWC 0.3%</b> &amp; <b>DER++ 94.6%</b>; reversed order exposes late-plasticity limits.</div></li>
        <li><span class="num">3.</span><div><b>ARC scale (Sec. 4):</b> Typed memory doubles neural ARC execution to <b>22.3% (89/400)</b> and thinking search solves <b>L=6–8</b>; unseen eval (8–9/210) targets op ranking &amp; state scoring.</div></li>
      </ol>
    </section>

  </div>

</div>
</div>

<!-- ==================== FOOTER ==================== -->
<footer>
  <div class="foot-row">
    <div><b>References:</b> &nbsp;[1] Baek, Lee, Baek, Lee &amp; Ahn, <i>Learning to Theorize the World from Observation (NEO)</i> (ICML 2026). &nbsp;[2] Mondorf et al., <i>Compositional-ARC</i> (ICLR 2026). &nbsp;[3] Taoudi-Benchekroun et al., <i>COGITAO</i> (2026). &nbsp;[4] Chollet (2019), <i>ARC-AGI</i>.</div>
  </div>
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
