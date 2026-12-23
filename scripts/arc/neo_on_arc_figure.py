#!/usr/bin/env python3
"""Two drawings of NEO on ARC (docs/reports/2026-12-23-neo-on-arc-design.md), written as plain SVG.

  <out>.svg          the architecture: example pairs -> programmer -> codebook -> program | test input -> executor -> answer
  <out>-change.svg   what is cut and what is added against Looped mdlARC as published

Grey is taken from Looped mdlARC, blue is added. Text and lines use currentColor, so the drawings follow the page they stand in.
The grids and the code numbers are made up to explain; nothing here is model output.

    python scripts/arc/neo_on_arc_figure.py --out docs/figures/2026-12-23-neo-on-arc
"""
from __future__ import annotations

import argparse
from pathlib import Path

BLUE = "#2f7fd8"
CELLS = {".": "#000000", "b": "#0074D9", "r": "#FF4136", "g": "#2ECC40", "y": "#FFDC00"}          # colours of the ARC viewer
FONT = "'IBM Plex Sans KR','IBM Plex Sans',Inter,system-ui,sans-serif"
MONO = "'IBM Plex Mono',ui-monospace,Menlo,monospace"
STEPS = [75, 121, 167, 213, 259, 305]                                                             # centres of the six steps
PROGRAM = [17, 203, 88, 5, 341, 60]


def text(x, y, s, size=11.5, weight=400, anchor="start", opacity=1.0, family=None, fill="currentColor"):
    extra = f' font-family="{family}"' if family else ""
    return f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{fill}" fill-opacity="{opacity}"{extra}>{s}</text>'


def named(x, y, name, says):
    return text(x, y, f'{name}<tspan dx="8" font-size="11.5" font-weight="400" fill-opacity="0.85">{says}</tspan>', 13.5, 600)


def line(x1, y1, x2, y2, head="", colour="currentColor", width=1.3, opacity=0.75):
    end = f' marker-end="url(#{head})"' if head else ""
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{colour}" stroke-width="{width}" stroke-opacity="{opacity}"{end}/>'


def box(x, y, w, h, colour="currentColor", fill=0.06, stroke=0.4, r=7, width=1.2):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{colour}" fill-opacity="{fill}" stroke="{colour}" stroke-opacity="{stroke}" stroke-width="{width}"/>'


def grid(x, y, rows, cell=8):
    cells = "".join(f'<rect x="{x + cell * c}" y="{y + cell * r}" width="{cell}" height="{cell}" fill="{CELLS[v]}" stroke="#6b7480" stroke-width="0.6"/>'
                    for r, row in enumerate(rows) for c, v in enumerate(row))
    return f"<g>{cells}</g>"


def layers(cx, y, count, h, w=4, pitch=7):
    left = cx - (count * w + (count - 1) * (pitch - w)) / 2
    return "".join(f'<rect x="{left + i * pitch:.1f}" y="{y}" width="{w}" height="{h}" rx="1.2" fill="currentColor" fill-opacity="0.6"/>' for i in range(count))


def heads(prefix):
    def marker(name, colour, size, opacity):
        return (f'<marker id="{prefix}{name}" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="{size}" markerHeight="{size}" markerUnits="userSpaceOnUse" orient="auto">'
                f'<path d="M0 0.6 L8 4 L0 7.4 Z" fill="{colour}" fill-opacity="{opacity}"/></marker>')
    return "<defs>" + marker("grey", "currentColor", 7, 0.8) + marker("small", "currentColor", 5.5, 0.8) + marker("blue", BLUE, 7, 1) + "</defs>"


def drawing(w, h, label, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-label="{label}" font-family="{FONT}" color="#18212b">'
            + "\n".join(body) + "</svg>\n")


def architecture():
    out = [heads("a")]
    out.append('<rect x="0" y="0" width="380" height="303" rx="11" fill="currentColor" fill-opacity="0.045"/>')
    out.append('<rect x="0" y="323" width="380" height="190" rx="11" fill="currentColor" fill-opacity="0.045"/>')

    # the example pairs of one task: the red object goes to the left edge
    out.append(text(10, 19, "Example pairs of one task", 12.5, 600))
    pairs = [((".....", "...r.", "...r.", ".b...", "....."), (".....", "r....", "r....", ".b...", ".....")),
             (("...g.", ".....", ".....", "..rr.", "....."), ("...g.", ".....", ".....", "rr...", ".....")),
             (("...r.", "...rr", ".....", ".b...", ".b..."), ("r....", "rr...", ".....", ".b...", ".b..."))]
    for x, (before, after) in zip((10, 143, 276), pairs):
        out += [grid(x, 28, before), line(x + 42, 48, x + 52, 48, "asmall"), grid(x + 54, 28, after), line(x + 47, 71, x + 47, 89, "agrey")]
    out.append(text(199, 84, "one pair at a time", 11.5, opacity=0.8))

    # the programmer: the borrowed network, run on one pair alone
    out += [box(10, 91, 360, 57), named(20, 110, "Programmer", "reads a pair alone, never the test input")]
    out += [layers(25, 121, 2, 17), box(38, 118, 34, 23, fill=0.0, stroke=0.45, r=5, width=1), layers(55, 121, 4, 17), text(76, 134, "×6", 11.5), layers(103, 121, 2, 17),
            text(118, 134, "the same layers as below", 11.5, opacity=0.85)]

    # one vector for every step, and the nearest code for every vector
    shades = [(.9, .3, .6, .25, .75), (.3, .8, .25, .95, .5), (.6, .25, .9, .4, .3), (.25, .55, .35, .85, .95), (.8, .95, .3, .3, .6), (.4, .3, .75, .6, .25)]
    out.append(text(10, 175, "vectors", 11.5, opacity=0.85))
    for cx, shade in zip(STEPS, shades):
        out.append(line(cx, 148, cx, 164, "agrey"))
        out += [f'<rect x="{cx - 15 + 6 * i}" y="166" width="6" height="11" fill="{BLUE}" fill-opacity="{v}"/>' for i, v in enumerate(shade)]
        out.append(line(cx, 178, cx, 195, "ablue", BLUE, 1.4, 1))
    out += [box(10, 197, 360, 48, BLUE, 0.1, 1), named(20, 214, "Codebook", "512 codes, shared by every task")]
    chosen = [4, 11, 14, 20, 23, 30]
    out += [f'<rect x="{20 + 10 * i}" y="223" width="8.4" height="12" rx="1.5" fill="{BLUE if i in chosen else "currentColor"}" fill-opacity="{1 if i in chosen else 0.2}"/>' for i in range(33)]
    out.append(text(352, 233, "…", 12, opacity=0.8))

    # the program
    out.append(text(54, 281, "program", 10, 600, "end"))
    for cx, i, code in zip(STEPS, chosen, PROGRAM):
        out += [f'<rect x="{cx - 18 + d}" y="{265 + d}" width="36" height="24" rx="5" fill="none" stroke="{BLUE}" stroke-width="1" stroke-opacity="{o}"/>' for d, o in ((6, 0.45), (3, 0.7))]
        out += [line(24.2 + 10 * i, 236, cx, 263, "ablue", BLUE, 1.4, 1), f'<rect x="{cx - 18}" y="265" width="36" height="24" rx="5" fill="{BLUE}"/>',
                text(cx, 281.5, code, 12.5, 500, "middle", 1, MONO, "#ffffff"), line(cx, 297, cx, 346, "ablue", BLUE, 1.6, 1)]
    out += [text(371, 276, "one for", 11, 400, "end", 0.8), text(371, 289, "a pair", 11, 400, "end", 0.8)]

    # the other side: the test input, and the borrowed loop as the executor
    out += [text(29, 340, "encoder", 11, 500, "middle"), text(351, 340, "decoder", 11, 500, "middle")]
    out += [box(10, 348, 38, 50), layers(29, 358, 2, 30), box(332, 348, 38, 50), layers(351, 358, 2, 30)]
    for n, cx in enumerate(STEPS):
        out += [box(cx - 18, 348, 36, 50), layers(cx, 358, 4, 30), text(cx, 411, n + 1, 11, 400, "middle", 0.75)]
    for a, b in zip((48, *(c + 18 for c in STEPS)), (*(c - 18 for c in STEPS), 332)):
        out.append(line(a, 373, b - 0.5, 373, "asmall", width=1.2))
    out.append('<path d="M57 417 v5 H323 v-5" fill="none" stroke="currentColor" stroke-opacity="0.5" stroke-width="1.1"/>')
    out += [f'<text x="190" y="439" text-anchor="middle" font-size="12.5" fill="currentColor"><tspan font-size="13.5" font-weight="600">Executor</tspan><tspan dx="5" fill-opacity="0.85">the same 4 layers, six times</tspan></text>',
            text(190, 456, "each code changes the state once", 11.5, 400, "middle", 0.85)]
    out += [grid(9, 446, (".b...", ".....", "...rr", "...rr", ".....")), line(29, 444, 29, 400, "agrey"), text(29, 501, "test input", 11, 400, "middle", 0.85),
            line(351, 398, 351, 443, "agrey"), grid(331, 446, (".b...", ".....", "rr...", "rr...", ".....")), text(351, 501, "answer", 11, 400, "middle", 0.85)]
    return drawing(380, 513, "NEO on ARC: the programmer turns each example pair into a program of six codes from a shared codebook, and only those codes reach the executor that solves the test input", out)


def change():
    out = [heads("c")]
    tokens = lambda cx, y: "".join(f'<circle cx="{cx - 10.5 + 7 * i}" cy="{y + 7 * j}" r="2.1" fill="currentColor" fill-opacity="0.65"/>' for i in range(4) for j in range(3))  # noqa: E731
    for x, title in ((0, "Looped mdlARC"), (196, "NEO on its layers")):
        out += [f'<rect x="{x}" y="0" width="184" height="203" rx="11" fill="currentColor" fill-opacity="0.045"/>', text(x + 12, 19, title, 12.5, 600)]
        out += [tokens(x + c, 36) for c in (36, 92, 148)]
        out += [f'<rect x="{x + 17 + 20.5 * i:.1f}" y="146" width="6.5" height="26" rx="1.5" fill="currentColor" fill-opacity="0.6"/>' for i in range(8)]
    for c in (36, 92, 148):
        out += [line(c, 56, round(20.2 + 20.5 * i, 1), 143, width=0.9, opacity=0.42) for i in range(8)]
        out.append(line(196 + c, 56, 196 + c, 68, "csmall", width=1.2))
    out += [text(92, 191, "every example token, at every layer", 10.5, 400, "middle", 0.9)]
    out += [box(212, 70, 152, 20, r=5), text(288, 84, "programmer", 11, 500, "middle")]
    for i in range(6):
        x = round(196 + 20.2 + 20.5 * (i + 1), 1)
        out += [line(x, 90, x, 101, "csmall", width=1.2), f'<rect x="{x - 8}" y="103" width="16" height="13" rx="3" fill="{BLUE}"/>', line(x, 117, x, 144, "cblue", BLUE, 1.5, 1)]
    out += [text(288, 191, "six codes a pair, one at each step", 10.5, 400, "middle", 0.9)]
    return drawing(380, 203, "Looped mdlARC lets the test side read every example token at every layer; the new design cuts those reads and passes six codes a pair, one at each step", out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="path without ending")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_name(args.out.name + ".svg").write_text(architecture())
    args.out.with_name(args.out.name + "-change.svg").write_text(change())


if __name__ == "__main__":
    main()
