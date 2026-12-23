#!/usr/bin/env python3
"""Put the report that gathers every result together from its parts: one page for the phone and one PDF for paper, from the same text.

  <parts>/front.html, s41.html .. s49.html, back.html   the text, with {FIG_X} and {TAB_X} where a figure or a table is named
  docs/figures/report/<name>-<n>.svg                     the panels of <figure data-fig="name"> (scripts/report_figures.py)
  --pdf                                                  also print the paper version: cover, contents with page numbers, page numbers

Figures and tables are numbered in the order they stand in the text. A placeholder without its figure or table, a figure without panels, a
parenthesis or an em dash in the text stops the build.

    python scripts/report_build.py --parts docs/reports/2026-12-23-all-results --out docs/reports/2026-12-23-all-results.html --pdf docs/reports/2026-12-23-all-results.pdf
"""
from __future__ import annotations

import argparse
import html
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "docs/figures/report"
TITLE, SUBTITLE = "적은 예시로 새로운 규칙을 학습하는 NEO", "합성 환경부터 ARC-AGI-1까지의 실험 결과와 남은 문제"
TOOLS = Path("/data/minjun_dev/toy-NEO/tools")
STYLE = """
:root { --paper: #ffffff; --ink: #171c22; --soft: #55606b; --rule: #d7dde3; --blue: #1f66c1; --tint: #f3f6f9;
        --text: "Noto Sans KR", "Apple SD Gothic Neo", "Malgun Gothic", sans-serif; }
* { box-sizing: border-box }
body { background: var(--paper); color: var(--ink); font-family: var(--text); font-size: 15.5px; line-height: 1.78; color-scheme: light }
main { max-width: 760px; margin: 0 auto; padding-block: 28px 60px; padding-left: max(18px, env(safe-area-inset-left, 0px)); padding-right: max(18px, env(safe-area-inset-right, 0px)) }
h1 { font-size: 27px; line-height: 1.35; margin: 0; letter-spacing: -0.02em; text-wrap: balance }
h2 { font-size: 20.5px; line-height: 1.4; margin: 46px 0 12px; padding-top: 16px; border-top: 2px solid var(--ink) }
h3 { font-size: 17px; line-height: 1.45; margin: 34px 0 8px }
h1, h2, h3, .sub, .about { word-break: keep-all }
p { margin: 0 0 13px; word-break: keep-all; overflow-wrap: anywhere }
sup { font-size: 0.72em; color: var(--soft) }
.kind { color: var(--soft); font-size: 13.5px; margin: 0 0 10px }
.sub { font-size: 17px; line-height: 1.5; margin: 8px 0 16px; color: var(--soft) }
.about { color: var(--soft); font-size: 13.5px; margin: 0 }
button { font: inherit; font-size: 14px; color: #fff; background: var(--blue); border: 0; border-radius: 6px; padding: 8px 15px; margin-top: 16px; cursor: pointer }
button:focus-visible, summary:focus-visible, a:focus-visible { outline: 2px solid var(--blue); outline-offset: 2px }
button[disabled] { opacity: 0.6 }
nav { margin: 26px 0 0; background: var(--tint); border-radius: 8px; padding: 10px 16px }
nav summary { cursor: pointer; font-weight: 700 }
nav ol { list-style: none; margin: 8px 0 6px; padding: 0; font-size: 14.5px }
nav li { margin: 4px 0; display: flex; gap: 8px }
nav li.sub2 { padding-left: 16px }
nav a { color: var(--ink); text-decoration: none; flex: 1; min-width: 0 }
nav a:hover { color: var(--blue) }
nav .page { display: none }
.scroll { overflow-x: auto; margin: 18px 0 6px }
table { border-collapse: separate; border-spacing: 0; width: 100%; font-size: 13.4px; line-height: 1.5; border-top: 2px solid var(--ink); border-bottom: 2px solid var(--ink) }
caption { caption-side: top; text-align: left; font-size: 13.4px; color: var(--soft); padding-bottom: 7px; word-break: keep-all }
caption b, figcaption b { color: var(--ink) }
th { text-align: left; font-weight: 700; border-bottom: 1.3px solid var(--ink); padding: 6px 10px 6px 0; vertical-align: bottom; word-break: keep-all }
td { border-bottom: 1px solid var(--rule); padding: 6px 10px 6px 0; vertical-align: top; word-break: keep-all; overflow-wrap: anywhere }
tbody tr:last-child td { border-bottom: 0 }
.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap } th.num { white-space: normal }
table:not(.words) th:first-child, table:not(.words) td:first-child:not([colspan]) { min-width: 9.6em } .parts th:first-child, .parts td:first-child { min-width: 12em }
.parts td:not(:first-child), .parts th:not(:first-child) { text-align: center }
.note { font-size: 13px; color: var(--soft); line-height: 1.6 }
figure { margin: 22px 0 20px }
.panels { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 300px), 1fr)); gap: 14px 18px; align-items: start }
.panels.one { max-width: 470px; margin: 0 auto }
.panels.wide { max-width: 560px; margin: 0 auto }
.panels svg { display: block; width: 100%; height: auto }
figcaption { font-size: 13.4px; color: var(--soft); line-height: 1.6; margin-top: 9px; word-break: keep-all }
ol { padding-left: 1.35em; margin: 0 0 14px } ol li { margin: 0 0 11px; word-break: keep-all; overflow-wrap: anywhere }
.refs { font-size: 13px; color: var(--soft); line-height: 1.55 } .refs li { margin-bottom: 6px }
"""
PRINT = """
@page { size: A4; margin: 23mm 21mm 22mm }
body { font-size: 10.1pt; line-height: 1.72 } main { max-width: none; padding: 0 } p { text-align: justify; margin-bottom: 8.5pt; word-break: normal }
h2 { font-size: 14.5pt; margin: 22pt 0 8pt; padding-top: 0; border: 0; break-after: avoid } h3 { font-size: 11.8pt; margin: 16pt 0 5pt; break-after: avoid }
header { height: 245mm; break-after: page; padding-top: 52mm; text-align: center } header h1 { font-size: 24pt } header .sub { font-size: 13.5pt; margin-top: 12pt; color: var(--ink) } header .kind { font-size: 12pt; margin-bottom: 34pt; color: var(--ink); font-weight: 700 }
header .about { margin-top: 70pt; font-size: 10.5pt } header p { text-align: center } button { display: none }
nav { background: none; padding: 0; margin: 0; break-after: page } nav summary { list-style: none; font-size: 17pt; text-align: center; margin: 14mm 0 9mm } nav summary::-webkit-details-marker { display: none } nav ol { font-size: 10.8pt } nav li { margin: 7.5pt 0; font-weight: 700 } nav li.sub2 { font-weight: 400 }
nav .page { display: inline } nav a { display: flex } nav a::after { content: ""; flex: 1; border-bottom: 1.4px dotted #97a1ab; margin: 0 6px 4px 8px }
h2.plain { text-align: center; font-size: 17pt; margin-top: 4mm; margin-bottom: 7mm } .scroll { overflow: visible; margin: 12pt 0 4pt } table { font-size: 8.4pt; line-height: 1.45 } caption, figcaption { font-size: 8.7pt } .note { font-size: 8.4pt }
table:not(.words) th:first-child, table:not(.words) td:first-child:not([colspan]), .parts th:first-child, .parts td:first-child { min-width: 0 } tr, figure, caption, .scroll { break-inside: avoid } thead { display: table-header-group } .panels { grid-template-columns: repeat(auto-fit, minmax(44mm, 1fr)); gap: 4mm 5mm } .panels.one { max-width: 92mm } .panels.wide { max-width: 112mm }
#s1, #s7 { break-before: page } .refs { font-size: 8.6pt }
"""


def panels(name: str) -> str:
    if name == "neo-on-arc":
        files = [ROOT / "docs/figures/2026-12-23-neo-on-arc.svg"]
    else:
        files = sorted(FIGURES.glob(f"{name}-[0-9].svg"))
    if not files:
        raise SystemExit(f"no panel for the figure {name}")
    out = []
    for i, f in enumerate(files):
        svg = re.sub(r"<\?.*?\?>|<!DOCTYPE.*?>|<!--.*?-->", "", f.read_text(), flags=re.S).strip()
        svg = re.sub(r"<metadata>.*?</metadata>", "", svg, flags=re.S)
        mark = f"{name}{i}"                                                     # matplotlib names its shapes alike in every file
        svg = re.sub(r'id="([^"]+)"', lambda m: f'id="{mark}-{m[1]}"', svg)
        svg = re.sub(r'(xlink:href|href)="#([^"]+)"', lambda m: f'{m[1]}="#{mark}-{m[2]}"', svg)
        svg = re.sub(r"url\(#([^)]+)\)", lambda m: f"url(#{mark}-{m[1]})", svg)
        out.append(svg)
    return f'<div class="panels{" one" if len(out) == 1 and name != "neo-on-arc" else " wide" if len(out) == 1 else ""}">' + "".join(out) + "</div>"


def depth_table() -> str:
    """Learners of rules of several steps, from the runs themselves (written by scripts/report_figures.py)."""
    d = json.loads((FIGURES / "depth.json").read_text())
    names = {"note": "program을 저장, 두 개까지 조합", "fold": "저장한 program을 sleep 단계에서 code로 학습", "more": "저장하지 않음, 연산을 세 개까지 조합", "forget": "저장하지 않음, 연산을 두 개까지 조합", "direct": "탐색 없이 예시 3개로 가중치 학습"}
    rows = "".join(f"<tr><td>{names[k]}</td>" + "".join(f'<td class="num">{v:.1f}%</td>' for v in d[k]["100"]) + "".join(f'<td class="num">{d[k]["four steps"][s]:.1f}%</td>' for s in ("50", "0")) + "</tr>" for k in names)
    few = sorted({v for k in names for v in d[k]["seeds"].values()})
    note = "모두 seed 3개의 평균이다." if few == [3] else f"seed {few[0]}~{few[-1]}개의 평균이며, 일부 실험은 진행 중이다."
    return ('<table><caption>{TAB_DEPTH} 학습 방법에 따른 다단계 규칙의 정답률. 규칙마다 예시는 3개이다.</caption>'
            '<thead><tr><th>방법</th><th class="num">2단계</th><th class="num">3단계</th><th class="num">4단계</th><th class="num">4단계, 50% 포함</th><th class="num">4단계, 0% 포함</th></tr></thead><tbody>'
            + rows + f'</tbody></table><p class="note">앞의 세 열은 깊은 규칙이 모두 이전 규칙을 포함하는 경우이고, 뒤의 두 열은 포함하는 비율이 50%와 0%인 경우이다. {note} 마지막 행은 학습이 끝난 직후에 측정한 값이다.</p>')


def note_four() -> str:
    """The four-step rules of the learner that keeps its programs, for 100, 50, 25 and 0% of deeper rules that hold an earlier one."""
    four = json.loads((FIGURES / "depth.json").read_text())["note"]["four steps"]
    return ", ".join(f"{four[s]:.1f}%" for s in ("100", "50", "25", "0"))


def particle(word: str, given: str) -> str:
    """The form of a Korean particle that follows the number a word ends in, as the number is read aloud."""
    closed, l = word[-1] in "013678", word[-1] in "178"
    for with_final, without in (("은", "는"), ("이", "가"), ("을", "를"), ("과", "와")):
        if given in (with_final, without):
            return with_final if closed else without
    return ("으로" if closed and not l else "로") if given in ("으로", "로") else given


def assemble(parts: Path) -> tuple[str, list]:
    names = ["front"] + [f"s4{i}" for i in range(1, 10)] + ["back"]
    text = "\n".join((parts / f"{n}.html").read_text() for n in names).replace("{DEPTH_TABLE}", depth_table()).replace("{NOTE_FOUR}", note_four())
    plain = html.unescape(re.sub(r"<[^>]+>", " ", re.sub(r'<ol class="refs">.*?</ol>', "", text, flags=re.S)))
    for bad in ("—", "–", "(", ")"):
        at = plain.find(bad)
        if at >= 0:
            raise SystemExit(f"'{bad}' in the text: ...{plain[max(0, at - 60): at + 40]!r}")
    number = {}
    for kind, word in (("FIG", "그림"), ("TAB", "표")):
        order = re.findall(r"<figcaption>\s*(?:<b>)?\{(FIG_\w+)\}", text) if kind == "FIG" else re.findall(r"<caption>\s*(?:<b>)?\{(TAB_\w+)\}", text)
        if len(order) != len(set(order)):
            raise SystemExit(f"a {word} stands twice: {order}")
        number |= {name: f"{word} {i}" for i, name in enumerate(order, 1)}
        text = re.sub(r"(<figcaption>|<caption>)\s*(?:<b>)?\{(" + kind + r"_\w+)\}\.?(?:</b>)?\.?", lambda m: f"{m[1]}<b>{number[m[2]]}.</b>", text)
    text = re.sub(r"\{((?:FIG|TAB)_\w+)\}(은|는|이|가|을|를|과|와|으로|로)?(?![가-힣])", lambda m: number[m[1]] + particle(number[m[1]], m[2] or ""), text)
    text = re.sub(r"\{((?:FIG|TAB)_\w+)\}", lambda m: number[m[1]], text)
    count = len(re.findall(r"<figure", text)), len(re.findall(r"<table", text))
    if count != (sum(v.startswith("그림") for v in number.values()), sum(v.startswith("표") for v in number.values())) or re.search(r"\{[A-Z_]+\}", text):
        raise SystemExit(f"figures and tables {count} against the numbered ones {number}")
    text = re.sub(r'<figure data-fig="([\w-]+)">', lambda m: "<figure>" + panels(m[1]), text)
    text = re.sub(r"<table", '<div class="scroll"><table', text).replace("</table>", "</table></div>")
    heads = [(m[1], m[2], re.sub(r"<[^>]+>", "", m[3]).strip()) for m in re.finditer(r'<(h[23]) id="(\w+)"[^>]*>(.*?)</h[23]>', text, flags=re.S)]
    return text, heads


def page(text: str, heads: list, about: str, pages: dict | None = None, paper: bool = False) -> str:
    items = "".join(f'<li{" class=sub2" if level == "h3" else ""}><a href="#{key}">{name}</a><span class="page">{(pages or {}).get(key, "")}</span></li>' for level, key, name in heads)
    top = f'<header><p class="kind">NEO 연구 결과 보고서</p><h1>{TITLE}</h1><p class="sub">{SUBTITLE}</p><p class="about">{about}</p><button type="button" id="save" hidden>PDF로 저장</button></header>'
    script = "" if paper else """<script type="module">
const button = document.getElementById("save"), said = button.textContent;
const downloads = await window.claude?.use?.("downloads");
if (downloads) {
  button.hidden = false;
  button.addEventListener("click", async () => {
    button.disabled = true;
    try {
      const file = await fetch("report.pdf");
      if (!file.ok) throw new Error(String(file.status));
      await downloads.save({ filename: "NEO-연구-결과-종합-2026-12-23.pdf", data: await file.blob() });
    } catch { button.textContent = "저장하지 못했습니다"; setTimeout(() => { button.textContent = said; }, 2500); }
    button.disabled = false;
  });
}
</script>"""
    return (f'<title>NEO 연구 결과 종합</title>\n<meta name="claude:viewport-fit-sides" content="cover">\n<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Noto+Sans+KR:wght@400;500;700&display=swap">\n<style>\n/* One column of text on white paper; blue only where something can be pressed or carries the result. */{STYLE}{PRINT if paper else ""}</style>\n'
            f'<main>\n{top}\n<nav><details{" open" if paper else ""}><summary>차례</summary><ol>{items}</ol></details></nav>\n{text}\n</main>\n{script}\n')


def printed(source: str, out: Path) -> None:
    wrapped = out.with_suffix(".print.html")
    wrapped.write_text('<!doctype html><html lang="ko"><head><meta charset="utf-8"><style>body{margin:0}</style></head><body>' + source + "</body></html>")
    shell = next(TOOLS.glob("browsers/chromium_headless_shell-*/*/chrome-headless-shell"))
    code = ("import sys\nfrom playwright.sync_api import sync_playwright\nwith sync_playwright() as p:\n    b = p.chromium.launch(executable_path=sys.argv[1]); q = b.new_page(); q.goto('file://' + sys.argv[2]); q.wait_for_timeout(1200)\n"
            "    q.pdf(path=sys.argv[3], prefer_css_page_size=True, print_background=True); b.close()\n")
    subprocess.run([TOOLS / "pwenv/bin/python", "-c", code, str(shell), str(wrapped.resolve()), str(out.resolve())], check=True)
    wrapped.unlink()


def found_pages(pdf: Path, heads: list) -> dict:
    code = ("import sys, json, re, pymupdf\nd = pymupdf.open(sys.argv[1]); heads = json.loads(sys.argv[2]); flat = [re.sub(r'\\s+', '', p.get_text()) for p in d]; out = {}; at = 2\n"
            "for key, name in heads:\n    n = re.sub(r'\\s+', '', name)\n    hit = next((i for i in range(at, len(flat)) if n in flat[i]), None)\n    if hit is None: raise SystemExit('heading not found: ' + name)\n    out[key] = hit + 1; at = hit\n"
            "print(json.dumps(out))")
    got = subprocess.run([TOOLS / "pdfenv/bin/python", "-c", code, str(pdf), json.dumps([(k, n) for _, k, n in heads])], check=True, capture_output=True, text=True)
    return json.loads(got.stdout)


def numbered(pdf: Path) -> int:
    code = ("import sys, os, pymupdf\nd = pymupdf.open(sys.argv[1])\nfor i, p in enumerate(d):\n    if i:\n        t = str(i + 1); p.insert_text((p.rect.width / 2 - pymupdf.get_text_length(t, 'helv', 9) / 2, p.rect.height - 34), t, fontname='helv', fontsize=9, color=(.33, .38, .42))\n"
            "d.set_metadata({'title': sys.argv[2]}); d.save(sys.argv[1] + '.new', garbage=4, deflate=True); os.replace(sys.argv[1] + '.new', sys.argv[1]); print(len(d))")
    return int(subprocess.run([TOOLS / "pdfenv/bin/python", "-c", code, str(pdf), TITLE], check=True, capture_output=True, text=True).stdout)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pdf", type=Path)
    parser.add_argument("--about", default="2026년 12월 23일 기준. 12월 20일에 제출한 최종 보고서의 내용을 수정하고 이후의 결과를 추가했다.")
    args = parser.parse_args()
    text, heads = assemble(args.parts)
    args.out.write_text(page(text, heads, args.about))
    print(f"{args.out}: {args.out.stat().st_size // 1024} KB, {len(re.sub(r'<svg.*?</svg>|<[^>]+>', '', text, flags=re.S))} characters, {text.count('<figure>')} figures, {text.count('<table')} tables")
    if args.pdf:
        printed(page(text, heads, args.about, paper=True), args.pdf)
        pages = found_pages(args.pdf, heads)
        printed(page(text, heads, args.about, pages, paper=True), args.pdf)
        if found_pages(args.pdf, heads) != pages:
            sys.exit("the page numbers moved when they were filled in")
        print(f"{args.pdf}: {numbered(args.pdf)} pages, {args.pdf.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
