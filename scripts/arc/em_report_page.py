#!/usr/bin/env python3
"""A page of the hard EM runs for reading on a phone: the training curves, and per run and checkpoint the frozen program search
and the table of codes against functions, next to the step models trained the lab's way. Written as the body of an HTML page.

    python scripts/arc/em_report_page.py --out /tmp/page.html runs/arc16_neo_em_s0 runs/arc16_neo_em_s1 --compare runs/arc16_neo_thin_s0 runs/arc16_neo_plain_s0
"""
from __future__ import annotations

import argparse
import base64
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def pct(v) -> str:
    return "–" if v is None else f"{100 * v:.1f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--compare", type=Path, nargs="*", default=[])
    parser.add_argument("--steps", type=int, nargs="+", default=[8000, 16000, 24000])
    parser.add_argument("--note", default="")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    figure = REPO / "docs/reports/2026-12-14-hard-em/curves.png"
    subprocess.run([sys.executable, str(REPO / "scripts/arc/em_curves.py"), *map(str, args.runs), "--out", str(figure)], check=True, capture_output=True)
    image = base64.b64encode(figure.read_bytes()).decode()
    search_rows, code_rows = [], []
    for run in args.runs:
        for step in args.steps:
            ev, held, table = (load(run / "eval" / f"search_evaluation_{step}.json"), load(run / "eval" / f"search_heldout_{step}.json"),
                               load(run / "eval" / f"code_table_{step}.json"))
            if ev:
                search_rows.append(f"<tr><td>{run.name}</td><td>{step:,}</td><td>{pct(ev['tasks with a verified program'])}</td><td>{pct(ev['tests right, two guesses'])}</td>"
                                   f"<td>{pct(ev[chr(116) + 'he programmer' + chr(39) + 's own program: tests right'])}</td>"
                                   f"<td>{pct(held['tasks with a verified program']) if held else '–'}</td><td>{pct(held['tests right, two guesses']) if held else '–'}</td></tr>")
            if table:
                named, done = table["named by the programmer"], table.get("chosen by execution")
                code_rows.append(f"<tr><td>{run.name}</td><td>{step:,}</td><td>{done['codes in use'] if done else '–'}</td><td>{done['purity']:.2f}</td><td>{done['nmi']:.2f}</td>"
                                 f"<td>{pct(done['steps reproduced'])}</td><td>{pct(named['steps reproduced'])}</td><td>{pct(table.get('programmer names the executed code'))}</td></tr>")
    for run in args.compare:
        tables = sorted((run / "eval").glob("code_table_*.json"))
        if tables:
            table = load(tables[-1]); named = table["named by the programmer"]
            code_rows.append(f"<tr class='other'><td>{run.name}</td><td>{table['step']:,}</td><td>{named['codes in use']}</td><td>{named['purity']:.2f}</td><td>{named['nmi']:.2f}</td>"
                             f"<td>–</td><td>{pct(named['steps reproduced'])}</td><td>–</td></tr>")
    empty = "<tr><td colspan='8'>아직 checkpoint가 없다</td></tr>"
    page = f"""<title>Hard EM on ARC</title>
<meta name="claude:viewport-fit-sides" content="cover">
<style>
:root {{ --bg: #f7f6f3; --card: #ffffff; --fg: #1d1d1f; --muted: #6b6b70; --line: #e2e0da; --accent: #0b5cad; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ --bg: #17181a; --card: #222326; --fg: #ececee; --muted: #a0a0a8; --line: #36373b; --accent: #7db7f0; color-scheme: dark }} }}
:root[data-theme="dark"] {{ --bg: #17181a; --card: #222326; --fg: #ececee; --muted: #a0a0a8; --line: #36373b; --accent: #7db7f0; color-scheme: dark }}
body {{ background: var(--bg); color: var(--fg); font: 15px/1.6 -apple-system, "Apple SD Gothic Neo", "Noto Sans KR", system-ui, sans-serif; }}
main {{ max-width: 980px; margin: 0 auto; padding-block: 20px 48px; padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px)); }}
h1 {{ font-size: 22px; margin: 8px 0 4px; text-wrap: balance; }} h2 {{ font-size: 17px; margin: 28px 0 8px; }}
p {{ margin: 8px 0; max-width: 68ch; }} .muted {{ color: var(--muted); font-size: 13px; }}
.card {{ background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 12px; overflow-x: auto; }}
.card img {{ display: block; min-width: 760px; width: 100%; background: #fff; border-radius: 6px; }}
table {{ border-collapse: collapse; width: 100%; font-size: 13.5px; font-variant-numeric: tabular-nums; }}
th, td {{ text-align: right; padding: 6px 8px; border-bottom: 1px solid var(--line); white-space: nowrap; }}
th:first-child, td:first-child {{ text-align: left; }} th {{ color: var(--muted); font-weight: 600; }}
tr.other td {{ color: var(--muted); }}
</style>
<main>
<h1>걸음의 code를 실행으로 고르는 모델, ARC</h1>
<p class="muted">{args.note}</p>
<h2>학습 곡선</h2>
<div class="card"><img alt="training curves of the hard EM runs" src="data:image/png;base64,{image}"></div>
<h2>얼린 채 program 탐색</h2>
<p>checkpoint마다 weight를 얼리고, programmer의 선호 순서로 beam을 펴 예시 pair를 모두 재현하는 program을 찾는다. 앞의 세 열은 평가 과제 210개, 뒤의 두 열은 학습한 과제의 새 입력이다.</p>
<div class="card"><table><tr><th>run</th><th>스텝</th><th>확인된 program이 있는 과제 %</th><th>test 정답, 두 번 시도 %</th><th>programmer 혼자 %</th><th>학습 과제: 확인 %</th><th>학습 과제: 정답 %</th></tr>
{''.join(search_rows) or empty}</table></div>
<h2>code와 함수의 표</h2>
<p>한 걸음 816개가 받은 code와 그 문장이 부르는 함수 90개를 견준다. 회색 줄은 programmer의 vector에 가장 가까운 code를 고르는 기존 방식의 모델이다.</p>
<div class="card"><table><tr><th>run</th><th>스텝</th><th>쓰이는 code</th><th>purity</th><th>NMI</th><th>실행으로 고른 code가 재현 %</th><th>programmer가 부른 code가 재현 %</th><th>둘이 같은 비율 %</th></tr>
{''.join(code_rows) or empty}</table></div>
</main>"""
    args.out.write_text(page)
    print(args.out, len(page) // 1024, "KB")


if __name__ == "__main__":
    main()
