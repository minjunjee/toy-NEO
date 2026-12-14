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


FORMS = (("grid", "격자만"), ("grid and selections", "격자와 선택"), ("grid, selections and small values", "격자, 선택, 작은 값"),
         ("grid, selections and small values, a map over objects run step by step", "객체마다 도는 함수도 걸음으로"))


def forms_section(inside: Path, read: Path) -> str:
    """The solution programs read in four forms of state (scripts/arc/trace_memory.py): a chart and a table."""
    from collections import Counter
    from statistics import median
    series = []
    for path in (inside, read):
        rows, points = json.loads(path.read_text()), []
        for form, _ in FORMS:
            met = Counter(op for r in rows.values() for op in set(r[form]["operations"]))
            own = [len({op for op in r[form]["operations"] if met[op] == 1}) for r in rows.values()]
            points.append((median(r[form]["steps"] for r in rows.values()), 100 * sum(o == 0 for o in own) / len(own), sum(own) / len(own)))
        series.append(points)
    short = ("격자만", "선택 추가", "작은 값 추가", "객체별 걸음 추가")
    x = lambda v: 44 + v * (470 - 44) / 30  # noqa: E731
    y = lambda v: 350 - v * (350 - 16) / 80  # noqa: E731
    parts = [f'<line class="grid" x1="44" x2="470" y1="{y(t):.0f}" y2="{y(t):.0f}"/><text class="ax" x="38" y="{y(t) + 4:.0f}" text-anchor="end">{t}%</text>' for t in (0, 20, 40, 60, 80)]
    parts += [f'<text class="ax" x="{x(t):.0f}" y="370" text-anchor="middle">{t}</text>' for t in (0, 10, 20, 30)]
    parts.append('<text class="ax" x="257" y="394" text-anchor="middle">과제 하나의 program 길이, 걸음 수의 중앙값</text>')
    for k, points in enumerate(series, 1):
        parts.append(f'<polyline class="l{k}" points="' + " ".join(f"{x(a):.1f},{y(b):.1f}" for a, b, _ in points) + '"/>')
    for k, points in enumerate(series, 1):
        for (a, b, own), (_, label), name in zip(points, FORMS, short):
            parts.append(f'<circle class="p{k}" cx="{x(a):.1f}" cy="{y(b):.1f}" r="5.5"><title>{label}: {a:.0f}걸음, {b:.1f}%, 자기만의 연산 {own:.1f}개</title></circle>')
            parts.append(f'<text class="lab" x="{x(a) + (9 if k == 1 else -9):.1f}" y="{y(b) + (17 if k == 1 else -9):.1f}" text-anchor="{"start" if k == 1 else "end"}">{b:.0f}%{" " + name if k == 1 else ""}</text>')
    body = "".join(f"<tr><td>{label}</td><td>{a[0]:.0f}</td><td>{a[1]:.1f}</td><td>{a[2]:.1f}</td><td>{b[0]:.0f}</td><td>{b[1]:.1f}</td><td>{b[2]:.1f}</td></tr>"
                   for (_, label), a, b in zip(FORMS, *series))
    return f"""<h2>풀이 program으로 본 천장</h2>
<p>모델 없이 센 값이다. 학습 과제 400개의 풀이 program을 문장 단위로 실행해, state가 걸음 사이에 무엇을 넘기느냐에 따라 한 걸음의 연산을 정하고, 과제의 연산이 전부 다른 과제에도 나오는지 본다. 하나라도 그 과제에만 있으면 나머지 399개에서 배운 것만으로는 조립할 수 없다.</p>
<div class="card"><svg class="chart" viewBox="0 0 480 402" role="img" aria-label="program length against the share of tasks made only of operations other tasks have">{''.join(parts)}</svg>
<p class="muted"><span class="key k1"></span>상수가 연산 안에 있을 때 <span class="key k2"></span>상수를 state에서 읽을 때. 세로축은 모든 연산이 다른 과제에도 있는 과제의 비율이다.</p></div>
<p>지금까지의 모델은 맨 왼쪽 점이다. 격자만 넘기면 열에 하나만 조립된다. 넘기는 것을 늘리면 오르지만 program이 19에서 22걸음까지 길어진다. 어느 형태에서도 과제마다 그 과제에만 있는 연산이 한두 개 남는다.</p>
<div class="card"><table><tr><th>state가 넘기는 것</th><th>걸음</th><th>조립되는 과제 %</th><th>자기만의 연산</th><th>상수를 읽을 때 걸음</th><th>조립되는 과제 %</th><th>자기만의 연산</th></tr>{body}</table></div>
<p class="muted">식이 글자 그대로 같아야 같은 연산으로 세므로 조립되는 비율은 낮게 잡힌 값이다. 반대로 재료가 있다는 뜻이지 탐색이 그 program을 찾는다는 뜻은 아니다.</p>"""


def carc_section(path: Path) -> str:
    """Compositional-ARC (scripts/carc/summary.py): bars of the systematicity task on the default split, and the tables."""
    d = json.loads(path.read_text())
    ours = d["split 1860"]
    first = lambda v: v[0] if isinstance(v, list) else v  # noqa: E731
    bars = [(name, value, False) for name, value in d["paper, split 1860"].items()]
    bars += [("우리: 전체 격자, 주의 없음", ours["whole grids, no attention"], True), ("우리: 변환 하나짜리 예시만으로 학습", ours["one-transformation pairs only"], True),
             ("우리: 3.45M 모델", ours["3.45M model"], True), ("우리: codebook 16, prior가 code를 고름", first(ours["codebook 16, seeds 0 1, prior"]), True),
             ("우리: codebook 16", first(ours["codebook 16, seeds 0 1 2"]), True)]
    bars = [b for b in bars if b[1] is not None]
    row, left, width = 30, 8, 464
    parts = []
    for i, (name, value, mine) in enumerate(bars):
        top = 8 + i * row
        long = max(2.0, value / 100 * (width - 60))
        parts.append(f'<text class="lab" x="{left}" y="{top + 11}">{name}</text>')
        parts.append(f'<rect class="{"b1" if mine else "b0"}" x="{left}" y="{top + 15}" width="{long:.1f}" height="9" rx="4"><title>{name}: {value:.2f}%</title></rect>')
        parts.append(f'<text class="num" x="{left + long + 6:.1f}" y="{top + 24}">{value:.1f}%</text>')
    height = 16 + len(bars) * row
    splits = "".join(f"<tr><td>{k}</td><td>{v['episodes']:,}</td><td>{v['whole theory']:.2f}</td><td>{'–' if v['prior'] is None else format(v['prior'], '.2f')}</td></tr>" for k, v in d["splits, codebook 16"].items())
    mean = d["mean of four splits"]
    show = lambda m: "–" if m is None else f"{m['mean']:.2f}, 표준편차 {m['sd']:.2f}" + ("" if m["splits"] == 4 else f", split {m['splits']}개")  # noqa: E731
    seeds = lambda v: ", ".join("도는 중" if x is None else f"{x:.2f}" for x in v)  # noqa: E731
    left_out = d["study pairs left out, split 1860"]
    rows = "".join(f"<tr><td>{label}</td><td>{'–' if r is None else format(r['one transformation'], '.1f')}</td><td>{'–' if r is None else format(r['codes run'], '.2f')}</td>"
                   f"<td>{'–' if r is None else format(r['two transformations'], '.1f')}</td><td>{'–' if r is None else format(r['codes run on two'], '.2f')}</td></tr>"
                   for label, r in (("prior가 고름", left_out["prior"]), ("이론 전체를 적용", left_out["whole theory"])))
    return f"""<h2>Compositional-ARC, 처음 보는 조합</h2>
<p>ICLR 2026의 공개 벤치마크다. episode마다 변환 하나를 보이는 예시 여섯과 둘을 함께 보이는 여섯을 주고, 학습 때 묻지 않은 세 변환의 조합을 묻는다. 우리 모델은 weight를 얼린 채 과제별 학습 없이 답한다. 아래는 기본 split의 test 8,546 episode다.</p>
<div class="card"><svg class="chart" viewBox="0 0 480 {height}" role="img" aria-label="systematicity task, query accuracy by model">{''.join(parts)}</svg>
<p class="muted"><span class="key k1"></span>우리 모델 <span class="key k0"></span>논문이 보고한 다른 모델. 과제별 학습을 붙인 두 모델은 test의 예시로 weight를 다시 학습한다.</p></div>
<h2>네 split</h2>
<div class="card"><table><tr><th>split</th><th>test episode</th><th>이론 전체를 적용 %</th><th>prior가 code를 고름 %</th></tr>{splits}
<tr><td>평균</td><td></td><td>{show(mean['whole theory'])}</td><td>{show(mean['prior'])}</td></tr></table></div>
<p class="muted">논문의 5.7M 모델은 네 split 평균 {d['paper, mean of four splits, MLC transformer']}%다. 기본 split에서 codebook 16의 seed 셋은 {seeds(ours['codebook 16, seeds 0 1 2'])}%, codebook 32의 seed 셋은 {seeds(ours['codebook 32, seeds 0 1 2'])}%다.</p>
<h2>prior는 물체마다 다르게 고르는가</h2>
<p>벤치마크가 묻지 않는 질문이다. 예시를 하나씩 빼고 나머지 열하나로 이론을 찾아 뺀 예시의 출력을 묻는다. 변환 하나짜리 예시에는 code 하나만 실행해야 맞는다.</p>
<div class="card"><table><tr><th></th><th>변환 하나짜리 %</th><th>실행한 code</th><th>변환 둘짜리 %</th><th>실행한 code</th></tr>{rows}</table></div>
<p class="muted">남은 빚: 학습에서 앞의 예시 여섯이 변환 하나를 보인다는 벤치마크의 구조를 쓴다. 표시 없이 섞어 학습한 seed 셋은 {seeds(ours['no pair marked as one transformation, seeds 0 1 2'])}%로 실패했다. 전체 격자를 넣은 대조가 보이듯 변한 물체에 주의를 두는 전처리의 몫이 20점이다.</p>"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--carc", type=Path, help="the summary written by scripts/carc/summary.py")
    parser.add_argument("--forms", type=Path, nargs=2, help="outputs of scripts/arc/trace_memory.py: constants inside the operation, constants read from the state")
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
    forms = forms_section(*args.forms) if args.forms else ""
    carc = carc_section(args.carc) if args.carc else ""
    page = f"""<title>Hard EM on ARC</title>
<meta name="claude:viewport-fit-sides" content="cover">
<style>
:root {{ --bg: #f7f6f3; --card: #ffffff; --fg: #1d1d1f; --muted: #6b6b70; --line: #e2e0da; --accent: #0b5cad; --s1: #2a78d6; --s2: #eb6834; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ --bg: #17181a; --card: #222326; --fg: #ececee; --muted: #a0a0a8; --line: #36373b; --accent: #7db7f0; --s1: #3987e5; --s2: #d95926; color-scheme: dark }} }}
:root[data-theme="dark"] {{ --bg: #17181a; --card: #222326; --fg: #ececee; --muted: #a0a0a8; --line: #36373b; --accent: #7db7f0; --s1: #3987e5; --s2: #d95926; color-scheme: dark }}
.chart {{ display: block; width: 100%; max-width: 620px; height: auto; margin: 0 auto; }}
.chart .grid {{ stroke: var(--line); stroke-width: 1; }} .chart .ax {{ fill: var(--muted); font-size: 13px; }} .chart .lab {{ fill: var(--fg); font-size: 13.5px; }}
.chart .l1 {{ stroke: var(--s1); fill: none; stroke-width: 2; }} .chart .l2 {{ stroke: var(--s2); fill: none; stroke-width: 2; }}
.chart .p1 {{ fill: var(--s1); stroke: var(--card); stroke-width: 2; }} .chart .p2 {{ fill: var(--s2); stroke: var(--card); stroke-width: 2; }}
.chart .b1 {{ fill: var(--s1); }} .chart .b0 {{ fill: var(--muted); }} .chart .num {{ fill: var(--fg); font-size: 12.5px; font-variant-numeric: tabular-nums; }}
.k0 {{ background: var(--muted); }}
.key {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin: 0 5px 0 10px; }} .k1 {{ background: var(--s1); }} .k2 {{ background: var(--s2); }}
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
<h1>걸음의 code를 실행으로 고르는 모델</h1>
<p class="muted">{args.note}</p>
{carc}
{forms}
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
