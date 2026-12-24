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


def evening_section(path: Path) -> str:
    """What came after the first Compositional-ARC table (scripts/carc/summary.py): phases, COGITAO, the selector, the second debt."""
    d = json.loads(path.read_text())
    show = lambda v: "도는 중" if v is None else f"{v:.1f}"  # noqa: E731
    # phases: test accuracy after every phase, with a sleep and a memory against without
    phases = d["met in phases, split 1860, 3,000 test episodes"]
    kept, best = [], None
    for k, row in enumerate(phases["replay"]):                    # the accepted weights: a sleep that loses what was held is not taken
        value = None if row is None else row["test"]
        held = None if row is None else row["has a code for"]
        if best is not None and held is not None and any(held.get(kind, 0) < before - 2 for kind, before in best[1].items() if before > 50):
            kept.append(best[0])
        else:
            kept.append(value); best = (value, held) if value is not None else best
    without = [None if r is None else r["test"] for r in phases["none"]]
    x = lambda k: 60 + k * 120  # noqa: E731
    y = lambda v: 200 - v * 1.7  # noqa: E731
    parts = [f'<line class="grid" x1="44" x2="470" y1="{y(t):.0f}" y2="{y(t):.0f}"/><text class="ax" x="38" y="{y(t) + 4:.0f}" text-anchor="end">{t}%</text>' for t in (0, 50, 100)]
    names = ("이동, 늘리기", "뒤집기", "회전", "색 바꾸기")
    parts += [f'<text class="ax" x="{x(k)}" y="222" text-anchor="middle">{k + 1}. {name}</text>' for k, name in enumerate(names)]
    for cls, series in (("1", kept), ("2", without)):
        pts = [(x(k), y(v)) for k, v in enumerate(series) if v is not None]
        parts.append(f'<polyline class="l{cls}" points="' + " ".join(f"{a},{b:.1f}" for a, b in pts) + '"/>')
        parts += [f'<circle class="p{cls}" cx="{a}" cy="{b:.1f}" r="5.5"/>' for a, b in pts]
    parts += [f'<text class="lab" x="{x(k)}" y="{y(v) - 10:.1f}" text-anchor="middle">{v:.1f}%</text>' for k, v in enumerate(kept) if v is not None and v > 5]
    rows = "".join(f"<tr><td>{k + 1}. {names[k]}</td><td>{'–' if a is None else ', '.join(f'{kind} {v}' for kind, v in a['has a code for'].items())}</td><td>{show(None if a is None else a['test'])}</td>"
                   f"<td>{'–' if b is None else ', '.join(f'{kind} {v}' for kind, v in b['has a code for'].items())}</td><td>{show(None if b is None else b['test'])}</td></tr>"
                   for k, (a, b) in enumerate(zip(phases["replay"], phases["none"])))
    cog = d["COGITAO"]
    def cog_rows(setting: int) -> str:
        own, seen = cog.get(f"a step sees only its own grid, 8,000 steps, setting {setting}"), cog.get(f"the first input visible at every step, 24,000 steps, setting {setting}")
        if not own:
            return ""
        cells = lambda block, key: "–" if not block else ", ".join(f"{v[key]:.1f}" for v in block["experiments"].values())  # noqa: E731
        return (f"<tr><td>설정 {setting}, 걸음이 지금 격자만 봄</td><td>{cells(own, 'unseen')}</td><td>{own['mean unseen']:.1f}</td><td>{own['mean in distribution']:.1f}</td></tr>"
                + (f"<tr><td>설정 {setting}, 매 걸음이 원래 입력도 봄</td><td>{cells(seen, 'unseen')}</td><td>{seen['mean unseen']:.1f}</td><td>{seen['mean in distribution']:.1f}</td></tr>" if seen else ""))
    paper = d["COGITAO, paper (arXiv 2509.05249 Table 1), unseen"]
    sel = d["selector on whole grids"]
    sel_rows = "".join(f"<tr><td>{label}</td><td>{show(v['validation'])}</td><td>{show(v['test'])}</td></tr>" for label, v in
                       (("전체 격자, 선택 없음", sel["whole grids, no selector"]), ("선택기, 고른 칸의 비용 0.02", sel["cost 0.02 on selected cells"]), ("선택기, 비용 0.005", sel["cost 0.005"]),
                        ("선택기, 비용 0.02에 0과 1로 미는 항", sel["cost 0.02, undecided weights cost 0.2 from step 8,000"]), ("선택기, 비용 0.01에 같은 항", sel["cost 0.01, the same"])))
    debt = d["no pair marked, codes chosen by the episode"]
    seeds = lambda v: ", ".join(show(x) for x in v)  # noqa: E731
    return f"""<h2>순서대로 만나며 쌓기</h2>
<p>변환 하나짜리 예시만으로 배우고, 변환의 종류를 네 단계로 만난다. 조합은 한 번도 보지 않는다. 한쪽은 단계마다 새 예시와 앞 단계의 기억으로 잠을 자고, 앞서 가진 변환이 떨어지면 그 잠을 버린다. 다른 쪽은 기억 없이 이어 학습한다. 세로는 test의 세 변환 조합을 푼 비율이다.</p>
<div class="card"><svg class="chart" viewBox="0 0 480 232" role="img" aria-label="test accuracy after every phase">{''.join(parts)}</svg>
<p class="muted"><span class="key k1"></span>잠과 기억, 받아들인 weight <span class="key k2"></span>기억 없이 이어 학습</p></div>
<div class="card"><table><tr><th>단계</th><th>잠과 기억: code가 있는 변환 %</th><th>test %</th><th>기억 없이</th><th>test %</th></tr>{rows}</table></div>
<p class="muted">넷째 단계에서는 색 바꾸기를 배우다 늘리기가 무너져 그 잠을 버렸다. 받아들인 것은 셋째 단계의 weight다. seed 하나, test episode 3,000개다.</p>
<h2>COGITAO, 학습에 없는 순서</h2>
<p>변환의 이름을 순서대로 주고 출력을 묻는 공개 벤치마크다. 이름 하나가 code 하나이고 한 걸음씩 실행한다. 전처리는 없다. 논문의 기준 모델 넷은 학습에 없는 순서쌍에서 {paper['setting 1']}%, 세 변환에서 {paper['setting 3']}%, 학습에 있는 조합에서 {paper['setting 1 in distribution']}%다.</p>
<div class="card"><table><tr><th></th><th>실험별, 학습에 없는 순서 %</th><th>평균</th><th>학습에 있는 조합 평균</th></tr>{cog_rows(1)}{cog_rows(2)}{cog_rows(3)}</table></div>
<p class="muted">설정 1은 학습에 변환 하나와 둘이 있고 빠진 순서쌍 하나를 묻는다. 설정 2는 학습에 둘짜리만 있다. 설정 3은 세 변환을 묻는다. 매 걸음이 원래 입력도 보면 뒤 걸음이 앞에 무엇이 왔는지를 배워서 처음 보는 순서가 풀리지 않는다.</p>
<h2>주의를 배우기</h2>
<p>변한 물체를 규칙으로 자르는 대신, 선택기가 격자와 같은 episode의 다른 입력을 보고 칸마다 무게를 낸다. 마스크의 정답은 주지 않고 출력의 오차와 고른 칸의 작은 비용만으로 학습한다. 기본 split, 변환 하나짜리 예시만으로 학습한 모델이다.</p>
<div class="card"><table><tr><th></th><th>검증 split %</th><th>test %</th></tr>{sel_rows}<tr><td>규칙으로 자름, 같은 학습</td><td>–</td><td>{show(d['split 1860']['one-transformation pairs only'])}</td></tr></table></div>
<h2>표시 없이 배우기</h2>
<p>어떤 예시가 변환 하나짜리인지 알리지 않고 episode의 예시를 순서 없이 준다. episode의 예시 전부를 code 셋 이하의 한 이론이 설명하도록 code를 함께 고른다.</p>
<div class="card"><table><tr><th></th><th>검증 split, seed 셋 %</th><th>test, seed 셋 %</th></tr>
<tr><td>예시 하나씩 길이만 고름</td><td>0.4, 0.7, 0.6</td><td>{seeds(d['split 1860']['no pair marked as one transformation, seeds 0 1 2'])}</td></tr>
<tr><td>episode 단위, 6,000스텝</td><td>{seeds(debt['6,000 steps, validation'])}</td><td>{seeds(debt['6,000 steps, test'])}</td></tr>
<tr><td>episode 단위, 24,000스텝</td><td>{seeds(debt['24,000 steps, validation'])}</td><td>{seeds(debt['24,000 steps, test'])}</td></tr></table></div>
<p class="muted">섞기만 한 방식보다는 크게 높지만 길게 학습해도 붙지 않고 흔들린다. 표시를 준 학습은 98%다.</p>"""


def night_section(path: Path) -> str:
    """The night of 15 December (docs/reports/2026-12-15-night/summary.json): the step without the original input, phases with
    the selector, the harder variant, and where the fourth phase breaks."""
    d = json.loads(path.read_text())
    mean = lambda v: sum(v) / len(v)  # noqa: E731
    cells = lambda v: ", ".join(f"{x:.1f}" if isinstance(x, (int, float)) else ("거절" if x == "rejected" else "받아들임") for x in v)  # noqa: E731
    sel = d["selector, test, seeds 0 1 2"]
    # bars: per split, the selector seeing the original input against not
    bars, x0 = [], 70
    y = lambda v: 210 - v * 1.8  # noqa: E731
    bars += [f'<line class="grid" x1="50" x2="590" y1="{y(t):.0f}" y2="{y(t):.0f}"/><text class="ax" x="44" y="{y(t) + 4:.0f}" text-anchor="end">{t}%</text>' for t in (0, 50, 100)]
    for k, (split, row) in enumerate(sel.items()):
        x = x0 + k * 135
        for j, (key, cls) in enumerate((("original input seen", "b0"), ("no original input", "b1"))):
            v = mean(row[key])
            bars.append(f'<rect class="{cls}" x="{x + j * 48}" y="{y(v):.1f}" width="42" height="{210 - y(v):.1f}" rx="3"/>')
            bars.append(f'<text class="num" x="{x + j * 48 + 21}" y="{y(v) - 6:.1f}" text-anchor="middle">{v:.1f}</text>')
        bars.append(f'<text class="ax" x="{x + 45}" y="230" text-anchor="middle">{split}</text>')
    sel_rows = "".join(f"<tr><td>{split}</td><td>{cells(r['no original input'])}</td><td>{mean(r['no original input']):.2f}</td><td>{cells(r['original input seen'])}</td><td>{mean(r['original input seen']):.2f}</td></tr>" for split, r in sel.items())
    allmean = mean([mean(r["no original input"]) for r in sel.values()])
    rc = d["rule cut, split 1860 seed 0, test"]
    rc_names = {"one-transformation pairs, codebook 32": "변환 하나짜리 예시만, codebook 32", "with task pairs, codebook 16": "과제 예시도 함께, codebook 16"}
    rc_rows = "".join(f"<tr><td>{rc_names.get(k, k)}</td><td>{v['original input seen']:.2f}</td><td>{v['no original input']:.2f}</td></tr>" for k, v in rc.items())
    ph = d["selector met in phases, split 1860, test after each phase, seeds 0 1 2"]
    ph_rows = "".join(f"<tr><td>{'code 지키기' if arm == 'held codes' else 'code 지키기와 마스크 유지'}</td><td>{cells(r['phase 2'])}</td><td>{cells(r['phase 3'])}</td><td>{cells(r['phase 4 weights'])}</td><td>{cells(r['phase 4 sleep'])}</td></tr>" for arm, r in ph.items())
    hv = d["harder variant, 20 transformations, single training, seeds 0 1 2"]
    hp = d["harder variant met in phases, codebook 32, test, seeds 0 1 2"]
    hv_rows = "".join(f"<tr><td>한꺼번에, codebook {k[-2:]}</td><td>{cells(hv[k]['validation'])}</td><td>{cells(hv[k]['test'])}</td><td>{mean(hv[k]['test']):.2f}</td></tr>" for k in ("codebook 24", "codebook 32"))
    names = {"held codes": "단계별, code 지키기", "no rule": "단계별, 규칙 없음", "no memory": "단계별, 기억 없음"}
    hp_rows = "".join(f"<tr><td>{names[arm]}</td><td>셋째 단계 {cells(r['phase 3'])}</td><td>넷째 단계 {cells(r['phase 4'])}</td><td>{mean(r['phase 4']):.2f}</td></tr>" for arm, r in hp.items())
    # scatter: the two-code chain against the test after the fourth phase
    ch = d["fourth phase, split 1860: two-code chain on validation and test"]
    sx = lambda v: 60 + (v - 91) * 55  # noqa: E731
    sy = lambda v: 210 - (v - 78) * 9  # noqa: E731
    sc = [f'<line class="grid" x1="55" x2="560" y1="{sy(t):.0f}" y2="{sy(t):.0f}"/><text class="ax" x="50" y="{sy(t) + 4:.0f}" text-anchor="end">{t}%</text>' for t in (80, 90, 100)]
    sc += [f'<text class="ax" x="{sx(t):.0f}" y="230" text-anchor="middle">{t}%</text>' for t in (92, 94, 96, 98, 100)]
    for label, chain, test in ch:
        cls = "p1" if "held" in label else "p2"
        sc.append(f'<circle class="{cls}" cx="{sx(chain):.1f}" cy="{sy(test):.1f}" r="6"><title>{label}: chain {chain}%, test {test}%</title></circle>')
    ch_rows = "".join(f"<tr><td>{label.replace('codebook', 'codebook').replace('held codes', 'code 지키기').replace('no rule', '규칙 없음')}</td><td>{chain:.1f}</td><td>{test:.2f}</td></tr>" for label, chain, test in ch)
    un = d["unmarked training, validation"]
    un_rows = "".join(f"<tr><td>{'원래 입력을 봄' if k == 'original input seen' else '원래 입력 없음'}</td><td>{v['8000']:.2f}</td><td>{v['16000']:.2f}</td><td>{v['final']:.2f}</td></tr>" for k, v in un.items())
    rev = d["reversed order, held codes, codebook 16, split 1860, test after the fourth phase, seeds 0 1 2"]
    return f"""<h2>15일 밤: 매 걸음이 원래 입력을 보지 않을 때</h2>
<p>code를 실행하는 쪽이 매 걸음 지금 격자만 보고 pair의 원래 입력은 보지 않게 했다. 규칙 없이 칸을 고르는 선택기에서 효과가 크다. 마스크 정답도, 사람이 만든 자르기 규칙도 없다. 네 split, seed 셋, test.</p>
<div class="card"><svg class="chart" viewBox="0 0 600 240" role="img" aria-label="selector test accuracy per split with and without the original input">{''.join(bars)}</svg>
<p class="muted"><span class="key" style="background: var(--muted)"></span>원래 입력을 봄 <span class="key k1"></span>원래 입력 없음. 막대는 seed 셋의 평균이다. 원래 입력 없이 네 split 평균 {allmean:.2f}%.</p></div>
<div class="card"><table><tr><th>split</th><th>원래 입력 없음, seed별 %</th><th>평균</th><th>원래 입력을 봄, seed별 %</th><th>평균</th></tr>{sel_rows}</table></div>
<p class="muted">규칙으로 자르는 모델에서는 원래 입력을 빼도 그대로다. 변한 물체가 이미 잘려 들어오므로 원래 입력에서 다시 읽을 것이 없다.</p>
<div class="card"><table><tr><th>규칙으로 자름, 기본 split seed 0, test</th><th>원래 입력을 봄 %</th><th>원래 입력 없음 %</th></tr>{rc_rows}</table></div>
<h2>선택기로 순서대로 쌓기</h2>
<p>같은 선택기 모델로 변환 종류를 넷 단계로 만난다. 조합은 보지 않는다. 잠을 받아들이는 문도 선택기가 자른 예시로 잰다. code만 지키면 넷째 단계에서 선택기가 움직여 세 seed 모두 문에서 거절된다. 기억의 예시에서 선택기의 마스크를 잠이 시작한 선택기의 마스크 가까이 두는 항을 더하면 셋 다 받아들여진다.</p>
<div class="card"><table><tr><th>기본 split test %, seed 셋</th><th>둘째 단계</th><th>셋째 단계</th><th>넷째 단계 weight</th><th>넷째 잠</th></tr>{ph_rows}</table></div>
<p class="muted">마스크 유지 항이 있으면 넷째 단계 뒤 평균 97.67%, 한꺼번에 학습한 선택기의 97.66%와 같다. 대가는 둘째 단계에 있고 셋째 단계에서 회복한다. 항의 가중치 1.0은 고르지 않은 값이다.</p>
<h2>변환 20개의 어려운 변형</h2>
<p>논문 5.3절의 변형이다. 이동이 네 칸 폭, 늘리기가 네 방향, 색이 넷이다. 논문의 MLC는 {hv['paper MLC']}%다.</p>
<div class="card"><table><tr><th></th><th>검증 %</th><th>test %</th><th>test 평균</th></tr>{hv_rows}</table>
<table><tr><th></th><th></th><th></th><th>넷째 단계 평균</th></tr>{hp_rows}</table></div>
<p class="muted">codebook은 검증 평균으로 32를 골랐다. 조합을 보지 않고 넷 단계로 쌓아도 96% 안팎이다. 기억이 없으면 0%다.</p>
<h2>넷째 단계는 어디서 무너지나</h2>
<p>넷째 단계에서 색 바꾸기를 배운 뒤 code는 처음 입력에서 여전히 맞는데 test가 떨어지는 실행이 있다. 검증 episode 1,000개에서 맞는 code 둘을 이어 두 변환 예시를 재현하는 비율을 쟀다. 가로가 그 비율, 세로가 test다.</p>
<div class="card"><svg class="chart" viewBox="0 0 600 240" role="img" aria-label="two-code chain against test after the fourth phase">{''.join(sc)}</svg>
<p class="muted"><span class="key k1"></span>code 지키기 <span class="key k2"></span>규칙 없음. 점 하나가 실행 하나다.</p></div>
<div class="card"><table><tr><th>넷째 단계 뒤, 기본 split</th><th>code 둘 사슬 %</th><th>test %</th></tr>{ch_rows}</table></div>
<p class="muted">test는 사슬을 따라간다. 하락은 기존 code가 다른 code가 만든 중간 격자에서 틀리게 되는 만큼이다. code 지키기는 codebook 16에서만 사슬을 지키고, codebook 24와 어려운 변형에서는 도움이 되지 않는다. 문이 한 걸음 재현만 재므로 이 하락을 보지 못한다.</p>
<h2>닫은 것과 도는 것</h2>
<div class="card"><table><tr><th>표시 없는 학습, 검증 %</th><th>8,000스텝</th><th>16,000스텝</th><th>마지막</th></tr>{un_rows}</table></div>
<p class="muted">원래 입력을 빼도 오르지 않아 닫았다.</p>
<div class="card"><table><tr><th>순서를 뒤집은 사슬, codebook 16, code 지키기</th><th>seed 0</th><th>seed 1</th><th>seed 2</th></tr>
<tr><td>넷째 단계 뒤 test %</td><td>{rev['test'][0]:.1f}</td><td>{rev['test'][1]:.1f}</td><td>{rev['test'][2]:.1f}</td></tr>
<tr><td>y 방향 +1칸 이동을 재현하는 code가 있는 예시 %</td><td>{rev['translation y+1 has a code'][0]:.1f}</td><td>{rev['translation y+1 has a code'][1]:.1f}</td><td>{rev['translation y+1 has a code'][2]:.1f}</td></tr></table></div>
<p class="muted">색 바꾸기부터 배우고 이동과 늘리기를 마지막에 배우면, seed 둘에서 y 방향 이동이 남은 code를 얻지 못했다. seed 하나로 낸 95.7%는 세 seed로는 서지 않는다.</p>
<p class="muted">MLC를 단일 규칙 예시로 학습한 기준. 학습률 일정을 15 epoch으로 줄이면 loss가 2.86에 멈춰 아무것도 배우지 못한다. 저자의 300 epoch 일정을 두고 60 epoch에서 멈추면, seed 셋의 단일 규칙 검증이 97.87, 96.20, 95.60%인데 처음 보는 세 변환 조합의 test query는 0.88, 0.42, 0.75%, 평균 0.68%다. query의 색은 평균 98.9% 맞히고 모양과 위치는 1.7%만 맞힌다. 같은 단일 규칙 예시로 학습한 우리 모델은 같은 test에서 96.67%, 원래 입력을 빼면 97.56%다.</p>"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--carc", type=Path, help="the summary written by scripts/carc/summary.py")
    parser.add_argument("--forms", type=Path, nargs=2, help="outputs of scripts/arc/trace_memory.py: constants inside the operation, constants read from the state")
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--compare", type=Path, nargs="*", default=[])
    parser.add_argument("--steps", type=int, nargs="+", default=[8000, 16000, 24000])
    parser.add_argument("--night", type=Path, help="docs/reports/2026-12-15-night/summary.json")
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
    carc = (carc_section(args.carc) + evening_section(args.carc)) if args.carc else ""
    carc = (night_section(args.night) if args.night else "") + carc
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
