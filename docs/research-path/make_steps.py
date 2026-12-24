#!/usr/bin/env python3
"""Labels of the research path from 2026-11-20 to 2026-12-24, one row per experiment or change of direction.

One row is the smallest piece of work whose result could change what was done next. The rows are written by hand from the documents named in
`src`; this file is the place to correct a label. scripts/research_path.py turns it into the page.

  kind    exp: an experiment. turn: a decision that moved the question or the stage, with no result of its own
  parent  the row whose result (or decision) led to this one
  op      why it was run: reproduce, expand, deepen, diagnose, generalize are the operators of the first table;
          recheck, ceiling, integrate were added because the first table had no place for them. turn rows: switch, reframe
  who     who chose the direction: user, claude, both (one proposed, the other agreed)
  lane    -2 meaning of single codes in a world with known answers .. 0 meaning and accuracy on ARC together .. +2 ARC accuracy alone
  step    how the belief in H moved at the time: 2 a part of H held with a control or several seeds, 1 held under a condition or one cause
          was singled out, 0 no change, -1 something believed before was taken back, None still running
  pre     True when the documents show that the criterion was written before the result
  passed  for pre rows: partly, late (met only after the design was changed), no
"""
import json
from pathlib import Path

S = []


def exp(id, date, name, en, parent, op, who, lane, step, ask, saw, src, pre=False, passed=None, tag=False):
    S.append(dict(kind="exp", id=id, date=date, name=name, en=en, parent=parent, op=op, who=who, lane=lane, step=step, ask=ask, saw=saw,
                  src=src, pre=pre, passed=passed, tag=tag))


def turn(id, date, name, en, parent, op, who, was, now, src):
    S.append(dict(kind="turn", id=id, date=date, name=name, en=en, parent=parent, op=op, who=who, was=was, now=now, src=src))


R = "docs/reports/"
INS, DEC, LOG = "docs/insights-by-experiment.md", "docs/decisions.md", "docs/research-log.md"
AUTO, BASE, PAIRS = R + "2026-12-15-autoresearch-log.md", R + "2026-12-21-arc-agi-1-base.md", R + "2026-12-22-fewer-pairs-design.md"

# --- BabyTheorist ---
exp("lab", "11-20", "랩 NEO를 고치지 않고 돌리기", "Lab NEO as it is", None, "reproduce", "user", -2, 1,
    "지금 NEO는 어디서 틀리는가", "랩 NEO는 거의 배우지 못했다. transformer NEO는 길게 학습하면 transfer가 40% 근처에서 멈췄다.",
    R + "2026-11-20-first-numbers.md", tag=True)
exp("merge", "11-21", "잠에서 겹친 code를 비워 다시 쓰기", "Recycle codes in sleep", "lab", "expand", "both", -2, 0,
    "겹친 code를 합치면 transfer가 오르는가", "첫 seed는 61% 대 44%로 올랐지만 격자만 넘겨 재면 37%였고, 다른 seed는 기준보다 10점 낮았다.",
    INS + " 3절")
exp("hidden", "11-21", "단계 사이로 넘어가는 숨은 정보 찾기", "Hidden channel", "lab", "diagnose", "claude", -2, 1,
    "transfer가 진짜 조합에서 나오는가", "단계 사이의 칸 확률로 보이지 않는 정보가 넘어갔다. 격자만 넘기면 재현이 76%에서 2%로 떨어지는 모델도 있었다.",
    INS + " 4절과 6절", tag=True)
exp("parts", "11-22", "부품과 optimiser 설정 55회 탐색", "Part search, 55 runs", "hidden", "expand", "claude", -1, 0,
    "어떤 부품이 빨리 배우는가", "재현은 빨라졌지만 여러 단계 모델에 넣자 code 둘이 변환 하나의 주소가 됐다.", INS + " 5절과 6절")
exp("onestep", "11-22", "한 단계로만 배운 모델을 이어 쓰기", "One-step training composes", "hidden", "expand", "claude", -1, 2,
    "한 단계만 배워도 조합이 되는가", "추가 학습 없이 여러 단계를 이어 transfer 83%가 나왔다. 숨은 길이를 읽어 과제를 고른 진단이다.", INS + " 7절")
exp("seeds", "11-22", "seed 여섯으로 다시 재기", "Six seeds", "onestep", "recheck", "claude", -1, -1,
    "83%가 seed 하나의 값은 아닌가", "31%에서 84%까지 갈렸고 평균은 64%였다. 보고서를 고쳤다.", INS + " 7절")
exp("ladder", "11-22", "primitive를 8개에서 64개로 늘리기", "8 to 64 primitives", "seeds", "generalize", "user", -1, 1,
    "환경이 커져도 배우는가", "새 primitive 하나를 배우는 비용은 거의 평평했다. 회전 계열은 무너졌다.", INS + " 10절과 11절")
exp("amount", "11-22", "양을 code에 담기", "Amount inside the code", "seeds", "expand", "both", -2, 0,
    "본 적 없는 이동 거리를 말할 수 있는가", "작은 묶음에서는 네 칸 이동을 92, 99, 53% 풀었지만 커지는 환경으로는 넘어오지 않았다.", INS + " 9절")
exp("length", "11-22", "program 길이를 조금씩 늘려 학습하기", "Grow program length", "seeds", "expand", "user", -1, 0,
    "길이를 천천히 늘리면 code가 버티는가", "seed 하나에서만 버텼고 둘은 12%와 25%로 무너졌다.", INS + " 8절")
exp("rotation", "11-23", "회전 계열이 왜 한 code로 뭉치는가", "Why rotations merge", "ladder", "diagnose", "claude", -2, 1,
    "막는 것이 부품인가 code 배정인가", "code를 정답으로 주면 같은 executor가 83%에서 98%로 풀었다. 막는 것은 정답 없는 배정이었다.", INS + " 12절", tag=True)
exp("em1", "11-23", "hard EM, 과제마다 pair 하나", "Hard EM, single pairs", "rotation", "expand", "both", -2, 0,
    "실행으로 code를 고르면 뭉치지 않는가", "미리 정한 기준 60%에 21%와 25%로 못 미쳤다.", INS + " 16절", True, "no")
exp("em2", "11-23", "같은 규칙의 pair 둘로 code 고르기", "Two pairs per rule", "rotation", "expand", "claude", -2, 1,
    "같은 code가 다른 입력에서도 맞아야 한다고 요구하면 풀리는가", "뭉치던 넷이 seed 다섯 평균 64%까지 풀리기 시작했다. 어느 pair 둘이 같은 규칙인지는 알려 준다.", INS + " 18절")
exp("oracle", "11-23", "정답 program을 그대로 실행하기", "Run the true program", "em2", "ceiling", "claude", -1, 1,
    "긴 program이 틀리는 것은 실행 탓인가 계획 탓인가", "정답 program은 길이 8에서도 9할을 넘고, 찾은 program은 3할에서 4할이었다.", INS + " 14절")
exp("dream", "11-24", "꿈 학습, 검증 탐색, 답 투표", "Dreams and verified search", "oracle", "deepen", "both", -1, 1,
    "계획만 더 가르치면 긴 program이 풀리는가", "라벨 없이 긴 program의 정답률이 올랐다. code가 섞인 모델에서는 거의 듣지 않았다.", INS + " 17절에서 23절")
exp("price", "11-27", "많이 쓰인 code에 초반 가격 매기기", "Early price on busy codes", "dream", "deepen", "claude", -2, 2,
    "처음에 넉넉히 갈라 두면 굳지 않는가", "굳던 seed 셋이 95, 98, 96%로 모두 풀렸다.", INS + " 28절")
exp("price5", "11-27", "가격을 seed 45와 46에서 확인하기", "Two more seeds", "price", "recheck", "claude", -2, -1,
    "세 seed의 결과가 유지되는가", "두 seed에서 실패했다. 다섯 평균은 64%에서 78%로, 처음 주장보다 작았다.", INS + " 28절")
exp("states", "11-27", "학습 때 보는 state 넓히기", "Wider training states", "price5", "diagnose", "claude", -2, 1,
    "code가 처음 보는 state에서도 같은 일을 하는가", "다섯 단계를 거친 물체에서 80%가 97%가 됐다. executor의 일반화는 본 state의 다양성이 정했다.", INS + " 32절")
turn("build", "11-27", "아는 것 위에 싸게 쌓는 것을 보인다", "Build on what is known", "states", "reframe", "user",
     "무작위로 시작한 모델이 라벨 없이 primitive를 발견한다", "아는 지식 위에 새 지식이 싸게 붙는다", DEC + " 2026-11-27")
exp("memory", "11-27", "얼린 모델에 빠른 기억 붙이기", "Fast memory, frozen model", "build", "expand", "claude", -1, 1,
    "weight를 고치지 않고 새 primitive를 배울 수 있는가", "아는 계산의 조합은 예시 16개로 90% 안팎까지 붙었다. 새 계산은 64개로도 0에서 22%였다.", INS + " 33절과 34절")
exp("sleep", "11-27", "깨기와 잠을 번갈아 하기", "Wake and sleep rounds", "memory", "deepen", "claude", -1, 2,
    "못 푼 과제를 잠에서 weight로 옮기면 쌓이는가", "세 seed 평균으로 새 primitive가 50%에서 82%가 됐고 아는 것은 99%로 지켜졌다.", INS + " 36절", tag=True)

# --- ARC-AGI-1, first model ---
turn("toarc", "11-28", "ARC-AGI-1로 무대를 옮긴다", "To ARC-AGI-1", "sleep", "switch", "user",
     "정답을 아는 작은 세계", "인정받는 벤치마크, 목표는 TRM의 44.6%", DEC + " 2026-11-28")
exp("arc1", "11-28", "NEO의 틀을 ARC에 올리기", "NEO frame on ARC", "toarc", "generalize", "user", 2, 1,
    "ARC에서도 돌아가는가", "첫 모델이 평가 과제 400개에서 30.0%를 풀었다. codebook 없이 과제마다 vector 하나를 쓴다.", R + "2026-11-28-arc.md")
exp("reading", "11-29", "읽은 code에서 시작하는 값 재기", "What reading is worth", "arc1", "diagnose", "claude", 1, 1,
    "programmer의 읽기가 새 과제를 싸게 만드는가", "무작위에서 시작할 때보다 같은 정답률에 드는 계산이 여덟 배쯤 적었다.", R + "2026-11-28-arc.md")
exp("vote", "11-29", "열세 결과의 다수결", "Vote of 13 runs", "reading", "deepen", "claude", 2, 0,
    "목표값을 넘을 수 있는가", "46.6%로 목표를 넘었다. code나 쌓기에 대해 새로 알게 된 것은 없다.", R + "2026-11-28-arc.md")
exp("survey", "11-29", "견줄 대상을 다시 확인하기", "Right comparison class", "reading", "recheck", "both", 2, -1,
    "TRM과 견주는 것이 맞는가", "TRM은 평가 과제의 예시를 미리 학습에 넣는 계열이었다. 같은 조건의 기준은 54.5%였다.", "docs/arc-agi-1-frontier-and-bottlenecks.md")
exp("stream", "12-11", "평가 과제를 차례로 재우기", "Tasks slept in turn", "survey", "expand", "user", 1, 1,
    "과제가 쌓이면 다음 과제가 싸지는가", "재운 과제는 10%에서 26%가 됐고 다시 보여 준 것만 지켜졌다. 처음 보는 과제는 그대로였다.", R + "2026-12-11-stream.md")
exp("teach", "12-12", "라벨, 짝, 풀이 과정으로 가르치기", "Labels, partners, traces", "stream", "expand", "claude", 0, 0,
    "더 가르치면 새 과제로 번지는가", "본 과제만 좋아지고 처음 보는 과제는 대조와 같았다.", INS + " ARC에서 쌓기")
exp("many", "12-12", "과제마다 예시를 많이 주고 쌓기", "Many examples per task", "stream", "deepen", "claude", 1, 1,
    "예시가 많으면 번지는가", "16칸에서 처음 보는 과제가 4에서 5점 싸졌다.", R + "2026-12-11-stream.md 15절")
exp("cell30", "12-12", "30칸에서 다시 하기", "Again at 30 cells", "many", "generalize", "claude", 1, -1,
    "작은 판의 결과가 큰 판에서도 서는가", "과제 300개를 아는 모델 위에서는 대조와 2점 안쪽으로 사라졌다.", R + "2026-12-11-stream.md 17절")
exp("main30", "12-12", "아는 과제 100개에서 400개까지 한 번에 보기", "100 to 400 known tasks", "cell30", "deepen", "user", 1, 1,
    "아는 양을 가로축에 놓으면 쌓은 효과가 보이는가", "닮은 새 과제는 대조보다 6.6점까지 올랐고, 평가 과제 400개에서는 3.4점 높았다.", R + "2026-12-11-stream.md 18절과 19절")
exp("rulestate", "12-12", "규칙을 배웠나 본 예시를 저장했나", "Rule or stored states", "main30", "diagnose", "user", 0, 1,
    "학습한 과제조차 다 못 푸는 까닭은 무엇인가", "학습 예시는 97.8%, 같은 과제의 새 입력은 23.8%였다. 규칙이 아니라 본 state를 저장했다.", DEC + " 2026-12-12 15:12")
exp("names", "12-12", "code가 무엇을 뜻하는지 바꿔 넣어 보기", "A code names a task", "rulestate", "diagnose", "claude", 0, -1,
    "ARC 모델의 code는 primitive인가", "아니었다. 다른 과제의 code를 넣으면 0%였고, code는 과제의 이름이었다.", DEC + " 2026-12-13 03:30", tag=True)
exp("steps", "12-13", "과제 대신 풀이의 한 단계로 학습하기", "Train on solution steps", "names", "expand", "both", 0, 1,
    "학습 단위를 바꾸면 code가 조작이 되는가", "새 과제의 단계 40%를 아는 code가 해냈다. 과제 단위로 배웠을 때는 7%였다.", DEC + " 2026-12-13 03:30")
exp("full", "12-13", "모든 부품을 갖춘 NEO를 ARC에", "Complete NEO, first try", "steps", "integrate", "user", 0, 0,
    "다 합치면 벤치마크에서도 오르는가", "16칸 평가 과제에서 세 seed 평균 25.3%로, 과제마다 code 하나인 모델의 32.9%보다 낮았다.", "docs/HANDOFF.md 2026-12-13 22:10")
exp("emarc", "12-14", "걸음의 code를 실행으로 고르기", "Hard EM on ARC steps", "steps", "integrate", "user", 0, 1,
    "작은 세계에서 통한 방법이 ARC에서도 통하는가", "한 걸음 재현이 37%에서 56%로 올랐다. 처음 보는 과제는 210개 중 0에서 3개였다.", INS + " ARC에서 code를 실행으로 고르기")
exp("count", "12-14", "풀이 program으로 조립 가능한 과제 세기", "How many can be assembled", "emarc", "ceiling", "claude", 0, -1,
    "아는 조작의 조합만으로 몇 개까지 풀 수 있는가", "격자만 넘기는 형태로는 학습 과제의 9.8%였다. 이 형태의 실험을 멈췄다.", INS + " 풀이 program으로 본 state의 형태")

# --- composition benchmarks and continual learning ---
turn("tocarc", "12-14", "조합을 직접 묻는 벤치마크로 옮긴다", "To Compositional-ARC", "count", "switch", "user",
     "ARC-AGI-1 정답률", "아는 변환의 처음 보는 조합, 검토자가 권한 Compositional-ARC", DEC + " 2026-12-14 16:45")
exp("carc", "12-14", "Compositional-ARC에 hard EM 모델", "Unseen combinations solved", "tocarc", "generalize", "user", -1, 2,
    "아는 변환을 처음 보는 순서로 이어 쓰는가", "네 split 평균 98.7%로 논문의 86.7%를 넘었다. 변한 물체를 자르는 규칙은 사람이 줬다.", R + "2026-12-13-for-review.md 4.9절", tag=True)
exp("unmarked", "12-14", "어느 pair가 같은 규칙인지 알려 주지 않기", "Unmarked training", "carc", "generalize", "claude", -2, 0,
    "묶음 표시 없이도 되는가", "35에서 84%로 불안정했고, code 길이에 벌점을 주는 처방도 미리 정한 기준에 못 미쳐 닫았다.", AUTO + " 16일 03:30", True, "no")
exp("gridonly", "12-15", "걸음마다 지금 격자만 보게 하기", "Each step sees only its grid", "carc", "diagnose", "both", -1, 2,
    "원래 입력을 다시 보는 것이 지름길인가", "선택기를 배운 모델이 83.0%에서 98.3%로 올랐다. split 넷, seed 셋이다.", AUTO + " 15일 02:40과 05:20")
exp("phases", "12-15", "변환을 네 단계로 차례로 쌓기", "Four kinds learned in turn", "gridonly", "expand", "both", -1, 1,
    "차례로 배워도 앞의 것이 남는가", "무너지는 곳은 executor가 아니라 함께 쓰는 선택기였다. 선택기를 붙잡자 97.7%였다.", R + "2026-12-16-two-track-summary.md")
exp("typed", "12-16", "풀이 언어 위에서 program 탐색하기", "Search over a typed DSL", "phases", "expand", "both", 2, 0,
    "state를 넓히고 탐색하면 ARC가 풀리는가", "평가 과제 210개 중 8개에서 11개였다. 미리 정한 문턱은 15개였다.", R + "2026-12-16-two-track-summary.md", True, "no")
exp("llm", "12-18", "언어 모델을 programmer로 쓰기", "Language model programmer", "typed", "expand", "both", 2, 0,
    "더 똑똑한 programmer면 되는가", "모두 같은 쉬운 과제에서 멈춰 닫았다.", DEC + " 2026-12-18")
exp("held", "12-20", "정답 program을 줘도 풀리는지 재기", "True program, unseen tasks", "typed", "ceiling", "both", 1, 0,
    "막는 것이 탐색인가 그 뒤인가", "program을 정답으로 줘도 상한이 400개의 14%였다. 버릴 기준과 이어 갈 기준의 사이였다.", DEC + " 2026-12-20 20:43", True, "partly")
exp("budget", "12-17", "기억을 줄여도 버티는지 보기", "Small replay memory", "phases", "deepen", "user", -1, 1,
    "저장한 예시가 적어도 쌓이는가", "변환마다 50개일 때 83.4%, 표준 방법 DER++는 13.7%였다.", R + "2026-12-18-paper-storyline.md")
exp("where", "12-18", "어디를 바꿀지와 무엇을 할지 나누기", "Split where from what", "budget", "expand", "both", -2, 1,
    "둘을 나누면 처음 보는 짝도 풀리는가", "첫 판은 기준 85%에 실패했다. 위치를 행과 열로 주자 세 seed 평균 90.9%였다.", AUTO + " 18일", True, "late")
exp("where16", "12-19", "그 나눔을 ARC 과제로 옮기기", "Same split on ARC", "where", "generalize", "both", 0, 0,
    "통제 시험에서 통한 구조가 ARC에서도 통하는가", "weight를 얼리면 평가 과제 210개에서 0%였다.", AUTO + " 19일")
exp("cont16", "12-19", "실제 ARC 과제 16개로 연속 학습하기", "Continual, real ARC tasks", "where", "generalize", "both", 1, 2,
    "쌓기의 이득이 ARC 과제에서도 나오는가", "저장 100개에서 주 방법 73.3%, 마스크 유지를 더한 DER++ 47.3%로 크게 앞섰다.", AUTO + " 19일 13:00")
exp("fair", "12-20", "같은 조건으로 다시 재기", "Fair remeasurement", "cont16", "recheck", "both", 1, -1,
    "비교가 공정했는가", "아니었다. 고치자 첫 seed에서 DER++가 21%에서 57%로 올랐다. 마스크 유지를 더한 DER++와는 네 seed 평균 57.6% 대 74.9%로 차이가 남았다.", AUTO + " 20일")
exp("deep", "12-20", "쌓은 모델로 긴 program 찾기", "Deep programs, 5 seeds", "fair", "generalize", "claude", -1, 1,
    "차례로 쌓은 지식이 깊은 조합에 쓰이는가", "길이 8에서 66.2%로, 한꺼번에 배운 모델의 61.2%만큼은 됐다. 버려진 단계를 한 번 더 재운 seed가 들어 있다.", R + "2026-12-18-paper-storyline.md")

# --- public looped model, rule world, NEO on ARC ---
turn("toloop", "12-21", "평가 과제를 반드시 푼다", "Must solve ARC", "deep", "switch", "user",
     "조합과 연속 학습의 논문 줄거리", "공개 코드 Looped mdlARC를 바탕으로 ARC-AGI-1 정답률부터", DEC + " 2026-12-21 00:05")
exp("loop", "12-21", "Looped mdlARC 재현하기", "Public model reproduced", "toloop", "reproduce", "both", 2, 1,
    "보고된 81.4%가 우리 서버에서 나오는가", "모델 넷이 79.3에서 81.9%였다.", BASE)
exp("known", "12-21", "아는 과제 수를 바꿔 읽기만으로 풀기", "More known, more read", "loop", "deepen", "claude", 1, 1,
    "아는 것이 많으면 처음 보는 과제를 더 푸는가", "아는 과제 113개에서 1.0%, 907개에서 22.3%였다.", BASE)
exp("stack", "12-21", "그 모델 위에 평가 과제 쌓기", "Stacking on it", "known", "generalize", "claude", 1, 0,
    "100개씩 재우면 다음 묶음이 싸지는가", "아직 재우지 않은 묶음은 네 단계 내내 30에서 32%였다. 차례로 쌓은 최종값도 한 번에 재운 것보다 낮았다.", BASE)
exp("code1", "12-22", "시연마다 code 하나로 조이기", "One vector per example", "known", "expand", "claude", 1, 1,
    "NEO의 꼴로 좁히면 얼마나 잃는가", "최고 설정에서 79.0%가 73.3%가 됐다. 잃는 것이 있지만 크게 무너지지는 않았다.", BASE)
exp("world", "12-22", "아는 규칙 수와 예시 수를 함께 바꾸기", "512 rules, 3 examples", "code1", "expand", "user", -1, 2,
    "아는 규칙이 늘면 필요한 예시가 줄어드는가", "규칙 512개를 알면 아는 부품의 새 짝은 예시 3개로 99%였다. 새 계산까지 싸진다는 더 센 주장은 서지 않았다.", PAIRS, True, "partly", tag=True)
exp("selfmade", "12-23", "스스로 만든 예시를 빼고 재우기", "Drop self-made examples", "world", "diagnose", "claude", -1, 1,
    "재울수록 나빠진 까닭은 무엇인가", "틀린 code로 만든 예시가 진짜 셋을 덮었다. 빼자 49%가 74%로 올랐다.", R + "2026-12-23-triangle-report.md 3절")
exp("cells", "12-23", "바뀔 칸만 찾는 모델로 답 고르기", "Cell finder picks answers", "world", "expand", "both", 2, 0,
    "어디를 바꿀지 따로 배우면 ARC가 오르는가", "66.2%가 65.9%로, 오르지 않았다.", R + "2026-12-23-arc-where-and-what.md", True, "no")
exp("depth", "12-23", "여러 단계 규칙을 예시 셋으로 배우기", "Four-step rules", "selfmade", "generalize", "claude", -1, 1,
    "앞의 규칙을 program으로 적어 두면 깊은 규칙도 배우는가", "4단계 규칙에서 96.1%였다. 탐색만 세 배 늘린 모델은 14.2%였다.", R + "2026-12-23-longer-rules-design.md")
exp("neoarc", "12-23", "codebook과 program을 갖춘 NEO를 ARC에", "NEO with codebook on ARC", "depth", "integrate", "user", 0, -1,
    "강한 바탕 위에서는 NEO가 서는가", "50.5%로 기준 58%에 못 미쳤고, code의 의미도 나중에 k-means로 나눈 것보다 낮았다.", LOG + " 2026-12-23", True, "no", tag=True)
exp("sizes", "12-24", "codebook 크기 바꾸기", "Codebook size", "neoarc", "deepen", "claude", 0, 0,
    "code 수가 문제인가", "128, 512, 2,048개에서 51.9, 51.6, 52.9%로 차이가 없었다.", LOG + " 2026-12-24")
turn("compare", "12-23", "비교 대상을 다른 codebook 모델로 바꾼다", "Compare with codebooks", "neoarc", "reframe", "user",
     "연속 vector 모델을 넘는 정답률", "의미 있는 code를 스스로 얻는 것, 비교는 codebook 모델끼리", DEC + " 2026-12-23 22:24")
exp("order", "12-24", "code를 순서 없이 읽는 모델과 견주기", "Order-free codes win", "compare", "diagnose", "claude", 0, -1,
    "code 여섯 개를 program이라 부를 수 있는가", "순서 없는 모델이 56.5%로 더 높고 의미는 같았다. 미리 정한 해석대로 부를 근거가 없다고 적었다.", LOG + " 2026-12-24 06:00", True, "no")
turn("primfirst", "12-24", "공유하는 primitive를 먼저, 정답률은 그다음", "Primitives first", "order", "reframe", "user",
     "정답률과 의미를 함께", "code 하나가 primitive 하나이고 과제들이 공유한다. 이것을 포기하는 설계는 쓰지 않는다", DEC + " 2026-12-24 03:14")
exp("splice", "12-24", "예시에 없는 규칙을 물어서 code를 이어 쓰게 하기", "Ask an unshown rule", "primfirst", "expand", "claude", 0, None,
    "과제에 이름을 붙이는 것으로는 풀 수 없게 하면 primitive가 되는가", "학습 중이다. 150 epoch에서 중단 기준은 넘었고, 처음 보는 조합에 옮긴 값은 아직 0에 가깝다.", LOG + " 2026-12-24 12:01", True, None)

ATTR = [
    dict(what="잠을 넣자 transfer가 올랐다", first="겹친 code를 합친 덕이다", then="설명하지 못하던 pair에 code를 준 덕이고, 그 값도 숨은 정보에 기대고 있었다", kind="가설", src=INS + " 3절과 4절"),
    dict(what="회전 계열을 못 푼다", first="executor나 programmer가 약하다", then="정답 없는 code 배정이 섞인 채 굳는다", kind="학습", src=INS + " 12절"),
    dict(what="ARC에서 읽기만으로 거의 못 푼다", first="code가 작다", then="code가 과제의 이름이 됐다. 학습 자료의 단위가 과제였다", kind="데이터", src=DEC + " 2026-12-13 03:30"),
    dict(what="차례로 배우면 앞의 것이 무너진다", first="새 과제가 code를 빼앗는다", then="모두가 함께 쓰는 선택기가 움직인다", kind="부품", src=R + "2026-12-16-two-track-summary.md"),
    dict(what="DER++가 ARC 과제에서 무너진다", first="DER++는 선택기를 지키지 못한다", then="DER++ 쪽만 선택기를 학습하지 않은 불공정한 비교였다", kind="측정", src=AUTO + " 20일 01:00"),
    dict(what="재울수록 새 규칙을 못 푼다", first="예시가 셋뿐이면 잠이 해롭다", then="스스로 만든 틀린 예시가 진짜 예시를 덮었다. 빼자 잠이 도움이 됐다", kind="데이터", src=PAIRS + "와 " + R + "2026-12-23-triangle-report.md 3절"),
]

S.sort(key=lambda s: s["date"])  # stable: rows of one day keep the order above

if __name__ == "__main__":
    out = Path(__file__).with_name("steps.json")
    out.write_text(json.dumps(dict(steps=S, attribution=ATTR), ensure_ascii=False, indent=1) + "\n")
    ids = [s["id"] for s in S]
    assert len(ids) == len(set(ids))
    for i, s in enumerate(S):
        assert s["parent"] is None or s["parent"] in ids[:i], s["id"]
    from collections import Counter
    e = [s for s in S if s["kind"] == "exp"]
    print(len(e), "experiments", len(S) - len(e), "turns")
    print("ops", Counter(s["op"] for s in S)); print("steps", Counter(s["step"] for s in e), "sum", sum(s["step"] or 0 for s in e))
    print("who", Counter((s["op"], s["who"]) for s in S))
    print("pre", Counter(s["passed"] for s in e if s["pre"]))
    print("step by lane", {l: (sum((s["step"] or 0) for s in e if s["lane"] == l), sum(s["lane"] == l for s in e)) for l in range(-2, 3)})
