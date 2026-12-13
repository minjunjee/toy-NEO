# 포스터 고치는 법

## 한 줄 요약

`poster_src.html`을 고치고 아래 명령을 돌리면 `poster.html`, `poster.pdf`, `poster.png`가 다시 만들어진다.

```
cd /home/minjun_dev/toy-NEO
.venv/bin/python scripts/arc/build_poster.py
```

명령의 마지막 줄이 PDF 쪽수를 알려 준다. 1쪽이 아니면 내용이 A0 한 장을 넘친 것이다. 글을 줄이거나 그림을 줄여서 1쪽이 될 때까지 다시 돌린다.

## 파일

| 파일 | 무엇인가 |
|---|---|
| `poster_src.html` | 원본. 이 파일만 고친다. 그림은 같은 폴더의 PNG를 이름으로 불러온다 |
| `poster.html` | 만들어진 것. 그림이 파일 안에 들어 있어 이 파일 하나만 보내면 된다 |
| `poster.pdf` | 만들어진 것. A0 세로, 한 장. 제출용 |
| `poster.png` | 만들어진 것. 빨리 훑어보는 그림 |
| `performance.json` | 예전 생성 script가 읽던 숫자. 지금은 쓰지 않고 기록으로 둔다 |

`poster_src.html`은 브라우저로 바로 열어도 보인다. 고친 것을 저장하고 새로 고침하면 된다. 브라우저에서 PDF로 뽑으려면 인쇄에서 용지를 841 x 1189 mm로, 여백을 없음으로, 배경 그래픽을 켬으로 둔다.

## 어디를 고치나

원본 안에 구역마다 주석이 있다. 찾기로 아래 글자를 찾으면 된다.

| 찾을 글자 | 구역 |
|---|---|
| `TITLE AND AUTHORS` | 제목, 저자, 소속 |
| `INTRODUCTION` | 도입부의 그림 셋과 설명, 질문 문장 |
| `SECTION 1` 부터 `SECTION 7` | 본문 일곱 구역. 1에서 3이 왼쪽 단, 4에서 7이 오른쪽 단 |
| `REFERENCES` | 맨 아래 참고 문헌 |

자주 고칠 것은 이렇다.

- 저자와 소속: `<div class="by">` 줄.
- 머리 숫자: `<div class="num">49.1%</div>`와 그 옆 `<div class="lab">` 문장.
- 표의 줄: `<tr>` 한 줄이 표의 한 줄이다. `<tr class="hi">`는 강조한 줄이다.
- 그림 설명: 그림 바로 아래 `<figcaption>`.
- 글자 크기와 간격: 파일 맨 위 `<style>` 안에 있다. 단위는 A0 종이 위의 mm다. 예를 들어 제목은 `h1 { font-size: 22mm`이다.
- 그림 크기: `<figure class="slim">`은 그림을 단 너비의 90%로 그린다. `figure.slim img { width: 90%` 값을 바꾸면 된다.

## 그림을 다시 그리려면

그림 파일을 같은 이름으로 덮어쓰고 위 명령을 다시 돌린다.

| 그림 | 만드는 script |
|---|---|
| `bench_compact.png` | `scripts/arc/arc_results_figure.py --compact <다수결 값> --pooled-label "..." --single <모델 하나 값> --out .../bench_compact.png` |
| `arc_results.png` | `scripts/arc/arc_results_figure.py --out .../arc_results.png`. 포스터에는 안 들어가는 전체 결과 그림이다 |
| `known.png`, `main.png` | `scripts/arc/poster_figures.py` |
| `diagnosis.png` | `scripts/arc/diagnosis_figure.py` |
| `neo_architecture.png` | `docs/figures/`에서 복사한 것 |
| `rounds.png` | `docs/reports/2026-11-27-memory/`에서 복사한 것 |

도입부의 격자 그림 셋은 그림 파일이 아니라 원본 안의 `<svg>`다. 격자 한 칸이 12, 격자가 36 크기이고 물체는 `<rect ... fill="#1c2430"/>` 한 줄이다.

## 숫자의 출처

포스터에 적힌 숫자가 어느 실험에서 나왔는지는 `docs/reports/2026-12-13-for-review.md`의 표에 run 이름과 함께 있다. 발표된 방법의 값 가운데 CHARM, LoopViT, TRM은 2026-12-13에 검색으로 확인했고, VARC의 54.5와 GPU 시간은 11월 29일 조사 보고에서 가져온 값이다.

## 예전 생성 script

`scripts/arc/make_poster.py`는 이 원본의 첫 판을 만든 script다. 지금은 `poster_src.html`이 원본이므로 돌리지 않는다. 돌리면 `poster.html`이 예전 틀로 덮어쓰인다. 그때는 `build_poster.py`를 다시 돌리면 원본에서 복구된다.
