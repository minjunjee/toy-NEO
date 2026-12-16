# toy-NEO

랩의 NEO를 넓히는 연구의 작업 공간이다. NEO는 전과 후의 state만 보고 그 사이의 변화를 code의 program으로 설명하는 world model이다. 이 연구의 질문은 그런 설명이 쌓일 수 있는가, 곧 아는 것이 많을수록 다음 과제를 싸게 배우는가다. 통제된 grid world에서 시작해 ARC-AGI-1로 옮겼다.

## 처음 보는 사람은 여기부터

1. `docs/reports/2026-12-13-for-review.md`: 검토를 위한 정리. 주장, 실험과 숫자, 약점과 실수, 검토자에게 묻는 것, 파일 지도가 한 문서에 있다.
2. `docs/reports/2026-12-11-stream/poster/poster.pdf`: 2026-12-13에 낸 포스터. 고치는 법은 같은 폴더의 `README.md`에 있다.
3. `docs/reports/2026-12-11-stream/poster/arc_results.png`: ARC-AGI-1에서 낸 숫자 전부를 종류별로 나눈 그림.

## 더 깊이

- `docs/HANDOFF.md`: 지금 상태와 도는 실험.
- `docs/reports/`: 날짜별 보고서. grid world는 11월 20일부터 27일, ARC는 11월 28일부터다.
- `docs/research-log.md`: 시각별 기록. `docs/decisions.md`: 정한 것과 이유.
- `docs/arc-agi-1-frontier-and-bottlenecks.md`: 발표된 방법의 조사.
- `CLAUDE.md`: 작업 규칙.

## 코드

- `src/`: 모델과 부품, 데이터, 학습. 부품은 이름으로 등록한다. ARC 모델은 `src/models/neo_arc*.py`다.
- `scripts/arc/`: ARC 실험의 평가, 진단, 그림. `scripts/babytheorist/`: grid world 실험.
- `configs/`: run의 설정. `tests/`: `CUDA_VISIBLE_DEVICES= python -m pytest -q tests`.
- `runs/`와 `data/`는 git에 없다. 서버의 `/data/minjun_dev/toy-NEO` 아래에 있다.
