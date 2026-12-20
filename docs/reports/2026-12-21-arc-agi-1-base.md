# ARC-AGI-1 평가 과제를 푸는 바탕: Looped mdlARC

2026-12-21 00:05 KST, Claude Code가 썼다. 사용자가 12월 20일 밤에 "ARC-AGI-1 평가 과제를 풀어야 한다, 방향은 그대로 가져가면서"라고 지시했다. 이 문서는 무엇을 바탕으로 삼는지와 그 이유, 지금 막힌 곳, 다음 순서를 적는다. 아래 숫자 가운데 공개 방법의 값은 내가 저장소의 README와 spec 표, 저장해 둔 글에서 직접 읽은 것이다. 우리 GPU에서 재현한 값은 아직 없다.

## 바탕으로 삼는 것

Looped mdlARC다. 저장소는 github.com/mvakde/mdlARC이고 README에 ARC Prize 2026 논문상 2위라고 적혀 있다. 받은 곳은 `/data/minjun_dev/toy-NEO/arc/external/mdlARC`다.

| ARC-AGI-1 공개 평가 400개, 두 번 시도 | 값 | spec |
|---|---|---|
| 폭 384, 가운데 블록을 여섯 번 도는 모델, 1,890만 parameter | 68.38% | `specs/data_squeeze/arc1_d384x6.json` |
| 위에 확대 증강, 확대한 판, 후보 거르기, 우도로 순위 매기기 | 71.88% | `specs/paper/rearc_and_scale/` |
| 위에 RE-ARC 학습 자료 | 81.38% | `specs/paper/rearc_and_scale/arc1_d384x6_rearc.json` |
| 폭 256, 840만 parameter, seed 둘 | 66.25%와 62.00% | `specs/data_squeeze/arc1_d256x6.json` |

글에 적힌 비용은 70%짜리 모델이 H200 한 장으로 3.7시간이다. RE-ARC를 넣은 81%짜리의 시간은 내가 읽은 범위에 없었다.

방법은 이렇다. 과제 하나를 token 열 하나로 편다. 시연 pair들, test 입력, 그리고 모델이 한 칸씩 써 내려가는 test 출력이다. 시연 pair는 pair마다 따로 묶여 자기 pair와 test 입력만 보고, test 쪽은 모든 시연을 따로 정규화한 attention으로 읽는다. 위치는 행, 열, 그리고 격자의 종류 넷으로 된 3차원 RoPE다. 블록 여덟 개 가운데 가운데 넷을 여섯 번 돈다. 과제마다의 parameter는 없고, 답할 때 weight를 고치지 않는다. 답은 대칭과 색 순열로 바꾼 80개 판에서 시연 하나씩을 빼고 풀어 다수결한다.

학습 자료는 ARC-AGI-1 학습 과제, ARC-AGI-1과 이름이 겹치지 않는 ARC-AGI-2 과제, ConceptARC, 그리고 평가 과제의 시연 pair다. 평가 과제의 test 출력은 들어가지 않는다. `dataset_building_scripts/build_datasets.py`의 `_build_style_outputs`에서 직접 확인했다. 평가 과제는 답이 빠진 `eval_challenges`로만 들어가고 답은 채점용 `solutions.json`에만 있다.

## 왜 이것인가

첫째, 공개 코드로 가장 높다. 우리 30칸 모델은 하나가 38.9에서 41.1%, 24개 다수결이 49.1%다. 11월의 조사에서 견줄 대상으로 삼은 VARC가 54.5%, LoopViT가 65.8%다.

둘째, 우리 방향과 가장 닮았다. 시연을 읽어 규칙을 얻고, 깨어 있을 때는 확정된 weight로 답한다. 새 과제의 지식은 그 과제의 시연을 학습 자료에 넣는 것, 곧 잠으로만 weight에 들어간다. 시연 pair를 pair마다 따로 읽는 부분이 programmer이고, test 입력에서 출력을 쓰는 부분이 executor다. 과제마다 학습되는 embedding이 없다는 점이 TRM과 CHARM 계열과 다르다.

셋째, 사용자가 세 번 말한 규칙이다. 되는 방법을 통째로 옮겨 실제 벤치마크에서 먼저 돌리고, 분석은 그 실행에서 한다.

조건을 분명히 적는다. 이 방법은 평가 과제의 시연을 답하기 전에 학습에 넣는다. 11월 조사에서 "미리 넣어 학습하는 계열"이라고 부른 쪽이고, VARC처럼 과제를 받은 뒤 과제마다 고치는 계열과 조건이 다르다. 시연을 학습에 넣지 않고 읽기만 한 값은 ARC-AGI-1에서는 저자의 글에 없다. 11월 조사 기록의 12.5%는 저자의 글 부록 A.4를 다시 읽어 보니 ARC-AGI-2의 검증 과제 40개에서 잰 값이었고, 같은 자리에서 시연으로 전체를 학습하면 32.5%였다. ARC-AGI-1에서 읽기만 한 값과 잠을 잔 뒤의 값은 두 단계 실행으로 우리가 직접 잰다.

## 방향을 그대로 가져가는 길

1. 재현. spec 그대로 우리 GPU에서 81.38%가 나오는지 본다. 나오지 않으면 다른 것을 얹지 않는다.
2. 잠으로 나누기. 평가 과제의 시연 없이 사전 학습한 모델이 평가 과제를 읽기만 해서 푸는 값, 그 뒤 평가 과제의 시연으로 잠을 잔 값을 잰다. 한꺼번에 학습한 81%와 견준다.
3. 순서대로 쌓기. 평가 과제를 묶음으로 나눠 차례로 재우고, 잠을 받는 문을 둔다. 재는 것은 둘이다. 옛 묶음이 지켜지는가, 그리고 아는 과제가 늘수록 다음 묶음을 읽기만 해서 푸는 비율이 오르는가다. 뒤의 것이 이 연구가 보이려는 성질이다.
4. 그 위에 NEO의 부품을 넣는다. 시연을 읽은 결과를 code의 열로 좁히는 것과 codebook이다. 정답률이 떨어지지 않는 선에서만 넣는다.

## 지금 막힌 곳

받은 저장소의 코드를 실행하는 것을 Claude Code의 권한 검사가 두 번 막았다. 자료 받기 스크립트와, 이미 디스크에 있는 자료를 저장소의 함수로 묶는 스크립트다. 우회하지 않았다. 사용자의 허락이 필요하다.

허락 없이 해 둔 것. 실행 환경 `/data/minjun_dev/toy-NEO/arc/external/venv_mdlarc`에 torch 2.8.0과 flash-attn 2.8.3을 깔았고 우리 GPU에서 varlen attention의 forward와 backward가 도는 것을 확인했다. 자료 넷은 저장소가 고정한 commit으로 `/data/minjun_dev/toy-NEO/arc/`에 있다. ARC-AGI와 re-arc는 원래 있던 것이 같은 commit이었고, ARC-AGI-2와 ConceptARC는 git으로 받았다. 자료를 저장소의 형태로 놓는 스크립트는 `scripts/arc/external/mdlarc_assets.py`에 써 두었고 실행하지 않았다.

## 12월 21일 00:47, 실행을 걸었다

사용자가 00:20쯤 받은 코드의 실행을 허락했다. 환경은 두 번 고쳤다. torch 2.8에서는 저장소의 decode 컴파일이 실패했고, torch 2.14의 header는 flash-attn 2.8.3이 쓰는 C++17로 빌드되지 않았다. 저자가 Kaggle에서 쓴 것과 같은 torch 2.11.0에 CUDA 13 빌드를 깔고, flash-attn 2.8.3.post1을 우리 GPU 종류에 맞춰 소스에서 빌드했다. 환경은 `/data/minjun_dev/toy-NEO/arc/external/venv_mdl211`이다. 실행마다 저장소의 복사본을 따로 둔다. 저장소가 만든 자료를 `assets/` 한 곳에 쓰기 때문에, 자료 설정이 다른 실행이 같은 복사본을 쓰면 서로 덮어쓴다. 복사본은 `/data/minjun_dev/toy-NEO/arc/external/mdl_work/`, 결과는 `/data/minjun_dev/toy-NEO/runs_mdlarc/`, 우리가 쓴 spec은 `configs/arc_mdl/`에 있다.

| GPU | 실행 | spec | 한 epoch | 330 epoch |
|---|---|---|---|---|
| 0 | 81.38% 설정 그대로, seed 42 | 저장소의 `arc1_d384x6_rearc.json` | 143초 | 13.1시간 |
| 1 | 68.38% 설정 그대로 | 저장소의 `arc1_d384x6.json` | 57초 | 5.2시간 |
| 2, 5, 6 | 81.38% 설정의 학습 seed 43, 44, 45 | `rearc_s43.json` 등 | 152에서 156초 | 14시간쯤 |
| 3 | 두 단계, RE-ARC 있음 | `twostage_rearc.json` | 141초 | 12.9시간, 그 뒤 잠 180 epoch |
| 4 | 두 단계, RE-ARC 없음 | `twostage_base.json` | 44초 | 4.0시간, 그 뒤 잠 180 epoch |

두 단계 실행은 평가 과제의 시연 없이 사전 학습하고, 평가 과제를 읽기만 해서 답한 값을 잰 뒤, 평가 과제의 시연으로 모든 weight를 180 epoch 학습하고 다시 잰다. 잠의 설정은 저자의 글 부록 A.4의 것이다. NorMuon 0.0008, AdamW 0.00014, 같은 모양의 일정이다. seed 셋은 두 가지에 쓴다. 저자의 폭 256 모델이 seed 둘에서 66.25와 62.00%로 4점 벌어졌으므로 재현값의 흔들림을 알아야 하고, 모델 넷의 후보를 합쳐 다수결하면 하나보다 오를 수 있다. 모델 하나의 후보 안에 정답이 있는 비율이 저자 값으로 88.0%다.

RE-ARC가 있는 실행은 GPU 메모리를 85GB까지 쓴다. 한 장에 하나만 돈다.
