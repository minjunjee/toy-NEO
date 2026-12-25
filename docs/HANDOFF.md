# 인수인계

## 2026-12-25 20:07, 처음 보는 과제를 code의 조합으로 풀고 그 뜻을 지키며 배우는지 보는 실험계획서가 승인을 기다린다

Claude Code가 클라우드 세션에서 썼다. 먼저 `docs/reports/2026-12-25-new-tasks-plan.md`를 읽는다. 24일의 계획과 25일 14:48의 계획을 대신한다. 서버에서 도는 학습은 연구 로그의 25일 항목에 있다.

- 된 것. 계획서. 조작 27종류를 연습하되 평가 과제를 보지 않는 학습의 실행 스크립트 `scripts/arc/external/mdlarc_neo_known_run.sh`의 `PRACTISED=1`, 그 신경망이 codebook을 고정한 채 평가 과제를 배우는 `mdlarc_neo_replay_run.sh`. 배우기 전에 아는 program을 셋까지 이어 평가 과제를 푸는 `scripts/arc/lists/known_lists.py`, 배운 뒤 지켜진 것을 재는 `scripts/arc/lists/kept_tasks.py`. 맞는 조작을 이어 풀 수 있는 과제를 센 `scripts/arc/lists_ceiling.py`, 연습할 조각과 시험할 짝을 정한 `scripts/arc/shared_pieces_practice.py`. 모두 CPU에서 작은 신경망이나 실제 과제의 격자로만 돌려 봤다. GPU에서는 아주 짧은 학습부터 한다.
- 도는 것. 이 세션이 건 것은 없다.
- 사용자가 정할 것. 계획서 1절의 새 과제 학습과 조각 연습. 조각 연습은 풀이를 자른 자리와 고른 칸을 모델에게 보여 준다. 승인되면 `docs/decisions.md`에 적고 계획서 부록의 순서로 돌린다.
- 먼저 볼 것. 서버의 `neo_on_arc_rearc_bank_all6_s42`가 연습한 조작 22종류를 75% 이상 맞히는지. 그래야 새 과제 학습을 시작한다. 조각 연습은 코드 네 가지를 먼저 만들어야 시작할 수 있다. 조각 24개로 문제를 만드는 것, 다 배운 모델에서 이어서 시작하는 것, 조각마다 program 하나를 정해 재는 것, 짝을 모두 실행해 보는 것이다.
- push. 이 세션은 `claude/serene-pascal-bg1668`에만 올린다. 서버에서 받는 명령은 계획서 부록에 있다.

## 2026-12-24 20:33, 조각을 이은 과제로 학습하는 실험계획서

이 계획은 그대로 돌리지 않는다. 사용자가 서버의 Claude Code에게 참고로 주었고, 서버가 25일에 검토를 끝내 `docs/reports/2026-12-25-parts-of-rules/`에 적었다. 거기서 나온 고르기와 하기의 학습은 25일 12:42에 시작했고 15:11에 멈췄다. 아래는 그때 적은 내용이다.

Claude Code가 클라우드 세션에서 썼다. 먼저 `docs/reports/2026-12-24-composable-codes-plan.md`를 읽는다. 그 앞의 사정은 `docs/research-log.md`의 24일 항목과 `docs/reports/2026-12-23-neo-on-arc-design.md` 11절부터 14절에 있다.

- 된 것. 계획서, 자료 생성기 `scripts/arc/joined_tasks.py`, 모델 코드의 패치 `scripts/arc/external/mdlarc_neo_joined.patch`, 자료와 학습과 측정의 스크립트 `scripts/arc/external/mdlarc_neo_joined_{make,run,measure}.sh`, 측정 `scripts/arc/mdl_joined.py`, 판정 `scripts/arc/mdl_joined_verdict.py`. CPU에서 작은 규모로만 돌려 봤다. GPU에서는 짧은 시험부터 한다.
- 도는 것. 이 세션이 건 것은 없다. 서버에서 도는 run은 연구 로그의 24일 14:30부터 17:45 항목에 있다.
- 사용자가 정할 것. 계획서 1절의 세 가지. 승인되면 `docs/decisions.md`에 적고 계획서 10절의 순서로 돌린다.
- push. 이 세션은 `claude/serene-pascal-bg1668`에만 올린다. 서버에서 받는 명령은 계획서 10절에 있다.

## 2026-12-16 16:10, 두 트랙 8시간 자율 진행

Claude Code가 썼다. 먼저 `docs/reports/2026-12-16-two-track-summary.md`를 읽는다. 진행 기록은 `docs/reports/2026-12-15-autoresearch-log.md`의 16일 13:20 이후 항목, 설계는 `docs/reports/2026-12-16-arc-stage3-programmer-design.md`와 `docs/decisions.md`의 16일 07:57 항목이다.

- 된 것. ARC 타입 상태 Phase B의 단계 2가 ARC 학습 과제 89에서 92개를 재현한다. 단계 3의 생각하는 programmer가 ARC 평가 과제 210개 중 8개를 test까지 맞혔다. 순서대로 쌓기의 통제된 비교 표, 표준 기준선 DER++와 code 고정과 EWC, COGITAO 파라미터를 맞춘 end-to-end 기준선이 찼다.
- 안 된 것. 단계 3의 문턱 15개를 넘지 못했다. 병목은 새 과제에서 정답 연산의 순위다. 과적합 억제 처방은 검증에서 나아지지 않았다. 사슬 재생은 codebook 24에서 평균 5.1점 올렸지만 seed 하나가 내려 확정하지 못했다.
- 도는 것은 없다. GPU 여덟이 비어 있다. 17:31까지의 결과가 요약 문서에 모두 들어 있다. 덧붙인 시험: 뒤집은 순서에서 사슬 재생은 65.0에서 20.6%로, code마다 adapter는 23.1%로 내렸고, codebook 12는 98.1%다.
- 사용자가 정할 것. 단계 3의 다음 길, 평가 210개를 다시 돌릴지, 순서대로 쌓기 표를 논문용으로 어디까지 넓힐지.
- push는 사용자가 `cd /home/minjun_dev/toy-NEO && git push`로 올린다.

## 2026-12-15 06:50, 72시간 자율 연구 첫 밤의 끝

Claude Code가 썼다. 먼저 `docs/reports/2026-12-15-autoresearch-log.md`의 15일 02:40 이후 절들을 읽는다. 밤의 숫자는 `docs/reports/2026-12-15-night/summary.json`에 모았고 `bash runs/queue/page.sh "<설명>"`이 결과 페이지의 맨 위 절로 그린다.

- 된 것. 매 걸음 executor가 원래 입력을 보지 않게 하자 비지도 선택기가 네 split, seed 셋에서 test 평균 98.32%다. 원래 입력을 볼 때 83.03%였다. 같은 선택기로 순서대로 넷 단계를 쌓는 실행은 기억 예시의 마스크를 잠이 시작한 선택기의 마스크 가까이 두는 항을 더해 세 seed 모두 넷째 잠을 통과했고 97.67%다. 변환 20개의 어려운 변형에서 codebook 32 단일 학습 97.39%, 넷 단계로 쌓아 96% 안팎, 논문 MLC 88.10%.
- 바뀐 결론. 기억의 code 지키기는 codebook 16에서만 돕는다. codebook 24에서 세 seed 평균 90.81%로 규칙 없는 94.67%보다 낮고, 어려운 변형에서는 차이가 없다. 순서를 뒤집은 사슬은 세 seed 95.7, 54.6, 44.8%다. 넷째 단계의 test 하락은 언제나 맞는 code 둘의 사슬이 중간 격자에서 틀리는 만큼이다. `scripts/carc/chain_codes.py`.
- 닫은 것. 표시 없는 학습은 원래 입력을 빼도 56.33%로 오르지 않는다.
- 외부 기준. MLC를 단일 규칙 자료로 저자의 300 epoch 일정에서 60 epoch까지 학습한 seed 셋이 단일 규칙 검증 평균 96.56%, 처음 보는 조합 test 평균 0.68%다. 같은 예시로 학습한 우리 모델 96.67%. 학습률 일정을 줄이면 MLC는 아무것도 배우지 못한다. `runs/mlc_joint_long_s*/result.json`.
- 도는 것은 없다. GPU 여덟이 비어 있다.
- 사용자가 정할 것. 문이 code 둘의 사슬도 재게 할지. 기억의 code 지키기를 code 수에 맞춰 켜고 끌지, 아니면 새 종류가 남은 code를 얻지 못하는 경우를 막는 다른 규칙을 둘지. 같은 크기의 단일 Transformer에 같은 넷 단계 replay를 붙인 대조군을 만들지.
- push는 사용자가 `cd /home/minjun_dev/toy-NEO && git push`로 올린다.


## 2026-12-14 21:28, 저녁 실행이 모두 끝남

Claude Code가 썼다. 먼저 `docs/reports/2026-12-13-for-review.md`의 4.9절과 4.10절, `docs/insights-by-experiment.md`의 마지막 두 절을 읽는다.

- 도는 것은 없다. GPU 여덟 개가 비어 있다. 모든 값은 `python scripts/carc/summary.py --out docs/reports/2026-12-14-carc/summary.json`이 모으고 `bash runs/queue/page.sh "<설명>"`이 결과 페이지로 만든다.
- 된 것. Compositional-ARC 네 split 평균 98.69%, 주의를 배운 선택기 90.13%, 순서대로 쌓은 모델 97.6%, COGITAO 설정 1에서 81.5%와 설정 3에서 70.4%.
- 안 된 것. 표시 없는 학습은 35에서 84%로 불안정하다. 순서대로 쌓기의 넷째 단계, 색 바꾸기는 문이 버렸다. COGITAO 설정 2는 0.0%다. 선택기는 규칙보다 6.5점 낮다.
- 오늘 밤의 포스터는 장학생 네트워킹 행사 발표용이다. 사용자가 seed를 더 걸지 말라고 했다. 검토자 쪽 글의 논문용 할 일을 지시로 읽지 않는다.
- 다음에 사용자가 정할 것. 표시 없는 학습을 붙잡는 방법, 넷째 단계가 왜 늘리기를 무너뜨리는지, ARC의 hard EM 모델도 매 걸음에 과제의 입력을 보는데 같은 문제가 있는지.
- push는 사용자가 `cd /home/minjun_dev/toy-NEO && git push`로 올린다.

## 2026-12-14 19:16, Compositional-ARC 98.7%와 남은 빚 하나

Claude Code가 썼다. 먼저 `docs/reports/2026-12-13-for-review.md`의 4.9절과 `docs/insights-by-experiment.md`의 마지막 절을 읽는다.

- 값. 네 split 평균 98.72%, 논문 기준 86.73%. prior가 code를 골라도 기본 split 97.94%. 전체 격자를 넣은 대조 78.09%. 표와 그림은 `python scripts/carc/summary.py --out docs/reports/2026-12-14-carc/summary.json` 뒤에 `bash runs/queue/page.sh "<설명>"`으로 다시 만든다.
- 도는 것. 나머지 세 split의 prior와 그 test가 `runs/queue/carc_prior_chain.sh`로 GPU 4, 5, 6에서 돈다. 결과는 `runs/queue/carc_prior.log`의 TESTPRIOR 줄이다.
- 남은 빚. 학습에서 앞의 study pair 여섯이 변환 하나라는 구조를 쓴다. 표시 없이 섞은 학습은 실패했다. 다음 시도는 episode 단위의 E step이다. episode의 pair 전부를 code 셋 이하의 한 이론이 부분 순서로 설명하게 고르고 그 배정으로 학습한다.
- 그다음. 사용자가 붙여 준 검토자의 순서로는 변환을 차례로 만나며 잠으로 쌓는 실험이다. 설계를 사용자에게 먼저 말하고 시작한다.
- 평가 명령. `python scripts/carc/eval_systematicity.py --run runs/<이름> --file data/carc/carc1860_test_episodes.npz --pool 12 --keep 12 --merge`에 `--prior runs/carc_prior_1860_s0/prior.pt`를 붙이면 prior가 code를 고른다. `--leave-one-out`은 study pair를 하나씩 빼고 묻는다.

## 2026-12-14 16:45, Compositional-ARC로 옮김

Claude Code가 썼다. 먼저 `docs/decisions.md`의 마지막 항목을 읽는다.

- 사용자가 검토자와의 대화를 붙여 주었다. 우리 모델이 잘하는 것을 숫자로 보일 벤치마크가 필요하다는 것이고, 검토자가 권한 Compositional-ARC를 원문과 데이터로 확인한 뒤 올렸다. 넘을 값은 논문의 5.7M 모델 78.26%, 네 split 평균 86.73%다.
- 데이터는 `/data/minjun_dev/toy-NEO/arc/carc/split_seed_1860`에 받았고 `python scripts/carc/prepare_carc.py --root <그 폴더> --out data/carc --name carc1860`이 변환한다. config는 `configs/carc/`, 학습은 `bash runs/queue/carc_train.sh <GPU uuid> <config 이름>`, 평가는 `python scripts/carc/eval_systematicity.py --run runs/<이름> --file data/carc/carc1860_test_episodes.npz`다.
- 도는 것. GPU 여덟에 seed 셋과 변형 다섯. 24,000스텝이 31분이고 배치 256만 93분이다. 끝나면 `runs/queue/carc_eval_after.sh`가 test 전체로 채점해 `runs/queue/carc_eval.log`에 적는다.
- 다음. seed 평균이 78.26%를 넘으면 나머지 세 split을 받아 같은 설정으로 돌린다. 그다음은 빚 첫째, 곧 query에 어떤 code가 걸리는지를 배우는 prior다.

## 2026-12-14 13:40, 풀이 program으로 센 천장과 다음 설계의 갈림

Claude Code가 썼다. 먼저 `docs/insights-by-experiment.md`의 마지막 절과 `docs/reports/2026-12-13-for-review.md` 4.8절의 끝을 읽는다.

- 가장 중요한 값. state가 격자만 넘기는 걸음별 모델로는 학습 과제 400개 가운데 39개만 다른 과제의 연산으로 조립된다. 평가 과제에서 code 둘까지 전수 탐색하면 210개 중 3개, 48,000스텝 모델의 탐색은 12개다. 이 형태로 처음 보는 과제를 더 푸는 실험은 더 걸지 않는다.
- state가 넘기는 것을 늘리면 27에서 67%까지 오르지만 program이 12에서 22걸음이 된다. 어느 형태에서도 과제마다 그 과제에만 있는 연산이 한두 개다. 도구는 `python scripts/arc/trace_memory.py --dsl /data/minjun_dev/toy-NEO/arc/re-arc --train data/arc/rearc_train_30.npz`이고 `--load-constants`가 상수를 state에서 읽는 쪽이다. CPU로 1분이 안 걸린다.
- 사용자가 정할 것. 객체별 값을 든 state와 객체마다 도는 걸음을 가진 모델을 지을지, 과제마다 새 code를 싸게 배우는 쪽을 주 경로로 둘지. 사용자의 답을 받기 전에는 새 모델을 짓지 않고 새 학습을 걸지 않는다.
- 도는 것은 없다. 14:47에 이 계열의 실행이 모두 끝났다. 긴 실행의 72,000스텝은 학습 episode의 pair 재현 24.3%, 평가 과제에서 확인된 program 15개, 얼린 채 아는 code만으로 8.8%, 새 code로 11.2%다. 깊은 executor와 128차원 code 변형은 얼린 값을 움직이지 못했다. ARC 테스트는 `OMP_NUM_THREADS=32`로 23분이 걸리고 289개가 통과한다.
- 결과 페이지는 `bash runs/queue/page.sh "<첫 줄 설명>"`으로 다시 만들고 같은 경로로 https://claude.ai/artifact/B1Z3pmxK17mkyubmSCRfsP 에 올린다.
- push는 사용자가 `cd /home/minjun_dev/toy-NEO && git push`로 올린다.

## 2026-12-14 09:25, hard EM 모델의 첫 결과와 chain

Claude Code가 썼다. 먼저 `docs/reports/2026-12-13-for-review.md`의 4.8절과 주장 표, `docs/insights-by-experiment.md`의 마지막 절을 읽는다.

- 결과 한 줄씩. code를 실행으로 고르면 한 걸음 816개의 재현이 24,000스텝에 56%, 72,000스텝에 74%이고 기존 방식은 37%다. 학습한 과제의 새 입력에서 탐색으로 확인된 program은 7에서 14%다. 평가 과제 210개에서는 0에서 4개다. 얼린 채 새 code를 맞추는 값은 5에서 6%로 기존 방식의 22%보다 낮다. 과제 전체를 code 하나로 배우는 변형 `whole_as_one`은 얼린 지표를 올리지 못했다.
- 가장 중요한 값. hard EM 모델 위의 chain 셋, 잠 뒤에 만난 과제 419개에서 과제별 학습이 잠 없는 같은 모델보다 +4.9점, 구간 +1.9에서 +8.0이다. 기존 방식 chain에서는 -0.2였다. 도구는 `scripts/arc/stream_gain.py`다. 이 모델이 과제 전체를 잠에서 처음 배운다는 설명과 갈리지 않았다.
- 도는 것. 대조 chain `stream16em_whole_s0`은 GPU 5, `stream16em_whole_s1`은 GPU 3, 그 기준값은 GPU 2와 GPU 0에서 `runs/queue/em_member_whole_s*.log`로 나온다. 가려내기 모델 위의 chain `stream16em_screen_s0`은 GPU 7, 그 기준값은 GPU 1이고 둘 다 code 전부를 시도하는 설정이라 10시 반쯤 끝난다. seed 1 chain은 GPU 6에서 넷째 묶음이다. 64칸 code 표가 GPU 4에서 돈다. 다 끝나면 `python scripts/arc/stream_gain.py`에 chain과 바탕 모델을 `runs/stream16em_X=runs/arc16_neo_em_X` 꼴로 넣어 다시 계산한다.
- 다음 설계의 후보. 과제 전체에서도 code 하나가 아니라 program을 실행으로 고르는 E step. 색 같은 인자를 따로 받는 code. 더 길고 깊은 학습. 사용자가 정한다.
- 규칙. 1시간 넘는 실행은 걸기 전에 몇 스텝을 부분별로 잰다. 학습은 `scripts/arc/profile_step.py --parts`, 깨어 있는 단계는 `wake_block.py`가 단계별 초를 찍는다. 설정이 다른 모델은 따로 잰다. 평가를 학습과 같은 GPU에 두지 않는다. GPU 하나에 프로세스를 넷 넘게 두지 않는다.
- 결과 페이지는 `scripts/arc/em_report_page.py`가 만들고 https://claude.ai/artifact/B1Z3pmxK17mkyubmSCRfsP 에 올린다.
- push는 권한 분류기가 막는다. 사용자가 `cd /home/minjun_dev/toy-NEO && git push`로 올린다.

## 2026-12-14 05:40, 걸음의 code를 실행으로 고르는 모델이 주 실험

Claude Code가 썼다. 먼저 `docs/reports/2026-12-13-for-review.md`의 4.6절 끝과 4.8절, `docs/decisions.md`의 마지막 항목을 읽는다.

- 방향. 사용자가 14일 새벽에 두 가지를 짚었다. 과제마다 code 하나인 모델에 계속 손대는 것은 목표와 반대라는 것, 그리고 grid world에서 transfer를 올린 설정을 ARC에 다 가져오라는 것이다. 과제마다 code 하나인 모델에는 새 실험을 걸지 않는다. 돌고 있는 `arc64_patch_s0`만 이름 붙은 비교 대상으로 남긴다.
- 새 모델. `src/models/neo_arc_em.py`와 `src/methods/neo_arc_em.py`다. 한 걸음 episode의 code를 executor가 code 전부를 실행해 고르고, programmer는 그 이름을 맞힌다. 과제 전체는 programmer의 program이 모든 pair를 재현했을 때만 학습한다. 꿈은 programmer만 가르친다.
- 도는 것. GPU 5 `arc16_neo_em_s0`, GPU 6 `arc16_neo_em_s1`, GPU 1 `arc16_neo_em_screen_s0`, GPU 3 `arc16_neo_em_cand_s0`, GPU 4 `arc64_neo_em_s0`. 모두 24,000스텝, 8,000스텝마다 저장한다. 16칸은 07:00에서 07:50, 64칸은 08:10쯤 끝난다. checkpoint마다 `runs/queue/em_after.sh`가 탐색 평가 `scripts/arc/search_eval.py`를, `runs/queue/code_table_after.sh`가 code와 함수의 표 `scripts/arc/code_table.py`를 돌린다. 기록은 `runs/queue/em_after_*.log`와 `runs/queue/code_tables.log`다. GPU 2는 `arc64_patch_s0`, GPU 7은 `arc16_neo_thin_s1`과 `arc16_neo_plain_s0`, GPU 0은 `arc30_barc_objects_s0`의 벤치마크다.
- 다음. 16칸 hard EM 모델이 끝나면 얼린 측정과 깨어 있기와 잠의 chain을 이 모델 위에서 돌린다. `runs/queue/wake_sleep_chain3.sh`의 weight 학습 단계는 모델의 학습 모드 forward를 부르므로 이 모델에서는 그대로 돌지 않는다. 새 code 단계와 잠부터 맞춘다.
- 잠을 고친 chain의 결과. 옛 과제를 지키고 만난 과제를 weight에 담지만 다음 과제를 싸게 만들지는 못했다. 4.6절 끝의 표다.
- 벤치마크. `arc30_barc_slept_s0`이 41.1%로 모델 하나 최고다. 다수결은 49.1%에서 움직이지 않았다. 포스터 숫자는 그대로다.
- 속도. 새 모델을 걸기 전에 `scripts/arc/profile_step.py`로 한 스텝을 쪼개 잰다. 서버는 256 thread에 메모리 1.5TB이고 전처리는 여러 프로세스로 나눈다.
- push는 권한 분류기가 막는다. 사용자가 `cd /home/minjun_dev/toy-NEO && git push`로 올린다.

## 2026-12-13 22:10, 포스터 최종판과 완성품 run

Claude Code가 썼다. 포스터 마감은 13일 23:59이고 사용자가 직접 낸다.

- 포스터. `docs/reports/2026-12-11-stream/poster/poster.html`이 원본이고 같은 폴더의 `poster.pdf`가 A0 한 장으로 렌더링한 것이다. `scripts/arc/make_poster.py`가 만들고 `runs/queue/render_poster.sh <폴더>`가 `/data/minjun_dev/toy-NEO/tools/browsers`의 Chromium으로 PNG와 PDF를 낸다. 쪽수가 1인지 꼭 확인한다. 숫자는 `poster/performance.json`에서 읽는다. 저자 줄은 "Minjun Jee, MLML Lab, KAIST"이고 사용자 확인을 받지 못했다.
- ARC 평가 과제 400개의 최종 값. 스무 결과에 평가 과제 300개의 예시 pair를 잠에서 굳힌 모델 넷을 더한 다수결이 두 번 시도 49.1%, 한 번 시도 45.0%다. 모델 하나는 재운 모델 `arc30_stream_sleep3_s0`의 40.2%가 가장 높다. 후보 다섯 안에 정답이 있는 test는 59.2%다. 다수결은 `runs/queue/final_pool.sh`가 한 번에 계산한다.
- 16칸 모델, 평가 과제 210개, 벤치마크 방식. 과제마다 code 하나 32.9%, 걸음 넷 codebook 32.1%, 연속 code 34.0%, 완성 모델 seed 셋 평균 25.3%다. 걸음마다 code를 고르는 것이 정답률을 올리지 못했다.
- 도는 것. 완성품 run이 GPU 1, 2, 3, 4에서 돈다. `runs/queue/wake_sleep_chain.sh`가 평가 과제 210개를 네 묶음으로 만나며 `scripts/arc/wake_block.py`로 깨어 있는 단계를, `scripts/arc/sleep_prepare.py`와 `scripts/train.py`로 잠을 돌린다. 기록은 `runs/queue/stream16_*.log`와 `runs/stream16_*/`에 쌓인다. 0시 반쯤 끝난다. 끝나면 묶음마다의 정답률, 어느 단계가 답했는지, 잠 뒤에 얼린 채 푸는 비율, 문이 받았는지를 이 run에서 분석한다.
- 일하는 방식. 사용자가 세 번째로 바텀업을 지적했다. 된 방법 전체를 예상되는 문제에만 맞춰 바꿔 바로 돌리고 분석은 그 run에서 한다. 부품별 대조부터 제안하지 않는다.
- GPU 0, 6, 7은 포스터 작업에만 허락받았다. 완성품 run은 1에서 5만 쓴다.
- push는 권한 분류기가 막는다. 사용자가 `cd /home/minjun_dev/toy-NEO && git push`로 올린다.

## 2026-12-13 15:40, NEO를 L2T 방식대로 ARC에

Claude Code가 썼다. 사용자가 13일 16시까지 자율 연구를 맡겼고 그 뒤에도 GPU를 채워 계속 돌리라고 했다. 보고서 `docs/reports/2026-12-11-stream.md`의 20절을 먼저 읽는다.

- 바뀐 방향. 과제마다 code 하나를 쓰는 모델은 Learning to Theorize 논문의 비교 기준이었다. 랩 NEO의 rollout을 ARC로 옮긴 `src/models/neo_arc_l2t.py`를 만들었다. 걸음마다 programmer가 지금 state와 목표 state로 operation을 내고, codebook으로 양자화해 executor가 한 걸음 적용하며, 길이는 MDL로 고른다. 평가는 `scripts/arc/l2t_eval.py`로 weight를 얼리고 예시를 support로 test에 옮긴다.
- 진단 도구. `scripts/arc/code_role.py`, `code_nearest.py`는 과제 단위 code가 과제 이름이라는 것을, `trace_steps.py`, `step_codes.py`, `step_search.py`는 단계 단위로 학습하면 code가 조작이 되는 것을 잰다. 단계 데이터는 `data/arc/steps16*.npz`와 입력을 맥락으로 단 `csteps16*.npz`다.
- 도는 것. GPU 1 `arc16_l2t_free_long_s0`, GPU 2 `arc16_l2t_mix_s0`, GPU 3 `arc16_l2t_book_mdl08_s0`, GPU 4 `arc16_l2t_book_long_s0`, GPU 5 `arc16_l2t_book_all_s0`. 20,000스텝짜리는 16시 40분쯤, 60,000스텝짜리는 18시 40분쯤 끝난다. 끝나면 `runs/queue/l2t_eval_after.sh`가 평가한다. 로그는 `runs/queue/l2t_eval_*.log`다. 긴 두 run은 평가 줄을 아직 걸지 않았다.
- push는 권한 분류기가 막는다. 사용자가 `cd /home/minjun_dev/toy-NEO && git push`로 올린다.

## 2026-12-12 22:35, 자율 연구의 끝

Claude Code가 썼다. 12일 23:59까지의 자율 연구를 마무리한다. 먼저 `docs/reports/2026-12-11-stream.md`의 7절 결론, 18절 오후 결과, 19절 사후 학습과 벤치마크를 읽는다. 지금까지의 결과와 흐름을 한 번에 정리한 글은 `docs/reports/2026-12-12-summary.md`이고 17절 이전까지다. 포스터 초안은 16절이고 그림은 `docs/reports/2026-12-11-stream/poster/`의 `known.png`, `main.png`, `replay.png`, `stacked.png`, `reuse.png`가 중심이다.

- 결론. 잠의 replay가 옛것을 지키고, 재운 과제는 싸지고, 아는 것이 많을수록 새 과제를 예시 4개로 더 배운다. 모델은 규칙이 아니라 본 state를 저장하고 이것이 ARC 평가 과제 40%의 병목이다. 40% 모델의 실패 4분의 3이 예시를 다 재현하고도 test를 틀린 과제다.
- 벤치마크. 40% 모델 하나 38.9%, 사후 학습 모델 36.4와 37.4%, 11월의 열세 결과 다수결 46.2%, 물체 encoder 사후 학습 모델을 더하면 47.1%다. 다수결은 `scripts/arc/vote_together.py`에 `runs/queue/pool13.txt`의 파일과 새 결과를 넣는다.
- 벤치마크 방식의 비교. re-ARC만 같은 스텝 더 학습한 대조는 38.6%로 40% 모델과 같다. 섞은 데이터가 사후 학습 모델을 깎았다. 30칸 메인 흐름의 마지막 모델은 대조보다 두 번 시도 +3.4 [+0.4, +6.4]다. 같은 측정에서 출발점 28.7%, 처음부터 400개로 사전 학습한 모델 29.8%, 잠으로 400개까지 쌓은 모델 31.9%다. 결과 파일은 각 run의 `sleep/half0_s100_free.json`과 `half1_s100_free.json`이다.
- 표 도구. `scripts/arc/main30_table.py`, `known_table.py`, `known30_table.py`, `rule_table.py`, `stack30_table.py`, `scale30_table.py`.
- 새 부품. `src/components/object_encoder.py`의 `object_token_embed`. 물체 안에서의 위치를 칸마다 더하고 0에서 시작한다.
- 다음 방향. 사전 학습의 규칙 종류를 늘리는 것과 규칙이 예시보다 싸게 저장되게 하는 것. 언어 모델이 쓴 생성기 과제 데이터 BARC의 `data_100k.jsonl`을 `/data/minjun_dev/toy-NEO/arc/barc/`에 받다가 336MB에서 멈췄다. 마지막 줄이 잘려 있으니 다시 받아야 한다. 과제마다 입력 생성 코드와 풀이 코드가 있고, 그 코드는 아직 실행하지 않았다. 실행할 때는 격리된 환경에서 한다.
- push는 권한 분류기가 막는다. 사용자가 `cd /home/minjun_dev/toy-NEO && git push`로 올린다.

## 2026-12-12 14:25, 30칸 메인 흐름

Claude Code가 썼다. 사용자가 곁가지 대신 메인 실험을 다 돌리자고 해서 30칸 메인 흐름을 걸었다. 설계와 까닭은 `docs/decisions.md`의 같은 날짜 항목에 있다.

- 도는 것. `runs/queue/main_chain.sh`가 GPU 1에 예시 전부 줄, GPU 4에 예시 4개 줄, GPU 2에 대조 줄을 돌린다. 과제 100개 사전 학습이 15시 40분쯤 끝나면 시작해서 잠 하나에 한 시간쯤, 19시쯤 끝난다. 로그는 `runs/queue/main_*.log`다. 평가는 `runs/queue/eval_worker.sh`가 GPU 5와 400개 사전 학습 뒤의 GPU 3에서 맡는다. 로그는 `eval_worker_gpu*.log`다.
- 기준선. 30칸 사전 학습 100, 200, 300, 350 둘, 400개. 400개는 GPU 3에서 17시쯤 끝난다.
- 표와 그림은 아직 없다. `scripts/arc/scale30_table.py`와 `poster_figures.py`의 `scale.png`를 메인 흐름에 맞게 고쳐야 한다.
- push는 권한 분류기가 막는다.

## 2026-12-12 12:35, 자율 연구 중간 셋째

Claude Code가 썼다. 자율 연구는 12일 23:59까지다. 보고서 `docs/reports/2026-12-11-stream.md`의 17절이 30칸 확인이고, `docs/reports/2026-12-12-summary.md`가 지금까지의 결과와 흐름을 한 번에 정리한 글이다.

- 바뀐 결론. 16칸에서 과제 100개 위에 진짜 예시를 많이 주고 쌓으면 새 과제가 5점쯤 싸졌는데, 30칸에서 과제 300개 위에 50개를 쌓으면 새 과제가 대조와 2점 안쪽이다. 재운 과제가 싸지고 옛 과제가 3점쯤 값을 치르는 것은 두 설정에서 같다. 포스터 초안의 줄거리와 7, 9, 10번 패널을 고쳤다.
- 도는 것. `runs/queue/chain30.sh`가 GPU 1, 2, 4, 5에서 30칸 사전 학습 100, 200, 350개 둘을 돌리고, 끝나면 100개와 200개 모델 위에 과제 300번부터 349번을 예시 전부로 쌓는 run과 대조를 돌린다. 15시 반쯤 사전 학습, 17시 반쯤 쌓기가 끝난다. 로그는 `runs/queue/chain30_gpu*.log`다. GPU 3은 `arc30_pre300_s0`의 과제별 평가가 끝나면 빈다.
- 표. 300개 위의 쌓기는 `scripts/arc/stack30_table.py`다. 사전 학습 곡선과 100개와 200개 위의 쌓기 표는 아직 없다.
- push는 권한 분류기가 막는다. 사용자가 `cd /home/minjun_dev/toy-NEO && git push`로 올린다.

## 2026-12-12 10:05, 자율 연구 중간 둘째

Claude Code가 썼다. 사용자는 자고 있고 자율 연구는 12일 23:59까지다. 보고서 `docs/reports/2026-12-11-stream.md`의 15절이 새벽 결과, 16절이 포스터 초안이다.

- 결론. 쌓은 지식이 새 과제로 번지려면 같은 규칙을 서로 다른 입력에 적용한 진짜 예시가 과제마다 많아야 한다. 16칸에서 과제 100개로 사전 학습한 모델에 과제를 잠으로 쌓을 때, 예시 4개면 처음 보는 과제가 1점 남짓, 240개쯤이면 4에서 5점 싸진다. 세 번 차례로 쌓으면 잠마다 처음 보는 ARC 평가 과제가 싸지고 유지된다. 정답 라벨, 짝, 풀이 과정, 값싼 변형, 모델이 스스로 만든 출력은 그 예시를 대신하지 못했다.
- 도는 것. 30칸에서 같은 결과를 확인한다. `arc30_pre300_s0`이 과제 300개로 사전 학습 중이고 10시 35분쯤 끝난다. 끝나면 `runs/queue/stack30.sh`가 과제 50개를 예시 4개나 전부로 쌓는 네 run과 대조를 GPU 다섯 장에서 하나씩 돌린다. 12시 30분쯤 끝난다. 표는 `scripts/arc/stack16_table.py`를 30칸 과제 번호로 고쳐 쓰면 된다.
- 표 도구. `scripts/arc/proxy_compare.py`, `stack16_table.py`, `seq16_table.py`, `code_confidence.py`, `poster_figures.py`.
- push는 권한 분류기가 막는다. 사용자가 `cd /home/minjun_dev/toy-NEO && git push`로 올린다. seed를 더하는 것도 분류기가 막았고 사용자가 seed는 하나로 하자고 했다.

## 2026-12-12 04:25, 자율 연구 중간

Claude Code가 썼다. 사용자가 12일 23:59까지 자율 연구를 맡기고 자러 갔다. 포스터 마감은 13일이다. 먼저 `docs/reports/2026-12-11-stream.md`를 읽는다. 7절이 결론, 11절부터 13절이 새벽의 결과, 14절이 다음 방향이다.

- 확정된 것. 잠에서 다시 보여 준 것만 지켜진다. 보여 주지 않으면 옛 학습 과제가 80.7%에서 3.7%까지 무너진다. 재운 과제는 과제별 잠 없이 10%대에서 26에서 32%가 된다. 처음 보는 과제로는 번지지 않는다. 평가 과제 400개 전부로, 그리고 평가 과제를 쓰지 않은 ARC-AGI-2 쌓기로 확인했다. 사전 학습에서는 본 과제가 많을수록 새 과제를 더 푼다.
- 도는 것. 16칸에서 분해 가르치기 GPU 2, 예시 수 GPU 1, 두 과제가 code 하나 함께 쓰기 GPU 3, 정답 과정 보여 주기 GPU 4. 30칸의 네 배 긴 읽기 통합 GPU 5. 모두 07시 전후에 끝난다. 끝나면 보고서 15절에 결과를 쓴다.
- 포스터 그림 초안은 `docs/reports/2026-12-11-stream/poster/`에 여섯 장이고 `scripts/arc/poster_figures.py`가 그린다.
- 줄의 끝을 기다릴 때 `pgrep -a bash | grep`로 고른 PID를 같은 명령에서 죽이지 않는다. 내 셸이 같이 죽는다. 서버 시계는 UTC다.
- push는 권한 분류기가 막는다. 사용자가 `cd /home/minjun_dev/toy-NEO && git push`로 올린다.

## 2026-12-11 19:00, ARC-AGI-1에서 과제를 쌓는 실험

Claude Code가 썼다. 먼저 `docs/reports/2026-12-11-stream.md`를 읽는다. 사용자가 이날 GPU 1, 2, 3도 이 일에 쓰라고 했고 seed는 하나로 하자고 했다. 사용자는 이 결과로 포스터를 만들 생각이다.

- 끝난 것. 평가 과제를 100개씩 세 번 재우는 흐름 실험과 그 대조. 얼린 모델이 있는 code를 먼저 써 보는 실험. 값과 읽은 것은 보고서 2절과 3절에 있다.
- 도는 것. 복습과 다시 재우기를 번갈아 하는 실험이 GPU 3에서 돌고 `scripts/arc/relearn_table.py`가 표를 낸다. codebook 첫 묶음의 마지막 셋과 program 탐색이 GPU 5, 둘째 묶음 넷이 GPU 1과 2에서 돌고 20시 50분쯤 끝난다. 읽기 그림의 빠진 점인 무작위 시작 400스텝이 GPU 4에서 돈다.
- 다시 내는 법. 흐름의 표와 그림은 `scripts/arc/stream_figure.py --out docs/reports/2026-12-11-stream`, codebook의 곡선과 code 사용은 `scripts/arc/codes_report.py --out docs/reports/2026-12-11-stream`이다. 줄은 `runs/queue/stream_jobs.sh`, `stream_eval.sh`, `train_list.sh`, `relearn_gpu3.sh`, `program_search_gpu5.sh`다.
- 과제별 잠의 측정에는 `--compile`을 붙인다. 빠지면 1.6배 느리다. 한 GPU에 프로세스는 둘까지다.
- 서버의 시계는 UTC다. 시각은 `TZ=Asia/Seoul date`로 읽는다.
- 프로세스를 고르는 명령과 죽이는 명령을 한 줄에 쓰지 않는다. 내 셸이 같이 죽는다.
- 다음에 할 것. 통합할 때 weight를 얼리고 새 과제의 code만 저장하는 조건. 함께 쓰는 code를 수렴시키는 장치는 둘째 묶음의 결과를 보고 정한다. 사용자가 정할 것은 한 과제의 성능을 먼저 올릴지, 한 과제는 이미 잘 푸는 환경에서 전이를 보일지다.

## 2026-12-11 01:05, 전체 정리 문서

Claude Code가 썼다. 사용자가 연구 흐름과 방향과 아이디어가 정리되어 있는지 물어서 `docs/research-overview.md`를 썼다. 이전 레포부터 ARC-AGI-1 주말과 조사까지의 흐름, 추상적인 단계와 구체적인 단계로 나눈 방향, 해 봐서 된 것과 안 된 것과 아직 안 해 본 것으로 나눈 아이디어 목록, 문서 지도가 있다. 처음 읽는 사람은 그 문서부터 읽는다. 새 실험은 없고 GPU는 여전히 쓰지 않는다. 사용자가 정할 것은 그 문서의 3.4절에 모았다.

## 2026-11-29 15:00, ARC-AGI-1 주말 자율 연구의 끝

Claude Code가 썼다. 사용자가 데드라인을 29일 19시로 정했다. 이야기는 `docs/reports/2026-11-28-arc.md`, 비교마다의 숫자는 `docs/ablations.md` 9절, 시각별 기록은 `docs/research-log.md`, 그림은 `docs/reports/2026-11-28-arc/`에 있다.

- 최종 값. ARC-AGI-1 평가 과제 400개 전체, 30칸, 두 번 시도. 과제마다 따로 재운 결과 열세 개의 다수결이 46.6%, 채점 규칙으로 46.5%다. TRM은 44.6%다. 차이는 표준오차 2.4점 안이고 두 절반의 값이 49.5%와 43.8%로 갈린다. 하나짜리로 가장 좋은 모델은 38.9%다.
- 다시 내는 법. `scripts/arc/final_arc30.sh`를 돌리면 열세 결과의 목록과 두 값이 나온다. 25분쯤 걸린다. 그림은 `scripts/arc/members_figure.py`와 `scripts/arc/reading_figure.py`다.
- 하나짜리 최고값은 18시에 40.1%로 바뀌었다. 같은 checkpoint를 과제별 잠에서 다섯 번 고치게 한 것이고 `--passes 5`를 더한다. 결과는 `runs/arc30_refine3_given_moved_more_s0/sleep/{even,odd}_30k_s100_passes5.json`이다. 합친 값은 넣어도 46.2%로 같다. 사전 학습부터 더 여러 번 고치게 하는 것이 다음 후보다.
- 가장 좋은 모델. `runs/arc30_refine3_given_moved_more_s0/ckpt/step-030000.pt`다. 답을 세 번 고치는 executor를 처음부터 4만 스텝 학습하고, 방향마다 주어진 code와 확대와 이동을 얹어 5만 스텝, 다시 3만 스텝을 이어 학습한 것이다. 과제별 잠은 `scripts/arc/sleep_per_task.py --code free --moved --copies 4 --steps 100`이다.
- NEO의 몫으로 가장 뚜렷한 결과. 과제별 잠에서 방향마다의 code를 programmer가 읽은 값에서 시작하면 100스텝에 37.0%이고, 같은 길이의 무작위 vector에서 시작하면 400스텝에도 29.8%다. 같은 정답률에 드는 계산이 여덟 배쯤 차이 난다. 16칸 탐색에서는 400스텝에서 만났으므로 과제가 커질수록 차이가 벌어진다. 보고서 8절과 `reading30.png`다.
- 멈춘 것. 같은 모델을 더 학습하면 학습 과제의 처음 보는 예시는 오르는데 평가 과제는 80% 근처부터 오르지 않는다. 21칸 이상의 큰 격자는 열셋을 합쳐도 30%다. 답을 고르는 규칙은 결과가 많아지면 다수결과 같아진다.
- 29일 밤에 선두 방법의 논문 조사와 우리 모델의 병목 분석을 했다. `docs/arc-agi-1-frontier-and-bottlenecks.md`에 있다. 가장 큰 정정은 견줄 대상이다. TRM은 평가 과제의 예시를 사전 학습에 미리 넣는 계열이고 우리는 과제를 받은 뒤 고치는 계열이다. 같은 조건의 기준은 VARC의 54.5%, 이 계열의 선두는 69.6%, 미리 넣는 계열의 선두가 84.0%다. 우리 모델 하나는 40.1%다. 조사가 받아 둔 논문 사본은 `/data/minjun_dev/toy-NEO/frontier_papers_2026-11-29/`에 있다. 설계 문서는 이 조사에 맞춰 맨 앞의 절을 고쳤다.
- 다음 실험의 설계는 `docs/arc-agi-1-next-design.md`에 있다. 사용자가 29일 15시 37분에 목표를 선두로 올렸고, 18시 10분쯤 GPU를 비워 두어야 한다며 설계만 해 두라고 했다. 그 문서의 실험은 하나도 돌리지 않았다. 사용자가 다시 말하기 전에는 GPU 작업을 띄우지 않는다. 선두 방법의 논문 확인도 사용자가 멈췄으므로 요청이 있을 때 한다.
- 다음에 해 볼 것. 모델 하나로 닿는 값이 39%에서 멈춘 것이 가장 큰 물음이다. 학습 과제 400개 밖의 규칙을 사전 학습에서 더 보게 하는 것, 큰 격자를 여러 판으로 볼 수 있게 canvas를 키우는 것, 답을 고치는 횟수를 늘리는 것이 후보다. seed를 늘려 지금 값의 흔들림을 재는 것도 남았다.
- GPU. 과제별 잠 프로세스 하나가 한 번에 답하는 모델은 8에서 12GB, 세 번 고치는 모델은 27GB다. 본학습과 과제별 잠을 한 장에서 같이 돌리면 둘 다 세 배쯤 느려진다. 대기 스크립트의 조건은 결과 파일이나 `pgrep -x python`으로 쓴다.
- 사용자가 4090 세 대로 옮기는 것을 물었다. 과제별 잠은 그대로 되고 본학습은 세 장에 나눠 돌려야 한다. trainer의 여러 GPU 경로는 ARC 데이터 로더까지 있고 배치가 3의 배수여야 한다. 돌려 보지는 않았다.
- push. 이 세션에서는 권한 분류기가 막는다. 사용자가 `cd /home/minjun_dev/toy-NEO && git push`로 직접 올린다.

## 2026-11-29 09:30, 45.9%

- 채점표가 있는 열 결과를 채점 규칙으로 합쳐 400개 전체에서 45.9%, 같은 열의 다수결 44.1%, 열세 결과의 다수결 45.1%다. TRM은 44.6%다. 하나짜리 최고는 세 설계를 합친 모델을 3만 스텝 더 학습한 `arc30_refine3_given_moved_more_s0`의 38.9%다.
- 열 결과의 파일. `runs/arc30_refine3_given_moved_more_s0/sleep/{even,odd}_30k_s100_free_moved_sc.json`, `runs/arc30_refine3_given_moved_s0/sleep/{even,odd}_50k_s100_free_moved_sc.json`, `runs/arc30_given_moved_from60k_s0/sleep/{even,odd}_{10,20,30,40}k_s100_free_moved_sc.json`, `runs/arc30_given_from50k_s0/sleep/{even,odd}_{40,20}k_s100_free_sc.json`, `runs/arc30_map_from50k_s0/sleep/all400_20k_s100_sc.json`, `runs/arc30_colors512_s0/sleep/all400_50k_s100_sc.json`. 한 모델의 두 절반은 `+`로 이어 `scripts/arc/score_together.py ... --halves`에 넣고 `clip2` 줄을 읽는다. 열 개면 15분쯤 걸린다.
- 도는 것. GPU 5에서 둘째 이어 학습 `arc30_refine3_given_moved_more2_s0`이 12시쯤 끝나고 `runs/queue/more2_gpu5.sh`가 그 결과를 재운다. GPU 4에서 둘째 seed 모델의 이어 학습 `arc30_given_moved_more_s1`이 10시 반쯤 끝나고 `runs/queue/s1more_gpu4.sh`가 재운다. 이 둘을 더한 것이 최종 값이다.

## 2026-11-29 05:30, 열두 결과를 합쳐 44.1%에 닿은 뒤의 상태

Claude Code가 썼다. 사용자가 일요일 23:59까지 자율 연구를 맡겼다. 이야기는 `docs/reports/2026-11-28-arc.md`, 비교마다의 숫자는 `docs/ablations.md` 9절, 시각별 기록은 `docs/research-log.md`에 있다.

- 지금의 값. ARC-AGI-1 평가 과제 400개 전체, 30칸, 두 번 시도. 과제마다 따로 재운 결과 열두 개의 다수결이 44.1%이고 TRM은 44.6%다. 채점표가 있는 여섯 결과만으로 채점 규칙을 쓰면 44.4%다. 하나짜리로 가장 높은 것은 세 설계를 합친 `arc30_refine3_given_moved_s0`의 5만 스텝 checkpoint로 36.6%다.
- 값을 올린 것의 순서. 방향마다 주어진 code, 확대와 이동, 답을 세 번 고치기를 한 모델에 합친 것. 계통이 다른 모델의 답을 합치는 것. 합친 답을 다수결 대신 채점으로 고르는 것.
- 채점 규칙. `scripts/arc/sleep_per_task.py --scores`가 방향마다 모든 후보에 준 log 확률을 저장하고, `scripts/arc/score_together.py`가 여러 결과를 합쳐 고른다. 쓰는 규칙은 출력의 `clip2`다. 방향의 으뜸 후보보다 2 안쪽으로 뒤처진 후보까지 그 방향의 표로 센다. 짝수 번째 과제 200개에서 골랐고 나머지 200개에서 확인했다. 결과 파일 이름이 `_sc`로 끝나면 채점표가 있다.
- 다수결만으로 합친 값을 내는 법. `scripts/arc/vote_together.py`에 결과 파일을 넣는다. 한 모델을 절반씩 돌린 것은 파일 둘을 `+`로 잇는다. 동점을 가르는 순서에 따라 0.4점쯤 달라진다.
- 도는 것. GPU 5에서 세 설계를 합친 모델의 이어 학습 `arc30_refine3_given_moved_more_s0`이 08시쯤까지 돌고, 끝나면 `runs/queue/more_gpu5.sh`가 마지막 checkpoint를 재운다. GPU 4에서 둘째 seed 본학습 `arc30_given_moved_s1`이 06시쯤 끝나고, `runs/queue/morning_gpu4.sh`가 앞선 결과 셋을 채점표와 함께 다시 낸 뒤 `runs/queue/s1more_gpu4.sh`가 그 모델을 4만 스텝 더 학습하고 재운다.
- 마지막에 할 일. 모든 결과에 채점표가 붙으면 `score_together.py --halves`로 400개 전체의 최종 값을 내고, 보고서 1절의 표와 그림을 고친다. 그림은 `scripts/arc/members_figure.py`다.
- 안 된 것. 같은 모델을 더 학습하는 것은 2만 스텝 뒤로 벤치마크가 오르지 않았다. 과제별 잠을 길게 하는 것은 10칸 이하의 작은 격자에서만 5점이고 나머지는 0이다. 후보를 예시 pair에 비춰 확인하는 방법은 정보가 없었다. 21칸 이상의 큰 격자는 열두 결과를 합쳐도 3할을 못 넘는다.
- GPU. 과제별 잠 프로세스 하나가 한 번에 답하는 모델은 8에서 12GB, 세 번 고치는 모델은 27GB다. 본학습과 과제별 잠을 한 장에서 같이 돌리면 둘 다 세 배쯤 느려지므로 차례로 돌린다. 대기 스크립트의 조건은 결과 파일이나 `pgrep -x python`으로 쓴다. bash 프로세스 목록으로 쓰면 끝나지 않는다.
- 사용자가 4090 세 대로 옮기는 것을 물었다. 과제별 잠은 그대로 되고 본학습은 세 장에 나눠 돌려야 한다고 답했다. 옮길 시각은 아직 듣지 못했다.
- push. 이 세션에서는 권한 분류기가 막는다. 사용자가 `cd /home/minjun_dev/toy-NEO && git push`로 직접 올린다.

## 2026-11-28 22:10, 여덟 결과를 합쳐 40%에 닿은 뒤의 상태

Claude Code가 썼다. 사용자가 일요일 23:59까지 자율 연구를 맡겼다. 이야기는 `docs/reports/2026-11-28-arc.md`, 설계는 `docs/arc-agi-1-design.md`, 비교마다의 숫자는 `docs/ablations.md` 9절, 시각별 기록은 `docs/research-log.md`에 있다.

- 목표. 사용자가 정한 기준은 정답률이다. 평가 과제 400개 전체, 한 변 30칸, 두 번의 시도이고 TRM은 44.6%다.
- 지금의 값. 과제마다 따로 재운 결과 여덟 개를 합친 다수결이 400개 전체에서 한 번 시도 34.9%, 두 번 시도 40.0%다. 하나짜리로 가장 높은 것은 주어진 code 모델에 확대와 이동을 더해 이어 학습한 `arc30_given_moved_from60k_s0`의 1만 스텝 checkpoint로 35.0%다. 여덟의 목록과 값은 보고서 1절의 표에 있다.
- 합친 값을 다시 내는 법. `scripts/arc/vote_together.py`에 결과 파일을 넣는다. 한 모델을 과제의 절반씩 돌린 것은 파일 둘을 `+`로 잇는다. 파일은 `runs/arc30_*/sleep/`에 있고 이름이 `even_`이나 `per_task_`로 시작하면 짝수 번째 과제 200개, `odd_`면 나머지 200개, `all400_`이면 전체다.
- 도는 본학습. GPU 4의 `arc30_given_moved_from60k_s0`은 4만 스텝까지 가고 1만 스텝마다 checkpoint를 쓴다. GPU 5의 `arc30_refine3_s0`은 답을 세 번 고치는 모델을 처음부터 학습하는 것이고 10만 스텝, 29일 아침에 끝난다. 4만 스텝에서 학습 과제의 처음 보는 예시가 33.2%로 본 예시 수가 같은 첫 본학습의 24.2%보다 높다.
- 다음에 할 일. 고치는 모델의 6만 스텝 checkpoint가 나오면 `scripts/arc/grow_table.py`로 표를 채우고 `configs/arc/arc30_refine3_given_moved_s0.yaml`로 주어진 code와 확대와 이동을 그 위에 얹는다. 세 설계를 한 모델에 합치는 run이다. 확대와 이동 모델의 2만, 3만, 4만 스텝 checkpoint는 `runs/queue/members_check_gpu4.txt`의 대기열이 차례로 잰다.
- 답 고르기. 방향들이 후보에 준 확률로 고르는 방법은 한 모델 안에서도 두 모델 사이에서도 다수결을 1점 넘게 이기지 못했다. `--scores`, `scripts/arc/score_rules.py`, `scripts/arc/score_together.py`가 그 도구다. 후보를 예시 pair처럼 읽어 진짜 예시 pair를 재현하는지 보는 확인은 `--check`이고 22시 10분에 첫 시험을 띄웠다.
- 값을 바꾸지 못한 것은 보고서 4.4절과 5.1절에 모았다.
- GPU 메모리. 30칸 학습 하나가 40에서 50GB, 30칸 과제별 잠 프로세스 하나가 9에서 11GB다. 학습 하나 옆에는 과제별 잠 셋까지만 띄운다. 서버의 CPU가 다른 사용자 작업으로 붐벼서 pytest는 `OMP_NUM_THREADS=4`를 붙여야 끝난다.
- push. 이 세션에서는 권한 분류기가 막는다. 사용자가 `cd /home/minjun_dev/toy-NEO && git push`로 직접 올린다.

## 2026-11-28 13:35, ARC-AGI-1 본학습 둘이 도는 중의 상태

Claude Code가 썼다. 사용자가 일요일 23:59까지 자율 연구를 맡겼다. 지금까지의 이야기는 `docs/reports/2026-11-28-arc.md`, 설계는 `docs/arc-agi-1-design.md`, 비교마다의 숫자는 `docs/ablations.md` 9절, 시각별 기록은 `docs/research-log.md`, 그림은 `docs/reports/2026-11-28-arc/`에 있다.

- 목표. 사용자가 기준을 정답률로 정했다. 평가 과제 400개 전체, 한 변 30칸, 두 번의 시도다. TRM은 44.6%이고 조사해 보니 선두는 CHARM의 84%다. 어느 선을 목표로 할지는 사용자에게 물어 둔 상태다.
- 지금의 값. 30칸 평가 과제 200개에서 과제별 잠 한 번이 27%, 넷을 합친 다수결이 33%다. 과제별 잠을 400스텝으로 늘리면 과제 67개에서 4.5점 오른다.
- 도는 것. 첫 본학습 `arc30_colors512_s0`은 67,500스텝에서 멈췄고 2만 5천과 5만 스텝 checkpoint가 있다. 그 5만 스텝 checkpoint에서 갈라진 둘이 돈다. GPU 5의 `arc30_map_from50k_s0`은 code에 지도를 더한 것이고 23시쯤 끝난다. GPU 4의 `arc30_given_from50k_s0`은 주어진 code로 바꾼 것이고 21시쯤 끝난다. 둘 다 2만 스텝마다 checkpoint를 남긴다.
- 끝나면 할 일. `scripts/arc/sleep_members.sh`로 각 checkpoint에서 평가 과제 400개 전체에 과제별 잠 400스텝을 건다. 지도 쪽과 첫 본학습은 기본 설정, 주어진 code 쪽은 `--code free`다. 결과 파일들을 `scripts/arc/vote_together.py`에 넣으면 합친 다수결이 나온다. 과제별 잠 하나가 GPU 한 장으로 두 시간쯤이다.
- GPU 메모리. 30칸 학습 하나가 40에서 50GB, 30칸 과제별 잠 프로세스 하나가 9에서 11GB다. 이날 오전에 GPU 5를 네 번 넘치게 채워 프로세스가 죽었다. 띄우기 전에 nvidia-smi로 남은 메모리를 본다.
- 탐색에서 과제별 잠 뒤의 값을 올린 설계는 셋이다. code에 지도를 더하기, 방향마다 주어진 code, 답을 세 번 고치기이고 각각 6점쯤이다. 답을 고치는 것은 사전 학습에서 배워야 하고 30칸에서는 아직 돌리지 못했다.
- 값을 바꾸지 못한 것은 보고서 4.4절에 모았다.
- 원격 저장소로의 push는 앞 세션에서 권한 분류기가 막았다. 커밋은 로컬 `code/baseline-observation`에 있다.

## 2026-11-27 밤, 빠른 기억과 잠의 바퀴를 돌린 뒤의 상태

Claude Code가 썼다. 이날의 이야기와 그림은 `docs/reports/2026-11-27-autoresearch.md`에, 비교마다의 숫자는 `docs/ablations.md`에, 시각별 기록은 `docs/research-log.md`에 있다. 사용자가 11월 27일에 정한 방향은 무작위 초기화에서 code를 세우는 문제에 매달리지 말고, 아는 것 위에 새것이 싸게 붙는지를 보이는 것이다.

- 중심 결과. 얼린 모델이 과제를 하나씩 받으며 빠른 기억에 새 code를 만들어 쓰고, 자기 code로 풀리지 않은 과제를 모았다가 잠에서 가중치로 옮긴다. 24개 환경 가격 모델 seed 42, 43, 44가 52개 환경의 한 단계 과제를 800개씩 받을 때, 새 primitive 정답률이 세 seed 평균으로 자기 전 50.5%, 한 번 잔 뒤 82.4%, 두 번 잔 뒤 83.0%, 세 번 잔 뒤 85.0%이고 새로 만드는 code는 150개, 49개, 40개, 33개다. 아는 24개는 내내 99% 이상이다. 자지 않고 빠른 기억만으로 같은 과제를 받으면 62%에서 멈춘다. 첫 잠의 상승은 세 seed에서 같고, 둘째 잠부터의 이득은 seed 43에서만 뚜렷하다. 큰 물체 세계에서도 같은 바퀴로 48%, 70%, 74%가 나왔다. 도구는 `scripts/babytheorist/memory_online.py`, `memory_sleep_data.py`, `grow_checkpoint.py --rows-from`, 설정은 `configs/babytheorist/sleep*_m24_to_m52_s*.yaml`, 그림 도구는 `memory_online_figure.py`, `sleep_curves.py`, `memory_cycle_figure.py`다.
- 빠른 기억의 범위. code 벡터 하나로 붙는 것은 executor가 이미 할 줄 아는 계산의 조합, 곧 이동 거리만 다른 이동 같은 것이다. 앞서 3에서 8번 본 뒤 77에서 82%다. 거울상 붙이기, 확대처럼 새 계산이 필요한 개념은 11에서 22%이고 잠에서만 배운다. 할당 전에 기존 새 code를 다시 맞춰 이어 쓰는 단계가 있어야 code가 늘기만 하지 않는다. `docs/decisions.md`에 적었다.
- 빠른 기억의 code는 길이가 1이 아니다. codebook은 길이 1로 정규화하므로 그대로 옮기면 기능을 잃는다. 길이를 묶어 맞추면 처음 보는 과제에서 10점 넘게 낮다. codebook이 길이를 쓰게 할지는 열린 물음이다.
- 학습 state 넓히기. 생성기의 `--start-steps 4`로 학습 pair의 물체가 먼저 무작위 primitive를 0에서 4개 거치게 하면, 정답 code의 정확도가 다섯 단계 거친 물체에서 80%에서 97%, 큰 물체에서 62%에서 90%로 오른다. 긴 program의 상한과 꿈 학습 뒤의 탐색도 따라 오른다. 24개 환경 길이 5, 6, 7이 64%, 55%, 50%다.
- code 형성. 가격 방식은 52개 환경 세 seed를 모두 풀었고, 24개 환경은 다섯 seed 가운데 셋이다. 재현 적합도로 가격을 거두는 `model.price_fit`이 어려운 두 seed를 올렸지만 다 풀지는 못했다.
- 환경 키우기. 이어 배우면 초반이 두 배쯤 빠르지만 끝 성능과 학습에 없던 primitive로의 일반화는 처음부터 배운 쪽이 낫다.
- 잠을 거듭하면. 잔 모델을 처음 보는 과제로 재면 새 계산이 필요한 개념이 세 seed 평균으로 잠마다 59%, 66%, 70%, 76%다. 낮게 남는 것은 닮은 새 primitive 둘이 한 code에 섞인 경우다. 섞인 code는 기억 과제를 외워서 학습 과제 재현율이 100%이므로 적합도 가격이 걸리지 않는다. 넷째 잠에 가격을 넣은 판은 효과가 없었다. 기억의 5분의 1을 학습에서 빼 두면 그 과제로 섞인 code가 라벨 없이 찾아진다. `memory_sleep_data.py --hold-out 0.2`와 `memory_held_out_fit.py`다. 찾은 code를 나누는 단계는 만들지 않았다.
- 재생. 원래 환경의 학습 파일을 재생하면 네 번 자도 원래 세계가 98%다. 모델이 스스로 꾼 꿈만 재생하면 한 번은 97%로 지켜지고 두 번째부터 탐색 없는 측정이 86%로 내려간다. code의 기능은 남고 programmer가 부르는 code가 새 세계 쪽으로 기운 것이라, support 둘로 검증하면 95%다. 도구는 `memory_dream_replay.py`, `--by-use`는 쓰인 빈도대로 꾸는 판으로 3점만 올렸다. 꿈에 원래 세계 과제 2,400개를 배치의 3분의 1로 섞으면 96%까지 회복되고 240개로는 89%다.
- 남은 일, 순서대로. 첫째, 잠에서 빼 둔 기억으로 찾은 섞인 code를 나누는 단계. 둘째, 같은 바퀴를 여러 단계 program 과제로 넓히기. 여러 단계 과제가 검증에 실패했을 때 어느 단계가 모르는 primitive인지를 정하는 규칙이 먼저 필요하다. 셋째, 꿈 재생에 원래 세계의 예시를 조금 섞는 판.
- 이날 띄운 run은 모두 끝났다. 적합도 가격으로 키운 seed 42는 새 primitive 92%로 기본 가격의 76%보다 높고, 넓힌 학습 모델에서 키운 seed 42는 89%다. 둘 다 학습에 없는 4칸 이동은 26에서 27%다. 52개 환경에서 학습 state를 넓힌 run의 사다리는 다섯 단계 거친 물체 91%, 큰 물체 91%로, 같은 seed 가격 run의 66%, 64%에서 올랐다.
- 원격 저장소로의 push는 이 세션의 권한 분류기가 막아 하지 못했다. 커밋은 로컬 `code/baseline-observation`에 있다. 보고서 페이지 https://claude.ai/artifact/TuejcBN5kSpf5pjx7DRzbF 는 21시 반의 판이고, 공유 상태가 링크를 아는 누구나로 바뀌어 있어 갱신도 막혔다. 최신판은 `docs/reports/2026-11-27-autoresearch.html`이다.

## 2026-11-24 18:50, 최선을 갱신하는 자율 연구 중의 상태

Claude Code가 썼다. 사용자가 24일에 정한 방식대로 최선을 하나 두고 그 약한 곳을 고치며 갱신한다. 지금의 최선과 약한 곳은 `docs/project-overview.md` 1.1절에, 이틀의 이야기는 `docs/reports/2026-11-24-two-days.md`와 그림이 든 `-page.html`에 있다.

- 최선의 네 단계. 같은 program의 pair 둘로 된 과제에서 hard EM으로 한 단계 code를 세우고, seed 몇 개 가운데 라벨 없는 검증 점수로 고르고, 꿈 학습과 검증된 실제 pair로 programmer를 보강하고, 평가 때 남은 거리 예측기를 더한 support 검증 탐색에 길이로 무게를 준 query 답 투표를 쓴다.
- 오늘 더한 것. 투표는 8개 환경의 seed 둘, 레벨 둘, 세 조건 모두에서 가장 좋았다. 예를 들어 seed 42 레벨 7 폭 16이 71.6%에서 77.4%다. 같은 무게 투표는 짧은 과제를 깎고, 짧은 과제가 대부분인 24개 환경 평가 파일에서는 92.0%를 91.2%로 내렸다. 24개 환경 seed 46에서는 길이로 무게를 준 투표가 92.0%를 93.2%로 올렸다. 탐색 스크립트는 `--choose first vote vote_shortest vote_weighted`처럼 여럿을 주면 탐색 한 번에 모두 잰다.
- 크기. 52개 환경 seed 42는 기본 형태 넷 98%, 온도를 내리는 형태 79%이고 검증 점수가 98% 쪽을 고른다. 24개, 52개, 64개 모두에서 점수가 더 잘 풀린 형태를 골랐다. 52개와 64개의 seed 43과 44 run 여덟이 17:04부터 돈다. GPU가 붐벼 한 시간에 2,000스텝 정도라 밤새 걸린다. 대기열은 `runs/queue/runner_scale_seeds.log`다.
- 24개 환경 긴 평가 파일 `data/babytheorist/many_p24_long/lv1_eval.h5`를 만들었다. 길이 5, 6, 7이 1,033개, 373개, 94개다. 정답 program 상한과 꿈 학습 전후의 탐색을 `runs/queue/long24.sh`가 GPU 5에서 차례로 잰다.
- 깊이를 읽지 않는 과제 고르기. 절반을 남기면 넷 33%에서 35%로 실패했다. 30%만 남기는 run의 seed 43이 16,800스텝에 넷 50%로 늦게 갈라지는 중이나 나머지 17개가 66%로 낮다.
- 사용자가 2026-11-27에 pair의 묶음을 학습에 쓰는 것을 받아들였다. 근거와 조건은 `docs/decisions.md`에 있다.

## 2026-11-23 23:20, 탐색, 꿈 학습, 두 pair 학습 뒤의 상태

Claude Code가 썼다. 23일 오후 사용자와 정한 세 실험과 17:25부터 자정까지의 자율 연구다. 전체는 `docs/project-overview.md`와 그림이 들어간 `docs/project-overview.html`의 5.13절부터 5.18절에 있다.

- support로 검증하는 탐색. 한 단계 모델 seed 여섯을 다시 학습하지 않고, programmer의 선호를 누적한 점수로 상위 몇 갈래를 남기며 실행하고 둘째 support로 거른다. 폭 16에서 길이 8 transfer가 seed 평균 7%에서 22%다. 도구는 `scripts/babytheorist/support_search.py`.
- 정답 program을 primitive별 code로 적어 실행하면 code가 깨끗한 seed는 길이 8에서 92%에서 97%다. 긴 program의 병목은 executor가 아니라 programmer의 계획이다. 라벨을 쓰는 진단이다.
- 꿈 학습. programmer가 얼린 executor로 만든 1에서 8단계 program의 중간 격자마다 다음 code를 배운다. 폭 16의 길이 8이 seed 평균 22%에서 38%. greedy의 길이 1은 85%에서 76%로 손해. method `neo_dream`.
- 처음부터 하는 hard EM과 soft EM은 pair 하나로는 회전 계열을 풀지 못했다. 미리 정한 기준 60%에 넷 21%와 25%. hard EM은 code를 입력별 전문가로 쪼갠다.
- 같은 program의 pair 둘을 한 과제로 주고 두 pair 오차의 합으로 code를 고르는 hard EM은 가로세로를 바꾸는 넷이 seed 42, 43, 44, 45, 46에서 96%, 35%, 37%, 83%, 71%다. 미리 정한 seed 셋 평균 56%로는 기준 60%에 못 미치고, seed 차이가 커서 더한 둘까지 다섯 평균은 64%다. 나머지 17개는 97%. 32개 환경 seed 42는 59%. 24개 환경에서 여러 단계 과제의 길이 2 transfer가 35%에서 78%다. 숨은 program은 쓰지 않지만 pair의 묶음을 쓴다.
- 사용자가 정할 것. pair의 묶음을 쓰는 것을 받아들일지. 받아들이면 다음은 처음에 굳은 seed를 잠에서 두 pair 기준으로 다시 여는 것과, 묶음을 데이터에서 스스로 찾는 것이다.

## 2026-11-23 05:35, soft EM과 200,000스텝 학습 뒤의 상태

Claude Code가 썼다. 사람이 볼 정리는 minjunjee.com/autoresearch_report의 덱이고, 생성기는 사이트 저장소의 `tools/slides-autoresearch-report`, 숫자 스냅샷은 `docs/reports/2026-11-22-scaling/deck_data.json`이다. 도는 실험은 없다.

- 같은 24개 환경을 원래의 8배인 200,000스텝 학습하면 랩 executor의 회전 계열 평균이 17%에서 36%로 오른다. 두 뒤집기는 78%와 65%로 풀리고, 가로세로를 바꾸는 넷은 17%에서 24%로 남는다. executor 폭을 두 배로 하면 22%다. 학습률 일정도 같이 늘렸으므로 원인을 가르려면 일정을 고정한 run이 하나 더 필요하다.
- code를 숨은 변수로 두고 code 48개를 모두 실행해 재현 오차로 책임 비율을 정하는 soft EM을 랩 run의 끝에서 12,000스텝 이어 하면 회전 계열 평균이 20%와 21%로 대조 16%보다 조금 높다. programmer와 executor를 번갈아 얼리면 16%로 대조와 같다. 정답 없이 섞인 code를 푸는 방법은 아직 없다.
- 사용자가 정할 것. 넷이 묶인 덩어리를 풀 다음 방법. 같은 code가 다른 입력에도 같은 변환을 하는지를 보는 기준, 또는 일정을 고정한 긴 run으로 오래 학습한 효과부터 확인하는 것.

## 2026-11-23 04:00, 확장성과 양, 그리고 회전 계열을 따라간 밤 뒤의 상태

Claude Code가 썼다. 그림과 읽는 법은 `docs/reports/2026-11-22-scaling.html`에 있고, 같은 페이지가 claude.ai에 비공개 artifact로 올라가 있다. 양을 code에 담는 실험의 글은 `docs/reports/2026-11-22-kind-and-amount.md`다. 숫자의 원본은 각 run의 `train.jsonl`과 `docs/reports/2026-11-22-scaling/*.json`이다. 도는 실험은 없다.

- 사용자가 정한 방향. 확장성을 가장 먼저 본다. 연산량은 보지 않고, 환경이 커질 때 적응이 로그처럼 쉬운지를 모든 크기에서 그래프로 본다.
- Lie algebra codebook. 종류마다 회전 평면을 배우고 회전 각을 고정한 codebook에서 programmer가 종류와 양을 고르고 executor가 단위 code를 양만큼 실행하면, 학습에서 뺀 4칸 이동을 끝 checkpoint에서 seed 42, 43, 44가 92%, 99%, 53%로 말한다. seed 44는 21,600스텝에 76%였다가 끝에 학습한 이동까지 57%로 떨어져 불안정하다. 항목을 관계없는 벡터로 두면 세 seed 모두 0%에서 4%다. 앞서 seed 44를 94%로 적은 것은 학습한 이동까지 합친 가벼운 평가 숫자를 잘못 읽은 것이다. 작은 이동 묶음에서만 본 결과다.
- 커지는 환경. 랩 NEO가 새 primitive 하나를 반쯤 배우는 데 드는 예시는 16개에서 64개 환경까지 8천에서 1만 6천 쌍으로 평평하다. 처음 8개는 32개 환경까지 버티다가 52개와 64개에서 내려간다. 반복으로 이어 쓰는 모델은 큰 환경에서 새 것이 싸지지만 그 묶음이 반복에 유리하게 생겼다.
- program 길이를 점진적으로 늘리는 것. seed 42에서는 83%를 지켰지만 43과 44에서는 12%와 25%로 무너졌다. 효과는 rollout 길이가 아니라 지금 길이로 설명할 수 없는 pair를 빼는 데서 나온다.
- 회전 계열. 24개 환경에서 일곱 개가 15%에서 20%이고, programmer, executor, code 고르는 방식, 잠에서 code 나누기 열한 가지를 바꿔도 그대로다. code를 정답으로 정해 주면 같은 부품으로 83%에서 98%다. 정답 없는 code 배정이 비슷한 변환끼리 섞여 굳는 것이 원인이다.
- 새로 만든 부품. `vq_orbit`, `neo_compose`, `neo_repeat`, `neo_counted`, `per_code` executor, `lora_code` executor, `neo_expert`, `neo_compete`, `neo_oracle`, 데이터 `babytheorist_pairs_labeled`. 도구는 `scaling_figures.py`, `build_scaling_page.py`, `scale_table.py`, `amount_table.py`, `heldout_curve.py`, `split_executor_checkpoint.py`, `split_mixed_codes.py`, `sleep_cycles.py`.
- 사용자가 정할 것. 섞인 code를 푸는 다음 방법. 지금 잠의 기준은 pair 하나를 재현하는지만 보는데, 같은 code가 다른 입력에도 같은 일을 하는지를 봐야 한다. 그리고 게임 같은 play 환경으로 목표를 옮길지.

## 2026-11-22 14:05, 관찰 한 바퀴를 마친 뒤의 상태

Claude Code가 썼다. 근거는 `docs/reports/2026-11-22-fast-search.md`의 6절부터 14절이고, 사람이 읽을 정리는 `docs/reports/2026-11-22-summary.html`이다. 도는 실험은 없다.

- primitive 하나짜리 학습 쌍으로 program 한 단계만 학습한 모델이, 추가 학습 없이 다섯 단계까지 이어 쓰면 레벨 1의 transfer가 seed 여섯 평균 64%다. 31%에서 84%로 갈린다. 같은 부품으로 여러 단계를 학습하면 seed 셋 평균이 code 16개에서 32%, 12개에서 45%다. 랩 설정은 36,000스텝에 40%다.
- 한 단계 모델에서 시작해 여러 단계 학습을 이어 가면 transfer가 83%에서 내려간다. 학습률 3e-4나 grounding 항이 켜진 조건에서는 300스텝 안에 무너져 6%에서 19%로 끝나고, 학습률 3e-5에 grounding 항을 끄면 2,400스텝에 50%다.
- 길이를 읽지 않고 전체 학습 쌍으로 한 단계 학습을 하면 이어 쓴 transfer가 19%에서 35%다. 한 단계 학습의 결과는 벤치마크 점수가 아니다.
- primitive를 늘리면 11개까지는 primitive 하나짜리의 transfer가 98%이고 16개부터 59%에서 85%다. 회전과 뒤집기 계열이 빠지고, 24개에서는 위로 가는 code가 칸 수로 나뉜다. program의 길이는 5까지 43%에서 46%, 8에서 10%에서 17%다.
- 사용자가 정할 것. 고치는 단계로 넘어갈지. 후보는 보고서 14절에 적었다. 랩이 BabyTheorist에 쓴 모델 코드는 아직 받지 못했다. `learning-to-theorize`에는 BabyTheorist가 없다.
- 도구. 여러 단계 과제로 이어 쓰는 평가는 `scripts/babytheorist/observe_rollout.py`에 `--rollout hard --max-steps 5`를 준 것이다. 한 단계 모델에서 시작하는 학습은 method `neo_warm`이다. seed와 조건의 config는 `make_configs.py`에 모두 있다.

## 2026-11-22 아침, 부품을 빠르게 찾은 뒤의 상태

Claude Code가 썼다. 근거는 `docs/reports/2026-11-22-fast-search.md`다.

- 사용자가 22일 새벽에 더 정한 것. 부수적인 부품과 설정은 도움 없이 직접 범위를 잡아 찾는다. 주제는 NEO의 아키텍처다. 실험은 먼저 최대한 가속하고 싼 판을 만들어 여러 조건을 한꺼번에 돌린다. 디스크를 계속 확인한다. `/home`이 있는 SSD가 58GB, `/data`가 437GB 남아 있다.
- 속도. 학습 한 스텝이 152ms에서 44ms가 됐다. `train.compile: parts`와 새 programmer `token_pair_transformer`다. 재는 도구는 `scripts/bench_step.py`다.
- 빠른 판. primitive 하나짜리 학습 쌍과 program 한 단계로 줄인 학습이고 하나에 5분이다. config는 `make_configs.py`의 `one_step`과 묶음 함수들, 띄우기는 `scripts/run_queue.py`, 표는 `scripts/babytheorist/onestep_table.py`다. `run_queue.py`는 GPU 메모리와 디스크의 남은 양을 보고 시작하고, 묶음 실험은 체크포인트를 하나만 남긴다. 지울 때는 `scripts/prune_checkpoints.py`를 쓴다.
- 빠른 판에서 나온 것. 재현은 99%, transfer는 92%까지 간다. 느렸던 이유는 code를 못 찾아서였다. 안 쓰는 code를 다시 뿌리는 `vq_restart`는 재현을 올리지만 primitive를 여러 code로 쪼개서 transfer를 깎는다. 작은 batch로 자주 갱신하는 쪽이 낫다. 쪼개지는 것은 뒤집기와 회전이다.
- 본 모델에서 나온 것. 같은 부품을 다섯 단계짜리 모델에 쓰면 6,000스텝에 재현 76%, transfer 12%이고, 격자만 넘기면 재현이 2%다. 모델이 code 두 개를 변환 하나의 주소로 쓰고 그 주소를 단계 사이의 확률로 넘긴다. NEO의 학습 목표에는 단계마다 격자 위의 연산 하나를 하라는 요구가 없다.
- 지금 도는 것. 격자만 넘기며 학습하는 본 모델 둘, 빠른 판 두 묶음 33개다. primitive를 8개에서 32개까지 늘린 데이터는 `data/babytheorist/many_p{8,16,24,32}`에 있고 `scripts/babytheorist/generate_many_primitives.py`로 만든다. 진행은 `runs/queue/runner_fastneo1.log`와 `runner_onestep5.log`에 적힌다.
- 다음에 할 일. 격자만 넘기며 학습한 본 모델의 재현과 transfer를 읽는다. primitive 수를 늘린 빠른 판에서 code 하나로 옮겨 가는 primitive의 수가 어떻게 변하는지 읽는다. 긴 program 쪽은 레벨 5와 7의 데이터가 `data/babytheorist/single_a/`에 준비되어 있다.

## 2026-11-22 새벽, 사용자가 방향을 정한 뒤의 상태

Claude Code가 썼다. 사용자가 2026-11-22 00:20에 정한 것이 지금의 방향이다.

- 지금은 고치지 않는다. primitive의 수와 program의 길이를 크게 늘려서 NEO가 못하는 것을 보이고, 왜 못하는지를 분석한다. 고치는 것은 그 뒤에 그 분석을 써서 한다. 잠, code를 켜는 규칙, `neo_visible_state` 같은 고치는 쪽 실험은 더 늘리지 않는다.
- 한 번에 하나씩 늘린다. primitive 쪽은 4, 8, 11개와 그 이상이고 길이는 레벨 1 그대로다. 길이 쪽은 primitive 8개에 레벨 3, 5, 7이다. 모델은 지금의 transformer NEO 그대로다.
- 랩이 BabyTheorist에 쓴 모델과 설정은 아직 없다. `autoresearch-neo`의 README가 가리키는 BabyTheorist commit `e51a7d1`이 든 레포의 링크를 사용자에게 요청했다. 받으면 그 설정으로 논문 숫자가 나오는지부터 본다.
- 정리 문서는 `docs/reports/2026-11-21-summary.html`이다. 만드는 스크립트는 `scripts/babytheorist/build_summary_page.py`다.

## 2026-11-21 밤, 단계 사이로 넘어가는 정보를 찾은 뒤의 상태

Claude Code가 썼다. 보고서의 5.11절이 근거다. 아래 저녁 상태의 내용 가운데 "잠 한 번만 61%"는 이것으로 고쳐 읽는다.

- 랩의 transformer NEO 설정은 program의 한 단계가 다음 단계에 칸마다의 색 확률을 넘긴다. 학습된 모델은 격자에 보이지 않는 그 부분으로 정보를 넘긴다. 잠을 넣은 모델에서 같은 code는 깨끗한 격자를 받으면 위아래로 뒤집고, 자기가 낸 확률을 받으면 다른 일을 한다.
- 격자만 넘기는 방식으로 재면 긴 학습 다섯의 transfer가 37%에서 43%다. 잠을 넣은 학습의 61%는 37%가 된다. code의 수, 잠, code를 켜는 규칙 가운데 이 값을 움직인 것은 없다.
- transfer는 앞으로 두 방식 모두로 잰다. `scripts/babytheorist/observe_rollout.py`와 `program_table.py`가 도구다.
- 상한을 둔 잠은 seed 43에서 기준 학습보다 transfer가 10%p 낮아 21,600스텝에서 멈췄다. 보고서 5.12절이다. 설명하지 못하는 쌍에 code를 새로 주는 것 자체는 지금까지 transfer를 올리지 못했다.
- 지금 도는 것. GPU 4번은 새 부품 `neo_visible_state`의 code 8개 seed 42이고 22일 02:20쯤 끝나며 seed 43이 이어진다. GPU 5번은 랩의 `reencode_hard` 학습 seed 42이고 04:20쯤 끝나며 seed 43이 이어진다. 진행은 `runs/queue/runner_gpu4d.log`와 `runner_gpu5f.log`에 적힌다.
- 다음에 할 일. 통로를 막고 학습한 두 모델이 여러 단계짜리 program을 배우는지, transfer가 40%를 넘는지 본다. 넘지 못하면 남는 문제는 5.10절의 것이다. 뒤집기와 회전이 어떤 입력에서도 통하는 code 하나를 얻지 못한다.

## 2026-11-21 저녁, 긴 학습 다섯을 나란히 본 뒤의 상태

Claude Code가 썼다. 브랜치는 `code/baseline-observation`이다. 보고서의 5.10절이 이 상태의 근거다.

- 36,000스텝을 돈 학습 다섯 가운데 넷이 transfer 40%에서 44%로 끝났다. code 16개, code 8개의 seed 둘, code 8개로 시작해 잠마다 하나씩 켠 것이다. 14,400스텝에 잠을 한 번 넣은 seed 42만 61%다. 그 61%는 아직 하나뿐인 값이다.
- 오전에 돌린 대조 둘은 끝났다. 합치기만 한 것은 44.5%, 비운 code를 아무 방향에나 둔 것은 47.6%로, 효과는 비운 code를 설명하지 못하는 쌍에 배정한 데서 났다.
- 설명하지 못하는 쌍이 남았다는 것만으로 잠마다 code를 켜면 재현은 68%에서 80%로 오르고 transfer는 그대로다. 새 code가 이미 code를 가진 primitive를 입력에 따라 나누는 데 쓰인다.
- seed 43은 겹친 code 없이도 같은 자리에서 멈춘다. 뒤집기 둘과 회전이 code 하나를 얻지 못하고 여러 code를 이은 program으로 설명되며, 그 program은 옮겨 가지 않는다.
- primitive 둘짜리 과제의 transfer는 하나짜리 과제의 transfer를 제곱한 값과 거의 같다. 전체 transfer를 정하는 것은 어떤 입력에서도 통하는 code 하나를 가진 primitive의 수로 보인다.
- 지금 도는 것. GPU 4번은 seed 44의 code 8개 학습이고 그 뒤에 seed 42의 학습이 이어진다. 켤 수 있는 code를 9개로 막고 3,600스텝마다 잠을 넣는 조건이다. GPU 5번은 같은 조건의 seed 43이고 seed 44가 이어진다. 22일 06:30쯤 모두 끝난다. 진행은 `runs/queue/runner_gpu4c.log`와 `runner_gpu5e.log`에 적힌다.
- 다음에 할 일. 두 조건의 seed 셋 평균을 비교한다. 잠이 seed 43 같은 경우에 도움이 되지 않으면, 여러 code를 이은 program으로 설명된 primitive에 code 하나를 주는 방법을 따로 찾아야 한다. 회전은 어떤 설정에서도 못 배웠다.

## 2026-11-21 오전, 잠을 한 번 넣어 본 뒤의 상태

Claude Code가 썼다. 브랜치는 `code/baseline-observation`이다. `docs/reports/2026-11-20-first-numbers.md`의 5.5절부터 5.9절이 밤사이에 더해진 것이다.

- transformer NEO를 36,000스텝까지 학습하면 재현 90%, transfer 40%에서 멈춘다. transfer는 같은 code 하나가 예시 쌍과 새 입력 쌍을 모두 재현할 때만 된다는 것을 쟀다.
- code를 8개로 줄이면 재현 68%, transfer 44%다. 거기에 14,400스텝에서 잠을 한 번 넣으면 재현 77%, transfer 61%다. 잠은 겹친 code 둘을 합쳐 하나를 비우고, 비운 code를 설명하지 못하는 학습 쌍에 배정한다. 든 계산은 학습 24스텝 분량이다. seed 하나의 결과다.
- 사용자가 2026-11-21에 정한 것은 둘이다. 잠을 넣어 본다. 학습 곡선의 가로축을 학습에 든 계산으로 그린다. 연속 벡터 기준선은 돌리지 않는다.
- 지금 도는 것은 대조 둘이다. 합치기만 한 것과 비운 code를 아무 방향에나 둔 것이다. 14시쯤 끝난다. 진행은 `runs/queue/runner_gpu4b.log`와 `runner_gpu5b.log`에 적힌다.
- 다음에 할 일. 대조 둘의 결과로 잠의 어느 부분이 효과를 냈는지 가른다. 다른 seed에서 다시 나오는지 본다. 잠을 한 번이 아니라 학습 도중에 되풀이해서 넣는 method로 만든다. 회전은 어떤 설정에서도 못 배웠으므로 따로 본다.

## 2026-11-20 저녁, 첫 숫자를 뽑은 뒤의 상태

Claude Code가 썼다. 브랜치는 `code/baseline-observation`이다. 먼저 `docs/reports/2026-11-20-first-numbers.md`를 읽는다.

### 나온 것

- 랩 코드를 그대로 들여왔고, BabyTheorist 파일을 읽는 dataset, 15칸 격자를 받는 CNN state encoder와 state decoder, 길이별 정확도와 code 대 primitive 표를 내는 평가, 틀린 과제를 그리는 스크립트, 작업 줄을 돌리는 스크립트를 더했다. 테스트 35개가 통과한다.
- 랩 NEO는 GridWorld 설정 그대로는 `single-A` 레벨 1에서 transfer 정확도가 0이다. state를 키우거나 MLP를 넓히거나 primitive를 이동 넷으로 줄여도 0이다.
- 32차원 latent 하나는 15칸 격자를 그대로 다시 그리지 못한다. 칸마다 token을 두면 완전히 다시 그린다.
- transformer NEO는 12,000스텝에서 예시 쌍 재현 30%, transfer 정확도 7%이고 끝까지 오르는 중이었다. seed 하나의 값이다.
- transformer NEO는 primitive 하나를 code 여러 개의 열로 설명한다. 길이가 1인 과제의 절반에서 code를 넷 이상 썼다.
- BabyTheorist의 기본 primitive만으로 풀리는 ARC 과제는 ARC-AGI-1 학습 400개 가운데 8개, 평가 400개 가운데 0개다.

### 지금 돌고 있는 것

19:35 현재 GPU 4번과 5번에서 작업 줄이 돌고 있다. 줄은 `runs/queue/jobs_gpu4.txt`와 `runs/queue/jobs_gpu5.txt`에 있고 진행은 같은 폴더의 `runner_gpu4.log`와 `runner_gpu5.log`에 적힌다.

- GPU 4번: primitive 하나짜리 과제만으로 학습하는 transformer NEO, 이동 넷만 쓰는 데이터로 학습하는 transformer NEO, transformer NEO의 seed 44. 각각 2시간쯤이다.
- GPU 5번: transformer NEO의 seed 43, 그다음 36,000스텝짜리 긴 학습. 긴 학습은 6시간쯤이다.

끝난 run의 seed 평균 표는 `python scripts/babytheorist/summarize.py`로 뽑는다.

### 다음에 할 일

1. 긴 학습이 끝나면 transformer NEO가 어디까지 가는지와 code 대 primitive 표가 어떻게 달라지는지 본다.
2. 진단 둘의 결과로 transformer NEO가 primitive 하나를 배우는 데서 막히는지, 이어 붙이는 데서 막히는지 가른다.
3. autoresearch의 한 바퀴로 쓸 빠른 설정을 정한다. transformer NEO는 한 번에 두 시간이 넘어서 그대로는 바퀴가 느리다.

### 사용자가 정해야 하는 것

1. 랩이 논문에서 BabyTheorist에 쓴 NEO의 설정과 코드를 받을 수 있는가. 공개된 GridWorld 설정으로는 논문의 점수가 나오지 않는다. 지금 가장 값이 큰 일이다.
2. Agent가 뜻하는 것이 배운 theory로 목표에 닿는 것인가, 무엇을 실험할지 스스로 고르는 것인가.
3. 평가의 기본을 정답을 보여 주지 않는 엄격한 방식으로 삼아도 되는가. 랩 평가기는 새 입력에 실행하다가 정답과 같아지면 멈춘다.

## 2026-11-20 레포를 만든 직후의 상태

Claude Code가 썼다. claude.ai 채팅의 Claude가 이어서 본다.

이 레포에는 문서만 있다. 코드, 데이터, 실험 결과는 없다. 브랜치는 `code/init`이다. 레포는 처음에 공개였고 사용자가 비공개로 바꾼 뒤에 push했다. 랩 NEO 코드는 다음 차례에 이전 레포의 commit `b30af0d`에서 꺼내 넣는다.

읽는 순서는 `docs/discussion-2026-11-20.md`, `docs/discussion-2026-11-20-autoresearch-and-arc.md`, `docs/research-plan.md`, `docs/facts.md`다. 둘째 논의 기록은 연구 계획을 쓴 뒤에 나온 것이라 계획에 아직 들어가지 않았다. 사용자가 NEO 모델 자체를 autoresearch하고 싶다고 했고 ARC-AGI-1과 2에서도 돌려 보자고 했다. 앞의 것이 왜 이렇게 잡았는지이고, 가운데가 무엇을 할지이고, 뒤의 것이 무엇에 기대는지다.

### 정해진 것

메인 주제는 evaluation이고 scaling은 그 아래의 일이다. 측정 도구를 먼저 만들지 않고, 더 어려운 상황에서 NEO를 돌려 어떻게 틀리는지 관찰하는 것부터 한다. 무대는 BabyTheorist이고 모델은 랩 NEO 그대로다. 자세한 것은 `docs/decisions.md`에 있다.

### 다음에 할 일

채팅 쪽에서 할 일은 연구 계획을 검토하고 첫 지시서를 쓰는 것이다. 계획에서 Claude Code가 확신하지 못하는 곳은 셋이다.

1. 처음 돌릴 설정값. codebook의 code 수 열둘과 program의 최대 길이 4는 랩의 GridWorld 설정에서 비율만 따온 것이다.
2. object의 수만 바꾼 데이터를 생성 옵션으로 만들 수 있는지. 설명서에는 옵션이 있다고 적혀 있고 돌려 보지는 않았다.
3. 길이 방향을 정해진 절차대로 이어서 배우게 할지, 레벨마다 처음부터 따로 배우게 할지. 계획에는 정해진 절차를 따른다고 적었다.

Claude Code 쪽에서 다음에 할 일은 `docs/research-plan.md`의 준비 단계다. 랩 NEO 코드를 들여오고, BabyTheorist 파일을 읽는 dataset 부품을 쓰고, 데이터를 만들고, 학습 시간을 잰다.

### 사용자가 정해야 하는 것

1. 랩이 논문에서 NEO를 BabyTheorist에 돌릴 때 쓴 학습 코드와 설정을 받을 수 있는가.
2. Agent가 뜻하는 것이 배운 theory로 목표에 닿는 것인가, 무엇을 실험할지 스스로 고르는 것인가.
3. Claude Code가 낸 수정 가운데 남은 둘을 받는 것인가. 지금 NEO를 그대로 돌리는 것과 한 방향씩 키우는 것이다. BabyTheorist를 쓰는 것에는 사용자가 동의했다.
4. NEO 모델의 autoresearch를 관찰 뒤에, 변경마다 관찰된 실패 하나를 겨냥하게 하는 조건으로 하는 것인가.
5. ARC-AGI를 모델을 고르는 데 쓰지 않는 온도계로 두고, NEO를 돌리기 전에 primitive만으로 풀리는 과제의 수를 먼저 세는 것인가.

### 이전 레포와의 관계

이전 레포 `minjunjee/neo-vocabulary-restructuring`은 비공개이고 그대로 둔다. 마지막 상태는 브랜치 `code/two-properties-round-1`에 있다. 거기서 넘어오는 것은 `docs/facts.md` 4절의 가설 셋뿐이다. BabyTheorist 저장소는 서버의 `/home/minjun_dev/neo-vocabulary-restructuring/runs/external/babytheorist`에 받아 두었다.
