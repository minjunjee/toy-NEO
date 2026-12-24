# code를 합치기 위한 선행 연구: 기능이 같은지 알아내기, 정리 단계에서 합치기, 출력 너머로 가르치기

2026-12-12 03:40 KST. 사용자가 서로 다른 과제의 비슷한 code를 잠에서 합치려면 두 code가 비슷하다는 신호가 무엇이어야 하는지, 그리고 정답을 가르치는 과정이 어떻게 들어가야 하는지 선행 연구를 찾아 달라고 했다. 조사는 Claude Code가 띄운 조사 agent가 했고 아래는 그 보고를 옮긴 것이다. 논문마다 agent가 어디까지 읽었는지 적었다. 초록만 읽은 것이 많으니 숫자는 원문으로 다시 확인해야 한다.

## 1. 두 함수가 같은지 무엇으로 알아내는가

- BUSTLE, https://arxiv.org/abs/2007.14381, 방법 절. 아래에서 위로 쌓는 탐색에서 식마다 예시 입력에 대한 출력을 저장하고, 출력이 같은 식은 하나만 남긴다. 관찰 동치라고 부른다. 신호는 그 과제의 입력에서 출력이 정확히 같은지다.
- LambdaBeam, https://arxiv.org/abs/2306.02049, 방법 절. 함수를 비교하려고 학습과 평가 내내 고정된 인자 묶음에 모든 lambda를 실행하고, 그 결과로 특성 서명을 만든다. 이 서명으로 중복을 지우지는 않았다.
- 실행 흔적으로 만든 program embedding, ICLR 2018, https://arxiv.org/abs/1711.07163, 초록. 겉모습이 비슷한 program도 행동은 크게 다를 수 있고, 실행 흔적의 embedding이 토큰이나 구문 트리의 embedding보다 오류 분류에서 낫다.
- DreamCoder, PLDI 2021, https://arxiv.org/abs/2006.08381, 방법과 결과. 추상화 잠에서 풀린 program을 의미가 같은 여러 형태로 다시 쓰고, library와 program을 합친 설명 길이를 가장 줄이는 함수를 library에 더한다. 신호는 기호 다시 쓰기와 압축이고 실행은 하지 않는다. babble, https://arxiv.org/abs/2212.04596, 와 Stitch, https://arxiv.org/abs/2211.16605, 는 같은 일을 훨씬 빠르게 한다. 둘 다 초록.
- 함수 공간 거리, ICLR 2019, https://arxiv.org/abs/1805.08289, 초록. 신경망의 변화를 데이터에서의 출력 차이로 재고, 파라미터 거리는 함수 거리의 나쁜 대리값이라고 본다.
- Git Re-Basin, https://arxiv.org/abs/2209.04836, 초록. 은닉 단위의 순서만 다른 두 신경망은 같은 함수인데 weight 공간에서는 멀다.
- MC-SMoE, ICLR 2024, https://arxiv.org/abs/2310.01334, 방법과 ablation. 전문가들을 router 출력의 유사도로 묶고 뉴런을 맞춘 뒤 합친다. router 출력이 weight, gradient, 은닉 특징보다 조금 나았다.
- HC-SMoE, ICML 2025, https://arxiv.org/abs/2410.08589, 방법과 ablation. 보정 데이터에서 전문가의 평균 출력으로 계층적으로 묶는다. 출력이 weight와 router 출력보다 나았다.
- VQ codebook에서 행동이 같아서 code를 합친 연구는 찾지 못했다. RAQ-VAE, https://arxiv.org/abs/2405.14222, 는 code vector의 k-means로 codebook을 줄였는데 처음부터 작게 학습한 것보다 못했다.
- RNN weight 표현, ICML 2024, https://arxiv.org/abs/2403.11998, 방법과 결과. weight를 읽는 encoder와 탐침 입력을 넣어 보는 encoder를 견줬다. 어떤 과제로 학습됐는지 가려내기에서는 탐침이 이겼다. 기능이 같은 신경망은 탐침으로 같은 자리에 모인다는 이론도 있다.
- Task2Vec, ICCV 2019, https://arxiv.org/abs/1902.03545, 초록. 과제를 고정된 탐침 신경망의 Fisher 정보로 embedding한다.

## 2. 정리 단계에서 합치는 연구

- DreamCoder. 깨어 있기와 잠을 반복하며 처음 보는 과제의 해결률이 오른다. 문자열 편집에서 3.7%에서 79.6%다. 꿈을 빼면 모든 library 깊이에서 낮아진다. 압축 없이 풀이를 저장만 하는 기준선이 더 낮았다고 본문에 적혀 있다.
- Progress and Compress, ICML 2018, https://arxiv.org/abs/1805.06370. 과제마다 활성 열을 지식 저장소로 증류한다. 이득은 주로 학습 속도였고 Atari에서의 전이 이점은 과제가 쌓일수록 사라졌다.
- Policy Distillation, https://arxiv.org/abs/1511.06295. 게임 열 개의 선생님을 학생 하나로 증류한다.
- 평생 학습의 구성 구조, ICLR 2021, https://arxiv.org/abs/2007.07732. 새 과제에서 먼저 얼린 모듈들의 조합만 학습하고, 그다음 replay와 함께 공유 모듈을 고친다. 검증 성능이 5% 넘게 오를 때만 새 모듈을 남긴다. 늘리기를 거르지만 있는 모듈을 합치지는 않는다.
- hypernetwork 연속 학습, ICLR 2020, https://arxiv.org/abs/1906.00695, 초록. 옛 과제를 weight가 아니라 hypernetwork의 출력, 곧 행동으로 지킨다.

agent의 해석. 기능이 같다고 확인해서 있는 단위 둘을 합친 연구는 없다. DreamCoder와 babble이 가장 가깝다.

## 3. 출력 너머로 가르치기

- 그래프 알고리즘의 신경 실행, ICLR 2020, https://arxiv.org/abs/1910.10593, 결과. 중간 거리까지 감독하면 처음 보는 큰 그래프에서 88.8% 대 78.8%다. 이득은 전이에서 난다.
- ExeDec, ICLR 2024, https://arxiv.org/abs/2307.13883, 방법과 결과. 다음 중간 실행 상태를 하위 목표로 예측한다. 분포 안에서는 비슷하고, 조합 일반화에서 87.0 대 80.2다.
- 재귀 NPI, ICLR 2017, https://arxiv.org/abs/1704.06611, 초록. 재귀 실행 흔적으로 학습하면 더 긴 입력으로의 일반화가 보장된다.
- 과정 감독과 결과 감독, https://arxiv.org/abs/2211.14275, 그리고 Let's Verify Step by Step, https://arxiv.org/abs/2305.20050, 초록. 결과만 감독해도 답의 오류는 비슷하지만, 과정이 옳으려면 단계 감독이 필요하다.
- 반복 기계 교수, ICML 2017, https://arxiv.org/abs/1705.10470, 와 Learning to Teach, ICLR 2018, https://arxiv.org/abs/1805.03643, 초록. 학습자의 상태를 아는 선생님이 다음 예시를 고르면 적은 예시로 빨리 배운다. 이득은 효율이다.
- 실패에서 고르는 교육과정. Teacher-Student Curriculum, https://arxiv.org/abs/1707.00183, Prioritized Level Replay, https://arxiv.org/abs/2010.03934, CodeIt, https://arxiv.org/abs/2402.04858. 마지막은 실패한 program을 그것이 실제로 낸 출력으로 다시 라벨을 붙여 새 과제로 쓰고 ARC 평가 과제의 15%를 푼다. 셋 다 초록.
- 알려진 분해로 잠재 code 감독하기. Policy sketches, ICML 2017, https://arxiv.org/abs/1611.01796, 결과. 과제마다 이름 붙은 하위 과제의 열을 주고 기호마다 하위 정책 하나를 공유하면, 처음 보는 과제에서 바로 성공하는 비율이 0.77 대 0.01이다. LAPS, https://arxiv.org/abs/2106.11053, 는 언어 설명으로 DreamCoder의 library 학습을 이끌어 더 나은 library와 일반화를 얻는다. Compositional Plan Vectors, https://arxiv.org/abs/1910.14033, 는 전체의 code가 부분 code의 합이 되게 묶어 학습보다 두 배 긴 연쇄를 다룬다.

agent의 해석. 중간 감독은 분포 안의 맞추기는 거의 바꾸지 않고, 더 길거나 새로운 조합에서 이득을 낸다.

## 4. code의 기능 유사성을 알아내는 데 주는 시사

agent의 정리다.

1. 같은 탐침 입력에서의 출력을 견주는 것이 가장 잘 받쳐진다. 서로의 과제 입력과 일반 격자에 두 code를 실행해 출력을 비교한다. 엄격한 판은 바꿔 넣기 시험이다. code B가 code A의 학습 출력을 재현하면 B가 A를 대신한다.
2. code vector의 거리만으로 합치지 않는다. 싸게 후보를 거르는 데에는 쓸 수 있다.
3. 합치기를 받아들일지는 DreamCoder처럼 압축으로 정한다. 게이트 데이터의 손실을 올리지 않으면서 설명을 줄일 때만 받아들인다. 어느 과제가 그 code를 썼는지에 기댄 신호는 이 문제에서 과제의 이름을 다시 가리키므로 피한다.
