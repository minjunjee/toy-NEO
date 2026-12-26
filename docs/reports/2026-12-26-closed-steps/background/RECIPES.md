# Exact recipes of others: steps that read one code and hand on a finished state

26 December 2026, 03:20 KST. Literature only: nothing was trained or measured here. How far I read each source: **[W]** whole, **[P]** in parts (method and the tables quoted), **[A]** abstract only, **[S]** search snippet only. Numbers are the authors' measurements unless marked *plot* (read off a figure), *counted* (by me) or *guess* (mine).

## Short answer

Yes in small worlds, unproven on ARC. Two published systems got codes that different tasks share without being told steps. In both, the executor sees only the state and one code, the state is tied to something that can be decoded, and the steps in between are never asked for the answer. I found no ARC system that does this (more than 3 searches). On the one realistic test (short list programs), such a system did not beat a single vector per task.

Example, "paint the smallest thing red" (2 = red, `#` = marked cell):

```
 shown         after code 1, honest       after code 1, smuggling    after code 2
 3 3 . . .     3 3 . . .   . . . . .      3 3 . . .   . . . . #      3 3 . . .
 3 3 . 4 .     3 3 . 4 .   . . . # .      3 3 . 4 .   . . . # .      3 3 . 2 .
 . . . . .     . . . . .   . . . . .      . . . . .   . . . . .      . . . . .
 6 6 6 . .     6 6 6 . .   . . . . .      6 6 6 . .   . . . . .      6 6 6 . .
```

In the smuggling case the extra corner mark tells step 2 "red". Code 1 then names the whole task and code 2 means "do what the corner says". Test: exchange code 2 for the "blue" code of another task. The honest step paints blue, the smuggling one still paints red.

## 1. NLI, arXiv 2604.18907 (ICLR 2026) [W, with appendix; no public code found]

| Part | What they do |
|---|---|
| Programmer | Small transformer per demonstration, 2 layers (4 for DeepCoder), giving T vectors. Mean over demonstrations at each position, then 512 scores. `z_t = softmax((scores + Gumbel noise)/τ)`, τ from 8.0 to 0.5 |
| Step | Reads the state and **only** its own code: `n = d(s_{t-1}, E^T z_t)`; `π̃ = softmax((n + Gumbel noise)/τ')`, τ' from 2.0 to 0.5. One shared executor of 2 layers |
| Skip code | `π_t = z_skip·π_{t-1} + (1 − z_skip)·π̃_t` |
| State handed on | `s_t = E_io^T π_t`: token probabilities times the ordinary token embeddings. **Soft, never rounded**; gradients cross all steps |
| Loss | Cross-entropy on the left-out pair, **after the last step only**, plus 1e-5 × expected number of different codes in the batch |
| Sizes | Width 128, 8 heads, inner 512, learning rate 2e-4, clip 2.0, batch 512, 100k batches (200k DeepCoder). Program length 10 (shifts) or 4 |
| Data | 2M examples but only 5, 3 or 20+ different tasks; sequences of fixed length 20 |
| Test-time search | Gradient ascent on the programmer's pooled vector from 1,024 starts (8,192 on Comp-I), Gaussian σ 7.5, 100 steps, temperatures lowered again, final program left soft |

**Never-met tasks** (longer shifts / shorter shifts / pairs of known rules): first guess 0 / 0 / 17%, sampling 10 / 0 / 23, search **99 / 100 / 91**. One continuous vector with search: 3 / 0 / 29. Discrete codes read as one block, with search: 1 / 0 / 20.

**Take one part out** (*plot*, base 97): no noise in the programmer 76; no price on codes 66; no skip 24; no noise in the executor 5; state not discrete 5; no step-by-step execution 2; program not discrete 1. Lowering the temperature within 1k batches gives 0% even on known tasks, 5k gives 41%, 10k or more 100%.

**Search** (*plot*, Comp-I, 1 → 400 gradient steps): 1 start 14 → 19%; 128 starts 30 → 49; 4,096 starts 57 → 84. Many starts matter more than the gradient.

**DeepCoder** (*plot*, mean of five splits): NLI about 17%, one vector 17, in-context 12, ExeDec (told the true programs) 23. NLI wins on longer programs (17 against 10) and loses on new functionality (14 against 23). Training with true programs added lifts NLI to about 20 and leaves the one-vector model at 17.

**Before rebuilding.** (a) The price on codes is written two ways: equation 3 charges the same code again at another position, Appendix H charges it once. Only the second rewards reuse across positions. (b) Annealing is "exponential" in the tables, "linear" in Appendix D. (c) DeepCoder data is 11.6M tasks in the text, 2M in the appendix. (d) Not given: how the code enters `d`, demonstrations per task, search step size, how the best start is chosen. (e) Smuggling was never tested, and the soft state leaves room for it. (f) The authors' own limits: no arguments ("add k"), strictly serial, costly search.

## 2. Others with learned steps on an explicit state

**The paper this project's idea comes from, 2605.03413 [P: method, tables, settings].** The programmer sees the current state and the target and picks the next code; the executor sees only state and code. Codebook 6 (36 also works), up to 4 steps, commitment 0.25, programmer learning rate × 0.25. Two parts carry it:
- *Grounding*: 0.1 × ‖s − encode(decode(s))‖². Without it, one-code-one-primitive falls from 1.000 to 0.002 and never-met tasks from 0.933 to 0.000.
- *Loss only at the best length*, `argmin λ^k · loss_k`. A real price on length (λ = 1.2) drops primitives to 0.213 and never-met tasks to 0.160. The settings actually used are 0.95 to 1.05, mostly ending at 1.0 or below: almost no price.

Choosing each code after seeing the executed state lets the *first guess* work on never-met tasks (grid world 0.933, arithmetic 0.35–0.57). It fails on longer arithmetic (0.02–0.04), where 1,024 sampled lists with a vote give 0.52–0.71.

**"When do two hops suffice", 2612.15632 [P].** A looped transformer follows a chain of named instructions and is trained on answers of at most 2 steps. Test at 128 steps, one seed (Table 18), edits made between loops of a finished model:

| Trained on | untouched | instruction shown fresh | state decoded and embedded again | both |
|---|---|---|---|---|
| answers only | 0.7 | 0.3 | 0.7 | **99.3** |
| answers + states pulled to their own embeddings (depth ≤ 2) | 1.0 | **100** | 0.0 | 100 |

So the fresh, untouched instruction is at least as important as the clean state. Built in from the start (fresh instruction, soft decoded state, one shared block), it reaches 100% at all tested depths. But the instructions are *given*, not learned.

| System | State handed on | How the list is found | What was shown |
|---|---|---|---|
| CRL 1807.04640 [P] | soft ordinary tokens; modules never see the task | RL over modules, short tasks first | trained on 20 of 25 pairs at length 2–5: held-out pairs at length 10, about 60% at 100 terms; slow (about 1M iterations after all data are in); modules invented mixed languages |
| Stack-NMN 1807.08556 [P] | **stack of marks over an always readable picture** | soft choice, end to end | VQA 93.0% (96.5 told; older system untold 69.0); trained on two tasks sharing modules 93.0 → 93.9 and 93.4 → 95.4. Module kinds made by hand |
| SQOOP 1811.12889 [P] | features | wiring and arguments learned | fails when each part has 1 partner; with 2 partners succeeds in 9 of 10 runs |
| Faithful modules 2005.00724 [P] | marks | trained on the answer | marks do not mean what the module is called: F1 0.11 at 71.2% accuracy; 0.47 at 68.7% with extra supervision |
| 2510.14095 [P] | argmax tokens, embedded again | true states, or a loss that lets the model pick its own order | trained to 32, tested at 128: continuous state 28.6 ± 36.3, discrete 94.1 ± 4.0, plus self-correction 99.6 ± 0.6 |
| PLAD 2011.13045 [P] | true executor given | train the programmer on **its own executed programs** | shape match 53.4 (RL) → 74.3; 36 h → 0.85 h |
| CodeIt 2402.04858 [P] | hand-made ARC language | run any sampled program, call its outcome the task | 59 of 400 ARC evaluation tasks; 42 without this relabelling |

## 3. Smuggling through states

*How much room (counted):* a 30×30 grid of 10 colours holds about 2,990 bits, its marks 900, one code of 512 only 9, six codes 54. Rounding the state removes the invisible channel, not visible private marks. An unused corner is enough.

| Remedy | Evidence | Cost |
|---|---|---|
| Round or decode the state | Concept models: a hard bottleneck stops leakage (Havasi, NeurIPS 2022 [P]); soft values of irrelevant concepts give 69% where chance is 50 (2106.13314 [P]). Quantised messages helped on shifted tests (2107.02367 [P]) | Birds: soft joint 82.7%, hard 79.5, hard with concepts predicted in turn 81.7. Up to 11 × time per epoch for the last |
| Noise on the state | CycleGAN hides its input in faint signal (1712.02950 [P]). Training with noise: hidden-information gap 27.4 → 9.2 (1908.01517 [P]) | none there: match .157 → .167 |
| **Swap**: write the code in one scene, carry it out in another | Latent actions, 2605.20223 [P]: leak measure +0.69 → −3.18 dB; return 0.05 → 0.16 ± 0.07 (true actions 0.18 ± 0.12; other remedies 0.15–0.18) | needs pairs that share the action |
| States unrelated to the right answer | 2612.15632: training on synthetic states; adding noise and longer chains, walks of 128 steps 35 → 100% | not stated |
| Small open side channel | Havasi: 20 binary values close the accuracy gap; interventions still work | every added bit is room to hide in (*guess*) |
| Rewriting by a second model | 2310.18512 [P]: at most 3 bits per KB remain | does not touch what is carried by the *choice* of content [S] |

## 4. Finished grids for a token-by-token writer, without decoding step by step

- **Write the whole grid at once.** LoopViT 2602.02156 and LoopSight 2611.28575 [both P] fill a 64×64 canvas in one pass. LoopSight-Medium has the owner's shape (**width 384, 8 blocks, 6 loops**, 10M parameters) and reports **67.5%** on ARC-AGI-1; LoopViT-Medium 63.8. Both put the loss **on the last loop only**. They use two tries and fine-tune on each test task's demonstrations, so this is not comparable with scores without that. No codes.
- **Start from a half-hidden true grid, then the model's own.** DRM 2604.18839 [P]: hide a random share of the output, 3 warm-up rounds without gradient on the model's own state, then 4–6 with gradient, loss at the end. ARC-Easy 45.7 → 50.5 (7M). No warm-up 0.0. **Ordinary one-step masked diffusion from scratch: 0.0% (7M), 0.7% (70M).**
- **Give each step an easier target** (truth, less and less hidden): DIS 2511.16886 [P], ARC-1 at equal small compute 27.1 → 40.0, against the full baseline 40.4 → 41.3. The order is imposed, so it teaches nothing about operations.
- **Two passes.** 1906.04331 [P]: predict all tokens at once from the true prefix, mix half of them in, loss on pass 2. About 25% slower, as good as true step-by-step sampling. SUNDAE 2112.06749 and self-conditioning 2208.04202 [P]: the model's own estimate as input needs no gradient; under 25% more time.
- **Gradient through the written token.** Feeding soft-argmax embeddings on, 1704.06970 [P]: BLEU 19.1 → 20.6. I found no comparison of rounded against soft states in a step-by-step executor.

## 5. Which three have evidence for our case, and which popular one has none

**1. A step closed on both sides: a fresh code and nothing else of the task, and a state decoded and embedded again.** NLI 97 → 2–5 without it, the original paper 1.000 → 0.002, the two-hop loop 0.7 → 99.3. Neither half is enough on an ungrounded model. Marks over a readable picture are a workable state (Stack-NMN), but only with module kinds made by hand.

**2. Search over executed lists, in training as well as at test.** Propose many, run them, keep what explains the demonstrations, train the programmer on lists that were really run. NLI 0–17 → 91–100, original paper's long lists 0.02–0.04 → 0.52–0.71, CodeIt 42 → 59, PLAD 53 → 74. NLI's first guess failed on never-met tasks; the original paper's, made step by step on executed states, failed only on long lists. Search *in training* has evidence only where the executor was given.

**3. States that come from elsewhere.** Steps must work on states of other tasks, on noisy ones and on the model's own two-pass guesses. This should make private marks worthless (*my inference*), which rounding alone cannot do. Evidence: the swap in latent actions, noise in CycleGAN, synthetic states in the two-hop loop, DRM's warm-up 0 → 50 (a score, not sharing). It has not been shown together with learned codes.

**The popular one with no evidence: asking for the whole answer after every loop.** The owner's model does it (weight 0.3 after iterations 1 to 5, project notes). It can raise a score (TRM 34.7 → 45.7 in DRM's Table 1), but I found no case where it made steps shared. Neither system with shared codes does it. A ported relative of it reached 0.26% at 3 steps in 2612.15632 (20% at its best number of loops). LoopViT and LoopSight reach high ARC scores without it. It rewards putting the whole task into code 1 (*my inference*; the earlier design notes say the same).

**A second warning:** a price on program *length* harmed sharing (1.000 → 0.213). NLI's price on *different codes* helped (66 → 97, *plot*), but only where parts had to be extracted from longer rules.

**How I would build it in (*guess*, untested).** Between steps, write grid and marks in one parallel pass, embed them again, and show only the next code. Keep the token writer for the answer, but let it see only the last state, or the rule goes around the steps. Add a skip code, so that unused steps change nothing. Drop the loss on iterations 1 to 5. In a share of the batches, take the state from another task, and use the code-exchange test above as the alarm. Give each part at least two partners in training. **Main risk to the score:** reading one code at a time through a written-out state closes paths the score may use today; in Havasi a hard bottleneck cost accuracy until a small side channel was added.

## Failed or not checked

- No success criterion was fixed beforehand, because nothing was measured.
- Most papers were read in part. 2026 preprints may be unreviewed. Table 18 is one seed.
- Abstract only: DiscoLoop 2607.00341, ExeDec 2307.13883, STROP 2605.27696, HOUDINI 1804.00218, SELECT/LOAD 2611.39310. Not obtained: 2611.21921. Register machines and slot world models were touched by search only.
- Several SQOOP digits were garbled in the text version and decoded by hand.
- One search query contained the public model name from 2605.03413, after which the project is named. No owner or file name was sent.
