# Which part fails: programmer, codebook or executor? (24 December, 15:10 KST)

Everything is measured here unless marked read or guessed. Intervals are 95% over tasks. One seed (42) a model, one upright view, no vote. "Right" = every answer token is the first choice when the true answer is fed in.

## Answer

**The executor, in all three models, if a program must also hold on grids it was not fitted to.** No better program of codes was found on net: programmer share -1 / 1 / -4 % (base / each / best setting), and at most about 9% inside the intervals. Free vectors help a little: codebook 3 to 11%. About 90% of the failures remain on net. In the best setting this is less sharp: 38% of its wrong grids do become right under some found program or vector, but about as many right ones are lost by the found codes.

**This turns round if a program only has to give one grid's answer.** Fitted to the answer itself (UPPER BOUND, not a usable program), codes reach it for 57 / 48 / 92 % of the wrong grids. The same search also reaches false answers (13 / 20 / 27 %), and the programs it finds do worse on the other grids of the rule (7.6 / 11.2 / 32.9 % right, against 15.7 / 15.5 / 50.5 % with the own program). So these are mostly fits to one grid. In the best setting the gap to the false answers is large (93 against 27% on the same 15 tasks), so there the executor can often do the grid, but we found no one program that does all grids of the rule.

## Shares of the wrong new grids of trained tasks

60 tasks a model, 20 (19 to 21) from each third of depth. 16 new grids a task that no model trained on: the search sees the 6 smallest of grids 0 to 7, the shares are counted on grids 8 to 15. Wrong grids: 414 / 415 / 268 of 480.

| % | base | each | best setting |
|---|---|---|---|
| **NET** (gains less losses, weighted to all 400 tasks) | | | |
| programmer | -1.0 [-4.8, 2.8] | 1.2 [-2.8, 5.6] | -4.2 [-19.8, 9.1] |
| codebook, vector of 32 (where codes live) | 6.5 [2.9, 10.5] | 3.4 [0.2, 6.6] | 9.7 [3.0, 17.3] |
| codebook, vector of 384 (all the executor can read) | 10.1 [6.1, 14.7] | 7.7 [4.0, 11.6] | 11.1 [3.1, 20.1] |
| executor (what stays wrong with 384) | 90.8 [84.9, 96.1] | 91.1 [86.5, 95.5] | 93.1 [77.6, 109.5] |
| **GROSS** (wrong grids that became right, losses not counted) | | | |
| programmer | 5.1 [2.6, 8.1] | 6.7 [3.3, 10.8] | 22.4 [14.4, 31.3] |
| codebook | 12.1 [7.9, 16.6] | 10.4 [6.6, 14.7] | 15.3 [8.5, 23.7] |
| executor | 82.9 [77.0, 88.0] | 82.9 [77.2, 87.9] | 62.3 [51.7, 72.5] |
| **GROSS, search on the demonstrations only** | | | |
| programmer | 0.2 [0.0, 0.7] | 1.7 [0.5, 3.2] | 16.0 [9.9, 23.0] |
| codebook | 0.7 [0.0, 2.2] | 0.0 | 14.2 [8.0, 21.3] |
| executor | 99.0 [97.3, 100] | 98.3 [96.8, 99.5] | 69.8 [59.9, 78.9] |
| demonstrations ask for nothing better, % of tasks | 68.3 | 65.0 | 20.0 |
| **UPPER BOUND, one wrong grid, fitted to its answer** | | | |
| codes reach it ("programmer") | 56.7 [45.0, 68.3] | 48.3 [35.0, 61.7] | 91.7 [83.3, 98.3] |
| only a vector reaches it ("codebook") | 41.7 | 51.7 | 8.3 |
| nothing reaches it ("executor") | 1.7 | 0.0 | 0.0 |

Read NET first. A found program also breaks grids that were right: codes lose 38 / 35 / 21 % of them, so gross shares include luck. In the best setting the net uses 24 more tasks with no wrong grid, where the found codes lost 14 of 192.

## By depth (gross, from 6 other new grids)

Depth = calls in the hand-written program.

| programmer / codebook / executor | base | each | best setting |
|---|---|---|---|
| up to 15 | 7 / 11 / 82 [72, 91] | 6 / 11 / 83 [73, 92] | 26 / 9 / 66 [51, 79] |
| 16 to 36 | 4 / 21 / 75 [64, 85] | 9 / 14 / 78 [69, 86] | 32 / 28 / 41 [23, 60] |
| over 36 | 4 / 4 / 92 [86, 97] | 6 / 7 / 88 [78, 95] | 5 / 7 / 88 [80, 96] |

In the best setting the wrong grids of deep rules are hardly ever saved by a program or vector. But deep rules are not wrong more often (right on new grids by depth: base 15 / 14 / 14, best 69 / 71 / 69 %; 400 tasks).

## Right on the 8 held-out grids, % (the 60 searched tasks, chosen for having a wrong grid)

| program | base | each | best setting |
|---|---|---|---|
| own | 13.8 | 13.5 | 44.2 |
| codes from 6 other new grids | 12.9 | 14.6 | 47.3 |
| vector 32 / 384 from them | 18.5 / 21.7 | 17.5 / 21.2 | 52.3 / 52.7 |
| codes from the demonstrations | 13.8 | 14.0 | 40.4 |
| vector 32 / 384 from them | 14.2 / 13.8 | 13.5 / 13.8 | 41.5 / 46.9 |

On the 6 grids they were fitted to: codes 31 / 38 / 81 %, vector 384 97 / 98 / 100 %. So in base and each the codes cannot even fit six grids of one rule, and the vectors fit them by heart.

Does the UPPER BOUND mean anything? True answer against a false one (two colours exchanged), same 15 tasks: codes 47 v 13, 33 v 20, 93 v 27 %. Vectors 93 to 100 v 87 to 100 %: a vector forces nearly any answer, so the vector rows of the bound say nothing.

## Evaluation tasks (search on their demonstrations only; 60 tasks, 66 questions; answers used for scoring only)

| % | base | each | best setting |
|---|---|---|---|
| right: own | 39.4 [27.5, 53.0] | 36.4 | 50.0 [37.7, 63.1] |
| right: codes found | 43.9 [31.9, 56.2] | 36.4 | 43.9 [31.8, 57.1] |
| right: vector 32 / 384 | 40.9 / 42.4 | 36.4 / 36.4 | 47.0 / 45.5 |
| wrong ones: programmer / codebook / executor (gross) | 7.5 / 0 / 92.5 [84, 100] | 2.4 / 0 / 97.6 [93, 100] | 0 / 9.1 / 90.9 [80, 100] |
| demonstrations ask for nothing better, % of tasks | 81.7 | 80.0 | 53.3 |

Where the demonstrations are already explained, 53 to 56% of the tests (base, each) and 29% (best) are still wrong. The demonstrations then carry no signal for a better program, so searching programs at test time has little to work with. No upper bound here: it would use evaluation answers to choose.

## Does the program change, and do answers fail with it? (400 tasks, 6400 new grids, no search)

| same code at the same place, % | base | each | best setting |
|---|---|---|---|
| two demonstrations of a task | 68.6 [65.8, 71.3] | 29.6 [27.9, 31.3] | 71.4 [68.4, 74.0] |
| demonstration and new grid of the rule | 44.3 [41.8, 46.8] | 16.3 [15.3, 17.4] | 66.5 [64.2, 69.0] |
| two new grids | 46.0 | 17.4 | 72.9 |
| another task (chance) | 0.7 | 0.8 | 0.9 |

| right on new grids, % | base | each | best setting |
|---|---|---|---|
| own program | 14.3 [12.4, 16.3] | 14.4 [12.5, 16.3] | 69.6 [66.0, 72.9] |
| under 1/3 of the asked pair's codes are the task's | 8.5 | 11.0 | 54.4 |
| 1/3 to 2/3 | 12.3 | 21.5 | 64.9 |
| over 2/3, not all | 17.9 | 28.6 | 69.9 |
| all | 24.9 | 10.0 (10 questions) | 76.6 |
| inside a task: share of the task's codes, right less wrong grids, points | 8.8 [5.6, 11.9] | 6.7 [4.8, 8.4] | 0.5 [-2.1, 3.1] |

They fail together, but the change is mostly not the cause. Giving the executor another program that the programmer itself writes removes this share of the failures (net):

| % of failures removed | base | each | best setting |
|---|---|---|---|
| the majority program in every slot | -0.9 | -1.0 | -5.6 [-9.0, -2.7] |
| written from the asked pair, its answer read | -0.4 [-1.3, 0.4] | 0.5 [-0.5, 1.4] | 0.5 [-3.7, 4.7] |
| written from as many other new pairs | -1.5 | -1.8 | **9.0 [5.5, 12.9]** |

So in base and each even a programmer that has seen the answer does not help. The one clear programmer loss is about 9% of failures in the best setting: generated pairs give better programs than the task's own demonstrations.

The demonstrations of trained tasks, asked themselves: 89.1 / 92.2 / 63.6 % right, and the same (89.1 / 92.3 / 62.6) without the asked pair's own program. Reading: in base and each the seen pairs are held in the executor's weights, under any program that names the task; they are not passed through that pair's codes.

## Can the search find a program that exists?

12 tasks a model whose own program works, started from another task's program (0 to 1% right), own program withheld. Held-out grids right, found codes against own: 74 v 74, 68 v 71, 78 v 85 %. So the code search is good where the executor knows the rule. Vectors from the same start give 56 to 70%: they learn by heart, so the codebook share is a lower bound.

## Checks

- My executor against each run's own forward, 140 questions a model: 0 disagreements, largest loss gap 0.012 a token.
- Fast form against it, 240 questions: 0 disagreements. Restart from kept states equals the full run.
- By hand on task 00d62c1b: losses of 5 programs at each of 6 places and 3 grids agree (gap up to 0.007).
- Every found program asked again with the slow form: same number right in 134, 133 and 130 of 135 searches (rounding).
- A first pilot was thrown away: torch.compile gave NaN, so its code search never moved. Compile is off in all rows here.

## Limits

- Not found is not proof of absence. Codes: one start (own or best of 800 programs of other tasks), at most 3 sweeps, the same code in all pairs' slots.
- "Executor" here means "not mended through the program". It does not say why. That more examples of a rule is the remedy is a guess from base 14% against best setting 70% on the same grids; I did not check that the two runs differ in nothing else.
- Fit grids are smaller than held-out ones (381 against 455 tokens). Questions of at most 900 tokens.
- The three models have different wrong grids, so their searched tasks differ.
- The net programmer share of the best setting is wide (-20 to 9%). False answers rest on 15 tasks, power on 12.

## Files and commands

Folder: /tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/design/collapse/parts

- `parts.json`: summary and per-task rows of all searches. `a_<run>.json`: every question and program without search. `tables_search.txt`, `tables_programs.txt`: all printed tables.
- `core.py`, `fast.py`, `search.py`: model, fast executor, searches.

```
export OMP_NUM_THREADS=8; PY=/data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python; EXT=/data/minjun_dev/toy-NEO/arc/external; D=<folder>
cd /home/minjun_dev/toy-NEO && $PY -B scripts/arc/mdl_edit_list.py --out $D/list.json --grids 16 --most 900 --trained $EXT/mdl_work/neo_on_arc_rearc_s42/assets/rearc_challenges.json
$D/queue.sh 1; $D/queue2.sh 1            # GPU 1, one process at a time, waits for 25 GiB free, uses at most 10
$PY -B $D/stage_a.py <run> 1             # no search
$PY -B $D/stage_b.py <run> 1 trained 0 60   # also: evaluation 0 60, power 0 12, kept 0 24 (best setting only)
$PY -B $D/table_a.py <run>; $PY -B $D/net_a.py; $PY -B $D/table_b.py; $PY -B $D/recheck.py; $PY -B $D/test1b.py <run> 1
```
Runs: neo_on_arc_base_s42, neo_on_arc_base_each_s42, neo_on_arc_rearc_s42. About 37 s a trained task.
