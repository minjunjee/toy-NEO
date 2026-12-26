# The best setting with 4,000 further questions an epoch

**Seed 42 is running.** The lead started it on card 1 on 26 December 2026 at 18:20 KST, with exactly the files of this folder (compared byte for byte). Training pid 1139109. Seed 43 is ready to start.

`neo_on_arc_rearc_bank_all6_many_s42` is the finished run `neo_on_arc_rearc_bank_all6_s42` (70.88%) plus the further questions of `neo_on_arc_base_spliced_off_bank_all6_many_s42`: 4,000 an epoch about 100,149 BARC tasks, weight 0.6, parts of at most 60,000 tokens.

## Start on card 1

```
X=/home/minjun_dev/toy-NEO/scripts/arc/external; R=/data/minjun_dev/toy-NEO/runs_mdlarc; N=neo_on_arc_rearc_bank_all6_many_s42
B=/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/many_best
cp -n $B/mdlarc_neo_many_best.patch $B/mdlarc_neo_many_best.py $B/mdlarc_neo_many_best_run.sh $X/
nohup $X/mdlarc_neo_when_free.sh 1 58368 $X/mdlarc_neo_many_best_run.sh $N 1 > $R/wait_many_best.log 2>&1 &
```

This is the command that started seed 42. **Seed 43** is the same with `N=neo_on_arc_rearc_bank_all6_many_s43` and another log for the waiting, such as `wait_many_best_s43.log`. It waits until no training or evaluation is on card 1 and 57 GiB of it are free, for 24 hours at most (`WAIT=<seconds>` changes that). The three files are installed already; `cp -n` then leaves them alone. A run that exists is refused.

**Look after the first epochs.** Seed 42 passed all of this:
- `$R/wait_many_best.log` says "pool: the one of 26 December, 01:28 KST".
- `$R/$N.log` says `reserved 46 GiB`, `pool a0a28ca47c2b74f0`, `more epoch=1 asked=4000` and `waited=0.0s`, or close to it.
- `bank epoch=1` has `tokens=425690 pairs=7319/29861` with seed 42 and `tokens=427910 pairs=7291/29774` with seed 43, as in the finished runs.
- `epoch_stats` shows a peak of 46 GiB or a little more. That is the memory held from the start and no fault.

## Stop

```
cat $R/$N.pids                      # <pid of the starter> <pid of the training>
ps -o pid,args -p <pid of the training>
kill <pid of the training>          # only if that is this run; the starter then ends by itself
```

## Go on

Ten seconds after the stop or later:

```
RESERVE_GIB=46 PYTHONPATH=$X/reserve $X/mdlarc_neo_go_on.sh $N 1
```

The same questions come as without a stop. A checkpoint is written every ten epochs, so at most ten are lost. Without the first two words it goes on too, but holds no memory, and others can fill the card. Dropout may draw other numbers than without a stop, as in the original code.

## Hours, memory, disk

| | |
|---|---|
| Training | 128 to 134 s an epoch alone on the card (epochs 2 to 12 of the real run; epoch 1 took 144 s with compiling), so about 12 hours. Seed 42 should end its training at about 06:30 KST on 27 December. With neighbours as seed 42 of the finished run had them (13.4 hours instead of 9.3), it would be about 17 hours (calculated). |
| Evaluation | about 40 minutes, so a score at about 07:10 KST |
| Memory | 46 GiB held in training, 47.0 GiB of the card in the real run. The training itself needed 43.3 GiB in a test of 60 updates, the largest batch of all 330 epochs among them (71,121 tokens). The evaluation of the finished run took 52.9 GiB, so 57 are asked for. |
| Disk on /data | about 2 GB: 1.1 of checkpoints, 0.6 of `pool/`, which may go once the score is there |

## What to know when reading the result

1. **The practised questions drift.** The ordinary questions are those of the finished run, token for token, in every epoch. The practised ones are the same in epoch 1. After that a kind comes more often the more of its questions this network answers wrong. The rule is unchanged, but the network is another one. To show the size: with the answers of the seed 43 run, 3,840 of 3,840 practised questions of seed 42 stay the same in epoch 2, 3,169 in epoch 165 and 1,508 in epoch 290.
2. **Weight 0.6** gives the further questions 35% of an update's loss weight here and 37.5% in the base run. For one answer token it is 1.84 times an ordinary one here and 0.98 there, because an update here has more ordinary tokens. `WEIGHT=0.33` would keep the weight of a token; it needs a name such as `_many_xw033_s42`.
3. **Compare with both finished runs**, 70.88 (seed 42) and 67.50 (seed 43), mean 69.2. Seeds lie 3.4 points apart, so one run does not settle a small difference.
4. **Two old marks say nothing about this run** (counted, `out/f_marks.txt`):
   - Kinds held out, in `measure_operations.py`. 499 tasks of the pool show one of the five kinds that the practice never shows, 6,581 questions in 330 epochs.
   - `held_colours.py`. 1,397 tasks show one of its four kinds, and 3,757 of their 18,419 questions paint in a colour held out from that kind.
   - New combinations of practised parts, also in `measure_operations.py`, very probably occur in the pool too. Not counted.
5. Of the demonstrations of evaluation tasks, trivial pairs of two tasks occur in 9 pool tasks. No test pair does: 0 of 419, up to turns and colours.

## The files

| | |
|---|---|
| `mdlarc_neo_many_best.patch` | against `mdlARC_neo_bank_beside`. Its changed lines are those of `mdlarc_neo_many.patch`, all of them and no others; only the places differ. `more_tasks.py` is byte for byte that of the base run. |
| `mdlarc_neo_many_best.py` | makes the run's files. It takes the checks of the pool from `mdlarc_neo_many.py`, which is in the repository. |
| `mdlarc_neo_many_best_run.sh` | the launcher; its head explains every setting |
| `tests/`, `out/` | tests and what they printed. `tests/all_cpu.sh` runs those that need no card, 20 minutes. |
| `attack/` | the checker's own tests and older copies of the three files. Not for use. |

## Tested

The runs marked "again" repeat the builder's tests on the final files.

| | |
|---|---|
| No further questions, processor, tiny network (again) | the same to the last bit as the untouched code: losses of 64 batches, gradients, weights after 16 updates, log, random state |
| Ordinary and practised questions, full size (again) | 0 of 1,920 batches differ for seed 42 and 0 of 1,440 for seed 43 when both codes are given the same answers |
| Further questions against those of the base run (again, test repaired) | 10 epochs, 4,000 of 4,000 each. Four of the epochs are ones where a round of the pool ends and 7 to 39 tasks rightly come twice. |
| Loss (again) | gradient = ordinary + 0.5 practised + 0.6 further, apart by at most 2.1e-6 |
| Stop and go on, processor (again) | the same batches, log lines and weights; another weight, another list or no further questions is refused |
| Launcher (again) | seeds 42 and 43 differ from the finished runs in `run_name` alone; 13 refusals work |
| Installed layout | the start command above in a copy of the scripts folder, making the files only |
| Card 2, tiny network, 2 views (again) | started, stopped by its pid, gone on **with the held memory of the command above**, evaluated to the score line. The go-on script was a copy that differs in the folders alone. |
| Two whole epochs of both codes on card 2, small network, real loaders, compiled, half precision | 0 of 960 batches have other ordinary or practised questions, 0 of 240 updates another learning rate or momentum, codes move after the same updates (`attack/out/real_compare.txt`; its first line compares clipped gradients and means nothing, `first_update.txt` is the right one) |
| Measuring scripts | `check.py`, `measure_operations.py` and `early_gate.py` run on the checkpoint of that test with `pool/` taken away. So short a training has nothing right, so this shows that they run and no more. |
| Largest batch, all 330 epochs | 71,121 tokens with seed 42 and 70,724 with seed 43; the largest further part has 38,313 and 36,747 |
| The real run, epochs 1 to 12 | epochs 1 and 2 practise what the finished run did: the same questions of each kind, answer tokens and pairs. From epoch 3 on they drift. The loss of the ordinary questions is 0.406 after epoch 3 against 0.419. It never waited for further questions. |

## Not tested

- The evaluation with 80 views on this code. `evaluate.py` is that of the finished run.
- A stop and go on at full size, and the real `mdlarc_neo_go_on.sh` on this run.
- Seed 43 on a card. Its further questions could be compared with nothing, because the base run has no seed 43.
- No control with few tasks (FEW) exists for the best setting, so a better score would not say whether many tasks or more questions did it.
- Whether the marks of `docs/reports/2026-12-26-many-tasks` (`look.sh`) run on this run's checkpoints. They ran on those of the base run, whose checkpoints have the same new entry `more`.
