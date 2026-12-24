# Check of cases/, parts/ and data/ (24 December)

I tried to refute their main answers. Totals recounted from the raw answer files with my own code agree wherever I recounted. What changes is the reading: three answers fall as general statements, most others need a limit. Everything here is measured unless marked *read* or *guess*. NEO+ and loop+ are the best setting with and without NEO; loop is the model without NEO.

## The three things to know
1. **The base collapse is real, but new RE-ARC grids make it look bigger than it is.** A new RE-ARC pair has 528 tokens (median), an own pair 216.

   | % right, one view | trained pairs | new RE-ARC grids | those of an own pair's size | new ORIGINAL grids (evaluation tests, mean of 80 views) |
   |---|---|---|---|---|
   | NEO | 90.0 | 12.9 | 20.0 [17, 23] | 33.2 |
   | each | 92.5 | 12.5 | 18.6 | 34.9 |
   | six vectors | 94.3 | 18.9 | 27.1 | 39.3 |
   | loop (no NEO) | 99.7 | 25.1 | 34.4 [31, 39] | 48.8 |
   | NEO+ | 65.3 | 68.6 | 71.2 | 40.5 |
   | loop+ | 84.0 | 80.5 | 82.5 | 58.0 |

   The evaluation tasks are other and harder tasks, with only their demonstrations trained, so 33 and 49 are, if anything, low (*guess*). So much of 13 to 69 comes from training on the generator that also makes the test. On original grids the same change brings 7 to 9 points a view; there the added pairs belong to OTHER tasks, so nobody has measured what more pairs of a task bring on its original grids.
2. **Colours and directions is the strongest finding of the three reports.** It passed three new tests (below). But it does not explain the whole gap on tasks never seen.
3. **"The executor fails" does not say what to repair.** It means "not mended through the program after training".

## Verdicts

### cases/
| answer | verdict | reason |
|---|---|---|
| Base: trained pairs right, new grids wrong, at every depth and domain, with or without NEO | stands with a limit | Size of the drop, see the table. The model without NEO memorises pairs too, so it is not a fault of the codes. NEO does so more: on rules with 0 to 1 bits, where it fits as well as the loop at epoch 300 (99.5 and 96.9), new grids are 18.6 against 25.4, gap 6.8 [4.8, 8.9]. |
| What is short in the base setting is grids a task, not depth | stands with a limit | Not shown by 12.9 to 68.6: two things changed, and training and test share a generator. Better support: inside NEO+ itself, tasks with about 1,000 pairs keep 69.2 to 68.6, evaluation tasks with about 3 pairs fall from 74.5 (demonstrations) to 41.9 (tests), though the grids differ too. And the older run with 4 to all pairs (*read*). |
| Best setting: no collapse on new grids | stands with a limit | True for the 400 tasks with RE-ARC pairs, on RE-ARC grids. The same model still falls by 32 points on evaluation tasks. "More grids would not help" is a reading. |
| Depth and size do not explain NEO's gap | stands | Recounted. Second seed and domain cells agree. |
| Domain does (recolouring) | stands with a limit | With colours and directions held, 9.7±6.9 is left on new grids, 1.3±8.9 on own pairs. Cells 3 to 10 have no reliable order. |
| Behind it stands what must be told: colours, directions | stands | See the three tests. The cause (narrow passage) is still not tested by changing the passage. |
| With nothing to tell, NEO equals the model without NEO | falls as a general statement | Only in the best setting on trained rules. Base: 18.8 against 26.8. Evaluation tasks without a new colour: 42.9 against 58.0 a view, 69.1 against 79.8 in two answers. |

**Three tests of the colours reading**
- *Is NEO+ only less trained?* No. loop+ at epoch 300 has the same training accuracy (69.9% against 70.6%). On rules naming 2+ colours it has 70.6, NEO+ 33.9 (gap 36.7 [28, 45]). On rules with 0 to 1 bits it is WORSE than NEO+ (75.6 against 83.8).
- *Is it the one upright view?* No. Over 8 turned and recoloured views: 2+ colours 34.5 against 75.8, others 74.4 against 79.9. Votes narrow it but do not close it: right in at least 2 of 8 views 56.0 against 86.3.
- *Is it RE-ARC's grids or the late look at the table?* No. Evaluation tasks grouped by their demonstrations only, 80 views: 2 or more colours new in the output (32 tasks) 9.6 against 54.7, gap 45 [34, 56]; none new (280 tasks) gap 15 [12, 18]; one (88) gap 15 [9, 21].
- **Limit for the plan:** those 32 tasks carry about 20% of the evaluation gap (3.6 of 17.5 points a view; 2.4 of 11.7 in two answers). Named colours that are not new, and directions, cannot be counted there, so 20% is a lower bound of their share. A colour and direction argument may still leave most of the evaluation gap.

### parts/
| answer | verdict | reason |
|---|---|---|
| The executor is the main failing part, base and each | stands with a limit | Net 90.8 and 91.1 come back. But codes gave all six search grids in only 3 and 5 of 60 tasks, and the model without NEO fails alike. So the reading is: the rule was not learned. It does not follow that the executor is the part to rebuild. |
| The same, best setting | falls as a general statement | The interval is 78 to 109. It is two groups: on rules with 3.5+ bits (20 tasks) a free vector removes 30% [9, 49] of the failures, on the others (40 tasks) 3% [-14, 20]. A frozen executor also cannot show what a wider passage DURING training does: 62.8 against 33.9 on rules with 2+ colours. This removes the clash with cases/. |
| No better program of codes on net | stands for base and each, open for the best setting | Best: -4.2 counts losses from replacing programs that already gave all six search grids. Keeping those: -2.1 [-17, 11]. Too wide to say zero. |
| Best setting has the one clear programmer loss (9%) | falls | Showing RE-ARC pairs instead of own demonstrations removes 27% [20, 33] of the failures of the model WITHOUT NEO, and 7% [3, 10] of NEO+'s. It is the demonstrations, not the programmer. |
| The executor can often do the grid (92%, upper bound) | stands with a limit | 48 of the 60 grids were at most 2 wrong tokens away (47 of them reached). The false answers changed about half of the cells, so 93 against 27 was not a fair comparison. With false answers made nearer: at most 2 wrong tokens 6 of 8 reached (true 42 of 43); 3 or more 2 of 45 (true 7 of 10). So it is special to the true answer only on the few far grids. |
| A changed program is mostly not the cause | stands | -0.4, 0.5 and 0.5% of failures come back. |

Its 60 evaluation tasks are easier than all 400: 39.4 against 35.1 (base), 50.0 against 41.5 (best).

### data/
| answer | verdict | reason |
|---|---|---|
| Success on unseen tasks falls with depth and with size | stands | Own fit: -9.7 [-13, -6] and -5.3 [-9, -1] a doubling. Holds with the kind of change added (-10.1, -7.0), for two answers, for the share of views, and without the longest quarter of questions. It is about NEW rules. On trained rules with many pairs depth costs little (-1.5±2.5 NEO+, -2.4±2.3 loop+). No conflict with cases/. |
| The whole rule helps (+33 points), parts show nothing | stands with a limit | +33, chance 0.9%. But 26 families of twins, not 36 tasks: [5, 58]. Inside one task (known for one seed, not another): 3 better, 1 worse, 5 same. Nothing found for parts is weak evidence: by the report's own count chance alone moves its main measure of parts by 11 points. |
| Short: pairs, combinations; not short: deep tasks, operation names | stands as counts | 159 of 400 over 30 calls, 1,793 links, 833 in one task: all come back. A count does not show that deep data is enough. Nobody varied it. |
| Weak domain: a new smaller grid | stands with a limit | 12.3 against 44.7 on unseen tasks (36 tasks). NOT a limit of the model: with about 1,000 pairs these 43 rules are above the average on new grids (loop+ 83.1 of 80.5, NEO+ 78.1 of 68.6), in the base far below it (loop 11.6 of 25.1, NEO 7.5 of 12.9). |

## For the map: transition, task, primitive
- TRANSITION: all base models, with or without NEO. NEO keeps 22% of its trained rate at equal grid size, the loop 35%.
- TASK: best setting on its 400 tasks. Exception: rules with several colours or a direction, which NEO+ has not learned at all.
- PRIMITIVE: none of the three reports measured it for the codes. The twin result speaks for whole rules, for a model without NEO.

## Evaluation answers
Nothing was chosen with them. Only parts/ opens them, after the search, to score; its search and its stop rule use demonstrations. cases/ and data/ never open them. I used them to score 10 runs, and grouped tasks by demonstrations only. Searches in parts/ on trained tasks do use the answers of 6 generated grids, as it says.

## Confounds looked at
- Token limit: no question lost a demonstration in cases/. In data/ 4 of 594 questions are over 5,581 tokens. parts/ asks at most 900 tokens and gets 14.3 / 14.4 / 69.6 against 12.9 / 12.5 / 68.6 in cases/.
- Tasks that share a rule: with families as the unit the whole gap is 11.9 [9.4, 14.7], that of rules with 2+ colours 42 [34, 51].
- Updates and batch: the training settings of NEO+ and one vector+ differ only in the run name. All reach 330 epochs.

## Limits of this check
One seed of NEO+. Original grids come from other tasks than RE-ARC grids; no run has the 400 tasks with an original pair held out, which would settle verdict 1. The votes here are shares of views, not the full scoring (its scores: 67.5 and 80.5). The nearer false answers still had more wrong tokens (median 5) than the true ones (1), so few pairs compare at equal distance. The groups by bits in parts/ were made after its results.

## Files and commands (this folder)
`P=/home/minjun_dev/toy-NEO/.venv/bin/python; $P -B <file>`: `recount_cases.py` totals, `matched_grids.py` same size, `evalviews.py` and `eval_colours.py` evaluation, `parts_check.py`, `parts_net.py`, `upper.py` parts, `data_check.py`, `cross.py`, `small.py`, `after.py` tables of the new runs.
New GPU runs (GPU 2, 3.9 GiB, one at a time): `run2.sh` (`ask2.py`: loop+ and loop at epoch 300, 8 views of NEO+ and loop+), `run3.sh` (`near_false.py`). Raw rows: `ask2_*.json`, `near_false_*.jsonl`.
