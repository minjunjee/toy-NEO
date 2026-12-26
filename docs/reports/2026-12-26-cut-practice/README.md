# Practice from a list made by a program (neo_on_arc_rearc_cutbank_all6_s42)

The best setting (`neo_on_arc_rearc_bank_all6_s42`) with one difference: the short questions beside every training batch are no longer about our own 27 kinds of operation but about 51 operations that a program chose, 14 kinds that the cut finds by itself and 37 pieces cut from the RE-ARC verifiers. 12 questions a batch instead of 8. Why, and what it can and cannot show: `JUDGE.md`. What counts as a success, fixed before the start: `MARKS.md`. Two checks on 26 December found faults in the first form of the package; they were repaired before the start, and `MARKS.md` says what changed.

The pieces come from hand-written solutions (Hodel's RE-ARC verifiers). That has to stand beside every number of this run.

## What was repaired before the start

- **Questions without an answer.** A piece often takes "the first" of a set or "the largest" among equals. On the tasks it was cut from that choice makes no difference; on foreign grids Python took whatever came first in its memory. In the first form 14% of the drawn questions about pieces asked for such an answer, and 150 of the 608 exam questions. Now only grids are used on which the answer stays the same whatever order the sets have (`making/ties.py`, `making/told.py`). Piece 58 (join THE 8 with THE 2) had 103 such grids left and is off the list.
- **Questions with a second reading.** The network sees every question from any side and in any colours. A question is now refused when a practised piece, seen from another side or in other colours, explains all shown pairs and answers otherwise. Together: 34% of the questions about pieces were not told by their pairs, now 0 of 1480 (`tests/told_test.py`).
- **The exam.** Made again without such questions; seven exams in place of one; a step that rightly changes nothing is asked and no longer counted as wrong, so that a perfect network reaches 93 of 93 tasks (before: 88 of 95). The finished networks score six points more on the pieces now, so the lines of mark 2 went up by six, from 65 and 45 to 71 and 51; no line went down.
- **Operations that were "kept back" only in their own colours.** Pieces 7, 11 and 64 and two of our kinds are left out of mark 4, because a practised operation does the same in other colours or from another side. That no question shows what a kept-back operation would make (`tests/draw_test.py`) holds in the grids' own colours and direction only.

## Start, look, end

| | Command | What it does |
|---|---|---|
| start | `./run_cut.sh neo_on_arc_rearc_cutbank_all6_s42 <GPU 0-3>` | makes the run's folder, wants 57 GiB free, starts the training and prints the two process ids to stop it by |
| look | `./look.sh 50 <GPU>`, later `./look.sh 100 <GPU>` | asks the network of that epoch, about one and a half minutes and 2 GiB; prints "holds" or "STOP" for every stop rule; ends with 3 when one is broken. It stops nothing |
| end | `./after.sh <GPU>` | all marks with "pass", "open" or "fail", and what has to be said beside mark 1 |

Good to know:

- A run that stopped goes on with `scripts/arc/external/mdlarc_neo_go_on.sh neo_on_arc_rearc_cutbank_all6_s42 <GPU>` from its newest checkpoint, one every ten epochs. Tried with the trial (`tests/go_on.sh`). That script does not take the 46 GiB at once; put `RESERVE_GIB=46 PYTHONPATH=<repo>/scripts/arc/external/reserve` before it for the same protection.
- `peak_allocated_gib=46.00` in the log is that reservation, not the need. The need, measured without it on the heaviest batches of all 330 epochs: 44.1 GiB (`results/memory_of_the_heaviest_batches.txt`).
- The evaluation after the training decodes in large batches: it took up to about 60 GiB in a try of 200 seconds. With less room it halves the batch and goes on.
- Time: 109 s an epoch when nothing else computes on the card (the first after a start 130 s, and two minutes before it), so about 10 hours for 330 epochs and up to 0.7 hours for the evaluation (`results/trial_log_lines.txt`); about 193 s an epoch beside another job, measured with the first form of the package.
- `right_by_kind` in the log: first the 14 kinds, then the 37 pieces, in the order of `DRAWN` in `src/bank_practice.py`.
- In `measure_operations.py` the row "kinds held out" stays empty for this run, because the 3 kinds kept back now stand among the 22 it asks. `by_kind.py` shows the 22 apart: 9 practised, 10 not practised, 3 kept back.

## Files

- `run_cut.sh` the launcher. `ONLY_FILES=1`, `EVERY=1`, `MDL_WORK`, `MDL_RUNS` are for tests; `QUESTIONS=11` if the memory does not suffice.
- `src/` the three files in which the run differs from the finished one.
  - `bank_practice.py` draws the questions, written by `making/make_practice.py` out of the finished run's file.
  - `cut_list.json` what is practised (`found`, `pieces`), what is kept back (`held`, `held kinds`) and what was taken off (`off`).
  - `pieces.npz` (4 MB) the pieces as text, the tasks each comes from, what each makes of up to 2,000 of the 14,044 grids, and for each of these grids what the other readings of a question would answer. Nothing of the verifiers runs in the training.
- `exam_cut.py`, `exam_cut.pkl.xz` (1.5 MB) the seven exams: in each 16 questions an operation on grids no run was trained on, and the 93 tasks of the list step by step.
- `count.py` counts the SHARED tasks and what stands beside them; `judge_run.py` prints that for any result, `shared_by_kind.py` the looser counts, `marks.py` holds the numbers of `MARKS.md` against the results, `by_kind.py` reads what the project's own `measure_operations.py` wrote.
- `results/` what the exam gave: the two finished runs (`cut-finished_s42`, `_s43`), the finished s42 at epochs 50 and 100, the run without practice (`cut-no_practice_s42`). `memory_of_the_heaviest_batches.txt` and `trial_log_lines.txt` come from the tests. The new run's results go there too.
- `making/` makes the list again: `make_list.sh short` (five minutes, from `searches.tar.xz`) or `make_list.sh all` (from the verifiers). It writes into `/data/minjun_dev/toy-NEO/arc/cutbank/making` and only compares with the package.
  `short` gives everything in the package exactly, the exams too. `all` gives a close but not equal list, since the searches stop by the clock: tried twice on 26 December, 17 and 18 minutes. The second time, after the repair: 52 operations in place of 51 and 98 tasks in place of 93; the 14 kinds and the 3 kept-back kinds were the same, 35 of the 37 practised pieces were practised again, 8 of the 11 kept-back pieces were kept back again. The run uses the list in `src/`, whatever a remake gives.
  1. `cut.py` cuts the 400 verifiers at every grid they compute; `same.py` puts pieces together that act the same.
  2. `search.py`, `count27.py`, `search_core.py` find lists of up to four pieces or of our own operations for every training task, kept when right on new pairs.
  3. `run_pieces.py`, `usable.py`, `classes.py` run the pieces on foreign grids and say which can be practised and which are one operation up to colour and direction.
  4. `ceiling.py`, `choose.py` (with `best.py`, integer programming) choose the operations; `final_list.py` says what is practised and kept back; `make_pieces.py` makes the first form of `pieces.npz`, `told.py` (with `ties.py`) the one the run uses.
  5. `make_practice.py`, `new_pairs.py`, `prep_exam.py` (with `steps.py` and `lists.pkl`, the judge's lists of the tasks) make `bank_practice.py` and the exams; `compare.py` compares. `places.py` says where everything stands.
- `tests/`
  - `told_test.py` every question about a piece is told by its pairs. `planted_marks.py` made-up networks through the marks. `draw_test.py` every operation is drawn, nothing kept back is shown (in the grids' own colours). `tools_test.py` the measuring tools take the new file.
  - `test_loader.py`, `same_batches.py` the 16 ordinary sequences of a batch are the same as in the finished run.
  - `trial.sh` one real start of a few epochs under other folders, `practice_loss.py` reads its checkpoints, `go_on.sh` lets it go on from its last checkpoint, `trial_clean.sh` removes it.
  - `batch_sizes.py`, `heavy_batches.py`, `memory.sh`, `heavy.py` the size of every batch of the run, and the memory of the heaviest.
  - `elsewhere.sh`, `elsewhere.py` a measuring script on a run whose files stand in other folders.
