# Written before my measurements, 2026-12-25 19:46 KST

Known when I wrote this: the two colleagues' reports, section 14, 19 and 23 of the design, the training logs (training fit by epoch), and the
counts of right views in the stored answers. So (b) is not a blind prediction: I had seen that the training fit is lower from the first epochs on.

Runs: plain, all six, replaced, added, free vector; second seeds at early epochs (plain 43, all six 43, replaced 43); bank = the practice of section 23 at epoch 50.
Measures at every checkpoint (50 .. 300, 330):
  LOO      every demonstration of the 400 evaluation tasks asked from the others. WARNING: these pairs were training questions (once an epoch), so this is fit on them, not a held-out test.
  ONE      one demonstration shown, another asked
  NEW      new grids of the 400 training tasks
  UNSEEN   tasks written by programs of BARC, which none of these runs trained on: 4 pairs shown, the fifth asked. A clean held-out measure of reading a rule never seen.
  FEW      the 507 other training tasks with few pairs, one pair asked from the others (training questions too)
  TEST     the evaluation questions themselves, 16 views. For describing only.

(a) luck of a seed.  Two seeds of one kind differ as much, at the same epoch, as practised and plain runs do. TEST and LOO, pooled over views, are far less noisy than the score.
(b) less fit.  Practised runs are lower at every epoch from the first checkpoint on in LOO, FEW and NEW, and all runs lie on ONE curve of TEST against fit. If (b) is the whole cause, plain at the epoch with the
    practised runs' final fit has their score (about 62).
(c) codes.  Programs of two demonstrations of one evaluation task agree less in practised runs; fewer codes in use; ONE falls more than LOO; UNSEEN falls. The loss sits in tasks whose programs disagree.
(d) unseen tasks read as an operation.  Evaluation tasks' programs use the operations' codes, and those tasks lose more; the turned or exchanged answer gets likelier against the right one.
(e) short practice on small grids.  Only the added run has it, so 'added' should lose where 'replaced' does not: line ends and ends of grids (size) wrong more often, large answers most.
(f) last epochs.  No gap in TEST until about epoch 264, where the learning rate starts to fall; the gap opens between 250 and 330; practised runs gain less there.
(g) mine: the update has a fixed length.  The optimizer (normalised Muon for the matrices, Adam for the rest) divides by the size of the gradient, so an added loss cannot be 'beside' the old one: it takes a part of
    the same step. Predicts: at a checkpoint, the step computed with the practice loss lowers the task questions' loss clearly less than the step without (I guess 10 to 40% less); the gap in fit is there from the first epochs.
(h) mine: disagreeing pairs.  In the practised runs a sequence holds pairs of the task AND pairs of an operation, so the executor learns that pairs that differ are to be done one after the other. For evaluation tasks, whose
    pairs get differing programs, this hurts. Predicts: giving all pairs one and the same program helps practised runs more than plain ones; the gain from ONE to LOO is smaller in practised runs.
(i) mine: how right views are spread.  The share of right views falls by 1 point only while the score falls 6: right views stand in fewer questions. Seen already in the stored answers: 101 (plain) against 76 and 78 questions with 8 to 31
    right of 80, the same number with 32 or more (177 / 174 / 175). What is lost is the middle. Predicts for every cause: look at questions with few right views, not at the mean.
