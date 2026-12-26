# What counts as success, written 2026-12-26 10:46:56 KST, before anything was trained here

**The step I trust least:** at ARC size step 2 must work on the marks and not find the things by itself, and step 1 must foretell the marks from a code. Design 1's four minutes gave 5.0% right with its own marks, 6.5% over the rule's marks,
5.0% with nothing marked, and 0.0% right marks. Design 2 says why (nothing in the data punishes a step that ignores the marks) and gives a cure that was tried in the small world only: paste an unmarked twin of a changed thing.

**Trial.** Two arms side by side on card 3, from epoch 150 of MANY, about 17 minutes of training each, 24 tasks x 2 asked pairs an update: *paste* and *plain*. They differ in one thing: in *paste* a twin (85%) and a thing of another task (50%) are put on free
ground between step 1 and step 2, in picture and answer, unmarked. In both the guess of the marks STARTS at what the fixed rule says (design 1 had to learn the rule first and had not done so after 170 updates). The ordinary loss is left out, so the six-code path will be lost: known.
Examined on 400 BARC tasks that no run was trained on (every pair keeps its size, the rule marks some things, not all, on every pair; at most 196 cells) and on 520 exchanges of one code between hand-made tasks, real choices only (260 which, 260 do).
Counted before: "everything of the colours marked in the shown pairs" gives the rule's marks in 18.8% of the 400. A twin finds room in 43%.

| | yes | no |
|---|---|---|
| A. step 2 uses the marks (arm paste) | right over the rule's marks 10% or more AND at least 3 x right with nothing marked; where a twin is put in, right in at least 70% as many cases as without it | under 2 x, or under 40% |
| B. pasting is what does it | the twin number of *paste* 10 points or more above *plain*, or nothing-marked at most half of plain's | within 5 points on both |
| C. step 1 foretells marks on new tasks | exactly right marks 10% or more in the better arm (the colour rule alone would give 19) | under 3% |
| D. sharing (17 minutes are short, no verdict from a no) | one code moved: which and do both 10% or more of all squares and 5 above the wrong part | - |

What follows: A and C yes -> the design goes on as written, with B deciding whether pasting stays in. A no -> the closed step does not hold at ARC size, I advise against the hours. C no -> step 1 needs practice of its own before any long run, say so.
Expectation [guess]: A 60%, B 65%, C 45%, D 25%.

**Added 2026-12-26 11:01:18 KST**, the looks after 165 and 309 updates seen (paste 309: over the rule's marks 12.5, nothing marked 1.0, twin in 14.1 against 16.7 without; plain 14.5, 3.5, 5.1 against 17.9; marks right 4.0 and 2.0), nothing later: when both arms are over, what is left of my card
time goes to `search.py paste 160`: every one of the 256 codes of each place is tried on the three shown pairs of 160 held tasks. Question: is the list worth anything as a second attempt, and does the check on the shown pairs tell right lists from wrong ones? No limit; reported as it comes.

**Added 2026-12-26 11:07:28 KST**, all numbers of the trial seen (in 38% / 34% of the do squares host and donor write the very same second code, 0.8 / 0.4% for another deed; but hardly any exchange is right because step 1's marks are wrong in 96%):
`do_over_marks.py`, both arms: the exchange once more with the right marks drawn in by us, so that only step 2 is asked. **"What is done" is shared at ARC size** if, where the wanted task's own second code is right (at least 40 squares), the code of a task with another choice on other grids is right in 70% or more and
the code of another deed in 10% or less. Under 30%: not shared. The first code is read beside it, no limit (its marks are too poor). Expectation [guess]: 75% / 0% for "do"; "which" 10%.

**Added 2026-12-26 11:11:42 KST**, everything above seen, step 2 good and step 1 poor (marks right 5.7%; first codes shared between tasks with the same choice in 1.2%, with another choice 2.7%). What is left of my card time (about 5 minutes) goes to one change of step 1:
`half.py 270` goes on from the network of arm *paste*; the first code is now read from the FIRST HALF of each shown pair (picture -> the marked things alone, by the same fixed rule that the marks already come from), so the deed is not in what it is read from. Design 3 found that finished runs name such halves alike in tasks with the same choice.
There is no control with as many more updates; the control is the flat curve of the arm (4.0, 4.0, 5.7 at 309, 453, 598 updates), so only a clear jump counts. **Clear jump**: marks right on the 400 held tasks 10% or more AND the same first code for host and wanted in 10% or more of the squares, at least 3 x another choice. **No jump**: under 7% and under 5%. Else open.
Expectation [guess]: clear jump 40%, no jump 30%.

**Judged 2026-12-26 11:20:43 KST:** half.py is open by the limits above (marks right 2.0%, same first code 14.2% against 6.9% for another choice). The names table made after it (600 tasks, processor) says what it is: 33 first codes left in use, same choice and other deed 14.3%, nothing in common 11.6%. The deed has left the first code, the choice has not come in. In substance: not cured.

**Added 2026-12-26 11:20:43 KST**, before it is run: step 1 marks nothing at all in 49% of the held questions. `threshold.py` (processor, networks paste and half, 400 held tasks): is that only the threshold? Three ways to turn the same numbers into marks: (a) every cell over 0, as trained; (b) every cell over a threshold chosen on the first 200 tasks, judged on the other 200;
(c) whole things: a thing is marked when the mean over its cells is over 0, and if none is, the highest one. **Only a matter of the threshold** if (b) or (c) gives 12% exactly right marks or more in *paste* on the last 200; **not** if both stay under 8%. Expectation [guess]: (c) 9%.

**Judged 2026-12-26 11:22:03 KST:** by the letter (c) passes (13.5% on the last 200, 15.5% on all). The limit was badly set: it had no chance level. Always marking the largest thing gives 14.8%, one thing at random 9.3%. So the threshold is NOT the matter and (c) is not used as evidence for step 1.
**Added 2026-12-26 11:22:03 KST**, before it is run: `uses_code.py` (processor, network paste, 400 held tasks): the same pictures with the task's own first code and with the first code of another task of the list. Step 1 **uses its code** if a marked cell stands above an unmarked one at least 5 points more often with the own code; **does not** if the difference is under 2.
Told apart: the held tasks whose marks a library choice names on the shown pairs (100 of 400) and the others. Expectation [guess]: difference 6 points on the nameable ones, 3 on all.

**Judged 2026-12-26 11:30:36 KST:** step 1 uses its code by the limit (6.5 +- 1.2 points above another task's code, limit 5), but weakly: 58.0 against 51.4, 50 is chance. Exactly right on the 100 nameable tasks: own code 15.0, another's 9.7, always the largest thing 36.0, a fitting library choice 89.2.

**Limits of the gate and of the ARC run, fixed 2026-12-26 11:30:36 KST**, before either was started: they stand in DESIGN.md, section 5, and were not changed after this line.

**Closed 2026-12-26 11:31:59 KST.** Card time in all 28.8 minutes (24 + 1,135 + 223 + 29 + 319 s). After 11:30 only the wording of DESIGN.md was shortened; no limit was changed (first version: arc/logs/DESIGN_1130.md).
