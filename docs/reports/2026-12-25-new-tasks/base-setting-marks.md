# What is expected of the new-tasks training in the base setting, and what counts as pass and fail

Written 25 December 20:50 KST. At this time none of the trainings below has been started. The only thing running of them is a test with batches of 8 that is still in its first epoch, and nothing of its answers has been looked at.
Two marks were moved away from the plan's because finished runs of the base setting, which are other trainings, already show that they cannot be met or cannot fail there. The reasons stand beside them.

The runs:
- KNOWN: neo_on_arc_base_spliced_off_bank_all6_known_arc_s42. The finished run neo_on_arc_base_spliced_off_bank_all6_s42 without the demonstrations of the 400 evaluation tasks.
- CONTROL: neo_on_arc_base_spliced_off_all6_known_arc_s42. The same without the 22 practised kinds (turns, mirrors and colour exchanges stay practised).
- LEARNED: neo_on_arc_base_spliced_off_bank_all6_known_arc_s42_learned_replayed. KNOWN goes on for 180 epochs with the 400 evaluation tasks beside the known ones and the practice, codebook kept.

## Conditions: the later values are read only if both hold

| measured on KNOWN | finished run with the same practice | plan's mark | mark here | expected |
|---|---|---|---|---|
| fixed program of the 22 practised kinds on new grids (measure_operations.py 40) | 82.5 (s42), 84.3 (s43), 13.7 without practice | 75 or more | 75 or more, as in the plan | about 79. There are 26 % fewer updates and practised questions, because the epochs are shorter |
| the known tasks' own new grids (kept_tasks.py, "reads itself", 380 tasks x 8) | 23.9 (s42), 24.1 (s43), 18.9 without practice | 60 or more | 19 or more | 22 to 25 |

Why 19 and not 60: 60 belongs to the best setting, which sees a thousand made pairs of every training task. The base setting sees three or four, and its finished run has 24. With 60 the condition would fail whatever happens.
19 is 5 points under the finished run: a loss of that size would say that leaving 400 tasks out has spoilt the training as a whole.

## Before learning: does the meaning reach tasks the network has never seen?

1. The eleven named tasks (library_bank.py, then known_lists.py; the test grids are only counted at the end)
   - pass: 5 or more, of these at least 2 that need two or three operations and at least 1 whose rule no known task has. Fail: 2 or fewer. In between: neither. These are the plan's marks and they carry over, because
     they only depend on how well the 22 kinds are run, and that is as good in the base setting as the plan assumes.
   - expected: 3 to 6 for KNOWN, most likely 4 or 5, so the pass mark is close to a coin toss and one task decides. 0 or 1 for CONTROL.
     Counted from the chances per grid of the finished runs: 3.0 if every demonstration and test must come out right on its own, 6.0 if only the test does (expect_named.py).
   - 7039b2d7 (729 cells) and aa4ec2a5 (644 cells) are not expected at all: operations are right on 8 % of grids above 400 cells (12 questions; practice shows none above 150). So of the two tasks that alone would allow
     the words "a new combination" (aa4ec2a5 and be03b35f), only be03b35f is left, with a chance of about one in five. That sentence will most likely not be earned in the base setting, and not getting it is no failure of it.
   - KNOWN minus CONTROL must be at least 3 tasks before anything is said to come from the practice.
2. Added here, because eleven tasks are few: the fixed programs of the 22 kinds on grids of the DEMONSTRATIONS of the 400 evaluation tasks, answers made by our own operations (operations_on_new_tasks.py, 880 questions).
   No test of an evaluation task is opened. The finished run, which had learned these demonstrations, has 81.4 (s42).
   - pass: 70 or more. Fail: under 50. Expected: 74 to 80 for KNOWN, 10 to 20 for CONTROL.
3. Score of the 400 tasks with every weight as it is ("read only"): no mark. The two-stage run without codes had 26.12. Expected 18 to 25.

## After learning (LEARNED)

| measured | plan: pass / fail | here: pass / fail | expected |
|---|---|---|---|
| fall of the 22 practised kinds, with the programs KNOWN had | 5 or less / more than 10 | the same | 0 to 5: the practice goes on and the codes cannot move, only what reads them |
| fall of the known tasks' new grids | 5 or less / more than 10 | 3 or less / more than 6 | 0 to 3. The level is 24 here and not 69, so 10 points would be nearly half of what there is |
| ARC-AGI-1 score, against the finished run that learned all at once (56.12) | at most 4 lower / more than 7 lower | at most 10 lower / more than 13 lower | 46 to 51, that is 5 to 10 lower |

Why the score has other marks: the plan's 4 and 7 are the 1.8 points that learning the 400 later cost the network without codes in the best setting, plus 2 and plus 5. In the base setting the same thing cost the
network without codes 7.9 points (68.25 all at once, 60.38 later with the known tasks shown again; both counted by votes, as the finished run is; 6.0 points when the answers are re-ranked, which our runs do not do).
The same two margins on top give 10 and 13. By the plan's 4 and 7 a NEO that loses exactly as much as the network without codes would be a failure.
The interesting number is therefore the loss of NEO minus 7.9. If it is above 5, keeping the codebook costs something, and the run with a free codebook (KEPT=0) is the next question.
(Corrected at 20:51 KST, before any result: the first version of this file compared with the 6.0 of re-ranked answers and had 6 and 10.)

One seed. Two runs of the same model differ by about 3 points by chance. Whatever falls between pass and fail is written as neither.

## What a failure would lead to

- Condition 1 fails (under 75): repeat with 446 epochs or BANK=16, so that every kind is practised as often as in the finished run, before anything is concluded. Not a reason to change the plan for the best setting.
- "Before" fails although condition 1 holds: hand over the best program of every operation by hand. If the tasks then come out, the search is at fault; if not, the meaning does not reach new tasks, and the
  12 to 18 hours of the best setting should not be spent on the same design.
- "After" fails for the practised kinds: more practice in the second stage only (2.5 hours to repeat here, 5 in the best setting).
