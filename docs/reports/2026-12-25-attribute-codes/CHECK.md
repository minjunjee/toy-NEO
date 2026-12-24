# Check of RESULT.md: a code for the attribute

24 December, 22:35 UTC. "Measured" unless marked *read* or *guess*. My scripts, plan and answers: `check/`. Nothing of the designer's was changed.

## Verdict

**The numbers hold. The answer "No" is too strong. It is true for this small table of acts and directions, and mostly because the table is small.**

I gave the same arm C 20 more whats, so that every act of direction also knows the four diagonals. The held out pairs stayed the same. The right act code and direction code put together then draw 61% instead of 16% (changed objects given).
As many extra rules without new values give 5%. The fuller table without pressure on the codes gives 0%. So it takes both: **codes pressed to be shared, and acts practised with most of their values.**
It is still no pass: 55% found from 3 pairs (mark: 70%), and the old code tried in turned views gets 92%.

## 1. What I counted again

- **Saved answers**, own script: every number I compared is the same (all arms, held out pairs, both kinds, swaps of C, B, D and C_valueonly at seed 0). Hashes of the marks: unchanged.
- **Checkpoints**, own questions, own world code, own choice of codes and own scoring (A, B, C, C_plain, A_told, E; 18 runs):

| whole output right, % | theirs | mine |
|---|---|---|
| C, directions, found / put together | 23 / 14 | 21 / 15 |
| C, colours, found / put together | 83 / 74 | 82 / 74 |
| B, directions, found / put together | 19 / 0 | 19 / 0 |
| A in views, directions / colours | 94 / 97 | 92 / 94 |
| E, "up", found / put together | 3 / 0 | 3 / 0 |

- **Holdout**, own world code, 256 pairs of every rule in all 9 training files: no held out act and value by name. 2.5 to 3.6% of single pairs can also be read as a held out what (theirs: 3 to 4%), at most 70% for one rule. Clean enough, and it could only have helped C.

## 2. The other explanation: the table was too small

**The hint in their own answers.** Half of the held out direction pairs belong to acts known with only 2 values (slide, copy, keep). One can hardly tell what "slide" is from two directions.

| arm C, by how many values the act is known with | pairs | found | any vector fitted to 3 pairs |
|---|---|---|---|
| 2 | 12 | 2 | 8 |
| 3 | 7 | 33 | 49 |
| 6 or 7 | 5 | 63 | 92 |

For slide no vector at all works, even fitted to 48 pairs (0%). There the network lacks the operation. No codebook can mend that.

**The test** (plan and reading written down before the runs: `check/PLAN.txt`). 512 old rules plus 180 new ones, 28 known cells of act times direction become 48. Added pairs that a held out what could explain were thrown out. Directions, changed objects given, one number a seed:

| | put together | found from 3 pairs |
|---|---|---|
| C as it was | 16 (11, 24, 13) | 23 (20, 25, 25) |
| C, 180 more rules, no new value | 5 (2, 8) | 8 (8, 8) |
| **C, fuller table** | **61 (59, 61, 64)** | **60 (55, 61, 63)** |
| B, fuller table, nothing pressed | 0 (0, 0) | 20 (22, 17) |
| A_told, one whole code, as it was | 17 (15, 13, 23) | 17 (15, 13, 22) |
| A_told, fuller table | 38 (26, 50) | 37 (25, 50) |

- My line was 60, so this is just over it. With the where code found too it is 56 and 55.
- By act in C, before and after: move and extend 42 to 95, keep 0 to 84, copy 1 to 22, slide 0 to 17. So copy and slide still fail.
- The separate code beats whole codes that are told the same by 33 and 11 points. Two seeds, so likely but not settled.
- Colours, put together: 100% in all five added C runs (their seed 0: 27%).

**What I could not explain away.** Their point that a value must be known from several acts holds. In the thin table, move 1 and move 2 know 6 or 7 values, and still get 1%.

**What RESULT.md leaves out.** In arm E, "left" and "down", known from other acts too, reach 47% put together (32, 55, 53), against 29% for the same four pairs in C. "Keep left" goes from 3 to 49%, but 10% with separate keys. Sharing with "leftmost" seems to help. Few pairs, and other training rules.

**Wording to change**
- "No. A separate attribute code does not make left work" should be "Not with 28 known pairs of act and direction. With 48 it does for move, extend and keep, not for copy and slide."
- "What the user already has does it" is true for the small world, where known codes are searched in 43 views. NEO trains in views and votes over them; it has no such search (*read*, context.md).

## 3. What follows for NEO on ARC

**Form.** One act code plus ONE argument, read together in the same step as one vector.
- The argument comes from a small fixed alphabet: 10 colours, 8 directions, "none". Not a second free codebook.
- A colour argument points at the same colour symbol that the grid and the selection use. Evidence: without that pointer 32% instead of 83%; with separate keys 0% instead of 84%.
- "None" has to be allowed. Flip, erase and many ARC steps have no argument.
- This tells the model that colours and directions exist, not which task uses which. It must be declared.
- The tree for several codes a step (`slots`, PROGRAM_CODES=2) is a start (*read*). It draws both codes from one shared book, so the second one needs its own alphabet.

**What presses them apart.** Not the split alone: in B no direction code can be put together with another act, also with the fuller table. C needed lists of partners, and ARC has none.
1. *Our own views can replace the lists.* Write the program in one view of a task, run it in another: the act code stays, the argument moves with the colours or the turn. An act code that hides a colour is then wrong.
   - By trying all renamings: views fix a colour exactly. For sides they leave one doubt, whether two acts mean the same end by "left".
   - Small test, nothing told about rules, one seed: all 126 colour rules chose their own colour, in both versions I tried. Both codes taken from other rules drew 100%.
   - **Directions failed in both versions.** They settled on corners instead of sides and even known rules broke. So start with colours.
2. *Fill the table.* Practise each operation alone with all colours and directions. Views do this for every task, so NEO should not lack the pairs held out here. That is why I expect fewer and clearer codes, not many new abilities (*guess*).

**First test in NEO: colours only.** Keep the network and the data, add the colour argument and the swap between views.
- On answers that are right, change only the argument: only the cells of that colour may change.
- Take the act code from another task: the answer must stay right.
- Count again how often a wrong new colour is another new colour of the same answer (now 57%).

## 4. What this small world cannot tell

- **Attributes read off the grid** ("in the colour of the largest", "towards the nearest wall"). A fixed symbol cannot say this. The argument would have to be looked up in the grid. Test it here before ARC.
- **Several steps.** One selection and one act a rule, so which colour belongs to which object never comes up. That is NEO's main mistake.
- **Noise in finding codes.** Here about 500 pairs of codes are all tried on 3 clean pairs. NEO writes its codes in one go, and pairs of one task agree on only 64% of them (*read*). Two codes a step are two chances to be wrong. A sign here: in views, C with the fuller table falls below A (87 against 92 on the same pairs), perhaps because more candidates fit 3 pairs by luck (*guess*).
- **ARC accuracy.** Nothing here predicts it.

## 5. Limits of this check

- 3 seeds for C with the fuller table, 2 for each control, 1 for the views test. The seeds share 5 of their 8 direction pairs.
- The diagonals of slide, extend, copy and keep are my definitions, and a world of 7 acts times 8 directions favours an attribute code.
- C with the fuller table is told more partners, because it has more rules.
- The order of the later runs, A_told and the second views test were decided after I had seen earlier results. `check/PLAN.txt` says when.
- GPU 2 only, at most 12 GiB, at least 25 GiB free at every start. None of my processes is left. The added training files are deleted; `check/wide/code/make_wide.py` makes them again.
