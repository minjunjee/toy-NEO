# What this project already knows about steps carried out one after another

Reading only, 26 Dec 2026, 03:10 to 03:18 KST. No run of my own. "Measured" and "counted" mean measured or counted by the experiment cited; "guess" marks my own inference. Mostly one to three seeds.

**Sources**, all under `/home/minjun_dev/toy-NEO/docs/`: INS `insights-by-experiment.md`, ABL `ablations.md`, DEC `decisions.md`, RL `research-log.md`. In `reports/`: AL `2026-12-15-autoresearch-log.md`, FR `2026-12-13-for-review.md`, FP `2026-12-22-fewer-pairs-design.md`, LR `2026-12-23-longer-rules-design.md`, ND `2026-12-23-neo-on-arc-design.md`, TT `2026-12-16-two-track-summary.md`, BASE `2026-12-21-arc-agi-1-base.md`, MAP `2026-12-24-collapse-map/MAP.md`, PE / PT `2026-12-24-programs-of-any-length/notes-executor.md` / `notes-theorizer.md`, POR `2026-12-25-parts-of-rules/RESULT.md`, SH `2026-12-25-shared-halves/RESULT.md`, LIT `neo-on-arc/design-2026-12-24/literature.md`.

## Short answer

1. A finished grid between steps is **needed but not enough**. Every time, parts became shared codes only when something else pinned down the state in the middle: examples of one step alone, or a target for "which object" read from the pair.
2. The nearest test of our question has been run (row 9). "Which things" and "what is done" had separate codes with a hard mask between them, and learned from the answer's error alone. It **failed: 11 to 23%** on new pairings. The parts were able to do it; the assignment of codes to rules never settled. Told which object changed (read from each pair), given row and column positions and a price on much-used codes, it reached 91%, with a free vector instead of a code for "which"; with codes for both, 83 to 87%.
3. On ARC, a run handing on nothing but a grid between steps it found itself scored about half of its hidden-state twin (16.4 against 30.7%), with two things changed at once.
4. Inside Looped mdlARC, closed steps work and cost no score, but only for operations practised singly. That practice, not the codebook, made the sharing.

**One example (row 9; drawn by me).** Rule: "the topmost object moves down one".

```
input          step 1, which: topmost   step 2, what: down one
. 2 2 . .      . x x . .                . . . . .
. . . . .      . . . . .                . 2 2 . .
. . . 3 .      . . . . .                . . . 3 .
. . . 3 .      . . . . .                . . . 3 .
```

The model should reuse "topmost" from "topmost, paint 5" and "down one" from "leftmost, down one". Trained on the answer's error alone, it did not. Even with a target for the changed object it read "leftmost" in 93% of these cases (measured, AL 1824): the reader saw which cells had changed, a move also changes the cells below the object, and "down" had only been trained with "leftmost". The remedy was to show the reader the whole changed object instead of the changed cells (AL 1826), and to give it row and column positions (AL 1989).

## 1. Every experiment with a list of steps

"Told" = the steps, their names or their cut were given.

| # | World, date | State handed on | Steps | Codes became parts? Shared? | Score | Cause of failure, as measured | Source |
|---|---|---|---|---|---|---|---|
| 1 | Grid world, official NEO, Nov | one hidden vector | found | no | transfer to new input 0.02% | vector cannot hold the grid | INS 23-76, 3702 |
| 2 | Grid world, lab transformer | colour probabilities per cell | found, up to 5 | partly | 40%; one-part tasks 57, four parts 21 | hidden part of the state is used; a part spreads over many codes | INS 354, 414 |
| 3 | same, faster parts | probabilities | found | no: two codes form an address, 78 code pairs for one flip | reconstruction 81, transfer 13 | only the grid handed on: 76.3 to 2.3 | INS 341-346 |
| 4 | same, trained with hard grid | **hard grid** | found | partly: a rough step, then a repair step | 37.6 / 29.6 | nothing asks for one operation a step | INS 352-366 |
| 5 | same, trained on one step, chained later | hard grid | one-step pairs picked by hidden length (told) | yes, shared | 83; six seeds 64 | without the hidden length 19-35; further multi-step training destroys it in 150-300 updates | INS 415-432 |
| 6 | Compositional-ARC, 14 Dec | hard grid | first six pairs known to be one transform | yes, shared | 98.7 (paper 86.7) | no such mark: 0.4-0.7; a theory per episode 35-84, unstable: one transform splits over 14-16 codes by object size | FR 334-357; RL 903, 907; AL 502-513 |
| 7 | COGITAO | hard grid | names and order told | names given | new orders 81.5 | steps also see the original input: 16.6. **Training on pairs only, never a single: 0.0 in all five** | FR 359-368; RL 908, 911 |
| 8 | 20 transforms, frozen codes, length 2-8 | hard grid | learned singly | yes, shared | true programs 100; found at length 6: 61, by big search 95 | finding the list, not running it | AL 572-627, 2212 |
| 9 | **Control test, 6 "which" x 6 "what"**, 18 Dec | **hard mask, chosen cells only** | cut told, rules not named | answer's error only: no | new pairings **11-23** | assignment never settles; with labels the same parts reach 78-100 | AL 1583-1637 |
| 9b | same, plus target, positions, price | same | same | "what": yes, purity 87; "which" was a free vector | **90.9**, three seeds; with "which" codes 83-87 | "which" leaks into "what" and back until blocked | AL 1721-1834, 1978-2023, 2138 |
| 10 | Fewer pairs, 26 x 71 parts, 22 Dec | hard choice of object | cut told, target from the pair, each rule its own codes | **line up by themselves**: same parts are nearest neighbours in 97-100%, but every rule keeps its own code | new pairings from 3 pairs: 7 / 36 / 89 / 98.5 with 8 / 32 / 128 / 512 known rules | truly new parts stay at 41 | FP 98, 255-260, 319 |
| 11 | Longer rules, 23 Dec | hard grid | 58 operations known; joins found | operations given | two to four steps 96-99 | without rules that contain earlier ones 2.7; from three pairs directly 0.7 | LR 85-109 |
| 12 | ARC 16 cells, `neo_arc_l2t`, 13 Dec | hidden tokens weakly pulled to a grid, plus original input | found, up to 4 | no | 31.9-32.1 of 210; one code per task 32.9 | uses the longest length almost always; frozen 2.4 | FR 129-142; `src/models/neo_arc_l2t.py` 16-25 |
| 13 | ARC 16 cells, `arc16_neo_thin`, 14 Dec | **hard grid**, original input still visible | found, up to 6, single steps mixed in | not measured | **16.4** against 30.7 for its twin | not separated: smaller executor as well | RL 816, 822, 824 |
| 14 | ARC 16 cells, hard EM, 14 Dec | hard grid, original input visible | single steps told, from solutions | half: purity 0.67 | 13-17; whole program by execution 21-22 | no known program: 3 of 210 fit with up to two codes | FR 249-319; RL 857, 873 |
| 15 | ARC typed state, 16-20 Dec | two grids, two masks, two small values, object list | told, from a hand-made language | shared operations 97-99, private 59-95 | search 3.8-5.2 of 210; true programs given **14 of 400** | state fits 133 of 283 tasks; new operations cannot be learned from 3 examples | AL 728-869, 2518-2555; DEC 231-243 |
| 16 | ARC 16 cells, row 9 moved over, 19 Dec | mask, one step | cut told | with masks from true answers: 4 codes serve 30 tasks | 0-0.5 of 210 | chooser exact on none of those 30 | AL 2027-2150 |
| 17 | NEO in Looped mdlARC, 23 Dec | hidden state through six loops (not closed) | found | no; a turn = 50 codes | 49-57; 66.2 without NEO | first code names the task, the rest repeat it | ND 168-195, 241-260; MAP 23-27 |
| 18 | same, **grid written after each operation**, 24-26 Dec | hard grid only | 22 kinds practised singly; lists found by search | **yes: 6 and 7 real tasks** use one program for a common step | 56.1 / 56.9 (55.7 before) | combinations of practised parts 2.8 / 0.8: the program names the whole operation | ND 606-786 |
| 19 | same, "choose, then act", 25 Dec | picture and marks, written | cut and marks told | halves shared by 2+ tasks: yes | never-met joinings 51-53; 4.7 in the long run | half the choices private; choices that compare objects 44-51 | POR 16, 219-346; SH 14-126; ND 1269-1311 |

Outside the project, NLI (arXiv 2604.18907) hands on a distribution over ordinary symbols, uses only an error at the end, and finds shared shift codes untold. It then solves 91 to 100% of new combinations, but only with search; its reader alone gives 0 to 17%. Few operations, no ARC (LIT 120-143).

## 2. Where sharing arose untold, and what was special

- **Cleanly:** rows 5 and 6 (single steps were picked out for them), 9b, 10, and four turns that came apart when the executor chose among six noisy programs for three pairs of one sequence (297 of 300 pairs right, PE 93-94). Also "one shared code plus its own colour code" for exchanges (PE 119).
- **Common to all:** (a) each training group showed one operation, or one choice and one act; (b) two or more pairs known to follow the same rule, or a code held per rule; (c) the part met many partners: 128 rules with 32,768 pairs in all beat 32 rules with a million, 90 to 66% (FP 398-407); (d) what passed between the parts was visible and hard.
- **Row 18 is only half untold:** we chose the kinds. Without the codebook the same practice gave 84.2% and 5 shared tasks, and scored 61.4 instead of 56-57 (one seed, ND 788-829).
- **Never:** sharing arising from first and last grids of rules of several grid steps. Rows 2 and 4 got part of the way with one-step tasks in the mixture; row 7 without any gave 0.0, even with the names told.

## 3. Causes of failure that came back

| Cause | Seen in | What fixed it |
|---|---|---|
| A step reads the original input again and learns "what came before" | 6, 7, 12-14 | Hide it: 16.6 to 81.5. But keep the current whole picture beside the marks: 16 to 73% of joinings run (POR 16) |
| Hidden or soft state carries messages | 2, 3, 12, 17 | Hand on only the hard grid. In the ARC model, two exchanges: 10.7% in one run, 99.9% with the grid written between (PE 26-44). Then rough-and-repair steps appear (row 4): not fixed |
| Soft mask leaks: 0.5% of cells chosen, 100% reproduced | 6 | Cut the mask to 0 or 1 (DEC 211-219) |
| "Which" hides in "what", or the reverse | 9 | Act sees only chosen cells; the reader sees the changed object, not the change; small cost per chosen cell |
| First step says "mark the cells that change" | 19 | Nothing tested. 59 of 400 tasks can be written so (POR 228) |
| Assignment never settles, splits or merges | 5, 6, 9 | Two or more pairs per rule, all codes as candidates, a price on much-used codes: one pair 13-29 even with the price, two pairs 64, two with the price 78, though two of five seeds got worse (ABL 13-26). Splitting by object size: nothing |
| Training through the whole list destroys good codes | 5 | Only leaving out pairs the list cannot explain, which reads hidden length; one seed of three (INS 3713) |
| Code names the task | 12, 17, 18 | Practising an operation across tasks. Parts of an operation: nothing yet |
| Search finds lists that fit by accident | 14, 15, 18 | Unseen demonstrations. With perfect hand-written operations on real tasks, 106 lists that fit the demonstrations were right and 432 wrong (PT 18-32). For evaluation tasks: nothing |
| Search must know the state in the middle | 8, 15 | A programmer that sees executed grids: 1 to 61% at length 6. On ARC: nothing |
| Practised abilities vanish in later training | 5, 19 | One old question in three: 82.9 kept, else 3.3 (SH 119-126) |

## 4. ARC with a grid as the state, and Looped mdlARC

| Model | Test set | Score |
|---|---|---|
| Grid only between found steps (row 13) | 210 tasks up to 16 cells | 16.4 |
| Hard EM steps; whole program by execution (row 14) | same 210 | 13-17; 21-22 |
| Typed state, searched; true programs given (row 15) | 210; 400 | 3.8-5.2; 14 |
| One code per task, no steps | same 210 | 32.9 |
| Closed operations inside Looped mdlARC (row 18) | 400 | 56.1 / 56.9 |
| Same setting without NEO; best setting without NEO | 400 | 66.2; 80.5 (MAP 27, 36) |
| Looped mdlARC, own four runs; author | 400 | 79.3-81.9, mean 80.6; 81.4 (BASE 183-192) |

The older rows trailed by roughly 60 points, but the comparison is loose: the 210 are the smaller grids, and Looped mdlARC trains on the evaluation tasks' demonstrations from the start. Reading only, it gets 26%, or 42 with RE-ARC (BASE 82, 223).

**Why it was left** (DEC 231-263): even true programs gave 14%, a counted ceiling for a grid alone was 9.8% (18.0 with a selection, 26.5 with small values, 48.0 with loops over objects; FR 323-332), and evaluation tasks had to be solved. On 21 Dec the project moved to Looped mdlARC. The ceiling belongs to that hand-made language and to operations frozen before the task. It does not rule out closed steps inside a model that also learns each task (my guess; row 18 lost no score).

## 5. What a new design has to respect

1. **Write the state out, and pin it.** Hard picture, marks, and small values if needed; no original input. Then add a signal for the middle state, because closing alone gave rough-and-repair steps (row 4) or no parts (row 9).
2. **Assign codes by execution over several pairs of one rule, with many partners per part.** Give positions for "topmost" and "largest", block the change from the reader of "which", and put a price on codes.
3. **Little is shared on ARC at fine grain.** After 350 known tasks 5.9% of new ones consist of known steps only, 26.8% have one new step (ND 1207-1209). A shared half has a median of 3 program lines, a private one 18.5 (POR 234). Learning the new part from three demonstrations decides the score.
4. **Two controls are compulsory:** the same model without a codebook, and one go with equal information. In the 20-minute trial lists beat one go 51 to 29 of 250 on new joinings, but lost 46 to 54 when read from a rule's own pairs (POR 274-346). Judge a split by unseen pairs and by sharing, never by fit.

**The open question nobody has tested.** Does variety alone pin the state in the middle? That is: two or more closed steps (picture, marks, a small value) learned from first and last grids only, with no single-step examples, no marks and no target for the changed object, where each part meets dozens of partners. Row 9 tried it with six partners at most and failed; row 10 had the variety but also the target. The cheapest decisive test is row 10's world with row 9's rule, answer's error only, at 32, 128 and 512 rules. If it fails there, ARC needs a pinning signal. Also untried: training through such a list inside Looped mdlARC. Row 18 practised operations singly and joined them only at test time.

## Not checked

- Only in part or by keyword: `research-overview.md`, `research-log.md`, `HANDOFF.md`, `2026-11-28-arc.md` after line 108, several `design-2026-12-24` notes. Not read: `first-design.md`, `PLAN.md`, `attack_score.md` of `programs-of-any-length`. `2026-11-23-em` and `2026-12-14-hard-em` hold only figures and data.
- Row 13 is one seed; I found no test of whether its codes are shared. A 28 Nov trial of three codes in sequence (34 against 41% for one code) was stopped early and is not in the table (ABL 231).
- "Nobody has tested" means: I found no such run in what I read.
