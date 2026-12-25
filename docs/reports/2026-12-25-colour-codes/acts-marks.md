# Acts shared between tasks: what is measured, and what counts (written 25 December 2026, 04:59 KST, before any figure of mine)

Seen before writing this: design document sections 2, 13, 14, 18; the four example tasks; and, by printing the stored colour result, the programs of the first 17 painting tasks of that file (00d62c1b .. 3eda0437).
Found while preparing: the shared list of "unseen" grids (runs_mdlarc/lists/lists.json, used by practice/ex.py) is the base runs' list; 6,398 of its 6,400 pairs are in the training data of the two RE-ARC runs.
I therefore use a new list, lists-new.json: 16 grids a task made with the generators, none of them in that training data (to be checked by count).

## Material
400 ARC training tasks. "Own pairs" = demonstrations and test pairs, 1,718. New grids 1-8 of a task CHOOSE, 9-16 COUNT. Runs: neo_on_arc_rearc_spliced_off_s42 (main), neo_on_arc_rearc_s42 (no practice),
neo_on_arc_base_spliced_off_s42 (base setting). One seed each.

## Words
- Program of a task: every own pair is read alone, six codes each; the program is that of the pair which agrees most with the task's other pairs (codes in common, summed; first one at a tie).
- Solves: the program, handed over by one pair of single cells, gives the whole answer right in at least 4 of the task's 8 counting grids (every token the most likely one). "Works" = a task's program solves its own task.
- Relation of two tasks, by RUNNING the hand-written solutions (RE-ARC verifiers) on each other's new grids, nothing from the network:
  same rule: one solution gives the other's answers in at least half of 8 grids, as it is.
  same act, other colour: the same after one colour of the answer is replaced by one other colour, the same replacement on all grids counted.
  different: neither.

## 1. Groups
Level 5: all tasks with the same codes 1-5, at least two different programs among them. Level 4: the same with codes 1-4. All listed.
Likeness of two tasks, three rules, fixed now:
  text      functions called or handed on in the two hand-written solutions (colours and numbers are not functions and do not count): weighted overlap, weight log(400 / tasks that use it), shared weight over the weight of both. PRIMARY.
  label     I read the solution of every task of a mixed, shuffled list that does not say which task is in which group, or whether the group is real, and give it one act out of the closed list below. 1 if the two labels are equal.
  run       1 if the relation is "same rule" or "same act, other colour".
A group's likeness = the mean over its pairs of tasks with different programs. Random groups have the same size: (a) any tasks, (b) tasks whose answers are of the same kind of size (as large as the input in every own pair, or not) as
the real group's tasks one by one. Text and run: 1,000 random groups a real one. Label: one random group (b) a real one. Reported: real minus random, 95% interval by drawing the GROUPS again; how often a real group beats a random one.
Everything twice: all pairs, and without pairs of the same rule or the same act in another colour ("different" only), because the question is about tasks with different rules.
Closed list of acts: fill-enclosed, complete-shape-or-pattern, draw-line, recolour-objects, recolour-everything, move-objects, copy-objects, remove, cut-out, turn-whole, tile-or-mirror, scale, combine-panels, answer-by-count-or-property,
rearrange, surround, other.

## 2. Exchange
Program = codes 1..k of A + codes k+1..6 of B, asked on B's grids. k = 5 and k = 4. For every ordered pair of tasks where B works (as many as the GPU time allows, choice of B by grid size only).
If A and B have the same codes 1..k this IS B's own program and tests nothing: such pairs are counted apart and never as a success.
Success of a pair: solves B, and A's whole program does not solve B. Groups of pairs: codes 1..k partly shared, same act by the relation above (twins), random. The random pairs also say how often B's last code does it alone whatever stands in front.
For pairs that do share codes 1..k the test with content is A's whole program on B's grids. Wanted: B's own answer (must fail, else the last code says nothing); the answer of A's hand-written solution on B's grid, or B's answer in
A's paint colour where both paint one colour that no input holds (must come out if codes 1..k are an act of its own).

## 3. The one number
A task T is "written in shared primitives" if all hold:
  (a) its program works;
  (b) there is a cut k in 1..5 and two other tasks A and C with A's codes 1..k = T's codes 1..k and C's codes k+1..6 = T's codes k+1..6;
  (c) neither A nor C has T's rule: not "same rule" by the hand-written solutions, and the whole program of A and that of C do not solve T;
  (d) both parts are needed: with codes 1..k, or codes k+1..6, taken from a random other task, T is solved in at most 1 of 10 draws, each side.
Number = such T over 400, interval by drawing the tasks again. Loose form: A may be the same act in another colour. Strict form: A is "different" by the hand-written solutions. Both are given; the strict one answers the user's wish.
Beside it: (a); the weaker "each of the six codes stands at the same place in some task of another rule"; the level by chance when at every place the codes are dealt anew among the 400 tasks (1,000 times).

## 4. Which acts
By label, by kind of answer size, and by whether the solution works on objects: how many tasks, how many count under 3.

## Extra, direction ("push + left")
Every own pair turned by a quarter, half, three quarters turn, input and output, and read. For tasks whose rule changes under the turn (the hand-written solution does not commute with it): which places change? Are the codes that change the same
in tasks with different rules? Exchange: T's upright program with the changed codes taken from another task's turned program, wanted the turned answer; against the codes of another turn.

## What I will call yes
"Act codes are shared between tasks with different rules" only if, on pairs that are "different", text likeness of the level-5 groups is above random groups (b) with the interval above 0, AND label likeness too, AND for the pairs that share the
front A's program on B's grids does A's rule or B's act in A's colour in at least 20% of the pairs with a wanted answer, random pairs at most 5%.
If it holds only with "same act, other colour" pairs: "one act code for several colours of the same act", not "acts shared between different rules". One seed: nothing here is a claim before a second seed.

## Added 05:06 KST, after the counts of groups (sizes only: main run 28 groups and 66 tasks at level 5, 58 groups and 152 tasks at level 4), before any member was looked at
- Labels are given to ALL 400 tasks, in a shuffled order and under a number instead of the task's name, from pictures of the first two demonstrations (the solution text only where the picture is not clear). So they serve all three runs and section 4,
  and nothing says which task is in a group. Random groups for the label rule can then be drawn 1,000 times too.
- Codes 1-4 are nearly one choice: the program of a task mostly begins with one code said three or four times. Dealing the codes anew place by place therefore gives 0 groups by chance and says little; the likeness tests are the ones that count.
- The relation of two tasks is decided on 3 of the counting grids first; where none is right in any way it is "different", else all 8 are run.
- Labels of all 400 tasks written 05:07 KST, before any group was opened (labels.py, md5 3a74ea5f).
- 05:14 KST. By the new grids alone 3aa6fb7a and 60b61512 come out as "different" (the generators' grids are harder than ARC's own: shapes touch each other). To be strict about "tasks with different rules", two tasks now also count as the same rule or
  the same act when one's solution gives at least half of the other's OWN pairs right (as it is, or with one colour replaced). Decided on these two tasks before the likeness figures were computed.
- 05:21 KST, after the groups and the likeness figures were seen, before any exchange was run (GPU 3 had no room yet). Added, so found AFTER looking: in the run without practice places 5 AND 6 look like the colour (427 448 yellow, 318 290 red, 507 381 blue, 417 464 green, 429 212 light blue),
  so the colour is also exchanged as a pair of codes (cut 4), taken from what OTHER tasks write for that colour. And three more kinds of question: two tasks of different rules with the very same six codes (whose rule does the program do?), and a program on grids of unrelated
  tasks where its hand-written solution gives an answer (is the act carried out anywhere, or only on its own task's grids?).
- 06:10 KST, after looking: one more run, neo_on_arc_base_s42 (base setting, NO practice), only for the colour test, because the run without practice in the best setting turned out to have colour codes as well.
