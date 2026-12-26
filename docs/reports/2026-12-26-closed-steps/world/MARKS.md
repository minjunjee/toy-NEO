# Marks of the small world, written 2026-12-26 03:15 KST, before any model was trained

World as built at 03:14 KST (world.py, squares.py): 274 trained pairs "which" x "do", 114 pairs never trained (43 of 144 cells which x kind-of-doing are
empty in training, for every colour and direction), 73 private rules; 34,700 training tasks of 5 pairs. An answer is right only if every cell is right.
All numbers in %, on grids no run was trained on.

1. RULES. New tasks (12 a rule), 3 shown pairs, 4th pair asked, read as the arm reads. (a) trained pairs of parts, (b) private rules.
2. MOVED PARTS. Squares {w1,w2} x {d1,d2} on host grids H and donor grids D (squares.py).
   which: host shown (w1,d1) on H. Donor shown (w1,d2) and (w2,d2) on D. Where the donor's two programs differ, the host gets the second one's code. Wanted: (w2,d1).
   do:    host (w1,d1); donor (w2,d1) and (w2,d2) on D. Wanted: (w1,d2). Apart for: other kind of doing (type 0), only the colour (type 1), only the direction (type 2).
   Counted only if the arm answers all four rules when they are shown on H and the two donor rules on D, and neither the host's nor the donor's whole program gives
   the wanted answer on the host's asked grid. Also given: over all squares without the first condition.
   Wrong part (chance): the same places filled from the donor's program of another square's rule. Ceiling: the wanted rule's own program read on D, whole.
3. NEVER MET. (a) the 114 rules read from their own three demonstrations; (b) built from parts: as mark 2 on squares of type 3, wanted = the never-trained corner;
   (c) found by a search over codes that fits the three demonstrations, starting from what was read (same search for all arms).
4. STATE (arms with a state). (a) likeness (intersection over union) of what a step marks or changes with the truly chosen cells; (b) the state after the "which" code
   is drawn new by our own code (true picture + truly chosen cells) and the "do" code goes on from it: right as often as before? (c) two "which" codes that choose
   the same cells on a grid must leave the same state; hidden information = the share of answers that change when their states are exchanged.
Also: SAME THINGS (codes in common at the same place of two tasks with the same "which", other kind of doing, on other grids; two tasks of one rule = 100, no part in
   common = 0), SAME DOING likewise.

LIMITS
- Arm A copies the real failure if (1a) is 70 or more and both "which" and "do, other kind" of mark 2 are 10 or less. If not, the world is changed, not the marks.
- PARTS ARE SHARED (success of an arm): "which" and "do, other kind" each 50 or more and each 40 or more above the wrong part, in every seed (two at least, three for the winner),
  and 1a not more than 5 points under arm A.
- Partly: both 20 or more. Failure: one of them under 20.
- Never-met rules: success if (3a) or (3c) is 50 or more; (3b) 50 or more.
- State is "the chosen things" if (4a) is 90 or more, and carries no hidden information if (4b) loses 5 points or less.
Expectation [guess]: A 0 to 10 on both; B 5 to 20; C under 20 on "which" (a grid alone has no place for the choice, unless it hides it); D 30 to 60 and unsteady between seeds;
reading of never-met rules fails in all arms without a pressure of its own.

## World changed once, 04:15 KST, marks and limits unchanged
Trials on the first world (v1/, 274 trained pairs of 388, every part with about 15 partners) showed: arm A learns too slowly to reach 70 there (39 after 4,000 updates) and already
moved 28 (which) and 14 (do) once its reader was helped. Parts in ARC have few partners, so the first world was too rich. Second world: 101 pairs trained (each "which" with 3 to 9
kinds and colours of doing, 60 of 144 cells which x kind), 149 pairs never trained (their whole cell is empty in training), the same 73 private rules, 174 rules trained, 200 tasks each.

## Final comparison, fixed 05:39 KST, before any of its runs was measured (the recipe of E was found by about 25 trials with seed 1, all listed in WORLD.md)
All arms: two codes a program, 4 loops of the 2 executor layers a code, book of 512 (256 for each place), 9,000 updates of 112 tasks, the same reader with the same help (two demonstrations of a
task are recognised among those of the batch; it needs no label). A, B, C, D as described; arm E = D + states guessed from the asked pair + codes tried place by place and priced + dreams.
A+ = arm A with the same trying, pricing and dreams (whole programs, since it has no state). Seeds 1 and 2 for A, B, C, D, seeds 1, 2, 3 for E (files W_s1, W_s2, W_s3), A+ one or two seeds as time allows.
Marks, limits and squares as above. The last checkpoint counts, no choice among checkpoints. In search (3c) every place may take the codes that trained rules use there.

## Second stage of E, added 06:08 KST, after the first two runs of E were measured
W_s1 and W_s2 ended with parts that move (which 79.6 / 85.8, do 73.9 / 62.8) but with trained rules at 65.0 / 77.6: nine or ten "which" work nearly always, the rest stay in one common
code that does none of them well. Second stage X (8,000 updates more, half the learning rate): new codes again for the tasks that are not explained, then merging again. Same marks and limits.
Order of the queue changed for it; seed 2 of B and C is dropped unless time is left (their second evidence is the smaller copy on the processor).

## Second change of the queue, 06:45 KST, before the runs it names were started
Measured so far: the recipe with a merging phase (W_s1, W_s2; "Em" from here on) moves parts but loses 5 to 18 points on trained rules, only in rules whose "which" got no code of its own; the
second stage X_s1, X_s2 brought trained rules back to 76 / 83 but destroyed the sharing (which 6 / 35, do 2 / 36): it failed. An earlier trial of seed 1, E16 (the same without the merging phase, dreams from
update 4,000, new codes until 80% of the training), had 79.6 / 64.6 / 59.4 (trained / which / do) and would pass every limit of "parts are shared". So the third seed of Em (stopped after 1,250 updates) is given up for
seeds 2 and 3 of E16's recipe (runs Ea_s2, Ea_s3). Seed 1 was picked among about 25 trials; only seeds 2 and 3 are a fair test. Same marks and limits. After it: A+ seed 1 and A seed 2.
