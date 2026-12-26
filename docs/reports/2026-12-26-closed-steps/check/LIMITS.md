# What counts, written 2026-12-26 07:24 KST before any run or recount of mine (I had read WORLD.md, MARKS.md, TRIALS.txt and the code)

1. RECOUNT (own network code reading the stored weights, own rules, own fresh squares). A number of WORLD.md is confirmed if mine is within 6 points (which / do, my n >= 150) or 3 points (trained rules).
   Also counted: STRICT = right on all of 4 asked grids of the same square (theirs asks one grid, so a word that happens to choose the same things there counts as right);
   ONE PLACE = the exchange done at place 1 only and at place 2 only, best of the two kept (their exchange replaces every place where the two donor programs differ; where both differ the host simply
   becomes the donor's program, which is excluded, so 0 is then forced by the definition and not observed);
   LEAN never-met = never-met rules without those that a trained rule also explains (all shown pairs and the asked answer).
2. NEW SEEDS in the same world, recipe E as in arms.sh, seeds 4 and 5, no choice, last checkpoint. Limits as in MARKS.md: which and do each >= 50 and >= 40 above the wrong part, trained rules not more than 5 under A.
   Fair seeds are then 2, 3, 4, 5. "Reliable": 4 of 4 pass. "Usual": 3 of 4. "Sometimes": 2 of 4. "Lucky": only seed 3.
3. CHANGED WORLD (other choices and deeds, 12x12 canvas, more private rules), the same settings untouched, seeds 11 (and 12 if time): same limits. Stays / partly (both >= 20) / fails.
4. MISSING ARM. The three additions were never separated at the settings of E: "states not guessed" (D+ = closed steps with trying whole programs, price, dreams) was written into arms.sh but never run, and A+ was run with the
   settings of the merging variant, not of E. Run: E's settings without the guess (D+), seed 3 (the seed where E works). If which and do are both under 20: the guess is needed (one seed). If both >= 50: it is not, and the story of
   WORLD.md is wrong. Then A+ with E's settings, seed 3, likewise for the state.
5. What may be claimed is decided by 2 and 3 together: "can make parts shared" needs a pass in at least one fair seed of mine; "makes parts shared" needs 3 of 4; anything about ARC needs the changed world to stay.

## Added 07:51 KST, before the final marks of my seeds 4 and 5 (I had seen their marks on the way up to update 6,000: s4 which 25 / do 47, s5 4 / 6)
6. A SIGN WITHOUT LABELS. In their finished runs of recipe E / Em the commonest code at place 1 holds 28 to 43% of all known tasks where parts are shared (E16, Ea_s3, W_s1, W_s2) and 54 to 98% where they are not (Ea_s2, X_s1, X_s2, E9;
   E10, half shared, 54). Prediction for runs of recipe E in the first world: at most 48% = shared (which and do >= 50), at least 54% = not. If it holds for s4 and s5 it may be recommended for picking a run without knowing the rules.
7. The exchange at ONE place (place 1 for "which", place 2 for "do"; best place for arm A) is given beside the marks of MARKS.md, because in arm A 87 to 100% of the counted cases are 0 by the definition of the exchange, not by observation.
8. WORLD.md advises to stop a run whose exchange test reads 0 after a third of the training. Both my seeds read 0 / 0 at update 3,000. If one of them ends up shared, the advice is wrong.

## Changed 08:00 KST, after my seeds 4 and 5 of E were measured, before any other run of mine was
E failed in both of my seeds (s4 trained 67 / which 41 / do 52; s5 72 / 11 / 13). A missing arm at E's settings would prove little when E itself fails 3 times in 4. The merging variant Em moved its parts in 2 of 2 seeds, so:
- point 4 is run at Em's settings: D+ exactly as written in their arms.sh (Em without "--guess 1 --kl1 0.2"), seed 2. Same reading: both under 20 = the guess is needed (one seed), both >= 50 = not. The D+ started at E's settings was stopped after 90 s, unread.
- point 3 is run with one seed of E (11) and one of Em (12) in place of two of E. Same limits.
- A+ (their run) differs from Em by the state and the guess only, so it is to be compared with Em s1, not with E as in WORLD.md.

## Changed 08:12 KST, before the runs it names were started
Measured since: (a) the word "every thing" is no choice; squares that contain it are the easy ones. Without them E falls to 39 / 40 in s1 and to 10 / 10 in s4 (77 / 67 in s3); Em stays (79 / 72 and 90 / 65). From here on the marks are also given
without these squares ("real choices"), same limits. (b) E passes in 1 of 4 fair seeds, so one more seed of E in the changed world would say little. The remaining card time goes to Em seed 3 in the same world (their third seed was stopped
unmeasured) and Em seed 12 in the changed world. E itself is NOT tried in the changed world: a departure from the task, by choice.
Reading: Em "shares reliably" if which and do >= 50 (and >= 40 over the wrong part) in all of its seeds, s1, s2, s3; it stays under change if s12 does so too.
