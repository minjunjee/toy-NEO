# Marks, fixed before any trained model was asked for a held out pair

(Fourth version, 24 December, after two reviews. When it was fixed, no trained model of any seed had been asked for a held out pair; the runs of
arms A and C had been started, and only their known rules had been looked at. The third version is in `code_as_reviewed/MARKS.md`. What changed: colours and directions
are judged apart, the pass is harder (70 instead of 50, and three quarters of the pairs), a claim is now compared with what the old model can do in other views and with
a whole code that is told the same, and the order of the tests is written down.)

Numbers are % of new inputs whose whole output grid is right, weights frozen. "Pair" = an act with a value it never met in training (paint + 7). A seed's number is
the mean over its held out pairs, every pair with the same weight. Only pairs count whose value training knew from elsewhere.

Two kinds of pair are judged apart: **directions** (8 a seed in split "acts", 7 in "selections") and **colours** (4). Directions come first: a code can point at a colour to
write, so colours test this wire as much as the code. **Turn** shares its values with the other acts by our naming only: shown, not judged.

Questions asked of every arm
- FIND: 3 example pairs. All known codes are tried, the ones that explain the 3 pairs best answer. Nothing is fitted. (A_told may also try the sums it was trained on.)
- PUT TOGETHER: the analyst takes the act code and the attribute code by name (the entry most known rules with that act and another value, or with that value and another act, use).
- IN VIEWS: FIND, and where no known code has the 3 pairs right, known codes on the grid turned, flipped or with two colours swapped.

## The verdict for one arm and one kind, tested in this order

1. **Void seed:** the arm answers fewer than 90% of fresh pairs of its known rules. The seed does not count. A void run is no base for a comparison either.
2. **Pressure failed in a seed** (arms C, D, E and their variants): on KNOWN pairs of this kind, the act code and the attribute code, both taken from other rules, draw
   the changed objects right in under 80%. The seed does not count. For B and E_alone this number is a result, not a fault.
   Fewer than two seeds that count: **no verdict**.
3. **Pass**, in all three seeds:
   - FIND at least 70%, and at least three quarters of the pairs at 50% or more,
   - PUT TOGETHER at least 50%,
   - in at least 80% of the draws that FIND got right, the attribute entry is the value's own.
   A pass is a plain **PASS** only if none of the notes below applies. Otherwise it is called **WORKS, BUT**, with the notes.
4. **Refuted:** PUT TOGETHER under 20% in two or more seeds that count.
5. **Partial, found but not by the code:** FIND passes, one of the other two lines of 3 does not.
6. **Partial, executor yes, finding no:** PUT TOGETHER at least 70% with three quarters of the pairs at 50% or more.
7. **Partial, some of it:** FIND at least 20% in every seed that counts and 20 points above A's FIND in their mean.
8. Anything else, also a pass in only two seeds that count: **not shown**.

## Notes that turn a PASS into "WORKS, BUT" (mean over the seeds, FIND of the arm against)

- **Views do it better:** A IN VIEWS is more than 5 points above.
- **In reach without a code of its own:** A with a new vector fitted to the 3 pairs, or A's arithmetic on whole codes by name, is less than 20 points below.
- **Not the separate code** (C): A_told is less than 20 points below.
- **Not the pressure:** B (for C, D), B_plain (for C_plain) or E_alone (for E) is less than 20 points below.
- **Only the wire** (C, colours): C_plain, which cannot point at a colour, does not reach the FIND line of 3 in its seeds that count.
- **Shared codes are not enough, shared keys are needed** (E): E0 does not reach the FIND line of 3 in its seeds that count.
A comparison that is missing is named in the verdict.

## The two claims

- **Claim 1, a value known from another act:** arm C, split "acts". C is TOLD which known rules share a value or an act. A pass means: if the split is known, the parts combine.
  B and D are judged by the same marks: B without any pressure, D without being told.
- **Claim 2, a value known from a selection only:** arm E, split "selections". E is TOLD too.
- C_plain, C_valueonly, B_plain and E0 get the same marks in their own right. The thin table (left and down known from one act each) has no mark and is only shown.

No result here predicts ARC accuracy: ARC has no list of which tasks share a value, ARC training in all views leaves hardly any value unpractised, and a rule here has one selection
and one act, so "which colour goes where", NEO's main mistake, cannot be asked.
