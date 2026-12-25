# Attack on DESIGN.md: does it give codes a meaning?

24 December 2026, 20:00 KST. Lens: meaning only (not cost, not code, not score).
[M] measured here, [C] counted here on the CPU, [R] read (file named), [G] guess.
All [M] numbers: one run, one seed (`neo_on_arc_base_spliced_off_s42`), codes read in order. The all-six form was not tested.
Scripts and outputs: `/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/chain/attack_meaning_checks/`. Hand-written RE-ARC material was used to count and to judge only. Nothing was trained, and nothing in the repository or the runs was changed.

## Verdict: build it after changes

The run is worth its 4 hours. It answers one real question: can an operation practised alone, and a new combination of practised parts, be carried onto grids of other tasks?

As written it cannot answer the user's question, whether codes come out as operations that tasks share. Three reasons:
1. "Shared" is defined as "we practised it". ARC never has to agree.
2. Most criteria on chains and changed operations follow from running a network twice. A run that the project itself recorded as a failure for shared codes passes them.
3. The price that should choose the lists does not work on today's model. It accepts about a hundred splits, and one of them starts like a list we know.

## Faults, most serious first

### 1. The price calls an operation shared because we practised it
The design charges about 13 bits for "an operation that occurs in practice on three or more tasks". The bank only admits operations that work on grids of at least 4 tasks (`bank.py`, `enough`). So all 5,902 are "shared" by construction.

How many ARC tasks really use them, counting every right list we know [C, names.txt]:

| practised operations used by | 0 tasks | 1 task | 2 tasks | 3 or more |
|---|---|---|---|---|
| lists also right on new grids | 5,599 (95%) | 236 | 47 | 20 |
| lists right on the task's own pairs | 5,018 (85%) | 644 | 135 | 105 |

55 of the 97 tasks that practised operations can write need a step no other task can use. The price still calls that step shared.

**Change:** count users among ARC tasks, not among practice sequences. An operation is shared when it stands in accepted lists of two tasks with different rules. The first task that uses it pays the full price.

### 2. A whole rule can hide in one operation, and criterion 3 rewards it
70 of those 97 tasks are ONE practised operation. For 36 of the 70, no other task can use that operation. [C]
So "lists made only of practised operations, any length: 30 tasks or more" can be passed with whole rules that we built and practised for the model. It needs no composition and no sharing.

**Change:** report length 1 apart, without a pass mark. Put the mark on lists of two or more, and on operations with two ARC users.

### 3. The price does not choose true splits
I tried the design's rule on today's run [M, read_price.txt]: 389 training tasks; an exchange or turn 2, 4, 5 as first operation; the rest read by the ordinary reader; 54 bits for the private rest and 12.6 for the first step; 4 unseen judging pairs, 12 for measuring.

| price of the first step | tasks split | known list starts that way | right on 6 of 12 | right on new grids, split / straight |
|---|---|---|---|---|
| 0 | 195 | 1 | 13 | 10.8 / 14.9% |
| 7.4 (an exchange, see fault 9) | 129 | 1 | 4 | 5.9 / 7.4% |
| **12.6 (the design)** | **104** | **1** | **2** | **4.6 / 6.2%** |
| 54 | 39 | 0 | 0 | 3.6 / 4.5% |

- Why: where the straight program does not know the rule, the four judging pairs cost it a median of 133 bits. A wrong split that is a little less wrong wins 13 bits easily. 102 of the 104 are tasks the straight program does not know.
- With only five random proposals a task, as many as the design's reader may make, 48 tasks are still split.
- So the sentence "the price makes a private operation dear and a shared one cheap" holds on paper only.

Limits: our known lists are incomplete, so a few of the 104 may be true splits we missed. But in all our lists only 19 tasks start with a turn or an exchange, counting every alternative. The trained reader does not exist yet and may propose better.

**Change, tried here:** accept a list only if it is exactly right on at least 3 of the 4 judging pairs AND on more of them than the straight program. This leaves 8 splits instead of 104. Still only one starts like a known list, so also use more judging pairs and report the number of false splits.

### 4. Composition is true by construction
Running a function twice composes. The chain rate is the product of the single rates [C, chains.txt]:

| six operations | measured | product of the first-step rates |
|---|---|---|
| exchanges | 100 | 100 |
| exchanges and turns 2, 4, 5 | 92.5 | 91.6 |
| all 52 | 27.8 | 23.2 |

- `neo_on_arc_base_spliced_s42` FAILED the project's test for shared codes (11.4 and 1.2%), yet its six-exchange chain is right in 99.2%. It would pass "95% or more".
- "Two bank operations: at least the product less 5 points" cannot fail when the single rate is under 22%: the product less 5 is then below zero.
- "Changing one operation, made two-step programs" is the single-operation test again. The design says itself that later steps cannot touch earlier ones.
- "Last operation changed: 40%, today 3 of 36" compares two different things. Today's 3 of 36 swaps a code inside a one-piece program. The new number swaps a whole operation behind a written grid.

**Change:** call chains and changed operations checks of the machine, not evidence. Evidence can come only from single operations in new tasks, kept-back combinations, and lists of ordinary tasks.

### 5. No criterion looks at a code
Section 11 never asks whether two tasks write the same codes for the same operation. The project's own rule is stricter: if codes work when read fresh from the demonstration but one fixed program does not, it is "not a shared primitive" (design report, section 11) [R]. The design does not say which way bank operations are tested.

It matters already. Pairs that show the same practised operation write exactly its six commonest codes in only 49% (exchanges) and 33% (turns 2, 4, 5) [M, same_codes.txt]. So the price has no defined way to see that a program "is" a practised one. Half of the time the same exchange would cost 54 bits.

And "one operation = six codes" is not what an ordinary reading gives. In only 10% of the tasks do all pairs write the same six codes; the median task has 3 different programs [C, more.txt]. The executor reads all of them, but the price charges 54 bits once.

**Change:**
- Test every operation with ONE fixed program, read on the other half of the tasks.
- Decide "same operation" by running both programs on foreign grids.
- Report how many operations have a program of their own.
- Make a private operation one program for the task, or charge for every program that is handed over.

### 6. The reader of the first operation is told which operation it is
The design says "the label is not a name" and lists "which sequences share an operation" under NOT told. But the target for the pair b(a(x)) is what the network writes for operation a on OTHER grids. That tells the reader: this pair and those pairs share operation a, and here is the cut. A label with another spelling is still a label.
- `vocabulary/NOTES.md`, section 4, says exactly this must not be used ("no loss, batch or negative built on it") [R].
- The project's rule calls a setting that leans on labels a diagnosis. Even choosing single-step pairs by hidden length was written down as one (`docs/research-overview.md`, lines 43 and 148) [R].

**Change:** let the executor choose the target. Propose programs, run them, and teach the reader the one that explains the pair. `executor/NOTES.md` did this without names for the four turns (42.2% against 50.0% when told) [R]. If the told reader is used for gate B, call it a diagnosis with an upper bound, not the programmer.

### 7. Ordinary tasks still have every reason to stay names
- The plain visits (77% of the sequences) are unchanged. They are the game that produced names.
- The design also removes the only sequences in which a task's rule and an operation had to work together (17.4%). Practice and ARC now sit side by side and never need each other. The project's literature notes call this the disconnected case, and an older run of that kind gave no gain on new tasks (2.4 to 3.1%) [R].
- Today only 3 of 400 training tasks write a practised operation's exact six codes in all their pairs. In those three the operation is the whole rule. [M]

The design admits this gap but starts the run anyway.

**Change, cheapest first:**
- Measure it in this run: how many ordinary tasks have a pair that a practised fixed program explains, and does the plain reading use that program?
- Then one stage with "reuse before new": if a known program explains an ordinary pair when it is run, teach the reader that program. By the notes in `pressure/tried`, this was never done in joint training on ARC [R].

### 8. The bank is a hand-made language, and that decides what may be claimed

What published models are told:

| work | told | not told |
|---|---|---|
| LAPO, Genie, LAPA (latent actions) | pairs of observations | the actions. LAPA uses labels only in a last small step, and says so [search results and survey text read] |
| NLI, the closest model | Comp-I: only single operations, from a hand-made library of over 20 | names, cuts; programs are found by search (a variant for DeepCoder is given true programs, and says so) [R] |
| Learning to Theorize (NEO in the small world) | pairs, length hidden | operation, length [R] |
| Ouellette 2025, DreamCoder on ARC | 34 or more hand-made operations; Ouellette also supervises steps | they claim search and libraries, not discovery [R] |
| **this design** | 5,902 operations, that each is single, the cut and first step of made pairs, 4 more unseen pairs a task | the names |

Practising single operations is therefore not disqualifying in itself; NLI does it. What NLI does not do is choose the library from its test tasks and then teach the programmer the answer.

What a reviewer would say [G; I searched and found no public reviews of these papers that make the point]:
1. "You distilled a hand-made solver." The symbolic search with the same bank writes 97 to 99 tasks also on new grids. The network's pass mark is 30.
2. "The language was chosen on the tasks you test on." One practised operation gives all demonstrations of 94 training tasks but only 29 evaluation tasks [C, whole_rules.txt].
3. "Any score gain is the bank." Those 29 evaluation tasks are 7%, twice the 3.5 points that count as a gain here.
4. "Where is the model without a codebook?" There is no such control. The project had fixed in advance that if it passes as well, the codebook gets no credit [R]. Behind a written grid I expect it to pass [G].

**Change:**
- Claim only: "an unnamed operation practised alone becomes a program that works in tasks that never met it". Do not write "NEO found the operations of ARC".
- Hold out of the bank a random part of the kinds that two or more ARC tasks use. Then ask whether the program read from task A does that operation on task B's grids. Today's stored programs do this in 6.1% [R]. This is the one test in reach that would support "learned without being told".
- Add a control without a codebook on the same data.
- Give the 29 evaluation tasks apart whenever a score is reported.

### 9. Smaller faults
- **The 13 bits are wrong by the design's own formula.** Half of the draws come from the 52, turn or exchange evenly. That gives 4.7 bits for a turn, 7.4 for an exchange and 16.6 for a line [C]. Exchanges and turns are the operations that fit anything. "About 4,000 sequences for each of the 52" is also off: about 15,000 a turn and 2,300 an exchange [C].
- **"Private rule, then a known operation" cannot be written.** The reader is trained so that the first operation is always a practised one. Of the 42 tasks that need two or more, 8 have no list with a practised first step (32 of 115 on own pairs) [C]. "Fill, then exchange 1 and 4" (a5313dff) is of this shape. Peel from the end as well, for operations that can be undone.
- **22% of the kept-back operations** (217 of 1,008) differ from a practised kind only in how cells are joined into things (4 or 8 neighbours, many colours) [C]. Report them apart.

## Do the criteria catch each way of cheating?

| cheat | caught? |
|---|---|
| Whole rule in one practised operation | **No.** Criterion 3, first row, rewards it |
| Known operation in front of a private rule that does all the work | **Partly.** Only 2 of today's 104 splits are right on 6 of 12, so few would be counted. But both pass although the step in front adds nothing: d9fac9be has 10 of 12 with and without an exchange of 3 and 8, ce602527 has 6 of 12 with and without one of 4 and 7 [M, two.txt] |
| Wrong split that fits the judging pairs a little better | **Late.** The price lets it in; the comparison with the straight program shows it afterwards |
| Code carries the task's name | **No.** No criterion looks at codes |
| Chain counted as evidence | **No.** It is true by construction |
| Message drawn into the grid in between | **Yes in this run:** training uses true grids only and no loss crosses a step. **Not** in the planned second step, where written grids are trained on |
| Kept-back question answered by a practised operation | **Yes.** `bank.py` rejects such draws; I read the code, and every part of the 1,008 is practised |
| Score gain that comes from our rules in the bank | **No** |

## The user's points

| point | design says | I find |
|---|---|---|
| The executor must not force six codes | yes / no inside one | **Half met.** The number of operations is free. One operation still needs all six places: a turn with one filled place is right in at most 2.1%, although one code repeated six times gives 95.7% [R]. `executor/NOTES.md` proposed drawing the number of iterations at random (4 to 8). The design drops this without a word |
| One operation may be several codes | yes | Met, but which six codes are "the same operation" is undefined (fault 5) |
| Practise single operations a lot | yes | Met |
| State is a grid | yes | Met |
| Codes shared between tasks, unnamed | partly | **Not shown.** Shared by our practice, not by ARC (1, 2); the programmer is told (6) |
| Attribute beside act | measured | Only as behaviour. Passing shows that new combinations work, not that a code stands for "left" |
| One unseen step must not make the whole task unseen | yes where a list is found | **Untested.** No criterion has a list with exactly one unseen step. Lists are not used on evaluation tasks at all |
| The right pressure first | partly | **No.** None on ordinary tasks, and one link removed (7) |
| Higher score | not claimed | Honest |

**Test to add for the unseen step:** made pairs "practised operation, then a KEPT-BACK one", three demonstrations. Is the known step found, and is only the new one read afresh? Compare with reading the whole pair straight.

## What survived the attack
- The state between steps is clean. Nothing can be passed on in the first run except through true grids.
- The kept-back combinations are a real test and the best part of the design.
- Dropping separate slots for act and attribute is supported for directions (14.0% even when told).
- The design states its own limits (8 to 10 tasks fully shared, no score claim) correctly.

## Order of changes
1. Before the run, no GPU: rewrite section 11 (faults 1, 2, 4, 5), keep part of the shared kinds out of the bank (8), add the unseen-step test.
2. Before the run, one line of training: draw the number of iterations at random, or say why not.
3. Before judging lists: replace the price rule (3) and choose the reader's targets by running (6).
4. After the run: the control without a codebook, then "reuse before new" on ordinary tasks (7).
