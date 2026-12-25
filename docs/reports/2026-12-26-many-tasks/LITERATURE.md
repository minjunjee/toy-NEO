# What is known: many tasks, and codes that tasks share

Marks: [r] I read it in the paper; [p] taken from the project's own notes, not checked again; [m] I measured or counted it; [g] my guess. Papers by arXiv number. The earlier round, `docs/reports/neo-on-arc/design-2026-12-24/literature.md`, is not repeated here.

## Short answer

Two things are often mixed up. **Reading a rule from its demonstrations instead of recalling it** does come with more different tasks, and 100,000 lies above every published threshold I found. **Codes that stand for parts shared by tasks** do not follow from that. In the closest published system they came from the way the codes are *carried out* (one at a time, each on the result of the one before), with only five training rules. So I expect MANY to answer more never-trained tasks than FEW, and probably not to share more codes.

**Example.** Never-trained BARC task 5008 (AND of two patterns, painted pink) is read as 226, **511**, 367, 17, 37, 178. Task 8843 (AND, painted blue) is 226, **511**, 380, 428, 37, 308. Task 9717 (OR) is 226, **502**, 378, 17, 37, 178 [p]. Code 511 looks like "AND", shared by two tasks. That is what the owner wants, and it is an exception: any two never-trained tasks share 0.1 of 6 codes, tasks with the same concept word 0.2 [p]. Compare the published case (NLI, 2604.18907): trained on shifts by 1 to 5, it uses code 231 for "shift by 1" and 476 for "shift by 2". Shift 4 is 231 476 231, and the never-trained shift 8 is 231 231 231 231 476 476 [r].

## 1. How many different tasks until a model reads instead of recalls?

| Source | Shown | Size | Sure for ARC? |
|---|---|---|---|
| Raventós 2306.15063 | Change at 2^14 to 2^15 (16,000 to 33,000) tasks; about 2,900 for a small model. Needed number grows with the size of a task | linear regression, about 128M sequences | toy, clear |
| Kirsch 2212.04458 | By heart, then "which known task is it", then general. General from about 2^13 = 8,192 tasks. Too many tasks can also stall learning. Goddard 2506.05574: tasks too alike do not count | relabelled MNIST | toy, clear |
| He 2406.02550 | Tasks that share structure: 256 are enough; at 256 the ability fades again with longer training | modular arithmetic | toy, clear |
| Nguyen 2412.00104 | Sharp change near 10^4; near it, seeds fall on either side. Cause: which way is learned faster, not a full memory | one layer | toy, clear |
| Chan 2205.05055 | 100, 1,600, 12,800 classes: reading rises, recall falls. With uneven frequencies both live side by side: frequent ones recalled, rare ones read | images | medium |
| BARC 2411.02272 | 10,000 to 100,000 synthetic tasks: 6.5 to 15.2% answered directly (read off a figure). More tasks also meant more training steps | pretrained language model | medium, mixed up |
| VARC 2511.14761 | 0, 16, 80, 400 ARC training tasks: 26.4, 43.1, 49.6, 54.5% | 18M, from scratch, trains again on each test task | medium |
| NVARC write-up; 2611.06827 | 103,000 synthetic tasks helped a 4B model but "did not work at all" for a tiny recursive model; it left BARC out as not useful. Elsewhere 95,993 synthetic tasks did not beat 1,920 real records | 4B | mixed |
| Own runs [p] | Model without NEO: 113, 227, 454, 907 tasks give 1.2, 3.2, 10.3, 22.3%. 2,721 more BARC tasks: +8.25 in the base setting, 0 in the best | 20M | best evidence |

No one has published a threshold for ARC. All [r] unless marked.

**Repeating the same tasks.** Below the threshold it pushes towards recall; above it, more questions per task make the model *more* general (Raventós). Reading can fade with long training (Singh 2311.08360; He at 256). Repeating a small part of the data can also hurt the rest: 0.1% of it repeated 100 times made an 800M model as weak as a 400M one (Hernandez 2205.10487). FEW may meet this. In both runs the 1,300 ordinary tasks still come back 330 times, so they may keep names of their own while the BARC tasks are read (as in Chan).

**Can the model store the tasks?** I counted 11,561 BARC programs as text: a new one costs about 360 to 400 bits after strong compression [m; an upper bound]. 100,000 rules are then about 36 Mbit; 1,000 are below 0.5. A model stores about 1 bit per parameter at 100 meetings and 2 at 1,000 (Allen-Zhu 2404.05405), at most 3.6 (Morris 2505.24832), so NEO holds 20 to 72 Mbit. MANY meets each task 9 to 13 times and can hardly store them. FEW meets each 1,320 times and easily can. But the *codes* never become scarce: a name for 150,000 tasks needs 17 bits, and six codes of 512 hold 54.

## 2. When do discrete codes come to stand for shared parts, untold?

| What was varied | Result | Sure? |
|---|---|---|
| **Closed steps** (NLI, ICLR 2026) | New combinations 97%, but only with a search over the codes at test time; its reader alone gets 0 to 17%. Without step-by-step execution 2%, without a "skip" code 24%, without the penalty on how many different codes a batch uses 66%. Codes given to an ordinary decoder all at once, as in NEO: 0 to 20% even with search | one paper, short sequences, no ARC, no replication known |
| **Which combinations are met** (Schug 2312.15001) | Every part must occur, and parts must be linked through shared partners. One part per task fails. A model with more modules than tasks "could use one module per task" | theory and small tests |
| **Separate reading from doing** (Kobayashi 2407.12275; Mittal 2405.19162) | The right parts can be read off the model's inside while it still fails on new combinations. A bottleneck helps only with linked parts, or not at all | small |
| **More variety** (Chaabouni 2004.09124) | Generalisation rises with variety (correlation 0.86) but is *not* tied to codes made of parts; needing to generalise is not enough pressure | many seeds, toy; larger study agrees |
| **Smaller vocabulary** | No clean effect (Resnick 1910.11424). Own codebooks of 128, 512, 2,048: none [p] | fair |
| **Restarting learners** (Ren 2002.01365; Vani 2105.01119; Ren 2310.18777) | Codes much more regular: 0.93 against 0.27 on 64 objects. With pictures it worked only together with near-discrete codes | repeated, small |
| **Two examples that share one part** (Locatello 2002.02886; Mu 2106.02668; 2601.10169) | Works without labels, if the code must serve *different* examples with a part in common | proof and tests, images |
| **Codes for short moves** (CoBoVLA 2611.22395, LAPO, LISA, QueST) | Reuse is reported: half of the codes used by 7 or more of 10 robot tasks. Each code sees only a short window, so it cannot name the task | medium |
| **Free to share** (adapter bank 2609.17042) | 5 codes, 5 movements: the model gave each movement its own code | small, same failure as NEO |

No one has swept the number of tasks and measured sharing of codes. The planned experiment would be new.

## 3. Which measures does a private name per task fool?

I tested this on made-up codes [m, rule fixed before]: 2,700 tasks, each two of 40 parts plus a colour, two demonstrations, 6 places, 30% noise. (`scripts/fooled.py`)

| Measure | Random | Private names | Codes for parts | Fooled? |
|---|---|---|---|---|
| Two demonstrations agree | 0.00 | 0.49 | 0.50 | **yes** |
| Topographic similarity, pairs of one task included | -0.01 | 0.31 | 0.49 | **yes** |
| Parts read off the codes, on *known* tasks | 0.05 | 0.50 | 0.88 | **yes** |
| "One code, one part" (homogeneity), 300 tasks | 0.80 | 0.85 | 0.95 | high for all: useless without a random baseline |
| Topographic similarity, different tasks only | 0.01 | 0.01 | 0.28 | no |
| Adjusted mutual information, one demonstration a task | 0.00 | 0.00 | 0.55 | no |
| **Parts read off the codes, on *new* tasks** | 0.06 | 0.04 | 0.89 | no, and clearest |
| The project's share | 0.00 | 0.00 | 0.16 | no |

- **The share has a low ceiling.** Perfect codes for parts give only 16% here, or 32% if a part has the same codes wherever it stands. One of two parts coded and the rest private gives 7 to 8%. So the project's pass mark of 6% asks for a lot, and today's 2.0 to 4.7% must not be read as "4 of 100". The ceiling depends on my made-up tasks; the real one is unknown.
- "Can be read off" is not "is used" (Kobayashi). Only a change shows use: put the code of AND in place of the code of OR and see whether the answer follows.
- With 300 tasks instead of 2,700, topographic similarity was not fooled (0.04 against 0.31): it depends on how many pairs from one task are in the sample. Leave them all out.

## 4. ARC: the same learned code for the same step in different tasks?

I found none. NLI has no ARC result. LPN (2411.08706) uses a continuous vector and calls combining two known operations "not robust". VARC has one vector per task; like tasks lie close. ARCANA (2607.09059) uses 47 hand-made operations. Codes 511, 502 and 37 above are the only case I know, found by looking, in ten tasks.

## What this says about the planned experiment

1. **Enough tasks? For reading, probably yes.** 100,000 is 3 to 400 times the published thresholds, and FEW lies below most of them. But BARC grew from 100 to 160 seed tasks, so its real variety is smaller, and there are only 1.3M new questions in all; the comparable trainings whose size I could work out used 10M to 128M.
2. **Enough for shared codes? Probably not alone: I guess 25%.** Variety and codes for parts came apart in Chaabouni and Kobayashi, and in the project's own runs (never-trained tasks right 6 to 17%, share always 2.0 to 4.7%).
3. **Likeliest failure:** MANY beats FEW on never-trained tasks while the share stays under 5%: the six codes, read together, become a finer description of the *whole* rule. Next likeliest: no difference, from noisy tasks and few questions. Near a threshold seeds can split, so one seed per arm cannot settle it.

## At most three cheap additions

1. **A small penalty on the number of different codes a batch uses, with the moving of unused codes switched off.** The project always moves unused codes to busy places, which works against popular codes [p]. Evidence: NLI rises from 66 to 97%, but only where parts must be found inside longer rules. The share is safe to judge it by: private names from only 20 codes raise the overlap of any two tasks to 1.40 but leave the share at -0.01 [m].
2. **Linked partners:** some of the *new* questions are a BARC task followed by one practised operation (turn, exchange), so that a practised code meets thousands of partners. Added, never replacing. Evidence: Schug, Chaabouni (range of partners), Uselis 2507.07102. Warning: practice alone has not moved the share [p].
3. **Restart the reader once or twice early,** keeping codebook and executor. Evidence: Ren, Vani; small scale only. Never tried here [p].

Not cheap, but with the strongest evidence: closed steps, where each code works on the grid the last one left. If MANY fails as in line 3, that is the next thing to try, not more tasks. At no training cost: add "parts read off the codes on new tasks" to the readings.

## Not checked

About 65 papers, most read in parts (abstract, main results, tables). Values for BARC and Ren are read off figures. Several 2026 papers are preprints without review. The test in section 3 uses codes I made up, not NEO's; "private" there means unrelated to the rule, while a real reader may give like tasks like names. Bits per rule come from the older cut-off file. I did not look at the sampler or launcher.
