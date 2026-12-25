# Pressures already put on NEO, and pressures never tried (24 December)

Nothing was run for this. All project numbers were measured earlier and are read here from the records. [guess] marks my own inference. Papers: [abstract], [numbers] = also the results in the text, read through a page summariser, [notes] = taken from ../../primitive/literature/NOTES.md, not read again by me.

Files, all under /home/minjun_dev/toy-NEO/docs: RL = research-log.md, AB = ablations.md, IN = insights-by-experiment.md, DEC = decisions.md, FS = reports/2026-11-22-fast-search.md, KA = reports/2026-11-22-kind-and-amount.md, AL = reports/2026-12-15-autoresearch-log.md, FP = reports/2026-12-22-fewer-pairs-design.md, LR = reports/2026-12-23-longer-rules-design.md, DES = reports/2026-12-23-neo-on-arc-design.md. TH = ../../primitive/theorizing/DESIGN.md. The number after it is the line.

## 1. Short answer

1. Everything that gave new combinations made one code work in a second place that its writer had not seen: a second pair, a grid with no history, a theory for a whole episode, another task's program. All of it was in worlds where the parts really recur.
2. Pressures on the size of things (codebook, executor, weights, length of one program) did not do it. The best case is 12 instead of 16 codes in the small world, +13 points. On ARC naming stayed the cheapest answer; in the small worlds spare codes split by input.
3. Several codebook pressures push the WRONG way for sharing. The usage price, the bonus for dead codes and the moving of unused codes all reward using many codes evenly. A code shared by many tasks is a popular code, and the usage price makes it dearer. [guess for ARC; the direction is in the definitions, RL 264, RL 624]
4. In joint training on ARC nothing has ever priced new storage, and only two pressures were aimed at names: output rules (too weak, still nameable) and lending (running, not judged).
5. At least five results that look like failures of an idea are failures of the test: MDL 0.8, single steps in the first step model, the 22 transformations, the codebook sizes of NEO on ARC, and weight decay.

## 2. The table

"Makes costly": TR = storing transitions, TA = storing tasks (names), NEW = new storage.
"Verdict": IDEA = it cannot give shared parts by itself. TEST = the test could not show it. WORKED = did what it was meant to do.

| Pressure | Makes costly | Where | Result | Verdict |
|---|---|---|---|---|
| **Fewer codes** | NEW, a little TR | Small world, many steps | 12 codes 44.6%, 16 codes 31.9% on new inputs, 3 seeds each (FS 177-180). One step: 16 codes 83.2, 10 codes 77.2 (FS 102-103) | Helps while codes are about as many as primitives. Spare codes split a primitive by input (IN 3709) |
| | TA, by the count only | Older ARC, 16 cells | 32 codes in three places: collapse, 4.7%. Four small books of 16 / 64 / 512 codes: 27.3 / 33.8 / 36.6% on new inputs of known tasks, free vector 48.6 (RL 640, 653). Tasks a code, median: 59.5 / 23.5 / 4. New tasks with 16 / 64: 2.9 / 2.9% against 5.7 for the free vector. Search over known codes: 2.9%, almost no new program (RL 654, 657) | IDEA. It forces shared digits of a name, not shared work |
| | meant for TA | NEO on ARC | 128 / 512 / 2,048 codes: 51.88 / 51.62 / 52.88% (RL 982, 985). Meaning not above k-means (RL 987) | TEST. Six codes out of 128 hold 42 bits, 1,307 names need 10.4. Names were never made costly |
| | TA | NEO on ARC, one code a pair | 49.50 against 51.62%, difference -2.1 [-5.6, +1.3] (RL 1006) | Shows that the six codes are little more than one name |
| **Commitment** | Vectors far from a code | Small world | 0.25 to 1.0: stops at three codes (project-overview.md 276). Gradient off and 4 dimensions: reproduction 81, transfer 13%, two codes became one address (FS section 4) | IDEA. It does not touch what a code means. On ARC always 0.25, never varied |
| **Usage balancing** (move unused codes) | Leaving codes unused | Small world | Chained programs: 71.5 with, 83.2% without (FS 102-104; batch and length may differ too). Flips split into 5 to 7 codes (project-overview.md 276). With long small-batch training 99.7% reproduction and 92% on new inputs (IN 289) | IDEA. Finds codes faster, pushes towards splitting |
| | same | Older ARC, NEO on ARC | Always on, never switched off for a comparison (RL 624, DES section 2) | Not tested |
| **Bonus for dead codes x10** | same | Small world, hard EM | 37, 96, 35% (AB 15) | IDEA. Only changes which seed is lucky |
| **Usage price** (popular codes cost more) | Two primitives in one code | Small world | The four hard flips: mean 78 with, 64 without (AB 23). 52 primitives: 99, 99, 98 against 98, 39, 38 (AB 26). Control world, price held longer: 83.1 to 90.9% on new pairs (AL 2014-2023) | WORKED for un-mixing |
| | same | Small world, one pair a task | 29, 28, 13% (AB 24) | IDEA. Cannot stop codes that split by input |
| | same | Older ARC | On in all codebook runs (RL 624); codes were names, median 1 task a code (RL 645) | IDEA for this goal. It taxes sharing [guess] |
| **Two pairs share one code** | TR | Small world | Lab method 17 to 34%. Hard EM 21 to 64%, five seeds (AB 13, 14) | WORKED. The first clear gain |
| **Hard EM** (code chosen by running it) | Codes that name but do not act | Small world | see above; one pair only 21% (AB 13) | WORKED only together with two pairs |
| | same | ARC steps of written solutions | Purity 0.52 to 0.67, one step right 37 to 56% (IN 3808). New tasks 0 to 3 of 210 (IN 3811). Per-task training 14.5 to 17.1 against 32.9% (RL 857) | Codes got better. The world lacked known parts: a grid-only state covers 9.8% of tasks (RL 878) |
| | same | Compositional-ARC, 4 splits | 98.72% (RL 899) | WORKED |
| **Single operations as examples** | Codes that are half an operation | Small world | 40.0 to 83.2%; mean of six seeds 63.8 (FS 100-127). Without reading the hidden length 18.7 and 34.8% (FS 143-144) | WORKED, but somebody must say which examples are single |
| | same | COGITAO, grid-only state | New ordered pairs 81.5% with singles, 0.0% without, five experiments each (RL 911). Original input visible to later steps: 16.6% (RL 908) | WORKED. Needs singles AND a closed state |
| | same | Compositional-ARC, trained on singles only | 96.67%; a plain meta-learned network on the same data 0.68%, three seeds (RL 934, 935) | WORKED |
| | meant for TA | Older ARC, 22 transformations and 117 pairs as half of the batch | Shared codes 49%, but known tasks 36.6 to 17.8%, new tasks 2.4 to 3.1%, no gain (RL 652, 660) | TEST. Half the ARC training was lost, and no ARC task ever had to USE a transformation |
| | same | Older ARC, step pairs of written solutions as half | New RE-ARC 3.8, ARC 1.2%, no gain (RL 765) | TEST. 82% of the single steps were explained by four-step programs (RL 770) |
| **Theory for a whole episode** (at most three codes for all pairs) | TR and per-pair names | Compositional-ARC, no labels | 72.2% (6,000 steps), 59.0% (24,000) against 0.4 to 0.7% when each pair is explained alone (RL 903, 907, 912) | WORKED in part. Unstable. Rest: small objects fit several codes and split them (AL 551-568) |
| **Lending** (a code must work in another task's program) | TA | Small world, two seeds | The one code of an operation does it in 69 and 77% of other programs, 55 and 63% of those never trained, against 2 and 1% without lending (TH 137-138) | WORKED in a world with 12 operations |
| | same | NEO on ARC, epoch 150 of 330 | Never met 0.5 and 0.3%, MET 2.0 and 0.4% (RL 1018). Operation alone: turns 22.8, exchanges 79.3% | OPEN. Not to be judged before epoch 250 (DES section 11) |
| **Output rules** (25% get a turn or an exchange) | TA, weakly | NEO on ARC | 48.50%, -2.0 [-5.6, +1.6] (RL 999). One turn = 50 codes, 84% of codes change (RL 1000). Fixed code in another program: 0.4 and 0.0% (RL 1016). One code at a time: 34.2%, 80 codes (RL 1009) | IDEA in this form. The demonstrations show the asked rule, so "task plus turn" gets its own name |
| **Merging codes** | NEW | Small world | Merge only 44.5 against 44.2%; the gain to 61.4 came from giving the freed code away (RL 52) and was mostly hidden information, 36.8% with the grid only (IN 228-229) | IDEA. Merging tidies up, it does not find parts |
| | same | Product world, true partners told | New "where" +10 to +18, new "what" +2 to +4 points (FP 199-208) | Upper limit is small |
| | same | Older ARC | One task's code does another task's work in 0.7% of pairs (RL 675). Teacher-paired tasks on one code: -1.6 [-2.9, -0.4] (RL 686) | Nothing to merge: names do not overlap |
| **Reuse before a new code** | NEW | Small world, memory | New codes 290 to 150, later accuracy 63-65 to 77-82% (DEC 58, RL 324) | WORKED where known codes can do the work |
| | same | Compositional-ARC (`reuse_nats`, known codes protected) | Fourth sleep passes, 96.72% (RL 915). With 24 codes 90.81 against 94.67% (RL 931) | Helps only when codes are scarce. It protects; it does not price |
| | same | Joint training on ARC | none | NEVER DONE |
| **Sleep and replay** | Forgetting | Small world | New primitives 50.5 to 82.4% after one sleep, new codes 150 to 49 (RL 367). No replay: old knowledge 15.8, with dreams 98.2% (RL 377) | WORKED for keeping and for cheaper learning |
| | same | Older ARC | Old tasks 24.7% without, 77.0% with replay (RL 674). New tasks -0.9 [-3.4, +1.6] (RL 682) | IDEA for this goal. It keeps what is there, names included |
| **Length price** | Long programs | Older ARC, "MDL 0.8" | 6.0 and 1.4% against 4.5 and 2.4 (RL 765) | TEST. The factor worked backwards and favoured LONG programs (RL 770). Not evidence |
| | same | Older ARC, corrected 1.05 | Length 3.4 to 1.7, pairs reproduced 16.1 against 15.6 and 14.6 (RL 868). Per-task training 21.2 against 21.9 and 21.4 (RL 884) | IDEA. Shorter, not more general. With names in the book, one name is the shortest program |
| | same | Compositional-ARC, price per pair | 0.4 to 0.7% (RL 903) | IDEA per pair. Useful inside an episode theory (0.5 nat a code, RL 905) |
| | Rare codes (a code costs -log of its share of use) | same, no labels | Validation 56.3 to 64.6, codes a rule 16 to 14, aim was 10 (AL 535-549) | TEST, mostly. One seed, one value, switched on after the split. This is the only price in favour of sharing ever tried |
| **Weight decay 1.0** | Weights, so TR | Older ARC, 100 tasks, 16 examples | Train 95.9, new inputs 17.0% against 98.8 and 23.2 (RL 722) | TEST. One value, one seed, 40,000 steps. Data variety, not decay, moved this number |
| **Decay 0.1 and dropout 0.1** | Weights, single units | NEO on ARC | On in every run (specs/neo/neo_on_arc_base_s42.json 69-76 in the run folder). Codes are names all the same: 80 to 85% of variance is the task (RL 993) | Not varied, but present. They do not stop naming |
| **Dropout 0.2, decay 0.1, more dreams** | TR | Programmer over hand-made operations | 6 tasks at best against 7 (AL 907) | One setting, one seed. The small worlds and the older ARC models had dropout 0 |
| **Smaller executor** | TR | Older ARC | One layer, six codes: train 53, new inputs 16.0 against 97.8 and 23.8% (RL 718). Two layers and grid only: 16.4 against 30.7% (RL 824) | IDEA for the first: one narrow step stores less of everything. The second changed two things |
| **More examples a task** | TR | Older ARC | 4 / 16 / 64 / all: new inputs 2.0 / 23.8 / 60.4 / 75.8% (RL 717); new tasks 0.6 / 3.1 / 5.2 / 8.2% (RL 685) | WORKED against TR. Codes stay names: 85% of variance is the task even in the 67.50% model (RL 986, 993) |
| **Codes must add up** (a then b = a+b) | Unrelated codes | Small world | Known moves 0 to 74%, unseen amount 0 to 6% (KA section 7) | TEST. The targets joined places that held unrelated primitives |
| **Labels** (guess the primitives of a task) | none | Older ARC | Known +7, new tasks 0 (RL 680) | IDEA. The label is read off the name |
| **Closed state** (hand on only the grid) | Private messages between codes | Small world | 76.3 to 2.3% when the hidden part is cut (IN 345). Trained closed: 37.6, "rough step plus repair" (IN 355-360) | Needed, not enough. Never on NEO on ARC |

Why the price on new codes would have had nothing to choose from on ARC so far: one or two known codes explain 1.4% of 210 evaluation tasks in the older model (RL 873), and 0.7% of task pairs can swap codes. A price picks among programs that already explain the examples. [guess, from these two numbers]

## 3. Pressures from the literature never tried here

I searched the logs, reports, source and configs for each. "New combinations?" says whether the evidence is about known parts in new combinations, which is the only thing that counts here.

| # | Pressure | What it makes costly | Evidence | New combinations? | What NEO has instead |
|---|---|---|---|---|---|
| 1 | **Several partners for every part**, inside the rules themselves: tasks chained with tasks, parts of written solutions exchanged | TA | Schug 2024 (2312.15001): 21 to 27% with one part a task, 91 to 96% with two [notes]. New arguments for each function: SCAN jump 3.5 to 63.7% (Jiang 2022, 2211.15578) [abstract; numbers from a search result]. Learned recombination: better on SCAN and word forms (Akyurek 2021, 2010.03706) [abstract] | YES, the strongest | Only turns and colour exchanges on finished outputs. No part of an ARC rule was ever met without the rest of that rule |
| 2 | **Restarts between generations** (iterated learning) | Codes that are slow to learn | Vani 2021 (2105.01119), closest to NEO, programs and modules learnt together: held-out combinations 60.5 to 85.8% and 69.2 to 97.1%, helped by 20 and 135 true programs; mixed on CLOSURE, some kinds rise, one falls 27.8 to 26.4 [numbers]. Ren 2020: 13.6 to 84.7% [notes]. Image-text models with a shared codebook: +4.0 and +4.7 points (2404.02145) [numbers] | YES, but some true programs were given, and the parts recur in the data | Nothing is ever restarted, only unused codes are moved |
| 3 | **A price for the dictionary**: each code in use is paid for once, tasks pay for pointing at it | NEW | ReuseRL 2026 (2605.31509): success outside the training kind 79.9 to 93.3% [numbers], but the smallest skills were given by hand-made rules. LOVE 2022 (2212.04590): skills transfer to longer tasks; it charges for use only, not for the size of the book [numbers]. DreamCoder (2006.08381), LILO (2310.19791): more tasks solved, true primitives given [abstract] | PARTLY. New and longer tasks, always on top of given operations. No case found where the operations themselves were learnt | Counted once, never trained: 233 to 176 bits with common pieces stored (LR 59-63). The use-only form was tried once (AL 535) |
| 4 | **Forgetting the names**: reset or randomly swap embeddings during training | TA, recall | Dual process learning (2406.00053, ICLR 2025): new tokens 0.02 to 0.93, known ones 0.93 to 0.92 [numbers] | NO. It shows reading instead of recalling, not reuse of parts | NEO has no vector per task; the counterpart is redrawing the code table or restarting the executor [guess] |
| 5 | **Round trip on recombined programs**: join codes of two tasks, run them, read the result back, ask for the same codes. No labels | TA, private codes | Wiedemer 2024 (2310.05327): proof and synthetic images, with assumptions about the structure of the decoder [abstract]. A judge on recombined samples: better quality and separation (2601.22057) [abstract] | YES for objects in images. None for operations in sequence | Lending is the labelled form. A loss that pulls two programs together hurt in the toy, 59.6 to 10.1% (TH 103, 106) |
| 6 | **New rules in every episode**, so that a name is impossible | TA | Lake and Baroni 2023 (MLC) [abstract]. Compositional-ARC: 78% on unseen three-part combinations [notes]. Against it: 2611.37618 finds new pairings work, but composing two rules fails [abstract] | PARTLY | Colours are redrawn on ARC, rules never. Trained on singles only, MLC gets 0.68% (RL 935) |
| 7 | **Noise on the codes** | Fragile codes | Kucinski 2021 (2111.06464): some noise gives structured messages, only with the right bias in model and data [abstract] | NOT SHOWN. Measures of structure only | Dropout in the network, no noise on the codes themselves. Risk: repeating code 1 is the noise-proof answer, and NEO already does that (71 to 78% guessed) [guess] |
| 8 | **A price on weight times activity** | Mixed circuits | Qian 2025 (2512.13707): separate modules appear; data needed grows exponentially with their number; no accuracy on held-out combinations against L2 [numbers] | NOT SHOWN | Weight decay and dropout only |
| 9 | **Same part, same representation** across samples | Meaning that depends on context | Yin 2023 (ACL, long.72): gains on parsing and translation [abstract] | YES, in language, where shared words are visible | Tried only with told partners: -1.6 (RL 686) and the toy loss in row 5 |
| 10 | **Unlikelihood of answers already seen** | TR | Jiang 2022: COGS 76.1 to 80.6, SCAN MCD2 13.5 to 38.7% [search result] | YES, modest | none |

Against pressure by capacity alone: Resnick 2020 (1910.11424) finds that too small a network prevents structure but finds no upper limit above which structure is lost [abstract]. This fits our three codebook sizes.

Tried elsewhere in the project but never on NEO on ARC: closed state, single operations with a known length, hard EM, theory for a whole episode, any length price. Weight decay and dropout are on there but were never varied.

## 4. What I would take from this [guess]

1. First explain why lending fails on ARC even for pairs met in training. In the toy, met and never-met pairs both worked, so this is not yet evidence against the pressure. Two parts: turns are not learnt well even alone (22.8%); exchanges are learnt alone (79.3%) and still do not work inside another task's program, so missing skill explains only the turns.
2. Then partners inside the rules (row 1). Best evidence, and it is the missing half: lending forces the added operation to be a code, nothing forces an ARC rule to come apart.
3. A price on new codes comes after that, charged once per code and never per use, starting before codes split. Switch off or reverse the usage price and the moving of unused codes in the same run, because they pull the other way.
4. Restarts are cheap to test in the small world, together with lending.
5. Do not spend runs on codebook size, commitment, per-pair length or weight decay as main levers.

## 5. Limits

- Most ARC rows are one seed. The older ARC models, NEO on ARC and the small worlds use different scores; do not compare numbers across rows.
- "Test" and "idea" are my judgement. Weight decay and the use-only price could still be right ideas.
- Ten searches, standard mode. Papers were read as abstracts or through a page summariser, not line by line. "Never tried" means that no trace was found in logs, reports, source and configs.
- Rows marked [notes] rest on the earlier literature round.
- Small world runs of a neighbouring agent (../../state/pressure) were still going and are not used.
