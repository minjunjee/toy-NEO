# Design 3: cut every demonstration in two and let NEO name each half as it names whole rules today

26 December 2026, 10:23 KST. **[m]** measured by me, **[c]** counted by me, **[r]** read in a report or log, **[w]** worked out, **[g]** guess. D3 = the folder of this file. Nothing is installed or started.

## 1. The idea, and what I found

NEO gives two tasks with the same **whole** rule the same name in about 60% of cases, and never to another rule on the same grids [r]. It does not name parts (moved parts 0.3 / 1.6%) [r]. So make each part a whole rule. A fixed function, no network, cuts a demonstration (x, y) into two:

- **first half** x -> m: m is x with only those things left standing that own a change ("which things");
- **second half** (x, m) -> y ("what happened to them").

Each half is read alone by today's programmer, named from today's codebook, answered by today's executor. The way of today, x -> y in one go, stays beside it. No price on codes, no trying, no loss for sharing.

**The trials (section 8): the small world failed the limits I had set; the finished ARC runs nearly met them.** Words can be exchanged between tasks in all three seeds, but the same choice gets many names, not one. I recommend the 45-minute gate, not yet the full training.

## 2. One real task (training set, `810b9b61`, third demonstration, two empty rows left out)

```
picture x             after step 1: m       after step 2: y
. 1 1 1 1 1 . . .     . 1 1 1 1 1 . . .     . 3 3 3 3 3 . . .
. 1 . . . 1 . . .     . 1 . . . 1 . . .     . 3 . . . 3 . . .
. 1 1 1 1 1 . . .     . 1 1 1 1 1 . . .     . 3 3 3 3 3 . . .
. . . . . . . . .     . . . . . . . . .     . . . . . . . . .
1 1 . . . . . . .     . . . . . . . . .     1 1 . . . . . . .
. 1 . . 1 1 . . .     . . . . . . . . .     . 1 . . 1 1 . . .
. 1 . . . . . . .     . . . . . . . . .     . 1 . . . . . . .
          word 1: "those with a hole"   word 2: "become green"
```

In m a dot is the token "empty", not black. `b2862040` paints closed loops light blue, `a5313dff` fills them with blue. **What must come out:** the three share word 1 and differ in word 2, and word 2 of `b2862040` behind word 1 of `810b9b61` paints this loop light blue.

## 3. The mechanism, with today's sizes (width 384, 8 layers, layers 2 to 5 six times, 512 codes of size 32)

1. **Cut** (processor, once, 14 ms a task [c]). A *thing* is a connected patch of one colour other than the commonest. A changed cell inside a thing belongs to it; a patch drawn on the ground belongs to the fewest touching things, else to the one of its own size and colour. Owners stay in m in their own colours; every other cell is "empty" (token 14, one new row). A smaller answer that stands in x exactly once is a cut-out, and m is that place. A pair with an ownerless change cannot be cut.
2. **Half done** (when a question is drawn). In half of the second halves only a random subset of the owners stays in m, and y changes only at their cells; in the asked pair the subset may be empty, then y = x. So word 2 cannot name the choice: it changes from pair to pair.
3. **Read.** Each shown pair, `x SEP m END` or `x SEP m SEP y END`, goes alone through the network. Its END state (pairs, 384) -> (pairs, 6, 32) -> nearest codes: a **word**, (pairs, 6) numbers.
4. **Execute.** Word 1 becomes (pairs, 7, 384), is read in every iteration, and the network writes m token by token. Then a **new sequence** (x, m) with word 2 writes y. No hidden state crosses, and step 2 never sees word 1. The state is the grid x plus a small context m: |x| cells of 11 values.
5. **Loss.** The ordinary next-token loss on all three forms. m is known in training, so no error passes back through a written grid.

**Told:** what a thing is; that changes belong to things; that a rule is "which", then "what". **Not told:** any choice or deed, how many there are, which tasks share one, any hand-written solution. The two slots are ours; what goes into them is the model's.

## 4. Where sharing comes from, and why a private name does not pay

A private name for a **joining** (hole + green) can no longer be written: "green" is not in the pair that word 1 is read from, and the choice changes inside the pairs of word 2. Two results point this way: 22 minutes of practice with marks gave two rules with the same choice 35 to 43% of code places in common, against 4% when practised in one piece [r, ARC network]; and a drawn choice, known in a tenth of the questions, gave 85 to 87% on new pairings, no drawing 6 to 10% [r, small world]. Where the drawing comes from without hand-written programs was open; the cut supplies it.

A private name for a **half** is still possible, and nothing presses against it: "this choice, on pictures of this look" costs nothing. The small world did that. **Reserve, fixed now:** if words move at the gate but names do not agree, the merging phase of the small-world study is added to word 1, once (there "which" moved in 80 and 87%, trained rules fell by 19 and 6 points [r]).

## 5. How far the cut reaches [c]

| | every pair cut, some things marked, some not | cut, but all things marked in a pair | not cut |
|---|---|---|---|
| 400 training tasks | 111 + 20 cut-outs = **33%** | 28% | 39% |
| 400 evaluation tasks, demonstrations only | 159 + 12 = **43%** | 20% | 38% |
| 6,000 of the outside tasks | **28%** | 41% | 31% |

First halves come from the first column, second halves from the first two. In 44 of the 223 cut training tasks of one size a simple word is a real choice that fits all marks (the largest 11, all but the smallest 10, with a hole 7); for 97 none of my 41 words fits. ARC itself offers dozens of shared choices, not hundreds.

## 6. Finding the list; tasks no list explains

**Training:** no search. A task has two words if all its pairs can be cut, else one. **Test:** the demonstrations are cut, both words read, and each demonstration is checked with the words of the others (a forced check, nothing written). If all pass, m and y are written for the asked picture and the answer takes the **second** attempt if it differs from the first. All other tasks, at least 57%, are answered as today. The check is too kind, because demonstrations of the evaluation tasks are trained on; measure it on outside tasks never trained. **Longer lists:** cut again, one written colour at a time, on the grid so far; not part of this test.

## 7. Cost and files

At test a list task reads 2.7 and writes 2.1 times as many tokens, in two sequences one after the other [c, 131 tasks]; the evaluation grows from about 15 to 30 minutes [w]. Five of 131 second halves pass 8,192 tokens and get fewer demonstrations. Reading two grids is built and tested (96 to 99% right after 300 updates [r]). Training: about 75 s an epoch alone on a card, **7 hours**, 55 to 66 GiB [w from the two nearest runs]. **Why it should not cost score:** the ordinary questions stay token for token, and their share is that of the control. Single operations practised beside the batch took the best setting from 66.4 to 70.9 (one seed) [r]; a run with only half its share ordinary lost 2.8 [r].

| file | lines (about) |
|---|---|
| new `cuts.py`: the cut (D3/arc/cut.py, works), half done, table of the pool | 200 |
| `more_tasks.py`: 4,000 further questions an epoch = 1,350 whole, 1,350 first, 1,300 second halves; a third of the halves from ARC demonstrations | 40 |
| token 14 and two grids: common, build, attention, model, from `mdlARC_neo_parts` | 180, exist |
| `evaluate.py`: words, check, two sequences | 120 |
| marks: exchange of whole words on the 400 squares | 60 |

## 8. What the trials gave (22.6 minutes on card 3)

**Finished ARC runs, nothing trained [m].** 400 pairs of hand-made tasks with the same choice and another deed. The first half is drawn as an ordinary pair; neither run ever practised "keep the chosen things alone".

| seed 42 / 43 | one task | same choice, other deed | other choice | same things |
|---|---|---|---|---|
| codes in common of 6, whole pair (today) | 2.89 / 2.94 | 0.08 / 0.07 | 0.28 / 0.29 | -8 / -8% |
| codes in common of 6, **first half** | 3.11 / 2.75 | **1.88 / 1.42** | 1.16 / 0.89 | **37 / 29%** (limit 30) |

Word 1 taken from the other task marks rightly in 71 / 61%, that of another choice in 31 / 29% (only 35 / 31 squares where both are read; limits 40, and 25 above). Only 31 / 29% of first halves are read rightly so far. My first control for seed 42, another choice drawn blindly, gave 26% same things and 46% for the other word; in 122 of 400 squares it marks the same cells, so I replaced it after seeing this.

**Small world, three new seeds, same updates as its other arms [m].**

| | limit | seeds 1, 2, 3 |
|---|---|---|
| trained rules, better way (today's form: 83 to 86 [r]) | 80 | **64, 66, 64: failed** |
| which / do, all differing codes exchanged, as planned | 50 / 50 | **7, 5, 4 / 23, 24, 26: failed** |
| which / do, the one word exchanged (wrong word) | none set | 41, 32, 32 (9) / 37, 37, 37 (2 to 3) |
| rules never met: in one go / with the list | none set | 11, 10, 10 / **31, 33, 30** |
| word 1 the same: same rule / same choice, other deed / other choice | none set | 10 to 12 / **4 to 5** / 0.5% |

By my own rule (any seed under 20) the idea **fails** in this world. The planned exchange also swaps word 2 when only its name differs (about 3 names a deed), so it carries the other rule along. Word 1 has about **57 names a choice**: tasks can use each other's words but do not write the same one. The direct way got 40% of the updates and fell to 56 to 59. Guess: a loss of my trial that pushes all tasks of a batch apart, also those with the same choice, makes names worse; the ARC training has none.

## 9. Marks and limits

Squares as above; *which* / *do* = word 1 / 2 taken from the other task; *wrong part* = a word that asks for something visibly different. **The control of the full training is the many-tasks run that is running now** (seed 42), the same but for two thirds of its further questions.

| when | go on | stop |
|---|---|---|
| **Gate, 45 min:** finished base run continued with halves | first halves of tasks never trained right >= 50 (now 30); which and do >= 30 of all squares, 20 above the wrong part; same things of word 1 >= 45 (now 29 to 37) | first halves < 40, or which or do < 15. Only the names short: the reserve of section 4, once |
| epoch 100 of 330 (2 h) | first halves >= 40, which and do >= 20 | which or do < 8 |
| end, **sharing** | which and do >= 35, 25 above; same things >= 50; 20 ARC tasks whose word 1 has 4 of 6 codes of a task with another word 2 | which or do < 15, or same things < 30 |
| end, **score** | with lists >= control + 3 | direct way <= control - 3 |

Between the columns: open, second seed. After a pass one more control: a free vector for each word (codebook or cut?).

## 10. How it fails, how early, my odds [all g]

1. **Many names for one choice** (likeliest; seen in the small world). Shows at the gate.
2. **First halves are not read well enough** (59% right in small-world training, second halves 89%), and errors multiply. Shows at the gate.
3. **The score does not move:** only 43% of the evaluation tasks can use a list, many are solved already, and the list holds only the second attempt. Shows at the end.
4. The cut names the wrong owner. The 97 tasks without a word may hold such errors; I did not look at them one by one.

Gate passed 45%. Sharing by the marks at the end 30%. Score 3 or more above the control 15%, not more than 3 below it 75%. Both aims 8%.
