# How small must a code be so that unseen tasks can be written with codes that exist already?

Counted on 27 December 2026 from the 400 RE-ARC verifiers, hand-written solutions (Hodel) of the TRAINING tasks. Nothing of the evaluation set is read. Words are collected from 300 tasks and tried on the other 100, mean of 50 random splits.

| Size of a word | Words | Unseen tasks written with known words only | Length of a program, median |
|---|---|---|---|
| the whole rule | 388 | 4.5% | 1 |
| a step that makes one value, with its function arguments | 1,045 | 33.9% | 12 |
| one DSL function | 159 | 99.6% | 25, without glue such as `compose` 19 |

- `grain.py` makes the table (`grain.txt`), and counts how many values a program holds at once and how many a step reads.
- `bundle.py` (`bundle.txt`) keeps the small words and adds the most frequent neighbours as further words: 400 bundles shorten the unseen programs from 24.5 to about 16.6 in the median. Equal counts are drawn in any order, so the second decimal changes from run to run.

What the count does not say: Hodel wrote the functions while looking at all 400 training tasks, so the 100 tasks are unseen by the word list but not by the author. The evaluation tasks are not counted here. Expressible does not mean found, and not carried out rightly by a learned executor.

## `words/`: the training tasks as programs of small steps

Made by an agent on 27 December from Hodel's hand-written solutions of the TRAINING tasks (RE-ARC `verifiers.py` and arc-dsl `solvers.py`, github.com/michaelhodel). No function value is left: every step takes one to three papers (picture, cells, list of things, number, pair, colour, yes/no) and puts one new paper down; "for each" steps run once a row.

- 72 words write all 400 training tasks. General programs, right on at least 95 of 100 new RE-ARC pairs: median 19 steps. Short programs, right on the task's own pairs: median 11.
- In 200 random splits the words of 300 tasks contain every word of the other 100. With 40 words the cover stays at 99.85% but programs double in length. The word list was chosen with all 400 tasks in view.
- `bench.py` is the interpreter, `programs.json` the programs, `programs.txt` the same to read, `practice.py` draws practice questions whose answer the shown pairs determine, `test_bench.py 20` checks everything, `show.py TASK general|short PAIR` draws one program. `counts/` holds the tables, `making/` the scripts that made them, as they were run in a scratch folder.

## `evaluation/`: can evaluation tasks be written with the existing words?

MEASUREMENT ONLY. These programs go into no training, and no word is added because of them. 40 of the 400 evaluation tasks were drawn at random (seed 0, none exchanged). A language model wrote a program for each from the demonstrations and the test inputs; the test outputs were taken out of the file beforehand and never opened.

- 40 of 40 give every demonstration with existing DSL functions only. 95% interval 91.2% to 100%. A 99.9% share cannot be shown by a sample.
- Median 16 steps without glue, against 19 for the training tasks. The 1,045 larger value steps of the training solutions write only 9 of the 40.
- If every step were right with the same probability on its own: 93% a step gives 32.9% of the programs, 99% 82.8%, 99.5% 90.9% (calculated).
- Not known: whether the programs give the test answers. The writer may have known these public tasks, so nothing follows about how hard the programs are to find. One program names an exception for a grid size and one holds a small colour table.
- `sample.py` writes the drawn tasks again (not kept here), `check.py` checks the programs.

`by_length.py` (`by_length.txt`): the final scores of finished runs on these 40 tasks by the length of the written program. 1 to 11, 13 to 20 and 22 to 56 steps: skeleton without NEO (six seeds) 98.7, 82.1, 71.8; six vectors with practice 88.5, 85.7, 61.5; practised NEO (two seeds) 88.5, 78.6, 65.4. 13 or 14 tasks a group, so only the fall as such can be read; it is clear for the skeleton alone (rank correlation -0.33, 95% interval -0.57 to -0.09).
