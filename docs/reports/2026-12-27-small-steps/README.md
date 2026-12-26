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
