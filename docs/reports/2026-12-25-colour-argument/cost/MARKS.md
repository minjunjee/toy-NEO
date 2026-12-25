# What colours cost NEO today: what I count and how

Written 25 December 2026 (KST, see the first line of `runs.log` for the minute), before any count of mine. Read before writing: CONTEXT.md, the design sections, CHECK.md, RESULT.md,
and earlier counts in `design/collapse/{cases,check}/NOTES.md` (colours named by the hand-written programs; evaluation tasks by new colours). I therefore already knew: NEO 33.9 against one vector 62.8
on the 63 rules that name two or more colours (best setting), and evaluation tasks with 2+ new colours 9.6 against 54.7 (best setting, against the model without NEO). Those are not my findings.

## Models
- base setting: `neo_on_arc_base_s42`, `_s43` (six codes) against `neo_on_arc_base_vectors_s42`, `_s43` (six free vectors, no codebook); `neo_on_arc_base_all6_s42` (every iteration reads all six codes).
- best setting: `neo_on_arc_rearc_s42`. There is NO run `neo_on_arc_rearc_vectors_s42` in runs_mdlarc. The nearest is `neo_once_rearc` (ONE free vector a pair, 73.25). So codebook and six-against-one differ at once there.

## Answers
- E: evaluation tasks, only to describe. The stored answers of every run (`candidates.json.gz`): 400 tasks, 419 test outputs, 80 views each, turned and recoloured back. One view = one answer.
- T: the 400 training tasks, new grids (`colour/acts/lists-new.json`, 16 a task, in no training file of either setting; counted before by two agents). One upright view, own colours, all own pairs shown, written token by token.
- Every share: over answers with tasks weighted alike; 95% by drawing tasks again (2000 times). For two seeds the mean of the two per task.

## (1) Wrong, but right up to a renaming
x the question's input, A the answer, Y the true output, A not Y.
- `new`: a one-to-one renaming of the colours that are NOT in x (colours of x stay) turns A into Y.
- `painted`: x, A, Y have one size; A and Y change exactly the same cells of x; and the colours written there go one-to-one onto the true ones. (Catches "painted red instead of blue" when both are in x.)
- `all`: a one-to-one renaming of all ten colours turns A into Y.
- `write` = new or painted. This is my main number: right cells, wrong colour written.
- `rule` (T only, where the rule names colours): A is what the hand-written program gives with its named colours exchanged for others. For a permutation p: p(program(p^-1(x))). All injections of the named colours for 1 or 2 named; for 3 and more all orders of the named ones and every single one replaced. This also catches "selected the green ones instead of the red ones". It is the fairest ceiling of a colour argument.
- Copies of the input are counted apart (the evaluation throws them away).
- Chance: (a) A replaced by a wrong answer of another task of the same size, up to 20 draws a question; (b) A turned or flipped (only where the size stays) and different from A. The same tests on them.
- Lost and solved: tasks where NEO's two answers are wrong and the comparison model's right (both seeds counted apart). "Of this kind" = one of NEO's two submitted answers passes `write`; looser: `all`; loosest: any of its 80 passes `write`.
- Ceiling in points: every single answer that passes `write` (or `all`) is replaced by the true one, votes counted again, two answers. Nothing can do better by renaming alone.

## (2) In which group is the gap
- E, by demonstrations only: median number of colours in a demonstration's output that its input lacks: 0, 1, 2+. The zeros are split: "told apart" if the sizes stay and either the colours written on changed cells or the colours that vanish there, without the commonest colour of the input, are the same non-empty set in all demonstrations, and some input has two or more colours besides the commonest.
- T, by running the hand-written program (below): names 0, 1, 2, 3+ colours; and whether all of the named ones are in the input.
- I check the E rule on the training tasks against the hand-written programs and give hits and misses.
- Given: right % of both, gap, 95%, and the share of the whole gap (group's sum of differences / all tasks).

## (3) How many colours a rule must be told
- A colour c is NAMED when exchanging c with a colour the rule does not name changes what the hand-written RE-ARC program does (all 45 exchanges, 8 new grids and the own pairs; failing or over 2 s = not the same). Named = everything outside the largest group of colours that can all be exchanged for each other. Black counts like any other colour, because training recolours black too; I also give the count without a colour that is the commonest of nearly every input.
- Second source, demonstrations only: colours that are new in every output and always the same; colours always written; colours that always vanish.
- Ordered pair a -> b: both named, sizes stay, and cells of a become b on the grids; counted without and with the background as a. "Needs an order" when exchanging a and b changes the rule.
- Six places, one colour each: does not fit if more than six named, or more than three pairs a -> b where each pair needs both its colours.

## (4) How much of a code's information is colour
- First own pair of each of the 400 tasks, upright, 64 random permutations of all ten colours. Different programs; share of two recolourings with the same code at a place; bits: entropy of a place's code over recolourings of one pair (H given the pair) against its entropy over everything. The first over the second = share of the code's information that is colour. The ceiling by 64 draws is 6 bits; I say so where it is reached.
- The same split by how many colours the rule names. A rule that names none should write the same program in every recolouring; if not, those bits are wasted.
- Demonstrations in recolouring p1, question in p2, codes unchanged (the executor sees nothing else of the demonstrations): right % against p1 = p2, on new grids and on one own pair held as the question (that pair was trained on). And: is the answer the one the rule gives with the colours of p1?
- Also at epochs 50 and 100 of `neo_on_arc_base_s42`, to have the numbers a new run would be held against.

## What I expect (guess, before counting)
- `write` about 10% of NEO's wrong single answers on E, 2 to 4 times that of chance; ceiling at most 3 to 5 points in the base setting.
- Most of the base gap in tasks WITHOUT a new colour, because they are 280 of 400.
- Nearly all rules fit in six places.
- Swapped recolouring: near zero right for rules that name a colour, nearly unchanged for rules that name none.
