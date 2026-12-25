# When a list of shared programs may change an answer

Written 2026-12-25 12:44:04 KST, before the evaluation tasks were searched and before any of their answers was opened.
Fixed on the 400 training tasks and their new grids only. The code is rule.py, pooled.py, search.py.

## The rule

1. **Search.** search.py with lists of one and two library programs, as it ran on the training tasks: 36 operations
   (programs that do the same after their colours are renamed), in any colours, plus 81 programs that only run alone.
   It sees the demonstrations and nothing else.
2. **A list counts** if it writes every demonstration in at least 5 of its 8 ways to run it (other programs for the
   same operation, other colours for what is not named, harmless turns). An exchange of two colours as first step of
   which one is in no demonstration's input counts only if no other list does: nobody has seen what it does to it.
3. **The lists' answer** to a test grid: only the shortest lists that count speak. Each list has one voice for each of
   its ways that wrote all demonstrations. The grid with the most voices is the answer.
4. **Handing in.** The first answer of the vote of 80 views stays. The lists' answer takes the second place if it is
   not the first answer already; then the vote's second answer falls away. If nothing counts, nothing changes.
5. **Not used:** lists of three, and one library step followed by a rest read from the demonstrations.

Example: 90c28cc7. "Crop the figure, then shrink repeated lines" writes all three demonstrations in 8 of 8 ways.
The vote is right on 0 of 4 new grids, the lists on 4 of 4. So the lists' answer takes the second place.

## Why (training tasks, new grids that no search saw; 95% intervals over tasks)

- 47 of 400 tasks get a list that counts. It is right on 240 of 376 new grids, 64% (53 to 74); on all 8 in 16 tasks,
  on none in 5.
- On the first 4 grids of each (188): the list 62%, one piece 42%, the vote's first answer 51%, either of the vote's two
  55% (45 to 66), the vote's first or the list 77% (68 to 86). 18 tasks better, 4 worse, 25 the same.
- Where the list differs from the vote's first answer (108 grids) the list is right on 47 to 50, the vote's first on 26,
  the vote's second on 6. So the second place is the list's and the first is not.
- 5 of 8 ways: thresholds from 1 to 8 all gain 39 to 41 grids, so the number hardly matters. 5 is "more than half" and
  leaves room for slips of the pen on the larger evaluation grids.
- The untested exchange: adds 3 of 188 grids, all from one task (c8f0f002). Weak, kept because it can be said beforehand.
- More voices for one answer mean a safer answer (all voices: 83% right, under half: 29%), but even there the list is
  not worse than the vote's second answer. So there is no threshold on voices.
- Private rests: with no list that counts they were right on 2 of 102 grids where they said something new; the vote's
  second answer on 4. Not used.
- Lists of three, tried on 107 tasks without a shorter list: 5 tasks got one, 1 of them right (2013d3e2). Not used.
