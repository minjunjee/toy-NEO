# When does a code stand for an attribute? Written 2026-12-25 04:58 KST, before any figure on more than two tasks
Seen so far: the codes of 3aa6fb7a and 60b61512 (the two tasks of the finding) in neo_on_arc_rearc_spliced_off_s42, printed in data/two.txt. Nothing else.

## What is read
The 400 ARC training tasks, every own pair alone (3 to 12 a task), six codes. No exchange of colours is shown and none is learnt from. The pair is read again with ONE attribute of the whole pair changed:
- colour: a colour c0 that all own pairs of the task show becomes a colour c that none of them shows, everywhere in input and output (black is a colour like the others: training renames it too). 10 colours; the "curve" of (task, c0) is c -> six codes, over c0 itself and the free colours; at each place the commonest code over the task's pairs. A curve needs 4 colours or more.
- view: the 8 turns and flips of both grids.  - both grids enlarged; both shifted.  - only the output (only the input) enlarged 2, 3, 4 times: this adds an operation, so it asks for a code of a factor, not whether a rule's own code changes.
- floor: a colour that only some pairs show (the rule can hardly name it) is renamed. Codes that change here change for no reason of the rule.

## A code that belongs to a value within one task
At a place, a code is SPECIFIC to a value (a colour, a direction, a factor) if it is the commonest code there under that value and under at most a quarter of the other values. A (task, c0) is COLOURED if at least half of its colours have a specific code at some place.

## A code that stands for a value
Tasks are cut in two halves (mdl_primitives.half); tasks of one rule by the list SAME_RULE count as one.
A code stands for colour c in a half if it is specific to c in 3 rules or more and these are 80% or more of all rules in which it is specific to anything. It is CONFIRMED if that holds in both halves with the same colour. It is counted wherever it stands in the program; for the models that read all six codes at once every place has its own matrix, so there (place, code) is the unit. The other unit is reported beside it.
Chance: in every task the free colours and c0 change their names at random (codes and tasks stay as they are), then everything again from the start, 200 times. The level is the 97.5% point.
For directions nobody says which way a task goes. A task has an unknown direction r (4 choices); under view g it goes g(r). r is chosen for each task to agree best with the others of its half (alternating, 50 random starts), the codes are found on one half and the other half's tasks only choose their r. Chance: the 8 views of every task change places at random, then the same with the same choices of r. The same for two values (lying, standing) in place of four.

## Marks for a model
1. CODES: colours that have a confirmed code. Pass 8 or more of 10, in part 4 to 7, none 3 or fewer; and more than chance.
2. SHARED: with the codes found on the OTHER half: the share of the (coloured task role, colour) in whose program a code standing for that colour is found. Pass 50% or more and the interval over tasks above chance; in part 20 to 50%. Beside it the share in which a code of a colour that the renamed pair does not show is found: 10% or less.
3. DIFFERENT RULES: a confirmed code counts only if the programs it is found in differ in what remains when the coloured places are left out: 3 different rests or more.
4. CAUSAL, on RE-ARC grids of the task that no run was trained on, codes from the other half: in the program for c0 the codes standing for c0 are replaced by the commonest code of c. Asked: the same question with c in place of c0, input and output. Only questions right before the change; beside it the program left alone, a third colour's code, and the task's own program read from pairs renamed to c (the most that can be had). Pass: 50% or more, the third colour 5% or less, the program left alone at least 30 points below. A role is askable if the program holds a code standing for c0.
A model HAS colour codes if 1, 2 and 4 pass. In part: 1 and 2 at least in part and 4 passes.
For directions the same with 4 values: 1. pass 4 of 4 values with a confirmed code, 2. to 4. as above, asked on the turned question. For a factor (2, 3, 4) only 1. to 3. and what the codes do in the tasks that enlarge.

## The deciding question
practice alone = both base_spliced_off seeds have them; many pairs alone = rearc_s42 has them; only both = rearc_spliced_off has them and neither of these does. "In part" is written as such. The number to compare is SHARED with its interval over the same tasks. Best setting: one seed each, so no more than "in these runs".

## Limits known now
The model was shown every task in all colours and all views (training renames and turns whole sequences), so nothing here is a rule never seen; the question is only how the program is written. A colour that is in the input can also be read off the input: the program left alone may be right too, therefore colours that no input shows are reported apart.

## Made stricter before any figure (05:01 KST)
The halves are cut by rule, not by task: all tasks of one rule go to the half of the first of them, so a rule cannot confirm its own code. A place is a COLOURED PLACE of a role if half of its colours or more have a specific code there (if no place reaches that, the places with any).
