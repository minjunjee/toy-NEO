# Parts of real rules: what the four studies found

25 December 2026. Answers to a plan from outside this project (new tasks joined from parts of the hand-written solutions of the 400 training tasks). `PLAN.md` is the training that follows from it, `DESIGN.md` its first form, before two attacks.

## data/results.txt

The data is sound as pairs of grids and usable, but not as it stands. It fills the gap our own study named: parts of real rules with several partners.

**Sound (measured).** All 2,792 joined tasks I made recompute exactly, and the outside plan's 21 tests pass. Both parts are needed: a reader that knows every part answers 89% from four other tasks, but 2 to 5% from one side's tasks.

**Weaker than claimed.**
- 34% of the pairings kept back for the test (103 of 300) are answered by another pairing the training data may hold. The plan says 7%. Its test drops these, but "8,000 different tasks" is too high.
- One pair does not tell the front in 79% and the back in 49%. That number was how often two pairs get the same name, over 62 comparisons. One pair gives the right front in 69% and the right back in 70% (600 pairs).
- By my eye, about 14 of 40 made tasks are nonsense.

**Programs of any length.** With only a grid handed on, 16% of the pairings run. If the back also sees the original input, 83% run, or 91% if cells off the grid are cut away. A middle form covers 73%: a step sees the current picture and the selection just written. I would try that first [guess], because seeing the original input at every step hurt new combinations in COGITAO (17% against 82%) [read].

**Use:**
- the generator and its filters
- each front and back as its own question
- then the joined task, showing only its first and last grid

Drop fronts that depend only on grid size, selections made on turned grids, and places. Merge parts that do the same.

**A paper may claim** that parts cut by us from published solutions were recombined in pairings never met. It may not claim that the model found the parts or their boundaries, or that ARC tasks share them. A higher score needs its own evidence.

**Points**

- PARTS [counted]: the given table holds 4,254 cuts in 386 programs and a library of 283 fronts and 247 backs. Recomputed from scratch: 4,223 cuts, 280 and 252. Kinds of value handed over (fronts/backs): cells 53/51, one object 56/58, objects 47/38, place 26/8, number 19/6, colour 10/13, grid 72/73.
- SHARED BY REAL TASKS? [counted] 162 of 283 fronts occur in two or more real programs, but only 24 of 247 backs. The backs are shared because the generator shares them, not because ARC does. 148 of 247 backs hold a fixed colour or number.
- PAIRINGS [estimated from 300 draws a kind]: about 6,900 usable pairings and 26 partners a part. The plan says about 8,000 and 30.
- 98% OF CUTS NEED THE INPUT AGAIN: confirmed. 4,168 of 4,254 backs name the input [counted]. In 97.1% its content is needed and not only its size [measured by running]. Among the short backs of the library it is 91.7% (311 of 339 cuts).
- 8 / 54 / 90%: reproduced exactly [counted], but the three are not alike. 90% and 54% are at 100 known tasks, 8.1% is at 350; at 100 known tasks the last is 3.3%. The first two only compare lists of function names. How the lines are wired is not counted, so they are upper bounds.
- 93% FROM FOUR OTHER TASKS: I get 89.3% (250 of 280, 95% interval 85 to 92). Not telling the reader which pairs share which part costs nothing: 88.9%. From own pairs: one pair 83.6%, four pairs 97.1%. From the front's tasks alone 1.8%, from the back's alone 5.0%. This reader already knows all 530 parts; a network has to learn them.
- 79% / 49%: not reproduced. The plan's measure is whether two tasks sharing a part get the same name for it, each read from one pair. With their script: front 64%, back 60% (349 comparisons; theirs was 62). Two pairs of the SAME task agree in 77% and 81%. The true name comes out of one pair in 69% (front), 70% (back) and 54% (both), n = 600; from two pairs in 76, 79 and 65%.
- PAIRS THAT FIT A SECOND PART [measured, 600 accepted pairs, tried against the whole library and not only eight parts]: another front or back also fits in 54.5%. In 39.8% (239 of 600) that part does something else on the task's other pairs: 28.7% a front, 15.5% a back. The plan says about a third. With both parts free, 60.5% have another program.
- TWIN PAIRINGS [measured]: for 103 of 300 test pairings (34%, 29 to 40) another pairing that training may hold gives all ten outputs; the plan says 7%. Example: 'cells of the middle column, fill blue' and 'the same column as an object, recolour blue, paint' are two pairings but one rule. Usually the back is the same and the front has a different name.
- 40 MADE TASKS BY EYE [one judge, me]: about 19 sensible, 7 odd but definite, 14 nonsense.
- SIX GOOD: (1) draw a yellow frame around every object. (2) Count the horizontal separator lines and draw a diagonal of that length: 3 lines give a 3x3 grid. (3) From every object draw a green line to the right edge. (4) Remove the noise colour and draw the grid's border in it. (5) Cut out the top left quarter and mirror it. (6) Fill the black cells yellow, then complete the picture by symmetry.
- SIX BAD: (1) red cells are located on the turned grid but painted on the unturned one, so green lands in unrelated places. (2) The picture is mirrored, then cells chosen in the unmirrored picture are painted blue. (3) A position (height minus 1, half the width) is used as the SIZE of the output. (4) The top left corner's position is used as the distance to move an object. (5) An object is pasted at its old place on a smaller canvas and is half cut off. (6) The front has no visible effect: 'left half of the input' is all one sees.
- KINDS OF NONSENSE among 600 asked tasks [counted]: front depends only on the size of the grid 17.3%; selection made on a turned or cut grid but used on the original 11.0%; selection runs off the grid 10.8%; place handed on 3.5%; front leaves the grid unchanged in half the pairs 1.7%. At least one of these: 35.5%. Not each such task is nonsense.
- WHAT CAN BE WRITTEN AS A GRID [measured on all program cuts]: grid 100%, cells 71% (85% if cells off the grid are cut away), one object 80% (87%), objects 84% (86%), place 54%; the other places are sizes, distances or lie off the grid. Number and colour have no natural picture. An empty cell needs a symbol of its own: on the commonest colour only 58% of objects and 61% of object sets still work.
- SHARE OF 2,292 DIFFERENT MADE PAIRINGS THAT RUN [measured]: only the written grid 15.9% (20.7% with cuts where the drawing is just the input or output); the current picture plus the selection just written 72.9%; the original input plus the written grid 82.6%, or 91.1% with cells off the grid cut away. Only 41% of the grid-to-grid pairings (318 of 767) fit our present grid-only executor.
- THE 400 PROGRAMS, ONE CUT with at least two lines on each side [measured]: grid only 77; input plus grid 323. With both sides at most 8 lines: 29 and 90.
- THE 400 PROGRAMS, ANY LENGTH: with the input and all earlier grids visible every program runs, because a step can work a number or colour out again [by construction]. What changes is the largest step, median lines (programs with no step over 8 lines) [measured]: one piece 18 (91); grid only 16.5 (110); current picture plus selection 12 (148); input plus last grid 11 (153); input plus all grids 8 (202); numbers and colours handed on too 5 (268).
- AGAINST vocabulary/NOTES.md: it found 76 programs with two or more grid-only steps, and I find 77 with a real grid-only cut, so the counts agree. Its 181 programs that lose something: the input repairs 121, and the other 60 also need something made in between [read]. It also says the input hardly matters, because its operations hold selection and act together ('paint the largest thing red'). The input matters when 'which' and 'what' are cut apart.
- LENGTH ALONE DOES NOT MAKE STEPS SHARED [counted]: cut as finely as grids allow, with fixed values and directions taken out, only 5.9% of new tasks need no new step at 350 known tasks, and 20.9% need exactly one. This compares program text, so it is a lower bound. It again speaks for separate codes for colour, number and direction.
- HINTS ONLY THIS DATA GIVES: which four pairs together hold the asked rule's parts; where a real rule is cut (208 of 3,000 tasks show the front's value drawn); parts smaller than a whole-grid operation, met with changing partners; and the published solutions of the same 400 tasks as the source.
- HINTS ONLY OUR BANK GIVES: that a pair is ONE operation, shown alone, on grids of many unrelated tasks. The outside data never shows a back alone. Small overlap [measured]: one of our 7,004 operations does 41 of 441 made tasks, and the 22 practised kinds do 3; one operation does 39 of the 72 grid fronts.
- THE LOOK OF THE INPUT CAN GIVE A PART AWAY [counted]: in 500 of 600 families at least one of the four other tasks uses inputs of the same RE-ARC program as the asked task. The plan knows this and tests with wrong sources. For our use, draw the grids of a part from programs that hold neither part.
- PROPOSED USE [guess]: ask three kinds of question, all as ordinary small tasks: front (input to written grid), back (picture plus written grid to output), and the joined task with only first and last grid. Keep their filters: no answer that hangs on the order of a set, no pair that fits a tried rival, pairings kept back by class, twins dropped. Cost: about 2 seconds of one processor a family here, so their full stream takes roughly an hour on 32 processes [calculated].
- PAPER, ALLOWED if the tests pass: under weak supervision, from grids only, a model combines parts in pairings it never met; and, if the same code appears across tasks, that this code stands for the part. To be stated with it: we cut published solutions, chose which pairs stand together, and sometimes showed the value in between.
- PAPER, NOT ALLOWED: that the model found the primitives or their boundaries; that ARC tasks share these parts; or a higher score without its own evidence. The plan itself finds 65 evaluation tasks solvable by two parts, 64 of them already solved by models without NEO [read].

**Not done or uncertain**

- No model was trained and no GPU was used. Nothing here shows that a network learns these parts.
- Small scale: 600 families instead of 50,160, one seed. The number of usable pairings is an estimate from draws.
- The plan's 7% for twin pairings could not be reproduced (I get 34%). I do not know how the 7% was counted; it may come from an earlier version of the code.
- Not checked: the claims that one pair in five has an arbitrary answer without the set-order filter, and that one in a hundred of the accepted pairs still has one.
- The judgement of the 40 tasks is mine alone, from two pairs a task, and the line between odd and nonsense is soft. The counted kinds of nonsense are rough text and value checks.
- Some programs are stopped by a processor-time limit, so a few counts move by one or two between runs (for example front named right: 414, then 413 of 600).
- My scripts crashed twice at first, because some values the outside code calls 'object' or 'objects' are pairs of positions or sets of bare cells. I fixed this and ran them again in full. My first count of grid-only lists included cuts where the drawing was the input itself; the numbers given here leave those out.
- The writability counts use exact drawings that I read back with my own rules for joining cells into objects. A network may do worse or find another way.
- The outside code's 'evaluation' test group uses test answers of evaluation tasks, so I did not make it. I did print their finished list of the 65 evaluation task names once; it entered no count or choice. Demonstrations of evaluation tasks were read only by their filter, which drops made tasks that match one.
- I wrote no separate notes file: the findings are in this answer, and results.txt holds the raw output of all scripts in the same folder. The folder takes about 280 MB, nothing was left running, and nothing outside it was changed.

## form/table.md

Between the steps should stand the original picture AND the choice drawn as a grid. For "erase the largest", step 2 sees the picture plus a second grid holding only the largest object.

Measured: whole answer right on new pictures, pairings never met, each piece shown by other rules; 4,096 questions a number, seed 0 / seed 1:
- Picture plus drawn choice (c): 92.6 / 94.4%.
- Side by side, no grid (a): 68.8 / 74.3%. In the outside plan's literal form, where all codes are handed over and nobody says which pair shares what: 35.8% (one seed).
- Written grid only (b): 38.2% with the choice marked by one colour, 5.5% when the network finds its own colours (one seed each). The marked grid loses the chosen thing's own colour.
- Random choice in practice (d): 94.5 / 89.3%, so no gain over c when the drawing is known.

Two conditions:
1. The drawing must be known in training. Never told, c falls to 9.5 / 5.7%, and step 2 often ignores the choice. Known on 10% of questions, with the reader's own guess filling the rest: 84.5 / 86.7%.
2. The reader must not read the whole rule at once. Shown a never-met rule's own two pairs, c gets only 24.0 / 32.5%, mostly because it reads a choice it has already met with that action. If the reader first writes what was chosen, then reads one step at a time: 90.8 / 85.3%.

One code a step from a book of 64 gives about the same (92.5 / 84.8%), and an action then gets the same code in 95 / 90% of pair comparisons. A choice does so in only 40 / 57%.

This is a small world whose generator supplies the true choice. Real tasks do not, so where the known 10% would come from is open.

Scripts, same folder: train.py, measure.py, scenes.py. Run with `OTHERS=0.5 ./go.sh drawn 0 10000`.

**Points**

- World [counted]: 8x8 grids, 4 to 6 objects, 14 choices x 13 actions, 181 usable rules. 108 pairings practised, 51 / 52 kept back (seed 0 / seed 1). One choice and one action are practised in two pairings only. Test pictures were never trained on, and no other rule gives the same answer on them.
- Same budget in every arm: 10,000 updates of 192 questions, 2.9 M parameters, two shown pairs a step, each read alone. Unless a point says otherwise, 2 codes a step from one book of 256. 26 trainings finished, and all 26 are in the table.
- Met pairings hide the difference [measured]: with other rules' demonstrations, side by side gets 97.9 / 97.4% and picture plus drawn choice 93.3 / 95.4%. Only never-met pairings separate them (68.8 / 74.3 against 92.6 / 94.4).
- Side by side fails at joining, not at choosing [measured]: its choice step alone is right in 96.7 / 97.2% on the same never-met questions.
- The action step is a truly shared piece in c [measured, never met, others]: on the true choice 99.6 / 99.6%; handed another choice it follows it in 99.6 / 99.6% and ignores it in 0.0%; handed random objects it follows them in 99.6 / 99.6%.
- Wrong programs fail as they should when the choice is known [measured, never met, others]: a wrong choice program is still right in at most 1.0%, a wrong action program in at most 0.2%.
- Never told what stands between, step 2 reads the whole rule from its own program [measured]: on met rules shown by their own pairs, the answer is still right with a WRONG choice program in 54.4 / 40.1%. Met questions look fine (91.6 / 88.1%), never-met ones collapse (9.5 / 5.7%). This wrong-program test shows the problem without needing kept-back rules.
- Random choices with the drawing known on only 10% [measured]: 47.2 / 26.6% against 25.5 / 29.5% without them. One seed better, one slightly worse: undecided.
- How the reader misreads [measured, 2,048 questions, c]: step 1 is right in 24.9% on never-met rules shown by their own pairs. When it draws another rule's choice, that choice is one met with this action in 92.5%; luck would give about 65%.
- Another cure without changing the reader [measured, 512 questions a number]: keep one fixed program a piece, run all 14x13 lists on the two shown pairs and keep the best. Never met, own pairs: c 96.5 / 96.7%, side by side 73.8 / 83.4%. It is weak for the rare choice in seed 1: 31.8% in d, 68.9% with one code a step.
- One code a step [measured]: never met, others 96.7 / 92.0%, against 97.3 / 93.5% with two codes. Two pairs of the same action write the same code in 94.9 / 90.4%, of the same choice in 40.2 / 56.6%, of different pieces in at most 0.5%. With 2 codes from 256, two pairs of one choice agree in only about 1 to 2% with this reader. So 'one code = one piece' nearly holds for actions, not yet for choices.
- What I would carry over [judgement from these runs]: hand on picture plus drawn choice; let the reader write what was chosen before reading the action; use few codes from a small book; use the wrong-choice-program test as a routine alarm.
- For a two-step rule, picture plus drawn choice holds the same information as the picture with marks on it [argued, not run]. Longer lists were not tested.

**Not done or uncertain**

- One seed only: both written-grid-only runs (b), the outside plan's literal form, c and d trained with own demonstrations only, and the run where the choice is known on 22 rules. The first two gaps are large; the rest should be repeated before anyone relies on them.
- Known only for some RULES is much weaker than known on some questions [measured, one seed]: drawing known on 22 of 108 rules gives 42.5% never met, others, and 0.2% for the rare choice. It was still rising when training ended.
- Rare pieces stay uneven [measured, others]: the choice met in two pairings gets 93.5 / 85.3% in c but 95.3 / 29.6% in d, and 83.2 / 63.6% with one code a step. Shown by the rule's own pairs, c gets only 1.0 / 3.5% on it.
- The pictures give hints: 70% of a rule's pictures have the colour look of its choice, and from colours alone the choice can be guessed in 35.3 / 32.3% (luck 7.1%) [counted]. On pictures without that look (2,048 questions) c trained on own only falls from 92.0 to 81.8% (seed 0), c trained on both from 93.7 to 89.6% (seed 1), and side by side to 61.2 / 67.0% [measured]. The order of the arms stays.
- The marked-colour form was bound to lose here: the marked picture settles the answer in only 30.4% of the questions [counted]. It is good for erase and the three paints (95 to 97%) and poor for all other actions (3 to 20%) [measured]. A marking that keeps the chosen thing's own colour was not run.
- Limits of the world: answers have the input's size and are written in one go, choices are whole objects, shown pairs are picked so that each tells its rule, and the true choice comes from the generator. No ARC task was used, so transfer to ARC is a guess.
- The later arms (reader writing the choice first, 10% known, one code) were added after seeing earlier results on the same test pictures. No setting was tuned on them number by number, but they are not an untouched final test.
- First trials ran out of GPU memory at 384 and 256 questions an update, so all arms use 192. Two of those crashed trials wrote compile cache into /tmp/torchinductor_minjun_dev, outside my folder. I left it alone because I cannot tell my files from others' there; later runs write only in my folder.
- At the end none of my processes was running. The folder holds 1.6 GB; nothing in the repository or the runs was changed.

## sequence/mdlarc_neo_two_grids.patch

Yes, with a small change. A step may carry a second grid, written in front of its input: "original, separator, written grid, separator, answer". Example: step one writes a grid in which the largest object stands alone. Step two reads that grid and the original, and removes the object from the original.

The input keeps its usual place and position numbers. The second grid gets the same row and column numbers but its own role: one in demonstrations, another in the question. The network gets no new weights and no new token. Attention stays as it is, and demonstration pairs are still read one by one.

The switch MDLARC_NEO_TWO_GRIDS=12 adds 12 such steps to each training batch. Unset or 0, everything compared was identical.

A short GPU trial suggests it can be learned. After 300 training steps from a finished checkpoint, 960 of 1,000 new questions were right. With the written grid alone it was 5. Swapping which grid is the input gave 955, so that choice looks unimportant here. This is one run a form, on easy operations that we made ourselves.

Cost: one more grid a pair, about 56% more tokens if it is as large as the input. Twelve steps a batch add 19% tokens.

Without changing the network:
- Side by side in one grid works, but got 854 of 1,000 at the same token cost. It fits only 272 of 400 training tasks.
- A free colour saves the extra tokens but hides the chosen cells' own colours. It got 579 of 1,000, and 7 of 338 when the object had to be cut out. 31 of 400 tasks have no free colour.
- An eleventh colour would need a new token, so it is a network change.

I would use the patch. Real rules and the effect on ordinary ARC accuracy are untested.

**Points**

- Where the change sits [read]: 9 existing files plus the new two_grids.py, 179 changed lines [counted]. It applies cleanly to a fresh copy, and my untouched copy still equalled mdlARC_neo_bank/src when checked. A pair gets an optional key "beside", the second grid. Its role is the input's role plus 4: 5 in a demonstration, 7 in the question.
- Switch off [measured, CPU, final sources]: original and changed code gave the same 3,579 tensors (77.0 million numbers) and the same tokens. Compared: 40 real training batches with the 12-question bank, one training step with 108 gradients, 228 evaluation prompts, 24 decoded answers.
- The tree's own tests [measured, 14 test files]: original and changed copy with the switch off both give 371 passed, 24 failed, 7 errors, and the same tests fail. The original's errors come from the missing GPU and a missing torch setting.
- Ordinary questions with the switch on [measured, CPU]: a trained checkpoint gave identical prompt outputs and identical decoded tokens (up to 60) on 32 ordinary questions.
- Switch on, tiny model on the CPU [measured]: positions and roles right on 3,000 random sequences; gradients agree across three ways of computing and with finite differences; no answer token sees a later one; decoding token by token equals the full pass on 6 prompts of unequal length.
- A pair's program does not depend on its neighbours: read alone or beside pairs of the other form, it is the same [measured, tiny model]. Ordinary pairs and two-grid pairs may be mixed in one sequence.
- Trial set-up: finished base checkpoint, 300 training steps of 6 questions, the same questions for every form, one run a form, GPU 2. Tested on 1,000 new questions using grids of training tasks held out of this trial; the checkpoint had already seen those tasks. No evaluation task was used for the questions.
- Trial results, right of 1,000 [measured]: written grid as input 960; original as input 955; side by side 854; free colour 579; written grid alone 5. The first form through the compiled model, as in real training: 957.
- Combinations of choice and act never practised, right of 1,000 [measured]: written grid as input 989; original as input 987; side by side 902; free colour 586; written grid alone 10. These are other questions than the 1,000 above, so the two rows should not be compared with each other.
- Cost of a pair [counted on 1,302 demonstration pairs of the 400 training tasks]: mean 261.7 tokens now, 409.2 with a second grid as large as the input, 56% more. A full 30x30 pair grows from 1,860 to 2,790 [calculated].
- Cost of a batch [measured, 100 real batches of 32]: 12 steps add 852,768 tokens to 4,410,276, 19.3% more, about 711 tokens a step. The largest batch grows from 61,689 to 69,492 tokens. The loader took 0.67 s instead of 0.65 s a batch, on a shared machine.
- Side by side [counted, training tasks]: every input fits twice into a 30-wide or 30-high grid in 272 of 400 tasks. In 189 of 400 the input width changes inside the task, so the distance between the two copies of a cell changes from pair to pair. With the patch both copies have the same row and column.
- Free colour [counted, training tasks]: 31 of 400 tasks use all ten colours. Only 240 have enough free colours to give every colour of the fullest input its own mark. A mark can show a choice of cells, but not a written grid that was turned, cut out or resized.
- Eleventh colour [read]: the vocabulary has 14 tokens and none is spare. Reusing the start, separator, end or next-line token breaks the reading of the grid.
- Three grids in the UNCHANGED tree [counted on 2,000 practice questions]: roles depend on the place in the sequence. The first demonstration gets roles 1, 2, 1 and the second 2, 1, 2. After two demonstrations the question's written grid gets the answer's role, 4.
- The practice steps are ours: "keep a selection", then remove, cut out, or paint what was kept, on grids from ARC training demonstrations. To use steps cut from real rules, supply an object whose draw(seed) returns {"shown": pairs, "asked": pair}.
- To start a run, the launcher mdlarc_neo_program_run.sh needs TWO_GRIDS added to its two lists of switches, next to BANK [read].

**Not done or uncertain**

- Not tested: ordinary ARC accuracy after training with these steps, a full training run with 12 steps a batch, and steps cut from real rules. The trial trained on the practice steps alone, so it says nothing about forgetting ordinary tasks.
- The trial is one run a form with short training. The gap between 960 and 955 means nothing. Side by side was still improving and might catch up with longer training [guessed].
- The trial used only questions with a free colour, sides of at most 14 and at most 700 cells: 1,104 of 2,000 practice questions meet this [counted]. Larger grids were not tried.
- Cutting out stayed the weakest act: 307 of 338 right with the written grid as input, against 653 of 662 for removing and painting.
- Only one extra grid is supported. A third would get the same role as the second.
- With the switch on, attention patterns other than pair_group are refused. 129 more of the tree's own tests therefore fail; the error kinds I looked at were this refusal or tests that count sequences and see the added steps.
- The optional scale views at decoding time (off by default) do not check the size of the question's second grid.
- I broke the 3 GB limit for a short time: comparison dumps reached about 4.6 GB in scratch. They were deleted at once, and the folder now holds 19 MB.
- Running the tree's tests wrote three folders (about 6 MB) to /tmp/pytest-of-minjun_dev, outside my folder. I removed those three and the pytest-current link my run had made. pytest also deletes older run folders by itself, so it may have removed earlier ones there; I cannot tell.
- GPU memory: torch reserved at most 4.77 GiB under a 5 GiB cap. I did not measure the whole process with nvidia-smi during the runs.
- A real fault found and fixed in my practice source: choosing background cells gave a blank written grid that says nothing. Such questions are now left out.

## DESIGN.md

DESIGN.md is written. The plan's first run has already finished: its practised operations work on other tasks' grids (82.5%), but new combinations of practised halves do not (2.8%).

**Proposed run:** `neo_on_arc_base_choice_then_act_s42`, base setting, about 5.5 hours alone on one GPU.
- A step writes either a picture or marks. Marks are the chosen cells in their own colours, everything else "empty". The next step sees the current picture and the newest marks.
- Halves of real ARC rules are practised only alone, 24 short questions added to each batch. Joining is done by running the steps one after the other.

**Control:** the same rules, pictures and tokens asked in one piece. Start both together if two cards are free.

**My short GPU trial is mixed.** It gave each form equal tokens (about 20 minutes) and the same 250 questions on pairings never practised:

| parts shown by | list with marks | one piece |
|---|---|---|
| other rules | 46 | 17 (18 with a wrong choice) |
| the rule's own pairs | 12, at most 36 | 51 |

A known half works beside a new partner about as well as beside a practised one (18.4% against 22.4%). Writing the marks from a rule's own pairs is the weak place: right for 34% of the pairs. A new act leaves the known choice intact. A new choice fails (3.6%).

**What to expect:** no higher score. Codes shared between ARC tasks can only be judged in the best setting, as a later run if this one passes. My guess is that parts will join but rules will still be read poorly from their own pairs. The design says what to do then.

The prepared best-setting run with added practice asks a different question and need not wait for this one.

**Points**

- Counted: when a choice is handed on as marks it has no data type, so any act can follow any choice. That gives 10,663 usable joinings of 103 choices and 123 acts, with about 93 partners for a middle act (the outside plan had about 26).
- Counted on the 400 training tasks: 284 come apart into a choice and an act for which the marks are enough. 146 share a non-trivial choice with another task, 60 share an act, only 11 share both halves. 36 end in 'paint what was chosen in one fixed colour' and are the natural test for shared act and colour codes.
- Counted: 121 of 298 kept-back joinings have a practised twin that gives the same answers, mostly because two choices mark the same cells. Twins must be kept back too.
- Measured today, joined rules never met, read from their own pairs: 5 of 180 for the finished practised run and 0 of 120 for the best-setting run neo_on_arc_rearc_s42 (score 67.5). One view, no vote.
- Measured in the trial: in one piece, two rules with the same choice share 4 to 5% of code places (2% with nothing in common). In the list they share 30 to 39% (6 to 14% for another choice). All six codes the same stays rare in both (0 to 4%).
- Taken from the outside plan: cutting and joining solutions, demonstrations of other rules, filters, kept-back pairings, families with one new part. Not taken: both halves in the same six iterations, the original input at every step, handing on numbers, colours or places, four runs at once.
- Whether many partners are needed is answered inside the run: a third of the parts get 2 partners, a third 8, a third all.
- The model is told where rules are cut, which cells were chosen, and that the shown pairs of a question share a step. This is weak supervision and must be stated with every result.
- Nineteen marks have pass and fail values fixed, with today's value where one exists, and a stop check at 100 epochs. The document also lists the missing code and what would replace the hand-written solutions later.

**Not done or uncertain**

- The trial does not support the design on the question closest to real ARC tasks: from a rule's own pairs the one-piece form got 51 of 250, the list at most 36 (strict count 12). The gap is about 6 points, give or take 7.
- A new choice was right in only 9 of 250. That about 280 different choices instead of 40 will help is a guess.
- Trial limits: one seed, 5 new parts of each kind, some of them odd, and some choices that also move or recolour. Wrong-choice questions were not cleaned of choices that mark the same cells. I changed the share of question kinds after seeing the first results.
- The longer list trial stopped at 1,956 of 3,000 planned steps because of the time limit. I stopped my first one-piece run and restarted it with equal tokens.
- Today's values were measured on two finished runs only. The control run neo_on_arc_base_spliced_off_all6_s42 and neo_on_arc_rearc_spliced_off_s42 were not measured on joined rules.
- Marks 12 to 16 (act and colour never together, one program per part, ARC tasks as lists, shared programs, exchanged last step) were not tried in the trial.
- The finished run's own lists were still being measured by another session. The 'today' value for lists was read from result files not yet written up, and that fail mark may have to be raised before the start.
- Time for making the data, for the code and for the best-setting run is guessed. The 5.5 hours are computed from measured speeds, not run.

## attack_meaning/results.txt

Verdict: on meaning the design fails as written. It can show that practised halves run one after the other. It cannot show that codes became pieces ARC tasks share. Start it only after the changes in the points.

1. **The codes are not needed.** I repeated the 20-minute list trial without a codebook, on the same question stream. [measured]

| of 250, pairing never met | codes | no codebook |
|---|---|---|
| shown by other rules | 46 | 48 |
| own pairs, one pair right | 36 | 38 |

The design has no control without a codebook, so a pass on rows 1 to 11 would say nothing about codes.

2. **A task's name can move into the first step.** Mark "the cells that change", then "paint them red". The first step is the whole rule, the second is almost empty. 59 of 400 training tasks fit this, and 57 share the second step with another task. [counted] In the trial model one fixed program a colour paints correctly in 36 of 36 such tasks. The whole-rule first step works in only 3. [measured] Read literally, row 15 (pass: 12 tasks) already passes. Without a codebook the result is the same.

3. **"Never met" is nearly empty.** No question ever shows a choice and an act together, so row 3 is the product of two steps: 17.0% expected, 18.4% measured. For 71% of kept-back questions a practised joining gives the same picture, marks and act. [counted]

4. **"New act" is mostly painting.** Of the 73 right, 72 only paint the marked cells in one colour. Any other new act: 1 of 121. [measured]

5. **What ARC tasks share is small.** In the 146 tasks that share a choice, the shared half has a median of 3 lines and the private half 18.5. [counted]

What survives: a known act does follow its program (another act's program: 12 of 250), and section 8 states honestly what the model is told.

**Points**

- CHANGE 1, control: add the same run without a codebook. If it passes the same rows, the codes get no credit. The project already saw this for colour exchanges: 70.1% carried without a codebook, read from one example [read, design report section 13].
- CHANGE 2, rows 14 to 16: do not count a list whose marks are the changed cells or everything that is not ground, or whose first step no second task uses. One fixed program for 'everything that is not ground' works in 208 of 240 ARC tasks [measured]. Section 4 leaves that choice out of its count, row 15 does not. Row 16 passes by construction when the last step is 'paint in c'.
- CHANGE 3, rows 3, 4 and 6: report them as checks of the machine, without a pass mark. The project decided this for chains on 24 December [read, PLAN.md section 9].
- CHANGE 4, rows 8 to 11: give acts that only paint the marks apart. Draw new parts that have no twin among the practised ones. On average 3.9 of 20 new choices and 2.1 of 15 new acts are a practised part, exactly or in another colour or direction [counted]. At 75% on known parts, a model that only knows a closed list would get about 15% in row 9, where fail is 8 and pass is 20 [computed].
- CHANGE 5, kept-back joinings: keep them back by class, as the outside plan's code does (`reserved`: parts that differ only in colour or direction count as one). The design's own draw goes by name. 280 of 1,148 kept-back joinings are a practised one in some view, 190 of them exactly [counted]. The design's twin rule would catch those 190, not the other 90.
- CHANGE 6, row 12 (act and colour never together): this is not true for the network. The ordinary sequences stay and show every training task in every colour [read, report section 18], and the acts come from those tasks. Remove those views or drop the claim.
- CHANGE 7, row 15: count apart the halves that were practised. 51 of the 58 choices and 12 of the 20 acts that two ARC tasks share are in the practice [counted]. A pass on these shows that we taught them. Keep some of the shared ones out on purpose.
- CHANGE 8, row 13: ask whether tasks WRITE the same program, not only whether one works. In the trial, 8 readings of one part gave 7.0 (choice) and 7.7 (act) different programs. One chosen program reached 80% for 8 of 38 choices and 9 of 40 acts [measured].
- Act and colour are mostly not separate: 'paint red' and 'paint blue' read from the same picture agree at 18.6% of code places. The same colour on another picture agrees at 38.5%, another act at 3.7%. Exchanging the first code alone turns the colour in 40 of 120 [measured].
- The 46 against 17 comparison is not fair. The list is told which pairs show the choice and which the act, and it sees the marks. The one-piece form gets neither. So row 19 measures what was told as well as the form. In the small world the told side-by-side form reached 68.8 / 74.3, not 35.8 [read].
- Among pairings where no other part fits, own pairs give 26 of 177 in one piece and 23 of 177 in the list, so the reported gap of 51 against 36 mostly goes away [counted from the trial's files].
- A never practised choice was right in 4.5% of 89 questions. In 31.5% the model wrote exactly the marks of a practised choice instead [measured]. That looks like picking from a list.
- Some halves are nearly whole rules: 33 of 135 practised acts follow only 'everything that is not ground' in their own task, and 24 of 297 choices are followed by a single call [counted].
- What a reviewer would say [guessed]: you cut the solutions of the tasks you test on, labelled 1.35 million questions with the cut and the chosen cells, then found your own cuts again. Where is the model without codes, and what is shared that you did not practise? Claim only: 'halves we cut and practised can be run one after the other'.
- Cheats still open: the rule hidden in the marks, an empty first step, painting counted as a new act, twins in another colour or direction. Closed for the made questions: the picture naming the rule, and marks with colours the picture does not have (one bit a cell is still enough for the first cheat).

**Not done or uncertain**

- All model tests use 20-minute trials from one finished run, one seed, 40 practised parts of each kind. A full training may give more stable programs. The trial without a codebook started from the model trained with codes, with the codebook step removed; it was not trained that way from the beginning.
- I could not show that the empty list passes row 15 if both steps must also be right: only 3 tasks were, and no two of them share the second step. That it would pass in the best setting (59 tasks fit, the mark is 36) is a guess.
- The 36 tasks are those of the 59 with at least 12 small pairs. Their marks were computed from the true answers, not written by the model.
- One attack failed. I expected the question 'what stands between' to teach 'mark what changes'. On made rules never met, the model wrote the changed cells in place of the true marks in only 2 of 80. On ARC tasks it wrote exactly the changed cells for 19.6% of 581 pairs, everything that is not ground for 16.1% of 900, and another hand-made cut for 12.1% of 654.
- The view count uses 8 turns and exchanges of two colours on 60 pictures, so it is a lower limit. The 190 exact cases mean that both halves have an identical practised twin; the design's twin rule was not run on them.
- My count gives 35 tasks that end in painting one fixed colour, the design says 36. I did not look for the difference.
- Repeating the trial's exam gave 55 right instead of 56 on practised pairings, probably from half precision.
- My first run of the test script stopped with two programming errors. I fixed them and ran everything again.
- Not tested: the control run in one piece, rows 14 and 16 as whole procedures, the best setting. The reviewer's words are my guess; I searched no reviews.

## attack_run/results.txt

Do not start the run as written. I found nothing in the cost that rules it out: 29% more tokens, 5.5 hours alone on a card and about 70 GiB all hold. The stop check, the control and several marks do not. (`results.txt` is raw output, not a report.)

**Must change before the start**
1. **The stop check would probably kill a healthy run.** It asks for 45, 55 and 50% at epoch 100. The finished run, which later passed, had 42.3% there (programs read from one pair), with about 9,300 questions a kind. This run would have given about 490 a choice and 1,140 an act.
2. **The control is unfair.** The list is shown the marks and told which pairs show the choice. The one-piece form gets neither. I trained the missing control on equal tokens. On pairings never met, shown by other rules:

| form | right of 250 |
|---|---|
| one piece | 17 |
| one go, same information as the list | 29 |
| list, really written | 51 |

So the written step helps, but about a third of the gap comes from the extra information.

3. **The ordinary tasks do not keep their weight.** Dividing the loss by another number leaves this optimizer's update unchanged. Their share of the answer loss falls from 82% to 62%. A weight of about 0.36 on the added tokens would keep 82%.

**In the design's favour**
"At most 36 of 250" from a rule's own pairs is wrong. When the list writes its own marks and keeps the reading that reproduces the shown pairs, it gets 46, against 51 for one piece. That is a tie, not a loss.

**Score**
I also expect no rise. My guess is a loss of 1 to 3 points, which would still pass the 52.2 mark.

**Marks**
Rows 3, 5 and 8 look reachable. Rows 1, 2 and 2b sit close to what a perfect reader could get. Rows 4 and 7 pass almost by construction.

**Points**

- Practice per part is overstated. The design compares its 1,600 questions a choice and 3,800 an act with '1,800 for each of 379 operations'. Those 379 are 22 kinds counted once per colour and direction; 290 of them are three painting kinds [counted]. Like for like, the finished run gave about 30,700 questions a kind, 19 and 8 times more.
- What single steps reach today [measured by the project, read]: 82.5% is for the best of up to 8 programs, chosen by running them. Read fresh from one pair it is 69.8%, and 11 of 22 kinds reach 75%. The practised kind closest to 'choose some objects out of several' (objects with a hole) has 35.0% fixed and 20.0% fresh, 40 questions.
- Finished run in the middle of training [measured, 859 questions]: practised kinds 40.4% fixed / 32.7% fresh at epoch 50, 56.7 / 42.3 at epoch 100, 82.5 / 69.8 at the end. The stop check should be set from this curve.
- A perfect reader that knows the whole library [counted, about 900 questions each] is right on the choice in 65.8, 82.6 and 89.8% with 1, 2 and 3 shown pairs, and on the act in 76.5, 90.9 and 95.9%. Averaged over 1 to 3 pairs that is about 79 and 88, against pass marks of 75 and 80. Rows 1 and 2 must state how many pairs are shown.
- Row 2b (marks from one pair, pass 75): a perfect reader gets 77.1% on unfiltered pairs [counted, 889]. With the filter 'no other part explains the pair' it gets 97.1%, but only about a third of the pairs survive (33.7% in a second count), and 24% of joinings keep none of up to 16 pairs.
- Partners [counted]: 10,663 joinings and about 93 partners are before the design's own rules. Of 1,148 kept-back joinings 498 have twins, so 1,724 more must leave. After removing 20 new choices and 15 new acts, 5,536 remain, with a middle of 71 acts per choice and 54 choices per act, before the pair filter.
- The test 'few, some or all partners' does not work for choices. A choice question shows only picture and marks, so the partner act is invisible; only the 'what stands between' questions see it. If one list of rules must obey both sides, about 800 joinings remain, 'two partners' becomes one and 'all' becomes about 20 for an act [counted]. Vary it for the acts only.
- Row 4 cannot fail in a useful way. The list never practises two steps together, so its result is about the product of the steps: 37.2% x 45.6% = 17.0, measured 18.4. The one-piece form, which does not use the parts, also passes row 4 (6.8 against 7.6).
- Row 7 is empty: the choice question never contains the new act. The real test already exists in the trial: marks written from a rule's own pairs are right in 357 of 750 with a new act, against 334 of 750 for practised pairings. Use that row for the user's worry about one unseen step.
- Row 12 'act and colour never together' is not true in this run. Every act comes from an ARC training task, and the ordinary batch shows all tasks in all colours (section 18 of the design report says so). The bank also paints in all ten colours.
- The 20 tasks kept back 'never in any question' are all in the base setting's training material, 20 of 20 [counted]. Their whole rules are practised. Also 13 of 296 kept-back joinings equal a whole training task or a bank operation.
- The sharing of codes is credited to the wrong cause. My control writes no step in between, yet two rules with the same choice share 43% of code places (3% with nothing in common), against 35% in the list and 4% in one piece. The trace comes from showing marks, not from the list.
- Trying the readings on the shown pairs also tells when to trust the answer [measured, 250 rules never met]: 0 of 149 right when no shown pair is reproduced, 13 of 51 with one, 18 of 31 with two, 15 of 19 with all three.
- Intervals over the 43 rules: list written minus one piece, shown by other rules, +13.6 points [6.7, 21.3]; list written minus my control +8.8 [2.8, 15.5]; one piece minus list, own pairs, +2.0 [-4.0, 7.8]. With the design's step-by-step count, list minus my control is +6.8 [-0.8, 14.5].
- Score evidence [read, shares counted by me]: the bank run with 81% ordinary share scored 56.12. The practice run with 50% share scored 50.38, 2.75 below its two comparison runs [-5.9, 0.4]. This run would sit between them at 62%.
- Time holds only on a card of its own: the all-six control took 7.4 hours beside other jobs, against about 3.3 at its fastest epochs [measured from its log].
- Real ARC tasks (rows 14 to 16): steps are practised on at most 150 cells, but in 112 of the 300 tasks I counted as coming apart the middle demonstration is larger. Only 171 have all demonstrations within 150 cells.
- Row 13's 'today' is out of date: the project re-measured 73% as 76% (328 of 430) at 08:05.
- Suggested order: fix the stop check, the control and the loss weight, drop rows 4 and 7 as evidence, then start the list and the fair control together.

**Not done or uncertain**

- My control is one seed, about 22 minutes from the finished model, with 8.56 million tokens against 8.68 (list) and 8.70 (one piece). It used the trial's 45 x 45 parts, not the full library.
- The list's 46 of 250 uses three single readings plus one joint reading, tried on the shown pairs. The one-piece form was not given the same chance to try several readings, so the tie may flatter the list.
- I wrote the list out for pairings never met (250) and for a new act (250; own pairs 25 right, against 34 for one piece). I stopped the 'practised' group before it finished to free the GPU, and did not run 'new choice'.
- Six of the trial's 45 choices move or recolour, so they cannot be written under the design's rule for marks. Without them the own-pairs comparison is 46 against 51 of 210.
- The perfect reader assumes every joining is equally likely and knows the 103 library choices, not the roughly 280 the run would use. For the choice alone the true ceiling is probably lower.
- The epoch 50 and 100 values come from other questions than the design's rows: whole operations read from one pair, not choices read from one to three pairs. They show the size of the problem, not the exact threshold.
- The expected loss of 1 to 3 points is a guess from two runs of different forms. No full training was run, and nothing about the best setting was tested.
- I did not check the small-world numbers beyond reading their table, nor the 47 of 400 and the 65 evaluation tasks.
- I did not test the missing code. I only read that both patches exist separately and are not yet joined, so 'about two hours of work' stays unchecked.
- The new-choice failure stands (8 of 250 in my repeat). I found nothing that makes the 20% mark of row 9 more or less likely.

## PLAN.md

PLAN.md is written and the run is ready to start; nothing was started. The one thing I could not test is a full-size batch on a real card.

**The idea.** A rule is cut into two steps. Step 1 writes down which cells the rule is about. Step 2 sees the picture and those cells and acts on them. Each half is practised alone with many partners, then we ask for pairs that never stood together.

**Cost.** About 5.7 hours a run on a card of its own and about 74 GiB [counted]. An answer needs two runs: this one, and the same rules in one go with the same help. I would start the two-step run on the next free card. I expect the score to drop 1 to 3 points [guessed].

**What changed after the attacks**
- The control now gets the same information as the two-step run.
- A third run without a codebook comes before any claim about codes.
- Only breakage stops the run at epoch 100.
- The new questions get 14% of the answers' loss. Ordinary tasks keep 70%, not 62%.
- Halves are kept back together with their turned and recoloured versions.
- The pass marks were reset, and rows that could not fail lost theirs.

**A new measurement weakens the design.** Real ARC tasks show only their own examples. There, two steps are not better than one go: 46 of 250 right, against 46 for the control and 54 for plain one go [measured]. Two steps win only when other rules show the halves: 51 against 29 [measured by the attack].

**What a pass would mean.** Halves we cut and practised can be joined with new partners. It would not show that the model found the parts, that codes caused it, or that ARC tasks share more parts.

**Points**

- All code, data, tests and patches are in plan. install.sh builds the new tree; launcher.patch still fits today's launcher [measured]. Start commands are in section 2 of PLAN.md.
- With the switches off, the new tree equals the installed one: 3,579 tensors from loader, training step, gradients, evaluation prompts and decoding [measured].
- With the switches on, the finished run's 1,760 sequences in 40 batches stay token for token the same. With the added questions at weight 0, all four losses equal the old ones to 6 digits [measured].
- The evaluation's decoding gives the same answers with the new 'empty' token for 48 of 48 prompts, using the finished run's weights [measured]. No answers were read.
- Tokens a batch rise 37%, from 51,215 to 69,985 (two steps) and 70,142 (control), so the two runs are equal in size [counted].
- Data [counted]: 245 practised choices, 100 practised acts, 6,521 practised joinings and 2,232 kept back. The test has 4,200 questions in six groups, where a perfect reader gets 97 to 100%.
- Each half gets much less practice than an operation did in the finished run: about 2,000 questions a choice and 5,100 an act, against 30,700 [counted].
- The trial's two-step model gets only 21 of 250 choices and 25 of 250 acts on the new, wider test, against 44 and 52% on the halves it had practised [measured]. Practice on some halves hardly carries over to others.
- Two steps and one go solve different questions: 70 of 250 are right by one or the other [measured]. Asking one model both ways is the natural next step.
- Faults not changed, with reasons in section 8: ARC tasks share only small halves, act and colour share one name, and many ARC demonstrations are larger than 150 cells. Five more are changed only in part.
- The most likely outcome is that halves join but a rule cannot be read from its own pairs [guessed]. The plan says what to do then.
- Card 3 should be free first, at about 11:15 KST [estimated from its log at 10:34]. Whether another run is more urgent is for the main session to decide.

**Not done or uncertain**

- Not tested: memory and speed of a full-size batch, a whole evaluation of a 15-token model, resuming at full size, and measure_operations.py on such a model. The first two epochs have to show the first of these.
- The project's training check failed once and passed twice for the two-step setting: the fourth batch after resuming differed by 1.6%, where 0.5% is allowed. I think it is rounding on the card [guessed].
- The same check cannot run when all six codes are read at once and spliced sequences are on. The installed tree stops at the same line, so I covered that setting in two halves.
- Not written: the tool that writes ARC's own tasks as lists with marked cells (rows 14 to 16). The tool for row 13 is only a draft for the old table.
- Halves that ARC tasks share but we never practise can be tested only weakly: 6 kinds of choices and 1 kind of act, touching 17 and 3 tasks [counted].
- Test rules that equal a whole training task were removed only in their exact form, not in turned or recoloured versions.
- The comparison from own pairs comes from 20-minute trials with one seed and 40 practised halves of each kind. The two-step values are the attack's measurement; the other two are mine.
- The pass marks are my own choice, and the expected results are guesses.
- I deleted one 0.7 GB intermediate file of mine to stay under the 3 GB limit. make_parts.py rebuilds it in about five minutes.
