# When do learned codes become operations instead of names of tasks? What published work says

Label: literature. Written 2026-12-24 (KST). No GPU used, nothing outside this folder changed, only generic searches and downloads from arXiv.

How to read the marks:
- [read] methods and results read in the paper itself. [part] only the named part read. [snippet] only a search result seen; treat as unverified.
- [ours] a number measured earlier in this project (CONTEXT.md). [inference] my own conclusion from the above. [guess] a guess.

The two project notes that already exist (docs/code-merging-literature.md, docs/arc-agi-1-frontier-and-bottlenecks.md) were read and are not repeated. This file adds the conditions, the sizes of effects and the predictions.


## 1. Short answer

1. **A code names whatever the writer and the reader of the code have in common in training, and nothing smaller.** In NEO the programmer sees one pair and the executor answers another pair of the SAME TASK, so the shared thing
   is the task. Task names are the expected result, not a failure of training. [inference, from Mu & Goodman 2021 and Schug 2024; it fits our 80-85% task variance]
2. **Two things turned names into operations in published work, and they work through different channels:**
   - *The parts must be recombined in the data, and the recombinations must be connected.* Each part has to appear with at least two different partners. With one part per task held-out combinations stay at 21-27%; with two parts per
     task they reach 91-96% (Schug 2024). On grids: 0% to 3.7% with one partner per rule (CHARM), and a sharp change at two partners (Embed-TTT).
   - *Each step must take a grid and give back a grid.* If the state between steps is forced back into the form of an input, a code cannot be a private message to the next step. Taking this away brought the closest model to NEO from
     97% to 1-5% on new compositions (NLI 2026).
3. **The number of tasks alone is a weak lever for us.** Published thresholds for unrelated tasks are 2,900 to 32,000 distinct tasks; 1,307 tasks, each seen thousands of times, lies below all of them. For families built from shared parts the threshold is
   about 256 of 841 tasks. So 10,000 more unrelated tasks should help the score and not the codes; a few operations attached to every task should help the codes.
4. **Correct operation labels are not enough, and the size of the codebook is not the lever.** Transformers that are GIVEN the right operation names still get 0.0-0.1% on a held-out composition when nothing else forces reuse (COGITAO).
   NLI used 512 codes for 3 to 5 training tasks and its codes were operations; ours are names at 128, 512 and 2,048.
5. **View swapping (idea B) should make the codes purer names, not operations.** Colour and orientation explain only 15% (base) and 11% (best) of the programmer's variance; the task explains 80-85% and survives every swap of views.


## 2. How many distinct tasks before a model reads the examples instead of recalling the task

| Work | Condition | Size of the effect |
|---|---|---|
| Raventos et al. 2023, arXiv 2306.15063 [read] | In-context linear regression. The model recalls a trained task below a threshold of distinct tasks and reads the examples above it | Threshold between 2^14 and 2^15 (16,000-33,000) tasks for 8 layers; about 2^11.5 (2,900) for a small model of 4 layers. Below the threshold MORE examples per task push the model further towards recall. Weight decay lowers the threshold |
| Kirsch et al. 2022, arXiv 2212.04458 [read] | Tasks made from MNIST by random projections and label permutations. Three phases as tasks grow: memorise, *recognise a known task*, learn in general | General learning needs at least 2^13 = 8,192 tasks. Transformations count as tasks. A large state matters more than many parameters. A plateau of about 35,000 steps before it appears; an easy, biased start removes the plateau |
| Chan et al. 2022, arXiv 2205.05055 [read] | Many classes, seen in bursts, with labels that change from one sequence to the next | From 100 to 1,600 classes (12,800 with turns and flips) reading rises and recall falls, also at equal exposures per class. Reading can fade again with longer training. Recurrent networks never did it |
| Nguyen & Reddy 2024, arXiv 2412.00104 [read] | One-layer transformer, classification | Sharp change near 10,000 tasks, and near it some seeds read and others recall. Cause: a RACE between how fast it memorises and how fast it learns to read. The simple explanation "the memory is full" was tested and rejected |
| He et al. 2024, arXiv 2406.02550 [read] | A structured family: 841 tasks z = ax + by mod 29 that share their parts | Unseen tasks are solved from 2^8 = 256 training tasks; at 256 the ability appears and fades with long training, at 512 it stays. Needs structured choice of tasks and all tasks equally present in every batch |
| Goddard et al. 2025, arXiv 2506.05574 [part: abstract, setup, main figures] | Not only the number of tasks counts but how different they are | Even with 2^11 tasks, a model trained on too similar tasks (within an angle of about 120 degrees) reads examples only for that kind of task. Depth does not move this boundary |
| Wurgaft et al. 2025, arXiv 2506.17859 [part: abstract, introduction] | The same change described as a trade between loss and complexity of the strategy | Predicts the move from recall to reading and back during training |

**What it predicts for 1,307 tasks each seen thousands of times.** [inference]
- We sit in Kirsch's second phase: the examples are read just enough to recognise WHICH known task it is. That is a name. Measured: 12-13 bits per program, 8.3 in code 1, against 10.4 bits needed to name all tasks [ours].
- More epochs on the same tasks strengthen the names (Raventos: more examples per task below the threshold; He, Chan: reading fades). The best setting (about 1,004 RE-ARC pairs for each of 400 tasks) has a larger task share than the base (85% against 80%)
  [ours]. The direction fits; it is one seed and several things changed at once.
- Colours and orientations did not act as new tasks in our case although Kirsch counts transformations as tasks. The difference: the same transformation is applied to demonstrations and target, so an invariant name solves it. A transformation of the
  OUTPUTS ONLY changes the rule and does act as a new task.
- Our curve 113/227/454/907 tasks -> 1.2/3.2/10.3/22.3% [ours] has no visible threshold yet; it is still the rising part.

**Contested.** (a) Capacity or race: Raventos and He speak of capacity-like thresholds, Nguyen & Reddy show a race of speeds. It matters: under the race view a smaller codebook or model does not help, slower memorising (more variety per update,
fewer repeats) does. Our three codebook sizes give nearly the same score, which fits the race view. (b) All numbers come from regression, classification or arithmetic with fixed formats; nobody measured such a threshold on ARC. Use the order of
magnitude, not the number.


## 3. When a student finds the true modules

**Schug et al. 2024, "Discovering modular solutions that generalize compositionally", arXiv 2312.15001 [read: theorem statement, experiments, appendix tables].**
Student and teacher are networks whose weights are sums of modules chosen by a task vector. The student recovers the teacher's modules, up to a linear change, if
1. *compositional support*: every module occurs in training;
2. *connected support*: no group of modules only ever occurs apart from the others (tasks that share a module are linked; the links must join everything);
3. the student is not much larger than the teacher.

| Condition (hyperteacher, nonlinear hypernetwork) | Accuracy on held-out combinations |
|---|---|
| one module per task (K=1), 4 / 8 modules | 20.9% / 26.9% (training 97% / 96%) |
| up to two modules per task (K=2), 4 / 8 modules | 90.9% / 96.1% |
| up to four modules per task (K=4), 8 modules | 95.7% |
| plain networks with gradient adaptation (ANIL, MAML), K=2 | 55-61% |
| trained with K=2 (8 modules), tested on 4 / 8 modules at once | 77.8% / 33.1% |

The number of tasks needed grows linearly with the number of modules, not with the number of combinations. A student with far too many modules or units aligns worse on discrete tasks, and weight decay does not repair it.
Caution: the paper gives lack of connected support as the reason for K=1; when a quarter of single modules is held out, some modules may also be missing from training, so the 21-27% may mix two causes. The figure on disconnected support with pairs
(Figure 2C, 4B) shows the same direction with a smaller drop.

**Schug et al. follow-up on transformers, arXiv 2407.12275 [read].** A plain in-context transformer fits training and fails on held-out combinations ALTHOUGH the right task code can be read out of it linearly. A bottleneck that separates "work out the
task" from "carry it out" fixes that. NEO has this bottleneck; it is necessary there and not sufficient without connected support.

**Redhardt, Schug et al. 2025, arXiv 2507.07207 [read].** Plain networks also generalise when the number of tasks and the size grow; the tasks needed grow more slowly than the number of combinations. Compositional and connected support stay necessary
for ANY student. Parts that are met often do no harm. Parts that are met rarely do harm: they can be memorised at constant cost.

**CTL++, Csordas et al. 2022, arXiv 2210.06350 [read].** Two groups of functions that never follow one another in training get DIFFERENT internal symbols for the SAME values. Transformer: 100% on known, 21% (one variant) and 75% (other) on new compositions; only
20-32% of seeds succeed. An LSTM reaches 95-100%. A small overlap between the groups repairs it, but it needed 16 of 32 functions and 6 of 8 symbols in common.

**Grids, one partner against several:**
- CHARM/CoSE, arXiv 2609.33270 [part: tables 2, 4, 6, 7, 16]: 1,500 cellular-automaton rules, each trained at ONE number of steps, tested at the other three. Full table of task vectors 0% on unseen combinations; separate vectors for rule and number of
  steps 3.7%; with an additional private vector 2.7% (and it appears later in training: above 1% after 240,000 instead of 40,000 steps). A private channel per task delays composition.
- Embed-TTT, arXiv 2609.21181 [part: section 4.4]: moves (right by a, up by b). A new combination is solved once at least 2 training moves share its row and 2 its column; the change is sharp at 2. Training on all pure moves and no combination: cannot combine. Adding
  up moves (3 + 1 = 4) never works.
- Lippl & Stachenfeld, arXiv 2405.16391 [part: introduction] and Mittal et al. 2022, arXiv 2206.02713 [part: introduction and setup]: a modular architecture trained end to end usually does NOT specialise by itself; specialising pays only when there are many rules.

**What it predicts for us.** [inference]
- Each ARC rule is, to the network, a module of its own used alone: K=1. Nothing links task 17 to task 893. The modules it finds are the tasks.
- The experiment of 12-12 (22 one-step transformations and 117 pairs of them as separate tasks beside ARC) fits this. The pairs were connected among themselves and DISCONNECTED from the ARC tasks. Theory allows a separate dictionary for each part.
  Codes were shared by chance of a small book, and unseen ARC tasks did not improve [ours].
- OUTPUT_RULES is the first change that connects ARC rules with operations: every rule meets several operations and every operation meets about all rules. It can make the OPERATION a code of its own. It does not split the ARC rule itself, which stays one
  module with one name, because no part of rule 17 is ever met without the rest of rule 17. To split rules, their parts must recur elsewhere (tasks chained with tasks, RE-ARC programs recombined).
- A tie in bits: with all pairs equally likely, naming (task, operation) and writing task + operation cost the same number of bits (about 10.4 + 5.6). So a small channel gives no pressure here. The pressure comes from the executor, which must learn about
  65,000 separate names or 1,307 + about 50 parts. Expect it to act through learning speed and the number of repeats, not through the codebook's size.

**Contested.** Is an architecture with modules needed? Schug 2024: yes; Redhardt 2025: no, scale is enough. Both agree on the data condition. That makes the data condition the safer bet.


## 4. Emergent communication and iterated learning: what makes a code compositional

| Work | Condition | Size of the effect |
|---|---|---|
| Mu & Goodman 2021, arXiv 2106.02668 [read] | What speaker and listener share: one object / a set of objects / a concept with DIFFERENT examples for the two | Agreement of messages with concepts (adjusted mutual information) 0.04 / 0.59 / 0.66 on shapes, 0.05 / 0.17 / 0.26 on birds. Accuracy on known concepts falls 97 / 92 / 88. Concepts were themselves compositions, 20% of 312 held out |
| Chaabouni et al. 2020, arXiv 2004.09124 [read] | Variety of inputs; channel size | Generalisation depends on the number of input combinations (rank correlation 0.86; good from 625 on) and needs a channel LARGER than the input. How compositional the code looks does not predict generalisation (4 of 141 settings). But very compositional codes never fail, and new listeners learn them faster |
| Ren et al. 2020, arXiv 2002.01365 [read] | Speaker and listener restarted every generation | 8 combinations held out: 13.6% without restarts, 59.8% speaker only, 84.7% both. Largest held-out set: 10% against 56%. The learning phase must be neither too short nor too long |
| Li & Bowling 2019, arXiv 1906.02403 [read] | Only the listener restarted now and then (ease of teaching) | Structure score 0.59 against 0.51: small. Restarting a population one by one removes the gain |
| Ren et al. 2023, arXiv 2310.18777 [part] | Iterated learning with discrete embeddings | Compositional mappings are the simpler ones; restarts prefer them; discreteness helps this step much |

**What it predicts for us.** [inference]
- NEO already plays Mu & Goodman's strongest game (write from one pair, answer on another), with concept = task. Its codes agree with tasks, as that paper predicts. To get codes for operations, the thing the two sides share must be the operation: written
  from one task that uses it, carried out on ANOTHER task that uses it.
- Restarting the executor (or programmer) favours codes that are quick to learn. Our names have a structure quick to learn only if tasks share parts. Without the data condition restarts have nothing to find. Effect sizes vary from tiny to large. Second-line tool.
- "Codes look like primitives" and "the model generalises" are separate goals (Chaabouni). The user's goal has both. They must be measured separately.

**Contested.** Whether a tight channel helps (iterated learning tradition) or harms (Chaabouni: larger is needed; NLI: 512 codes for 5 tasks; ours: 128, 512, 2,048 alike). Whether generalisation needs a readable code (Chaabouni no, Ren yes).


## 5. Discrete programs carried out step by step (closest to NEO)

### NLI, "Neural Language Interpreter", Macfarlane, Bonnet, van Hoof, Lelis, ICLR 2026, arXiv 2604.18907 [read whole]
The follow-up of the Latent Program Network. An encoder reads each input-output pair, averages over the pairs, and writes up to 10 codes from a book of 512 (Gumbel-softmax, not vector quantisation), one of which is "skip". One small shared interpreter
network carries out one code at a time. **Between steps the state is turned into a distribution over the ordinary input/output symbols and embedded again.** Nobody names the operations. Loss: the held-out pair of the same task, at the END only, plus a very weak
cost for the number of different codes in a batch. At test time, a gradient search over the program (100 steps, 1,024 to 8,192 starts).

| New compositions / lengths | Shift-L | Shift-P | Comp-I |
|---|---|---|---|
| Reading the examples in context | 0.00 | 0.00 | 0.13 |
| Test-time training | 0.00 | 0.00 | 0.14 |
| LPN (continuous vector), with search | 0.03 | 0.00 | 0.29 |
| D-LPN (codes, but no step-by-step execution), with search | 0.01 | 0.00 | 0.20 |
| NLI, program from the encoder only | 0.00 | 0.00 | 0.17 |
| **NLI with gradient search** | **0.99** | **1.00** | **0.91** |

All reach 0.95-1.00 on known tasks. Taking parts away from NLI (base 97%): no step-by-step execution, or no discreteness in the encoder or the interpreter, 1-5%; no "skip" code 24%; a plain softmax instead of Gumbel sampling 5% in the
interpreter and 76% in the encoder; without the reuse cost, a small drop.
The codes were operations: one meant shift by 1, another shift by 2, and both were combined for shifts 1 to 5. **Only 3 to 5 distinct tasks (Shift) or about 20 single operations (Comp-I) were in training, and no compositions in Comp-I.**
Limits the authors state: no operations with arguments, a strictly serial program, search costs time. No ARC result; sequences of length 20; 2 million examples; annealing the temperature too fast gives 0%.

Why it matters: it contradicts "only variety makes operations". With the state closed, very few tasks sufficed. But two facts temper it. The encoder ALONE never generalised; only the interpreter plus search did. And a shift by 5 is naturally 5 equal steps, an unusually kind world.

### The same question from three other sides
- **Ramesh et al. 2023, arXiv 2311.12997 [read].** 21 functions, 5 steps, 3,125 compositions. If the model writes out every intermediate result, 30-100 training compositions are enough for nearly all of them. If it must give the final answer directly, 2,000 of 3,125 are not
  enough. Single functions without any composition: fails (against NLI's Comp-I, where search was added). The direct form does work for two functions that act on independent features (values and positions): 250 of 625. Intermediate results were supervised.
- **COGITAO, arXiv 2509.05249 [read].** Grid tasks, transformers that receive the CORRECT names of the operations. Known 60-81%, held-out composition 0.0-0.1%, deeper ones 4-8% (3 operations per experiment, one composition held out). More data or steps did not help. Right codes are not enough.
- **Compositional-ARC, arXiv 2504.01445 [read].** 5.7M parameters, 82,908 training episodes, a new set of rules in every episode (5 kinds of transformation). Unseen three-part compositions 78.3% (86.7 +- 6.0 over four splits); GPT-4o 1.0%, the ARC-2024 winner's model 0.7% without and 78.2% with
  test-time training. Without two-part compositions in the examples 21%. Here naming is impossible: each episode is a new rule set.

**What it predicts for us.** [inference]
- NEO is D-LPN plus a loop with a hidden state. The hidden state can carry the task's name from code 1 to every later iteration, so later codes have nothing to do. Measured: shuffling costs 3 of 35 points, the next code is guessed in 71-78% [ours].
- The loss after every loop iteration asks code 1 for the whole answer. NLI has no such loss and has a "skip" code. These two differences point the same way.
- `executed` closes the state on the PROGRAMMER's side (it sees a decoded draft), not on the executor's side. It meets half of NLI's condition. Expect different codes per step; do not expect full reuse.
- OUTPUT_RULES tests the easy case (an operation on the finished output, independent of the rule). Success on held-back turns may also come from the free-vector model. Then it is evidence for the data condition, not for the codebook. The same test must be run on the vector models.


## 6. Operation plus argument, and symmetries

- **MVP-LAM, arXiv 2602.03668 [read: method, main results].** The published form of idea B: write the discrete latent action from one camera view, decode in another view of the same moment. More information about the true action, more robust to the view; robot success 39.6 -> 60.4% (SIMPLER), 92.5 -> 94.1% (LIBERO).
  The authors say it does not guarantee a minimal code.
- **Zhang et al. 2025, arXiv 2506.15691 [read: theory, main experiments].** In the linear case latent action models are principal component analysis: the code takes the directions of LARGEST VARIANCE, whatever causes them. If what is seen and what is done are correlated, codes describe what is seen.
  In NEO the largest variance is the task. More varied pairing (the same operation on many kinds of input) and an action head help there.
- **CHARM/CoSE, arXiv 2609.33270 [part].** Task vector = puzzle + orientation + colour permutation on ARC-1. Factored only: 79.25% with two answers (full table 78.5 +- 1.0) and 89.0 against 91.4% within 1,000 guesses; with a small private remainder 80.7% and 90.6%, at 1/15 of the
  parameters. When only 1,000 colour permutations are drawn from a fixed pool, the factored form falls from 52.3 to 45.5%. So factoring costs little for the score, needs unlimited variety of the arguments, and a small remainder repairs the rest (at the price of slower composition, section 3).
- **FlexLAM, arXiv 2606.19408 [part].** Keep only a random beginning of the code sequence during training: every beginning becomes a valid description, better than fixed lengths at every budget. A cheap way to order codes by importance. It pushes the whole name into code 1, so it helps purity of the first code and works AGAINST a division of labour.
- Neural Production Systems (2103.01937) and LatFormer (2306.03175) [skimmed]: a step = a rule chosen from a small set + where to apply it, chosen by attention; symmetric moves of a grid as products of a few masks. Good forms for arguments; not tested with programs written by a learner.

**What it predicts for idea B.** [inference] The swap can remove only what differs between views: colouring 10 / 6% and orientation 5% of variance [ours]. The task is identical in both views and stays. Codes across colourings go from 72 / 82% equal to nearly 100%, and the program becomes a cleaner name.
B is worth having for arguments (the same operation in other colours) AFTER something has forced operations to exist.


## 7. Program induction with learned libraries on ARC

- **Bober-Irizar & Banerjee, arXiv 2402.03507 [read].** DreamCoder with a better hand-made language: 70 of 400 easy and 18 of 400 hard tasks (earlier 23 and 4). Too few solved tasks to find new abstractions on hard tasks, so strong primitives were given by hand. The library finds shared parts only in what is already solved.
- **Ouellette 2025, arXiv 2507.15877 [read: method, tables 4 and 5].** 34 hand-made primitives, supervised steps, 14 composed training tasks, 7 new compositions. Search that runs each step and looks at the result: 80% (median). The same network without search 10%. Test-time fine-tuning 10%, up to 36% with augmentation. Seeing the executed state is
  what counts, even when the primitives are given.
- **LOVE, arXiv 2212.04590 [part].** Many ways to cut behaviour into skills fit equally well. A cost for description length (number of steps times bits per step) picks the true one at the same likelihood; without a minimum length per skill it degenerates.
- DreamCoder (2006.08381): already in the project's notes. No published work was found that learns a codebook of shared primitives with step-by-step execution on ARC.

**What it predicts for us.** Description length only chooses among programs that ALREADY explain the data equally well. With a name available for each task, one name is the shortest description, so a length cost alone makes names stronger. It needs to charge for the book or the executor too (each code used by one task only is paid for by that task). [inference]


## 8. ARC systems that gain from synthetic or composed tasks

- **BARC, arXiv 2411.02272 [read].** The score grows with the number of generated tasks and levels off with the number of human SEEDS (100). Better descriptions: 11.1 -> 18.8% (programs), 13.5 -> 15.3% (direct answers). Up to 200,000-400,000 tasks. Same levelling off in this project, in the model without NEO parts: 2,721 tasks 33.0%, 10,000 tasks 32.25% at equal updates [ours].
- **CHARM [part].** RE-ARC examples (more pairs of the SAME 400 rules) 60.0 -> 72.5% with two answers on ARC-1. It is the largest single gain, and it adds no rule. The score can grow a lot with no change in the number of rules, that is, with better NAMES.
- **Barbadillo, ARC 2024 third place, ironbar.github.io/arc24, iteration 21 [read].** A transformation applied to outputs only (or inputs only), the same idea as OUTPUT_RULES: accuracy 5.93% without, 6.96 / 7.02 / 6.49 / 6.37% at 25 / 50 / 75 / 100%. Training loss worse, validation better. Leaderboard 14 -> 19 in one submission each. Among the four kinds,
  removing mirror and upscale hurt most; removing plain turns HELPED (6.37 -> 6.91%). He calls the scores uncertain.
- **NVARC, ARC 2025 first place [snippet].** 24% on ARC-AGI-2, about 100,000 generated puzzles, about 90% synthetic. I did not confirm whether puzzles were chained.
- **Loop-OWM, arXiv 2606.12316 [part].** On ARC-1, table entries per task beat the form that only reads demonstrations when test-time training is used. Names raise the score. 
- An ARC tech report, arXiv 2603.06590 [part]: more than 2.3 million synthetic tasks; its ablations concern search and test-time training, not the synthetic tasks.
- Not found: a controlled comparison of chained ARC tasks for a small model trained from scratch. That would be new.

**What it predicts for us.** Score and primitive codes can part ways: the strongest published gains come from more pairs per rule and from per-task memory, which favour names. Expect no automatic gain in score from better codes on KNOWN tasks. The gain should show on unseen tasks and held-out compositions. [inference]


## 9. What is contested, in one list

1. Variety or closed state? Thresholds say thousands of tasks; NLI got operations from 3-5 tasks with a closed state. I found no experiment that varies both. **This is the open question NEO can answer.**
2. Modular architecture or scale (Schug 2024 against Redhardt 2025). Agreement on connected data.
3. Memory full or race of speeds (Raventos, He against Nguyen & Reddy).
4. Small codebook good or bad (iterated learning against Chaabouni, NLI, our three sizes; Schug warns of far too large students).
5. Do correct labels help? With a program encoder or supervised steps yes (NLI on DeepCoder, Ouellette); labels alone no (COGITAO).
6. Do single operations suffice in training? Ramesh and Embed-TTT no; NLI yes, with a closed state and search.
7. Does weight decay help? It lowers the threshold in Raventos; no help in Schug.
8. Must a code look compositional to generalise? Chaabouni no; Ren yes.


## 10. The ideas on the table, seen from the literature [inference]

| Idea | Verdict | Reason |
|---|---|---|
| A. Rule variety | Strongest support, in the CONNECTED form | Attach operations to every ARC rule and vary partners. Separate one-step tasks beside ARC are the disconnected case. Vary the number of attached operations (0, 1, 2, 3), as learners fit the count they saw (96 -> 78 -> 33%) |
| B. Operation and arguments with view swap | Useful second step | Removes 11-15% of variance, not the task. Add a swap across TASKS that share the added operation |
| C. Theorizing, `executed`, length cost | `executed` supported by NLI and Ouellette; the length cost alone favours names | Close the executor's state too; add a "done" code; drop the loss that asks code 1 for the whole answer |
| D. Difficulty | Mixed | An easy start removes a plateau (Kirsch); single operations alone do not teach composing (Ramesh, Embed-TTT). Mix one- and two-part rules from the beginning |
| E. A weaker step | Supported in one precise form | Not fewer parameters but a state that cannot carry a private message |


## 11. Three strongest predictions to test

The numerical targets are guesses built on the cited effects; the directions are what the literature supports. Times come from 3.5 h for 330 epochs.

### Prediction 1. The number of PARTNERS decides, not the number of tasks
*Claim.* An operation gets a code of its own once each rule is met with at least two "endings" (nothing counts as one ending) and each operation with many rules. With one fixed ending per rule it does not. The same number of additional unrelated tasks does not do it either.
*Based on.* Schug 21-27 -> 91-96%; CHARM 0-3.7% with one partner; Embed-TTT's change at 2; CTL++; our failed run of 12-12.
*Test.* OUTPUT_RULES with the number of endings per task limited to 1, 2, 4, all, at the same total number of changed sequences; fifth run: the same number of sequences from BARC tasks instead. The held-back turns that are already built are the test set. Same runs with six free vectors.
*Expected.* Held-back / seen accuracy: below 0.2 at one ending, a jump at 2 to 4, above 0.7 with all. The same code for the same operation in different tasks: far above the 0.7-0.9% of today with 2 or more endings, unchanged with BARC. With BARC the score on unseen tasks rises all the same.
*Refuted if* one fixed ending works as well as all, or BARC alone raises the sharing of codes above k-means (1.5-1.76 times).
*Warning.* Turns on finished outputs are the easy, independent case. Chained operations that depend on the content (gravity, outline, keep one colour) are the real test.

### Prediction 2. A closed state between steps matters more than anything done to the codebook
*Claim.* If after each code the executor's state is decoded to a distribution over cell values and embedded again, with a "done" code and the loss at the end only, then order starts to matter and codes are reused. Without it even correct operation codes will not combine.
*Based on.* NLI 97 -> 1-5%; Ramesh, step by step against direct; COGITAO 0.0-0.1% with correct names; Ouellette 80 against 10%.
*Test.* First in the small world with 24 unnamed operations (cheap): closed or hidden state x single operations only, few, many compositions. I found no published experiment that fills this 2 x 3 table (section 9, item 1). Then on ARC. NEO decodes the answer token by token, so a closed state needs a grid that exists as a whole between
loop iterations, for example a copy of the input grid that is rewritten after each iteration and from which the answer is then decoded. This is a real change and changing grid sizes are the hard part [guess].
*Expected.* Closed state: composed programs work with few training compositions; shuffling costs more than half of the right answers (3 of 35 points today; 58% in the `each` form). The programmer's FIRST guess on new compositions stays poor; most of the gain shows only with a search over codes. So report both.
*Refuted if* the closed state changes neither shuffling nor held-out compositions in the small world.
*Risk.* Lower accuracy on known tasks. NLI collapsed when discreteness came too fast: anneal slowly.

### Prediction 3. Swapping views cleans the names; swapping TASKS makes operations
*Claim.* A code describes what writer and reader share. Written in one view and carried out in another it loses colour and direction and stays the task's name. Written in one task and carried out in another that has the same added operation, it can only be the operation.
*Based on.* Mu & Goodman 0.04 -> 0.59-0.66; MVP-LAM; Zhang (largest variance wins); our variance table.
*Test.* Arm a: view swap. Arm b: in sequences with an added operation, the executor on "rule B, then operation" gets its rule codes from B and its operation code from a demonstration of "rule A, then the same operation". Arm b uses the generator's knowledge that two sequences share an operation. No name of the operation is given, but it is weak supervision and must be called that.
*Expected.* Arm a: colouring and orientation explain about 0% (10 / 6 and 5% today), codes agree across colourings nearly always (72 / 82% today), the task's share of variance RISES, likeness of tasks sharing codes stays at 1.4-1.6. Arm b: the task's share of the operation step falls below 20%, and one code per operation appears.
*Refuted if* arm a alone lifts the likeness clearly above k-means at the same number of task pairs.

**Order.** 1 first (mostly built, runs on the existing code), the small-world part of 2 beside it, 3 after 1 shows whether operations appear without help. Not recommended as main levers: codebook size, weight decay, longer training on the same tasks, a length cost alone.


## 12. The single most relevant prior work

**NLI, arXiv 2604.18907 (ICLR 2026).** It asks NEO's question (a learned discrete language, no named operations, a program found by explaining the examples) and reports codes that are operations. Any paper on NEO must compare with it.

| | NLI | NEO today |
|---|---|---|
| Programmer | per pair, averaged into one program | per pair, one program each |
| Codes | 512, Gumbel-softmax, slow annealing, "skip" | 512, nearest neighbour with straight-through, no "skip" |
| State between steps | distribution over symbols, embedded again | hidden state |
| Loss | at the end | after every loop iteration |
| Test time | gradient search over the program | one pass, 80 views |
| World | sequences of 20, DeepCoder lists | ARC grids of changing size, 1,307 tasks |
| Codes are | operations | names of tasks |

What NEO can add: the first test on ARC; the crossing of variety with a closed state; arguments (NLI names these as missing); a programmer that works without search; measured sharing of codes between real tasks.
Fair comparison: the same data and network size with (a) hidden state, (b) closed state, (c) closed state plus "done" and loss at the end, each with and without search over codes. D-LPN is the published version of NEO with one-shot use of codes.
Next in line: Schug et al. 2024 (the data condition) and MVP-LAM (idea B).


## 13. Limits of these notes

- Read whole: NLI. Methods and results: those marked [read]. Several 2026 papers only in part. Downloaded but not read: 2006.08381, 2305.18378, 2307.05596, 2402.15391, 2601.10169, 2604.03340, 2202.10745, 2507.14172, 2512.06104, 2505.07859; only results sections searched: 2406.05816, 1807.04640, 2511.14761.
- Papers were read as text extracted from HTML; figures were not seen, so values shown only in plots come from the captions and the text.
- 2026 papers are mostly not peer reviewed. NLI has no independent replication that I know of.
- Nothing was measured for these notes. All project numbers are from CONTEXT.md and context.md.
- Every step from regression, arithmetic or hypernetworks to ARC is an analogy.

Texts: /tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/design/primitive/literature/papers/ (file name = arXiv number). All links are https://arxiv.org/abs/<number>.
