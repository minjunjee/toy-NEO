# Judging the pressure findings and designs (24 December)

[M] = I ran or recounted it today. [R] = read in project files. [G] = my guess.
"Turn" = rotation or flip. "Exchange" = two colours swapped. "Never met" = a task and an operation that no training sequence had together. "Side by side" = all six codes of the task and all six of the operation are handed over (the ARC run `spliced_off`). "Lending" = only one or two codes of the operation are put into the task's program.
I tried to break each item. No item fell as a whole. Several of their claims did.

## 1. Verdicts

| Item | Verdict | Main reason |
|---|---|---|
| Finding `fit`: why lending fails on ARC | stands with a limit | Every number recounts exactly. Its line on exchanges is out of date, its cause and cure are weak |
| Finding `tried`: table of pressures | stands with a limit | The lines I opened match. "Lending is open" is out of date: it failed, the control passed |
| Design `tasks`: lend two codes, practise | stands with a limit | Practice and more joined questions do the work. The two places are not needed for it |
| Design `price`: conditional price | stands with a limit | Holds in a second world. It packs an operation into one code. It does not make it carry |
| Design `transitions`: stream of fresh pairs | stands with a limit, do not start now | Its numbers hold, also on a second ARC seed. Its deciding mark rests on 5 tasks, one small leak, a longer run already answers most of it |

**What I would run first [G]:** the data of the `tasks` design, but side by side (`SPLICED_PLACE=off`). It is the design's own partner run. Reasons in section 4.

## 2. New evidence that no design had seen: second ARC seed of the side by side run

Read from the project's files, finished today [R].

| strictly never met | seed 42 | seed 43 |
|---|---|---|
| exchanges, fixed codes (another's codes) | 61.5 (0.0) | 51.8 (0.0) |
| turns, fixed codes (another's codes) | 15.1 | 16.9 (0.9) |
| put another exchange's code at place 6 only: own answer / the other's | 0.9 / 60.0 | 1.1 / 19.3 |
| the same, but wherever that code stands in the program | 0.0 / 70.7 | 4.6 / 46.1 |
| last step of ARC's own longer rules changed | 3 of 36 | 0 of 37 |

- Exchanges do carry on ARC, without lending and without any new pressure. Two seeds of two.
- One code nearly decides which exchange is made, in both seeds. But "the code at PLACE 6 alone decides" holds in one seed only.
- Turns do not carry. ARC's own rules do not come apart.
- The marks "exchanges at least 47%" (`tasks`, `transitions`) and "at least 50%" (`price`) lie just below the lower seed. A single run can miss them by luck.

## 3. The two findings

**`fit`: stands with a limit.** I recounted its tables from the raw answers and got every number, for example epoch 330: turns 22.0, exchanges 6.9, own code minus another's +19.5 [16.0, 23.0] for turns and +0.6 [0.0, 1.3] for exchanges [M]. The questions come from demonstration pairs, so no evaluation answer leaks.
- Falls: "exchanges: not shown, so do not claim it" as a statement about the network. The side by side run shows it in two seeds [R].
- Weak: "ask operations alone only from what is lent". In the small world that did not help (80 / 83 against 92 / 77) [R].
- Its own test against the "wrong place" cause (exchange code read in iteration 6: 8.4 against 8.8 for a wrong code) was too short to decide. Exchanges alone were right in only 26% from that code [R].

**`tried`: stands with a limit.** I opened about 30 of the cited lines. All matched, among them the length price that worked backwards [M].
- Out of date: lending was marked "open, not before epoch 250". At epoch 330 it gave 11.4% for turns and 1.2% for exchanges [R].
- "Idea" against "test" is the author's judgement, as it says. Most ARC rows are one seed.
- Still the best supported line for ARC's own rules: nothing yet forces a rule itself to come apart.

## 4. Design `tasks` (first and last code lent, practice)

Its table matches its logs. Practice and lent grids come from known tasks only, so I found no leak in the patch [M].

I ran what was missing: the same data and the same order, 10,000 updates [M unless marked]. Never met, turns / exchanges:

| arm | seeds | turns | exchanges | own rules right |
|---|---|---|---|---|
| the design, two codes [R] | 0, 1, 2 | 84, 91, 86 | 89, 91, 87 | 69 to 80 |
| **one code, first place** | 0, 1 | 88, 92 | 81, 80 | 74 to 83 |
| one code, first place, no practice first | 0 [R], 1 | 92, 91 | 88, 87 | 79 to 85 |
| **side by side** | 0, 1 | 91, 96 | 96, 94 | 78 to 82 |

The design also holds in a second world (other tasks, other pairs kept back), one seed: turns 85, exchanges 87, a wrong code 0 to 2, own rules 72 to 78 [M].

- **Not told in the design:** the arm "one code, first place, same data" was in its own logs (`p_apart50_x_s0`: 92 / 88, own rules 85 / 82) and is missing from its table. So "wrong place" is not shown to be the cause. Four times the joined questions mends exchanges in first place too. The second place adds 4 to 11 points for exchanges, and own rules come out 0 to 6 points lower (four paired runs).
- Lending adds nothing to carrying. Side by side is as good or better. What lending adds is that one code does it: side by side, one code alone gives 0 to 1% for exchanges here. On ARC one code nearly decides already (section 2).
- Its three seeds share one world: same tasks, same pairs kept back. My run in a second world closes that gap for the design, not for the other arms.

**A harder world.** The small world gives endless fresh grids for every task. ARC's base setting has about 4 pairs a task. With 4 fixed pairs a task, asked on those pairs [M]:

| arm, 4 pairs a task | turns, seed 0 / 1 | exchanges, seed 0 / 1 |
|---|---|---|
| two codes | 83 / 26 | 96 / 94 |
| first place | 10 / not run | 77 / not run |
| side by side | 44 / 99 | 90 / 100 |

Exchanges survive. Turns become luck in every form, with practice first too. "Practice first removed the bad luck in three of three seeds" holds only with endless fresh grids. So for ARC's base setting I would not count on the 40% mark for turns [G].

**Limits it states itself, confirmed:** own rules stay names (0 to 6%), and tasks are random maps.
**Change before a run:** mark 2 (one code keeps 80%) should be counted by code wherever it stands, not by place. By place, the side by side run would pass it in seed 42 (53.1 of 63.3) and fail in seed 43 (20.9 of 51.2) [R].

## 5. Design `price` (what a task needs beyond its relative)

Table 1 recounts from the logs. I trained control and price in a second world (other tasks, other pairs kept back): one code gives the never met answer in **62.6 with the price, 1.5 without** (one seed) [M]. So the effect is not one lucky world.

**What falls: "and yet no code carries anything" about the control.** That was asked in a form the control never trained on. Asked side by side, as trained [M]:

| never met | control | with price |
|---|---|---|
| whole program beside, world 1, seeds 1 / 2 | 66.2 / 67.4 | 65.8 / 66.7 |
| the same, second world | 48.5 | 57.2 |
| the same, larger world | 44.6 / 59.2 | 50.0 / 53.7 |
| one code beside, world 1 | 0.1 / 0.3 | 55.1 / 57.0 |
| one code beside, larger world | 12.8 / 9.2 | 39.2 / 37.6 |

- The price does not clearly add carrying: the differences run from -6 to +9 points. It moves the operation into one code. That is the user's first goal, but not a cure for turns.
- The gain shrinks with size: 62% with 40 tasks, 9 / 13% with 100. ARC has 1,307 [R].
- The price tells the model a good deal: which reading is the relative, and the code of the operation alone as a target. This is declared, but it is close to teaching the answer "write that code there". A pass shows that the network can be taught this, not that it finds it.
- Mark 1 (at most 2.0 of 6 places change) has a baseline the design does not mention: two unchanged pairs of one task already differ in 2.0 to 2.4 of 6 places (`arc_base.py`) [R]. The mark compares the same pair, so it is still usable.
- Its missing control (the first change without the price) must run together with it, not after.

## 6. Design `transitions` (no pair returns)

- All table numbers come out of its result files [M].
- Its best finding holds on a second ARC seed that it had not seen [M]. Never met exchanges work on stored pairs 67.3, on new grids 47.9, difference -19.4 [-29.1, -10.7] (first seed 68.0, 54.9). Turns 27.1 and 16.0 (24.2, 14.0). So stored pairs are not what blocks sharing.
- **Small leak, must be closed.** The size and colour filter compares made grids with ALL own pairs, also the held-out official test pair. 916 of 9,212 sample grids in 161 tasks passed only because they resemble that pair [M]. This flatters mark 4 (held-out originals). Drop the last pair before making the pools. No score on evaluation tasks is touched.
- **Mark 2 cannot decide.** "3 of 36" is 36 questions in 5 tasks [R]. 20% against 5% cannot be told apart with 5 tasks. "Under 20% refutes the idea" should go.
- The partner run differs in several things at once: fresh pairs, originals never asked, operations on 391 instead of 907 tasks, other tasks at 69%.
- In its small world the column "4 pairs return" was counted on own pairs, the stream column on new grids. The text does not say so. The stream arm gives the same on own pairs, so the conclusion holds [M].
- `neo_on_arc_rearc_spliced_off_s42` is running and answers marks 1 to 3. The design says wait, and that is right.

## 7. What follows

1. **Carrying comes from the data**: operation shown apart, joined rule never on the demonstrations, enough practice. Not from where a code is put, and not from a price. Measured in the small worlds, and on ARC for exchanges. The project's run without a codebook on the same data (`..._spliced_off_vectors_s42`, running) tests this directly [R].
2. First ARC run [G]: `SPLICED=0.5, SPLICED_KINDS=8,0,0, SPLICED_FROM=66, PRACTICE=0.5, PRACTICE_WEIGHT=4, SPLICED_PLACE=off`. It asks one question: does practice make turns carry. Compare with the two finished seeds (15.1 and 16.9%). Plan two seeds, because turns were luck in the small world with 4 pairs a task. Its price: nothing forces an operation into one code. If that is wanted from the start, one code in first place with the same data is the simpler lending form.
3. Then the price, if an operation must be ONE code. The user's own remark that the unit may be larger than one code makes this less urgent [G].
4. **None of the three takes ARC's own rules apart**, and none promises a higher score. 0 to 9% in every small world, 3 of 36 and 0 of 37 on ARC. The pressure still missing is one on the rules themselves: parts of real rules with several partners. That needs the hand-written programs as data, so ask the user.

## 8. Limits of this judging

- My reruns: one or two seeds an arm, small worlds only, plus one reading of a finished ARC checkpoint. No ARC training was run.
- Not run: the price in a world larger than 100 tasks, and the first place arm with 4 pairs on a second seed.
- About 30 cited lines of `tried` were opened, not all. Its papers were not checked.
- Settings copied from the designs. I did not tune the side by side arm, so it may be better than shown.

Files: `tw/` (tasks world, `sum.py` prints all runs, `out/`), `pr/` (price world, `beside.py`), `st/` (`leak.py`, `strict_off_s43.log`), `ft/recount.py`.
