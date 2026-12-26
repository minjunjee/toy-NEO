# Interface of the two closed steps (written 2026-12-26, by the agent that builds the training)

Code: `build/tree/src/list_steps.py`, `changed.py`, `paste.py`. Changes to this file after 12:40 KST are listed at the end.

## Before anything is imported
The switches of the run must be in the environment before `common`/`tinytransformer` are imported, as everywhere in this tree:
`os.environ.update(json.load(open(f"{run}/specs/neo/{name}.environment.json")))`, `sys.path.insert(0, f"{run}/src")`.
`MDLARC_NEO_LISTS=0` or unset: `model.lists is None`, no list_steps module anywhere, the checkpoint has no `lists.*` tensors.

## In the checkpoint
- `checkpoint["model_state"]` holds the module's tensors beside those of the network, names `lists.*`:
  `lists.codes (2, 256, 32)`, `lists.read (2, 384, 32)`, `lists.write (2, 32, 384)`, `lists.ink (384)`, `lists.copy ()`, `lists.mark.*`, `lists.guess.*`, `lists.cell.*`, buffers `lists.centre (2, 32)`, `lists.use (2, 256)`, `lists.seen ()`.
- `checkpoint["lists"]` = `{"questions", "tasks", "arc", "index", "paste", "half", "weight", "cut", "start", "form"}`. `half` (0 or 1) says how the first code is read. A run is refused when this differs from its switches.

## High level: grids in, grids out (what the search and the marks need)
```python
import list_steps
L = list_steps.load(path, device="cuda")      # L.model (TinyTransformer, eval, full precision), L.steps (= L.model.lists), L.half (0 | 1)
L = list_steps.Lists(model, half=None)        # the same around a model that is loaded already (half precision is allowed); half=None: from MDLARC_NEO_LISTS_HALF

ok     = list_steps.fits(pairs)               # one task's [(x, y), ...]: every pair keeps its size and the fixed rule marks some things, not all. Only such demonstrations may be read by a list
codes  = L.read(tasks)                        # tasks: B lists of (x, y) numpy grids -> LongTensor (B, 2) on the device: [:, 0] which, [:, 1] do, each 0..255. half=1: the marks for the reader come from changed(x, y) inside
v      = L.vectors(tasks)                     # (B, 2, 32), length 1: what the nearest code is taken of

b      = L.asked(pictures, shown=None)        # pictures: Q numpy grids -> a batch on the device, to be used again for every code tried
z      = L.step1(which, b)                    # which: LongTensor (Q,) or an int -> (cells,) float: above 0 = marked
o      = L.step2(do, b, marks)                # do: (Q,) or an int, marks: (cells,) bool -> (cells, 10) float: the new colour is o.argmax(-1)
L.grids(b, flat)                              # (cells,) tensor -> Q numpy grids (bool stays bool)
L.flat(b, grids)                              # Q numpy grids of the pictures' sizes -> (cells,) tensor in the order of the cells
b["x"] (cells,) colours of the pictures; b["seq"] (cells,) which picture a cell is of; b["many"] (Q,) cells of a picture
L.per(b, c)                                   # (cells,) -> (Q,) sums over the cells of each picture
```
`marks = L.step1(w, b) > 0`; `answer = L.grids(b, L.step2(d, b, marks).argmax(-1))`. Everything here runs without gradient, in eval mode, under bfloat16 autocast on the card (as in training).

`shown`: a step sees no demonstration, but it has ONE end token a demonstration (all with the same code), and an end token stands where the demonstration's answer ended. So the number of
demonstrations and the sizes of their answers reach the step. `shown` = one list a question of (h, w) of the demonstrations' answers. In training there are 2 or 3. `None` = three ends of the picture's own size.
For a task use its real demonstrations, at most 3 of them for the ends (all of them may be read for the codes: `read` averages over the pairs, any number from 1).

## Token order, sizes
- colours 0..9 are tokens 0..9; 10 START, 11 next line, 12 the separator after an input, 13 the end of a pair (names in common.py).
- read: `[START, x1, SEP, y1, END, x2, ...]`, every pair runs alone; the state of its END after all 28 layer applications is what is read. half=1: the first code is read from the same sequence with y replaced by "the marked things alone": x on marked cells, the commonest colour of x elsewhere; the second code from the whole pair.
- a step: `[START, one END a demonstration (the code), the picture row by row with a next-line token between rows, SEP]`; the cells of the flat tensors are the picture's cells row by row, question after question; no line ends.
- width 384, codes 32 long, 256 codes at each of the 2 places, two separate books, 6 loop iterations x 4 layers + 4 = 28 layer applications a step.
- the ground of a grid is its commonest colour (`np.bincount(x.ravel(), minlength=10).argmax()`), things are cells of one colour that touch by a side.

## Low level (what training uses; the same functions stand under the high level)
`Steps.read_pairs(model, b, guess=True, spare=0)` -> vectors, correction of the guess; `Steps.step(model, b, e, place, marks=None, x=None, spare=0)` -> states (cells, 384), with `e` (questions, 2, 32);
`Steps.marked(h)` -> (cells,); `Steps.paint(h, x)` -> (cells, 10); `Steps.looked_up(codes)` (questions, 2) -> (questions, 2, 32): as `read`, `step`, `paint` in final/arc/trial.py. `spare` (a number of layer applications computed again in the backward pass) only saves memory in training.
`changed.changed(x, y)` -> bool grid or None; `changed.things(x, ground)`; `paste.edited(x, y, marks, other, rng, twin, foreign)` as in final/arc.

## Changes after 12:40 KST (nothing of the above is taken back)
- `checkpoint["lists"]` also has `"begun"`: the epoch after which the steps joined the training (200). `checkpoint["lists_started"]` = `{"file", "epoch", "global_step"}`, the checkpoint the run began from.
- `Lists(model, half=None)`: `None` takes what the module was built with (the switch); `load(path)` takes it from the checkpoint. The checkpoint's word counts.
- The launcher unsets every `MDLARC_NEO_*` of the shell and `mdlarc_neo_lists.py` refuses switches it does not know, so further switches of the search (`MDLARC_NEO_LISTS_VIEWS` and so on) are at their defaults in the run.
- After every change in `tree/src`: `tests/make_patch.sh`, or the launcher uses the old code.

## Changes after 18:00 KST (repairs)
- `checkpoint["lists"]` also has `"cut"`: the length to which the gradient of the steps' questions in the network is cut (`MDLARC_NEO_LISTS_CUT`, 0.15). `list_tasks.Listed.update` has to come first in an update.
- `list_steps.PARTS` has three more figures at its end: `other_which`, `other_do` (tasks that took another task's code) and `tried` (tasks that were given a try).
- `Steps.nearest` works in full precision also under autocast, so training and `read` name the same code.
