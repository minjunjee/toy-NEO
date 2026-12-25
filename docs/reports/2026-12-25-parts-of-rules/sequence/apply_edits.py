"""Writes the changes into b/src. Every old text has to be there exactly once."""
import sys
from pathlib import Path
B = Path(__file__).resolve().parent / "b/src"
def edit(name, *pairs):
    t = (B / name).read_text()
    for old, new in pairs:
        assert t.count(old) == 1, (name, t.count(old), old[:90])
        t = t.replace(old, new)
    (B / name).write_text(t)

edit("common.py",
("""    raise ValueError("MDLARC_NEO_BANK is a number of sequences a batch and needs a program and MDLARC_NEO_CODE_PASSES=split.")
""", """    raise ValueError("MDLARC_NEO_BANK is a number of sequences a batch and needs a program and MDLARC_NEO_CODE_PASSES=split.")
# A pair may show TWO grids and then the answer: pair["beside"], a second grid, stands before pair["input"], as in  beside SEP input SEP output END. The input keeps its place, its role and its
# number, so a pair without the second grid is read as ever. The number is how many such steps are added to every training batch (two_grids.py); 0: off, a pair with a second grid is refused.
TWO_GRIDS = int(os.environ.get("MDLARC_NEO_TWO_GRIDS", "0"))
if TWO_GRIDS < 0 or (TWO_GRIDS and CODE_PASSES != "split"):
    raise ValueError("MDLARC_NEO_TWO_GRIDS is a number of sequences a batch and needs MDLARC_NEO_CODE_PASSES=split.")
BESIDE = 1000  # added to the number of a grid that stands beside an input: grid 3 is an input, grid 1003 the one beside it
"""),
("""    for pair in pairs:
        grid = pair.get(key) or []
        for row in grid:
""", """    for pair in pairs:
        grid = [*((pair.get("beside") or ()) if key == "input" else ()), *(pair.get(key) or ())]
        for row in grid:
"""),
("""        if index < len(demonstrations) and pair.get("output") is None:
            raise ValueError("Demonstrations must have outputs.")
""", """        if index < len(demonstrations) and pair.get("output") is None:
            raise ValueError("Demonstrations must have outputs.")
        if pair.get("beside") is not None:
            if not TWO_GRIDS:
                raise ValueError("A pair with a second grid needs MDLARC_NEO_TWO_GRIDS.")
            tokens.extend(grid_to_tokens(view(pair["beside"]), IO_SEPARATOR_TOKEN_ID))
"""),
("""def compute_positions_3d(
""", """@njit
def _number_beside_numba(ids, mask, out, sep_id, end_id, beside):
    \"\"\"Sequences in which some pairs show two grids. A grid that ends in a separator, before one that does too, stands beside it: it gets the number of that one plus `beside`,
    and the grids after it are counted as if it were not there. An ordinary pair ends  input SEP output END, so nothing in it changes.\"\"\"
    B, S = ids.shape
    for b in range(B):
        stands = np.zeros(S, dtype=np.bool_)
        this, following = -1, -1                    # what the grid of token t ends in, and the grid after it
        for t in range(S - 1, -1, -1):
            if mask[b, t] and out[b, t, 2] > 0:
                if ids[b, t] == sep_id or ids[b, t] == end_id:
                    this, following = ids[b, t], this
                stands[t] = this == sep_id and following == sep_id
        passed = 0
        for t in range(S):
            if mask[b, t] and out[b, t, 2] > 0:
                out[b, t, 2] += (beside if stands[t] else 0) - passed
                if stands[t] and ids[b, t] == sep_id:
                    passed += 1


def compute_positions_3d(
"""),
("""        NEXT_LINE_TOKEN_ID,
    )

    return torch.from_numpy(pos_np)""", """        NEXT_LINE_TOKEN_ID,
    )
    if TWO_GRIDS:
        _number_beside_numba(ids_np, mask_np, pos_np, IO_SEPARATOR_TOKEN_ID, END_PAIR_TOKEN_ID, BESIDE)

    return torch.from_numpy(pos_np)"""),
("""    bank = 0  # questions about one operation added to every training batch (bank_practice.py); build.py sets it for training only
""", """    bank = 0  # questions about one operation added to every training batch (bank_practice.py); build.py sets it for training only
    two_grids = 0  # steps that read two grids, added to every training batch (two_grids.py); build.py sets it for training only
"""),
("""            ids[(positions[..., 2] == 2 * slot + 1) | (positions[..., 2] == 2 * slot + 2)] = assignment[pair]
""", """            ids[(positions[..., 2] % BESIDE == 2 * slot + 1) | (positions[..., 2] == 2 * slot + 2)] = assignment[pair]
"""),
("""    if getattr(dataset, "bank", 0):                                                    # each in the colours and orientation of one sequence of the batch
        from bank_practice import sequence
        for example, view in zip(batch[: dataset.bank], views):
            tokens, sep_index = sequence(dataset, example, *view)
""", """    added = []                                                                         # each in the colours and orientation of one sequence of the batch
    if getattr(dataset, "bank", 0):
        from bank_practice import sequence
        added += [(sequence, example, view) for example, view in zip(batch[: dataset.bank], views)]
    if getattr(dataset, "two_grids", 0):
        from two_grids import sequence as step
        added += [(step, example, view) for example, view in zip(batch[: dataset.two_grids], views)]
    if added:
        for make, example, view in added:
            tokens, sep_index = make(dataset, example, *view)
"""),
)
edit("common.py",
("""    rows, cols = grid_dims(pair["input"])
    out_rows, out_cols = grid_dims(pair.get("output"))
""", """    rows, cols = map(max, grid_dims(pair["input"]), grid_dims(pair.get("beside")))
    out_rows, out_cols = grid_dims(pair.get("output"))
"""),
)
edit("spliced_programs.py",
("            return op, dict(target, input=target[\"output\"], output=after), None, True\n", "            return op, dict(target, beside=None, input=target[\"output\"], output=after), None, True\n"),
)
edit("group_attention.py",
("from common import DEMO_READS, END_PAIR_TOKEN_ID, START_TOKEN_ID\n", "from common import BESIDE, DEMO_READS, END_PAIR_TOKEN_ID, START_TOKEN_ID, TWO_GRIDS\n"),
("""    data/streaming state; only the positions passed to RoPE use fixed roles.
    \"\"\"
    z = positions[..., 2]
""", """    data/streaming state; only the positions passed to RoPE use fixed roles.
    A grid that stands beside an input has the input's role plus 4: 5 in a demo, 7 in the
    target, so that both lie equally far from the grids of their own pair.
    \"\"\"
    z = positions[..., 2]
    beside = z >= BESIDE
    if TWO_GRIDS:
        z = z.remainder(BESIDE)
"""),
("""    roles = torch.where(z > 0, roles, 0)
""", """    roles = torch.where(z > 0, roles, 0)
    if TWO_GRIDS:
        roles = torch.where(beside, roles + 4, roles)
"""),
)
edit("target_demo_attention.py",
("from common import CODE, CROSS_KEYS, CROSS_TAIL, END_PAIR_TOKEN_ID, START_TOKEN_ID\n", "from common import CODE, CROSS_KEYS, CROSS_TAIL, END_PAIR_TOKEN_ID, START_TOKEN_ID, TWO_GRIDS\n"),
("""    demo_keys = (roles == 1) | (roles == 2)
""", """    demo_keys = (roles == 1) | (roles == 2)
    if TWO_GRIDS:
        demo_keys = demo_keys | (roles == 5)
"""),
)
edit("tinytransformer.py",
("    START_TOKEN_ID,\n    VOCAB_SIZE,\n", "    START_TOKEN_ID,\n    TWO_GRIDS,\n    VOCAB_SIZE,\n"),
("""            raise ValueError("Split target/demo attention requires attention_pattern='pair_group'.")
""", """            raise ValueError("Split target/demo attention requires attention_pattern='pair_group'.")
        if TWO_GRIDS and self.attention_pattern != "pair_group":
            raise ValueError("MDLARC_NEO_TWO_GRIDS requires attention_pattern='pair_group'.")
"""),
("""        # Dense contexts use z=1..6; pair-group uses fixed roles z=1..4.
""", """        # Dense contexts use z=1..6; pair-group uses fixed roles z=1..4, and 5 and 7 for a grid beside an input.
"""),
("        self.max_z = 7\n", "        self.max_z = 8 if TWO_GRIDS else 7\n"),
)
edit("evaluate.py",
("from common import (\n    CROSS_KEYS,\n", "from common import (\n    BESIDE,\n    CROSS_KEYS,\n"),
("        z = prompt_positions[..., 2]\n        demo_mask", "        z = prompt_positions[..., 2] % BESIDE                   # a grid beside an input belongs where the input does\n        demo_mask"),
("""        target_input = target_pairs[example.pair_index]["input"]
""", """        target_input = target_pairs[example.pair_index]["input"]
        target = {key: target_pairs[example.pair_index][key] for key in ("beside", "input") if key in target_pairs[example.pair_index]}
"""),
("""                {"input": target_input},
                schedule_item.dihedral_index,""", """                target,
                schedule_item.dihedral_index,"""),
)
edit("context_palette.py",
("""def grid_colors(grid):
    return {int(color) for row in grid for color in row if 0 <= int(color) < 10}
""", """def grid_colors(grid):
    return {int(color) for row in grid for color in row if 0 <= int(color) < 10}


def input_colors(pair):
    \"\"\"Of everything the answer is made from: the input and, if there is one, the grid beside it.\"\"\"
    return grid_colors(pair['input']) | grid_colors(pair.get('beside') or ())
"""),
("    pair_colors = [grid_colors(p['input']) | grid_colors(p['output']) for p in pairs]\n", "    pair_colors = [input_colors(p) | grid_colors(p['output']) for p in pairs]\n"),
("    target_colors = grid_colors(targets[example.pair_index]['input'])\n", "    target_colors = input_colors(targets[example.pair_index])\n"),
("        visible = grid_colors(target['input'])\n", "        visible = input_colors(target)\n"),
("            visible |= grid_colors(pairs[index]['input']) | grid_colors(pairs[index]['output'])\n", "            visible |= input_colors(pairs[index]) | grid_colors(pairs[index]['output'])\n"),
)
edit("build.py",
("    OUTPUT_RULES,\n    BANK,\n", "    OUTPUT_RULES,\n    BANK,\n    TWO_GRIDS,\n"),
("""            if not is_eval and BANK:
""", """            if not is_eval and checkpoint is not None and get_checkpoint_mode(args) == "resume":
                from two_grids import recorded as steps
                if checkpoint.get("two_grids") != steps(TWO_GRIDS):
                    raise ValueError(f"The checkpoint was trained with steps on two grids {checkpoint.get('two_grids')}, this run asks for {steps(TWO_GRIDS)}; set MDLARC_NEO_TWO_GRIDS as it was.")
            if not is_eval and TWO_GRIDS:
                from two_grids import steps
                steps()
                dataset.two_grids = TWO_GRIDS
                print(f"Two grids: {TWO_GRIDS} steps that read a second grid beside the input are added to every training batch (two_grids.py).")
            if not is_eval and BANK:
"""),
)
edit("train.py",
("""        checkpoint["bank"] = practised(dataset.bank)
""", """        checkpoint["bank"] = practised(dataset.bank)
    if getattr(dataset, "two_grids", 0):
        from two_grids import recorded as steps
        checkpoint["two_grids"] = steps(dataset.two_grids)
"""),
)
print("written")
