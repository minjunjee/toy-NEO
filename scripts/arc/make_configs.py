#!/usr/bin/env python3
"""Write the run configs under configs/arc/. One yaml per run.

    python scripts/arc/make_configs.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "configs" / "arc"
DATA = "data/arc"
TASKS = {16: 203, 30: 400}          # tasks of the re-ARC train file at each canvas size (scripts/arc/prepare_arc.py)


class Flow(yaml.SafeDumper):
    pass


def run(size: int, steps: int, seed: int = 0, batch: int = 64, pairs: int = 4, code_dim: int = 64, table: bool = False, loops: int = 1,
        executor: tuple[int, int] = (256, 6), programmer: tuple[int, int] = (256, 4), color_perms: int = 8, symmetries: int = 8,
        lr: float = 3.0e-4, tie_weight: float = 1.0, table_share: float = 0.5, table_lr_scale: float = 1.0, pad_weight: float = 1.0,
        tie_programmer: float | None = None, evals_every: int | None = None, final_fit: int = 100, final_votes: int = 8, workers: int = 4,
        init_from: str | None = None, ckpt_every: int | None = None, plain_share: float = 0.0, code_tokens: int = 1, map_dim: int = 0,
        program_length: int = 1, tie_table: float | None = None, loop_detach: bool | None = None, loop_gate: bool = False,
        scale_max: int = 1, shift: bool = False) -> dict:
    """NEO on re-ARC episodes at one canvas size. `batch` counts episodes; an episode is `pairs` pairs of one task variant."""

    every = evals_every or max(steps // 10, 1)
    files = {"heldout": f"{DATA}/rearc_heldout_{size}.npz", "evaluation": f"{DATA}/arc_evaluation_{size}.npz", "training": f"{DATA}/arc_training_{size}.npz"}
    width = lambda d, layers: {"d_model": d, "num_heads": 8, "d_ff": 4 * d, "num_layers": layers, "dropout": 0.0}  # noqa: E731
    evals = [{"type": "arc_tasks", "name": "during", "every": every, "split": split, "batch_size": 256, "table": table} for split in files]
    reader = {"type": "token_pair_transformer", "state_dim": 128, "action_dim": code_dim * program_length, "grid_dim": size, "layer_norm_eps": 1.0e-6, **width(*programmer)}
    runner = {"type": "adaln_transformer", "state_dim": 128, "cond_dim": code_dim, "grid_dim": size, **width(*executor)}
    if code_tokens > 1:                # the code is several vectors that the executor reads as tokens
        reader = {**reader, "type": "token_pair_queries", "action_dim": code_dim // code_tokens, "num_queries": code_tokens}
        runner = {**runner, "type": "token_context_transformer", "cond_dim": code_dim // code_tokens, "num_code_tokens": code_tokens}
    if map_dim:                        # the code is the vector plus a map of one small vector per cell, read by attention
        reader = {**reader, "type": "token_pair_map", "map_dim": map_dim}
        runner = {**runner, "type": "adaln_map_transformer", "map_dim": map_dim}
    evals += [{"type": "arc_tasks", "name": "final", "every": steps, "split": split, "batch_size": 256, "table": table, "fit_steps": final_fit,
               "fit_lr": 0.05, "fit_report": [10, 30], "votes": final_votes} for split in files]
    return {
        "data": {"type": "arc_tasks", "train": f"{DATA}/rearc_train_{size}.npz", "evals": files, "pairs": pairs, "color_perms": color_perms, "symmetries": symmetries, "seed": 0,
                 **({"plain_share": plain_share} if plain_share else {}), **({"scale_max": scale_max} if scale_max > 1 else {}), **({"shift": True} if shift else {})},
        "model": {"type": "neo_arc", "encoder": {"type": "token_embed", "vocab": 11, "d_model": 128},
                  "decoder": {"type": "linear_head", "d_model": 128, "vocab": 11, "layer_norm_eps": 1.0e-6, "spatial": [size, size]},
                  "programmer": reader, "executor": runner,
                  "code_dim": code_dim * program_length + size * size * map_dim, "tasks": TASKS[size] if table else 0, "variants": color_perms * symmetries, "table_share": table_share, "loops": loops,
                  **({} if tie_programmer is None else {"tie_programmer": tie_programmer}), **({"code_tokens": code_tokens} if code_tokens > 1 else {}),
                  **({"program_length": program_length} if program_length > 1 else {}), **({} if tie_table is None else {"tie_table": tie_table}),
                  **({} if loop_detach is None else {"loop_detach": loop_detach}), **({"loop_gate": True} if loop_gate else {})},
        "method": {"type": "neo_arc", "lr": lr, "weight_decay": 0.01, "warmup_ratio": 0.02, "min_lr_ratio": 0.1, "grad_clip": 1.0, "total_steps": steps,
                   "tie_weight": tie_weight, "table_lr_scale": table_lr_scale, "pad_weight": pad_weight},
        "evals": evals,
        "train": {"steps": steps, "batch_size": batch, "seed": seed, "precision": "bf16", "ckpt_every": ckpt_every or steps, "log_every": 50, "num_workers": workers,
                  "init_from": init_from, "wandb_project": "toy-neo", "wandb_mode": "disabled", "compile": "parts"},
    }


def sleep(base: dict, start: str, new: str, steps: int, lr: float = 1.0e-4, new_share: float = 0.5, every: int | None = None, fit: int = 30, votes: int = 8,
          given: int = 0, table_share: float = 0.5, tie_weight: float = 0.0, table_lr_scale: float = 10.0, final_fit: int = 100) -> dict:
    """A sleep of a trained run: all parts train on the demonstration pairs of new tasks (`new`, written by
    scripts/arc/sleep_data.py) mixed with replayed episodes of the run's own train file. By default new tasks have no
    name: their code comes from their pairs alone. With `given` (the number of new tasks) every new task and view owns a
    code in the table, started from what the frozen model reads (`start` is then a checkpoint from scripts/arc/grow_table.py),
    and `table_share` of the new episodes are executed with it; the replayed tasks are then the ones without a name."""

    config = {key: dict(value) if isinstance(value, dict) else value for key, value in base.items()}
    old = base["data"]["train"]
    config["data"] = {**base["data"], "train": [new, old] if new_share < 1 else [new], "shares": [new_share, 1 - new_share] if new_share < 1 else [1.0],
                      "named": [bool(given), not given] if new_share < 1 else [bool(given)]}
    config["method"] = {**base["method"], "lr": lr, "total_steps": steps, "warmup_ratio": 0.05}
    if given:
        config["model"] = {**base["model"], "tasks": given, "table_share": table_share}
        config["method"] = {**config["method"], "tie_weight": tie_weight, "table_lr_scale": table_lr_scale}
    every = every or max(steps // 8, 1)
    splits = base["data"]["evals"]
    table = lambda split: {"table": True, "table_tasks": "same"} if given and split == "evaluation" else {"table": bool(base["model"]["tasks"]) and not given}  # noqa: E731
    config["evals"] = [{"type": "arc_tasks", "name": "during", "every": every, "split": split, "batch_size": 256, **table(split),
                        **({"fit_steps": fit, "fit_lr": 0.05} if split == "evaluation" and fit else {})} for split in splits]
    many = lambda split: bool(given) and split == "evaluation"  # noqa: E731  every view of the table is voted, with a shorter fit
    config["evals"] += [{"type": "arc_tasks", "name": "final", "every": steps, "split": split, "batch_size": 256, **table(split), "fit_steps": 30 if many(split) else final_fit,
                         "fit_lr": 0.05, "fit_report": [10] if many(split) or final_fit <= 30 else [10, 30], "votes": base["model"]["variants"] if many(split) else votes}
                        for split in splits]
    config["train"] = {**base["train"], "steps": steps, "ckpt_every": steps, "init_from": start}
    return config


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    configs: dict[str, dict] = {}
    # the cheap proxy: 16x16 canvas, the 203 tasks with enough examples that fit it
    proxy = dict(size=16, steps=20000)
    configs["arc16_programmer_s0"] = run(**proxy)
    configs["arc16_table_s0"] = run(**proxy, table=True)
    configs["arc16_programmer_loops3_s0"] = run(**proxy, loops=3)
    configs["arc16_programmer_code256_s0"] = run(**proxy, code_dim=256)
    configs["arc16_programmer_plain_views_s0"] = run(**proxy, color_perms=1, symmetries=1)
    configs["arc16_programmer_deep_s0"] = run(**proxy, executor=(384, 8))
    # second batch: the table only follows the programmer's codes; three times the steps; sleeps on the evaluation tasks' pairs
    configs["arc16_table_follows_s0"] = run(**proxy, table=True, tie_programmer=0.0)
    configs["arc16_programmer_60k_s0"] = run(size=16, steps=60000)
    configs["arc16_programmer_lr1e3_s0"] = run(**proxy, lr=1.0e-3)
    configs["arc16_programmer_colors512_s0"] = run(**proxy, color_perms=512)
    configs["arc16_programmer_half_plain_s0"] = run(**proxy, plain_share=0.5)
    start, new = "runs/arc16_programmer_s0/ckpt/step-020000.pt", f"{DATA}/sleep_evaluation_16.npz"
    configs["arc16_sleep_replay_s0"] = sleep(configs["arc16_programmer_s0"], start, new, steps=4000)
    configs["arc16_sleep_alone_s0"] = sleep(configs["arc16_programmer_s0"], start, new, steps=4000, new_share=1.0)
    configs["arc16_sleep_replay_lr3_s0"] = sleep(configs["arc16_programmer_s0"], start, new, steps=4000, lr=3.0e-4)
    # third batch, all with the code of 256 dims: the 30x30 run's model at proxy size, a longer code, a larger programmer, more pairs
    wide = dict(size=16, steps=20000, code_dim=256)
    configs["arc16_code256_deep_s0"] = run(**wide, executor=(384, 8))
    configs["arc16_code1024_s0"] = run(size=16, steps=20000, code_dim=1024)
    configs["arc16_code256_reader_s0"] = run(**wide, programmer=(384, 6))
    configs["arc16_code256_pairs6_s0"] = run(**wide, pairs=6)
    configs["arc16_code256_half_plain_s0"] = run(**wide, plain_share=0.5)
    # the code as 16 vectors of 64 numbers that the executor reads by attention; against one vector of 1024 (arc16_code1024_s0)
    configs["arc16_tokens16_s0"] = run(size=16, steps=20000, code_dim=1024, code_tokens=16)
    configs["arc16_tokens16_deep_s0"] = run(size=16, steps=20000, code_dim=1024, code_tokens=16, executor=(384, 8))
    # the code as a 256-dim vector plus a map of 32 numbers per cell that the executor reads by attention; against arc16_programmer_code256_s0
    configs["arc16_map_s0"] = run(size=16, steps=20000, code_dim=256, map_dim=32)
    configs["arc16_map_deep_s0"] = run(size=16, steps=20000, code_dim=256, map_dim=32, executor=(384, 8))
    # a program of three codes: the executor is applied three times, once per code, each on the state the last step left; all else as arc16_programmer_code256_s0
    configs["arc16_program3_s0"] = run(size=16, steps=20000, code_dim=256, program_length=3)
    # given codes done right: every training task owns a free code in the table and the executor learns from those alone, on the tasks as given
    # (no symmetries or colour permutations, as VARC trains offline); the programmer only imitates the table. Against arc16_programmer_plain_views_s0.
    configs["arc16_given_plain_s0"] = run(size=16, steps=20000, code_dim=256, table=True, table_share=1.0, tie_table=0.0, tie_weight=0.02, table_lr_scale=10.0, color_perms=1, symmetries=1)
    configs["arc16_given_plain_deep_s0"] = run(size=16, steps=20000, code_dim=256, table=True, table_share=1.0, tie_table=0.0, tie_weight=0.02, table_lr_scale=10.0, color_perms=1, symmetries=1,
                                               executor=(384, 8))
    # the same given codes with the 64 views: every task and view owns a code
    configs["arc16_given_views_s0"] = run(size=16, steps=20000, code_dim=256, table=True, table_share=1.0, tie_table=0.0, tie_weight=0.02, table_lr_scale=10.0)
    # the executor refining its answer three times with the same code, the gradient flowing through all passes (arc16_programmer_loops3_s0 cut it between passes)
    configs["arc16_refine3_s0"] = run(size=16, steps=20000, code_dim=256, loops=3, loop_detach=False)
    # do the three changes that each helped add up? Trained proxy models are given three refining passes (through a gate that starts at zero, so
    # they start as they are) and trained 10,000 steps more; the controls train the same 10,000 steps with one pass.
    grown_from = {"map": ("runs/arc16_map_s0/ckpt/step-020000.pt", dict(code_dim=256, map_dim=32)),
                  "given_views": ("runs/arc16_given_views_s0/ckpt/step-020000.pt", dict(code_dim=256, table=True, table_share=1.0, tie_table=0.0, tie_weight=0.02, table_lr_scale=10.0))}
    for name, (start_from, kind) in grown_from.items():
        configs[f"arc16_{name}_more_s0"] = run(size=16, steps=10000, init_from=start_from, **kind)
        configs[f"arc16_{name}_refine_s0"] = run(size=16, steps=10000, init_from=start_from, loops=3, loop_detach=False, loop_gate=True, **kind)
    # sleeps in which every evaluation task and view owns a code in the table (210 evaluation tasks fit the 16x16 canvas)
    grown = "runs/arc16_programmer_s0/ckpt/grown_evaluation.pt"
    configs["arc16_sleep_given_s0"] = sleep(configs["arc16_programmer_s0"], grown, new, steps=4000, given=210)
    configs["arc16_sleep_given_all_s0"] = sleep(configs["arc16_programmer_s0"], grown, new, steps=4000, given=210, table_share=1.0)
    # joint sleeps of the larger proxy model, the first stage before per-task sleeps (a joint sleep first lifted 33.3% to 37.6% on the small model)
    deep = "runs/arc16_programmer_deep_s0/ckpt/step-020000.pt"
    configs["arc16_deep_sleep_s0"] = sleep(configs["arc16_programmer_deep_s0"], deep, new, steps=4000, lr=3.0e-4)
    configs["arc16_deep_sleep_long_s0"] = sleep(configs["arc16_programmer_deep_s0"], deep, new, steps=12000, lr=3.0e-4)
    # the full canvas: all 400 tasks at 30x30, the best of the first proxy batch (wider and deeper executor, code of 256 dims).
    # The heavy frozen evaluation is run apart (scripts/arc/evaluate.py); the run itself ends with a light one.
    configs["arc30_programmer_s0"] = run(size=30, steps=200000, code_dim=256, executor=(384, 8), evals_every=10000, ckpt_every=25000, final_fit=30, final_votes=1, workers=8)
    # the same with 512 colour permutations instead of 8: on the proxy this lifted the frozen score on unseen tasks from 7.4% to 12.9%
    # (two voted guesses) at the same score on the training tasks. arc30_programmer_s0 was stopped at 4,500 steps for it.
    configs["arc30_colors512_s0"] = run(size=30, steps=200000, code_dim=256, executor=(384, 8), color_perms=512, evals_every=10000, ckpt_every=25000,
                                        final_fit=30, final_votes=1, workers=8)
    # the 30x30 run grown with a map: its 50,000-step checkpoint loads into the parts with a map (the map's reading starts at zero, so the
    # model starts as that checkpoint) and trains on. On the proxy the map lifted unseen examples of training tasks from 43.8% to 50.3% and
    # the per-task sleep on evaluation tasks from 29.5% to 36.2%.
    configs["arc30_map_from50k_s0"] = run(size=30, steps=120000, code_dim=256, map_dim=32, executor=(384, 8), color_perms=512, evals_every=10000, ckpt_every=20000,
                                          final_fit=30, final_votes=1, workers=8, init_from="runs/arc30_colors512_s0/ckpt/step-050000.pt")
    # the 30x30 run turned into a given-code run from its 50,000-step checkpoint: every training task and each of 64 views owns a code in the
    # table, filled with what that checkpoint's programmer reads (scripts/arc/grow_table.py); from then on the executor learns from the table
    # codes alone and the programmer imitates them. On the proxy given codes with views lifted unseen examples of training tasks from 43.8% to
    # 56.8% and the per-task sleep on evaluation tasks from 29.5% to 35.2%.
    configs["arc30_given_from50k_s0"] = run(size=30, steps=120000, code_dim=256, executor=(384, 8), table=True, table_share=1.0, tie_table=0.0, tie_weight=0.02,
                                            table_lr_scale=10.0, color_perms=8, symmetries=8, evals_every=10000, ckpt_every=20000, final_fit=30, final_votes=1, workers=8,
                                            init_from="runs/arc30_colors512_s0/ckpt/grown_given_50k.pt")
    # a fourth design at 30x30, trained from scratch: the executor refines its answer three times, the gradient through all passes (on the
    # proxy 29.5% to 35.7% after the per-task sleep, and it has to be learned in pretraining). Half the batch, since three passes hold three
    # times the executor's activations.
    configs["arc30_refine3_s0"] = run(size=30, steps=100000, batch=32, code_dim=256, executor=(384, 8), color_perms=512, loops=3, loop_detach=False,
                                      evals_every=10000, ckpt_every=20000, final_fit=30, final_votes=1, workers=8)
    # the given-code run continued from its 60,000-step checkpoint with enlarged and shifted episodes (up to three times, any offset that fits):
    # VARC gains 19 points from voting over such views and we gain 7 from symmetries and colours alone
    configs["arc30_given_moved_from60k_s0"] = run(size=30, steps=40000, code_dim=256, executor=(384, 8), table=True, table_share=1.0, tie_table=0.0, tie_weight=0.02,
                                                  table_lr_scale=10.0, color_perms=8, symmetries=8, scale_max=3, shift=True, evals_every=10000, ckpt_every=10000,
                                                  final_fit=30, final_votes=1, workers=8, init_from="runs/arc30_given_from50k_s0/ckpt/step-060000.pt")
    # the enlarged-and-shifted run continued for another 40,000 steps: unseen examples of training tasks were still rising at its end
    # (77%, 81%, 86% at 10k, 20k, 30k) and the per-task sleep on evaluation tasks rose with them (36.2% to 38.5% from 10k to 20k)
    configs["arc30_given_moved_more_s0"] = run(size=30, steps=40000, code_dim=256, executor=(384, 8), table=True, table_share=1.0, tie_table=0.0, tie_weight=0.02,
                                               table_lr_scale=10.0, color_perms=8, symmetries=8, scale_max=3, shift=True, evals_every=10000, ckpt_every=10000,
                                               final_fit=30, final_votes=1, workers=8, init_from="runs/arc30_given_moved_from60k_s0/ckpt/step-040000.pt")
    # a second, independent model of the strongest design, from scratch with another seed: given codes for 64 views and enlarged, shifted
    # episodes from the first step. Voted together, results from different lineages add most (leaving out the map model or the first run
    # costs 1 to 1.4 points on 200 tasks, leaving out one more checkpoint of the same run costs nothing).
    configs["arc30_given_moved_s1"] = run(size=30, steps=50000, seed=1, code_dim=256, executor=(384, 8), table=True, table_share=1.0, tie_table=0.0, tie_weight=0.02,
                                          table_lr_scale=10.0, color_perms=8, symmetries=8, scale_max=3, shift=True, evals_every=10000, ckpt_every=10000,
                                          final_fit=30, final_votes=1, workers=8)
    # the refining run turned into a given-code run with enlarged and shifted episodes, from its 40,000-step checkpoint (the table filled by
    # scripts/arc/grow_table.py): the three designs that each lifted the per-task sleep on the proxy, in one model. Refining has to be
    # learned from scratch, so the other two are added onto it and not the other way round. The refining run itself was stopped for it:
    # given codes taught the executor faster than the programmer's codes in the first run (76% against 52% on unseen examples).
    configs["arc30_refine3_given_moved_s0"] = run(size=30, steps=50000, batch=32, code_dim=256, executor=(384, 8), table=True, table_share=1.0, tie_table=0.0,
                                                  tie_weight=0.02, table_lr_scale=10.0, color_perms=8, symmetries=8, scale_max=3, shift=True, loops=3,
                                                  loop_detach=False, evals_every=10000, ckpt_every=10000, final_fit=30, final_votes=1, workers=8,
                                                  init_from="runs/arc30_refine3_s0/ckpt/grown_given_40k.pt")
    # the combined run and the second-seed run continued, should their last checkpoints still be rising on unseen examples of training tasks
    configs["arc30_refine3_given_moved_more_s0"] = run(size=30, steps=30000, batch=32, code_dim=256, executor=(384, 8), table=True, table_share=1.0, tie_table=0.0,
                                                       tie_weight=0.02, table_lr_scale=10.0, color_perms=8, symmetries=8, scale_max=3, shift=True, loops=3,
                                                       loop_detach=False, evals_every=10000, ckpt_every=10000, final_fit=30, final_votes=1, workers=8,
                                                       init_from="runs/arc30_refine3_given_moved_s0/ckpt/step-050000.pt")
    configs["arc30_given_moved_more_s1"] = run(size=30, steps=40000, seed=1, code_dim=256, executor=(384, 8), table=True, table_share=1.0, tie_table=0.0, tie_weight=0.02,
                                               table_lr_scale=10.0, color_perms=8, symmetries=8, scale_max=3, shift=True, evals_every=10000, ckpt_every=10000,
                                               final_fit=30, final_votes=1, workers=8, init_from="runs/arc30_given_moved_s1/ckpt/step-050000.pt")
    # the combined run continued once more, with a third of the peak learning rate: the first continuation restarted at the full rate and
    # unseen examples of training tasks fell from 75% to 63% before coming back to 81%
    configs["arc30_refine3_given_moved_more2_s0"] = run(size=30, steps=30000, batch=32, code_dim=256, executor=(384, 8), table=True, table_share=1.0, tie_table=0.0,
                                                        tie_weight=0.02, table_lr_scale=10.0, color_perms=8, symmetries=8, scale_max=3, shift=True, loops=3,
                                                        loop_detach=False, lr=1.0e-4, evals_every=10000, ckpt_every=10000, final_fit=30, final_votes=1, workers=8,
                                                        init_from="runs/arc30_refine3_given_moved_more_s0/ckpt/step-030000.pt")
    # a second model of the combined design from scratch with another seed: refining, given codes and enlarged, shifted episodes from the first step
    configs["arc30_refine3_given_moved_s1"] = run(size=30, steps=60000, seed=1, batch=32, code_dim=256, executor=(384, 8), table=True, table_share=1.0, tie_table=0.0,
                                                  tie_weight=0.02, table_lr_scale=10.0, color_perms=8, symmetries=8, scale_max=3, shift=True, loops=3,
                                                  loop_detach=False, evals_every=10000, ckpt_every=10000, final_fit=30, final_votes=1, workers=8)
    # a joint sleep of the 30x30 run on all 400 evaluation tasks, from its checkpoints: the first stage before per-task sleeps.
    # Light evaluations inside the run; the answers come from scripts/arc/sleep_per_task.py afterwards.
    for at in (25, 50, 100, 200):
        configs[f"arc30_sleep_{at}k_s0"] = sleep(configs["arc30_colors512_s0"], f"runs/arc30_colors512_s0/ckpt/step-{at * 1000:06d}.pt", f"{DATA}/sleep_evaluation_30.npz",
                                               steps=4000, lr=3.0e-4, every=1000, fit=0, votes=1, final_fit=30)
    # A stream of evaluation tasks from the best model: a block of 100 tasks (every fourth task) is met, then a sleep trains all
    # parts on the demonstration pairs of every block met so far, mixed half and half with replayed training tasks. New tasks own
    # codes in the table (grow_table.py, --keep after the first sleep); replayed tasks are read by the programmer. The control
    # runs train the same number of steps on the training tasks alone. Answers come from scripts/arc/sleep_per_task.py afterwards.
    best = configs["arc30_refine3_given_moved_more_s0"]
    light = lambda steps: [{"type": "arc_tasks", "name": "during", "every": steps, "split": "evaluation", "batch_size": 256, "table": False}]  # noqa: E731
    for k in (1, 2, 3):
        stage = sleep(best, f"runs/arc30_stream_sleep{k}_s0/ckpt/grown.pt", f"{DATA}/stream_blocks{k}_30.npz", steps=4000, given=100 * k, table_share=1.0,
                      tie_weight=0.02, table_lr_scale=10.0)
        configs[f"arc30_stream_sleep{k}_s0"] = {**stage, "evals": light(4000)}
        before = "runs/arc30_refine3_given_moved_more_s0/ckpt/step-030000.pt" if k == 1 else f"runs/arc30_stream_control{k - 1}_s0/ckpt/step-004000.pt"
        configs[f"arc30_stream_control{k}_s0"] = {**stage, "data": {**best["data"], "train": [best["data"]["train"]], "shares": [1.0], "named": [False]},
                                                  "model": dict(best["model"]), "evals": light(4000), "train": {**stage["train"], "init_from": before}}
    # The stream again with another block as the probe of new tasks (fold f: block f is never slept on, the others are met in cyclic
    # order). The first run above is fold 3. Together the four folds probe all 400 evaluation tasks; the control runs are shared.
    for fold in (0, 1, 2):
        for k in (1, 2, 3):
            stage = sleep(best, f"runs/arc30_stream_f{fold}_sleep{k}_s0/ckpt/grown.pt", f"{DATA}/stream_f{fold}_blocks{k}_30.npz", steps=4000, given=100 * k,
                          table_share=1.0, tie_weight=0.02, table_lr_scale=10.0)
            configs[f"arc30_stream_f{fold}_sleep{k}_s0"] = {**stage, "evals": light(4000)}
    # Stacking tasks that are in no ARC-AGI-1 set: the 233 ARC-AGI-2 training tasks that are new, in three blocks of 78, 78 and 77
    # (scripts/arc/prepare_arc2_new.py). No evaluation task is slept on, so all 400 are the probe of new tasks. Same sleep as the
    # stream; the control runs of the stream have the same steps on training tasks only. Their own test pairs are split arc2new.
    for k, given in ((1, 78), (2, 156), (3, 233)):
        stage = sleep(best, f"runs/arc30_arc2_sleep{k}_s0/ckpt/grown.pt", f"{DATA}/arc2new_blocks{k}_30.npz", steps=4000, given=given,
                      table_share=1.0, tie_weight=0.02, table_lr_scale=10.0)
        stage["data"] = {**stage["data"], "evals": {**stage["data"]["evals"], "arc2new": f"{DATA}/arc2new_30.npz"}}
        configs[f"arc30_arc2_sleep{k}_s0"] = {**stage, "evals": light(4000)}
    # What replay does in the stream (fold 3 order). The first run sleeps on every met block plus training tasks, half and half.
    # Three ablations, each three sleeps: "only new" sleeps on the newly met block alone; "met, no training" on every met block
    # without training tasks; "new and training" on the newly met block plus training tasks. A file of the newly met block keeps the
    # task indices of the table (stream_newblock<k>_30.npz holds only the rows of block k-1, numbered as in stream_blocks<k>_30.npz).
    for variant in ("onlynew", "nottraining", "newtraining"):
        for k in (1, 2, 3):
            new = f"{DATA}/stream_blocks1_30.npz" if k == 1 else f"{DATA}/stream_newblock{k}_30.npz"
            met = f"{DATA}/stream_blocks{k}_30.npz"
            stage = sleep(best, f"runs/arc30_replay_{variant}{k}_s0/ckpt/grown.pt", met, steps=4000, given=100 * k, table_share=1.0, tie_weight=0.02, table_lr_scale=10.0)
            files = {"onlynew": ([new], [1.0], [True]), "nottraining": ([met], [1.0], [True]), "newtraining": ([new, best["data"]["train"]], [0.5, 0.5], [True, False])}[variant]
            stage["data"] = {**stage["data"], "train": files[0], "shares": files[1], "named": files[2]}
            configs[f"arc30_replay_{variant}{k}_s0"] = {**stage, "evals": light(4000)}
    # The same ARC-AGI-2 stacking with the knowledge sent to the reading instead of a table: the new tasks own no code; every pair
    # is predicted from the programmer's code of the other pairs, all parts train (the training tasks replayed keep their own table
    # codes, as the run was trained). Where the stream put a new task's rule in a code of its own, here it can only be learned
    # by reading better or executing better, both shared by all tasks.
    for k in (1, 2, 3):
        start = "runs/arc30_refine3_given_moved_more_s0/ckpt/step-030000.pt" if k == 1 else f"runs/arc30_arc2read_sleep{k - 1}_s0/ckpt/step-004000.pt"
        stage = sleep(best, start, f"{DATA}/arc2new_blocks{k}_30.npz", steps=4000)
        stage["data"] = {**stage["data"], "evals": {**stage["data"]["evals"], "arc2new": f"{DATA}/arc2new_30.npz"}}
        configs[f"arc30_arc2read_sleep{k}_s0"] = {**stage, "evals": light(4000)}
    # the same through reading, all 233 new tasks at once and four times as long: a dose check of the reading sleep
    long_read = sleep(best, "runs/arc30_refine3_given_moved_more_s0/ckpt/step-030000.pt", f"{DATA}/arc2new_blocks3_30.npz", steps=16000)
    long_read["data"] = {**long_read["data"], "evals": {**long_read["data"]["evals"], "arc2new": f"{DATA}/arc2new_30.npz"}}
    configs["arc30_arc2read_long_s0"] = {**long_read, "evals": light(16000), "train": {**long_read["train"], "ckpt_every": 8000}}
    # Relearning, from the model after the three sleeps of the stream: short phases in turn. A refresher trains on the training tasks
    # alone (the evaluation tasks keep their codes in the table but are not shown); a sleep is the third sleep's mix again. A refresher
    # saves a checkpoint every 250 steps, to see how fast the training tasks come back the first, the second and the third time.
    stage3 = configs["arc30_stream_sleep3_s0"]
    before = "runs/arc30_stream_sleep3_s0/ckpt/step-004000.pt"
    for k in (1, 2, 3):
        configs[f"arc30_relearn_refresh{k}_s0"] = {**stage3, "data": {**best["data"], "train": [best["data"]["train"]], "shares": [1.0], "named": [False]},
                                                   "method": {**stage3["method"], "total_steps": 1000}, "evals": light(1000),
                                                   "train": {**stage3["train"], "steps": 1000, "ckpt_every": 250, "init_from": before}}
        before = f"runs/arc30_relearn_refresh{k}_s0/ckpt/step-001000.pt"
        if k < 3:
            configs[f"arc30_relearn_sleep{k}_s0"] = {**stage3, "method": {**stage3["method"], "total_steps": 1000}, "evals": light(1000),
                                                     "train": {**stage3["train"], "steps": 1000, "ckpt_every": 1000, "init_from": before}}
            before = f"runs/arc30_relearn_sleep{k}_s0/ckpt/step-001000.pt"
    # The same 300 evaluation tasks stored as codes only: every part of the best model is frozen and only the table learns, a code for
    # every task and view, on the evaluation tasks' demonstration pairs alone. Nothing the model knew can change.
    configs["arc30_stream_codeonly_s0"] = {**stage3, "data": {**stage3["data"], "train": [stage3["data"]["train"][0]], "shares": [1.0], "named": [True]},
                                           "method": {**stage3["method"], "freeze": ["encoder", "decoder", "programmer", "executor"]},
                                           "train": {**stage3["train"], "init_from": "runs/arc30_stream_codeonly_s0/ckpt/grown.pt"}}
    # the same with the codes moving 50 times faster, at the rate used when a code is fitted to a task (0.05): at the sleep's own rate a code is seen about seven times and hardly moves
    configs["arc30_stream_codeonly_fast_s0"] = {**configs["arc30_stream_codeonly_s0"], "method": {**configs["arc30_stream_codeonly_s0"]["method"], "table_lr_scale": 500.0},
                                                "train": {**stage3["train"], "init_from": "runs/arc30_stream_codeonly_s0/ckpt/grown.pt"}}
    # The relearning chain again from the third sleep of folds 0 to 2 of the stream
    for fold in (0, 1, 2):
        stage_f = configs[f"arc30_stream_f{fold}_sleep3_s0"]
        before = f"runs/arc30_stream_f{fold}_sleep3_s0/ckpt/step-004000.pt"
        for k in (1, 2, 3):
            configs[f"arc30_relearn_f{fold}_refresh{k}_s0"] = {**stage_f, "data": {**best["data"], "train": [best["data"]["train"]], "shares": [1.0], "named": [False]},
                                                              "method": {**stage_f["method"], "total_steps": 1000}, "evals": light(1000),
                                                              "train": {**stage_f["train"], "steps": 1000, "ckpt_every": 250, "init_from": before}}
            before = f"runs/arc30_relearn_f{fold}_refresh{k}_s0/ckpt/step-001000.pt"
            if k < 3:
                configs[f"arc30_relearn_f{fold}_sleep{k}_s0"] = {**stage_f, "method": {**stage_f["method"], "total_steps": 1000}, "evals": light(1000),
                                                                "train": {**stage_f["train"], "steps": 1000, "ckpt_every": 1000, "init_from": before}}
                before = f"runs/arc30_relearn_f{fold}_sleep{k}_s0/ckpt/step-001000.pt"
    # The stacking result at 30 cells: pretrain a small model (the proxy's widths, three refining passes) on the first 300 of the 400
    # re-ARC tasks; tasks 300 to 399 are left for stacking and as new tasks of the same kind.
    configs["arc30_pre300_s0"] = {**run(size=30, steps=30000, code_dim=128, loops=3, loop_detach=False, evals_every=10000, ckpt_every=10000, final_fit=30, final_votes=8, workers=8),}
    configs["arc30_pre300_s0"]["data"] = {**configs["arc30_pre300_s0"]["data"], "tasks": 300}
    # Stacking at 30 cells from arc30_pre300_s0: 50 of tasks 300-399 with 4 examples or all, half and half with the first 300 replayed;
    # the other 50 and the ARC evaluation tasks are new tasks. The control replays the first 300 alone as long.
    def stack30(name: str, new_file: str | None) -> None:
        stage = {key: (dict(value) if isinstance(value, dict) else value) for key, value in configs["arc30_pre300_s0"].items()}
        data = {**stage["data"]}
        data.pop("tasks", None)
        if new_file:
            data.update(train=[f"{DATA}/{new_file}.npz", f"{DATA}/rearc30_first300.npz"], shares=[0.5, 0.5], named=[False, False])
        else:
            data.update(train=f"{DATA}/rearc30_first300.npz")
        stage["data"] = data
        stage["method"] = {**stage["method"], "lr": 1.0e-4, "total_steps": 8000, "warmup_ratio": 0.05}
        stage["train"] = {**stage["train"], "steps": 8000, "ckpt_every": 8000, "init_from": "runs/arc30_pre300_s0/ckpt/step-030000.pt"}
        stage["evals"] = [{**e, "every": 8000} for e in stage["evals"] if e["name"] == "final"]
        configs[name] = stage
    for fold, (lo, hi) in (("a", (300, 350)), ("b", (350, 400))):
        for kind in ("k4", "all"):
            stack30(f"arc30_stack_{fold}_{kind}_s0", f"rearc30_t{lo}to{hi}_{kind}")
    stack30("arc30_stack_control_s0", None)
    # Stacking 50 tasks on 300 gave the new tasks nothing at 30 cells, where it gave +5 on 100 at 16 cells. Two readings: 50 more
    # tasks do little on top of 300 however they are learned, or a sleep does not do what pretraining does. Pretraining on 350
    # (the first 300 and one stacking fold, as two files in the tasks' proportion) against 300 separates them; pretraining on
    # 100 and 200, with the same stacking on top, shows whether the sleep's gain on new tasks depends on how much is known.
    for n in (100, 200):
        configs[f"arc30_pre{n}_s0"] = {**configs["arc30_pre300_s0"], "data": {**configs["arc30_pre300_s0"]["data"], "tasks": n}}
    for fold, (lo, hi) in (("a", (300, 350)), ("b", (350, 400))):
        data = {**configs["arc30_pre300_s0"]["data"]}
        data.pop("tasks", None)
        data.update(train=[f"{DATA}/rearc30_first300.npz", f"{DATA}/rearc30_t{lo}to{hi}_all.npz"], shares=[300 / 350, 50 / 350], named=[False, False])
        configs[f"arc30_pre350{fold}_s0"] = {**configs["arc30_pre300_s0"], "data": data}

    def stack_on(name: str, base: int, new_file: str | None) -> None:
        stage = {key: (dict(value) if isinstance(value, dict) else value) for key, value in configs["arc30_stack_control_s0"].items()}
        old = f"{DATA}/rearc30_first{base}.npz"
        data = {**stage["data"]}
        data.update(train=[f"{DATA}/{new_file}.npz", old] if new_file else old)
        if new_file:
            data.update(shares=[0.5, 0.5], named=[False, False])
        else:
            data.pop("shares", None)
            data.pop("named", None)
        stage["data"] = data
        stage["train"] = {**stage["train"], "init_from": f"runs/arc30_pre{base}_s0/ckpt/step-030000.pt"}
        configs[name] = stage
    for base in (100, 200):
        stack_on(f"arc30_stack{base}_a_all_s0", base, "rearc30_t300to350_all")
        stack_on(f"arc30_stack{base}_control_s0", base, None)
    # More stacked on 300: all 100 remaining tasks at once (a third more), against the same control; the ARC evaluation tasks are
    # the new tasks. And pretraining on all 400, the end of the pretraining curve.
    both = {key: (dict(value) if isinstance(value, dict) else value) for key, value in configs["arc30_stack_a_all_s0"].items()}
    both["data"] = {**both["data"], "train": [f"{DATA}/rearc30_t300to350_all.npz", f"{DATA}/rearc30_t350to400_all.npz", f"{DATA}/rearc30_first300.npz"],
                    "shares": [0.25, 0.25, 0.5], "named": [False, False, False]}
    configs["arc30_stack_ab_all_s0"] = both
    configs["arc30_pre400_s0"] = {**configs["arc30_pre300_s0"], "data": {**configs["arc30_pre300_s0"]["data"], "tasks": 400}}
    # A new task from 4 examples by how much is known, at 30 cells: tasks 350-399 with 4 examples each in one sleep of 8,000 steps
    # on the models pretrained on 100, 200, 300 and 350 tasks (arc30_pre350a: the first 300 and 300-349), half new and half
    # their own tasks replayed, and a fresh model trained on them alone as long. Measured on new inputs of tasks 350-399.
    for known in (0, 100, 200, 300, 350):
        stage = {key: (dict(value) if isinstance(value, dict) else value) for key, value in configs["arc30_stack_control_s0"].items()}
        data = {**stage["data"]}
        new_file = f"{DATA}/rearc30_t350to400_k4.npz"
        if known == 0:
            data.update(train=new_file)
            data.pop("shares", None); data.pop("named", None)
            stage["method"] = {**stage["method"], "lr": 3.0e-4}
            stage["train"] = {**stage["train"], "init_from": None}
        elif known == 350:
            data.update(train=[new_file, f"{DATA}/rearc30_first300.npz", f"{DATA}/rearc30_t300to350_all.npz"], shares=[0.5, 0.5 * 300 / 350, 0.5 * 50 / 350], named=[False] * 3)
            stage["train"] = {**stage["train"], "init_from": "runs/arc30_pre350a_s0/ckpt/step-030000.pt"}
        else:
            data.update(train=[new_file, f"{DATA}/rearc30_first{known}.npz"], shares=[0.5, 0.5], named=[False, False])
            stage["train"] = {**stage["train"], "init_from": f"runs/arc30_pre{known}_s0/ckpt/step-030000.pt"}
        stage["data"] = data
        stage["evals"] = []
        configs[f"arc30_known{known}_new4_s0"] = stage
    # Post-training of the best model (arc30_refine3_given_moved_more_s0, the 40% model): it was pretrained on re-ARC alone, whose
    # generated grids are large with random backgrounds; the ARC evaluation tasks look like the original ARC examples (small,
    # mostly black). 10,000 steps from its last checkpoint at lr 1e-4, half re-ARC replayed with its table, a third the original
    # pairs of the ARC-AGI-1 training tasks (demonstrations and tests, without 40853293 that repeats evaluation task 070dd51e),
    # a sixth the 233 ARC-AGI-2 training tasks that are not ARC-AGI-1 tasks (scripts/arc/prepare_arc2_new.py). With the state
    # encoder that sees objects (started at zero, so it starts as the model), without it, and the control: re-ARC alone as long.
    best = configs["arc30_refine3_given_moved_more_s0"] if "arc30_refine3_given_moved_more_s0" in configs else None
    if best is not None:
        def post(name: str, mix: bool, objects: bool) -> None:
            stage = {key: (dict(value) if isinstance(value, dict) else value) for key, value in best.items()}
            data = {**stage["data"]}
            if mix:
                data.update(train=[f"{DATA}/rearc_train_30.npz", f"{DATA}/post_arc1train_30.npz", f"{DATA}/post_arc2new_30.npz"],
                            shares=[0.5, 1 / 3, 1 / 6], named=[True, False, False])
            stage["data"] = data
            if objects:
                stage["model"] = {**stage["model"], "encoder": {**stage["model"]["encoder"], "type": "object_token_embed"}}
            stage["method"] = {**stage["method"], "lr": 1.0e-4, "total_steps": 10000, "warmup_ratio": 0.05}
            stage["train"] = {**stage["train"], "steps": 10000, "ckpt_every": 10000, "init_from": "runs/arc30_refine3_given_moved_more_s0/ckpt/step-030000.pt"}
            stage["evals"] = []
            configs[name] = stage
        post("arc30_post_objects_s0", True, True)
        post("arc30_post_s0", True, False)
        post("arc30_post_control_s0", False, False)
    # The main stream at 30 cells: from the model pretrained on the first 100 re-ARC tasks, three sleeps of 12,000 steps each
    # stack tasks 100-199, 200-299 and 300-399, half new block and half every task known so far. One line gives the new tasks
    # all their examples, one gives 4 per task as an ARC task has, and the control spends the same steps on the first 100 alone.
    # New tasks: the 400 ARC evaluation tasks throughout, and the re-ARC tasks not yet stacked. Pretraining on 100, 200, 300 and
    # 400 is the reference at each size. No evaluation inside training; scripts/arc/evaluate.py runs on each sleep's end.
    def sleep_stage(name: str, init: str, new: list[str] | None, old: list[str], old_tasks: list[int]) -> None:
        stage = {key: (dict(value) if isinstance(value, dict) else value) for key, value in configs["arc30_pre300_s0"].items()}
        data = {**stage["data"]}
        data.pop("tasks", None)
        files = (new or []) + old
        weights = ([0.5 / len(new)] * len(new) if new else []) + [(0.5 if new else 1.0) * n / sum(old_tasks) for n in old_tasks]
        data.update(train=[f"{DATA}/{f}.npz" for f in files], shares=weights, named=[False] * len(files))
        stage["data"] = data
        stage["method"] = {**stage["method"], "lr": 1.0e-4, "total_steps": 12000, "warmup_ratio": 0.05}
        stage["train"] = {**stage["train"], "steps": 12000, "ckpt_every": 12000, "init_from": init}
        stage["evals"] = []
        configs[name] = stage
    blocks = ["rearc30_t100to200", "rearc30_t200to300", "rearc30_t300to400"]
    for kind in ("all", "k4"):
        init = "runs/arc30_pre100_s0/ckpt/step-030000.pt"
        old, old_tasks = ["rearc30_first100"], [100]
        for k, block in enumerate(blocks, start=1):
            sleep_stage(f"arc30_main_{kind}_s{k}", init, [f"{block}_{kind}"], list(old), list(old_tasks))
            init = f"runs/arc30_main_{kind}_s{k}/ckpt/step-012000.pt"
            old.append(f"{block}_{kind}")
            old_tasks.append(100)
    init = "runs/arc30_pre100_s0/ckpt/step-030000.pt"
    for k in (1, 2, 3):
        sleep_stage(f"arc30_main_control_s{k}", init, None, ["rearc30_first100"], [100])
        init = f"runs/arc30_main_control_s{k}/ckpt/step-012000.pt"
    # A program of codes from a shared codebook (models/neo_arc_codebook.py), at proxy size with three refining passes. Four ways to
    # give the executor its code, all with parts of 128 numbers: one free vector, three free vectors (one per pass), one code of a
    # codebook of 512, three codes of it; and three codes with a quarter of the free vector left on top of each.
    def codes(length: int, book: int, delta_end: float = 0.0, seed: int = 0) -> dict:
        config = run(size=16, steps=20000, seed=seed, code_dim=128, loops=3, loop_detach=False, evals_every=4000, final_fit=30)
        model = {**config["model"], "type": "neo_arc_codebook", "code_dim": 128 * length, "steps": length, "codebook": book, "delta_end": delta_end,
                 "price": 1.0 if book else 0.0, "programmer": {**config["model"]["programmer"], "action_dim": 128 * length}}
        return {**config, "model": model}
    for seed in (0,):        # one seed: the user's call on 2026-12-11, for lack of time
        configs[f"arc16_codes_one_free_s{seed}"] = codes(1, 0, seed=seed)
        configs[f"arc16_codes_three_free_s{seed}"] = codes(3, 0, seed=seed)
        configs[f"arc16_codes_one_book_s{seed}"] = codes(1, 512, seed=seed)
        configs[f"arc16_codes_three_book_s{seed}"] = codes(3, 512, seed=seed)
    configs["arc16_codes_three_book_delta_s0"] = codes(3, 512, delta_end=0.25)
    # second batch, each one change from three codebook codes: half of the free vector left; closing over the whole run; a codebook of
    # 4096; every step called by four small codes with a codebook of 512 each
    configs["arc16_codes_three_book_delta50_s0"] = codes(3, 512, delta_end=0.5)
    configs["arc16_codes_three_book_slow_s0"] = {**codes(3, 512), "model": {**codes(3, 512)["model"], "anneal": [2000, 20000]}}
    configs["arc16_codes_three_book_4096_s0"] = codes(3, 4096)
    configs["arc16_codes_three_book_fine_s0"] = {**codes(3, 512), "model": {**codes(3, 512)["model"], "groups": 4}}
    # third batch: far fewer codes than tasks, so a code cannot be the name of one task. 32 codes for three steps; and four small codes
    # per step with 16 or 64 codes in each of the four small codebooks.
    # How many training tasks the pretraining sees, at proxy size: the first 25, 50 or 100 of the 203 re-ARC tasks that fit 16 cells,
    # against all 203 (arc16_codes_one_free_s0). The re-ARC tasks left out are new tasks of the same kind (heldout split, per task).
    for count in (25, 50, 100, 150):
        config = codes(1, 0)
        configs[f"arc16_ntasks{count}_s0"] = {**config, "data": {**config["data"], "tasks": count}}
    # Taught: the code of a training task must also tell which primitive families its re-ARC program uses (models/neo_arc_taught.py),
    # a teaching signal beyond the output grids. The continuous code and the shared codebook of small codes, against the same untaught.
    def taught(config: dict) -> dict:
        return {**config, "model": {**config["model"], "type": "neo_arc_taught", "teach": f"{DATA}/primitive_labels_16.npz", "teach_weight": 1.0}}
    configs["arc16_taught_one_free_s0"] = taught(codes(1, 0))
    configs["arc16_taught_fine64_s0"] = taught({**codes(3, 64), "model": {**codes(3, 64)["model"], "groups": 4}})
    # The same 100 tasks with only k examples each (rearc_train_16_first100_k<k>.npz, the first k of each task): is it the number of
    # examples per task that lets pretraining transfer to new tasks? A sleep sees three or four examples of a task.
    for k in (4, 16, 64):
        config = codes(1, 0)
        configs[f"arc16_ntasks100_k{k}_s0"] = {**config, "data": {**config["data"], "train": f"{DATA}/rearc_train_16_first100_k{k}.npz"}}
    # Two tasks share one code: a quarter of the episodes take two pairs from a task and two from its partner (data/arc_paired.py).
    # Partners chosen by a teacher (the task among the first 100 whose re-ARC program families overlap most, at least 0.5; 50 tasks
    # have one) or at random for the same 50 tasks. The same 100 tasks and steps as arc16_ntasks100_s0, so the tasks from 100 on
    # are new tasks of the same kind.
    for who in ("teacher", "random"):
        config = codes(1, 0)
        configs[f"arc16_paired_{who}_s0"] = {**config, "data": {**config["data"], "type": "arc_tasks_paired", "tasks": 100, "partners": f"{DATA}/partners_{who}_16.npz", "paired_share": 0.25}}
    # The solution process shown: the first 100 tasks, with each example's intermediate grid of its re-ARC program
    # (scripts/arc/trace_programs.py, data/arc_process.py) as the target of the executor's first pass (methods/neo_arc_process.py).
    # Against arc16_ntasks100_s0, the same tasks and steps without it. The examples are the first 100 of each task.
    proc = codes(1, 0)
    configs["arc16_process_s0"] = {**proc, "data": {**proc["data"], "type": "arc_tasks_process", "train": f"{DATA}/rearc_process_16_first100.npz", "tasks": 100},
                                   "method": {**proc["method"], "type": "neo_arc_process", "process_weight": 1.0}}
    configs["arc16_noprocess_s0"] = {**proc, "data": {**proc["data"], "train": f"{DATA}/rearc_process_16_first100.npz", "tasks": 100}}
    # The teacher's families as the material of the code instead of a target (models/neo_arc_sketch.py), and the taught model, both
    # on the first 100 tasks so that tasks 100 to 202 are new tasks of the same kind with known families; against arc16_ntasks100_s0.
    sketch_all = codes(1, 0)          # the same on all 203 tasks, for the ARC evaluation tasks; against arc16_taught_one_free_s0 and arc16_codes_one_free_s0
    configs["arc16_sketch_s0"] = {**sketch_all, "model": {**sketch_all["model"], "type": "neo_arc_sketch", "teach": f"{DATA}/primitive_labels_16.npz", "teach_weight": 1.0}}
    for name, kind in (("sketch100", "neo_arc_sketch"), ("taught100", "neo_arc_taught")):
        config = codes(1, 0)
        model = {**config["model"], "type": kind, "teach": f"{DATA}/primitive_labels_16.npz", "teach_weight": 1.0}
        configs[f"arc16_{name}_s0"] = {**config, "model": model, "data": {**config["data"], "tasks": 100}}
    # Can variations that keep the rule stand in for more examples? The 100 tasks with 4 or 16 examples each, seen through many more
    # views: 64 colour permutations instead of 8, enlargement up to three times and a shift. Against arc16_ntasks100_k{4,16}_s0.
    for k in (4, 16):
        config = codes(1, 0)
        config["data"] = {**config["data"], "train": f"{DATA}/rearc_train_16_first100_k{k}.npz", "color_perms": 64, "scale_max": 3, "shift": True}
        config["model"] = {**config["model"], "variants": 64 * 8}
        configs[f"arc16_ntasks100_k{k}_views_s0"] = config
    # Stacking with many examples or few, at proxy size. From the model pretrained on the first 100 tasks (arc16_ntasks100_s0), a sleep
    # of 8,000 steps on 50 or 53 more tasks, half and half with the first 100 replayed, either with 4 examples per stacked task (as a
    # sleep on ARC demonstrations has) or with all of them (about 240, as a teacher generating variations would give). The other half
    # of tasks 100 to 202 is the probe of new tasks; two folds swap the halves. The control replays the first 100 alone as long.
    for fold, (lo, hi) in (("a", (100, 150)), ("b", (150, 203))):
        for kind in ("k4", "k16", "k64", "all", "pseudo", "pseudoverified", "pseudoloo", "more"):
            stage = codes(1, 0)
            stage["data"] = {**stage["data"], "train": [f"{DATA}/rearc16_t{lo}to{hi}_{kind}.npz", f"{DATA}/rearc16_first100.npz"], "shares": [0.5, 0.5], "named": [False, False]}
            stage["method"] = {**stage["method"], "lr": 1.0e-4, "total_steps": 8000, "warmup_ratio": 0.05}
            stage["train"] = {**stage["train"], "steps": 8000, "ckpt_every": 8000, "init_from": "runs/arc16_ntasks100_s0/ckpt/step-020000.pt"}
            stage["evals"] = [e for e in stage["evals"] if e["name"] == "final"]
            for e in stage["evals"]:
                e["every"] = 8000
            configs[f"arc16_stack_{fold}_{kind}_s0"] = stage
    for fold, (lo, hi) in (("a", (100, 150)), ("b", (150, 203))):     # 4 examples per stacked task, seen through many more views
        stage = {**configs[f"arc16_stack_{fold}_k4_s0"]}
        stage["data"] = {**stage["data"], "color_perms": 64, "scale_max": 3, "shift": True}
        stage["model"] = {**stage["model"], "variants": 64 * 8}
        configs[f"arc16_stack_{fold}_k4views_s0"] = stage
    def stack16(name: str, new_file: str) -> None:
        stage = codes(1, 0)
        stage["data"] = {**stage["data"], "train": [f"{DATA}/{new_file}.npz", f"{DATA}/rearc16_first100.npz"], "shares": [0.5, 0.5], "named": [False, False]}
        stage["method"] = {**stage["method"], "lr": 1.0e-4, "total_steps": 8000, "warmup_ratio": 0.05}
        stage["train"] = {**stage["train"], "steps": 8000, "ckpt_every": 8000, "init_from": "runs/arc16_ntasks100_s0/ckpt/step-020000.pt"}
        stage["evals"] = [{**e, "every": 8000} for e in stage["evals"] if e["name"] == "final"]
        configs[name] = stage
    # Stacking in a sequence of three sleeps, tasks 100-133, then 134-167, then 168-202, each sleep on every task met so far plus the
    # first 100 replayed, with all examples or 4 per task; the control trains the first 100 alone as long, in three steps. The new
    # tasks are the ARC evaluation tasks: does each sleep make them cheaper?
    for kind in ("all", "k4"):
        for k in (1, 2, 3):
            stack16(f"arc16_seq{k}_{kind}_s0", f"rearc16_seq{k}_{kind}")
            if k > 1:
                configs[f"arc16_seq{k}_{kind}_s0"]["train"]["init_from"] = f"runs/arc16_seq{k - 1}_{kind}_s0/ckpt/step-008000.pt"
    for kind in ("all", "k4"):               # the same three sleeps with the tasks in reverse order, 202 down to 100
        for k in (1, 2, 3):
            stack16(f"arc16_rseq{k}_{kind}_s0", f"rearc16_rseq{k}_{kind}")
            if k > 1:
                configs[f"arc16_rseq{k}_{kind}_s0"]["train"]["init_from"] = f"runs/arc16_rseq{k - 1}_{kind}_s0/ckpt/step-008000.pt"
    for k in (1, 2, 3):
        control = codes(1, 0)
        control["data"] = {**control["data"], "train": f"{DATA}/rearc16_first100.npz"}
        control["method"] = {**control["method"], "lr": 1.0e-4, "total_steps": 8000, "warmup_ratio": 0.05}
        control["train"] = {**control["train"], "steps": 8000, "ckpt_every": 8000,
                            "init_from": "runs/arc16_ntasks100_s0/ckpt/step-020000.pt" if k == 1 else f"runs/arc16_seqcontrol{k - 1}_s0/ckpt/step-008000.pt"}
        control["evals"] = [{**e, "every": 8000} for e in control["evals"] if e["name"] == "final"]
        configs[f"arc16_seqcontrol{k}_s0"] = control
    # another split of tasks 100 to 202: even and odd positions
    for half in ("even", "odd"):
        for kind in ("k4", "all"):
            stack16(f"arc16_stack_{half}_{kind}_s0", f"rearc16_{half}_{kind}")
    # the same number of examples, fewer tasks with more examples or more tasks with fewer: 25 tasks with all (~6,000) against 50 with 120
    stack16("arc16_stack_a25_all_s0", "rearc16_t100to125_all")
    stack16("arc16_stack_a_k120_s0", "rearc16_t100to150_k120")
    # all 103 tasks stacked, with 4 examples or all: the ARC evaluation tasks are the new tasks
    stack16("arc16_stack_all103_all_s0", "rearc16_t100to203_all")
    stack16("arc16_stack_all103_k4_s0", "rearc16_t100to203_k4")
    control = codes(1, 0)
    control["data"] = {**control["data"], "train": f"{DATA}/rearc16_first100.npz"}
    control["method"] = {**control["method"], "lr": 1.0e-4, "total_steps": 8000, "warmup_ratio": 0.05}
    control["train"] = {**control["train"], "steps": 8000, "ckpt_every": 8000, "init_from": "runs/arc16_ntasks100_s0/ckpt/step-020000.pt"}
    control["evals"] = [e for e in control["evals"] if e["name"] == "final"]
    for e in control["evals"]:
        e["every"] = 8000
    configs["arc16_stack_control_s0"] = control
    # fourth batch: half of every batch from single grid transformations and their compositions on inputs of all tasks
    # (scripts/arc/primitive_data.py), so that a code must do the same thing on any grid
    def mixed(config: dict) -> dict:
        return {**config, "data": {**config["data"], "train": [config["data"]["train"], f"{DATA}/primitives_16.npz"], "shares": [0.5, 0.5], "named": [False, False]}}
    configs["arc16_codes_one_free_prim_s0"] = mixed(codes(1, 0))
    configs["arc16_codes_three_book_fine_prim_s0"] = mixed({**codes(3, 512), "model": {**codes(3, 512)["model"], "groups": 4}})
    configs["arc16_codes_three_book_fine16_prim_s0"] = mixed({**codes(3, 16), "model": {**codes(3, 16)["model"], "groups": 4}})
    configs["arc16_codes_three_book_32_s0"] = codes(3, 32)
    configs["arc16_codes_three_book_fine16_s0"] = {**codes(3, 16), "model": {**codes(3, 16)["model"], "groups": 4}}
    configs["arc16_codes_three_book_fine64_s0"] = {**codes(3, 64), "model": {**codes(3, 64)["model"], "groups": 4}}
    # Rule or stored states. With 16 examples per task the model solves 97.8% of its training batches but 23.8% of new inputs of
    # the same tasks: it stores the outputs of the inputs it saw instead of the rule. Three ways to make a rule cheaper than
    # storing, each one change from arc16_ntasks100_k16_s0 (100 tasks, 16 examples each), with a "seen" split (new inputs of the
    # 100 trained tasks) evaluated every 2,000 steps:
    #   small_exec  a small executor (one layer) run six times, each time under its own code: a program of six codes;
    #   wd          weight decay 1.0 instead of 0.01 for 40,000 steps, a pressure towards the simplest weights that fit;
    #   objects     a state encoder that tells every cell where it is inside its objects (components/object_encoder.py);
    #   long        the control of wd: 40,000 steps at weight decay 0.01.
    k16 = configs["arc16_ntasks100_k16_s0"]

    def rule(name: str, model: dict | None = None, method: dict | None = None, steps: int = 20000) -> None:
        config = {key: (dict(value) if isinstance(value, dict) else value) for key, value in k16.items()}
        config["data"] = {**k16["data"], "evals": {**k16["data"]["evals"], "seen": f"{DATA}/rearc_heldout_16_first100.npz"}}
        config["model"] = {**k16["model"], **(model or {})}
        config["method"] = {**k16["method"], **(method or {}), "total_steps": steps}
        config["train"] = {**k16["train"], "steps": steps, "ckpt_every": steps}
        evals = [{**e, "every": steps} for e in k16["evals"] if e["name"] == "final"]
        evals.append({"type": "arc_tasks", "name": "during", "every": 2000, "split": "seen", "batch_size": 256, "table": False})
        evals.append({"type": "arc_tasks", "name": "final", "every": steps, "split": "seen", "batch_size": 256, "table": False,
                      "fit_steps": 30, "fit_lr": 0.05, "fit_report": [10, 30], "votes": 8})
        config["evals"] = evals
        configs[f"arc16_rule_{name}_s0"] = config
    rule("small_exec", model={"code_dim": 128 * 6, "steps": 6, "loops": 6, "programmer": {**k16["model"]["programmer"], "action_dim": 128 * 6},
                              "executor": {**k16["model"]["executor"], "num_layers": 1}})
    rule("wd", method={"weight_decay": 1.0}, steps=40000)
    rule("objects", model={"encoder": {**k16["model"]["encoder"], "type": "object_token_embed"}})
    rule("long", steps=40000)
    # the state encoder that sees objects with 4 examples per task, as an ARC task has (arc16_ntasks100_k4_s0: 99.7% of batches,
    # 2.0% of new inputs of the same tasks)
    rule("objects_k4", model={"encoder": {**k16["model"]["encoder"], "type": "object_token_embed"}})
    configs["arc16_rule_objects_k4_s0"]["data"]["train"] = f"{DATA}/rearc_train_16_first100_k4.npz"
    # and with all examples (arc16_ntasks100_s0: 70.3% of batches, 75.8% of new inputs of the same tasks, 9.7% of new tasks)
    rule("objects_all", model={"encoder": {**k16["model"]["encoder"], "type": "object_token_embed"}})
    configs["arc16_rule_objects_all_s0"]["data"]["train"] = configs["arc16_ntasks100_s0"]["data"]["train"]
    configs["arc16_rule_objects_all_s0"]["data"]["tasks"] = 100
    # Learning a new task from 4 examples, by how much is known. Nothing extracted a rule from 4 examples in a model that knows
    # nothing; a person brings what they know. The models pretrained on the first 0, 25, 50, 100 or 150 tasks with all examples
    # get the same 50 new tasks (150-199) with 4 examples each in one sleep of 8,000 steps, half new and half their own tasks
    # replayed. Measured on new inputs of those 50 tasks (heldout split, tasks 150-199). The model that knows nothing is a fresh
    # one trained on the 50 tasks alone as long.
    for known in (0, 25, 50, 100, 150):
        stage = codes(1, 0)
        if known:
            stage["data"] = {**stage["data"], "train": [f"{DATA}/rearc16_t150to200_k4.npz", f"{DATA}/rearc16_first{known}.npz"], "shares": [0.5, 0.5], "named": [False, False]}
            stage["method"] = {**stage["method"], "lr": 1.0e-4, "total_steps": 8000, "warmup_ratio": 0.05}
            stage["train"] = {**stage["train"], "steps": 8000, "ckpt_every": 8000, "init_from": f"runs/arc16_ntasks{known}_s0/ckpt/step-020000.pt"}
        else:
            stage["data"] = {**stage["data"], "train": f"{DATA}/rearc16_t150to200_k4.npz"}
            stage["method"] = {**stage["method"], "total_steps": 8000}
            stage["train"] = {**stage["train"], "steps": 8000, "ckpt_every": 8000}
        stage["evals"] = [{**e, "every": 8000} for e in stage["evals"] if e["name"] == "final" and e["split"] != "training"]
        configs[f"arc16_known{known}_new4_s0"] = stage
    # the same sleep on the model with the state encoder that sees objects, pretrained on the first 100 tasks with all examples
    obj = {key: (dict(value) if isinstance(value, dict) else value) for key, value in configs["arc16_known100_new4_s0"].items()}
    obj["model"] = {**obj["model"], "encoder": {**obj["model"]["encoder"], "type": "object_token_embed"}}
    obj["train"] = {**obj["train"], "init_from": "runs/arc16_rule_objects_all_s0/ckpt/step-020000.pt"}
    configs["arc16_known100obj_new4_s0"] = obj
    # the object encoder pretrained on 50 and 150 tasks (as arc16_ntasks50/150_s0), and the same sleep on them: does knowledge that is
    # fitted better (150 tasks: 52% of training batches without it) keep learning from 4 examples rising?
    for n in (50, 150):
        pre = {key: (dict(value) if isinstance(value, dict) else value) for key, value in configs[f"arc16_ntasks{n}_s0"].items()}
        pre["model"] = {**pre["model"], "encoder": {**pre["model"]["encoder"], "type": "object_token_embed"}}
        configs[f"arc16_ntasks{n}obj_s0"] = pre
        sl = {key: (dict(value) if isinstance(value, dict) else value) for key, value in configs[f"arc16_known{n}_new4_s0"].items()}
        sl["model"] = {**sl["model"], "encoder": {**sl["model"]["encoder"], "type": "object_token_embed"}}
        sl["train"] = {**sl["train"], "init_from": f"runs/arc16_ntasks{n}obj_s0/ckpt/step-020000.pt"}
        configs[f"arc16_known{n}obj_new4_s0"] = sl
    # One-step pairs from the re-ARC solution programs (scripts/arc/trace_steps.py): every grid-to-grid step whose grid depends on
    # one grid only is a pseudo-task of its own. Steps of tasks 0-149 (the first 257) are trained, those of tasks 150-202 are new.
    # The question is whether a code fitted to single operations means the operation: do steps of the same primitive in
    # different tasks share their codes, and can a new task's steps be done with codes of known ones. Free codes and a codebook of
    # 512 closed in from step 2,000 to 12,000.
    for name, book in (("free", 0), ("book", 512)):
        config = codes(1, book)
        config["data"] = {**config["data"], "train": f"{DATA}/steps16_train.npz", "tasks": 257,
                          "evals": {"heldout": f"{DATA}/steps16_heldout.npz", "evaluation": f"{DATA}/arc_evaluation_16.npz"}}
        config["evals"] = [e for e in config["evals"] if e["split"] != "training"]
        configs[f"arc16_steps_{name}_s0"] = config
    # The same with the task's input as context (scripts/arc/trace_steps.py --context, models/neo_arc_context.py): steps whose grid
    # reads the input and at most one other grid; 489 steps, those of tasks 0-149 trained. Evaluation by scripts/arc/step_search.py.
    for name, book in (("free", 0), ("book", 512)):
        config = codes(1, book)
        trained = int((np.load(f"{DATA}/csteps16.npz")["source_task"] < 150).sum()) if Path(f"{DATA}/csteps16.npz").exists() else 1
        config["data"] = {**config["data"], "type": "arc_tasks_context", "train": f"{DATA}/csteps16_train.npz", "tasks": trained,
                          "evals": {"heldout": f"{DATA}/csteps16_heldout.npz"}}
        config["model"] = {**config["model"], "type": "neo_arc_context"}
        config["evals"] = []
        configs[f"arc16_csteps_{name}_s0"] = config
    # NEO as Learning to Theorize builds it (models/neo_arc_l2t.py): a program of codes chosen step by step from the current and
    # target states, the explanation length chosen by MDL, intermediate states hidden. re-ARC tasks 0-149 with all examples, as
    # arc16_ntasks150_s0 (the one-code baseline). Three runs that differ in one thing each: up to four steps with a codebook of 256,
    # one step only (the same parts as a one-code model), four steps with continuous codes. Executor of four layers applied once per
    # step; object encoder; the input as context. Evaluation by scripts/arc/l2t_eval.py.
    def l2t(name: str, steps: int, book: int) -> None:
        config = codes(1, book)
        config["data"] = {**config["data"], "tasks": 150, "evals": {"heldout": f"{DATA}/rearc_heldout_16.npz", "evaluation": f"{DATA}/arc_evaluation_16.npz"}}
        model = {k: v for k, v in config["model"].items() if k not in ("loops", "loop_detach")}
        model.update(type="neo_arc_l2t", steps=steps, mdl=0.95, grounding=0.1,
                     encoder={**model["encoder"], "type": "object_token_embed"}, executor={**model["executor"], "num_layers": 4})
        config["model"] = model
        config["evals"] = []
        configs[f"arc16_l2t_{name}_s0"] = config
    l2t("book", 4, 256)
    l2t("one", 1, 256)
    l2t("free", 4, 0)
    # Whole tasks mixed half and half with the one-step pairs of their programs (scripts/arc/trace_steps.py --context; steps of
    # tasks 0-149 only, the input as their context): the steps show single operations, the whole tasks ask for programs of them
    # with the intermediate states hidden. And the four-step model three times as long.
    mix = {key: (dict(value) if isinstance(value, dict) else value) for key, value in configs["arc16_l2t_book_s0"].items()}
    mix["data"] = {**{k: v for k, v in mix["data"].items() if k != "tasks"}, "type": "arc_tasks_context",
                   "train": [f"{DATA}/rearc_train_16_first150.npz", f"{DATA}/csteps16_train_first150.npz"], "shares": [0.5, 0.5], "named": [False, False]}
    configs["arc16_l2t_mix_s0"] = mix
    long = {key: (dict(value) if isinstance(value, dict) else value) for key, value in configs["arc16_l2t_book_s0"].items()}
    long["method"] = {**long["method"], "total_steps": 60000}
    long["model"] = {**long["model"], "anneal": [6000, 36000], "price_until": 24000}
    long["train"] = {**long["train"], "steps": 60000, "ckpt_every": 20000}
    configs["arc16_l2t_book_long_s0"] = long
    # Most tasks took all four steps (MDL 0.95 rarely picks a shorter one). A stronger push to short explanations (0.8), and the
    # continuous four-step model three times as long.
    configs["arc16_l2t_book_mdl08_s0"] = {**configs["arc16_l2t_book_s0"], "model": {**configs["arc16_l2t_book_s0"]["model"], "mdl": 0.8}}
    flong = {key: (dict(value) if isinstance(value, dict) else value) for key, value in configs["arc16_l2t_free_s0"].items()}
    flong["method"] = {**flong["method"], "total_steps": 60000}
    flong["train"] = {**flong["train"], "steps": 60000, "ckpt_every": 20000}
    configs["arc16_l2t_free_long_s0"] = flong
    # all 203 tasks that fit 16 cells: more known tasks, the ARC evaluation tasks as the only new tasks
    configs["arc16_l2t_book_all_s0"] = {**configs["arc16_l2t_book_s0"], "data": {**configs["arc16_l2t_book_s0"]["data"], "tasks": 203}}
    # the fair control of the three-times-longer step models: the one-code model on the same 150 tasks for 60,000 steps
    mono_long = {key: (dict(value) if isinstance(value, dict) else value) for key, value in configs["arc16_ntasks150_s0"].items()}
    mono_long["method"] = {**mono_long["method"], "total_steps": 60000}
    mono_long["train"] = {**mono_long["train"], "steps": 60000, "ckpt_every": 60000}
    mono_long["evals"] = []
    configs["arc16_mono_long_s0"] = mono_long
    # The complete model for ARC, as toy-NEO and Learning to Theorize together suggest: NEO with programs of up to six codes from a
    # codebook of 512, chosen step by step, the explanation length by MDL; the input as context; the state encoder that sees objects;
    # a looped four-layer executor. Trained on whole re-ARC tasks 0-149 (intermediate states hidden) mixed half and half with the
    # one-step pairs of their solution programs where index sets, objects and object sets are drawn as grids
    # (scripts/arc/trace_steps.py --context --typed): single operations shown at the grain the programs use. 30,000 steps.
    # Evaluated with the benchmark protocol (scripts/arc/task_adapt.py).
    full = {key: (dict(value) if isinstance(value, dict) else value) for key, value in configs["arc16_l2t_book_s0"].items()}
    full["data"] = {**{k: v for k, v in full["data"].items() if k != "tasks"}, "type": "arc_tasks_context",
                    "train": [f"{DATA}/rearc_train_16_first150.npz", f"{DATA}/tsteps16_train_first150.npz"], "shares": [0.5, 0.5], "named": [False, False]}
    full["model"] = {**full["model"], "steps": 6, "codebook": 512, "anneal": [3000, 18000], "price_until": 12000}
    full["method"] = {**full["method"], "total_steps": 30000}
    full["train"] = {**full["train"], "steps": 30000, "ckpt_every": 30000}
    configs["arc16_neo_full_s0"] = full
    # The same corrected after a review (2026-12-13 19:40): in the mixed model one-step pairs were explained by four-step programs
    # 82% of the time, so they taught no single operation, and the length weight 0.95 favours longer programs. Now one-step pairs
    # are explained by exactly one code, a shorter program wins ties (1.05), and a fifth of the tasks train a random length. Up to
    # four steps, 20,000 steps, three seeds.
    for seed in (0, 1, 2):
        fixed = {key: (dict(value) if isinstance(value, dict) else value) for key, value in full.items()}
        fixed["model"] = {**full["model"], "steps": 4, "anneal": [2000, 12000], "price_until": 8000, "mdl": 1.05, "explore": 0.2, "one_step_sources": [1]}
        fixed["data"] = {**full["data"], "seed": seed}
        fixed["method"] = {**full["method"], "total_steps": 20000}
        fixed["train"] = {**full["train"], "steps": 20000, "ckpt_every": 20000, "seed": seed}
        configs[f"arc16_neo_full2_s{seed}"] = fixed
    # For the performance number (the user's call, 2026-12-13 20:05: no more controls): the two step models trained longest
    # (60,000 steps on tasks 0-149) go on for 18,000 steps on all 203 tasks that fit 16 cells, half whole tasks and half the
    # typed one-step pairs of all their programs, with the corrected length choice. The codebook stays closed.
    for kind, start in (("book", "arc16_l2t_book_long_s0"), ("free", "arc16_l2t_free_long_s0")):
        final = {key: (dict(value) if isinstance(value, dict) else value) for key, value in configs[start].items()}
        final["data"] = {**{k: v for k, v in final["data"].items() if k != "tasks"}, "type": "arc_tasks_context",
                         "train": [f"{DATA}/rearc_train_16.npz", f"{DATA}/tsteps16.npz"], "shares": [0.5, 0.5], "named": [False, False]}
        final["model"] = {**final["model"], "mdl": 1.05, "explore": 0.2, "one_step_sources": [1], "anneal": [0, 1], "price_until": 0}
        final["method"] = {**final["method"], "lr": 2.0e-4, "total_steps": 18000, "warmup_ratio": 0.03}
        final["train"] = {**final["train"], "steps": 18000, "ckpt_every": 18000, "init_from": f"runs/{start}/ckpt/step-060000.pt"}
        final["evals"] = []
        configs[f"arc16_neo_final_{kind}_s0"] = final
    # Why the training tasks are not fitted. With the same model and 20,000 steps the training batches are solved 99% of the time
    # with 25 tasks and 52% with 150, 99.7% with 4 examples per task and 70% with all: the data outgrows either the number of
    # times each example is seen or the model. Same 100 tasks with all examples: three times the steps (ends at 20k, 40k and 60k
    # evaluated), or twice the width of programmer and executor at the same steps.
    base = configs["arc16_ntasks100_s0"]
    longer = {key: (dict(value) if isinstance(value, dict) else value) for key, value in base.items()}
    longer["method"] = {**base["method"], "total_steps": 60000}
    longer["train"] = {**base["train"], "steps": 60000, "ckpt_every": 20000}
    longer["evals"] = [{**e, "every": 20000 if e["name"] == "final" else 10000} for e in base["evals"]]
    configs["arc16_cap_steps60k_s0"] = longer
    wide = {key: (dict(value) if isinstance(value, dict) else value) for key, value in base.items()}
    model = {**base["model"]}
    model["programmer"] = {**model["programmer"], "d_model": 512, "d_ff": 2048}
    model["executor"] = {**model["executor"], "d_model": 512, "d_ff": 2048}
    wide["model"] = model
    configs["arc16_cap_wide_s0"] = wide
    for name, config in configs.items():
        (OUT / f"{name}.yaml").write_text(yaml.dump(config, Dumper=Flow, sort_keys=False, default_flow_style=None, width=200))
    print(f"{len(configs)} configs in {OUT}")


if __name__ == "__main__":
    main()
