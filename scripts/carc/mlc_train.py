#!/usr/bin/env python3
"""Train and test the published Compositional-ARC baseline (the MLC transformer, github.com/mainlp/C-ARC, cloned to --repo) with
its own hyperparameters, on files written by scripts/carc/mlc_data.py. What differs from the authors' scripts/train_mlc.py:
the weights can start from an earlier run (`--init`, for training in phases), the number of study positions is fixed at 12
(the test episodes have 12; a phase's episodes may have fewer), nothing is logged to wandb, and the final weights and the
test metrics are written to --out.

    python scripts/carc/mlc_train.py --data /data/minjun_dev/ext/mlc_data/joint --name joint --epochs 30 --seed 0 --out runs/mlc_joint_s0
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", type=Path, default=Path("/data/minjun_dev/ext/C-ARC"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--init", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit-batches", type=float, default=1.0, help="share of each epoch's batches (for timing)")
    parser.add_argument("--precision", default="32", help="'32' as the authors, or 'bf16-mixed'")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--val-every", type=int, default=5, help="epochs between validations (single-rule queries of held-out episodes)")
    parser.add_argument("--stop-after", type=int, help="stop after this many epochs while the schedules run for --epochs: the first epochs of a longer run, as the authors' 300-epoch run had them")
    parser.add_argument("--split-batch", type=int, default=2, help="the authors' batch of 200 is run as this many smaller batches with the gradient accumulated, to fit in memory")
    ours = parser.parse_args()
    sys.path.insert(0, str(ours.repo)); sys.path.insert(0, str(ours.repo / "scripts"))
    import ast
    import pytorch_lightning as pl
    source = (ours.repo / "scripts" / "train_mlc.py").read_text()  # only its argument parser: the script's other imports pull in wandb plotting
    tree = ast.parse(source)
    space: dict = {"argparse": argparse}
    exec(compile(ast.Module([n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "parse_arguments"], type_ignores=[]), "train_mlc.py", "exec"), space)
    from vmlc.data_prep.datamodule import LitDataModule
    from vmlc.data_prep.patch_tokenizer import PatchTokenizer
    from vmlc.model.model import LitModel
    sys.argv = ["train_mlc.py", "--data_dir", str(ours.data), "--data_file_name", ours.name, "--nepochs", str(ours.epochs), "--batch_size", "200", "--seed", str(ours.seed), "--checkpoint_dir", str(ours.out)]
    args = space["parse_arguments"]()                   # the authors' defaults for everything else
    pl.seed_everything(args.seed)
    if args.matmul_precision is not None:
        torch.set_float32_matmul_precision(args.matmul_precision)
    tokenizer = PatchTokenizer(patch_size=args.patch_size, max_value=9, grid_size=10)
    small = args.batch_size // ours.split_batch                 # same examples per weight update as the authors' setting
    data = LitDataModule(data_dir=str(ours.data), data_file_name=ours.name, tokenizer=tokenizer, batch_size=small, p_noise=args.p_noise,
                         with_copy_task=args.with_copy_task, num_workers=ours.workers, prefetch_factor=2)
    data.setup()
    start = time.time()
    model = LitModel(hidden_size=args.emb_size, output_size=tokenizer.vocab_size, PAD_idx_input=tokenizer.PAD_idx, PAD_idx_output=tokenizer.PAD_idx,
                     nlayers_encoder=args.nlayers_encoder, nlayers_decoder=args.nlayers_decoder, ff_mult=args.ff_mult, dropout_p=args.dropout, activation=args.act,
                     grid_size=(10, 10), patch_size=(args.patch_size, args.patch_size), num_support=12, lr=args.lr, lr_end_factor=args.lr_end_factor,
                     nepochs=args.nepochs, batch_size=small, max_length=args.max_length, all_zero_token_idx=tokenizer.zero_token_id,
                     zero_token_weight=args.zero_token_weight)
    if ours.init:
        model.load_state_dict(torch.load(ours.init, map_location="cpu"))
    class EveryEpoch(pl.Callback):                       # the metrics at the end of every epoch, to see whether and when training moves
        def on_train_epoch_end(self, trainer, module):
            m = {k: round(float(v), 5) for k, v in trainer.callback_metrics.items() if k.endswith(("loss", "query_acc"))}
            print(json.dumps({"epoch": trainer.current_epoch, "seconds": round(time.time() - start), "lr": trainer.optimizers[0].param_groups[0]["lr"], **m}), flush=True)
            if ours.stop_after and trainer.current_epoch + 1 >= ours.stop_after:
                trainer.should_stop = True
    trainer = pl.Trainer(callbacks=[EveryEpoch()], max_epochs=args.nepochs, accelerator="gpu", devices=1, precision=ours.precision, logger=False, enable_checkpointing=False, enable_progress_bar=False,
                         accumulate_grad_batches=args.batch_hold_update * ours.split_batch, check_val_every_n_epoch=ours.val_every, num_sanity_val_steps=0,
                         limit_train_batches=ours.limit_batches)
    trainer.fit(model, datamodule=data)
    seconds = time.time() - start
    ours.out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ours.out / "model.pt")
    val = {k: float(v) for k, v in trainer.callback_metrics.items()}
    data.setup("test")
    test = trainer.test(model, datamodule=data, verbose=False)[0]
    parameters = sum(p.numel() for p in model.parameters())
    out = {"data": ours.name, "epochs": ours.epochs, "precision": ours.precision, "seed": ours.seed, "init": str(ours.init) if ours.init else None, "train seconds": round(seconds),
           "parameters": parameters, "last validation": val, "test": {k: float(v) for k, v in test.items()}}
    (ours.out / "result.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"data": ours.name, "seed": ours.seed, "seconds": round(seconds), "parameters": parameters,
                      "val query acc": val.get("val/query_acc"), "test query acc": test.get("test/query_acc")}))


if __name__ == "__main__":
    main()
