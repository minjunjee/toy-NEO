"""(a) CPU, full precision. python -B a_off.py <tree> <out.pt> [further questions an epoch]: two epochs of train.train_one_epoch on small files with the switches and the schedule of the finished run. Keeps every loss, the gradients of the
first two updates, all weights at the end, the log and the state of the random numbers. compare_cpu.py compares two such files to the last bit."""
import sys, io, contextlib; sys.dont_write_bytecode = True
import harness as H
tree, out, many = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0; H.switches(**(H.further(many) if many else {})); sys.path.insert(0, tree + "/src")
import torch, build, train, neo_program, tinytransformer as tt; torch.set_num_threads(8); train.BOOK_RESTART_EVERY, neo_program.FADE = 5, 0.5; H.cpu(tt, build)
model, ds, loader, lengths, args = H.made(tree, **{**H.SMALL, **H.small_files(H.OUT / "small40", 40, 12), "epochs": 2}); n = args.gradient_accumulation_steps
kept = dict(losses=[], gradients=[], lr=[]); optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9); schedule = train._FractionalLambdaLR(optimizer, train._base_lr_schedule(args, optimizer)); step_ = optimizer.step
def step(*a, **k):
    if len(kept["gradients"]) < 2: kept["gradients"].append({x: p.grad.clone() for x, p in model.named_parameters() if p.grad is not None})
    kept["lr"].append(optimizer.param_groups[0]["lr"]); return step_(*a, **k)
optimizer.step = step
model.register_forward_hook(lambda m, given, got: kept["losses"].append({k: got[k].detach().clone() for k in ("loss", "output_loss", "mtp_loss", "loop_exit_loss", "code_loss", "added_loss", "added_mtp_loss", "added_code_loss", "added_right", "added_sums") if k in got}))
extra = {}
if many: import more_tasks; extra["more"] = H.quiet(more_tasks, ds, lengths, n, int(args.seed))
text, at = io.StringIO(), 0
with contextlib.redirect_stdout(text):
    for e in range(2):
        loader.augmentor.set_epoch(e); loader.batch_sampler.set_epoch(e)
        at = train.train_one_epoch(model, loader, optimizer, torch.device("cpu"), args.grad_clip, gradient_accumulation_steps=n, start_step=at, scheduler=schedule, epoch=e, steps_per_epoch=lengths[e], total_epochs=2, mtp_decay=args.mtp_decay, train_log_mode=args.train_log_mode, log_location="terminal", **extra)
kept.update(weights={k: v.clone() for k, v in model.state_dict().items()}, log=text.getvalue(), step=at, random=torch.get_rng_state(), bank_counts=ds.bank_counts.clone()); torch.save(kept, out); print(kept["log"]); print("batches", lengths, "forward passes", len(kept["losses"]), "updates", len(kept["lr"]))
