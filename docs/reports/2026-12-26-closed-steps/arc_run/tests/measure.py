

# ----- only in a test folder (tests/full_size.sh): figures of every update, a file beside the log. Nothing of the training is changed but a wait for the card twice an update
def _measure():
    import json as _j
    out, plain, then = open("@OUT@", "a", buffering=1), Listed.update, [0.0]
    if torch.cuda.is_initialized():                                                   # others are on the same card: never more than 72 GiB
        torch.cuda.set_per_process_memory_fraction(72 * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory)
    GiB = lambda: round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)  # noqa: E731

    def update(self, use_amp):
        torch.cuda.synchronize(); now = time.perf_counter(); rest = GiB(); torch.cuda.reset_peak_memory_stats(); before = self.parts.clone()
        plain(self, use_amp)
        torch.cuda.synchronize(); end = time.perf_counter(); n, d = len(network_ := self.network()), (self.parts - before).tolist()
        after = float(torch.stack([p.grad.float().norm() for p in network_ if p.grad is not None]).norm())
        out.write(_j.dumps(dict(epoch=self.epoch + 1, at=self.at, u=round(self.u, 4), lists_s=round(end - now, 3), whole_s=round(now - then[0], 3) if then[0] else None, peak_lists=GiB(), peak_rest=rest, reserved=round(torch.cuda.memory_reserved() / 2 ** 30, 2),
                                length=round(float(self.lengths[-1]), 4), after_cut=round(after, 4), tensors=n, parts=[round(x, 5) for x in d])) + "\n")
        then[0] = now; torch.cuda.reset_peak_memory_stats()
    Listed.update = update


_measure()

