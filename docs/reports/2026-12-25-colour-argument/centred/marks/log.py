"""The training log of a run with a colour beside its codes, epoch by epoch beside the same run without. No card needed, a second.

    python3 log.py <run or a trial's folder> [<control>] [every]        `every` prints all epochs; else every fifth and the last six

 whole     whole answers right in the training of that epoch, of this run, of the control and the difference; `three` is the difference over the last three epochs
 none      share of the pairs that name nothing, places 1 to 6            same    of two pairs of one task of which one names a colour: both name the same, place 6
 The control has the same training questions in the same order, but not a harder reading: this run reads its demonstrations in another colouring than it is asked in.
 Warnings (<<): two epochs running, none at place 6 above .85 or same under .55; `three` under -1.5: look at it with look.py. `three` under -4: stop.
"""
import re, sys
from pathlib import Path
R = Path("/data/minjun_dev/toy-NEO/runs_mdlarc"); given = [a for a in sys.argv[1:] if a != "every"]; run = given[0]
log = lambda r: Path(r) / "log" if r.startswith("/") else R / f"{r}.log"  # noqa: E731
control = given[1] if len(given) > 1 else "neo_on_arc_rearc_s42" if run.startswith("/") else re.sub(r"_colour.*(?=_s\d+$)", "", run)


def epochs(path):
    """{epoch: values}; what stands later in the file counts, so a run that was stopped and went on is read as it ended."""
    out = {}
    for line in path.read_text(errors="ignore").splitlines():
        if g := re.match(r"(codebook |epoch_stats )?epoch=(\d+) (?!step=)", line):
            out.setdefault(int(g[2]), {}).update({k if g[1] != "codebook " or k != "loss" else "book": v for k, v in re.findall(r"(\w+)=(\S+)", line)})
    return {n: v for n, v in out.items() if "exact_output_accuracy" in v and "none" in v or "exact_output_accuracy" in v and "nearest" in v}


a, b = epochs(log(run)), epochs(log(control)); number = lambda v: float(v.rstrip("%"))  # noqa: E731
place = lambda v, key: number(v[key].split("/")[5]) if key in v else None  # noqa: E731
if not a: sys.exit(f"{log(run)} has no finished epoch yet")
first, last = min(a), max(a); less = {n: number(a[n]["exact_output_accuracy"]) - number(b[n]["exact_output_accuracy"]) for n in a if n in b}; warned = {}
print(f"{run}\nbeside {control}: {len(a)} epochs, {first} to {last}\n\n epoch   loss (control)    whole (control)   less  three   none at places 1 to 6           same  colours  nearest (control)")
for n in sorted(a):
    v, c, words = a[n], b.get(n, {}), []; three = sum(less[m] for m in (n - 2, n - 1, n)) / 3 if all(m in less for m in (n - 2, n - 1, n)) else None
    dead = lambda m: m in a and place(a[m], "none") is not None and (place(a[m], "none") > .85 or place(a[m], "same_colour") < .55)  # noqa: E731
    if dead(n) and dead(n - 1): words.append("the place falls silent or names at random: look.py")
    if three is not None and n >= first + 4: words += ["whole answers far under the control: STOP"] if three < -4 else ["whole answers under the control: look.py"] if three < -1.5 else []
    if words: warned[n] = words
    if "every" in sys.argv or not n % 5 or n > last - 6 or words and n - 1 not in warned:
        s = v.get("same_colour", "").split("/")[-1] or "-"
        print(f"  {n:4} {number(v['loss']):.4f} ({c.get('loss', '-')})   {v['exact_output_accuracy']:>7} ({c.get('exact_output_accuracy', '-'):>7}) " + (f"{less[n]:+5.2f}" if n in less else "    -") + (f"  {three:+5.2f}" if three is not None else "      -")
              + f"   {v.get('none', '-'):<29}   {s:>4}  {v.get('colours', '-'):>5}    {v.get('nearest')} ({c.get('nearest', '-')})" + "".join(f"  << {w}" for w in words))
print("\nWARNINGS in", len(warned), "epochs, first", min(warned), "last", max(warned)) if warned else print("\nno warning")
later = [d for n, d in less.items() if n >= first + 4]
if later: print(f"mean difference in whole answers from epoch {first + 4}: {sum(later) / len(later):+.2f} over {len(later)} epochs")
