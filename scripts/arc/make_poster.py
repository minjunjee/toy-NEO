#!/usr/bin/env python3
"""The poster as one self-contained HTML file (A0 portrait; print to PDF from a browser, the page size is set by the file).

Figures are embedded. The ARC performance block is read from docs/reports/2026-12-11-stream/poster/performance.json when it
exists: {"rows": [[label, value, note], ...], "headline": "..", "caption": ".."}.

    python scripts/arc/make_poster.py --out docs/reports/2026-12-11-stream/poster/poster.html
"""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
P = REPO / "docs" / "reports" / "2026-12-11-stream" / "poster"
FIG = {
    "arch": REPO / "docs" / "figures" / "neo_architecture.png",
    "rounds": REPO / "docs" / "reports" / "2026-11-27-memory" / "rounds.png",
    "replay": P / "replay.png",
    "known": P / "known.png",
    "main": P / "main.png",
    "diagnosis": P / "diagnosis.png",
}


def img(key: str) -> str:
    data = base64.b64encode(FIG[key].read_bytes()).decode()
    return f'<img src="data:image/png;base64,{data}" alt="{key}">'


CSS = """
@page { size: 841mm 1189mm; margin: 0 }
* { box-sizing: border-box }
html, body { margin: 0; padding: 0; background: #ffffff }
body { font-family: "Helvetica Neue", Helvetica, Arial, "DejaVu Sans", sans-serif; color: #1c2430 }
.sheet { width: 841mm; min-height: 1189mm; padding: 22mm 24mm 18mm; display: flex; flex-direction: column; gap: 9mm }
header { border-bottom: 1.6mm solid #1a56c4; padding-bottom: 8mm }
h1 { font-size: 25mm; line-height: 1.08; margin: 0 0 5mm; letter-spacing: -0.3mm; font-weight: 700 }
.by { font-size: 10.5mm; color: #45505f }
.by b { color: #1c2430 }
.lead { font-size: 11mm; line-height: 1.32; margin-top: 5mm; color: #1c2430; max-width: 760mm }
.cols { display: grid; grid-template-columns: 1fr 1fr; gap: 12mm; flex: 1; min-height: 0 }
.col { display: flex; flex-direction: column; gap: 8mm; min-width: 0 }
section { border-top: 0.8mm solid #1c2430; padding-top: 4mm }
h2 { font-size: 12.5mm; margin: 0 0 3mm; font-weight: 700; letter-spacing: -0.1mm }
h2 .n { color: #1a56c4; margin-right: 3mm }
p, li { font-size: 8.4mm; line-height: 1.36; margin: 0 0 3mm }
ul { margin: 0; padding-left: 9mm }
figure { margin: 2mm 0 2mm }
figure img { width: 100%; display: block }
figcaption { font-size: 6.8mm; color: #55606e; margin-top: 2mm; line-height: 1.3 }
table { border-collapse: collapse; width: 100%; font-size: 8.2mm; margin: 2mm 0 3mm }
th { text-align: left; font-weight: 600; color: #55606e; border-bottom: 0.5mm solid #1c2430; padding: 2mm 2mm; font-size: 7.4mm }
td { padding: 2.2mm 2mm; border-bottom: 0.25mm solid #d5dae1; vertical-align: top }
td.v, th.v { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap }
tr.hi td { background: #eaf1fd; font-weight: 700 }
.big { display: flex; gap: 10mm; align-items: baseline; margin: 2mm 0 4mm }
.big .num { font-size: 30mm; font-weight: 700; color: #1a56c4; line-height: 1; letter-spacing: -0.6mm }
.big .lab { font-size: 8.4mm; line-height: 1.3; color: #1c2430 }
.two { display: grid; grid-template-columns: 1fr 1fr; gap: 8mm }
.note { font-size: 6.8mm; color: #55606e; line-height: 1.3 }
footer { border-top: 0.5mm solid #c3c9d2; padding-top: 4mm; font-size: 6.6mm; color: #55606e; display: flex; justify-content: space-between; gap: 10mm }
"""


def performance() -> str:
    path = P / "performance.json"
    if not path.exists():
        return "<p><i>Performance numbers pending.</i></p>"
    d = json.loads(path.read_text())
    rows = "".join(f'<tr class="{"hi" if r[3:] and r[3] else ""}"><td>{r[0]}</td><td class="v">{r[1]}</td><td>{r[2]}</td></tr>' for r in d["rows"])
    head = "".join(f'<div class="big"><div class="num">{n}</div><div class="lab">{t}</div></div>' for n, t in d.get("headline", []))
    return f'{head}<table><tr><th>Model</th><th class="v">Solved</th><th>Setting</th></tr>{rows}</table><p class="note">{d.get("caption", "")}</p>'


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=P / "poster.html")
    parser.add_argument("--author", default="Minjun Jee")
    parser.add_argument("--affiliation", default="MLML Lab, KAIST")
    args = parser.parse_args()
    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>NEO: knowledge that makes the next task cheaper</title>
<style>{CSS}</style></head><body><div class="sheet">
<header>
<h1>Knowledge that makes the next task cheaper:<br>wake, sleep and programs of reusable codes in NEO</h1>
<div class="by"><b>{args.author}</b> &nbsp;·&nbsp; {args.affiliation}</div>
<div class="lead">A learner should find a new task cheaper the more it already knows. NEO explains a before-and-after observation with a
program of discrete codes; we add a wake phase that reuses codes without changing weights and a sleep phase that consolidates with replay,
verify each piece in a controlled grid world, and take the system to ARC-AGI-1.</div>
</header>
<div class="cols">
<div class="col">
<section><h2><span class="n">1</span>Method: wake with frozen weights, sleep through a gate</h2>
<figure>{img("arch")}<figcaption>(a) Awake, a program is searched one code per step and kept only if it reproduces every support pair.
(b) Codes are learned by trying every code on both pairs of a task and training the executor on the best one. (c) Asleep, the weights
are consolidated on replayed and dreamed programs, and an update is kept only if held-out tasks are still reproduced.</figcaption></figure>
<ul>
<li><b>Programmer</b> reads the current and target states and proposes the next code; the <b>executor</b> applies one code per step.</li>
<li><b>Awake:</b> weights are frozen. Existing codes are tried first; a new code is allocated in a fast memory only when none is verified.</li>
<li><b>Asleep:</b> tasks the model could not explain are learned into the weights, old tasks are replayed.</li>
</ul></section>
<section><h2><span class="n">2</span>Controlled grid world: every sleep makes new tasks cheaper</h2>
<figure>{img("rounds")}<figcaption>Four wake phases of 800 tasks from 28 new primitives, a sleep between them; thin lines are three seeds.
Tasks from new primitives are solved 50% before any sleep and 82% after one (mean of three seeds). Known primitives stay above 99%, and the wake
phase needs fewer new codes each round (150, 49, 40, 33).</figcaption></figure>
<table><tr><th>What was checked</th><th class="v">Without</th><th class="v">With</th></tr>
<tr><td>Four primitives that collapse onto one code, separated by a price on overused codes (two seeds that failed)</td><td class="v">35%, 37%</td><td class="v">95%, 98%</td></tr>
<tr><td>Growing from 24 to 52 primitives: accuracy on the new ones after 400 steps, against training from nothing</td><td class="v">0%</td><td class="v">49 to 64%</td></tr>
<tr><td>Old primitives after growing</td><td class="v"></td><td class="v">98 to 99%</td></tr>
</table></section>
<section><h2><span class="n">3</span>What a code means depends on what it is fitted to</h2>
<figure>{img("diagnosis")}<figcaption>ARC-AGI-1. Left: with one code per task the code only names its task: another task's code solves
nothing. Right: fitted to single steps of solution programs, a code becomes an operation that other tasks reuse.</figcaption></figure>
<p>One code for a whole observation pair is the monolithic baseline of Learning to Theorize. Programs of several codes, one per step,
are what lets knowledge be reused.</p></section>
<section><h2><span class="n">8</span>Takeaways and limits</h2>
<ul>
<li>Replay in sleep keeps knowledge; consolidated tasks become cheap; knowledge makes learning from few examples work.</li>
<li>Knowledge transfers when codes are operations, not task names: fit codes to steps, compose them into programs.</li>
<li>Limits: one seed for most ARC runs; the step-program models run on a 16-cell canvas; a new primitive is still hard to learn from three examples.</li>
</ul></section>
</div>
<div class="col">
<section><h2><span class="n">4</span>ARC-AGI-1: old knowledge survives what is replayed</h2>
<figure>{img("replay")}<figcaption>Tasks are met in blocks of 100 and consolidated in sleep. Without replay the training tasks fall from 81%
to 4% in three sleeps; with replay they hold near 77% while the stacked tasks become solvable with no adaptation.</figcaption></figure></section>
<section><h2><span class="n">5</span>The more is known, the more is learned from four examples</h2>
<figure>{img("known")}<figcaption>Fifty unseen tasks are learned from 4 examples each in one sleep. A model that knows nothing only stores
the examples (4% on new inputs of the same tasks); knowing 150 tasks it reaches 30%.</figcaption></figure></section>
<section><h2><span class="n">6</span>Stacking 300 tasks in three sleeps</h2>
<figure>{img("main")}<figcaption>From 100 known tasks to 400. New blocks are learned faster in each sleep. With per-task training, as the
benchmark is run, the stacked model solves 31.9% of the 400 evaluation tasks against 28.5% for a control that spent the same steps on
its first 100 tasks (+3.4, 95% interval +0.4 to +6.4).</figcaption></figure></section>
<section><h2><span class="n">7</span>ARC-AGI-1 evaluation set</h2>
{performance()}
</section>

</div>
</div>
<footer><div>NEO: Baek, Lee, Baek, Lee, Ahn. Learning to Theorize the World from Observation. ICML 2026. &nbsp; RE-ARC: Hodel, 2024. &nbsp; ARC-AGI: Chollet, 2019.</div><div>{args.affiliation}</div></footer>
</div></body></html>"""
    args.out.write_text(html)
    print(f"{args.out}: {len(html) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
