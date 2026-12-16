#!/usr/bin/env python3
"""SUPERSEDED on 2026-12-13: the poster is now edited by hand in docs/reports/2026-12-11-stream/poster/poster_src.html and built
by scripts/arc/build_poster.py (see the README.md of that folder). This script made the first version of that source and is
kept for the record; running it overwrites poster.html with the old template, which build_poster.py restores.

The poster as one self-contained HTML file (A0 portrait; print to PDF from a browser, the page size is set by the file).

Figures are embedded. The ARC performance block is read from docs/reports/2026-12-11-stream/poster/performance.json when it
exists: {"rows": [[label, value, note, highlight], ...], "headline": [[number, text], ...], "caption": ".."}.
With --preview a second file is written for viewing on a screen: the same sheet scaled to the window's width.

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
    "known": P / "known.png",
    "main": P / "main.png",
    "diagnosis": P / "diagnosis.png",
    "bench": P / "bench_compact.png",
}


def img(key: str) -> str:
    data = base64.b64encode(FIG[key].read_bytes()).decode()
    return f'<img src="data:image/png;base64,{data}" alt="{key}">'


CSS = """
@page { size: 841mm 1189mm; margin: 0 }
* { box-sizing: border-box }
html, body { margin: 0; padding: 0; background: #ffffff }
body { font-family: "Helvetica Neue", Helvetica, Arial, "DejaVu Sans", sans-serif; color: #1c2430 }
.sheet { width: 841mm; min-height: 1189mm; padding: 20mm 24mm 14mm; display: flex; flex-direction: column; gap: 9mm; background: #ffffff }
header { border-bottom: 1.6mm solid #1a56c4; padding-bottom: 7mm }
h1 { font-size: 22mm; line-height: 1.08; margin: 0 0 5mm; letter-spacing: -0.3mm; font-weight: 700 }
.by { font-size: 10.5mm; color: #45505f }
.by b { color: #1c2430 }
.intro h2 { font-size: 14mm; margin: 0 0 5mm }
.steps { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 9mm }
.step { background: #f3f6fb; border-radius: 3mm; padding: 6mm 6mm 5mm }
.step.last { background: #e6eefc }
.step svg { width: 100%; height: auto; display: block; margin-bottom: 4mm }
.step h3 { font-size: 10.5mm; margin: 0 0 2.5mm; font-weight: 700 }
.step h3 .n { color: #1a56c4; margin-right: 2mm }
.step p { font-size: 7.9mm; line-height: 1.34; margin: 0 }
.aside { font-size: 6.4mm; color: #55606e; margin: 2.5mm 0 0 }
.bridge { font-size: 9.2mm; line-height: 1.36; margin: 4mm 0 0 }
.bridge b { color: #1a56c4 }
.cols { display: grid; grid-template-columns: 1fr 1fr; gap: 12mm; flex: 1; min-height: 0 }
.col { display: flex; flex-direction: column; gap: 7mm; min-width: 0 }
section { border-top: 0.8mm solid #1c2430; padding-top: 4mm }
h2 { font-size: 12.5mm; margin: 0 0 3mm; font-weight: 700; letter-spacing: -0.1mm }
h2 .n { color: #1a56c4; margin-right: 3mm }
p, li { font-size: 8.4mm; line-height: 1.36; margin: 0 0 3mm }
ul { margin: 0; padding-left: 9mm }
figure { margin: 2mm 0 2mm }
figure img { width: 100%; display: block }
figure.slim img { width: 90%; margin: 0 auto }
figcaption { font-size: 6.8mm; color: #55606e; margin-top: 2mm; line-height: 1.3 }
table { border-collapse: collapse; width: 100%; font-size: 8.2mm; margin: 2mm 0 3mm }
th { text-align: left; font-weight: 600; color: #55606e; border-bottom: 0.5mm solid #1c2430; padding: 2mm 2mm; font-size: 7.4mm }
td { padding: 2.2mm 2mm; border-bottom: 0.25mm solid #d5dae1; vertical-align: top }
td.v, th.v { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap }
tr.hi td { background: #eaf1fd; font-weight: 700 }
.big { display: flex; gap: 10mm; align-items: center; margin: 2mm 0 4mm }
.big .num { font-size: 30mm; font-weight: 700; color: #1a56c4; line-height: 1; letter-spacing: -0.6mm }
.big .lab { font-size: 8.4mm; line-height: 1.3; color: #1c2430 }
.note { font-size: 6.8mm; color: #55606e; line-height: 1.3 }
footer { border-top: 0.5mm solid #c3c9d2; padding-top: 4mm; font-size: 6.4mm; color: #55606e; line-height: 1.35 }
"""


def strip(hide_state: bool, hide_actions: bool) -> str:
    """Three states of a one-object grid world and the two moves between them (up, then right); the middle state and the move
    labels can be covered. The last grid marks the cell the object started from, so the change is visible at a glance."""
    ink, blue, dark, faint = "#1c2430", "#1a56c4", "#1c2430", "#c3c9d2"
    cell, top = 12, 8

    def grid(x: float, at: tuple[int, int] | None, start: tuple[int, int] | None = None) -> str:
        if at is None:
            return (f'<rect x="{x}" y="{top}" width="36" height="36" rx="2" fill="{dark}"/>'
                    f'<text x="{x + 18}" y="{top + 25}" font-size="20" fill="#ffffff" text-anchor="middle" font-weight="700">?</text>')
        out = f'<rect x="{x}" y="{top}" width="36" height="36" rx="2" fill="#ffffff" stroke="{ink}" stroke-width="1.4"/>'
        for i in (1, 2):
            out += f'<line x1="{x + i * cell}" y1="{top}" x2="{x + i * cell}" y2="{top + 36}" stroke="{faint}" stroke-width="0.7"/>'
            out += f'<line x1="{x}" y1="{top + i * cell}" x2="{x + 36}" y2="{top + i * cell}" stroke="{faint}" stroke-width="0.7"/>'
        if start is not None:
            out += (f'<rect x="{x + start[1] * cell + 2.2}" y="{top + start[0] * cell + 2.2}" width="{cell - 4.4}" height="{cell - 4.4}" rx="1.5" fill="none" '
                    f'stroke="{blue}" stroke-width="0.9" stroke-dasharray="1.8 1.4"/>')
        return out + f'<rect x="{x + at[1] * cell + 2}" y="{top + at[0] * cell + 2}" width="{cell - 4}" height="{cell - 4}" rx="1.5" fill="{ink}"/>'

    def move(x: float, label: str) -> str:
        line = f'<line x1="{x}" y1="26" x2="{x + 52}" y2="26" stroke="{ink}" stroke-width="1.5"/><path d="M{x + 53} 26 l-7 -4 v8 z" fill="{ink}"/>'
        if hide_actions:
            return line + f'<rect x="{x + 13}" y="6" width="26" height="14" rx="2" fill="{dark}"/>'
        return line + f'<text x="{x + 26}" y="19" font-size="12.5" fill="{blue}" text-anchor="middle" font-weight="700">{label}</text>'

    head = '<svg viewBox="0 0 250 50" xmlns="http://www.w3.org/2000/svg" font-family="Helvetica, Arial, sans-serif">'
    if hide_state and hide_actions:      # only before and after: what lies between, and how many steps, is unknown
        between = (f'<line x1="47" y1="26" x2="202" y2="26" stroke="{ink}" stroke-width="1.5"/><path d="M203 26 l-7 -4 v8 z" fill="{ink}"/>'
                   f'<rect x="80" y="12" width="90" height="28" rx="3" fill="{dark}"/>'
                   f'<text x="125" y="33" font-size="19" fill="#ffffff" text-anchor="middle" font-weight="700" letter-spacing="7">???</text>')
        return f'{head}{grid(4, (2, 0))}{between}{grid(210, (1, 1), start=(2, 0))}</svg>'
    return f'{head}{grid(4, (2, 0))}{move(47, "up")}{grid(107, None if hide_state else (1, 0))}{move(150, "right")}{grid(210, (1, 1), start=(2, 0))}</svg>'


def performance() -> str:
    path = P / "performance.json"
    if not path.exists():
        return "<p><i>Performance numbers pending.</i></p>"
    d = json.loads(path.read_text())
    wide = any(r[2] for r in d["rows"])       # a third column only when some row has a setting of its own
    rows = "".join(f'<tr class="{"hi" if r[3:] and r[3] else ""}"><td>{r[0]}</td><td class="v">{r[1]}</td>{f"<td>{r[2]}</td>" if wide else ""}</tr>' for r in d["rows"])
    head = "".join(f'<div class="big"><div class="num">{n}</div><div class="lab">{t}</div></div>' for n, t in d.get("headline", []))
    context = (f'<figure>{img("bench")}<figcaption>{d["context"]}</figcaption></figure>' if d.get("context") else "")
    top = f'<tr><th>{d.get("rows_head", "Model")}</th><th class="v">Solved</th>{"<th>Setting</th>" if wide else ""}</tr>'
    return f'{head}<table>{top}{rows}</table><p class="note">{d.get("caption", "")}</p>{context}'


def steps_table() -> str:
    """The benchmark-protocol numbers of the 16-cell models, shown under the diagnosis: rows of [model, solved] in performance.json."""
    path = P / "performance.json"
    d = json.loads(path.read_text()) if path.exists() else {}
    if not d.get("steps"):
        return ""
    rows = "".join(f'<tr class="{"hi" if r[2:] and r[2] else ""}"><td>{r[0]}</td><td class="v">{r[1]}</td></tr>' for r in d["steps"])
    return f'<table><tr><th>{d.get("steps_head", "Model")}</th><th class="v">Solved</th></tr>{rows}</table>'


def sheet(author: str, affiliation: str) -> str:
    return f"""<div class="sheet">
<header>
<h1>Theories that accumulate:<br>making the next task cheaper with wake and sleep in NEO</h1>
<div class="by"><b>{author}</b> &nbsp;·&nbsp; {affiliation}</div>
</header>
<div class="intro">
<h2>Show a world model less, and it has to understand more</h2>
<div class="steps">
<div class="step">{strip(False, False)}<h3><span class="n">1</span>Predict the next state</h3>
<p>Told every state and every action, a world model answers every transition it has seen and almost none it has not. A transition that
follows from the rules it was shown (a step left undoes a step right) is answered at chance, at any model size, in any architecture.<sup>1</sup></p></div>
<div class="step">{strip(True, False)}<h3><span class="n">2</span>Hide the state</h3>
<p>Same model, same data, one thing taken away: the state in the middle. The model now has to carry its own estimate from step to step,
so what it learned about each action must fit together. It answers 96% of the held-out transitions.<sup>1</sup></p></div>
<div class="step last">{strip(True, True)}<h3><span class="n">3</span>Hide the action too: theorize</h3>
<p>Only before and after remain. Nothing says what happened, how many kinds of change exist, or how many steps it took. The model must
invent its own primitives and write a program of them that reproduces the change: an explanation it can run. That is a theory.<sup>2</sup></p></div>
</div>
<p class="aside">The pictures are an illustration in a grid world with one object, where the dashed cell is the start; each paper runs its own environments.</p>
<p class="bridge">A theory is judged by whether it transfers: read the program off one pair, run it from another start. NEO answers 93% of
combinations it never saw and 85% of programs longer than any in training, where one code per change answers none; it ends up with one code
for each of four moves, and nobody told it there were four.<sup>2</sup> <b>We ask the next question: can theories accumulate, so that the more
a learner knows, the cheaper its next task becomes?</b></p>
</div>
<div class="cols">
<div class="col">
<section><h2><span class="n">1</span>Method: wake with frozen weights, sleep through a gate</h2>
<figure class="slim">{img("arch")}<figcaption>(a) Awake, a program is searched one code per step and kept only if it reproduces every support pair.
(b) Codes are learned by trying every code on both pairs of a task and training the executor on the best one. (c) Asleep, the weights
are consolidated on replayed and dreamed programs, and an update is kept only if held-out tasks are still reproduced.</figcaption></figure>
<ul>
<li><b>Awake:</b> weights are frozen. Known codes are tried first; a new code is allocated in a fast memory only when no program of known codes is verified.</li>
<li><b>Asleep:</b> what could not be explained is learned into the weights while old tasks are replayed, so old theories survive.</li>
</ul></section>
<section><h2><span class="n">2</span>Controlled grid world: every sleep makes new tasks cheaper</h2>
<figure>{img("rounds")}<figcaption>Four wake phases of 800 tasks from 28 new primitives, a sleep between them; thin lines are three seeds.
Tasks from new primitives are solved 50% before any sleep and 82% after one (mean of three seeds). Known primitives stay above 99%, and the
wake phase needs fewer new codes each round (150, 49, 40, 33).</figcaption></figure>
<table><tr><th>What was checked</th><th class="v">Without</th><th class="v">With</th></tr>
<tr><td>Four primitives that collapse onto one code, separated by a price on overused codes (the two seeds that failed)</td><td class="v">35%, 37%</td><td class="v">95%, 98%</td></tr>
<tr><td>Growing from 24 to 52 primitives: accuracy on the new ones after 400 steps, against training from nothing</td><td class="v">0%</td><td class="v">49 to 64%</td></tr>
<tr><td>Old primitives after growing</td><td class="v"></td><td class="v">98 to 99%</td></tr>
</table></section>
<section><h2><span class="n">3</span>ARC-AGI-1: what a code means depends on what it is fitted to</h2>
<figure class="slim">{img("diagnosis")}<figcaption>Left: with one code per task the code only names its task; another task's code solves nothing.
Right: fitted to single steps of solution programs, a code becomes an operation that other tasks reuse.</figcaption></figure>
<p>One code for a whole change is the monolithic baseline of Learning to Theorize; codes become reusable only as steps of a program.
With per-task training, as the benchmark is run, programs of step codes have not yet raised accuracy over one code per task:</p>
{steps_table()}</section>
</div>
<div class="col">
<section><h2><span class="n">4</span>ARC-AGI-1: the more is known, the more is learned from four examples</h2>
<figure>{img("known")}<figcaption>Fifty unseen tasks are learned from 4 examples each in one sleep. A model that knows nothing only stores
the examples (4% on new inputs of the same tasks); knowing 150 tasks it reaches 30%.</figcaption></figure></section>
<section><h2><span class="n">5</span>Stacking 300 tasks in three sleeps</h2>
<figure>{img("main")}<figcaption>From 100 known tasks to 400. Each new block is learned faster than the last. With per-task training, as the
benchmark is run, the stacked model solves 31.9% of the 400 evaluation tasks against 28.5% for a control that spent the same steps on
its first 100 tasks (+3.4, 95% interval +0.4 to +6.4). Without replay in sleep, old tasks fall from 81% to 4%; with it they hold.</figcaption></figure></section>
<section><h2><span class="n">6</span>ARC-AGI-1 evaluation set</h2>
{performance()}
</section>
<section><h2><span class="n">7</span>Takeaways and limits</h2>
<ul>
<li>Sleep with replay keeps what is known; consolidated tasks become cheap; knowing more makes learning from few examples work.</li>
<li>A code fitted to whole tasks names its task; fitted to steps it becomes an operation other tasks reuse. With per-task training the two reach the same accuracy so far.</li>
<li>Limits: one seed for most ARC runs; step-program models run on a 16-cell canvas; a new primitive is still hard to learn from three examples.</li>
</ul></section>
</div>
</div>
<footer><sup>1</sup> Detkov and Thomson. Do World Models Learn Global Understanding? 2026. &nbsp; <sup>2</sup> Baek, Lee, Baek, Lee and Ahn. Learning to Theorize the
World from Observation. ICML 2026. &nbsp; RE-ARC: Hodel, 2024. &nbsp; ARC-AGI: Chollet, 2019.</footer>
</div>"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=P / "poster.html")
    parser.add_argument("--preview", type=Path)
    parser.add_argument("--author", default="Minjun Jee")
    parser.add_argument("--affiliation", default="MLML Lab, KAIST")
    args = parser.parse_args()
    body = sheet(args.author, args.affiliation)
    html = f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Theories that accumulate</title><style>{CSS}</style></head><body>{body}</body></html>'
    args.out.write_text(html)
    print(f"{args.out}: {len(html) / 1e6:.1f} MB")
    if args.preview:
        css = CSS.replace("@page { size: 841mm 1189mm; margin: 0 }", "").replace("html, body { margin: 0; padding: 0; background: #ffffff }", "")
        page = f"""<title>NEO Poster Draft</title>
<meta name="claude:viewport-fit-sides" content="cover">
<style>
:root {{ --bg: #e9ecf1; color-scheme: light }}
body {{ background: var(--bg); padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px)); padding-block: 16px }}
#fit {{ overflow: hidden; margin: 0 auto; background: #ffffff; box-shadow: 0 2px 14px rgba(20, 30, 50, .18) }}
#fit .sheet {{ transform-origin: 0 0 }}
{css}
</style>
<div id="fit">{body}</div>
<script>
(function () {{
  var box = document.getElementById('fit'), sheet = box.querySelector('.sheet');
  function fit() {{
    sheet.style.transform = 'none';
    var w = sheet.offsetWidth, h = sheet.offsetHeight, avail = box.parentElement.clientWidth - 32;
    var s = Math.min(1, avail / w);
    sheet.style.transform = 'scale(' + s + ')';
    box.style.width = (w * s) + 'px'; box.style.height = (h * s) + 'px';
  }}
  window.addEventListener('resize', fit); window.addEventListener('load', fit); fit();
}})();
</script>"""
        args.preview.write_text(page)


if __name__ == "__main__":
    main()
