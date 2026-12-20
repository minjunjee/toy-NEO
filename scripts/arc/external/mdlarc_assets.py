#!/usr/bin/env python3
"""Lay the four public datasets, already on disk at the commits mdlARC pins, out as mdlARC's assets_tmp, then group them with the
repository's own grouping functions (dataset_building_scripts/download_and_group.py). No network.

Not run yet: running code of the downloaded repository needs the user's permission (docs/reports/2026-12-21-arc-agi-1-base.md).

    <venv>/bin/python scripts/arc/external/mdlarc_assets.py /data/minjun_dev/toy-NEO/arc /data/minjun_dev/toy-NEO/arc/external/mdlARC

Pinned commits (download_and_group.py): ARC-AGI 399030444e0ab0cc8b4e199870fb20b863846f34, ARC-AGI-2
f3283f727488ad98fe575ea6a5ac981e4a188e49, ConceptARC 0e67da6af879e4bad3d7cd3c196e8d551b445725, re-arc
e5b7f1d06362a76f9d3b8c25154ff1fafca897ce.
"""
import shutil
import sys
import zipfile
from pathlib import Path

arc_root, repo = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(repo / "dataset_building_scripts"))
import download_and_group as g  # noqa: E402

A = g.ASSETS
assert A == repo / "assets_tmp"
for name, src in (("ARC-1", arc_root / "ARC-AGI" / "data"), ("ARC-2", arc_root / "ARC-AGI-2" / "data")):
    dst = A / name / "raw"
    if dst.exists():
        shutil.rmtree(dst)
    for split in ("training", "evaluation"):
        (dst / split).mkdir(parents=True)
        for p in sorted((src / split).glob("*.json")):
            shutil.copy(p, dst / split / p.name)
dst = A / "ConceptARC" / "raw"
if dst.exists():
    shutil.rmtree(dst)
corpus = arc_root / "ConceptARC" / "corpus"
for p in sorted(corpus.rglob("*.json")):
    out = dst / p.relative_to(corpus)
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(p, out)
dst = A / "RE-ARC" / "tasks"
if dst.exists():
    shutil.rmtree(dst)
dst.mkdir(parents=True)
with zipfile.ZipFile(arc_root / "re-arc" / "re_arc.zip") as zf:
    for name in zf.namelist():
        if name.startswith("re_arc/tasks") and name.endswith(".json"):
            (dst / Path(name).name).write_bytes(zf.read(name))
g.group_arc("ARC-1", "arc1")
g.group_arc("ARC-2", "arc2")
g.filter_overlaps()
g.group_concept()
print({d.name: sorted(p.name for p in d.iterdir())[:8] for d in sorted(A.iterdir()) if d.is_dir()})
print("RE-ARC task files", len(list(dst.glob("*.json"))))
