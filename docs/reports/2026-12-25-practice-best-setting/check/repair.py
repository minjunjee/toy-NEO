"""CPU. Does one changed line (bank_practice.py 99) keep the never-practised kinds out? 6000 draws, before and after."""
import json, os, random, sys; from pathlib import Path; sys.dont_write_bytecode = True
RUN = "neo_on_arc_rearc_all6_s42"; os.environ.update(json.loads(Path(f"/data/minjun_dev/toy-NEO/arc/external/mdl_work/{RUN}/specs/neo/{RUN}.environment.json").read_text()), CUDA_VISIBLE_DEVICES="", MDLARC_NEO_BANK="8", MDLARC_NEO_BANK_WEIGHT="0.5"); sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tree/mdlARC_neo_bank_beside/src"))
import numpy as np, bank_practice as BP
p = BP.practice(True); t = p.bank.table; held = [i for k in BP.HELD_OUT for i in p.every[k]]; print("operations of the five kinds", len(held), "| filled on pool grids beyond the first 1738:", [int((t[1738:, i] != 0).sum()) for i in held[:4]])
def look(name):
    whole = asked = 0; by = {}
    for s in range(6000): q = p.draw(s, weights=[1 / 27] * 27, colours=random.Random(s).sample(range(10), 10)); r = t[[*q["shown"], q["asked"]]]; same = r[:, held] == r[:, [q["op"]]]; whole += same.all(0).any(); asked += same[-1].any(); by[q["kind"]] = by.get(q["kind"], 0) + 1
    print(name, "| whole question is a never-practised kind", int(whole), "| asked pair is", int(asked), "| kinds drawn, least and most", min(by.values()), max(by.values()))
look("as built"); p.not_here = {x: np.array([i for k in BP.DRAWN + BP.HELD_OUT if k in BP.HELD_OUT or BP.never(k, x) for i in p.every[k]], int) for x in p.not_here}; look("repaired")
