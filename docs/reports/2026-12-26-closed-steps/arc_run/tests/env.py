"""the switches of MANY, for a script that runs beside this tree: import env before anything of the tree"""
import json, os, sys
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")          # no card unless gpu.sh gives one
BUILD = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); MANY = "neo_on_arc_base_spliced_off_bank_all6_many_s42"; WORK = f"/data/minjun_dev/toy-NEO/arc/external/mdl_work/{MANY}"; ARC = BUILD + "/../final/arc"
RUN = "/data/minjun_dev/toy-NEO/runs_mdlarc/neo-on-arc-base-spliced-off-bank-all6-many-s42-d384-e330/pretrain"; INDEX = BUILD + "/scratch/lists.npz"
os.environ.update({**json.load(open(f"{WORK}/specs/neo/{MANY}.environment.json")), "MDLARC_NEO_LISTS": "4000", "MDLARC_NEO_LISTS_HALF": os.environ.get("HALF", "1"), "MDLARC_NEO_LISTS_PASTE": "1", "MDLARC_NEO_LISTS_WEIGHT": "0.6"})
sys.dont_write_bytecode = True; sys.path.insert(0, os.environ.get("TREE", BUILD + "/tree") + "/src")
