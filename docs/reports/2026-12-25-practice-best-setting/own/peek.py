"""Is "same rule" the same in both directions, and what links 7468f01a with the mirror tasks? No network."""
import pickle, sys
sys.dont_write_bytecode = True; sys.path.insert(0, "/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_bank/src")
import kinds
R = pickle.load(open("data/rules.pkl", "rb")); s = R["same"]; print("one-sided:", [(a, b) for a in s for b in s[a] if a not in s.get(b, ())][:10])
for t in ("7468f01a", "67a3c6ac", "68b16354", "3c9b0459", "28bf18c6"): print(t, sorted(s[t]), {b: (int(R["solves"][b][t]), int(R["solves"][t][b])) for b in ("67a3c6ac", "68b16354", "3c9b0459", "1cf80156", "a740d043") if b != t})
print([k for k, v in pickle.load(open("data/ops.pkl", "rb"))["whole"].items() if "7468f01a" in v]); print([[kinds.general(o) for o, _ in l] for l in pickle.load(open("data/steps.pkl", "rb"))["tasks"].get("7468f01a", [])][:6])
