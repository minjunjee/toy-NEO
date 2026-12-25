"""Measure a saved training again:  python again.py <arm> <seed> <name>   (OTHERS etc. as in its training)"""
import sys, json, time; arm, seed, name = sys.argv[1:4]; sys.argv = ["train.py", arm, seed, "0"]
exec(open("train.py").read().split('if __name__ == "__main__":')[0]); net.load_state_dict(torch.load(f"out/{name}_s{seed}.pt")["net"]); t = time.time(); r = measure(full=True); print(json.dumps(r, indent=1), round(time.time() - t))
json.dump({**INFO, "name": name, "few choice": CHOICES[RC], "few action": ACTIONS[RA], **r}, open(f"out/{name}_s{seed}.json", "w"), indent=1)
