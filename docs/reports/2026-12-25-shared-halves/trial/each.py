"""each half: right of the exam in arm <a>, beside the number of ARC tasks and its lines"""
import json,sys
n,p=sys.argv[1:3]; M=json.load(open(f"out/{n}.measure.json"))["rows"]; I=json.load(open("made/arms.json"))["parts"]
for f in ("choice","act"):
    e=M[f"{p} {f} alone"]["each half"]; o=M[f"{p} one fixed program, {f}"]["each half"]
    for h in sorted(e,key=lambda h:e[h][0]/e[h][1]): q=I[f][int(h)]; print(f,h,f"{e[h][0]}/{e[h][1]}","fixed",o.get(h,["-"])[0],"tasks",len(q["tasks"]),"lines",q["lines"],"bank" if "in the bank as" in q else "",q["text"].strip().replace("\n"," ; ")[:120])
