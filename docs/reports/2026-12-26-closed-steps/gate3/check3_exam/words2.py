"""the proposed count: practised words whose practised code is read by their own real tasks in >= 10% and >= 3 x as often as by tasks without the word"""
import json,sys
for f in ("../gate3/logs/at1855_on_gate2_few_right.json","../gate3/logs/at1855_on_gate2_colour_right.json","../gate3/gate3_on_gate2_few_right.json","../gate3/gate3_on_gate2_colour_right.json"):
    b=json.load(open(f))["third"]["(b) held real tasks"]; e=next(v for k,v in b.items() if k.startswith("each word")); w=[k for k,v in e.items() if len(v)==5 and v[3]>=10 and v[3]>=3*v[4]]; print(f.split("/")[-1], len(w),w,"of",sum(len(v)==5 for v in e.values()),"|",b["reads the code its word's practised tasks use"])
