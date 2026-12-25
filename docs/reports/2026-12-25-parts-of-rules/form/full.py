import json,sys
for f in sys.argv[1:]:
    print(f); d=json.load(open(f))
    for k,v in d.items():
        if isinstance(v,dict): print("  ",k,v)
