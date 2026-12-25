import json,sys
D=sys.argv[1]; a=json.load(open(D+"/design/out/long_list.json")); b=json.load(open(D+"/attack_meaning/out/list_vectors.json")); o=json.load(open(D+"/design/out/long_one.json"))
print({k:(a[k],b[k]) for k in ("steps_done","tokens","questions","seconds")})
for g in ("practised","pairing never met","new act","new choice"):
    print("==",g)
    for n in a["after"][g]:
        x=a["after"][g][n]
        if isinstance(x,list): y=b["after"][g][n]; print(f"{n[:95]:95s} codes {x[0]:4d}/{x[1]} {100*x[0]/x[1]:5.1f}   none {y[0]:4d}/{y[1]} {100*y[0]/y[1]:5.1f}")
