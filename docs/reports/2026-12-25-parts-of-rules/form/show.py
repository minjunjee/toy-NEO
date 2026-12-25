import json,sys
for f in sys.argv[1:]:
    print(f)
    for l in open(f):
        try: d=json.loads(l)
        except Exception: continue
        if 'u' in d: print(d['u'],d['s'],d['loss'],[round(v,1) for v in d["training, own choice/answer, others choice/answer"]],' '.join(f"{k}: {v['answer']}/{v['choice']}" for k,v in d.items() if k in('met, own','met, others','never, own','never, others')))
