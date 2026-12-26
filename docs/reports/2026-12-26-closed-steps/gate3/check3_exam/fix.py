t=open("../gate3/gate3.py").read()
def rep(a,b):
    global t; assert t.count(a)==1,(t.count(a),a); t=t.replace(a,b)
rep('"(c) one fixed code a practised word, marks right >= 70": (c, c >= 70)}; two =',
    '"(c) one fixed code a practised word, marks right >= 70": (c, c >= 70), "(b2) practised words whose practised code their own real tasks read, in >= 10% and >= 3 x as often as tasks without the word: >= 10 of 20": (w2, w2 >= 10)}; two =')
rep('    f = f"{OWN3}/gate3_on_gate2_{ARM}_right.json"; before =',
    '    w2 = sum(len(v) == 5 and v[3] >= 10 and v[3] >= round(3 * v[4], 1) for k_, e in o["third"]["(b) held real tasks"].items() if k_.startswith("each word") for v in e.values())\n    f = f"{OWN3}/gate3_on_gate2_{ARM}_right.json"; before =')
open("gate3_fixed.py","w").write(t)
