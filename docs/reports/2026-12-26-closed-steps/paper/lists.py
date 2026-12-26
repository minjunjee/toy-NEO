import pickle
d=pickle.load(open("/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/added_practice/cause/lists.pkl","rb"))
print(type(d), len(d)); 
if isinstance(d,dict):
    for k,v in d.items(): print(k,type(v),len(v) if hasattr(v,'__len__') else v)
P="/data/minjun_dev/toy-NEO/arc/external/mdl_work/neo_on_arc_base_spliced_off_bank_all6_many_s42/pool"
h=open(P+"/held_old.txt").read().split(); print(len(h),h[:3]); print(len(open(P+"/many.txt").read().split()))
