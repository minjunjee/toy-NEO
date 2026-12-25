import sys,time; sys.argv=["train.py","drawn","0","10"]
exec(open("train.py").read().split('if __name__ == "__main__":')[0])
for u in range(400):
    if u in (100,200,300,399): torch.cuda.synchronize(); print(u, round(time.time()-T,2) if u>100 else '', flush=True); T=time.time()
    loss, ch, raw, ok = loss_of(); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); net.count(raw.detach(), ch, False)
T=time.time()
for u in range(20): learn.draw(RULES[:192,0],RULES[:192,1])
torch.cuda.synchronize(); print('draw', (time.time()-T)/20)
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CUDA]) as pr:
    for u in range(5): loss, ch, raw, ok = loss_of(); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); net.count(raw.detach(), ch, False)
    torch.cuda.synchronize()
print(pr.key_averages().table(sort_by="cuda_time_total", row_limit=14, max_name_column_width=60))
