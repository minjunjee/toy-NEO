s = F.normalize(program.codes.float(), dim=-1).cpu(); s = s @ s.t() >= 0.9; left = torch.ones(len(s), dtype=torch.bool); who = torch.zeros(len(s), dtype=torch.long); n = 0
while left.any():
    k = int((s & left[None]).sum(1).where(left, torch.tensor(-1)).argmax()); g = s[k] & left; who[g] = n; left &= ~g; n += 1
groups_ = collections.defaultdict(collections.Counter)
for k, row in zip([(t, i) for t in tasks for i in range(len(own[t][:4]))], who[codes].tolist()): groups_[k[0]][tuple(row)] += 1
common_ = {t: c.most_common(1)[0][0] for t, c in groups_.items()}
print("REVIEW near copies as one code:", n, "groups; tasks with codes 1-6 of another task", sum(v for v in collections.Counter(common_.values()).values() if v > 1), "| of B alone, 1-6:", sum(v for v in collections.Counter(p for t, p in common_.items() if t in {x[0] for x in chosen}).values() if v > 1), "of", len(chosen))
