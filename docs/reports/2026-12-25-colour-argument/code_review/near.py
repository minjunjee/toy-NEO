# and: codes replaced by their numbers say little when many codes are near copies; the cosine between the two codes instead of "the same number", beside that of different tasks
cos = lambda x, y: (F.normalize(program.codes.float(), dim=-1).cpu()[x] * F.normalize(program.codes.float(), dim=-1).cpu()[y]).sum(-1)  # noqa: E731
roll = torch.randperm(len(codes_b), generator=torch.Generator().manual_seed(0))
print("REVIEW cosine of the two codes, B:", round(float(cos(codes_b, codes_c).mean()), 3), "| codes of two unrelated pairs:", round(float(cos(codes_b, codes_b[roll]).mean()), 3))
if ARGUMENT:
    key_of = keys = [(t, j) for t, c, c2, c3, pairs, asked, *_ in chosen for j in range(len(asked))]
    q = []; at = 0
    for t, c, c2, c3, pairs, asked, pairs2, asked2 in chosen:
        r = slice(at, at + len(pairs)); at += len(pairs)
        s = (at * 7) % (len(codes_b) - 8)                                # the codes of other tasks, the colours its own
        q += [(pairs, x, codes_b[[(s + i) % len(codes_b) for i in range(len(pairs))]], names_b[r]) for x in asked]
    got = right(q); print("REVIEW another task's codes with its own colours, of those right before:", over_tasks({k: float(g) for k, g, b in zip(keys, got, before) if b}))
same_or_copy = (cos(codes_b, codes_c) >= 0.9).float().mean(1).tolist(); names_of = [(x[0], i) for x in chosen for i in range(len(x[4]))]
print("REVIEW codes that stay or become a near copy (cosine 0.9 or more), B:", over_tasks(dict(zip(names_of, same_or_copy))), "| by chance", round(100 * float((cos(codes_b, codes_b[roll]) >= 0.9).float().mean()), 1), "| pair programs wholly so:", round(100 * sum(v == 1 for v in same_or_copy) / len(same_or_copy), 1))
