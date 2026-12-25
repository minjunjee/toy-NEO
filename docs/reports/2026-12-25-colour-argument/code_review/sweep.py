for limit in (0.7, 0.8, 0.9, 0.95, 0.99):
    kept, chance = ((cos(a, b) >= limit).float().mean(1).tolist() for a, b in ((codes_b, codes_c), (codes_b, codes_b[roll])))
    print("REVIEW limit", limit, "stay", over_tasks(dict(zip(names_of, kept))), "chance", round(100 * sum(chance) / len(chance), 1))
