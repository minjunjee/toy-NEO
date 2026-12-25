cd "$(dirname "$0")"
./plant.sh none-l bank_practice.py '"bank-practice-v3"' '"bank-practice-v3"' l
./plant.sh colours_of_bank bank_practice.py 'self._paint if colours is None else np.asarray(colours)[self._paint]' 'self._paint' l
./plant.sh never_for_shown bank_practice.py 'rng.choices(self.where.get(op, b.where[op]), k=20)' 'rng.choices(b.where[op], k=20)' l
./plant.sh leaks_not_looked bank_practice.py '(goal[r] == 0)).all() or self._leaks(g, op, unseen)' '(goal[r] == 0)).all()' l
./plant.sh leaks_nowhere bank_practice.py 'if self._leaks(asked, op, unseen) or kind not in SIMPLE' 'if kind not in SIMPLE' l
./plant.sh held_kinds_not_barred bank_practice.py 'if k in HELD_OUT or never(k, t)' 'if k not in HELD_OUT and never(k, t)' l
./plant.sh rivals_ignored bank_practice.py 'not ((goal[r] == goal[op]) | (goal[r] == 0)).all()' 'False' l
./plant.sh asked_other_operation bank_practice.py 'p.pair(q["asked"], q["op"])' 'p.pair(q["asked"], p.every[q["kind"]][0])' l
./plant.sh shares_turned-l bank_practice.py 'w = FLOOR + 1 - kept[0] / kept[1].clamp(min=1)' 'w = FLOOR + kept[0] / kept[1].clamp(min=1)' l
