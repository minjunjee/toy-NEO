cd "$(dirname "$0")"
./plant.sh none2 bank_practice.py 'FLOOR, FADE = "bank-practice-v2", 1500, 0.1, 0.5' 'FLOOR, FADE = "bank-practice-v2", 1500, 0.1, 0.5' l
./plant.sh colours_of_bank bank_practice.py 'self._paint if colours is None else np.asarray(colours)[self._paint]' 'self._paint' l
./plant.sh never_for_shown bank_practice.py 'rng.choices(self.where.get(op, b.where[op]), k=20)' 'rng.choices(b.where[op], k=20)' l
./plant.sh leaks_not_looked bank_practice.py 'self.task[g] in tasks or not ((goal[r] == goal[op]) | (goal[r] == 0)).all() or self._leaks(g, op, unseen)' 'self.task[g] in tasks or not ((goal[r] == goal[op]) | (goal[r] == 0)).all()' l
./plant.sh leaks_nowhere bank_practice.py 'if self._leaks(asked, op, unseen) or kind not in SIMPLE' 'if kind not in SIMPLE' l
./plant.sh rivals_ignored bank_practice.py 'not ((goal[r] == goal[op]) | (goal[r] == 0)).all()' 'False' l
./plant.sh asked_other_operation bank_practice.py 'p.pair(q["asked"], q["op"])' 'p.pair(q["asked"], p.every[q["kind"]][0])' l
./plant.sh ordinary_touched common.py 'for example, view in zip(batch[: dataset.bank], views):' 'views[0] = views[-1]
        for example, view in zip(batch[: dataset.bank], views):' l
echo end
