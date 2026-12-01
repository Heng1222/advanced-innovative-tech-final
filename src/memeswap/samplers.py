from __future__ import annotations

import random
from collections import defaultdict


class PKSampler:
    """Batches of P templates x K images; inside a template, spread over different topics."""

    def __init__(self, templates: list[int], topics: list[int], P: int, K: int, seed: int = 0):
        self.P, self.K = P, K
        self.rng = random.Random(seed)
        self.by_tpl: dict[int, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
        for i, (t, p) in enumerate(zip(templates, topics)):
            self.by_tpl[t][p].append(i)
        self.n = len(templates)

    def __len__(self) -> int:
        return max(1, self.n // (self.P * self.K))

    def _pick(self, tpl: int) -> list[int]:
        groups = {p: self.rng.sample(ix, len(ix)) for p, ix in self.by_tpl[tpl].items()}
        order = self.rng.sample(list(groups), len(groups))
        out = []
        while len(out) < self.K and any(groups.values()):
            for p in order:  # round-robin over topics
                if groups[p] and len(out) < self.K:
                    out.append(groups[p].pop())
        while len(out) < self.K:  # tiny template: sample with replacement
            out.append(self.rng.choice([i for ix in self.by_tpl[tpl].values() for i in ix]))
        return out

    def __iter__(self):
        tpls = list(self.by_tpl)
        for _ in range(len(self)):
            batch = []
            for t in self.rng.sample(tpls, min(self.P, len(tpls))):
                batch += self._pick(t)
            yield batch
