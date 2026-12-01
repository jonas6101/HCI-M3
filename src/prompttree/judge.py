"""Judges score the fit of prompt pairs; the IP decides.

The OracleJudge derives scores from the ideal tree (the group's own fit
judgments). Scores are collected once over the arrival order: each new prompt
is scored against all existing prompts, and a pair is never re-scored.
"""

from __future__ import annotations

import json
import os
import zlib

import numpy as np

from prompttree.model import Scores, Session


class OracleJudge:
    """Scores from the ideal tree, 1..5.

    a[p, q]: 5 if p is q's ideal parent; 4 if p is an ideal ancestor of q; 3 if
    same ideal tree otherwise; 1 otherwise (including q being an ancestor of p).
    r[q]: 5 if q is an ideal root; 2 otherwise. With probability ``noise`` each
    score is shifted by +1 or -1 (clipped to 1..5), seeded per score.
    """

    def __init__(self, session: Session, noise: float = 0.0, seed: int = 42):
        self.session, self.noise, self.seed = session, noise, seed

    @property
    def source(self) -> str:
        return "oracle" if self.noise == 0 else f"oracle_noise{self.noise}_seed{self.seed}"

    def _noisy(self, key: str, value: int) -> int:
        if self.noise <= 0:
            return value
        rng = np.random.default_rng([self.seed, zlib.crc32(key.encode())])
        if rng.random() < self.noise:
            value += int(rng.choice([-1, 1]))
        return int(min(5, max(1, value)))

    def pair_fit(self, p: str, q: str) -> int:
        s = self.session
        if s.ideal_parent[q] == p:
            v = 5
        elif p in s.ideal_ancestors(q):
            v = 4
        elif q in s.ideal_ancestors(p):
            v = 1
        elif s.ideal_root_of(p) == s.ideal_root_of(q):
            v = 3
        else:
            v = 1
        return self._noisy(f"a|{p}|{q}", v)

    def root_fit(self, q: str) -> int:
        return self._noisy(f"r|{q}", 5 if self.session.ideal_parent[q] is None else 2)

    def score_new(self, new: str, existing: list[str], store: Scores) -> None:
        """Score the new prompt against all existing prompts (both directions)."""
        store.put_root(new, self.root_fit(new))
        store.put_title(new, self.session.title[new])
        for p in existing:
            store.put_pair(p, new, self.pair_fit(p, new))
            store.put_pair(new, p, self.pair_fit(new, p))


def collect_scores(judge: OracleJudge, session: Session) -> Scores:
    """Run the judge once over the arrival order."""
    store = Scores(judge.source)
    for t, n in enumerate(session.arrival):
        judge.score_new(n, session.arrival[:t], store)
    return store


def save_scores(scores: Scores, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(scores.to_dict(), fh, indent=1)


def load_scores(path: str) -> Scores:
    with open(path) as fh:
        return Scores.from_dict(json.load(fh))
