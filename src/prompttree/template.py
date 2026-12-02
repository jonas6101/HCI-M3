"""Slot template of the sidebar tree and the navigation-time model T(s).

The sidebar has a fixed shape: ``R`` root slots, ``b`` child slots under every
slot, depth ``D``. Slot ids are ``S1`` ... ``SR`` for roots and ``S1.2`` for the
second child of ``S1``, and so on.

Navigation model (PLAN Section 4.1, report/formulation_v2_draft.md Section 4):
at every level of the path the user reads the labels down to position k, decides
once and points at row k (Fitts' law with D/W = k)::

    L(k) = t_c + t_r * k + fitts_b * log2(2k + 1)
    T(s) = sum over s' in path(s) of L(k(s'))

t_c is the constant time per level (cognitive cycle tau_C plus Fitts' intercept a).
With fitts_b = 0 this is the linear-scan model of v1 (t_c + t_r * k).

Move distance (familiarity term): d(s, s0) = 0 for the same slot, |k(s) - k(s0)| / n
inside the same list of length n, and 1 under another parent.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Slot:
    """One slot of the template."""

    id: str
    parent: str | None  # None for root slots
    k: int  # 1-based position among siblings
    prev: str | None  # previous sibling, None if k == 1
    depth: int  # 1 for root slots
    path: tuple[str, ...]  # slots from depth 1 down to this slot
    T: float  # navigation time to this slot [s]


@dataclass
class Template:
    """The slot template. ``slots`` is ordered breadth-first (S1, S2, ..., S1.1, ...)."""

    R: int
    b: int
    D: int
    t_c: float
    t_r: float
    fitts_b: float
    slots: dict[str, Slot]

    @property
    def ids(self) -> list[str]:
        return list(self.slots)

    @property
    def roots(self) -> list[str]:
        return [s for s, sl in self.slots.items() if sl.parent is None]

    @property
    def nonroots(self) -> list[str]:
        return [s for s, sl in self.slots.items() if sl.parent is not None]

    def children(self, s: str) -> list[str]:
        """Child slots of ``s`` in sibling order (empty at depth D)."""
        return [c for c, sl in self.slots.items() if sl.parent == s]

    def T(self, s: str) -> float:
        return self.slots[s].T

    def dist(self, s: str, s0: str) -> float:
        """Move distance d(s, s0) in [0, 1]: 0 for the same slot; the change of position
        divided by the list length (R for roots, b otherwise) inside the same list;
        1 under another parent."""
        if s == s0:
            return 0.0
        a, o = self.slots[s], self.slots[s0]
        if a.parent == o.parent:
            return abs(a.k - o.k) / (self.R if o.parent is None else self.b)
        return 1.0


def level_time(k: int, t_c: float, t_r: float, fitts_b: float) -> float:
    """Time [s] for one level: read k labels, decide, point at row k (Fitts, D/W = k)."""
    return t_c + t_r * k + fitts_b * math.log2(2 * k + 1)


def build_template(R: int, b: int, D: int, t_c: float = 1.0, t_r: float = 0.5,
                   fitts_b: float = 0.0) -> Template:
    """Build the slot template with ``R`` roots, ``b`` children per slot and depth ``D``.
    The defaults (fitts_b = 0) give the linear-scan model of v1 used in the tests."""
    L = lambda k: level_time(k, t_c, t_r, fitts_b)  # noqa: E731
    slots: dict[str, Slot] = {}
    level: list[Slot] = []
    for k in range(1, R + 1):
        sid = f"S{k}"
        level.append(Slot(sid, None, k, f"S{k - 1}" if k > 1 else None, 1, (sid,), L(k)))
    for sl in level:
        slots[sl.id] = sl
    for depth in range(2, D + 1):
        nxt: list[Slot] = []
        for par in level:
            for k in range(1, b + 1):
                sid = f"{par.id}.{k}"
                prev = f"{par.id}.{k - 1}" if k > 1 else None
                nxt.append(Slot(sid, par.id, k, prev, depth, par.path + (sid,), par.T + L(k)))
        for sl in nxt:
            slots[sl.id] = sl
        level = nxt
    return Template(R, b, D, t_c, t_r, fitts_b, slots)


def nav_time(p: str, s: str, state: Any) -> float:
    """Expected time [s] to navigate to prompt ``p`` when it sits in slot ``s``.

    This is T(s) of the slot (read, decide, point at every level) and does not
    depend on the prompt. The IP only calls this function, so a better navigation model
    (e.g. one that distinguishes familiar from unfamiliar prompts) only needs to
    replace it. ``state`` is the current StepState (it carries the template).
    """
    return state.template.slots[s].T
