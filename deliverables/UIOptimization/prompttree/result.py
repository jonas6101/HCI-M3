"""The outcome of one step for any method, and the brute-force scores of the free
slots (greedy candidates) used in the step figures.

Kept apart from ``ip.py`` so that ``ip.py`` holds only the integer program: the
submission notebook shows that file in full and imports everything else.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from prompttree.model import Assignment, Params, Scores, StepState, valid_free_slots
from prompttree.template import nav_time


@dataclass
class StepResult:
    """Outcome of one step for any method."""

    step: int
    new: str
    action: str  # new_tree | branch | restructure | full
    assignment: Assignment
    moves: list[tuple[str, str, str]] = field(default_factory=list)  # (prompt, old, new)
    parent: str | None = None  # prompt in the parent slot of the new prompt
    parts: dict[str, float] = field(default_factory=dict)  # fit, nav, move, restructure, total
    n_vars: int = 0
    n_constrs: int = 0
    runtime: float = 0.0
    gap: float = 0.0
    status: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"step": self.step, "new_prompt": self.new, "action": self.action,
                "parent": self.parent,
                "moves": [{"prompt": p, "from": o, "to": n} for p, o, n in self.moves],
                "assignment": self.assignment.slot_of, "parts": self.parts,
                "n_vars": self.n_vars, "n_constrs": self.n_constrs,
                "runtime": self.runtime, "gap": self.gap, "status": self.status}


def candidate_scores(state: StepState, scores: Scores, params: Params) -> dict[str, tuple[float, bool]]:
    """Score of every valid free slot if the new prompt went there and nothing moved.

    Returns slot -> (alpha * fit - beta * f[n] * nav_time, feasible), where feasible
    means the fit meets tau (always true for root slots). This is the brute-force
    version of greedy mode; the old prompts contribute the same constant everywhere.
    """
    T, n = state.template, state.new
    at = {s: p for p, s in state.old.items()}
    out = {}
    for s in valid_free_slots(state.old, T):
        par = T.slots[s].parent
        fit = scores.r(n) if par is None else scores.a(at[par], n)
        feasible = par is None or fit >= params.tau
        out[s] = (params.alpha * fit - params.beta * state.f[n] * nav_time(n, s, state), feasible)
    return out
