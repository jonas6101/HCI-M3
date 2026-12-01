"""The integer program (PLAN Section 4): build, solve and decode one step.

Sets and parameters
    P      prompts so far (P_old plus the new prompt n);  S  slots of the template
    a[p,q] fit of prompt q as a child of prompt p in [0, 1];  r[q] fit of q as a root
    f[p]   revisit weight;  w[p] move weight;  s0[p] slot of old prompt p
    alpha, beta, mu, F  objective weights;  tau  minimum child-parent fit
Decision variables
    x[p,s] binary   prompt p sits in slot s
    g[s]   [0, 1]   fit of the edge from parent(s) into s (linearizes the pairwise fit)
    z      binary   any old prompt moved
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import gurobipy as gp
from gurobipy import GRB

from prompttree.model import Assignment, Params, Scores, StepState, valid_free_slots
from prompttree.template import nav_time

LICENSE_LIMIT = 2000  # pip license: at most 2,000 variables and 2,000 constraints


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


def build_model(state: StepState, scores: Scores, params: Params, allow_moves: bool = True,
                verbose: bool = False) -> tuple[gp.Model, Any, Any, Any]:
    """Build the IP for one step. Returns (model, x, g, z)."""
    T = state.template
    P, P_old, S, n = state.prompts, list(state.old), T.ids, state.new
    s0, f, w = state.old, state.f, state.w
    roots, nonroots = T.roots, T.nonroots
    alpha, beta, mu, F, tau = params.alpha, params.beta, params.mu, params.F, params.tau

    m = gp.Model("prompt_tree")
    m.Params.OutputFlag = 1 if verbose else 0
    m.Params.TimeLimit = params.time_limit
    m.Params.Seed = params.seed

    # Decision variables
    x = m.addVars(P, S, vtype=GRB.BINARY, name="x")  # x[p,s]: prompt p sits in slot s
    g = m.addVars(S, lb=0.0, ub=1.0, name="g")  # g[s]: fit of the edge into s
    z = m.addVar(vtype=GRB.BINARY, name="z")  # z: any old prompt moved

    occ = {s: x.sum("*", s) for s in S}  # 1 if slot s is occupied

    # Valid tree
    m.addConstrs((x.sum(p, "*") == 1 for p in P), name="C1")  # C1: every prompt in one slot
    m.addConstrs((occ[s] <= 1 for s in S), name="C2")  # C2: at most one prompt per slot
    m.addConstrs((occ[s] <= occ[T.slots[s].parent] for s in nonroots), name="C3")  # C3: no slot under an empty slot
    m.addConstrs((occ[s] <= occ[T.slots[s].prev] for s in S if T.slots[s].k > 1), name="C4")  # C4: no sibling gaps

    # Semantic fit (pairwise, linearized; valid because g is only bounded above and alpha > 0)
    m.addConstrs((g[s] <= gp.quicksum(scores.a(p, q) * x[p, T.slots[s].parent] for p in P if p != q)
                  + 1 - x[q, s] for s in nonroots for q in P), name="C5")  # C5: child fit
    m.addConstrs((g[s] <= scores.r(q) + 1 - x[q, s] for s in roots for q in P), name="C6")  # C6: root fit
    m.addConstrs((g[s] <= occ[s] for s in S), name="C7")  # C7: no fit for an empty slot
    m.addConstrs((g[s] >= tau * occ[s] for s in nonroots), name="C8")  # C8: minimum fit

    # Stability
    m.addConstrs((1 - x[p, s0[p]] <= z for p in P_old), name="C9")  # C9: any move sets z
    if not allow_moves:  # greedy mode: old prompts stay where they are
        m.addConstrs((x[p, s0[p]] == 1 for p in P_old), name="G")

    # Objective
    fit = alpha * g.sum()
    nav = beta * gp.quicksum(f[p] * nav_time(p, s, state) * x[p, s] for p in P for s in S)
    move = mu * gp.quicksum(w[p] * (1 - x[p, s0[p]]) for p in P_old)
    m.setObjective(fit - nav - move - F * z, GRB.MAXIMIZE)

    # MIP start: old prompts where they were (the new prompt is completed by Gurobi)
    for p in P_old:
        for s in S:
            x[p, s].Start = 1.0 if s == s0[p] else 0.0

    m.update()
    if params.size_limited:
        assert m.NumVars <= LICENSE_LIMIT and m.NumConstrs <= LICENSE_LIMIT, (
            f"model too large for the pip license: {m.NumVars} variables, {m.NumConstrs} constraints")
    return m, x, g, z


def solve_step(state: StepState, scores: Scores, params: Params, allow_moves: bool = True,
               verbose: bool = False) -> StepResult:
    """Build, solve and decode one step (greedy mode if ``allow_moves`` is False)."""
    m, x, g, z = build_model(state, scores, params, allow_moves, verbose)
    m.optimize()
    T = state.template
    base = dict(step=state.step, new=state.new, n_vars=m.NumVars, n_constrs=m.NumConstrs,
                runtime=m.Runtime)

    if m.Status in (GRB.INFEASIBLE, GRB.INF_OR_UNBD):
        m.computeIIS()
        iis = [c.ConstrName for c in m.getConstrs() if c.IISConstr]
        print(f"step {state.step}: infeasible, no valid slot for {state.new}. IIS: {iis}")
        return StepResult(action="full", assignment=Assignment(dict(state.old), dict(state.titles)),
                          status="infeasible", gap=float("nan"), **base)
    if m.SolCount == 0:
        raise RuntimeError(f"step {state.step}: no solution found (status {m.Status})")

    slot_of = {p: s for p in state.prompts for s in T.ids if x[p, s].X > 0.5}
    moves = [(p, state.old[p], slot_of[p]) for p in state.old if slot_of[p] != state.old[p]]
    assignment = Assignment(slot_of, dict(state.titles))
    parent = assignment.parent_prompt(state.new, T)
    if moves:  # z = 1 (with F > 0 the solver sets z = 1 exactly when a prompt moved)
        action = "restructure"
    elif T.slots[slot_of[state.new]].parent is None:
        action = "new_tree"
    else:
        action = "branch"

    parts = {
        "fit": params.alpha * sum(g[s].X for s in T.ids),
        "nav": -params.beta * sum(state.f[p] * nav_time(p, slot_of[p], state) for p in state.prompts),
        "move": -params.mu * sum(state.w[p] for p, _, _ in moves),
        "restructure": -params.F * round(z.X),
    }
    parts["total"] = sum(parts.values())
    status = {GRB.OPTIMAL: "optimal", GRB.TIME_LIMIT: "time_limit"}.get(m.Status, str(m.Status))
    return StepResult(action=action, assignment=assignment, moves=moves, parent=parent, parts=parts,
                      gap=m.MIPGap, status=status, **base)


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
