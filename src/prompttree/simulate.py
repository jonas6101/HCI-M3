"""Run a method over the arrival order, starting from empty slots, plus the
what-if sweeps (PLAN Phases 3 and 5).

Every function that solves the IP takes the solver as ``solve`` (a function like
``prompttree.ip.solve_step``). The submission notebook passes the ``solve_step``
it defines itself; without ``solve`` the package's own ``ip.solve_step`` is used.
"""

from __future__ import annotations

import json
import os
from typing import Any, Callable

import numpy as np

from prompttree.baselines import chronological_step, human_step
from prompttree.metrics import final_summary, objective_parts, step_rows
from prompttree.model import Params, Scores, Session, StepState, make_state, validate
from prompttree.result import StepResult
from prompttree.template import Template

METHODS = ("chronological", "greedy", "ip", "human")

Solver = Callable[..., StepResult]


def _solver(solve: Solver | None) -> Solver:
    """The given solver, or the package's own IP."""
    if solve is not None:
        return solve
    try:
        from prompttree.ip import solve_step
    except ImportError as err:  # the submission ships the IP in the notebook, not in prompttree/
        raise RuntimeError("pass solve=solve_step (the IP defined in the notebook)") from err
    return solve_step


def state_at(records: list[dict[str, Any]], step: int, session: Session, template: Template,
             params: Params, scores: Scores) -> StepState:
    """The state the method saw at ``step`` (1-based), rebuilt from its records."""
    slot_of = dict(records[step - 2]["assignment"]) if step > 1 else {}
    created = {p: i + 1 for i, p in enumerate(session.arrival[: step - 1])}
    titles = {p: scores.titles.get(p, p) for p in session.arrival[:step]}
    return make_state(step, session.arrival[step - 1], slot_of, created, session.revisits,
                      template, params.recency, titles)


def step_once(method: str, state: StepState, scores: Scores, params: Params,
              human_rows: list[dict[str, str]] | None = None, solve: Solver | None = None) -> StepResult:
    if method == "ip":
        return _solver(solve)(state, scores, params, allow_moves=True)
    if method == "greedy":
        return _solver(solve)(state, scores, params, allow_moves=False)
    if method == "chronological":
        return chronological_step(state)
    if method == "human":
        if human_rows is None:
            raise ValueError("human_incremental.csv is not filled yet")
        return human_step(state, human_rows[state.step - 1])
    raise ValueError(f"unknown method {method}")


def run(method: str, session: Session, scores: Scores, params: Params,
        template: Template | None = None, human_rows: list[dict[str, str]] | None = None,
        out_dir: str | None = None, compare_greedy: bool = False,
        solve: Solver | None = None) -> list[dict[str, Any]]:
    """Feed the prompts one by one into ``method``; validate after every step.

    Every record holds the objective parts computed with the same weights and
    scores for every method. With ``compare_greedy`` (for ``ip``) each step is also
    solved in greedy mode from the same state, giving the per-step IP-greedy gap.
    If ``out_dir`` is given, each step is saved to ``out_dir/step_XX.json``.
    """
    template = template or params.template()
    slot_of: dict[str, str] = {}
    created: dict[str, int] = {}
    records: list[dict[str, Any]] = []
    for t, n in enumerate(session.arrival, start=1):
        titles = {p: scores.titles.get(p, p) for p in session.arrival[:t]}
        state = make_state(t, n, slot_of, created, session.revisits, template, params.recency, titles)
        res = step_once(method, state, scores, params, human_rows, solve)
        placed = list(slot_of) + ([n] if res.action != "full" else [])
        validate(res.assignment, template, placed)
        parts = objective_parts(res.assignment.slot_of, state, scores, params)
        if res.parts and abs(res.parts["total"] - parts["total"]) > 1e-4:
            raise AssertionError(f"step {t}: solver objective {res.parts['total']:.6f} differs "
                                 f"from recomputed {parts['total']:.6f}")
        rec = {"method": method, "score_source": scores.source, **res.to_dict(), "parts": parts,
               "titles": titles, "f": state.f, "w": state.w,
               "weighted_moves": sum(state.w[p] for p, _, _ in res.moves)}
        if compare_greedy:
            gr = _solver(solve)(state, scores, params, allow_moves=False)
            rec["greedy_total"] = (objective_parts(gr.assignment.slot_of, state, scores, params)["total"]
                                   if gr.action != "full" else float("nan"))
            rec["greedy_action"] = gr.action
            rec["differs_from_greedy"] = gr.assignment.slot_of != res.assignment.slot_of
        records.append(rec)
        slot_of = dict(res.assignment.slot_of)
        created[n] = t
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, f"step_{t:02d}.json"), "w") as fh:
                json.dump(rec, fh, indent=1)
    return records


def logspace(lo: float, hi: float, k: int) -> list[float]:
    return [float(v) for v in np.round(np.geomspace(lo, hi, int(k)), 4)]


def run_grid(session: Session, scores: Scores, params: Params, mus: list[float],
             betas: list[float], template: Template | None = None,
             solve: Solver | None = None) -> list[dict[str, Any]]:
    """5a: full ``ip`` session for every (mu, beta); final metrics per cell."""
    template = template or params.template()
    out = []
    for mu in mus:
        for beta in betas:
            p = params.replace(mu=mu, beta=beta)
            recs = run("ip", session, scores, p, template, solve=solve)
            summ = final_summary(step_rows(recs, session, template))
            out.append({"mu": mu, "beta": beta, **summ,
                        "actions": [r["action"] for r in recs], "final": recs[-1]["assignment"]})
    return out


def flip_grid(state: StepState, scores: Scores, params: Params, mus: list[float],
              betas: list[float], solve: Solver | None = None) -> list[dict[str, Any]]:
    """5b: re-solve a single step over the (mu, beta) grid; chosen action per cell."""
    out = []
    for mu in mus:
        for beta in betas:
            res = _solver(solve)(state, scores, params.replace(mu=mu, beta=beta))
            out.append({"mu": mu, "beta": beta, "action": res.action,
                        "slot": res.assignment.slot_of.get(state.new), "parent": res.parent,
                        "moves": res.moves, "assignment": res.assignment.slot_of})
    return out
