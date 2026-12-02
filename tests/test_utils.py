"""Tests of the helper code and of the integer program in the notebook.

The IP is defined only in ui_optimization.ipynb; the tests execute that cell
(marked "# ---- the integer program of one step ----"), so there is one source.
"""

import json
import random
import sys
from pathlib import Path

import pytest

DELIV = Path(__file__).resolve().parents[1] / "deliverables" / "UIOptimization"
sys.path.insert(0, str(DELIV))

from utils import (Params, Scores, StepState, build_template, load_session, objective_parts,  # noqa: E402
                   oracle_scores, position_time, run, validate, valid_free_slots, InvalidAssignment,
                   candidate_scores)


def _load_ip() -> dict:
    nb = json.loads((DELIV / "ui_optimization.ipynb").read_text())
    src = next("".join(c["source"]) for c in nb["cells"]
               if c["cell_type"] == "code" and "# ---- the integer program of one step ----" in "".join(c["source"]))
    import gurobipy as gp
    from gurobipy import GRB
    from typing import Any
    import utils
    ns = {"gp": gp, "GRB": GRB, "Any": Any, **{k: getattr(utils, k) for k in dir(utils) if not k.startswith("_")}}
    exec(src, ns)
    return ns


IP = _load_ip()
solve_step, build_model = IP["solve_step"], IP["build_model"]
CASE = Params()  # the notebook's values
T = CASE.template()


# ---- template and navigation time -------------------------------------------------------------------------

def test_template_size_and_fields():
    assert len(T.ids) == 2 + 8 + 32
    s = T.slots["S1.4.2"]
    assert s.parent == "S1.4" and s.k == 2 and s.prev == "S1.4.1" and s.depth == 3 and not s.folded
    assert T.slots["S1.4"].folded and not T.slots["S1.3"].folded and not T.slots["S2"].folded


def test_position_time_visible_and_folded():
    L = lambda k: 0.07 + 0.25 * k + 0.22 * __import__("math").log2(2 * k + 1)  # noqa: E731
    assert position_time(2, 3, 0.07, 0.25, 0.22) == pytest.approx(L(2))
    assert position_time(4, 3, 0.07, 0.25, 0.22) == pytest.approx(L(4) + L(1))  # open "more", then row 1
    assert T.T("S1.4") == pytest.approx(L(1) + L(4) + L(1))
    assert T.T("S1.3.2") == pytest.approx(L(1) + L(3) + L(2))


def test_move_distance():
    assert T.dist("S1.2", "S1.2") == 0
    assert T.dist("S1.4", "S1.3") == pytest.approx(1 / 4)  # same list of b = 4
    assert T.dist("S2", "S1") == pytest.approx(1 / 2)  # root list of R = 2
    assert T.dist("S1.1", "S1") == 1 and T.dist("S2.1", "S1.1") == 1  # other parent


def test_validate_and_free_slots():
    validate({"a": "S1", "b": "S1.1", "c": "S1.2"}, T, ["a", "b", "c"])
    with pytest.raises(InvalidAssignment, match="C3"):
        validate({"a": "S1", "b": "S2.1"}, T)
    with pytest.raises(InvalidAssignment, match="C4"):
        validate({"a": "S1", "b": "S1.2"}, T)
    assert valid_free_slots({"a": "S1", "b": "S1.1"}, T) == ["S2", "S1.2", "S1.1.1"]


def test_oracle_scores():
    s = load_session(str(DELIV / "session.yaml"))
    sc = oracle_scores(s)
    assert sc.a("q02", "q01") == 1.0 and sc.a("q02", "q04") == 0.75 and sc.a("q01", "q03") == 0.5
    assert sc.a("q01", "q02") == 0.0 and sc.a("q02", "q09") == 0.0
    assert sc.r("q02") == 1.0 and sc.r("q01") == 0.25


# ---- the integer program -------------------------------------------------------------------------------

def test_worked_example_restructure():
    """Worked example of the slot formulation (v1 navigation: t_c = 1, t_r = 0.5, no Fitts, no fold)."""
    prm = Params(R=4, b=3, D=3, visible=3, t_r=0.5, tau_C=1.0, fitts_a=0.0, fitts_b=0.0, beta=0.1, tau=0.0)
    tpl = prm.template()
    assert tpl.T("S1") == 1.5 and tpl.T("S1.1") == 3.0 and tpl.T("S1.1.1") == 4.5
    raw = lambda v: 1 + 4 * v  # noqa: E731
    fits = {("p2", "p1"): 1.0, ("p1", "p2"): 0.25}
    sc = Scores("worked", {k: raw(fits.get(k, 0.0)) for k in [("p1", "p2"), ("p2", "p1")]},
                {"p1": raw(0.25), "p2": raw(1.0)})
    st = StepState(2, "p2", {"p1": "S1"}, {"p1": 1.0, "p2": 1.0}, {"p1": 1.0}, tpl)
    res = solve_step(st, sc, prm)
    assert res.slot_of == {"p2": "S1", "p1": "S1.1"} and res.action == "restructure"
    assert res.parts["total"] == pytest.approx(1.05)
    assert solve_step(st, sc, prm.with_(mu=0.6)).slot_of == {"p1": "S1", "p2": "S2"}


def test_constraint_names_and_size():
    s = load_session(str(DELIV / "session.yaml"))
    st = StepState(2, "q02", {"q01": "S1"}, {"q01": 1.0, "q02": 1.0}, {"q01": 1.0}, T)
    m, *_ = build_model(st, oracle_scores(s), CASE)
    names = {c.ConstrName for c in m.getConstrs()}
    for name in ("C1[q01]", "C2[S1]", "C3[S1.1]", "C4[S2]", "C5[S1.2,q02]", "C6[S1,q01]", "C7[S1]", "C8[S1.1]", "C9[q01]"):
        assert name in names
    assert m.NumVars == 42 * 2 + 43 and m.NumConstrs == 44 * 2 + 194


def test_case_outcomes():
    """The case: the IP takes every intended outcome; greedy cannot place the history prompts."""
    s = load_session(str(DELIV / "session.yaml"))
    sc = oracle_scores(s)
    ip = run("ip", s, sc, CASE, solve_step)
    assert [r["action"] for r in ip] == [s.expect[p] for p in s.arrival]
    assert ip[5]["slot_of"]["q06"] == "S1.4"  # step 6: the fourth child is folded
    assert ip[7]["slot_of"]["q06"] == "S1.3" and ip[7]["slot_of"]["q05"] == "S1.4"  # step 8: unfolded by use
    assert ip[8]["slot_of"]["q09"] == "S2"  # step 9: second tree
    greedy = run("greedy", s, sc, CASE, solve_step)
    assert [r["action"] for r in greedy][8:] == ["full", "full"]


def _random_instance(rng: random.Random):
    while True:
        prm = Params(R=rng.randint(2, 3), b=rng.randint(2, 4), D=rng.randint(2, 3), visible=2,
                     tau=rng.choice([0.0, 0.25, 0.5]), beta=rng.choice([0.1, 0.25, 0.5]), mu=0.05)
        tpl = prm.template()
        n_old = rng.randint(1, min(6, len(tpl.ids) - 1))
        ps = [f"p{i}" for i in range(n_old + 1)]
        sc = Scores("random", {(p, q): float(rng.randint(1, 5)) for p in ps for q in ps if p != q},
                    {p: float(rng.randint(1, 5)) for p in ps})
        old: dict[str, str] = {}
        for p in ps[:-1]:
            at = {s: q for q, s in old.items()}
            ok = [s for s in valid_free_slots(old, tpl)
                  if tpl.slots[s].parent is None or sc.a(at[tpl.slots[s].parent], p) >= prm.tau]
            if not ok:
                break
            old[p] = rng.choice(ok)
        if len(old) == n_old:
            f = {p: float(rng.randint(1, 4)) for p in ps}
            return StepState(n_old + 1, ps[-1], old, f, {p: f[p] for p in old}, tpl), sc, prm


def test_solver_objective_equals_recomputed_parts():
    rng = random.Random(7)
    for _ in range(25):
        st, sc, prm = _random_instance(rng)
        res = solve_step(st, sc, prm)
        if res.action == "full":
            continue
        parts = objective_parts(res.slot_of, st, sc, prm)
        assert parts["total"] == pytest.approx(res.parts["total"], abs=1e-6)
        assert parts["move"] == pytest.approx(res.parts["move"], abs=1e-6)


def test_greedy_equals_brute_force():
    rng = random.Random(42)
    for _ in range(25):
        st, sc, prm = _random_instance(rng)
        res = solve_step(st, sc, prm, allow_moves=False)
        best = max((objective_parts({**st.old, st.new: s}, st, sc, prm)["total"]
                    for s, (_, ok) in candidate_scores(st, sc, prm).items() if ok), default=None)
        if best is None:
            assert res.action == "full"
        else:
            assert res.parts["total"] == pytest.approx(best, abs=1e-6) and not res.moves
