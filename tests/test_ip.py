"""Tests of the IP on the worked example (PLAN Phase 2) and on random instances."""

import random

import pytest

from prompttree.ip import build_model, solve_step
from prompttree.result import candidate_scores
from prompttree.metrics import objective_parts
from prompttree.model import Params, Scores, StepState, valid_free_slots
from prompttree.template import build_template

T = build_template(4, 3, 3, t_c=1.0, t_r=0.5)
BASE = Params(alpha=1.0, beta=0.1, mu=0.3, F=0.2, tau=0.0, t_c=1.0, t_r=0.5)


def raw(fit: float) -> float:
    """Rescaled fit in [0, 1] -> judge scale 1..5."""
    return 1 + 4 * fit


def worked_scores() -> Scores:
    a = {("p2", "p1"): 1.0, ("p1", "p2"): 0.25, ("p2", "p3"): 0.75, ("p1", "p3"): 0.5}
    pair = {(p, q): raw(a.get((p, q), 0.0)) for p in ("p1", "p2", "p3") for q in ("p1", "p2", "p3") if p != q}
    root = {"p1": raw(0.25), "p2": raw(1.0), "p3": raw(0.25)}
    return Scores("worked", pair, root)


def state(step, new, old, template=T):
    ps = list(old) + [new]
    return StepState(step, new, dict(old), {p: 1.0 for p in ps}, {p: 1.0 for p in old}, template)


S = worked_scores()


def test_step1_first_prompt_goes_to_S1():
    res = solve_step(state(1, "p1", {}), S, BASE)
    assert res.assignment.slot_of == {"p1": "S1"} and res.action == "new_tree"


def test_step2_restructure():
    res = solve_step(state(2, "p2", {"p1": "S1"}), S, BASE)
    assert res.assignment.slot_of == {"p2": "S1", "p1": "S1.1"}
    assert res.action == "restructure" and res.moves == [("p1", "S1", "S1.1")]
    assert res.parts["total"] == pytest.approx(1.05)
    assert res.gap == pytest.approx(0.0, abs=1e-9)


def test_step2_high_mu_no_move():
    res = solve_step(state(2, "p2", {"p1": "S1"}), S, BASE.replace(mu=0.6))
    assert res.assignment.slot_of == {"p1": "S1", "p2": "S2"} and res.action == "new_tree"
    assert res.parts["total"] == pytest.approx(0.90)


def test_step2_greedy():
    res = solve_step(state(2, "p2", {"p1": "S1"}), S, BASE, allow_moves=False)
    assert res.assignment.slot_of["p2"] == "S2" and not res.moves


def test_step3_beta():
    old = {"p2": "S1", "p1": "S1.1"}
    res = solve_step(state(3, "p3", old), S, BASE)
    assert res.assignment.slot_of["p3"] == "S1.2" and res.action == "branch" and res.parent == "p2"
    assert res.parts["total"] == pytest.approx(1.95)
    res = solve_step(state(3, "p3", old), S, BASE.replace(beta=0.5))
    assert res.assignment.slot_of["p3"] == "S2"


def test_min_fit_forces_root():
    res = solve_step(state(3, "p3", {"p2": "S1", "p1": "S1.1"}), S, BASE.replace(tau=0.8))
    assert T.slots[res.assignment.slot_of["p3"]].parent is None


def test_full_template_greedy_returns_full():
    small = build_template(1, 1, 2)
    res = solve_step(state(3, "p3", {"p2": "S1", "p1": "S1.1"}, small), S, BASE, allow_moves=False)
    assert res.action == "full" and res.assignment.slot_of == {"p2": "S1", "p1": "S1.1"}


def test_solver_objective_matches_recomputed_parts():
    st = state(3, "p3", {"p2": "S1", "p1": "S1.1"})
    res = solve_step(st, S, BASE)
    assert objective_parts(res.assignment.slot_of, st, S, BASE)["total"] == pytest.approx(res.parts["total"])


def test_constraint_names():
    m, *_ = build_model(state(2, "p2", {"p1": "S1"}), S, BASE)
    names = {c.ConstrName for c in m.getConstrs()}
    for name in ("C1[p1]", "C2[S1]", "C3[S1.1]", "C4[S2]", "C5[S1.2,p2]", "C6[S1,p1]", "C7[S1]",
                 "C8[S1.1]", "C9[p1]"):
        assert name in names


def test_size_25_prompts_within_license():
    ps = [f"q{i:02d}" for i in range(25)]
    pair = {(p, q): 3.0 for p in ps for q in ps if p != q}
    sc = Scores("flat", pair, {p: 3.0 for p in ps})
    old = {p: s for p, s in zip(ps[:-1], T.ids)}  # breadth-first, valid
    m, *_ = build_model(state(25, ps[-1], old), sc, BASE)
    assert m.NumVars == 52 * 25 + 53
    assert m.NumConstrs <= 2000


def random_instance(rng: random.Random):
    """Random small template, scores and a valid old tree that respects tau."""
    while True:
        tpl = build_template(rng.randint(2, 3), 2, rng.randint(2, 3))
        n_old = rng.randint(1, min(6, len(tpl.slots) - 1))
        ps = [f"p{i}" for i in range(n_old + 1)]
        pair = {(p, q): float(rng.randint(1, 5)) for p in ps for q in ps if p != q}
        sc = Scores("random", pair, {p: float(rng.randint(1, 5)) for p in ps})
        prm = BASE.replace(tau=rng.choice([0.0, 0.25, 0.5]), beta=rng.choice([0.05, 0.1, 0.3]))
        old: dict[str, str] = {}
        for p in ps[:-1]:
            at = {s: q for q, s in old.items()}
            ok = [s for s in valid_free_slots(old, tpl)
                  if tpl.slots[s].parent is None or sc.a(at[tpl.slots[s].parent], p) >= prm.tau]
            if not ok:
                break
            old[p] = rng.choice(ok)
        if len(old) == n_old:
            break
    st = StepState(n_old + 1, ps[-1], old, {p: float(rng.randint(1, 4)) for p in ps},
                   {p: 1.0 + rng.random() for p in old}, tpl)
    return st, sc, prm


def test_greedy_equals_brute_force():
    rng = random.Random(42)
    for _ in range(20):
        st, sc, prm = random_instance(rng)
        res = solve_step(st, sc, prm, allow_moves=False)
        best = None
        for s, (_, feasible) in candidate_scores(st, sc, prm).items():
            if feasible:
                tot = objective_parts({**st.old, st.new: s}, st, sc, prm)["total"]
                best = tot if best is None else max(best, tot)
        if best is None:
            assert res.action == "full"
        else:
            assert res.parts["total"] == pytest.approx(best, abs=1e-6)
            assert not res.moves


def test_ip_objective_matches_recomputed_parts_with_moves():
    """v2 move cost mu * w * d(s, s0): the solver's objective equals the recomputed parts,
    also when prompts are reordered inside a list (0 < d < 1)."""
    rng = random.Random(7)
    for _ in range(20):
        st, sc, prm = random_instance(rng)
        tpl = build_template(st.template.R, st.template.b, st.template.D, t_c=0.07, t_r=0.25, fitts_b=0.22)
        st = StepState(st.step, st.new, st.old, st.f, st.w, tpl)
        res = solve_step(st, sc, prm.replace(mu=0.05))
        if res.action == "full":
            continue
        parts = objective_parts(res.assignment.slot_of, st, sc, prm.replace(mu=0.05))
        assert parts["total"] == pytest.approx(res.parts["total"], abs=1e-6)
        assert parts["move"] == pytest.approx(res.parts["move"], abs=1e-6)
