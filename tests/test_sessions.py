"""Both input sessions fit their template and the pip license."""

from pathlib import Path

import pytest

from prompttree.ip import LICENSE_LIMIT, build_model
from prompttree.model import Params, Scores, StepState, load_session, validate
from prompttree.template import build_template

ROOT = Path(__file__).resolve().parents[1]
SESSIONS = {"short": ("data/ideal_tree.yaml", 25, (4, 3, 3)), "long": ("data/ideal_tree_long.yaml", 36, (3, 3, 3))}


@pytest.mark.parametrize("name", SESSIONS)
def test_session_fits_template_and_license(name):
    path, n_prompts, rbd = SESSIONS[name]
    session = load_session(str(ROOT / path))
    assert len(session.prompts) == n_prompts
    assert (session.template["R"], session.template["b"], session.template["D"]) == rbd
    T = build_template(**session.template)
    ideal = session.ideal_assignment(T)  # the reference tree fits the session's own template
    validate(ideal, T, session.prompts)
    # the largest model of the session (last step) stays within the pip license in both modes
    ps = list(session.arrival)
    old = dict(zip(ps[:-1], T.ids))  # slot ids are breadth-first, so this tree is valid
    sc = Scores("flat", {(p, q): 3.0 for p in ps for q in ps if p != q}, {p: 3.0 for p in ps})
    st = StepState(len(ps), ps[-1], old, {p: 1.0 for p in ps}, {p: 1.0 for p in old}, T)
    for allow_moves in (True, False):
        m, *_ = build_model(st, sc, Params(), allow_moves=allow_moves)
        assert m.NumVars <= LICENSE_LIMIT and m.NumConstrs <= LICENSE_LIMIT
