import pytest

from prompttree.model import Assignment, InvalidAssignment, validate, valid_free_slots
from prompttree.template import build_template


@pytest.fixture
def T():
    return build_template(4, 3, 3, t_c=1.0, t_r=0.5)


def test_size(T):
    assert len(T.slots) == 4 + 12 + 36
    assert T.ids[:6] == ["S1", "S2", "S3", "S4", "S1.1", "S1.2"]


@pytest.mark.parametrize("slot,value", [("S1", 1.5), ("S2", 2.0), ("S1.1", 3.0), ("S1.2", 3.5),
                                        ("S1.1.1", 4.5)])
def test_T_check_values(T, slot, value):
    assert T.T(slot) == pytest.approx(value)


def test_slot_fields(T):
    s = T.slots["S2.3.1"]
    assert s.parent == "S2.3" and s.k == 1 and s.prev is None and s.depth == 3
    assert s.path == ("S2", "S2.3", "S2.3.1")
    assert T.slots["S2.3"].prev == "S2.2"
    assert T.children("S1") == ["S1.1", "S1.2", "S1.3"]
    assert T.children("S1.1.1") == []


def test_valid_assignment(T):
    validate(Assignment({"p1": "S1", "p2": "S1.1", "p3": "S1.2", "p4": "S2"}), T, ["p1", "p2", "p3", "p4"])


def test_under_empty_slot_fails(T):
    with pytest.raises(InvalidAssignment, match="C3: p2 in S2.1 sits under the empty slot S2"):
        validate(Assignment({"p1": "S1", "p2": "S2.1"}), T)


def test_sibling_gap_fails(T):
    with pytest.raises(InvalidAssignment, match="C4: p2 in S1.2 leaves a gap"):
        validate(Assignment({"p1": "S1", "p2": "S1.2"}), T)


def test_two_in_one_slot_and_depth_fail(T):
    with pytest.raises(InvalidAssignment, match="C2"):
        validate(Assignment({"p1": "S1", "p2": "S1"}), T)
    with pytest.raises(InvalidAssignment, match="not in the template"):
        validate(Assignment({"p1": "S1", "p2": "S1.1", "p3": "S1.1.1", "p4": "S1.1.1.1"}), T)


def test_missing_prompt_fails(T):
    with pytest.raises(InvalidAssignment, match="C1"):
        validate(Assignment({"p1": "S1"}), T, ["p1", "p2"])


def test_valid_free_slots(T):
    free = valid_free_slots({"p1": "S1", "p2": "S1.1"}, T)
    assert free == ["S2", "S1.2", "S1.1.1"]


# ---- formulation v2: read + decide + Fitts per level, move distance ----------
V2 = dict(t_c=0.07, t_r=0.25, fitts_b=0.22)  # config.yaml: tau_C + fitts_a, t_r, fitts_b


@pytest.mark.parametrize("k,value", [(1, 0.07 + 0.25 + 0.22 * 1.5849625),
                                     (2, 0.07 + 0.50 + 0.22 * 2.3219281),
                                     (4, 0.07 + 1.00 + 0.22 * 3.1699250)])
def test_v2_level_time(k, value):
    from prompttree.template import level_time
    assert level_time(k, **V2) == pytest.approx(value)


def test_v2_T_is_sum_of_levels():
    from prompttree.template import level_time
    T2 = build_template(4, 3, 3, **V2)
    L = lambda k: level_time(k, **V2)  # noqa: E731
    assert T2.T("S1") == pytest.approx(L(1))
    assert T2.T("S1.3") == pytest.approx(L(1) + L(3))
    assert T2.T("S4.3.3") == pytest.approx(L(4) + 2 * L(3))


def test_move_distance(T):
    assert T.dist("S1.2", "S1.2") == 0
    assert T.dist("S1.3", "S1.1") == pytest.approx(2 / 3)  # same list of b = 3
    assert T.dist("S2", "S1") == pytest.approx(1 / 4)      # root list of R = 4
    assert T.dist("S1.1", "S1") == 1                      # other parent
    assert T.dist("S2.1", "S1.1") == 1                    # same position, other parent
