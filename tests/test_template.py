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
