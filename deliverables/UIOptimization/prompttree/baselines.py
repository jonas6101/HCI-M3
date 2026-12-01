"""Alternatives without the IP: the chronological baseline and the replay of the
human-made design (data/human_incremental.csv)."""

from __future__ import annotations

import csv
import io

from prompttree.result import StepResult
from prompttree.model import Assignment, InvalidAssignment, StepState, validate


def chronological_step(state: StepState) -> StepResult:
    """No judge: the new prompt takes the first free slot in breadth-first order."""
    T = state.template
    used = set(state.old.values())
    free = [s for s in T.ids if s not in used]
    if not free:
        return StepResult(state.step, state.new, "full", Assignment(dict(state.old), dict(state.titles)))
    slot_of = dict(state.old)
    slot_of[state.new] = free[0]  # breadth-first filling never leaves a gap
    a = Assignment(slot_of, dict(state.titles))
    validate(a, T, state.prompts)
    action = "new_tree" if T.slots[free[0]].parent is None else "branch"
    return StepResult(state.step, state.new, action, a, parent=a.parent_prompt(state.new, T))


def read_human_csv(text: str) -> list[dict[str, str]] | None:
    """Parse the human design. Lines starting with '#' are instructions.

    Returns None while the file is not filled (any row without a slot).
    """
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    rows = list(csv.DictReader(io.StringIO("\n".join(lines))))
    if not rows or any(not (r.get("slot") or "").strip() for r in rows):
        return None
    return rows


def load_human_csv(path: str) -> list[dict[str, str]] | None:
    with open(path) as fh:
        return read_human_csv(fh.read())


def human_step(state: StepState, row: dict[str, str]) -> StepResult:
    """Replay one row: apply its moves, place the prompt, validate.

    ``moves`` is ``prompt:new_slot`` separated by ';', applied together before the
    new prompt is placed. Stops with a message naming the row on any error.
    """
    T = state.template
    where = f"human_incremental.csv, step {row.get('step')} (prompt {row.get('prompt_id')})"
    if row["prompt_id"].strip() != state.new:
        raise InvalidAssignment(f"{where}: expected prompt {state.new} at this step")
    slot_of = dict(state.old)
    moves = []
    for item in (row.get("moves") or "").split(";"):
        if not item.strip():
            continue
        try:
            p, s = (v.strip() for v in item.split(":"))
        except ValueError:
            raise InvalidAssignment(f"{where}: cannot read move '{item}', use prompt:slot") from None
        if p not in slot_of:
            raise InvalidAssignment(f"{where}: move of {p}, which is not in the tree yet")
        if slot_of[p] != s:
            moves.append((p, slot_of[p], s))
        slot_of[p] = s
    slot_of[state.new] = row["slot"].strip()
    a = Assignment(slot_of, dict(state.titles))
    try:
        validate(a, T, state.prompts)
    except InvalidAssignment as e:
        raise InvalidAssignment(f"{where}: {e}") from None
    if moves:
        action = "restructure"
    elif T.slots[slot_of[state.new]].parent is None:
        action = "new_tree"
    else:
        action = "branch"
    return StepResult(state.step, state.new, action, a, moves=moves, parent=a.parent_prompt(state.new, T))
