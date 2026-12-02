"""Helper code for ui_optimization.ipynb (HCI 2026, Milestone 3).

Everything the notebook needs except the integer program itself, which is
written out in the notebook (Section 3):

- the slot template of the sidebar and the navigation time T(s), including the
  fold rule (every list shows at most ``visible`` items; the rest are folded
  behind a "more" row and cost one extra click),
- the session (ideal tree, arrival order, revisits) and the oracle judge,
- the per-step state, the result of a step, validation of an assignment,
- the alternatives without the IP (chronological list, human-made design),
- running a method over the session, metrics, and the export for the prototype.

An assignment is a plain dict ``{prompt: slot}``; slot ids are ``S1``, ``S2`` for
the roots, ``S1.3`` for the third child of ``S1``, and so on.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field, replace
from typing import Any, Callable

# ----------------------------------------------------------------------------
# Slot template and navigation time
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Slot:
    """One slot of the template."""

    id: str
    parent: str | None  # None for a root slot
    k: int  # 1-based position in its list
    prev: str | None  # previous sibling, None if k == 1
    depth: int  # 1 for a root slot
    path: tuple[str, ...]  # slots from depth 1 down to this slot
    folded: bool  # k > visible: hidden behind the list's "more" row
    T: float  # navigation time to this slot [s]


def level_time(k: int, t_c: float, t_r: float, fitts_b: float) -> float:
    """Time [s] for one level of the sidebar: read the labels down to row k (t_r each),
    decide once and point at row k (Fitts' law with D/W = k). t_c = tau_C + Fitts' a."""
    return t_c + t_r * k + fitts_b * math.log2(2 * k + 1)


def position_time(k: int, visible: int, t_c: float, t_r: float, fitts_b: float) -> float:
    """Time [s] to reach position k of a list that shows ``visible`` items.

    Visible items (k <= visible): one level. Folded items (k > visible): open the
    "more" row, which is row visible + 1, then reach the item among the folded ones.
    """
    if k <= visible:
        return level_time(k, t_c, t_r, fitts_b)
    return level_time(visible + 1, t_c, t_r, fitts_b) + level_time(k - visible, t_c, t_r, fitts_b)


@dataclass
class Template:
    """The slot template: R root slots, b child slots under every slot, depth D;
    every list shows ``visible`` items. ``slots`` is ordered breadth-first."""

    R: int
    b: int
    D: int
    visible: int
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
        """Child slots of ``s`` in list order (empty at depth D)."""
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


def build_template(R: int, b: int, D: int, visible: int, t_c: float, t_r: float,
                   fitts_b: float) -> Template:
    """Build the template; T(s) is the sum of the position times along the path."""
    slots: dict[str, Slot] = {}

    def time(k: int) -> float:
        return position_time(k, visible, t_c, t_r, fitts_b)

    level = [Slot(f"S{k}", None, k, f"S{k - 1}" if k > 1 else None, 1, (f"S{k}",), k > visible, time(k))
             for k in range(1, R + 1)]
    for depth in range(1, D + 1):
        for sl in level:
            slots[sl.id] = sl
        if depth == D:
            break
        level = [Slot(f"{par.id}.{k}", par.id, k, f"{par.id}.{k - 1}" if k > 1 else None, depth + 1,
                      par.path + (f"{par.id}.{k}",), k > visible, par.T + time(k))
                 for par in level for k in range(1, b + 1)]
    return Template(R, b, D, visible, slots)


# ----------------------------------------------------------------------------
# Parameters
# ----------------------------------------------------------------------------


@dataclass
class Params:
    """Template, user model, objective weights and solver settings.

    The values used in the notebook are set there (Section 2) with their sources.
    """

    R: int = 2  # root slots (trees)
    b: int = 4  # child slots per slot
    D: int = 3  # depth
    visible: int = 3  # items a list shows before folding the rest
    t_r: float = 0.25  # reading one label [s]
    tau_C: float = 0.07  # one cognitive-processor cycle [s]
    fitts_a: float = 0.0  # Fitts' law intercept [s]
    fitts_b: float = 0.22  # Fitts' law slope [s/bit]
    alpha: float = 1.0  # per unit of parent-child fit
    beta: float = 0.25  # per second of expected navigation time
    mu: float = 0.3  # per unit of exposure-weighted move distance
    F: float = 0.2  # once per restructure
    tau: float = 0.25  # minimum child-parent fit
    time_limit: float = 10.0  # Gurobi time limit per step [s]
    seed: int = 42
    size_limited: bool = True  # assert the pip license limit (2,000 variables and constraints)

    @property
    def t_c(self) -> float:
        """Constant time per level: one decision plus Fitts' intercept."""
        return self.tau_C + self.fitts_a

    def template(self) -> Template:
        return build_template(self.R, self.b, self.D, self.visible, self.t_c, self.t_r, self.fitts_b)

    def with_(self, **kw: Any) -> "Params":
        """A copy with some values changed (for the what-if analysis)."""
        return replace(self, **kw)


# ----------------------------------------------------------------------------
# Session and oracle judge
# ----------------------------------------------------------------------------


@dataclass
class Session:
    """The scripted study session: ideal tree, arrival order, revisits, and an
    optional human-made design."""

    name: str
    text: dict[str, str]  # prompt -> full text
    title: dict[str, str]  # prompt -> short title shown in the sidebar
    ideal_parent: dict[str, str | None]  # prompt -> parent in the ideal tree (None for a root)
    ideal_roots: list[str]
    arrival: list[str]  # arrival order
    expect: dict[str, str]  # prompt -> intended outcome at its arrival
    note: dict[str, str]  # prompt -> why
    revisits: list[tuple[int, str]]  # (step, prompt): re-read just before prompt `step` arrives
    human: list[dict[str, str]] | None = None  # human-made design, one row per step

    def ideal_root_of(self, p: str) -> str:
        while self.ideal_parent[p] is not None:
            p = self.ideal_parent[p]  # type: ignore[assignment]
        return p

    def ideal_ancestors(self, p: str) -> list[str]:
        out, q = [], self.ideal_parent[p]
        while q is not None:
            out.append(q)
            q = self.ideal_parent[q]
        return out

    def with_revisits(self, revisits: list[tuple[int, str]]) -> "Session":
        """A copy with other revisits (for the what-if analysis)."""
        return replace(self, revisits=list(revisits))


def load_session(path: str) -> Session:
    """Read ``session.yaml``."""
    import yaml

    with open(path) as fh:
        d = yaml.safe_load(fh)
    text: dict[str, str] = {}
    title: dict[str, str] = {}
    parent: dict[str, str | None] = {}

    def walk(node: dict[str, Any], par: str | None) -> None:
        p = node["id"]
        if p in text:
            raise ValueError(f"prompt {p} appears twice in the ideal tree")
        text[p], title[p], parent[p] = node["text"], node["title"], par
        for c in node.get("children", []):
            walk(c, p)

    roots = []
    for t in d["trees"]:
        walk(t, None)
        roots.append(t["id"])
    arrival = [e["id"] for e in d["arrival_order"]]
    if sorted(arrival) != sorted(text):
        raise ValueError(f"arrival_order must list every prompt once; missing {sorted(set(text) - set(arrival))}")
    revisits = [(int(r["step"]), r["prompt"]) for r in d.get("revisits") or []]
    for t, p in revisits:
        if arrival.index(p) + 1 >= t:
            raise ValueError(f"revisit of {p} at step {t}: the prompt must arrive before step {t}")
    human = d.get("human_design") or None
    if human and any(not str(r.get("slot") or "").strip() for r in human):
        human = None  # not filled in yet
    return Session(d["session"], text, title, parent, roots, arrival,
                   {e["id"]: e.get("expect", "") for e in d["arrival_order"]},
                   {e["id"]: e.get("note", "") for e in d["arrival_order"]}, revisits, human)


@dataclass
class Scores:
    """Judge scores on the 1..5 scale. ``pair[(p, q)]``: fit of q as a child of p;
    ``root[q]``: fit of q as the root of a tree. The IP uses them rescaled to [0, 1]."""

    source: str
    pair: dict[tuple[str, str], float]
    root: dict[str, float]

    def a(self, p: str, q: str) -> float:
        """Fit of q as a child of p in [0, 1]; a(p, p) = 0."""
        return 0.0 if p == q else (self.pair[(p, q)] - 1.0) / 4.0

    def r(self, q: str) -> float:
        """Fit of q as the root of a tree in [0, 1]."""
        return (self.root[q] - 1.0) / 4.0


def oracle_scores(session: Session) -> Scores:
    """Scores derived from the ideal tree (the group's own fit judgments).

    a: 5 if p is q's ideal parent, 4 if p is an ideal ancestor of q, 3 if both are
    in the same ideal tree otherwise, 1 otherwise (also when q is an ancestor of p).
    r: 5 for an ideal root, 2 otherwise.
    """
    pair: dict[tuple[str, str], float] = {}
    for p in session.arrival:
        for q in session.arrival:
            if p == q:
                continue
            if session.ideal_parent[q] == p:
                v = 5
            elif p in session.ideal_ancestors(q):
                v = 4
            elif q in session.ideal_ancestors(p):
                v = 1
            elif session.ideal_root_of(p) == session.ideal_root_of(q):
                v = 3
            else:
                v = 1
            pair[(p, q)] = float(v)
    root = {q: 5.0 if session.ideal_parent[q] is None else 2.0 for q in session.arrival}
    return Scores("oracle", pair, root)


# ----------------------------------------------------------------------------
# Per-step state, result of a step, validation
# ----------------------------------------------------------------------------


@dataclass
class StepState:
    """What the IP knows at one step: the new prompt, the slot of every old prompt
    (s0), revisit weights f, move weights w (= f, exposure) and the template."""

    step: int
    new: str
    old: dict[str, str]  # s0[p] for p in P_old
    f: dict[str, float]  # 1 + revisits so far, for every prompt in P
    w: dict[str, float]  # move weight for every p in P_old
    template: Template
    titles: dict[str, str] = field(default_factory=dict)

    @property
    def prompts(self) -> list[str]:
        return list(self.old) + [self.new]


def make_state(step: int, new: str, old: dict[str, str], revisits: list[tuple[int, str]],
               template: Template, titles: dict[str, str]) -> StepState:
    """State at ``step``: revisits listed for step t happen just before prompt t
    arrives, so they already count at step t. f = 1 + revisits; w = f."""
    counts: dict[str, int] = {}
    for t, p in revisits:
        if t <= step:
            counts[p] = counts.get(p, 0) + 1
    f = {p: 1.0 + counts.get(p, 0) for p in list(old) + [new]}
    return StepState(step, new, dict(old), f, {p: f[p] for p in old}, template, dict(titles))


@dataclass
class StepResult:
    """Outcome of one step for any method."""

    step: int
    new: str
    action: str  # new_tree | branch | restructure | full
    slot_of: dict[str, str]
    moves: list[tuple[str, str, str]] = field(default_factory=list)  # (prompt, old slot, new slot)
    parent: str | None = None  # prompt in the parent slot of the new prompt
    parts: dict[str, float] = field(default_factory=dict)  # fit, nav, move, restructure, total
    n_vars: int = 0
    n_constrs: int = 0
    runtime: float = 0.0
    gap: float = 0.0
    status: str = ""


class InvalidAssignment(ValueError):
    """An assignment that breaks C1 to C4 or leaves the template."""


def parent_prompt(slot_of: dict[str, str], p: str, template: Template) -> str | None:
    """Prompt in the parent slot of ``p`` (None if ``p`` sits in a root slot)."""
    ps = template.slots[slot_of[p]].parent
    return None if ps is None else {s: q for q, s in slot_of.items()}.get(ps)


def validate(slot_of: dict[str, str], template: Template, prompts: list[str] | None = None) -> None:
    """Check C1 to C4 (and that every slot exists); raise InvalidAssignment naming every problem."""
    errors = [f"{p} is in {s}, which is not in the template" for p, s in slot_of.items()
              if s not in template.slots]
    if prompts is not None:
        missing = [p for p in prompts if p not in slot_of]
        if missing:
            errors.append(f"C1: prompts without a slot: {missing}")
    occupied: dict[str, list[str]] = {}
    for p, s in slot_of.items():
        occupied.setdefault(s, []).append(p)
    for s, ps in occupied.items():
        if len(ps) > 1:
            errors.append(f"C2: slot {s} holds {sorted(ps)}")
        sl = template.slots.get(s)
        if sl and sl.parent is not None and sl.parent not in occupied:
            errors.append(f"C3: {ps[0]} in {s} sits under the empty slot {sl.parent}")
        if sl and sl.prev is not None and sl.prev not in occupied:
            errors.append(f"C4: {ps[0]} in {s} leaves a gap: {sl.prev} is empty")
    if errors:
        raise InvalidAssignment("; ".join(errors))


def valid_free_slots(slot_of: dict[str, str], template: Template) -> list[str]:
    """Free slots a new prompt could take without moving anything (keeps C3 and C4)."""
    occ = set(slot_of.values())
    return [s for s, sl in template.slots.items() if s not in occ
            and (sl.parent is None or sl.parent in occ) and (sl.prev is None or sl.prev in occ)]


def candidate_scores(state: StepState, scores: Scores, params: Params) -> dict[str, tuple[float, bool]]:
    """Objective change of every valid free slot if the new prompt went there and
    nothing moved: slot -> (alpha * fit - beta * f[n] * T(s), fit >= tau or root)."""
    T, n = state.template, state.new
    at = {s: p for p, s in state.old.items()}
    out = {}
    for s in valid_free_slots(state.old, T):
        par = T.slots[s].parent
        fit = scores.r(n) if par is None else scores.a(at[par], n)
        out[s] = (params.alpha * fit - params.beta * state.f[n] * T.T(s), par is None or fit >= params.tau)
    return out


def objective_parts(slot_of: dict[str, str], state: StepState, scores: Scores,
                    params: Params) -> dict[str, float]:
    """The four objective terms of any assignment at this step (the same weights and
    scores for every method, so methods are comparable). Unplaced prompts are ignored."""
    T = state.template
    at = {s: p for p, s in slot_of.items()}
    fit = sum(scores.r(p) if T.slots[s].parent is None else scores.a(at[T.slots[s].parent], p)
              for p, s in slot_of.items())
    nav = sum(state.f.get(p, 1.0) * T.T(s) for p, s in slot_of.items())
    moved = [p for p, s in state.old.items() if p in slot_of and slot_of[p] != s]
    parts = {"fit": params.alpha * fit,
             "nav": -params.beta * nav,
             "move": -params.mu * sum(state.w[p] * T.dist(slot_of[p], state.old[p]) for p in moved),
             "restructure": -params.F * (1.0 if moved else 0.0)}
    parts["total"] = sum(parts.values())
    return parts


# ----------------------------------------------------------------------------
# Alternatives without the IP
# ----------------------------------------------------------------------------


def chronological_step(state: StepState) -> StepResult:
    """Status quo of chat sidebars: no judge; the new prompt takes the next free slot
    in breadth-first order (roots first, then their children, ...)."""
    T = state.template
    used = set(state.old.values())
    free = [s for s in T.ids if s not in used]
    if not free:
        return StepResult(state.step, state.new, "full", dict(state.old))
    slot_of = {**state.old, state.new: free[0]}
    validate(slot_of, T, state.prompts)
    action = "new_tree" if T.slots[free[0]].parent is None else "branch"
    return StepResult(state.step, state.new, action, slot_of, parent=parent_prompt(slot_of, state.new, T))


def human_step(state: StepState, row: dict[str, str]) -> StepResult:
    """Replay one step of the human-made design: apply its moves
    (``prompt:slot; prompt:slot``), place the new prompt in ``slot``, validate."""
    T = state.template
    slot_of, moves = dict(state.old), []
    for item in str(row.get("moves") or "").split(";"):
        if item.strip():
            p, s = (v.strip() for v in item.split(":"))
            if slot_of[p] != s:
                moves.append((p, slot_of[p], s))
            slot_of[p] = s
    slot_of[state.new] = str(row["slot"]).strip()
    validate(slot_of, T, state.prompts)
    action = ("restructure" if moves else "new_tree" if T.slots[slot_of[state.new]].parent is None
              else "branch")
    return StepResult(state.step, state.new, action, slot_of, moves, parent_prompt(slot_of, state.new, T))


# ----------------------------------------------------------------------------
# Running a method over the session
# ----------------------------------------------------------------------------

Solver = Callable[..., StepResult]


def run(method: str, session: Session, scores: Scores, params: Params, solve: Solver | None = None,
        compare_greedy: bool = False) -> list[dict[str, Any]]:
    """Feed the prompts one by one into ``method`` (ip, greedy, chronological, human),
    starting from empty slots. ``solve`` is the notebook's ``solve_step``.

    Every record holds the step's result and its objective parts, recomputed with
    the same weights for every method. With ``compare_greedy`` (for ip) every step
    is also solved without moves from the same state.
    """
    T = params.template()
    slot_of: dict[str, str] = {}
    records: list[dict[str, Any]] = []
    for t, n in enumerate(session.arrival, start=1):
        titles = {p: session.title[p] for p in session.arrival[:t]}
        state = make_state(t, n, slot_of, session.revisits, T, titles)
        if method in ("ip", "greedy"):
            res = solve(state, scores, params, allow_moves=(method == "ip"))  # type: ignore[misc]
        elif method == "chronological":
            res = chronological_step(state)
        elif method == "human":
            res = human_step(state, session.human[t - 1])  # type: ignore[index]
        else:
            raise ValueError(f"unknown method {method}")
        validate(res.slot_of, T, list(slot_of) + ([n] if res.action != "full" else []))
        parts = objective_parts(res.slot_of, state, scores, params)
        if res.parts and abs(res.parts["total"] - parts["total"]) > 1e-4:
            raise AssertionError(f"step {t}: solver objective {res.parts['total']:.6f} "
                                 f"differs from the recomputed {parts['total']:.6f}")
        rec = {"method": method, "step": t, "new_prompt": n, "action": res.action, "parent": res.parent,
               "slot_of": dict(res.slot_of), "moves": res.moves, "parts": parts, "f": state.f,
               "titles": titles, "n_vars": res.n_vars, "n_constrs": res.n_constrs,
               "runtime": res.runtime, "gap": res.gap, "status": res.status}
        if compare_greedy:
            gr = solve(state, scores, params, allow_moves=False)  # type: ignore[misc]
            rec["greedy_total"] = (objective_parts(gr.slot_of, state, scores, params)["total"]
                                   if gr.action != "full" else float("nan"))
            rec["differs_from_greedy"] = gr.slot_of != res.slot_of
        records.append(rec)
        slot_of = dict(res.slot_of)
    return records


def state_at(records: list[dict[str, Any]], step: int, session: Session, params: Params) -> StepState:
    """The state the method saw at ``step`` (1-based), rebuilt from its records."""
    old = dict(records[step - 2]["slot_of"]) if step > 1 else {}
    titles = {p: session.title[p] for p in session.arrival[:step]}
    return make_state(step, session.arrival[step - 1], old, session.revisits, params.template(), titles)


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------


def parent_accuracy(slot_of: dict[str, str], arrived: list[str], session: Session,
                    template: Template) -> float:
    """Share of arrived prompts whose parent prompt equals the ideal parent
    (unplaced prompts count as wrong)."""
    ok = sum(p in slot_of and parent_prompt(slot_of, p, template) == session.ideal_parent[p] for p in arrived)
    return ok / len(arrived)


def wrong_parent(slot_of: dict[str, str], session: Session, template: Template) -> set[str]:
    """Prompts whose parent differs from the ideal tree."""
    return {p for p in slot_of if parent_prompt(slot_of, p, template) != session.ideal_parent[p]}


def same_tree_f1(slot_of: dict[str, str], arrived: list[str], session: Session, template: Template) -> float:
    """Pairwise F1 of "p and q are in the same tree" against the ideal tree."""
    tp = fp = fn = 0
    for i, p in enumerate(arrived):
        for q in arrived[i + 1:]:
            ideal = session.ideal_root_of(p) == session.ideal_root_of(q)
            pred = (p in slot_of and q in slot_of
                    and template.slots[slot_of[p]].path[0] == template.slots[slot_of[q]].path[0])
            tp, fp, fn = tp + (ideal and pred), fp + (pred and not ideal), fn + (ideal and not pred)
    if tp == 0:
        return 0.0 if (fp or fn) else 1.0
    prec, rec = tp / (tp + fp), tp / (tp + fn)
    return 2 * prec * rec / (prec + rec)


def nav_time(slot_of: dict[str, str], f: dict[str, float], template: Template) -> float:
    """Expected navigation time sum_p f[p] * T(slot(p)) [s]."""
    return sum(f.get(p, 1.0) * template.T(s) for p, s in slot_of.items())


def step_rows(records: list[dict[str, Any]], session: Session, template: Template) -> list[dict[str, Any]]:
    """One row of metrics per step of a run."""
    rows, cum_moves, restructures = [], 0, 0
    for i, r in enumerate(records):
        arrived = session.arrival[: i + 1]
        cum_moves += len(r["moves"])
        restructures += r["action"] == "restructure"
        row = {"method": r["method"], "step": r["step"], "new_prompt": r["new_prompt"],
               "action": r["action"], "intended": session.expect.get(r["new_prompt"], ""),
               **{f"obj_{k}": v for k, v in r["parts"].items()},
               "parent_acc": parent_accuracy(r["slot_of"], arrived, session, template),
               "tree_f1": same_tree_f1(r["slot_of"], arrived, session, template),
               "nav_time": nav_time(r["slot_of"], r["f"], template),
               "folded": sum(template.slots[s].folded for s in r["slot_of"].values()),
               "moves": len(r["moves"]), "cum_moves": cum_moves, "restructures": restructures,
               "unplaced": len(arrived) - len(r["slot_of"])}
        if "greedy_total" in r:
            row["greedy_total"] = r["greedy_total"]
            row["ip_minus_greedy"] = r["parts"]["total"] - r["greedy_total"]
            row["differs_from_greedy"] = r["differs_from_greedy"]
        rows.append(row)
    return rows


def final_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Final-step metrics plus sums over the run."""
    last = rows[-1]
    return {"method": last["method"],
            "objective (sum over steps)": sum(r["obj_total"] for r in rows),
            "fit (final)": last["obj_fit"], "parent accuracy": last["parent_acc"],
            "same-tree F1": last["tree_f1"], "nav time [s]": last["nav_time"],
            "folded prompts": last["folded"], "moved prompts": last["cum_moves"],
            "restructures": last["restructures"], "unplaced": last["unplaced"],
            "matches intended": sum(r["action"] == r["intended"] for r in rows)}


# ----------------------------------------------------------------------------
# Export for the prototype (Milestone 4)
# ----------------------------------------------------------------------------


def export_run(records: list[dict[str, Any]], session: Session, template: Template, path: str) -> str:
    """Write the tree after every step as JSON the prototype can load; return the path."""
    steps = []
    for r in records:
        at = {s: p for p, s in r["slot_of"].items()}
        steps.append({"step": r["step"], "new_prompt": r["new_prompt"], "action": r["action"],
                      "moves": [{"prompt": p, "from": o, "to": s} for p, o, s in r["moves"]],
                      "tree": [{"slot": s, "parent_slot": template.slots[s].parent, "position": template.slots[s].k,
                                "folded": template.slots[s].folded, "prompt_id": at[s],
                                "title": session.title[at[s]]} for s in template.ids if s in at]})
    data = {"method": records[0]["method"],
            "template": {"R": template.R, "b": template.b, "D": template.D, "visible": template.visible},
            "prompts": {p: {"title": session.title[p], "text": session.text[p]} for p in session.arrival},
            "steps": steps}
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as fh:
        json.dump(data, fh, indent=1, ensure_ascii=False)
    return path
