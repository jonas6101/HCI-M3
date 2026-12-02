"""Data model: assignments, validation, the session (ideal tree), judge scores,
parameters and the per-step state the IP is built from."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from prompttree.template import Template, build_template


# ----------------------------------------------------------------------------
# Assignment
# ----------------------------------------------------------------------------
class InvalidAssignment(ValueError):
    """Raised when an assignment violates C1 to C4 or the template depth."""


@dataclass
class Assignment:
    """Prompt -> slot mapping plus the short titles shown in the sidebar."""

    slot_of: dict[str, str] = field(default_factory=dict)
    titles: dict[str, str] = field(default_factory=dict)

    def prompt_at(self) -> dict[str, str]:
        """Slot -> prompt (only occupied slots)."""
        return {s: p for p, s in self.slot_of.items()}

    def parent_prompt(self, p: str, template: Template) -> str | None:
        """Prompt in the parent slot of ``p`` (None if ``p`` sits in a root slot)."""
        ps = template.slots[self.slot_of[p]].parent
        return None if ps is None else self.prompt_at().get(ps)

    def copy(self) -> "Assignment":
        return Assignment(dict(self.slot_of), dict(self.titles))

    def to_dict(self) -> dict[str, Any]:
        return {"slot_of": dict(self.slot_of), "titles": dict(self.titles)}

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Assignment":
        return Assignment(dict(d["slot_of"]), dict(d.get("titles", {})))


def validate(assignment: Assignment | dict[str, str], template: Template,
             prompts: list[str] | None = None) -> None:
    """Check C1 to C4 and the template depth; raise InvalidAssignment naming every problem.

    C1: every prompt in exactly one slot (checked against ``prompts`` if given),
    C2: at most one prompt per slot, C3: no slot under an empty slot,
    C4: siblings fill without gaps. Slots outside the template (e.g. too deep) fail too.
    """
    slot_of = assignment.slot_of if isinstance(assignment, Assignment) else assignment
    errors: list[str] = []
    for p, s in slot_of.items():
        if s not in template.slots:
            errors.append(f"{p} is in slot {s}, which is not in the template "
                          f"(R={template.R}, b={template.b}, D={template.D})")
    if prompts is not None:  # C1
        missing = [p for p in prompts if p not in slot_of]
        extra = [p for p in slot_of if p not in prompts]
        if missing:
            errors.append(f"C1: prompts without a slot: {missing}")
        if extra:
            errors.append(f"C1: unknown prompts placed: {extra}")
    occupied: dict[str, list[str]] = {}
    for p, s in slot_of.items():
        occupied.setdefault(s, []).append(p)
    for s, ps in occupied.items():  # C2
        if len(ps) > 1:
            errors.append(f"C2: slot {s} holds more than one prompt: {sorted(ps)}")
    for s, ps in occupied.items():
        sl = template.slots.get(s)
        if sl is None:
            continue
        if sl.parent is not None and sl.parent not in occupied:  # C3
            errors.append(f"C3: {ps[0]} in {s} sits under the empty slot {sl.parent}")
        if sl.prev is not None and sl.prev not in occupied:  # C4
            errors.append(f"C4: {ps[0]} in {s} leaves a gap: sibling slot {sl.prev} is empty")
    if errors:
        raise InvalidAssignment("Invalid assignment:\n  - " + "\n  - ".join(errors))


def valid_free_slots(assignment: Assignment | dict[str, str], template: Template) -> list[str]:
    """Free slots a new prompt could take without moving anything (keeps C3 and C4)."""
    slot_of = assignment.slot_of if isinstance(assignment, Assignment) else assignment
    occ = set(slot_of.values())
    out = []
    for s, sl in template.slots.items():
        if s in occ:
            continue
        if sl.parent is not None and sl.parent not in occ:
            continue
        if sl.prev is not None and sl.prev not in occ:
            continue
        out.append(s)
    return out


# ----------------------------------------------------------------------------
# Session (ideal tree, arrival order, revisits)
# ----------------------------------------------------------------------------
@dataclass
class Session:
    """The scripted study session: ideal tree, arrival order and revisits."""

    name: str
    template: dict[str, int]  # {"R":..,"b":..,"D":..}
    text: dict[str, str]  # prompt -> full prompt text
    title: dict[str, str]  # prompt -> short title
    ideal_parent: dict[str, str | None]  # prompt -> ideal parent (None for roots)
    ideal_children: dict[str, list[str]]  # prompt -> children in order
    ideal_roots: list[str]
    arrival: list[str]  # arrival order
    expect: dict[str, str]  # prompt -> intended outcome at its arrival
    note: dict[str, str]  # prompt -> why
    revisits: list[tuple[int, str]]  # (step, prompt)

    @property
    def prompts(self) -> list[str]:
        return list(self.arrival)

    def ideal_root_of(self, p: str) -> str:
        while self.ideal_parent[p] is not None:
            p = self.ideal_parent[p]  # type: ignore[assignment]
        return p

    def ideal_ancestors(self, p: str) -> list[str]:
        out = []
        q = self.ideal_parent[p]
        while q is not None:
            out.append(q)
            q = self.ideal_parent[q]
        return out

    def ideal_assignment(self, template: Template) -> Assignment:
        """Map the ideal tree onto the template: trees on S1, S2, ..., children in order."""
        slot_of: dict[str, str] = {}

        def place(p: str, s: str) -> None:
            slot_of[p] = s
            for k, c in enumerate(self.ideal_children.get(p, []), start=1):
                place(c, f"{s}.{k}")

        for k, r in enumerate(self.ideal_roots, start=1):
            place(r, f"S{k}")
        a = Assignment(slot_of, dict(self.title))
        validate(a, template, self.prompts)
        return a

    def to_dict(self) -> dict[str, Any]:
        def tree(p: str) -> dict[str, Any]:
            d: dict[str, Any] = {"id": p, "text": self.text[p], "title": self.title[p]}
            if self.ideal_children.get(p):
                d["children"] = [tree(c) for c in self.ideal_children[p]]
            return d

        return {
            "session": self.name,
            "template": dict(self.template),
            "trees": [tree(r) for r in self.ideal_roots],
            "arrival_order": [{"id": p, "expect": self.expect.get(p, ""), "note": self.note.get(p, "")}
                              for p in self.arrival],
            "revisits": [{"step": t, "prompt": p} for t, p in self.revisits],
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Session":
        text: dict[str, str] = {}
        title: dict[str, str] = {}
        parent: dict[str, str | None] = {}
        children: dict[str, list[str]] = {}

        def walk(node: dict[str, Any], par: str | None) -> None:
            p = node["id"]
            if p in text:
                raise ValueError(f"prompt id {p} appears twice in the ideal tree")
            text[p], title[p], parent[p] = node["text"], node["title"], par
            children[p] = [c["id"] for c in node.get("children", [])]
            for c in node.get("children", []):
                walk(c, p)

        roots = []
        for t in d["trees"]:
            walk(t, None)
            roots.append(t["id"])
        arrival, expect, note = [], {}, {}
        for e in d["arrival_order"]:
            if isinstance(e, str):
                arrival.append(e)
            else:
                arrival.append(e["id"])
                expect[e["id"]] = e.get("expect", "")
                note[e["id"]] = e.get("note", "")
        if sorted(arrival) != sorted(text):
            raise ValueError("arrival_order must list every prompt of the ideal tree exactly once; "
                             f"missing {sorted(set(text) - set(arrival))}, "
                             f"unknown {sorted(set(arrival) - set(text))}")
        revisits = [(int(r["step"]), r["prompt"]) for r in d.get("revisits", [])]
        for t, p in revisits:
            if p not in arrival or arrival.index(p) + 1 >= t:
                raise ValueError(f"revisit of {p} at step {t}: the prompt must arrive before step {t}")
        return Session(d["session"], dict(d["template"]), text, title, parent, children, roots,
                       arrival, expect, note, revisits)


def load_session(path: str) -> Session:
    """Load ``data/ideal_tree.yaml``."""
    import yaml  # local import: the submission notebook gets the session as JSON

    with open(path) as fh:
        return Session.from_dict(yaml.safe_load(fh))


# ----------------------------------------------------------------------------
# Judge scores
# ----------------------------------------------------------------------------
@dataclass
class Scores:
    """Raw judge scores on the 1..5 scale; the IP uses the rescaled values.

    ``pair[(p, q)]`` is the fit of q as a child of p, ``root[q]`` the fit of q as
    the root of a tree. Scores are written once and never re-scored.
    """

    source: str
    pair: dict[tuple[str, str], float] = field(default_factory=dict)
    root: dict[str, float] = field(default_factory=dict)
    titles: dict[str, str] = field(default_factory=dict)

    def a(self, p: str, q: str) -> float:
        """Fit of q as a child of p in [0, 1]; a[p, p] = 0."""
        if p == q:
            return 0.0
        return (self.pair[(p, q)] - 1.0) / 4.0

    def r(self, q: str) -> float:
        """Fit of q as the root of a tree in [0, 1]."""
        return (self.root[q] - 1.0) / 4.0

    def put_pair(self, p: str, q: str, value: float) -> None:
        self.pair.setdefault((p, q), value)  # write once

    def put_root(self, q: str, value: float) -> None:
        self.root.setdefault(q, value)

    def put_title(self, q: str, title: str) -> None:
        self.titles.setdefault(q, title)

    def to_dict(self) -> dict[str, Any]:
        return {"source": self.source,
                "root_fit": dict(self.root),
                "pair_fit": {f"{p}|{q}": v for (p, q), v in self.pair.items()},
                "titles": dict(self.titles)}

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Scores":
        pair = {tuple(k.split("|")): v for k, v in d["pair_fit"].items()}
        return Scores(d["source"], pair, dict(d["root_fit"]), dict(d.get("titles", {})))  # type: ignore[arg-type]


# ----------------------------------------------------------------------------
# Parameters and per-step state
# ----------------------------------------------------------------------------
@dataclass
class Params:
    """Weights, thresholds and solver settings (config.yaml)."""

    alpha: float = 1.0
    beta: float = 0.1
    mu: float = 0.3
    F: float = 0.2
    tau: float = 0.25
    t_c: float = 1.0  # constant time per level: tau_C + Fitts' intercept a
    t_r: float = 0.5
    fitts_b: float = 0.0
    time_limit: float = 10.0
    size_limited: bool = True
    R: int = 4
    b: int = 3
    D: int = 3
    seed: int = 42

    def template(self) -> Template:
        return build_template(self.R, self.b, self.D, self.t_c, self.t_r, self.fitts_b)

    def replace(self, **kw: Any) -> "Params":
        d = dict(self.__dict__)
        d.update(kw)
        return Params(**d)


def params_from_config(cfg: dict[str, Any]) -> Params:
    return Params(
        alpha=cfg["weights"]["alpha"], beta=cfg["weights"]["beta"], mu=cfg["weights"]["mu"],
        F=cfg["weights"]["F"], tau=cfg["tau"],
        t_c=cfg["user"]["tau_C"] + cfg["user"]["fitts_a"], t_r=cfg["user"]["t_r"],
        fitts_b=cfg["user"]["fitts_b"], time_limit=cfg["gurobi"]["time_limit"],
        size_limited=cfg["gurobi"]["size_limited"], R=cfg["template"]["R"],
        b=cfg["template"]["b"], D=cfg["template"]["D"], seed=cfg["seed"])


def load_config(path: str = "config.yaml") -> dict[str, Any]:
    import yaml

    with open(path) as fh:
        return yaml.safe_load(fh)


@dataclass
class StepState:
    """Everything the IP needs at one step: the new prompt n, the old slots s0,
    revisit weights f and move weights w (exposure: w = f)."""

    step: int
    new: str
    old: dict[str, str]  # s0[p] for p in P_old
    f: dict[str, float]  # revisit weight for every prompt in P
    w: dict[str, float]  # move weight for every p in P_old
    template: Template
    titles: dict[str, str] = field(default_factory=dict)

    @property
    def prompts(self) -> list[str]:
        return list(self.old) + [self.new]


def make_state(step: int, new: str, old: dict[str, str], created: dict[str, int],
               revisit_log: list[tuple[int, str]], template: Template,
               titles: dict[str, str] | None = None) -> StepState:
    """Build the state for ``step``.

    f[p] = 1 + number of revisits of p so far. The move weight is the exposure,
    w[p] = f[p]: the place of a prompt is learned by opening it (long-term memory),
    while working memory of where it sat fades within seconds. Revisits listed for
    step t happen just before prompt t arrives, so they already count at step t.
    ``created`` (step each prompt arrived) is kept for the callers' records.
    """
    counts: dict[str, int] = {}
    for t, p in revisit_log:
        if t <= step:
            counts[p] = counts.get(p, 0) + 1
    f = {p: 1.0 + counts.get(p, 0) for p in list(old) + [new]}
    w = {p: f[p] for p in old}
    return StepState(step, new, dict(old), f, w, template, dict(titles or {}))
