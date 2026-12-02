"""Metrics: the IP objective for any assignment, accuracy against the ideal tree,
navigation time and move statistics."""

from __future__ import annotations

from typing import Any

from prompttree.model import Assignment, Params, Scores, Session, StepState
from prompttree.template import Template, nav_time


def objective_parts(slot_of: dict[str, str], state: StepState, scores: Scores,
                    params: Params) -> dict[str, float]:
    """The four IP objective terms for an arbitrary assignment at this step.

    Computed with the same weights and scores for every method so methods are
    comparable. Prompts that could not be placed (action ``full``) are ignored.
    """
    T = state.template
    at = {s: p for p, s in slot_of.items()}
    fit = 0.0
    for p, s in slot_of.items():
        par = T.slots[s].parent
        fit += scores.r(p) if par is None else scores.a(at[par], p)
    nav = sum(state.f.get(p, 1.0) * nav_time(p, s, state) for p, s in slot_of.items())
    moved = [p for p, s in state.old.items() if p in slot_of and slot_of[p] != s]
    parts = {"fit": params.alpha * fit,
             "nav": -params.beta * nav,
             "move": -params.mu * sum(state.w[p] * T.dist(slot_of[p], state.old[p]) for p in moved),
             "restructure": -params.F * (1.0 if moved else 0.0)}
    parts["total"] = sum(parts.values())
    return parts


def expected_nav_time(slot_of: dict[str, str], f: dict[str, float], template: Template) -> float:
    """sum_p f[p] * T(slot(p)) in seconds."""
    return sum(f.get(p, 1.0) * template.T(s) for p, s in slot_of.items())


def parent_accuracy(slot_of: dict[str, str], arrived: list[str], session: Session,
                    template: Template) -> float:
    """Share of arrived prompts whose parent prompt (None for a root) equals the
    ideal parent. Unplaced prompts count as wrong."""
    if not arrived:
        return float("nan")
    a = Assignment(slot_of)
    ok = sum(1 for p in arrived if p in slot_of
             and a.parent_prompt(p, template) == session.ideal_parent[p])
    return ok / len(arrived)


def wrong_parent(slot_of: dict[str, str], session: Session, template: Template) -> set[str]:
    """Prompts whose parent differs from the ideal tree."""
    a = Assignment(slot_of)
    return {p for p in slot_of if a.parent_prompt(p, template) != session.ideal_parent[p]}


def tree_root(slot_of: dict[str, str], p: str, template: Template) -> str:
    """Root slot of the tree that holds prompt p."""
    return template.slots[slot_of[p]].path[0]


def same_tree_f1(slot_of: dict[str, str], arrived: list[str], session: Session,
                 template: Template) -> float:
    """Pairwise F1 of 'p and q are in the same tree' against the ideal tree."""
    placed = [p for p in arrived if p in slot_of]
    tp = fp = fn = 0
    for i, p in enumerate(arrived):
        for q in arrived[i + 1:]:
            ideal = session.ideal_root_of(p) == session.ideal_root_of(q)
            pred = (p in slot_of and q in slot_of
                    and tree_root(slot_of, p, template) == tree_root(slot_of, q, template))
            tp += ideal and pred
            fp += (not ideal) and pred
            fn += ideal and not pred
    if not placed or tp == 0:
        return 0.0 if (fp or fn) else 1.0
    prec, rec = tp / (tp + fp), tp / (tp + fn)
    return 2 * prec * rec / (prec + rec)


def step_rows(records: list[dict[str, Any]], session: Session, template: Template) -> list[dict[str, Any]]:
    """One row of metrics per step of a run (records from simulate.run)."""
    rows = []
    cum_moves = 0
    cum_wmoves = 0.0
    restructures = 0
    for i, r in enumerate(records):
        arrived = session.arrival[: i + 1]
        slot_of = r["assignment"]
        cum_moves += len(r["moves"])
        cum_wmoves += r["weighted_moves"]
        restructures += r["action"] == "restructure"
        row = {"method": r["method"], "step": r["step"], "new_prompt": r["new_prompt"],
               "action": r["action"], "expected": session.expect.get(r["new_prompt"], ""),
               "parent": r["parent"], "ideal_parent": session.ideal_parent[r["new_prompt"]],
               **{f"obj_{k}": v for k, v in r["parts"].items()},
               "parent_acc": parent_accuracy(slot_of, arrived, session, template),
               "tree_f1": same_tree_f1(slot_of, arrived, session, template),
               "nav_time": expected_nav_time(slot_of, r["f"], template),
               "moves": len(r["moves"]), "cum_moves": cum_moves,
               "weighted_moves": r["weighted_moves"], "cum_weighted_moves": cum_wmoves,
               "restructures": restructures, "unplaced": len(arrived) - len(slot_of),
               "n_vars": r.get("n_vars", 0), "n_constrs": r.get("n_constrs", 0),
               "runtime": r.get("runtime", 0.0), "gap": r.get("gap", 0.0)}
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
            "fit (final)": last["obj_fit"], "nav term (final)": last["obj_nav"],
            "parent accuracy": last["parent_acc"], "same-tree F1": last["tree_f1"],
            "nav time [s]": last["nav_time"], "moved prompts": last["cum_moves"],
            "weighted moves": last["cum_weighted_moves"], "restructures": last["restructures"],
            "unplaced": last["unplaced"],
            "max runtime [s]": max(r["runtime"] for r in rows),
            "max MIP gap": max((r["gap"] for r in rows), default=0.0)}


def markdown_table(df: Any, digits: int = 3) -> str:
    """DataFrame -> GitHub markdown table (without the optional tabulate dependency)."""
    def fmt(v: Any) -> str:
        if isinstance(v, float):
            return "" if v != v else f"{v:.{digits}f}"
        return str(v)

    head = [str(df.index.name or "")] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for idx, row in df.iterrows():
        lines.append("| " + " | ".join([str(idx)] + [fmt(v) for v in row]) + " |")
    return "\n".join(lines) + "\n"
