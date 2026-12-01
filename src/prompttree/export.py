"""Prototype export (PLAN Section 9): the tree after every step of the scripted
session, as JSON the Milestone 4 prototype can load."""

from __future__ import annotations

import json
import os
from typing import Any

from prompttree.model import Session
from prompttree.template import Template


def session_json(records: list[dict[str, Any]], session: Session, template: Template) -> dict[str, Any]:
    """Build the export for one run (records from simulate.run)."""
    steps = []
    for r in records:
        at = {s: p for p, s in r["assignment"].items()}
        tree = [{"slot": s, "parent_slot": template.slots[s].parent, "prompt_id": at[s],
                 "title": r["titles"].get(at[s], at[s])} for s in template.ids if s in at]
        steps.append({"step": r["step"], "new_prompt": r["new_prompt"], "action": r["action"],
                      "moves": r["moves"], "tree": tree})
    return {"method": records[0]["method"], "score_source": records[0]["score_source"],
            "template": {"R": template.R, "b": template.b, "D": template.D},
            "prompts": {p: {"title": records[-1]["titles"].get(p, session.title[p]), "text": session.text[p]}
                        for p in session.arrival},
            "steps": steps}


def export_session(records: list[dict[str, Any]], session: Session, template: Template,
                   out_dir: str = "prototype_export") -> str:
    """Write ``<out_dir>/<method>/session.json`` and return its path."""
    data = session_json(records, session, template)
    path = os.path.join(out_dir, data["method"], "session.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(data, fh, indent=1, ensure_ascii=False)
    return path
