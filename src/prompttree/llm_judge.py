"""LLM judge (PLAN Phase 6): Claude Haiku scores the fit of each new prompt.

One call per arriving prompt. The call sees the new prompt and all earlier
prompts (id, title, text, shuffled with a fixed seed) and returns, on the same
1..5 scale as the oracle:

* ``root_fit``: how well the new prompt opens a topic on its own;
* ``as_child_of``: fit of the new prompt as a child of each earlier prompt;
* ``as_parent_of``: fit of each earlier prompt as a child of the new prompt.

Every answer is cached in ``data/cache/llm/`` by a hash of (model, template
version, prompt), so a rerun is reproducible and makes no new calls. The model
is called through the Anthropic API if ``ANTHROPIC_API_KEY`` is set, otherwise
through the logged-in Claude Code CLI (no tools, no project context). The CLI
has no temperature setting; the cache is what makes the scores reproducible.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import tempfile
import urllib.request
from typing import Any

from pydantic import BaseModel, Field

from prompttree.model import Scores, Session

MODEL = "claude-haiku-5-5"  # Claude Haiku 5.5
TEMPLATE_VERSION = "v1"

SYSTEM = "You rate how study questions to an AI tutor relate to each other. Answer with one JSON object only."

RUBRIC = """A student studies with an AI tutor. The tutor shows the student's questions in a sidebar tree:
broad questions on top, more specific follow-up questions underneath their parent question.

Rate how well the NEW question fits in this tree, relative to each EARLIER question. Use only 1..5.

root_fit: how well the NEW question opens a topic on its own (a top-level node).
  5 = broad question that opens a topic
  3 = could stand alone, but is fairly specific
  1 = only makes sense as a follow-up of another question

as_child_of: for each earlier question p, how well the NEW question fits directly UNDER p.
  5 = direct follow-up: a more specific question about exactly p's subject
  4 = belongs under p, but more naturally one level deeper (a follow-up of a follow-up of p)
  3 = same broader topic as p, but a sibling rather than a child
  2 = loosely related
  1 = unrelated, or the NEW question is broader than p

as_parent_of: for each earlier question p, how well p fits directly UNDER the NEW question (same scale, roles swapped).

Judge the meaning, not shared words. Several questions may get the same score.
Return every earlier question id exactly once in both lists."""


class PairFit(BaseModel):
    prompt_id: str
    fit: int = Field(ge=1, le=5)


class JudgeAnswer(BaseModel):
    prompt_id: str
    root_fit: int = Field(ge=1, le=5)
    as_child_of: list[PairFit]
    as_parent_of: list[PairFit]


def build_prompt(session: Session, new: str, existing: list[str], seed: int) -> str:
    """The message for one arriving prompt; earlier prompts are shuffled with a fixed seed."""
    order = list(existing)
    random.Random(f"{seed}|{new}").shuffle(order)
    lines = [RUBRIC, "", "EARLIER questions:"]
    if not order:
        lines.append("(none: this is the first question; return empty lists)")
    for p in order:
        lines.append(f'- id {p}: "{session.title[p]}": {session.text[p]}')
    lines += ["", f'NEW question: id {new}: "{session.title[new]}": {session.text[new]}', "",
              'Answer format: {"prompt_id": "' + new + '", "root_fit": 1..5, '
              '"as_child_of": [{"prompt_id": "...", "fit": 1..5}, ...], '
              '"as_parent_of": [{"prompt_id": "...", "fit": 1..5}, ...]}']
    return "\n".join(lines)


def parse_answer(text: str, new: str, existing: list[str]) -> JudgeAnswer:
    """Validate the answer: schema, the right new id, and every earlier id exactly once."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON object in the answer")
    ans = JudgeAnswer.model_validate(json.loads(m.group(0)))
    if ans.prompt_id != new:
        raise ValueError(f"answer is for {ans.prompt_id}, expected {new}")
    for name, lst in (("as_child_of", ans.as_child_of), ("as_parent_of", ans.as_parent_of)):
        ids = [x.prompt_id for x in lst]
        if sorted(ids) != sorted(existing):
            raise ValueError(f"{name}: ids {sorted(ids)} != expected {sorted(existing)}")
    return ans


# ---------------------------------------------------------------------------- calling the model
def _ask_api(prompt: str, model: str, key: str) -> tuple[str, str]:
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages", method="POST",
        data=json.dumps({"model": model, "max_tokens": 4000, "temperature": 0, "system": SYSTEM,
                         "messages": [{"role": "user", "content": prompt}]}).encode(),
        headers={"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        data = json.loads(r.read())
    return "".join(b.get("text", "") for b in data["content"]), data.get("model", model)


def _find_claude() -> str | None:
    found = [shutil.which("claude")] + glob.glob(os.path.expanduser(
        "~/.vscode/extensions/anthropic.claude-code-*/resources/native-binary/claude"))
    for exe in [e for e in found if e]:
        if "--safe-mode" in subprocess.run([exe, "--help"], capture_output=True, text=True).stdout:
            return exe
    return None


def _ask_cli(prompt: str, model: str, exe: str) -> tuple[str, str]:
    """One fresh `claude -p` process: no tools, no project context, no saved session, empty folder."""
    env = {k: v for k, v in os.environ.items()
           if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDECODE", "CLAUDE_PID", "CLAUDE_EFFORT")
           and not k.startswith(("CLAUDE_CODE_", "CLAUDE_AGENT_SDK"))}
    cmd = [exe, "-p", "--model", model, "--safe-mode", "--tools", "", "--no-session-persistence",
           "--system-prompt", SYSTEM, "--output-format", "json"]
    with tempfile.TemporaryDirectory() as empty:
        r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, cwd=empty, env=env, timeout=600)
    try:
        data = json.loads(r.stdout)
    except json.JSONDecodeError as err:
        raise RuntimeError(f"claude CLI failed (exit {r.returncode}): {(r.stderr or r.stdout)[-500:]}") from err
    if data.get("is_error"):
        raise RuntimeError(f"claude CLI could not answer: {data.get('result') or data.get('subtype')}")
    return data["result"], next(iter(data.get("modelUsage") or {}), model)


def ask(prompt: str, model: str = MODEL) -> tuple[str, str]:
    """(answer text, model that answered)."""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if key:
        return _ask_api(prompt, model, key)
    exe = _find_claude()
    if exe:
        return _ask_cli(prompt, model, exe)
    raise RuntimeError("No LLM available: set ANTHROPIC_API_KEY or log in to the Claude Code CLI.")


# ---------------------------------------------------------------------------- cached judge
class LLMJudge:
    """Scores from Claude Haiku, cached per call; same interface as OracleJudge."""

    def __init__(self, session: Session, cache_dir: str = "data/cache/llm", model: str = MODEL,
                 seed: int = 42):
        self.session, self.cache_dir, self.model, self.seed = session, cache_dir, model, seed
        self.answered_by: dict[str, str] = {}

    @property
    def source(self) -> str:
        return f"llm_{self.model}"

    def _cached(self, new: str, prompt: str, existing: list[str]) -> JudgeAnswer:
        key = hashlib.sha256(f"{self.model}|{TEMPLATE_VERSION}|{prompt}".encode()).hexdigest()[:16]
        path = os.path.join(self.cache_dir, f"{new}_{key}.json")
        if os.path.exists(path):
            with open(path) as fh:
                rec = json.load(fh)
            self.answered_by[new] = rec["model"]
            return parse_answer(rec["answer"], new, existing)
        for attempt in (1, 2):  # one retry on an unreadable answer
            text, model = ask(prompt, self.model)
            try:
                ans = parse_answer(text, new, existing)
                break
            except (ValueError, json.JSONDecodeError) as err:
                if attempt == 2:
                    raise
                print(f"  {new}: unreadable answer ({err}), asking again")
        os.makedirs(self.cache_dir, exist_ok=True)
        with open(path, "w") as fh:
            json.dump({"model": model, "template": TEMPLATE_VERSION, "prompt": prompt, "answer": text}, fh, indent=1)
        self.answered_by[new] = model
        return ans

    def score_new(self, new: str, existing: list[str], store: Scores) -> None:
        prompt = build_prompt(self.session, new, existing, self.seed)
        ans = self._cached(new, prompt, existing)
        store.put_root(new, ans.root_fit)
        store.put_title(new, self.session.title[new])
        for x in ans.as_child_of:
            store.put_pair(x.prompt_id, new, x.fit)
        for x in ans.as_parent_of:
            store.put_pair(new, x.prompt_id, x.fit)


def agreement(llm: Scores, oracle: Scores, session: Session) -> dict[str, Any]:
    """LLM vs. oracle: Spearman correlation over all pair scores, best-parent hits, root/child confusion."""
    import numpy as np
    import pandas as pd

    keys = sorted(oracle.pair)
    ranks = [pd.Series([src.pair[k] for k in keys]).rank() for src in (oracle, llm)]
    rho = float(ranks[0].corr(ranks[1]))  # Spearman = Pearson on ranks (no scipy)
    exact = float(np.mean([oracle.pair[k] == llm.pair[k] for k in keys]))
    hits, n_child = 0, 0
    for t, q in enumerate(session.arrival):
        ideal = session.ideal_parent[q]
        earlier = session.arrival[:t]
        if ideal is None or not earlier:
            continue
        n_child += 1
        best = max(llm.pair[(p, q)] for p in earlier)
        hits += llm.pair[(ideal, q)] == best
    roots = [q for q in session.arrival if session.ideal_parent[q] is None]
    kids = [q for q in session.arrival if session.ideal_parent[q] is not None]
    return {"pairs": len(keys), "spearman": rho, "exact_match": exact,
            "best_parent_hits": f"{hits}/{n_child}",
            "root_fit_true_roots": [llm.root[q] for q in roots],
            "root_fit_children_mean": float(np.mean([llm.root[q] for q in kids])),
            "root_fit_children_ge4": int(sum(llm.root[q] >= 4 for q in kids))}
