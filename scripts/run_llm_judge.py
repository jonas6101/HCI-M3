"""Fill data/scores/llm_<model>.json with Claude Haiku scores (PLAN Phase 6).

Run from the repository root:  .venv/bin/python scripts/run_llm_judge.py
Answers are cached in data/cache/llm/, so a rerun makes no new calls.
"""

from __future__ import annotations

import os
import sys

from prompttree.judge import load_scores, save_scores
from prompttree.llm_judge import LLMJudge, agreement
from prompttree.model import Scores, load_config, load_session


def main() -> None:
    cfg = load_config("config.yaml")
    session = load_session(cfg["paths"]["session"])
    judge = LLMJudge(session, seed=cfg["seed"])
    print(f"{len(session.arrival)} calls to {judge.model} (cached answers are reused)", flush=True)
    store = Scores(judge.source)
    for t, n in enumerate(session.arrival):
        judge.score_new(n, session.arrival[:t], store)
        print(f"  step {t + 1:2d} {n}: answered by {judge.answered_by[n]}", flush=True)
    path = os.path.join(cfg["paths"]["scores"], f"{judge.source}.json")
    save_scores(store, path)
    print("wrote", path)
    oracle = load_scores(os.path.join(cfg["paths"]["scores"], "oracle.json"))
    for k, v in agreement(store, oracle, session).items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    sys.exit(main())
