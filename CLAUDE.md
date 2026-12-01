# CLAUDE.md

The single source of truth for this repository is [docs/PLAN.md](docs/PLAN.md)
(implementation plan for *Designing Prompt Trees for Coherent and Fast Navigation*,
HCI 2026 Milestone 3). Read it before changing anything. Do not change the
formulation in Section 4 without asking.

Environment: `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`
(installs `src/prompttree` in editable mode). Tests: `.venv/bin/python -m pytest`.

## Conventions (PLAN Section 11)
- Notebooks stay thin; logic lives in `src/prompttree/` with type hints and docstrings.
- Every notebook starts with its question and ends with a "Findings" cell of 3 to 5 bullets that only describe what the outputs show. Never write results that were not produced by code.
- Never call an LLM outside the cached wrapper.
- Seed everything from `config.yaml`.
- Commit after every phase with a descriptive message. Never commit `.env` or `data/cache/`.
- Ask the user before: changing Section 4, choosing the LLM provider, spending on API calls, or changing what goes into `deliverables/`.
- At the end of each work session, print a short status: phases done, open P1 items, anything the group must provide.
