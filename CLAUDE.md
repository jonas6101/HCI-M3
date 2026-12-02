# CLAUDE.md

Project: *Designing Prompt Trees for Coherent and Fast Navigation*, HCI 2026 Milestone 3
(branch `fold`). Read [docs/PLAN.md](docs/PLAN.md) and the formulation in
[report/draft_report.md](report/draft_report.md) (Sections 2–3) before changing anything. Do not
change the formulation without asking.

Environment: `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`.
Tests: `.venv/bin/python -m pytest`.

## Conventions
- English everywhere: code, comments, notebook, report, commit messages.
- The notebook `deliverables/UIOptimization/ui_optimization.ipynb` is the source of the integer program
  (`build_model`, `solve_step`); helper code lives only in `utils.py` (logic) and `visualization.py`
  (figures) next to it. Keep the notebook and the helpers simple.
- Text cells describe only what the outputs show; never write results that were not produced by code.
  After changing the model or the case, re-execute the notebook and update the "Findings" cells and the
  report's numbers.
- Never call an LLM; the judge is the oracle derived from the ideal tree in `session.yaml`.
- Ask the user before changing the formulation, the case, or what goes into `deliverables/`.
