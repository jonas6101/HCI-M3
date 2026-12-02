# prompt-tree-ip

**Designing Prompt Trees for Coherent and Fast Navigation** (HCI 2026, Milestone 3: UI Optimization)

Our prototype shows every prompt a student sends to an LLM as a node in a sidebar tree: broad
questions on top, follow-ups underneath. Each time a new prompt arrives, an integer program (Gurobi)
re-assigns all prompts to the slots of a fixed sidebar template (2 trees, 4 children per slot, depth 3).
It trades off the semantic fit of every parent–child pair, the navigation time to the prompts the
student returns to, and familiarity (moving learned prompts costs more, the farther they move). Every
list shows three items; a fourth is folded behind a "▸ more" row and costs one extra click.

The formulation, its sources and the results are explained in
[report/draft_report.md](report/draft_report.md).

## Layout

| Path | Content |
|---|---|
| `deliverables/UIOptimization/ui_optimization.ipynb` | The submission notebook: problem, parameters, the integer program (gurobipy), the case step by step, alternatives, what-if analysis, final design |
| `deliverables/UIOptimization/utils.py` | Slot template and navigation time (with the fold rule), session and oracle judge, per-step state, baselines, running a method, metrics, export |
| `deliverables/UIOptimization/visualization.py` | Tree figures, step view, comparison of methods, animation |
| `deliverables/UIOptimization/session.yaml` | The case: ideal tree, arrival order, revisits, and a slot for the human-made design |
| `deliverables/UIOptimization/export/ip_session.json` | The IP's tree after every step, for the Milestone 4 prototype |
| `deliverables/UIOptimization/requirements.txt` | Packages the notebook needs |
| `report/draft_report.md` | Draft of the "UI Optimization" PDF |
| `tests/test_utils.py` | Tests of the helpers and of the IP (the IP cell is executed from the notebook) |

## Run

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest
.venv/bin/jupyter nbconvert --to notebook --execute --inplace deliverables/UIOptimization/ui_optimization.ipynb
```

Or open the notebook in VS Code / Jupyter with the `.venv` kernel and run all cells from its folder.
Gurobi's pip package ships a size-limited license (2,000 variables and constraints); the case needs
at most 463 variables and 634 constraints per step.

## Human-made design

`session.yaml` has a `human_design` block: a group member who has not seen the IP's results fills in,
for every step, the slot of the new prompt and any moves. The notebook adds the design to the
comparison (Section 5) as soon as every slot is filled in.
