# prompt-tree-ip

**Designing Prompt Trees for Coherent and Fast Navigation** (HCI 2026, Milestone 3: UI Optimization)

Our prototype shows the prompts a student sends to an LLM as a tree in the sidebar: broad questions
on top, follow-ups underneath. Each time a new prompt arrives, an integer program (Gurobi) assigns
*all* prompts to the slots of a fixed sidebar template (4 roots, 3 children per slot, depth 3),
trading off parent-child fit (scored by a judge), navigation time to revisited prompts, and
stability (moves break spatial memory). The plan and full formulation are in
[docs/PLAN.md](docs/PLAN.md).

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt     # also installs src/prompttree in editable mode
.venv/bin/python -m pytest                    # template, IP worked example, greedy vs brute force
```

Gurobi's pip package ships a restricted license (≤ 2,000 variables and constraints); the model
asserts this before every solve (`gurobi.size_limited` in `config.yaml`).

## Run

```bash
# regenerate and execute the analysis notebooks (outputs/ figures, tables, runs)
.venv/bin/python scripts/make_notebooks.py
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/01_data.ipynb notebooks/02_pipeline.ipynb notebooks/03_simulation.ipynb

# refresh the submission (helper files, data, requirements; re-executes the notebook, keeps its text)
.venv/bin/python scripts/build_submission.py
```

| Notebook | Question |
|---|---|
| `notebooks/01_data.ipynb` | Slot template and T(s); ideal tree; arrival order with intended outcomes |
| `notebooks/02_pipeline.ipynb` | One step: oracle judge → IP → decoded action; model size and runtime |
| `notebooks/03_simulation.ipynb` | Full session for all methods; what-if (μ × β grid, single-step flip); judge noise; template shape; prototype export |

## Layout

| Path | Content |
|---|---|
| `config.yaml` | every parameter (justified in `report/assumptions.md`) |
| `data/ideal_tree.yaml` | scripted session: ideal tree, arrival order, revisits (**draft, group review needed**) |
| `data/ideal_tree_long.yaml` | optional longer session (36 prompts, template 3/3/3) with late topic questions; chosen with `SESSION = "long"` at the top of the submission notebook |
| `data/human_incremental.csv` | human-made design, to be filled by a group member who has not seen the IP results |
| `data/scores/oracle.json` | oracle judge scores (written once) |
| `src/prompttree/` | `template` (slots, T(s), `nav_time`), `model` (assignment, validation, session, scores), `judge` (oracle), `ip` (Gurobi model, greedy mode), `baselines` (chronological, human replay), `simulate` (runs, what-if), `metrics`, `viz`, `export` |
| `outputs/` | `runs/<score_source>/<method>/step_XX.json`, `figures/`, `tables/` |
| `prototype_export/<method>/session.json` | tree after every step, for the Milestone 4 prototype |
| `report/` | `outline.md` (PDF skeleton with page budget and assets), `assumptions.md`, `references.md`, `blog_assets.md` |
| `deliverables/UIOptimization/` | `ui_optimization.ipynb` (self-contained, executed) and `requirements.txt`; the group adds the PDF |

## Methods

| Method | Description |
|---|---|
| `chronological` | no judge; fill slots breadth-first in arrival order (simple baseline) |
| `human` | group member places each prompt by hand (replayed from the CSV) |
| `greedy` | judge + IP with old prompts fixed: best free slot only (the "simple rule") |
| `ip` | judge + full IP (may move earlier prompts) |

The `ideal` tree is the evaluation target, not a method.
