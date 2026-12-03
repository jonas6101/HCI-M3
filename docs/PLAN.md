# Implementation Plan: `prompt-tree-ip`

**Designing Prompt Trees for Coherent and Fast Navigation** (HCI 2026, Milestone 3)

This plan is written for a coding agent (Claude Code). It is the single source of truth for a new GitHub repository. It contains the full formulation, the assignment requirements, and the order of work; no other context is assumed. Keep the implementation as small as possible and do not add components that are not listed here.

**Deadline: Thursday, 3 December 2026, 23:59 (Zurich).** Work in priority order: every **P1** item is needed for the submission; **P2** strengthens it; **P3** only if time remains.

---

## 0. Before you start

1. Save this file as `docs/PLAN.md` and create a short `CLAUDE.md` that points to it and repeats Section 11 (Conventions).
2. Ask the user to put the course notebook `HCI2026_Milestone3.ipynb` (from Moodle) into `reference/`. **The assignment requires following that notebook's notation and approach.** Before writing any Gurobi code, read it and note:
   - how it names sets, parameters and decision variables (symbols, index letters, Greek letters)
   - how it builds models in `gurobipy` (`addVars`, `addConstr`, naming, `setObjective`, output handling)
   - the section structure of its worked examples (menu layout; AI tools under a budget)
   - any user-behaviour constants it defines (e.g. reading time, pointing time, Fitts parameters). If it defines reading or click times, use them for `t_r` and `t_c` and cite the notebook.
   Mirror its notation and structure in `ui_optimization.ipynb`. If the notebook is not available, continue with the notation in Section 4 and flag this in the final summary.
3. Keep the repository **private**: it contains course material.

---

## 1. What we are building

### 1.1 The design decision

Our prototype arranges the prompts a student sends to an LLM in a **tree in the sidebar**. A broad question ("What is backpropagation?") sits at the top; more specific follow-ups sit underneath. Each tree node holds exactly one prompt, shown by a short title.

The sidebar has a fixed shape, the **slot template**: `R` root slots, `b` child slots under every slot, depth `D`. With `R = 4, b = 3, D = 3` there are 52 slots, all empty at the start.

```
(virtual root)
├── S1      p02 "Backpropagation"
│   ├── S1.1    p01 "Chain rule in backprop"
│   └── S1.2    p03 "Vanishing gradients"
├── S2      p05 "Adam vs SGD"
├── S3      (free)
└── S4      (free)
```

Each time a new prompt arrives, an integer program decides the **full assignment of prompts to slots**. The new prompt must get a slot; old prompts may move, at a cost. The IP trades off:
- **semantic fit** of every parent and child prompt (pairwise comparison),
- **navigation time** to reach prompts the user returns to,
- **stability** (moving prompts breaks the user's spatial memory).

### 1.2 Pipeline per new prompt

```
new prompt + current tree -> judge (pairwise fit scores + title) -> IP (Gurobi) -> new assignment + action
```

The judge only scores; the IP decides. The optimization runs **offline in the notebook**, independent of the prototype, as the assignment requires. The prototype later loads the exported result (Section 9).

### 1.3 The experiment

One hand-made **ideal tree** of about 25 prompts for a scripted study session, plus the **arrival order**. The simulation feeds prompts one by one into each method, starting from empty slots, and compares the resulting trees.

---

## 2. Assignment requirements and where each is met

| Requirement (Milestone 3 instructions) | Where it is met |
|---|---|
| Formulate a design decision as an IP: variables, parameters, constraints, verbal description of the design space, with justification | Section 4; notebook sections 2 to 3; `report/outline.md` Section 2 |
| Follow the notation of `HCI2026_Milestone3.ipynb` | Section 0; `ui_optimization.ipynb` |
| Objective based on the prototype's purpose; justify weights; justify assumptions about user behaviour; cite any model or LLM used | Sections 4.4, 6; `report/assumptions.md`; `report/references.md` |
| Avoid trivial problems; if a simple rule finds the optimum, add a trade-off | Moves with cost make it a quadratic assignment problem; the `greedy` method is the simple rule and must be beaten (Section 8, Phase 3) |
| Solve in a Jupyter notebook with Gurobi; pip license max 2,000 variables and 2,000 constraints | `ui_optimization.ipynb`; size assert every step (holds up to 32 prompts with 52 slots) |
| Apply the optimal design to the prototype (as layout, behaviour or configuration) | Export in Section 9 |
| Discuss why the design is optimal in a computational sense | Objective breakdown per method, MIP gap 0, IP vs greedy gap (Phase 3) |
| At least 2 alternative **human-made** best-effort designs, one may be a simple baseline; discuss better or worse | `chronological` (simple baseline) and `human` (group member places prompts by hand), Section 7 |
| One what-if analysis: change a parameter, re-solve, show how the design changes | `mu` x `beta` sweep and one single-step flip (Phase 5) |
| Critically examine the formulation: missing terms, wrong assumptions, what real user data would change | Judge validation, noise sensitivity, limitations list (Phases 5 to 6); `report/outline.md` Section 4 |
| Submission: `UI Optimization` PDF (max 3.5 pages text), `ui_optimization.ipynb`, `requirements.txt`, all in `Deliverables/UIOptimization` | `deliverables/UIOptimization/` built by `scripts/build_submission.py`; the group writes the PDF |
| Title follows "Designing X for Y" | "Designing Prompt Trees for Coherent and Fast Navigation" |
| Blog links to (a) the optimization task, (b) resulting designs, (c) analysis | Figures and tables listed in `report/outline.md` |

---

## 3. Repository layout

```
prompt-tree-ip/
├── README.md                       # what this is, how to run, how to build the submission
├── CLAUDE.md
├── docs/PLAN.md                    # this file
├── reference/                      # HCI2026_Milestone3.ipynb (added by user)
├── config.yaml
├── requirements.txt                # dev environment (pinned)
├── .env.example                    # LLM API key name, never the key
├── data/
│   ├── ideal_tree.yaml             # input session (Section 5)
│   ├── human_incremental.csv       # human-made design (Section 7.2)
│   ├── scores/                     # judge outputs per source: oracle.json, llm_<model>.json
│   └── cache/                      # raw LLM responses (git-ignored)
├── src/prompttree/
│   ├── template.py                 # slot template, T(s)
│   ├── model.py                    # Assignment, validate(), load ideal tree, JSON
│   ├── judge.py                    # OracleJudge, LLMJudge, schema, score store
│   ├── ip.py                       # build, solve, decode; greedy mode
│   ├── baselines.py                # chronological, human replay
│   ├── simulate.py                 # run a method over the arrival order
│   ├── metrics.py
│   ├── viz.py                      # tree rendering and overlays (Section 10)
│   └── export.py                   # prototype export (Section 9)
├── tests/
│   ├── test_template.py
│   └── test_ip.py
├── notebooks/
│   ├── 01_data.ipynb
│   ├── 02_pipeline.ipynb
│   └── 03_simulation.ipynb
├── scripts/
│   ├── run_llm_judge.py            # fills data/scores/llm_<model>.json
│   └── build_submission.py         # builds deliverables/ (Phase 7)
├── outputs/
│   ├── runs/<score_source>/<method>/step_XX.json
│   ├── figures/
│   └── tables/
├── prototype_export/               # JSON for the Milestone 4 prototype
├── report/
│   ├── outline.md                  # report skeleton with page budget and figure slots
│   ├── assumptions.md              # every assumption, value, justification, source
│   └── references.md
└── deliverables/UIOptimization/
    ├── ui_optimization.ipynb       # self-contained, executed, outputs included
    └── requirements.txt            # only what the notebook needs
```

---

## 4. The formulation (implement exactly this)

**Formulation v2, adopted 2 Dec 2026** (full derivation, explanations and sources:
`report/formulation_v2_draft.md`). Changed against v1: the per-level navigation
time (4.1), the move weight `w` and the distance-weighted move term (4.2, 4.4), and
`beta`. Decision variables and constraints are unchanged.

Ask the user before changing anything in this section. Constraint IDs must appear as code comments and as Gurobi constraint names, e.g. `C5[S1.2,p03]`.

### 4.1 Slot template

`build_template(R, b, D)` returns slots with `id` (e.g. `S1.2`), `parent` (None for root slots), `k` (1-based position among siblings), `prev` (previous sibling or None), `depth`, `path` (slots from depth 1 down to the slot) and

```
L(k) = t_c + t_r * k + fitts_b * log2(2k + 1)      t_c = tau_C + fitts_a
T(s) = sum over s' in path(s) of L(k(s'))
```

At every level the user reads the labels down to position k, decides once (one
Model Human Processor cycle) and points at row k (Fitts' law with D/W = k). Values
(config): `t_r = 0.25`, `tau_C = 0.07`, `fitts_a = 0`, `fitts_b = 0.22`, giving
T(S1) = 0.67, T(S2) = 1.08, T(S1.1) = 1.34, T(S1.1.1) = 2.01. With `fitts_b = 0`,
`t_c = 1.0`, `t_r = 0.5` this is v1 (check values T(S1) = 1.5, T(S1.1) = 3.0,
T(S1.1.1) = 4.5, used in the tests).

Move distance `d(s, s0)`: 0 for the same slot, `abs(k(s) - k(s0)) / n` inside the
same list (n = R for roots, b otherwise), 1 under another parent.

Implement navigation time behind one function, `nav_time(p, s, state)`, that returns `T(s)` for now. The group plans a better navigation model later; it should only need to replace this function, not the IP code.

### 4.2 Sets and parameters

| Symbol | Meaning | Source |
|---|---|---|
| `P`, `n`, `P_old` | Prompts so far; the new prompt; `P \ {n}` | Session |
| `S` | Slots | Template |
| `a[p, q]` in [0, 1] | Fit of prompt q as a child of prompt p; `a[p, p] = 0` | Judge, rescaled `(fit - 1) / 4` |
| `r[q]` in [0, 1] | Fit of q as the root of a tree | Judge |
| `f[p]` | Revisit weight: `1 + number of revisits of p so far` | Scripted revisits |
| `w[p]` | Move weight: `w[p] = f[p]` (exposure) | Lecture W9-1 (LTM vs. STM decay) |
| `d(s, s0)` | Move distance in [0, 1] (4.1) | Lecture W8-2 (keyboard familiarity) |
| `s0[p]` | Slot of old prompt p after the previous step | Current tree |
| `alpha, beta, mu, F` | Weights: fit, navigation time per second, moved prompt, any restructure | Section 6 |
| `tau` | Minimum child-parent fit | Section 6 |
| `t_c, t_r, fitts_b` | Constant time per level (tau_C + Fitts' a), reading time per label, Fitts' slope | Lecture W8-1, W9 (formulation_v2_draft.md) |

### 4.3 Decision variables

| Variable | Domain | Meaning |
|---|---|---|
| `x[p, s]` | binary | prompt p sits in slot s (the assignment) |
| `g[s]` | continuous [0, 1] | fit of the edge from parent(s) into s; linearizes the pairwise fit |
| `z` | binary | any old prompt moved |

### 4.4 Objective (maximize)

```
  alpha * sum_s g[s]                                  # parent-child fit
- beta  * sum_p f[p] * sum_s T(s) * x[p, s]           # expected navigation time
- mu    * sum_{p in P_old} w[p] * sum_s d(s, s0[p]) * x[p, s]   # familiarity: weighted move distance
- F     * z                                           # any restructure
```

`mu` controls how much moves, `F` how often a restructure happens at all. `w[p]` makes it more expensive to move a prompt the user has opened often; `d` makes a reorder inside one list cheaper than a move to another parent.

### 4.5 Constraints

Valid tree:
- **C1** `sum_s x[p, s] = 1` for all p (every prompt in exactly one slot)
- **C2** `sum_p x[p, s] <= 1` for all s (at most one prompt per slot)
- **C3** `sum_p x[p, s] <= sum_p x[p, parent(s)]` for all non-root s (no slot under an empty slot)
- **C4** `sum_p x[p, s] <= sum_p x[p, prev(s)]` for all s with k(s) > 1 (siblings fill without gaps)

Semantic fit (pairwise, linearized; correct because `g` is only bounded above and maximized with `alpha > 0`):
- **C5** `g[s] <= sum_p a[p, q] * x[p, parent(s)] + 1 - x[q, s]` for all non-root s, all q
- **C6** `g[s] <= r[q] + 1 - x[q, s]` for all root s, all q
- **C7** `g[s] <= sum_q x[q, s]` for all s
- **C8** `g[s] >= tau * sum_q x[q, s]` for all non-root s (minimum fit)

Stability:
- **C9** `1 - x[p, s0[p]] <= z` for all p in P_old

**Greedy mode** (`allow_moves=False`): add `x[p, s0[p]] = 1` for all p in P_old. This is the "simple rule": each step only picks the best free slot.

Solver: time limit from config; log runtime and MIP gap. On infeasibility, call `computeIIS()`, print the constraint names and return action `full`.

### 4.6 Decoding

| Condition | Action |
|---|---|
| infeasible | `full` (no valid slot left) |
| `z = 1` | `restructure` (list moved prompts, old slot -> new slot) |
| n in a root slot | `new_tree` |
| n in a child slot | `branch` (under the prompt in the parent slot) |

Return the assignment, the action, the moves, model size, runtime, gap, and the objective split into fit, navigation, move cost and F.

### 4.7 Size

With 52 slots: `52 * |P| + 53` variables and about `53 * |P| + 286` constraints. 25 prompts: about 1,350 variables and 1,600 constraints. When `size_limited: true`, assert both are at most 2,000 before solving.

---

## 5. Input data: the ideal tree (P1)

`data/ideal_tree.yaml`. The agent drafts it; the group reviews the prompts before results are reported.

Optional second input: `data/ideal_tree_long.yaml` (36 prompts, template 3/3/3, so it stays within the pip license). The broad question of each topic arrives late while the three root slots are full, so the IP has to rearrange several prompts at once. The submission notebook selects it with `SESSION = "long"` in its first code cell; all reported numbers use the short session. Its oracle scores are derived by `build_submission.py`.

```yaml
session: nn_exercise_sheet
template: {R: 4, b: 3, D: 3}
trees:
  - id: p02
    text: "What is backpropagation?"
    title: "Backpropagation"
    children:
      - id: p01
        text: "How does the chain rule apply in backprop?"
        title: "Chain rule in backprop"
      - id: p03
        text: "Why do my gradients vanish in deep sigmoid networks?"
        title: "Vanishing gradients"
arrival_order:            # each entry with a comment: intended outcome
  - p01                   # new tree (specific question first)
  - p02                   # restructure expected: p01 belongs under p02
  - p03                   # branch under p02
revisits:
  - {step: 9,  prompt: p03}
```

Rules:
- Fits the template: at most `R` trees, at most `b` children per prompt, depth at most `D`.
- About 25 prompts, 3 to 4 trees, at least one prompt at depth 3.
- The arrival order must produce every outcome at least once: new tree, branch, restructure (a follow-up arriving before its parent question, at least twice), and slot pressure (a parent reaching `b` children).
- 4 to 6 scripted revisits, concentrated on one deep prompt, so navigation time has a reason to pull it up.

---

## 6. Parameters and assumptions (P1)

Start values. Each goes into `config.yaml` and `report/assumptions.md` with a justification and source.

| Param | Start | Justification to write up |
|---|---|---|
| `R, b, D` | 4, 3, 3 | Fits a sidebar; depth 3 keeps paths short. Literature favours shallower, broader trees (see `references.md`); compare a flatter template in the P3 what-if |
| `t_r` | 0.25 s | Reading time per label: 2.9 words at 680 words/min (lecture W9-1) |
| `tau_C` | 0.07 s | One cognitive-processor cycle per level (Model Human Processor, lecture W9) |
| `fitts_a, fitts_b` | 0 s, 0.22 s/bit | Pointing at row k (Fitts' law), 1 / 4.5 bits/s for the mouse (MacKenzie et al. 1991, lecture W9-2) |
| `alpha` | 1.0 | Fit is the reference unit |
| `beta` | 0.25 | Converts seconds of expected navigation time into fit units; one level at k = 2 is about one judge step |
| `mu` | 0.3 | Per unit of weighted move distance w·d; spatial instability costs (adaptive interface literature) |
| `F` | 0.2 | One-time cost of any visible restructure |
| `tau` | 0.25 | A child must at least loosely relate to its parent (judge score 2) |
| `noise` | 0.0 | Oracle judge noise; sensitivity run at 0.2 |
| `seed` | 42 | |
| Gurobi | time limit 10 s, `size_limited: true` | |

`report/references.md` starts with these sources (from the group's literature search); add the course notebook and the judge model:

- Larson and Czerwinski (CHI 1998), *Web Page Design: Implications of Memory, Structure and Scent for Information Retrieval*: depth hurts; a medium depth and breadth beat the broadest structure. https://www.microsoft.com/en-us/research/publication/web-page-design-implications-memory-structure-scent-information-retrieval/
- Zaphiris, Shneiderman, Norman (2002), expandable indexes vs. sequential menus: reducing depth improves speed. https://www.cs.umd.edu/users/ben/papers/Zaphiris2002Expandable.pdf
- Nielsen Norman Group, *Flat vs. Deep Website Hierarchies*. https://www.nngroup.com/articles/flat-vs-deep-hierarchy/
- Sears and Shneiderman (1994), *Split menus*: frequency-based placement; logarithmic model for familiar, linear for unfamiliar items. https://drum.lib.umd.edu/handle/1903/386
- Cockburn, Gutwin, Greenberg (CHI 2007), *A predictive model of menu performance*. https://researchr.org/publication/CockburnGG07
- Findlater and Gajos (2009), *Design Space and Evaluation Challenges of Adaptive Graphical User Interfaces*, AI Magazine: spatial instability of adaptive reorganization. https://kgajos.seas.harvard.edu/papers/AIMag09-AUIs.pdf
- Gajos et al. (CHI 2008), *Predictability and Accuracy in Adaptive User Interfaces*. https://kgajos.seas.harvard.edu/papers/kgajos-chi08-predictability.pdf
- Dayama, Shiripour, Oulasvirta, Ivanko, Karrenbauer, *Foraging-based Optimization of Menu Systems*: integer programming for hierarchical menus. https://arxiv.org/abs/2005.01292

Do not add claims from these sources to the notebook or report beyond what the group has checked.

---

## 7. Methods compared

### 7.1 Algorithmic

| Name | Description | Role |
|---|---|---|
| `chronological` | No judge. Fill slots in breadth-first order (S1, S2, S3, S4, S1.1, ...) in arrival order | Simple baseline (counts as one required alternative) |
| `greedy` | Judge + IP in greedy mode | The "simple rule"; proves non-triviality |
| `ip` | Judge + full IP | Our method |

### 7.2 Human-made best-effort design (P1, needs the group)

The assignment requires human-made alternatives. A group member who has **not** seen the IP results places each prompt by hand as it arrives, aiming for a tree that is easy to navigate. They may move earlier prompts.

The agent creates `data/human_incremental.csv` as a template with one row per step and the instructions in a header comment:

```csv
step,prompt_id,slot,moves
1,p01,S1,
2,p02,S1,"p01:S1.1"
3,p03,S1.2,
```

`baselines.human_replay()` replays the file: apply `moves`, place the prompt, `validate()`. On an invalid row, stop with a clear message naming the row. Until the file is filled, skip `human` in runs and say so in the outputs.

### 7.3 Reference

The `ideal` tree is the evaluation target, not a method.

---

## 8. Phases

Each phase ends with a check that must pass before the next.

### Phase 0: Setup (P1)
- Repo skeleton (Section 3), pinned `requirements.txt`: `gurobipy`, `numpy`, `pandas`, `matplotlib`, `pyyaml`, `pydantic`, `pytest`, `nbformat`, `nbconvert`, `ipykernel`, `python-dotenv`; plus `ipywidgets` (P3) and the LLM client library (P2).
- `pip install -e .` for `src/prompttree`.
- `.gitignore`: `.env`, `data/cache/`, `__pycache__`, `.ipynb_checkpoints`.
- **Check:** `gurobipy.Model()` runs; `pytest` collects.

### Phase 1: Template, data model, ideal tree (P1), `01_data.ipynb`
- `template.py` with the T(s) check values as tests.
- `Assignment` (prompt -> slot, titles); `validate()` checks C1 to C4 and depth.
- Draft `ideal_tree.yaml` (Section 5); loader maps it onto the template (children in order); validate.
- `viz.draw_tree` (Section 10.1).
- Notebook: the template with T(s); the ideal tree; arrival order with intended outcomes.
- **Check:** ideal tree validates; an assignment with a prompt under an empty slot, or a sibling gap, fails with a clear message.

### Phase 2: Oracle judge and IP for one step (P1), `02_pipeline.ipynb`
- `OracleJudge` (scores derived from the ideal tree; these are the group's own fit judgments):
  - `a[p, q]`: 5 if p is q's ideal parent; 4 if p is an ideal ancestor of q; 3 if same ideal tree otherwise; 1 otherwise (including q being an ancestor of p).
  - `r[q]`: 5 if q is an ideal root; 2 otherwise.
  - Titles from the ideal tree. Optional `noise`: with that probability, shift each score by +1 or -1, clipped to 1..5, seeded.
- Score store: scores for a pair are written once and never re-scored.
- `ip.py` (Section 4) with greedy mode.
- Tests in `tests/test_ip.py`, using the worked example (`alpha = 1, beta = 0.1, mu = 0.3, F = 0.2`, all `f = w = 1`, `t_c = 1.0, t_r = 0.5`, template 4/3/3; `r = {p1: 0.25, p2: 1.0, p3: 0.25}`; `a[p2,p1] = 1.0, a[p1,p2] = 0.25, a[p2,p3] = 0.75, a[p1,p3] = 0.5`, all other pairs 0; `tau = 0`):
  - step 1: p1 goes to S1.
  - step 2 (p1 in S1): IP puts p2 in S1 and moves p1 to S1.1; objective 1.05. With `mu = 0.6`: p2 in S2, no move, objective 0.90. Greedy mode: p2 in S2.
  - step 3 (p2 in S1, p1 in S1.1): `beta = 0.1` puts p3 in S1.2 (objective 1.95); `beta = 0.5` puts p3 in S2.
  - greedy consistency: on 20 random small instances, greedy mode equals a brute-force loop over valid free slots.
  - min fit: with `tau` above every child fit of the new prompt, it goes to a root slot.
  - full template in greedy mode returns `full`, no exception.
- `viz.step_view` with overlays (Section 10.2 to 10.3).
- Notebook: walk through step 2 of the ideal session: `step_view`, scores, model size, runtime, gap, decoded action.
- **Check:** all tests pass; a step with 25 prompts solves in under 5 s within the size limit.

### Phase 3: Simulation (P1), `03_simulation.ipynb`
- `simulate.run(method, score_source)` from empty slots over the arrival order; save each step to `outputs/runs/...`; `validate()` after every step.
- Run `chronological`, `greedy`, `ip` (and `human` if filled) with the oracle scores.
- Metrics per step and final, saved to `outputs/tables/`:
  - IP objective and its four parts, computed for **every** method with the same weights and scores, so methods are comparable
  - parent accuracy against the ideal tree; same-tree pairwise F1
  - expected navigation time `sum_p f[p] * T(slot(p))`
  - moved prompts (count and weighted), restructure steps
  - action per step next to the intended outcome
  - steps where `ip` differs from `greedy` (must be above 0) and the per-step objective gap
  - model size, runtime, MIP gap
- Figures: comparison table; objective and navigation time over steps; cumulative moves; `compare_view` (ideal, ip, greedy, chronological, human) at the final step; `step_view` of the 2 steps where `ip` and `greedy` differ most.
- **Check:** all methods finish with valid assignments at every step; `ip` differs from `greedy` in at least one step. If not, report this to the user with the numbers instead of tuning parameters silently.

### Phase 4: Human-made design (P1, as soon as the CSV is filled)
- Replay `human_incremental.csv`, add `human` to the Phase 3 table and figures.

### Phase 5: What-if and sensitivity (P1 for 5a and 5b, P2 for 5c, P3 for 5d)
- **5a** Grid over `mu` and `beta`, 5 x 5 log-spaced (`mu` 0.05 to 2, `beta` 0.02 to 1), full session, oracle scores: final objective parts, parent accuracy, navigation time, total moves, number of restructures. Heatmaps and a scatter of accuracy vs. moves.
- **5b** Single-step flip: take the first restructure step of the `ip` run and re-solve only that step over the same grid; plot the chosen action (new tree, branch, restructure) as a categorical heatmap, plus one rendered tree per distinct action.
- **5c** Judge noise: rerun `greedy` and `ip` with oracle `noise = 0.2`, 5 seeds; report mean and spread of the final metrics.
- **5d** Template shape: rerun `ip` with a flatter template (e.g. `R = 6, b = 5, D = 2`, 36 slots) and compare navigation time and accuracy.

### Phase 6: LLM judge (P2)
- Ask the user which provider and model to use, and for the API key in `.env`.
- `LLMJudge`: input is the new prompt and all existing prompts (id, title, text), shuffled with a fixed seed. Output, validated with Pydantic:
  ```json
  {"prompt_id": "p02", "title": "Backpropagation", "root_fit": 5,
   "as_child_of":  [{"prompt_id": "p01", "fit": 2}],
   "as_parent_of": [{"prompt_id": "p01", "fit": 5}]}
  ```
  Scale 1 to 5. `root_fit`: 5 = broad question that opens a topic, 1 = only makes sense as a follow-up. `as_child_of`: 5 = direct follow-up or more specific question about p's subject, 3 = same broader topic but a sibling rather than a child, 1 = unrelated or broader than p. Temperature 0, schema enforced, one retry on parse failure, every call cached by hash of (model, template version, input).
- `scripts/run_llm_judge.py` runs once over the arrival order and writes `data/scores/llm_<model>.json`; print the number of calls first.
- Validation for the critical examination: agreement between LLM and oracle scores (Spearman correlation; share of new prompts where the LLM's best parent equals the ideal parent; confusion of root vs. child).
- Rerun Phase 3 with the LLM scores. Headline results in the report use the LLM scores if this phase is complete, otherwise the oracle scores; always state which.
- Record the exact model name and version in `report/assumptions.md` for the citation.

### Phase 7: Submission build and prototype export (P1)
- `deliverables/UIOptimization/ui_optimization.ipynb` is edited directly; `scripts/build_submission.py` writes the helper files and `session_data.json` next to it and re-executes it without changing its cells. The notebook is:
  - **Self-contained**: the code it needs is inlined from `src/prompttree` (template, ip, metrics, the needed parts of viz), and the scores and session data are inlined as a JSON cell. Only three files are submitted, so the notebook must not import the repo package or read repo files.
  - Executed with `nbconvert` so all outputs and figures are stored in the file.
  - Sections, mirroring the course notebook's style and notation:
    1. Problem and design space (markdown, includes the one-to-two-sentence description without math required by the report instructions, see `report/outline.md`)
    2. Parameters and assumptions (table from `assumptions.md`)
    3. Decision variables, constraints C1 to C9, objective, with gurobipy code and the size check
    4. One restructure step: model output, decoded action, `step_view`
    5. Full session: `ip` vs. alternatives, comparison table and plots
    6. What-if (5a and 5b)
    7. Final design: the final `ip` tree as figure and as slot table
- `deliverables/UIOptimization/requirements.txt`: only `gurobipy`, `numpy`, `pandas`, `matplotlib` (pinned).
- `export.py` writes `prototype_export/<method>/session.json` for `ip` and for the comparison method chosen for the A/B test:
  ```json
  {"method": "ip", "score_source": "llm_<model>", "template": {"R": 4, "b": 3, "D": 3},
   "steps": [{"step": 2, "new_prompt": "p02", "action": "restructure",
              "moves": [{"prompt": "p01", "from": "S1", "to": "S1.1"}],
              "tree": [{"slot": "S1", "parent_slot": null, "prompt_id": "p02", "title": "Backpropagation"}]}]}
  ```
- **Check:** in a fresh virtual environment with only `deliverables/UIOptimization/requirements.txt`, the notebook runs top to bottom without errors, without API keys and within the pip license limits.

### Phase 8: Report assets (P1)
- `report/outline.md`: the PDF structure required by the assignment, with page budgets and, for each section, the figures and tables from `outputs/` to use. Bullet points and numbers only; the group writes the prose.

  | Section | Budget | Content and assets |
  |---|---|---|
  | Title | | Designing Prompt Trees for Coherent and Fast Navigation |
  | 1 Overview | 0.5 p | Why prompt trees, what is optimized, design variables, objective, headline result (one number each for objective gain over greedy and human) |
  | 2 Variables and constraints | 1 p | One-to-two-sentence description without math: "We assign each prompt to one slot of a fixed sidebar tree, like the notebook's menu example, but the value of a slot depends on which prompt sits in its parent slot, so placements interact." Then sets, parameters, variables, C1 to C9 in the course notation; template figure |
  | 3 Objective | 1 p | Four terms; assumptions table; references; judge model citation |
  | 4 Analysis | 1 p | Final `ip` tree figure; comparison table vs. human, chronological, greedy; IP vs. greedy step figure; what-if heatmap and flip figure; critical examination: judge validation, noise sensitivity, limitations below |
- Limitations to list in the outline (from the formulation): siblings shifting after a removal count as moved; a moved parent moves its subtree and every prompt counts; only parent-child fit is scored, not sibling coherence; linear-scan navigation model with assumed times (does not distinguish prompts the user knows well from unfamiliar ones); fixed template becomes infeasible when full; scores of old pairs are never revised.
- `report/blog_assets.md`: the three links the blog needs (optimization task, resulting designs, analysis) pointing to files in `deliverables/` and `outputs/figures/`.

---

## 9. Prototype export summary

The optimization decides a visible layout, so the prototype shows the exported tree for each step of the scripted session. `prototype_export/` holds one `session.json` per method (Phase 7). The A/B test in Milestone 4 must include the `ip` variant.

---

## 10. Visualization (matplotlib only, so it runs for graders)

### 10.1 Base renderer (P1)
`draw_tree(assignment, template, ax, show_empty="valid", show_T=False)`: top-down layout; root slots side by side; occupied slots as boxes with slot id, prompt id and title; `show_empty="valid"` draws only free slots the next prompt could legally take (dashed); `"all"` or `"none"` otherwise; `show_T` prints T(s). Readable at 25 prompts in a 12 x 6 inch figure.

### 10.2 Overlays (P1), same colours everywhere
| Element | Encoding |
|---|---|
| New prompt | Orange |
| Fit of the new prompt as child of each existing prompt | Box fill shaded by score, number in the corner |
| Root fit of the new prompt | Number next to each valid root slot |
| Candidate slot | Dashed orange box with its score if the prompt went there and nothing moved |
| Chosen slot | Solid orange |
| Moved prompt | Green outline, arrow from old to new slot |
| Parent differs from the ideal tree (compare view) | Red title |

Every figure with overlays gets a legend.

### 10.3 Composite views
- `step_view` (P1): three panels (before; judge scores and candidate slots; IP result with action and moves) and one line with the objective parts.
- `compare_view` (P1): side-by-side trees for the same step.
- `save_storyboard` (P3): one PNG per step to `outputs/figures/<run>/step_XX.png`.
- `step_browser` (P3): `ipywidgets` slider over a run.

---

## 11. Conventions
- Notebooks stay thin; logic lives in `src/prompttree/` with type hints and docstrings.
- Every notebook starts with its question and ends with a "Findings" cell of 3 to 5 bullets that only describe what the outputs show. Never write results that were not produced by code.
- Never call an LLM outside the cached wrapper.
- Seed everything from `config.yaml`.
- Commit after every phase with a descriptive message. Never commit `.env` or `data/cache/`.
- Ask the user before: changing Section 4, choosing the LLM provider, spending on API calls, or changing what goes into `deliverables/`.
- At the end of each work session, print a short status: phases done, open P1 items, anything the group must provide.

## 12. What the group must provide
1. `reference/HCI2026_Milestone3.ipynb`.
2. Review of the drafted `ideal_tree.yaml` (prompts realistic, arrival order sensible).
3. `human_incremental.csv`, filled by a group member who has not seen the IP results.
4. LLM provider, model and API key (only for Phase 6).
5. Which method the IP is compared with in the Milestone 4 A/B test.
6. The `UI Optimization` PDF, written from `report/outline.md`.
