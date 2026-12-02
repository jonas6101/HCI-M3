"""Build deliverables/UIOptimization/ (PLAN Phase 7).

The notebook shows the integer program (src/prompttree/ip.py) in full. Everything
else it needs is copied next to it: the helper code (template, data model,
metrics, baselines, simulation, plotting) into prompttree/ and the session,
scores and parameters into session_data.json. The folder runs with only
deliverables/UIOptimization/requirements.txt (gurobipy, numpy, pandas,
matplotlib). The notebook is executed with nbconvert so outputs and figures are stored.

Usage:  .venv/bin/python scripts/build_submission.py [--no-execute]
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from importlib.metadata import version
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prompttree.baselines import load_human_csv  # noqa: E402
from prompttree.judge import load_scores  # noqa: E402
from prompttree.model import load_config, load_session, params_from_config  # noqa: E402

OUT = ROOT / "deliverables" / "UIOptimization"
SRC = ROOT / "src" / "prompttree"
# helper modules copied to deliverables/UIOptimization/prompttree/; ip.py is shown in the notebook
HELPERS = ["__init__", "template", "model", "result", "metrics", "baselines", "simulate", "viz"]
DATA_FILE = "session_data.json"


def copy_helpers() -> None:
    """Copy the helper modules unchanged into OUT/prompttree/ (replacing an older copy)."""
    dest = OUT / "prompttree"
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    for name in HELPERS:
        shutil.copy2(SRC / f"{name}.py", dest / f"{name}.py")
    if any(re.search(r"^(from|import) prompttree\.ip\b", (dest / f"{n}.py").read_text(), re.M) for n in HELPERS):
        raise ValueError("a helper module imports prompttree.ip at top level, which is not shipped")


def ip_code() -> str:
    """Source of src/prompttree/ip.py, shown in full in the notebook."""
    return "# ---- src/prompttree/ip.py ----\n" + (SRC / "ip.py").read_text().strip() + "\n"


def score_source(cfg: dict) -> str:
    """LLM scores if Phase 6 produced them, otherwise the oracle scores."""
    llm = sorted((ROOT / cfg["paths"]["scores"]).glob("llm_*.json"))
    return str(llm[0] if llm else ROOT / cfg["paths"]["scores"] / "oracle.json")


def build() -> tuple[nbf.NotebookNode, dict]:
    cfg = load_config(str(ROOT / "config.yaml"))
    session = load_session(str(ROOT / cfg["paths"]["session"]))
    scores = load_scores(score_source(cfg))
    human = load_human_csv(str(ROOT / cfg["paths"]["human"]))
    params = params_from_config(cfg)
    data = {"session": session.to_dict(), "scores": scores.to_dict(), "params": params.__dict__,
            "human_rows": human, "whatif": cfg["whatif"]}
    assumptions = (ROOT / "report" / "assumptions.md").read_text().split("\n", 1)[1]

    cells: list[tuple[str, str]] = []
    md = lambda s: cells.append(("md", s))  # noqa: E731
    code = lambda s: cells.append(("code", s))  # noqa: E731

    md(f"""# Designing Prompt Trees for Coherent and Fast Navigation
**HCI 2026 · Milestone 3 · UI Optimization**

Our prototype arranges the prompts a student sends to an LLM as a tree in the sidebar: broad
questions on top, more specific follow-ups underneath. Every time a new prompt arrives, an integer
program (Gurobi) decides where *all* prompts sit in a fixed sidebar template. The session data and
judge scores are in `{DATA_FILE}`. Section 3 shows the integer program in full; the helper code
(slot template, data model, metrics, baselines, simulation, plotting) is imported from the folder
`prompttree/` next to this notebook. Score source in this notebook: **{scores.source}**.""")
    code("""import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import gurobipy as gp

# helper code in prompttree/ next to this notebook (run the notebook from its own folder)
import prompttree
assert Path(prompttree.__file__).resolve().parent == Path("prompttree").resolve(), "run from the notebook's folder"
from prompttree.model import Assignment, Params, Scores, Session
from prompttree.metrics import expected_nav_time, final_summary, step_rows, wrong_parent
from prompttree.simulate import flip_grid, logspace, run, run_grid, state_at
from prompttree.viz import action_heatmap, animate_run, animation_html, compare_view, draw_tree, heatmap, plot_over_steps, step_view

pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
print("gurobipy", gp.gurobi.version(), "| numpy", np.__version__, "| pandas", pd.__version__,
      "| matplotlib", matplotlib.__version__)""")
    md(f"### Data: session (ideal tree, arrival order, revisits), judge scores, parameters (`{DATA_FILE}`)")
    code(f'DATA = json.loads(Path("{DATA_FILE}").read_text())\n' + """session = Session.from_dict(DATA["session"])
scores = Scores.from_dict(DATA["scores"])
params = Params(**DATA["params"])
T = params.template()
human_rows = DATA["human_rows"]
ideal = session.ideal_assignment(T)
print(params)
print(f"{len(session.prompts)} prompts, {len(session.ideal_roots)} ideal trees, {len(T.slots)} slots; "
      f"score source: {scores.source}; human design: {'yes' if human_rows else 'not filled yet'}")""")

    md("""## 1. Problem and design space

**In one sentence (no math):** We assign each prompt to one slot of a fixed sidebar tree, like the
notebook's menu example, but the value of a slot depends on which prompt sits in its parent slot, so
placements interact.

**Design space.** The sidebar has a fixed *slot template*: R = 4 root slots, b = 3 child slots under
every slot, depth D = 3 (52 slots, all empty at the start). Each slot holds at most one prompt, shown
by a short title. A design is a full assignment of the prompts so far to slots that forms a valid tree
(no slot under an empty slot, siblings without gaps). When a new prompt arrives it must get a slot;
earlier prompts may move, at a cost. The IP trades off **semantic fit** of every parent-child pair
(scored by a judge), **navigation time** to the prompts the user returns to, and **stability**
(moving prompts breaks spatial memory). The pairwise fit makes this a quadratic assignment problem:
a simple rule (put the new prompt in the best free slot, `greedy`) is not optimal, because the best
tree sometimes requires moving an earlier prompt under the new one.""")
    code("""ax = draw_tree(Assignment({}), T, show_empty="all", show_T=True, legend=False,
               title="Slot template R=4, b=3, D=3 with navigation time T(s) in seconds")
plt.show()
ax = draw_tree(ideal, T, show_empty="none", title="Ideal tree of the scripted session (evaluation target, not a method)")
plt.show()""")
    code("""rev = {}
for t, p in session.revisits:
    rev.setdefault(t, []).append(p)
pd.DataFrame([{"step": t, "prompt": p, "title": session.title[p], "ideal parent": session.ideal_parent[p] or "(root)",
               "intended outcome": session.expect.get(p, ""), "revisit before step": ", ".join(rev.get(t, []))}
              for t, p in enumerate(session.arrival, 1)]).set_index("step")""")

    md("## 2. Parameters and assumptions\n" + assumptions)

    md(r"""## 3. Decision variables, constraints and objective

**Sets.** $P$: prompts so far; $n \in P$: the new prompt; $P_{old} = P \setminus \{n\}$; $S$: slots;
$S_R \subset S$: root slots. For a slot $s$: $\mathrm{parent}(s)$, previous sibling $\mathrm{prev}(s)$,
position $k(s)$.

**Parameters.** $a_{pq} \in [0,1]$: fit of prompt $q$ as a child of prompt $p$ ($a_{pp}=0$);
$r_q \in [0,1]$: fit of $q$ as the root of a tree (judge, rescaled $(\text{score}-1)/4$);
$f_p = 1 + (\text{revisits of } p)$ (as access probabilities $\pi_p = f_p / \sum_q f_q$); $w_p = f_p$: move
weight (exposure); $s^0_p$: slot of old prompt $p$ after the previous step; weights $\alpha, \beta, \mu, F$;
minimum fit $\tau$.

**Navigation time** (Section 2). At every level the user reads the labels down to position $k$, decides
once (one Model Human Processor cycle $\tau_C$) and points at row $k$ with Fitts' law ($D/W = k$, as in
the course's menu example $t_k = a + b\log_2(2D_k/W_k + 1)$):
$$L(k) = \tau_C + a + t_r\,k + b\,\log_2(2k+1), \qquad T_s = \sum_{s' \in \mathrm{path}(s)} L(k(s')).$$

**Move distance** (the keyboard "familiarity" objective): $d(s, s^0) = 0$ for the same slot,
$|k(s) - k(s^0)|/n$ inside the same list of length $n$ ($R$ for roots, $b$ otherwise), and $1$ under
another parent.

**Decision variables.** $x_{ps} \in \{0,1\}$: prompt $p$ sits in slot $s$; $g_s \in [0,1]$: fit of the
edge from $\mathrm{parent}(s)$ into $s$ (linearizes the pairwise fit); $z \in \{0,1\}$: any old prompt moved.

**Objective (maximize).**
$$\alpha \sum_{s} g_s \;-\; \beta \sum_{p} f_p \sum_{s} T_s\, x_{ps} \;-\; \mu \sum_{p \in P_{old}} w_p \sum_{s} d(s, s^0_p)\, x_{ps} \;-\; F z$$

(1) parent–child fit, the course's QAP "similar items close together" restricted to parent–child pairs;
(2) expected navigation time, the course's $T = \sum_i p_i t_i$ scaled by the number of visits;
(3) familiarity, the keyboard objective $\sum_i p_i\, d_{k\mathcal{A}(i)}\, x_{ik}$: prompts the user knows
well stay close to where they were; (4) a one-time cost of any restructure. All terms are linear in $x$:
$T_s$ and $d$ are constants per slot.

**Constraints.** Valid tree:
- C1 $\sum_s x_{ps} = 1 \;\; \forall p$ (every prompt in exactly one slot)
- C2 $\sum_p x_{ps} \le 1 \;\; \forall s$ (at most one prompt per slot)
- C3 $\sum_p x_{ps} \le \sum_p x_{p,\mathrm{parent}(s)} \;\; \forall s \notin S_R$ (no slot under an empty slot)
- C4 $\sum_p x_{ps} \le \sum_p x_{p,\mathrm{prev}(s)} \;\; \forall s: k(s) > 1$ (siblings without gaps)

Semantic fit (correct because $g$ is only bounded above and maximized with $\alpha > 0$):
- C5 $g_s \le \sum_p a_{pq}\, x_{p,\mathrm{parent}(s)} + 1 - x_{qs} \;\; \forall s \notin S_R, \forall q$
- C6 $g_s \le r_q + 1 - x_{qs} \;\; \forall s \in S_R, \forall q$
- C7 $g_s \le \sum_q x_{qs} \;\; \forall s$
- C8 $g_s \ge \tau \sum_q x_{qs} \;\; \forall s \notin S_R$ (minimum fit)

Stability:
- C9 $1 - x_{p s^0_p} \le z \;\; \forall p \in P_{old}$

**Greedy mode** (the simple rule, `allow_moves=False`) adds $x_{p s^0_p} = 1 \; \forall p \in P_{old}$.

**Decoding.** Infeasible → `full`; a moved prompt ($z = 1$) → `restructure`; $n$ in a root slot →
`new_tree`; otherwise `branch` under the prompt in the parent slot.

The gurobipy implementation (constraint IDs appear as Gurobi names, e.g. `C5[S1.2,p03]`):""")
    code(ip_code())
    md("**Size check.** With 52 slots the model has 52·|P| + 53 variables and 54·|P| + 234 constraints, "
       "so the pip license (2,000 / 2,000) holds up to 32 prompts. The session has 25:")
    code("""ip_run = run("ip", session, scores, params, T, compare_greedy=True, solve=solve_step)
size = pd.DataFrame([{"step": r["step"], "variables": r["n_vars"], "constraints": r["n_constrs"],
                      "runtime [s]": round(r["runtime"], 4), "MIP gap": r["gap"], "status": r["status"]} for r in ip_run])
assert size.variables.max() <= 2000 and size.constraints.max() <= 2000
print(f"largest model: {size.variables.max()} variables, {size.constraints.max()} constraints; "
      f"max runtime {size['runtime [s]'].max():.3f} s; all optimal: {(size.status == 'optimal').all()}; "
      f"max MIP gap {size['MIP gap'].max():.1e}")
size.iloc[[0, 4, 9, 14, 19, 24]]""")

    md("""## 4. One restructure step

The first restructure of the session: the broad question *p05 Backpropagation* arrives after its
follow-up *p01 Chain rule in backprop*, which so far sits alone as a root. Gurobi log, decoded action
and the three-panel view (before; judge scores and the greedy candidates; IP result):""")
    code("""t_first = next(r["step"] for r in ip_run if r["action"] == "restructure")
st = state_at(ip_run, t_first, session, T, params, scores)
res = solve_step(st, scores, params, verbose=True)
print(f"\\nstep {t_first}: new prompt {st.new}; action {res.action}; moves {res.moves}; status {res.status}; gap {res.gap}")
print("objective parts:", {k: round(v, 3) for k, v in res.parts.items()})
print("move weights w:", {p: round(v, 2) for p, v in st.w.items()})
gr = solve_step(st, scores, params, allow_moves=False)
print(f"greedy from the same state: {st.new} -> {gr.assignment.slot_of[st.new]} ({gr.action}), "
      f"objective {gr.parts['total']:.3f} vs. IP {res.parts['total']:.3f}")
fig = step_view(st, scores, params, res)
plt.show()""")

    md("""## 5. Full session: IP vs. alternatives

All methods start from empty slots and receive the 25 prompts in the same order. Every step is
validated (C1 to C4, depth). The objective and its four parts are computed for **every** method with
the same weights and scores, so the methods are comparable.

- `chronological` (simple human-made baseline): no judge; fill slots breadth-first in arrival order.
- `human` (human-made best-effort design): a group member placed each prompt by hand as it arrived
  (`human_incremental.csv`), without seeing the IP results.
- `greedy` (the simple rule): judge + IP with all old prompts fixed: best free slot only.
- `ip` (our method): judge + full IP, may move earlier prompts.""")
    code("""methods = ["chronological", "greedy", "ip"] + (["human"] if human_rows else [])
if not human_rows:
    print("NOTE: the human-made design (human_incremental.csv) is not filled yet; 'human' is skipped.")
runs = {m: (ip_run if m == "ip" else run(m, session, scores, params, T, human_rows=human_rows, solve=solve_step))
        for m in methods}
steps = pd.DataFrame([row for m in methods for row in step_rows(runs[m], session, T)])
summary = pd.DataFrame([final_summary(step_rows(runs[m], session, T)) for m in methods]).set_index("method")
f_final = ip_run[-1]["f"]
fit_ideal = sum(scores.r(p) if session.ideal_parent[p] is None else scores.a(session.ideal_parent[p], p) for p in session.prompts)
summary.loc["ideal (reference)", ["fit (final)", "nav term (final)", "parent accuracy", "same-tree F1", "nav time [s]"]] = [
    params.alpha * fit_ideal, -params.beta * expected_nav_time(ideal.slot_of, f_final, T), 1.0, 1.0,
    expected_nav_time(ideal.slot_of, f_final, T)]
summary[["objective (sum over steps)", "fit (final)", "nav term (final)", "parent accuracy", "same-tree F1",
         "nav time [s]", "moved prompts", "weighted moves", "restructures", "max MIP gap"]].round(3)""")
    code("""acts = steps.pivot(index="step", columns="method", values="action")[methods]
acts.insert(0, "intended", [session.expect.get(p, "") for p in session.arrival])
acts.insert(0, "prompt", session.arrival)
for m in methods:
    print(f"{m:14s} matches the intended outcome in {(acts[m] == acts['intended']).sum()}/{len(acts)} steps")
acts[(acts[methods].nunique(axis=1) > 1) | (acts.intended != "branch")]""")
    md("""**Why the IP's design is optimal (computational view).** Each step is solved to optimality (MIP gap
0 above). Greedy mode is the same model with old prompts fixed, i.e. a restriction, so from the same
state the IP objective is never lower. The table shows the steps where the IP chooses a different
tree than greedy and the objective gap:""")
    code("""ipd = steps[steps.method == "ip"][["step", "new_prompt", "action", "obj_fit", "obj_nav", "obj_move",
                                  "obj_restructure", "obj_total", "greedy_total", "ip_minus_greedy", "differs_from_greedy"]]
print(f"ip differs from greedy in {int(ipd.differs_from_greedy.sum())} of {len(ipd)} steps; "
      f"smallest gap {ipd.ip_minus_greedy.min():.1e} (never negative); total gap {ipd.ip_minus_greedy.sum():.3f}")
ipd[ipd.differs_from_greedy].round(3)""")
    code("""fig, axes = plt.subplots(2, 2, figsize=(12, 7))
plot_over_steps(steps, "obj_total", axes[0, 0], "objective of the step")
plot_over_steps(steps, "nav_time", axes[0, 1], "expected navigation time Σ f·T [s]")
plot_over_steps(steps, "cum_weighted_moves", axes[1, 0], "cumulative weighted moves Σ w·d")
plot_over_steps(steps, "parent_acc", axes[1, 1], "parent accuracy vs. ideal tree")
fig.tight_layout(); plt.show()""")
    code("""trees = {"ideal": ideal.slot_of, **{m: runs[m][-1]["assignment"] for m in ["ip", "human", "greedy", "chronological"] if m in runs}}
wrong = {k: wrong_parent(v, session, T) for k, v in trees.items()}
fig = compare_view(trees, T, session.title, wrong=wrong,
                   subtitles={k: f"parent accuracy {1 - len(wrong[k]) / len(v):.2f}" for k, v in trees.items()})
plt.show()""")

    md("""## 6. What-if analysis

**6a. μ × β grid.** We change the two weights that set the trade-off, μ (cost per moved prompt) and
β (cost per second of navigation time), over a 5 × 5 log-spaced grid, re-run the full session with
the IP for every pair and record the final tree.""")
    code("""mus, betas = logspace(*DATA["whatif"]["grid"]["mu"]), logspace(*DATA["whatif"]["grid"]["beta"])
grid = pd.DataFrame(run_grid(session, scores, params, mus, betas, T, solve=solve_step))
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, (col, fmt) in zip(axes.flat, [("parent accuracy", "{:.2f}"), ("nav time [s]", "{:.0f}"),
                                      ("moved prompts", "{:.0f}"), ("restructures", "{:.0f}"),
                                      ("fit (final)", "{:.2f}"), ("nav term (final)", "{:.1f}")]):
    heatmap(grid, col, ax, fmt=fmt)
fig.tight_layout(); plt.show()
fig, ax = plt.subplots(figsize=(6, 4))
s_ = ax.scatter(grid["moved prompts"], grid["parent accuracy"], c=np.log10(grid["beta"]),
                s=30 + 60 * np.log10(grid["mu"] / grid["mu"].min() + 1), cmap="viridis", edgecolor="k", lw=0.4)
plt.colorbar(s_, ax=ax).set_label("log10 β"); ax.grid(alpha=0.3)
ax.set_xlabel("moved prompts over the session"); ax.set_ylabel("final parent accuracy")
ax.set_title("Accuracy vs. moves over the grid (marker size grows with μ)", fontsize=9); plt.show()""")
    code("""grid[["mu", "beta", "parent accuracy", "nav time [s]", "moved prompts", "restructures", "fit (final)"]].round(3)""")
    md("**6b. Single-step flip.** The first restructure step (Section 4) re-solved alone over the same "
       "grid: which action does the IP choose, and what does the tree look like for each distinct choice?")
    code("""flip = pd.DataFrame(flip_grid(st, scores, params, mus, betas, solve=solve_step))
fig, ax = plt.subplots(figsize=(6.5, 4.5))
action_heatmap(flip, ax, title=f"Step {st.step} ({st.new}): chosen action and slot over μ × β"); plt.show()
reps = flip.drop_duplicates(subset=["action", "slot"])
fig, axes = plt.subplots(len(reps), 1, figsize=(10, 2.6 * len(reps)))
for ax, (_, r) in zip(np.atleast_1d(axes), reps.iterrows()):
    draw_tree(Assignment(r["assignment"], session.title), T, ax, show_empty="none",
              overlay={"new": st.new, "moved": {p: o for p, o, _ in r["moves"]}},
              title=f"{r['action']} (e.g. μ={r['mu']:.2g}, β={r['beta']:.2g}): {st.new} in {r['slot']}")
plt.show()""")

    md("## 7. Final design\n\nThe tree the IP builds by the end of the session (the layout applied in the "
       "prototype after the last prompt), as a figure and as a slot table.")
    code("""final = Assignment(ip_run[-1]["assignment"], session.title)
ax = draw_tree(final, T, show_empty="none", show_T=True,
               overlay={"wrong": wrong_parent(final.slot_of, session, T)}, title="Final IP tree after 25 prompts")
plt.show()
pd.DataFrame([{"slot": s, "parent slot": T.slots[s].parent, "prompt": p, "title": session.title[p],
               "T(s) [s]": T.T(s), "revisits": int(ip_run[-1]["f"].get(p, 1) - 1)}
              for s in T.ids for p in [final.prompt_at().get(s)] if p]).set_index("slot")""")

    md("""## 8. Animation: the session step by step

The IP's assignment after each of the 25 steps (use the controls to play, pause or step). Every frame
shows all 52 slots of the fixed template (R = 4, b = 3, D = 3; roots S1 and S2 in the upper row, S3
and S4 in the lower row), so each step is visibly a choice of slots. Every slot has the same size and
keeps its position in every frame, filled or not. **Dashed**: an empty slot the next prompt could take without moving anything;
**faint dotted**: an empty slot whose parent or left sibling is still empty (C3, C4). **Orange**: the
new prompt and the slot the IP gives it; **green outline and arrow**: an earlier prompt the IP moved,
from its old slot to the new one; **↺n**: the student has re-read that prompt n times so far (this
raises its weight in the navigation term). The line at the bottom is the step's objective split into
its four terms.""")
    code("""from IPython.display import HTML
anim = animate_run(ip_run, T, revisits=session.revisits, method="ip")
HTML(animation_html(anim))""")

    nb = nbf.v4.new_notebook()
    for kind, src in cells:
        nb.cells.append(nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src))
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb, data


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    nb, data = build()
    copy_helpers()
    (OUT / DATA_FILE).write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n")
    if "--no-execute" not in sys.argv:
        ExecutePreprocessor(timeout=1800, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(OUT)}})
    nbf.write(nb, OUT / "ui_optimization.ipynb")
    reqs = [f"{pkg}=={version(pkg)}" for pkg in ("gurobipy", "numpy", "pandas", "matplotlib")]
    (OUT / "requirements.txt").write_text("\n".join(reqs) + "\n")
    print("wrote", OUT / "ui_optimization.ipynb", OUT / "requirements.txt", OUT / DATA_FILE, "and", OUT / "prompttree")


if __name__ == "__main__":
    main()
