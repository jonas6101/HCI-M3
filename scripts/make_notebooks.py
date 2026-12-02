"""Write the three analysis notebooks in notebooks/ (thin: all logic lives in
src/prompttree). Execute them afterwards with
    .venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb
Findings cells are kept when a notebook is regenerated."""

from __future__ import annotations

import os

import nbformat as nbf

SETUP = '''import os
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
os.chdir(ROOT)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from prompttree.model import load_config, load_session, params_from_config

cfg = load_config("config.yaml")
params = params_from_config(cfg)
T = params.template()
session = load_session(cfg["paths"]["session"])
FIG, TAB = Path(cfg["paths"]["figures"]), Path(cfg["paths"]["tables"])
FIG.mkdir(parents=True, exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
pd.set_option("display.max_colwidth", 80)
print(params)'''

NB: dict[str, list[tuple[str, str]]] = {}

NB["01_data"] = [
    ("md", "# 01 · Data: slot template, ideal tree, arrival order\n\n"
           "**Question:** What does the sidebar slot template look like and how long does it take to reach "
           "each slot (T(s))? What is the ideal tree of the scripted study session, and in which order "
           "do its prompts arrive?"),
    ("code", SETUP),
    ("md", "## 1. Slot template and navigation time T(s)\n\n"
           "T(s) = Σ over the path of L(k), L(k) = t_c + t_r · k + b · log2(2k + 1): at every level the user "
           "reads the labels down to position k, decides once (t_c = τ_C + Fitts' a) and points at row k "
           "(Fitts' law, D/W = k). See report/formulation_v2_draft.md."),
    ("code", '''print(f"R={T.R}, b={T.b}, D={T.D}: {len(T.slots)} slots; t_c={T.t_c} s, t_r={T.t_r} s, Fitts b={T.fitts_b} s/bit")
slots = pd.DataFrame([{"slot": s, "parent": sl.parent, "k": sl.k, "prev": sl.prev, "depth": sl.depth,
                       "path": " > ".join(sl.path), "T(s) [s]": sl.T} for s, sl in T.slots.items()])
slots.to_csv(TAB / "template_slots.csv", index=False)
slots.head(8)'''),
    ("code", '''checks = {"S1": 0.67, "S2": 1.08, "S1.1": 1.34, "S1.2": 1.75, "S1.1.1": 2.01}  # PLAN 4.1, rounded
pd.DataFrame([{"slot": s, "T(s)": T.T(s), "expected": v, "ok": abs(T.T(s) - v) < 0.005} for s, v in checks.items()])'''),
    ("code", '''print("T(s) by depth:", slots.groupby("depth")["T(s) [s]"].agg(["min", "max", "count"]).to_dict("index"))
from prompttree.viz import draw_tree
from prompttree.model import Assignment
ax = draw_tree(Assignment({}), T, show_empty="all", show_T=True,
               title="Slot template R=4, b=3, D=3 (52 slots) with T(s)", legend=False)
ax.figure.savefig(FIG / "template.png", dpi=150, bbox_inches="tight")'''),
    ("md", "## 2. Ideal tree\n\nThe hand-made target tree of the session (`data/ideal_tree.yaml`), mapped "
           "onto the template: trees on S1, S2, S3 in file order, children in order."),
    ("code", '''ideal = session.ideal_assignment(T)  # validates C1-C4 and depth
depth = {p: T.slots[s].depth for p, s in ideal.slot_of.items()}
print(f"{len(session.prompts)} prompts in {len(session.ideal_roots)} trees; prompts per depth:",
      pd.Series(depth).value_counts().sort_index().to_dict())
pd.DataFrame([{"tree": session.title[r], "root": r,
               "prompts": sum(session.ideal_root_of(p) == r for p in session.prompts),
               "root children": len(session.ideal_children[r])} for r in session.ideal_roots])'''),
    ("code", '''ax = draw_tree(ideal, T, show_empty="none", show_T=True, title="Ideal tree (target, not a method)")
ax.figure.savefig(FIG / "ideal_tree.png", dpi=150, bbox_inches="tight")'''),
    ("md", "## 3. Arrival order, intended outcomes and revisits"),
    ("code", '''rev = {}
for t, p in session.revisits:
    rev.setdefault(t, []).append(p)
arrival = pd.DataFrame([{"step": t, "prompt": p, "title": session.title[p],
                         "ideal parent": session.ideal_parent[p] or "(root)",
                         "depth": depth[p], "expected": session.expect.get(p, ""),
                         "revisit before step": ", ".join(rev.get(t, [])),
                         "note": session.note.get(p, "")}
                        for t, p in enumerate(session.arrival, 1)])
arrival.to_csv(TAB / "arrival_order.csv", index=False)
arrival'''),
    ("code", '''print("intended outcomes:", arrival["expected"].value_counts().to_dict())
print("revisits:", pd.Series([p for _, p in session.revisits]).value_counts().to_dict())
first_seen = {}
for t, p in enumerate(session.arrival, 1):
    par = session.ideal_parent[p]
    if par is not None and session.arrival.index(par) + 1 > t:
        print(f"step {t}: {p} arrives before its ideal parent {par} (step {session.arrival.index(par) + 1})")'''),
    ("md", "## 4. Validation\n\nThe ideal tree validates (above). Two invalid assignments must fail with a clear message."),
    ("code", '''from prompttree.model import InvalidAssignment, validate
for name, bad in {"prompt under an empty slot": {"p01": "S1", "p02": "S2.1"},
                  "sibling gap": {"p01": "S1", "p02": "S1.2"}}.items():
    try:
        validate(bad, T)
        print(name, "-> no error (unexpected)")
    except InvalidAssignment as e:
        print(f"{name}: {e}")'''),
    ("md", "## Findings\n\n- (filled after execution)"),
]

NB["02_pipeline"] = [
    ("md", "# 02 · Pipeline: judge → IP → decoded action\n\n"
           "**Question:** How does one step of the pipeline work (judge scores, IP, decoded action), "
           "and is the IP small and fast enough for the pip license at 25 prompts?"),
    ("code", SETUP),
    ("code", '''from prompttree.judge import OracleJudge, collect_scores, save_scores
from prompttree.ip import build_model, solve_step
from prompttree.result import candidate_scores
from prompttree.simulate import run, state_at
from prompttree.viz import step_view'''),
    ("md", "## 1. Oracle judge\n\nScores derived from the ideal tree (the group's own fit judgments), collected "
           "once over the arrival order: every new prompt against all existing prompts, both directions."),
    ("code", '''judge = OracleJudge(session, noise=cfg["judge"]["noise"], seed=cfg["seed"])
scores = collect_scores(judge, session)
save_scores(scores, f"{cfg['paths']['scores']}/{scores.source}.json")
print(f"source={scores.source}: {len(scores.pair)} pair scores, {len(scores.root)} root scores")
print("pair score counts:", pd.Series(list(scores.pair.values())).value_counts().sort_index().to_dict())
print("root score counts:", pd.Series(list(scores.root.values())).value_counts().sort_index().to_dict())'''),
    ("code", '''P = session.arrival
M = np.array([[scores.pair.get((p, q), np.nan) for q in P] for p in P])
fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(M, cmap="Blues", vmin=1, vmax=5)
ax.set_xticks(range(len(P)), P, rotation=90, fontsize=7); ax.set_yticks(range(len(P)), P, fontsize=7)
ax.set_xlabel("q (child)"); ax.set_ylabel("p (parent)")
ax.set_title("Oracle judge: fit of q as a child of p (1..5)", fontsize=10)
plt.colorbar(im, ax=ax, fraction=0.046)
fig.savefig(FIG / "oracle_scores.png", dpi=150, bbox_inches="tight")'''),
    ("md", "## 2. One step: step 2 of the session\n\nThe IP run is replayed up to the step; the state holds "
           "the old slots s0, revisit weights f and move weights w."),
    ("code", '''ip_run = run("ip", session, scores, params, T)

def walk(step):
    st = state_at(ip_run, step, session, T, params, scores)
    res = solve_step(st, scores, params)
    print(f"step {step}: new prompt {st.new} ({session.title[st.new]})")
    print(f"  model: {res.n_vars} variables, {res.n_constrs} constraints; runtime {res.runtime:.3f} s; "
          f"status {res.status}; MIP gap {res.gap:.2g}")
    print(f"  action: {res.action}; parent: {res.parent}; moves: {res.moves}")
    print("  objective parts:", {k: round(v, 3) for k, v in res.parts.items()})
    print("  f:", {p: v for p, v in st.f.items() if v != 1}, " w:", {p: round(v, 2) for p, v in st.w.items()})
    return st, res

st2, res2 = walk(2)
fig = step_view(st2, scores, params, res2)'''),
    ("md", "## 3. Step 5: the first restructure\n\nThe parent question p05 arrives after its follow-up p01. "
           "Judge scores of the new prompt against every existing prompt, the greedy candidates (no moves) "
           "and the IP decision:"),
    ("code", '''st5, res5 = walk(5)
pd.DataFrame([{"existing p": p, "title": session.title[p], "a[p, n] (n as child of p)": scores.a(p, st5.new),
               "a[n, p] (p as child of n)": scores.a(st5.new, p)} for p in st5.old]
             + [{"existing p": "(root)", "title": "", "a[p, n] (n as child of p)": scores.r(st5.new)}])'''),
    ("code", '''cands = candidate_scores(st5, scores, params)
print("greedy candidates (objective change if n goes there and nothing moves):",
      {s: (round(v, 3), "ok" if ok else "fit<tau") for s, (v, ok) in cands.items()})
fig = step_view(st5, scores, params, res5)
fig.savefig(FIG / "step_view_ip_step05.png", dpi=150, bbox_inches="tight")'''),
    ("code", '''# Gurobi log of the same step
st = state_at(ip_run, 5, session, T, params, scores)
_ = solve_step(st, scores, params, verbose=True)'''),
    ("code", '''# constraint families with their Gurobi names (IDs as in PLAN Section 4.5)
m, x, g, z = build_model(st5, scores, params)
names = [c.ConstrName for c in m.getConstrs()]
fam = pd.Series([n.split("[")[0] for n in names]).value_counts().reindex(["C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9"])
print(fam.to_dict())
print("examples:", [n for n in names if n.startswith("C5[S1.1,")][:3], [n for n in names if n.startswith("C9")])'''),
    ("md", "## 4. Model size and runtime at 25 prompts"),
    ("code", '''st25 = state_at(ip_run, 25, session, T, params, scores)
res25 = solve_step(st25, scores, params)
print(f"25 prompts: {res25.n_vars} variables (52*25+53 = {52*25+53}), {res25.n_constrs} constraints; "
      f"runtime {res25.runtime:.3f} s; MIP gap {res25.gap:.2g}; status {res25.status}")
assert res25.n_vars <= 2000 and res25.n_constrs <= 2000 and res25.runtime < 5
size = pd.DataFrame([{"step": r["step"], "prompts": r["step"], "variables": r["n_vars"],
                      "constraints": r["n_constrs"], "runtime [s]": r["runtime"], "gap": r["gap"]} for r in ip_run])
size.to_csv(TAB / "model_size.csv", index=False)
size.iloc[[0, 4, 9, 14, 19, 24]]'''),
    ("md", "## Findings\n\n- (filled after execution)"),
]

NB["03_simulation"] = [
    ("md", "# 03 · Simulation, what-if and sensitivity\n\n"
           "**Question:** Over the full scripted session, starting from empty slots, does the IP produce "
           "better trees than the simple rule (`greedy`), the `chronological` baseline and the human-made "
           "design? How does its design change with the weights μ and β, with judge noise and with a "
           "flatter template?"),
    ("code", SETUP),
    ("code", '''from prompttree.judge import OracleJudge, collect_scores, load_scores
from prompttree.baselines import load_human_csv
from prompttree.simulate import run, state_at, run_grid, flip_grid, logspace
from prompttree.metrics import step_rows, final_summary, wrong_parent, expected_nav_time, markdown_table
from prompttree.ip import solve_step
from prompttree.export import export_session
from prompttree import viz'''),
    ("md", "## 1. All methods on the session (oracle scores)"),
    ("code", '''scores = load_scores(f"{cfg['paths']['scores']}/oracle.json")
human_rows = load_human_csv(cfg["paths"]["human"])
methods = ["chronological", "greedy", "ip"] + (["human"] if human_rows else [])
if human_rows is None:
    print("NOTE: data/human_incremental.csv is not filled yet: method 'human' is skipped in this run.")
runs = {m: run(m, session, scores, params, T, human_rows=human_rows,
               out_dir=f"{cfg['paths']['runs']}/{scores.source}/{m}", compare_greedy=(m == "ip"))
        for m in methods}
steps = pd.DataFrame([row for m in methods for row in step_rows(runs[m], session, T)])
steps.to_csv(TAB / f"steps_{scores.source}.csv", index=False)
print("score source:", scores.source, "| methods:", methods)'''),
    ("code", '''summary = pd.DataFrame([final_summary(step_rows(runs[m], session, T)) for m in methods]).set_index("method")
# reference: the ideal tree itself, scored with the final revisit weights
ideal = session.ideal_assignment(T)
f_final = runs["ip"][-1]["f"]
fit_ideal = sum(scores.r(p) if session.ideal_parent[p] is None else scores.a(session.ideal_parent[p], p)
                for p in session.prompts)
nav_ideal = expected_nav_time(ideal.slot_of, f_final, T)
summary.loc["ideal (reference)", ["fit (final)", "nav term (final)", "parent accuracy", "same-tree F1", "nav time [s]"]] = [
    params.alpha * fit_ideal, -params.beta * nav_ideal, 1.0, 1.0, nav_ideal]
summary.to_csv(TAB / f"summary_{scores.source}.csv")
with open(TAB / f"summary_{scores.source}.md", "w") as fh:
    fh.write(markdown_table(summary))
cols = ["objective (sum over steps)", "fit (final)", "nav term (final)", "parent accuracy", "same-tree F1",
        "nav time [s]", "moved prompts", "restructures", "max runtime [s]", "max MIP gap"]
summary[cols].round(3)'''),
    ("code", '''tab = summary[["objective (sum over steps)", "fit (final)", "parent accuracy", "same-tree F1", "nav time [s]",
               "moved prompts", "restructures"]].rename(columns={"objective (sum over steps)": "objective (Σ steps)"})
fig = viz.table_figure(tab, title=f"Final comparison, oracle scores (higher objective, fit, accuracy, F1 is better; lower nav time)")
fig.savefig(FIG / "comparison_table.png", dpi=150, bbox_inches="tight")'''),
    ("md", "### Actions per step next to the intended outcome"),
    ("code", '''acts = steps.pivot(index="step", columns="method", values="action")[methods]
acts.insert(0, "expected", [session.expect.get(p, "") for p in session.arrival])
acts.insert(0, "prompt", session.arrival)
acts.to_csv(TAB / f"actions_{scores.source}.csv")
for m in methods:
    print(f"{m:14s} matches intended outcome in {(acts[m] == acts['expected']).sum()}/{len(acts)} steps")
acts'''),
    ("md", "### IP vs. greedy from the same state (per step)\n\nAt every step of the `ip` run the same state is "
           "also solved in greedy mode (old prompts fixed). `ip_minus_greedy` is the objective gap."),
    ("code", '''ipd = steps[steps.method == "ip"][["step", "new_prompt", "action", "obj_total", "greedy_total",
                                  "ip_minus_greedy", "differs_from_greedy"]]
diff = ipd[ipd.differs_from_greedy]
print(f"ip differs from greedy in {len(diff)} of {len(ipd)} steps; total gap {ipd.ip_minus_greedy.sum():.3f}; "
      f"min gap {ipd.ip_minus_greedy.min():.2e} (never negative)")
diff'''),
    ("code", '''fig, axes = plt.subplots(2, 2, figsize=(12, 7))
viz.plot_over_steps(steps, "obj_total", axes[0, 0], "objective of the step")
viz.plot_over_steps(steps, "nav_time", axes[0, 1], "expected navigation time Σ f·T [s]")
viz.plot_over_steps(steps, "cum_weighted_moves", axes[1, 0], "cumulative weighted moves Σ w·d")
viz.plot_over_steps(steps, "parent_acc", axes[1, 1], "parent accuracy vs. ideal")
fig.tight_layout()
fig.savefig(FIG / "over_steps.png", dpi=150, bbox_inches="tight")'''),
    ("code", '''trees = {"ideal": ideal.slot_of, **{m: runs[m][-1]["assignment"] for m in ["ip", "greedy", "chronological", "human"] if m in runs}}
wrong = {k: wrong_parent(v, session, T) for k, v in trees.items()}
sub = {k: f"parent accuracy {1 - len(wrong[k]) / len(v):.2f}" for k, v in trees.items()}
fig = viz.compare_view(trees, T, session.title, wrong=wrong, subtitles=sub)
fig.savefig(FIG / "compare_final.png", dpi=150, bbox_inches="tight")'''),
    ("code", '''# step_view of the 2 steps where ip and greedy differ most
top2 = ipd.sort_values("ip_minus_greedy", ascending=False).head(2)["step"].tolist()
for t in sorted(top2):
    st = state_at(runs["ip"], t, session, T, params, scores)
    fig = viz.step_view(st, scores, params, solve_step(st, scores, params))
    fig.savefig(FIG / f"step_view_ip_step{t:02d}.png", dpi=150, bbox_inches="tight")
print("steps with the largest IP-greedy gap:", top2)'''),
    ("code", '''ipr = steps[steps.method == "ip"]
print(f"ip solver: max {ipr.n_vars.max()} variables, max {ipr.n_constrs.max()} constraints, "
      f"max runtime {ipr.runtime.max():.3f} s, total {ipr.runtime.sum():.2f} s, max MIP gap {ipr.gap.max():.2g}")'''),
    ("md", "## 2. What-if 5a: μ × β grid\n\nFull `ip` session for each of 5 × 5 log-spaced values "
           "(μ per moved prompt, β per second of navigation time), oracle scores."),
    ("code", '''mus, betas = logspace(*cfg["whatif"]["grid"]["mu"]), logspace(*cfg["whatif"]["grid"]["beta"])
grid = pd.DataFrame(run_grid(session, scores, params, mus, betas, T))
grid.drop(columns=["actions", "final"]).to_csv(TAB / "whatif_grid.csv", index=False)
print("mu:", mus, "beta:", betas)
grid[["mu", "beta", "fit (final)", "nav term (final)", "parent accuracy", "nav time [s]", "moved prompts", "restructures"]].round(3)'''),
    ("code", '''fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, (col, fmt) in zip(axes.flat, [("parent accuracy", "{:.2f}"), ("nav time [s]", "{:.0f}"),
                                      ("moved prompts", "{:.0f}"), ("restructures", "{:.0f}"),
                                      ("fit (final)", "{:.2f}"), ("nav term (final)", "{:.1f}")]):
    viz.heatmap(grid, col, ax, fmt=fmt)
fig.tight_layout()
fig.savefig(FIG / "whatif_heatmaps.png", dpi=150, bbox_inches="tight")'''),
    ("code", '''fig, ax = plt.subplots(figsize=(6, 4))
sc_ = ax.scatter(grid["moved prompts"], grid["parent accuracy"], c=np.log10(grid["beta"]), s=30 + 60 * np.log10(grid["mu"] / grid["mu"].min() + 1),
                 cmap="viridis", alpha=0.85, edgecolor="k", lw=0.4)
d = grid[(grid.mu == params.mu) | (grid.beta == params.beta)]
ax.set_xlabel("moved prompts over the session"); ax.set_ylabel("final parent accuracy")
cb = plt.colorbar(sc_, ax=ax); cb.set_label("log10 β")
ax.set_title("Accuracy vs. moves over the μ × β grid (marker size grows with μ)", fontsize=9)
ax.grid(alpha=0.3)
fig.savefig(FIG / "whatif_scatter.png", dpi=150, bbox_inches="tight")'''),
    ("md", "## 3. What-if 5b: single-step flip\n\nThe first restructure step of the `ip` run is re-solved "
           "alone (same state) over the same grid."),
    ("code", '''t_flip = next(r["step"] for r in runs["ip"] if r["action"] == "restructure")
st_flip = state_at(runs["ip"], t_flip, session, T, params, scores)
flip = pd.DataFrame(flip_grid(st_flip, scores, params, mus, betas))
flip.drop(columns=["assignment"]).to_csv(TAB / "whatif_flip.csv", index=False)
print(f"step {t_flip}: new prompt {st_flip.new}; actions over the grid:", flip.action.value_counts().to_dict())
fig, ax = plt.subplots(figsize=(6.5, 4.5))
viz.action_heatmap(flip, ax, title=f"Step {t_flip} ({st_flip.new}): chosen action and slot over μ × β")
fig.savefig(FIG / "whatif_flip_actions.png", dpi=150, bbox_inches="tight")'''),
    ("code", '''from prompttree.model import Assignment
reps = flip.drop_duplicates(subset=["action", "slot"])
fig, axes = plt.subplots(len(reps), 1, figsize=(10, 2.6 * len(reps)))
for ax, (_, r) in zip(np.atleast_1d(axes), reps.iterrows()):
    viz.draw_tree(Assignment(r["assignment"], session.title), T, ax, show_empty="none",
                  overlay={"new": st_flip.new, "moved": {p: o for p, o, _ in r["moves"]}},
                  title=f"{r['action']} (e.g. μ={r['mu']:.2g}, β={r['beta']:.2g}): {st_flip.new} in {r['slot']}")
fig.savefig(FIG / "whatif_flip_trees.png", dpi=150, bbox_inches="tight")'''),
    ("md", "## 4. Sensitivity 5c: judge noise\n\nOracle scores with noise 0.2 (each score shifted by ±1 with "
           "probability 0.2), 5 seeds; `greedy` and `ip`. Accuracy is measured against the ideal tree."),
    ("code", '''rows = []
for seed in cfg["whatif"]["noise"]["seeds"]:
    noisy = collect_scores(OracleJudge(session, noise=cfg["whatif"]["noise"]["level"], seed=seed), session)
    changed = sum(noisy.pair[k] != scores.pair[k] for k in scores.pair) / len(scores.pair)
    for m in ["greedy", "ip"]:
        s = final_summary(step_rows(run(m, session, noisy, params, T), session, T))
        rows.append({"seed": seed, "changed scores": changed, **s})
noise = pd.DataFrame(rows)
noise.to_csv(TAB / "noise_runs.csv", index=False)
agg = noise.groupby("method")[["parent accuracy", "same-tree F1", "nav time [s]", "moved prompts", "restructures"]].agg(["mean", "std"])
agg.to_csv(TAB / "noise_summary.csv")
print(f"share of pair scores changed by noise: {noise['changed scores'].mean():.3f}")
agg.round(3)'''),
    ("md", "## 5. Template shape 5d: flatter template R=6, b=5, D=2 (36 slots)\n\nThe ideal tree has depth 3, "
           "so in a depth-2 template the depth-3 prompts cannot sit under their ideal parent."),
    ("code", '''fl = cfg["whatif"]["flat_template"]
p_flat = params.replace(R=fl["R"], b=fl["b"], D=fl["D"]); T_flat = p_flat.template()
rows = []
for name, prm, tpl in [("4/3/3 (default)", params, T), (f"{fl['R']}/{fl['b']}/{fl['D']} (flat)", p_flat, T_flat)]:
    for m in ["greedy", "ip"]:
        s = final_summary(step_rows(run(m, session, scores, prm, tpl), session, tpl))
        rows.append({"template": name, "slots": len(tpl.slots), **s})
shape = pd.DataFrame(rows)
shape.to_csv(TAB / "template_shape.csv", index=False)
shape[["template", "slots", "method", "parent accuracy", "same-tree F1", "nav time [s]", "moved prompts", "restructures", "unplaced"]].round(3)'''),
    ("md", "## 6. Prototype export\n\n`prototype_export/<method>/session.json`: the tree after every step."),
    ("code", '''for m in methods:
    print(export_session(runs[m], session, T, cfg["paths"]["export"]))'''),
    ("md", "## Findings\n\n- (filled after execution)"),
]


def build(name: str, cells: list[tuple[str, str]], path: str) -> None:
    findings = None
    if os.path.exists(path):  # keep hand-written findings
        old = nbf.read(path, as_version=4)
        for c in old.cells:
            if c.cell_type == "markdown" and c.source.startswith("## Findings"):
                findings = c.source
    nb = nbf.v4.new_notebook()
    for kind, src in cells:
        if kind == "md" and src.startswith("## Findings") and findings:
            src = findings
        nb.cells.append(nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src))
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(nb, path)


if __name__ == "__main__":
    os.makedirs("notebooks", exist_ok=True)
    for name, cells in NB.items():
        build(name, cells, f"notebooks/{name}.ipynb")
        print("wrote", f"notebooks/{name}.ipynb")
