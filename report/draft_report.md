# Designing Prompt Trees for Coherent and Fast Navigation

**HCI 2026 · Milestone 3 · UI Optimization** · Group XX *(TODO: group number)*

> Draft based on `report/formulation_v2_draft.md` (formulation v2, adopted 2 Dec 2026) and the
> executed submission notebook `deliverables/UIOptimization/ui_optimization.ipynb`.
> All numbers use the **oracle judge** (scores derived from the group's ideal tree; no LLM).
> Page budget (PDF instructions): Section 1 0.5 p, Sections 2–4 1 p each, 3.5 p of text in total;
> figures do not count. Items marked *TODO* are open for the group.

---

## 1. Overview of the task

**Why this part of the prototype.** Our prototype helps students study with an LLM. Instead of a
flat chat history, it shows the student's prompts as a tree in the sidebar: broad questions on top,
more specific follow-ups underneath. A flat history fails once a session grows: related questions
are scattered in time, and returning to an earlier answer means scrolling and re-reading.
*(TODO: one sentence from our need-finding.)* Building the tree is a real design problem.
Prompts arrive one at a time, and a follow-up often arrives *before* the broad question it belongs
to. A good tree therefore sometimes has to move earlier prompts, and every move breaks the
student's spatial memory of where things were.

**What is optimized.** The sidebar has a fixed slot template with 4 root slots, 3 child slots under
every slot and depth 3, giving 52 slots. Each time a new prompt arrives, an integer program decides
where *all* prompts so far sit in this template (binary `x_ps`: prompt `p` in slot `s`).

**Objective.** Maximize four terms:
1. the semantic fit of every parent–child pair, scored by a judge;
2. minus the expected navigation time to the prompts the student returns to, from a Model Human
   Processor + reading + Fitts' law model;
3. minus a familiarity cost for moving prompts, weighted by how often they were opened and by how
   far they move;
4. minus a one-time cost for any visible restructure.

**Results.** We ran a scripted 25-prompt study session (neural networks, 3 topics). Every step was
solved to optimality (MIP gap 0, ≤ 0.06 s, ≤ 1,353 variables). Compared with the alternatives:
- The IP rebuilds the target tree exactly: parent accuracy **1.00**, against 0.76 for the greedy
  rule and 0.08 for chronological filling.
- It does so with **3 moved prompts** in 3 restructures.
- The tree is also slightly *faster* to navigate than greedy's (71.9 s vs. 72.4 s expected time
  over all visits).
- The greedy rule ("put the new prompt in the best free slot") cannot repair the tree when a parent
  question arrives late. This is the trade-off a simple rule cannot resolve.

---

## 2. Definition of variables and constraints

**The problem without math.** We assign each prompt to one slot of a fixed sidebar tree, as in the
course notebook's menu example. Unlike a menu, the value of a slot depends on *which prompt sits in
its parent slot*, so placements interact; this makes it a quadratic assignment problem. The IP is
solved once per arriving prompt (myopic: future prompts are unknown, as in the prototype).

**Sets.**
- `P`: prompts so far.
- `n ∈ P`: the new prompt.
- `P_old = P \ {n}`: prompts already in the tree.
- `S`: the 52 slots, with `S_R ⊂ S` the 4 root slots.
- For each slot `s`: `parent(s)`, previous sibling `prev(s)`, position `k(s)` among its siblings,
  and `path(s)` from depth 1 down to `s`.

**Parameters.** Values and sources are in Section 3.
- `a_pq ∈ [0,1]`: fit of `q` as a child of `p`.
- `r_q`: fit of `q` as a root.
- `f_p`: visits of `p`.
- `w_p`: move weight of `p`.
- `s0_p`: slot of `p` after the previous step.
- `T(s)`: navigation time to slot `s`.
- `d(s, s0)`: move distance.
- `α, β, μ, F`: objective weights.
- `τ`: minimum fit.

**Decision variables.**

| Variable | Domain | Meaning |
|---|---|---|
| `x_ps` | {0, 1} | prompt `p` sits in slot `s` (the design) |
| `g_s` | [0, 1] | fit of the edge from `parent(s)` into `s` (linearizes the pairwise fit) |
| `z` | {0, 1} | at least one old prompt moved in this step |

**Design space.** The design space is every `x` that places all prompts so far in the template as
a valid tree. Each slot holds at most one prompt, shown by a short title. There is no slot under an
empty slot, and siblings fill from the top. `g` and `z` follow from `x`.

**Constraints.**

| ID | Constraint | For all | Meaning |
|---|---|---|---|
| C1 | `Σ_s x_ps = 1` | `p ∈ P` | every prompt in exactly one slot |
| C2 | `Σ_p x_ps ≤ 1` | `s ∈ S` | at most one prompt per slot |
| C3 | `Σ_p x_ps ≤ Σ_p x_{p,parent(s)}` | `s ∉ S_R` | no slot under an empty slot |
| C4 | `Σ_p x_ps ≤ Σ_p x_{p,prev(s)}` | `k(s) > 1` | siblings without gaps |
| C5 | `g_s ≤ Σ_p a_pq x_{p,parent(s)} + 1 − x_qs` | `s ∉ S_R, q ∈ P` | edge fit of `q` under its parent prompt |
| C6 | `g_s ≤ r_q + 1 − x_qs` | `s ∈ S_R, q ∈ P` | root fit |
| C7 | `g_s ≤ Σ_q x_qs` | `s ∈ S` | an empty slot earns no fit |
| C8 | `g_s ≥ τ Σ_q x_qs` | `s ∉ S_R` | an occupied child slot needs fit ≥ τ |
| C9 | `1 − x_{p,s0_p} ≤ z` | `p ∈ P_old` | any move sets `z = 1` |

Notes on the constraints:
- **Tree structure.** The template is itself a tree, so depth and acyclicity need no constraints.
- **C5–C7 linearize the pairwise fit.** If `q` sits in `s`, C5 caps `g_s` at the fit of `q` under
  the prompt in the parent slot. Otherwise the `+1` makes C5 slack. The linearization is exact
  because `g` is only bounded from above and is maximized with `α > 0`.
- **Size.** The model has `52·|P| + 53` variables and `54·|P| + 234` constraints. At 25 prompts
  that is 1,353 / 1,584, within the pip license (2,000 / 2,000) up to 32 prompts.
- **Greedy baseline.** Adding `x_{p,s0_p} = 1` for all `p ∈ P_old` gives the greedy baseline (old
  prompts stay). This is the same as `μ → ∞`.

*Figure 1: slot template with T(s) per slot (notebook Section 1).*

---

## 3. Definition of objective functions

```
max   α · Σ_s g_s                                     (1) parent–child fit
    − β · Σ_p f_p · Σ_s T(s) · x_ps                   (2) expected navigation time
    − μ · Σ_{p∈P_old} w_p · Σ_s d(s, s0_p) · x_ps     (3) familiarity (weighted move distance)
    − F · z                                           (4) any restructure
```

All terms are linear in `x`, because `T(s)` and `d(s, s0_p)` are constants per slot. The four terms
pull in different directions:
- fit pulls follow-ups deep under their parents;
- navigation pulls often-used prompts up and to the front;
- familiarity and the restructure cost keep the tree as it is.

**(1) Fit.** For every occupied slot: how well its prompt fits under the prompt in the parent slot,
or how well it opens a topic (root slots). This is the course's QAP term "similar items close
together" (`s_ij d_kl x_ik x_jl`, W8-1), restricted to parent–child pairs and linearized by C5–C7.
- *Judge.* Fits are judge scores 1–5, rescaled to `(score − 1)/4`. The reported results use an
  **oracle judge** built from the group's ideal tree: 5 for the ideal parent, 4 for an ideal
  ancestor, 3 for the same tree, 1 otherwise; for roots, 5 for an ideal root, 2 otherwise.
- *Why an oracle.* Its scores are correct by construction, so every wrong parent comes from the
  method or its weights, not from a judging error. It also gives the ground truth for parent
  accuracy and needs no model calls, so the results are reproducible.
- *LLM judge in production.* A real student's session has no ideal tree, so the prototype would
  send each new prompt once to an LLM that returns the same 1–5 scores; the IP stays unchanged (W8
  permits LLM estimates of human judgment).

**(2) Navigation time.** This is the course's average selection time `T = Σ_i p_i t_i` (W8-1),
scaled by the number of visits:
- *Visits.* `f_p = 1 + revisits of p`, so `π_p = f_p / Σ f`.
- *Path.* To reach slot `s` the user goes down `path(s)`. At each level they **read** the labels
  down to position `k` (linear scan of unfamiliar labels; Cockburn et al. 2007), **decide** once,
  and **point** at row `k` with Fitts' law. Rows have equal height, so `D/W = k`, as in the
  notebook's menu example `t_k = a + b·log2(2D_k/W_k + 1)`.

```
L(k) = k·t_r + τ_C + a + b·log2(2k + 1),     T(s) = Σ_{s' ∈ path(s)} L(k(s'))
```

| Constant | Value | Source |
|---|---|---|
| `t_r` | 0.25 s per label | reading rate 680 words/min = 88 ms/word (W9-1); titles have 2.9 words on average |
| `τ_C` | 0.07 s per level | cognitive processor cycle, 70 ms [25–170] (Model Human Processor; Card, Moran & Newell 1983) |
| `a`, `b` | 0 s, 0.22 s/bit | `b = 1/IP`, mouse throughput IP ≈ 4.5 bits/s (MacKenzie, Sellen & Buxton 1991); `a = 0` is a simplification *(TODO: check)* |

This gives L(1..4) = 0.67, 1.08, 1.44, 1.77 s. Examples: T(S1) = 0.67 s, T(S1.1) = 1.34 s,
T(S1.1.1) = 2.01 s, and the deepest-last slot T(S4.3.3) = 4.64 s.

**(3) Familiarity.** This has the same form as the course's keyboard "familiarity" objective
(`Σ p_i d_{k,A(i)} x_ik`, W8-2): prompts the user knows well should stay close to where they were.
- *Distance.* `d(s, s0) = 0` for the same slot, `|k(s) − k(s0)|/n` for a reorder inside the same
  list of length `n`, and `1` under another parent. A reorder keeps the learned path; a new parent
  breaks it.
- *Weight.* `w_p = f_p` (exposure). A prompt's position is learned by opening it, in long-term
  memory. Working memory of where it sat fades within 7–73 s (W9-1), which is shorter than the time
  between two prompts.
- *Cost of moving.* Moving prompts in an adaptive UI costs users (Findlater & Gajos 2009; Gajos et
  al. 2008); this term is how we model that.

**(4) Restructure.** A one-time cost `F` for any visible change. The first change of the tree is
the one users notice most.

**Weights.** We use a weighted sum with every term calibrated to one reference unit, the judge step
(one step = 0.25 fit). All weights are varied in Section 4.

| Weight | Value | Calibration |
|---|---|---|
| `α` | 1.0 | reference unit |
| `β` | 0.25 per s | one extra level at the median position (1.08 s) costs 0.27 ≈ one judge step: fit decides where a prompt belongs, navigation breaks ties |
| `μ` | 0.3 | a full move of a never-revisited prompt costs 0.3, of one opened 4 times 1.5 |
| `F` | 0.2 | once per restructure |
| `τ` | 0.25 | a child must at least loosely relate to its parent (score ≥ 2) |

What these values imply:
- *Repairing a misplaced follow-up pays off.* Take a follow-up that sits as a root (fit 0.25).
  Moving it under its newly arrived parent (fit 1.0) gains 0.75, minus about 0.17 of extra
  navigation time. The move costs 0.3 + 0.2 = 0.5 if the prompt was never revisited, so the IP
  repairs the tree.
- *Often-opened prompts stay put.* A prompt opened 4 times costs 1.7 to move, so the IP leaves it
  where it is.

---

## 4. Analysis of the resulting designs

**Final design.** The IP's final tree (Figure 2) has 3 topics: *Backpropagation*, *Optimizers* and
*Overfitting*.
- Each root holds 3 follow-ups. Their own follow-ups sit at depth 3.
- The tree equals the group's ideal tree.
- The prompt revisited 4 times (*p06 Chain rule: 2-layer example*) sits at S1.1.1, with T = 2.01 s.
- *(TODO: screenshot of this tree in the prototype; the export is `prototype_export/ip/session.json`.
  This design is the IP variant for the Milestone 4 A/B test.)*

*Figure 2: final trees of ideal, IP, greedy and chronological; parents that differ from the ideal
tree in red (notebook Section 5).*

**Reference designs.** All methods receive the same 25 prompts in the same order and are scored
with the same objective and weights.
- **Chronological** is a simple baseline: no judge, slots filled breadth-first in arrival order.
- **Greedy** is the simple rule: the same IP with all old prompts fixed, so each new prompt takes
  the best free slot.
- **Human** is a best-effort design: a group member places each prompt by hand without seeing the
  IP results. *(TODO: fill `data/human_incremental.csv`, then add its row.)*

| Method | Objective (Σ steps) | Parent accuracy | Same-tree F1 | Nav time [s] | Moved prompts | Matches intended action |
|---|---|---|---|---|---|---|
| Chronological | −85.5 | 0.08 | 0.34 | 67.2 | 0 | 19/25 |
| Greedy | 93.5 | 0.76 | 0.93 | 72.4 | 0 | 22/25 |
| **IP** | **119.1** | **1.00** | **1.00** | 71.9 | 3 | **25/25** |
| Human | *TODO* | | | | | |

**Why the IP's design is better.**
- *Greedy.* Greedy cannot recover when a broad question arrives after its follow-ups:
  - At step 5, *p05 Backpropagation* arrives while its follow-up *p01 Chain rule in backprop*
    already sits alone as a root (Figure 3).
  - Greedy opens a separate tree for p05.
  - The IP moves p01 under p05 (S1 → S1.1), gaining 0.275 over greedy in that step.
  - The same happens at steps 17 (*Early stopping*, margin 0.056) and 21 (*Mini-batch size*,
    0.145).
  - Greedy ends with 6 prompts under the wrong parent (p01, p12, p15, p17, p21, p24).
- *Chronological.* Chronological navigation is the fastest (67.2 s), but only because prompts land
  in shallow slots regardless of meaning. Its parent accuracy is 0.08, so the tree does not help
  the student find related answers.

*Figure 3: step 5, before / judge scores and greedy candidates / IP result (notebook Section 4).*

**Computational optimality.** Each step is solved to optimality (MIP gap 0). Greedy is a
restriction of the same model, so from the same state the IP's objective is never lower. The IP
differs from greedy in exactly the 3 restructure steps.

**What-if analysis.** *(Figure 4: notebook Section 6.)*
- **μ × β grid (6a, full session re-run, 5 × 5 log-spaced).**
  - *Default region.* For μ ≤ 0.32 and β ≤ 0.14, the IP produces the default tree (accuracy 1.00).
  - *High μ.* For μ ≥ 0.80 moves are too expensive: no prompt ever moves, and the result is
    greedy's tree (0.76).
  - *Large β.* Navigation dominates: the IP pulls prompts up at the cost of fit (at β = 1, accuracy
    0.60–0.88 and nav time down to 63.9 s). At μ = 0.05, β = 1 it moves 45 prompts in 10
    restructures.
- **Single-step flip (6b, step 5 alone).**
  - μ ≤ 0.32: the IP restructures.
  - μ ≥ 0.80: it opens a new tree.
  - μ = 0.05 with β ≥ 0.38, or μ = 0.13 with β = 1: it reorganizes all four existing prompts so
    that p05 can take a fast slot.
- **Judge noise.** Each score shifts by ±1 with probability 0.2 (12 % of pair scores change),
  5 seeds:
  - IP: parent accuracy 0.90 ± 0.10, with 2.2 ± 0.8 moves.
  - Greedy: 0.74 ± 0.05.
- **Template shape (6/5/2, 36 slots).**
  - Navigation is faster (67.7 s vs. 71.9 s).
  - Accuracy drops to 0.44 for both methods, because depth-3 follow-ups cannot sit under their
    parents.
  - This supports depth 3.

**Critical examination of the formulation.**
- *Judge.* With the oracle, the IP is only as good as the group's own fit judgments. Accuracy 1.00
  shows that the IP recovers the tree when the judge is perfect, not that the tree is right. An LLM
  judge must be validated against these scores *(TODO)*.
- *Weights.* `β, μ, F` are calibrated to the judge step, not fitted to users. The grid shows that
  decisions flip between μ = 0.32 and 0.80, so real-user data on the cost of a move matters most.
- *Myopia.* Each step ignores future prompts. A restructure can put a prompt deeper just before it
  is revisited often.
- *Moves are counted by slot.* When a parent moves, its whole subtree changes slot and counts as
  moved, even though the children keep their parent prompt.
- *Problem size.* The pip license (2,000 variables and constraints) caps the session at 32 prompts
  with our template. Six roots would allow only 20 prompts and a fourth level (120 slots) only 11,
  so longer sessions and deeper trees were not tested; the academic license would lift this.
- *Missing terms.*
  - Sibling and same-topic coherence: only parent–child pairs are scored. A sparse QAP term would
    add about 340 variables and exceed the pip license.
  - Learning: label recognition becomes faster with practice (Cockburn et al. 2007).
  - Expanded siblings above the target, which add rows to scan.
- *With real users we would record:*
  - revisit frequencies and real arrival orders (ours are scripted);
  - reading and pointing times in the sidebar;
  - how disruptive a move actually is, to fit `μ` and `F`.
- *Course notebook values.* *(TODO: replace Fitts' `a, b` and the notation with the course
  notebook's values if it defines them.)*

---

## References

- Lecture HCI 2026, ETH Zürich: W8-1 *Computational Design* (menu example, `T = Σ p_i t_i`, QAP);
  W8-2 *Computational Design II* (keyboard familiarity objective); W9-1 *User modeling: perception,
  cognition, motor actions* (reading rate, MHP, working-memory decay); W9-2 *User modeling: Motor
  actions* (Fitts' law).
- HCI 2026 Milestone 3 notebook `HCI2026_Milestone3.ipynb` (Moodle).
- Card, S. K., Moran, T. P. & Newell, A. (1983). *The Psychology of Human-Computer Interaction.*
- Cockburn, A., Gutwin, C. & Greenberg, S. (2007). A predictive model of menu performance. *CHI 2007.*
- Findlater, L. & Gajos, K. Z. (2009). Design space and evaluation challenges of adaptive graphical
  user interfaces. *AI Magazine.*
- Gajos, K. Z., Everitt, K., Tan, D. S., Czerwinski, M. & Weld, D. S. (2008). Predictability and
  accuracy in adaptive user interfaces. *CHI 2008.*
- Larson, K. & Czerwinski, M. (1998). Web page design: implications of memory, structure and scent
  for information retrieval. *CHI 1998.*
- MacKenzie, I. S., Sellen, A. & Buxton, W. (1991). A comparison of input devices in elemental
  pointing and dragging tasks. *CHI 1991.*
- Sears, A. & Shneiderman, B. (1994). Split menus: effectively using selection frequency to
  organize menus. *ACM TOCHI.*
- Gurobi Optimization, LLC. Gurobi Optimizer 14.0.0 (pip package `gurobipy`, restricted license).
