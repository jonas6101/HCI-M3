# Formulation v2

**Designing Prompt Trees for Coherent and Fast Navigation** – HCI 2026, Milestone 3

Status: **adopted on 2 Dec 2026** and implemented (`src/prompttree/template.py`,
`ip.py`, `model.py`, `metrics.py`; parameters in `config.yaml`; PLAN Section 4
updated). The submission notebook `deliverables/UIOptimization/ui_optimization.ipynb`
uses this formulation. Results with the oracle judge are in Section 11.

## 0. What changes compared with v1 (PLAN Section 4)

| Part | v1 (before 2 Dec 2026) | v2 (adopted) | Why |
|---|---|---|---|
| Navigation time per level | `t_c + t_r·k` with `t_c = 1.0 s`, `t_r = 0.5 s` (own assumptions) | reading + decision + Fitts pointing: `k·t_r + τ_C + a + b·log2(2k + 1)` | Every constant now comes from the lecture (W8 menu example, W9 MHP, reading, Fitts) |
| `t_r` | 0.5 s per label (assumption) | 0.25 s per label (2.9 words at 680 words/min) | W9-1 reading rate |
| Constant per level | `t_c = 1.0 s` (assumption) | `τ_C + a = 0.07 s` | W9 Model Human Processor |
| Pointing | part of `t_c` (assumption) | Fitts' law, `b = 1/IP = 0.22 s/bit` | W8 "time of reachability"; W9-2 MacKenzie et al. (1991) |
| Revisit weight | `f_p` | `f_p`, also written as the course's probabilities `π_p = f_p / Σ f` | W8: `T = Σ p_i t_i` |
| Move cost | `μ·w_p·(1 − x_{p,s0})`: any change of slot costs the same | `μ·w_p·Σ_s d(s, s0_p)·x_ps`: cost grows with the distance moved | W8-2 keyboard "familiarity" objective |
| Move weight `w_p` | recency: `1 + exp(−(t − t_last)/5)` | exposure: `w_p = f_p = 1 + revisits` | W9-1: working memory decays within 7–73 s, far shorter than the time between prompts |
| `β` | 0.1 per s | 0.25 per s (same calibration rule, new times) | keeps "one level ≈ one judge step" |
| Decision variables, constraints C1–C9 | – | unchanged | – |

The IP stays a linear integer program of the same size: every change is a
precomputed coefficient.

---

## 1. The problem in one sentence (no math)

We assign every prompt of a study session to one slot of a fixed sidebar tree
(like the course's menu example), but the value of a slot depends on which prompt
sits in its parent slot, so the placements interact (a quadratic assignment
problem, W8-1). Each time a new prompt arrives, the IP re-assigns all prompts;
earlier prompts may move, at a cost.

## 2. Sets

| Symbol | Meaning |
|---|---|
| `P` | prompts asked so far (at step t) |
| `n ∈ P` | the new prompt |
| `P_old = P \ {n}` | prompts already in the tree |
| `S` | slots of the template; `S_R ⊂ S` the root slots |
| `parent(s)`, `prev(s)` | parent slot of `s` (none for a root), previous sibling of `s` |
| `k(s)` | position of `s` among its siblings (1 = top) |
| `path(s)` | slots from depth 1 down to `s` |

## 3. Parameters

### 3.1 Template

| Symbol | Value | Meaning | Source / justification |
|---|---|---|---|
| `R, b, D` | 4, 3, 3 → 52 slots | root slots, child slots per slot, depth | Fits a sidebar; shallow, broad hierarchies are faster (Larson & Czerwinski 1998; Zaphiris et al. 2002). Four trees stay within the "pure" short-term memory capacity of 3 ± 1 chunks (W9-1); this is a supporting argument only. |

### 3.2 User model: navigation time (Section 4)

| Symbol | Value | Meaning | Source / justification |
|---|---|---|---|
| `t_r` | 0.25 s per label | read one sidebar label | Reading rate 680 words/min, i.e. 88 ms per word (fixation ≈ 230 ms, saccade ≈ 30 ms, 13 characters per saccade, 5 characters per word; W9-1, slide 36). Our titles have 2.9 words on average (1–5): 2.9 × 88 ms = 0.25 s. |
| `τ_C` | 0.07 s | decide "this is the branch" once per level | Cognitive processor cycle, 70 ms [25–170] (Model Human Processor; Card, Moran & Newell 1983; W9-1, W9-2 slide 15). |
| `a`, `b` | 0 s, 0.22 s/bit | Fitts' law intercept and slope | Mouse pointing throughput IP ≈ 4.5 bits/s (MacKenzie, Sellen & Buxton 1991; W9-2 slide 39), so `b = 1/IP ≈ 0.22 s/bit`. `a = 0` is a simplification (the slope dominates for our ID of 1.6–3.2 bits); **to be replaced by the course notebook's values if it defines them.** |
| `D/W` | `k` | distance over width of the k-th row | All rows have the same height `h`; the target row is `k` rows below the row clicked before, so `D = k·h`, `W = h`. Pixel sizes cancel. |

### 3.3 Judge (semantic fit)

| Symbol | Value | Meaning | Source / justification |
|---|---|---|---|
| `a_pq ∈ [0,1]` | judge score 1–5, rescaled `(score − 1)/4` | fit of prompt `q` as a child of prompt `p` (`a_pp = 0`) | Oracle judge from the group's ideal tree (5 ideal parent, 4 ideal ancestor, 3 same tree, 1 otherwise). An LLM judge (W8 allows LLM estimates of human judgment, cited) would replace it without changing the IP. |
| `r_q ∈ [0,1]` | judge score, rescaled | fit of `q` as the root of a tree | Oracle: 5 for an ideal root, 2 otherwise. |
| `τ` | 0.25 | minimum child–parent fit | A child must at least loosely relate to its parent (judge score ≥ 2). |

### 3.4 Use of the prompts

| Symbol | Value | Meaning | Source / justification |
|---|---|---|---|
| `f_p` | `1 + revisits of p so far` | how often the user has opened `p` | Frequency-based placement (Sears & Shneiderman 1994). In the course's notation the access probability is `π_p = f_p / Σ_q f_q` (W8: `T = Σ p_i t_i`). |
| `w_p` | `f_p` | weight of moving `p` | A prompt's place is learned through exposure, in long-term memory (W9-1: LTM is "slow-write", built on experience). Working memory of where a prompt sat decays within 7 s (3 chunks) to 73 s (1 chunk) (W9-1 slide 68), which is shorter than the time between two prompts, so recency within the session adds little. Moving an often-visited prompt breaks more learned spatial memory (Findlater & Gajos 2009; Gajos et al. 2008). |
| `s0_p` | – | slot of old prompt `p` after the previous step | Current tree. |
| `d(s, s')` | see below | distance between two slots | Familiarity objective of the French keyboard (W8-2 slide 14), which uses the Manhattan distance to the old key. |

**Move distance.**

```
d(s, s0) = 0                         if s = s0
         = |k(s) − k(s0)| / n(s0)    if parent(s) = parent(s0)   (same list, only the position changes)
         = 1                         otherwise                    (the prompt is under another parent)
```

`n(s0)` is the length of the list (`R` for roots, `b` otherwise), so a reorder
inside one list costs at most `(n − 1)/n` of a full move. Rationale: if the parent
is unchanged, the user still finds the prompt by opening the same branch and
scanning one list; if the parent changed, the learned path is wrong.

### 3.5 Objective weights

| Symbol | Value | Meaning | Justification |
|---|---|---|---|
| `α` | 1.0 | per unit of fit | Reference unit. One judge step (e.g. 4 → 5) = 0.25. |
| `β` | 0.25 per second | per second of expected navigation time | Same calibration rule as v1: one extra level at the median position (k = 2, 1.08 s) costs about one judge step (0.25 × 1.08 = 0.27). Fit decides where a prompt belongs; navigation time breaks ties and pulls often-used prompts up. |
| `μ` | 0.3 | per unit of weighted move distance | Spatial instability is costly in adaptive UIs (Findlater & Gajos 2009). A full move of a never-revisited prompt costs 0.3, of a prompt opened 4 times 1.5. |
| `F` | 0.2 | once per restructure | The first visible change of the tree is the one users notice most. |

How to choose weights when objectives are combined: weighted sum with each term
calibrated to a common reference (the judge step), as recommended for
multi-objective design problems (W8 further reading: Marler & Arora 2004). All four
are varied in the what-if analysis.

## 4. Navigation time model

To reach slot `s` the user goes down `path(s)`. At each level the user **reads**
the labels from the top down to position `k` (linear scan of unfamiliar labels,
Cockburn et al. 2007), **decides** once (one cognitive cycle) and **points and
clicks** at row `k` (Fitts' law, as in the course's menu example `t_k = a + b·log2(2D_k/W_k + 1)`, W8-1 slide 36):

```
L(k) = k·t_r + τ_C + a + b·log2(2k + 1)
T(s) = Σ_{s' ∈ path(s)} L(k(s'))
```

| k | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| L(k) v2 [s] | 0.67 | 1.08 | 1.44 | 1.77 |
| t_c + t_r·k v1 [s] | 1.5 | 2.0 | 2.5 | 3.0 |

Examples: T(S1) = 0.67 s, T(S2) = 1.08 s, T(S1.1) = 1.34 s, T(S1.3) = 2.11 s,
T(S1.1.1) = 2.01 s, deepest-last slot T(S4.3.3) = 4.64 s.

`T(s)` depends only on the slot, so it is a constant for the IP (computed in
`nav_time`, PLAN 4.1). The expected navigation time over all prompts is the
course's average selection time scaled by the total number of visits:
`Σ_p f_p·T(slot(p)) = (Σ_q f_q) · Σ_p π_p·T(slot(p))`.

Not modelled: the extra rows that expanded siblings add above a target (the
model assumes only the path is expanded), learning (label recognition gets
faster and logarithmic with practice, Cockburn et al. 2007), errors.

## 5. Decision variables

| Variable | Domain | Meaning |
|---|---|---|
| `x_ps` | {0, 1} | prompt `p` sits in slot `s`. The vector `x` is the design. |
| `g_s` | [0, 1] | fit of the edge from `parent(s)` into `s` (linearises the pairwise fit) |
| `z` | {0, 1} | at least one old prompt moved in this step |

Design space: all `x` that satisfy C1–C4 (a valid tree in the template that holds
every prompt so far). `g` and `z` follow from `x`.

## 6. Objective (maximise)

```
max   α · Σ_{s∈S} g_s                                   (1) parent–child fit
    − β · Σ_{p∈P} f_p · Σ_{s∈S} T(s) · x_ps             (2) expected navigation time
    − μ · Σ_{p∈P_old} w_p · Σ_{s∈S} d(s, s0_p) · x_ps   (3) familiarity: weighted move distance
    − F · z                                             (4) any restructure
```

1. **Fit.** Sum over occupied slots of how well the prompt fits under the prompt
   in the parent slot (root slots: how well it opens a tree). This is the
   quadratic "similar items close together" term of the course's QAP
   (`s_ij·d_kl·x_ik·x_jl`, W8-1 slides 44–45) restricted to parent–child pairs,
   linearised by C5–C7.
2. **Navigation.** Expected time to reach the prompts again, weighted by how
   often each is used: the course's `T = Σ p_i t_i` (W8-1) with `t_i` from
   Section 4. Pulls often-used prompts to shallow, early slots.
3. **Familiarity.** Same form as the keyboard objective `Σ p_i d_{k,A(i)} x_ik`
   (W8-2 slide 14): prompts the user knows well should stay close to where they
   were. Linear, because `d(s, s0_p)` is a constant per slot. Since
   `d(s0_p, s0_p) = 0` and C1 holds, the term is zero when nothing moves.
4. **Restructure.** A one-time cost of any visible change, set through C9.

The terms pull in different directions: fit pulls follow-ups deep under their
parents, navigation pulls used prompts up and to the front, familiarity and the
restructure cost keep the tree as it is. This trade-off is what a simple rule
cannot resolve (the greedy baseline below).

## 7. Constraints

Valid tree (the template is a tree, so depth and acyclicity need no constraint):

| ID | Constraint | For all | Meaning |
|---|---|---|---|
| C1 | `Σ_s x_ps = 1` | `p ∈ P` | every prompt in exactly one slot |
| C2 | `Σ_p x_ps ≤ 1` | `s ∈ S` | at most one prompt per slot |
| C3 | `Σ_p x_ps ≤ Σ_p x_{p,parent(s)}` | `s ∉ S_R` | no slot under an empty slot |
| C4 | `Σ_p x_ps ≤ Σ_p x_{p,prev(s)}` | `s` with `k(s) > 1` | siblings fill from the top without gaps |

Semantic fit (pairwise, linearised; exact because `g` is only bounded above and
maximised with `α > 0`):

| ID | Constraint | For all | Meaning |
|---|---|---|---|
| C5 | `g_s ≤ Σ_p a_pq · x_{p,parent(s)} + 1 − x_qs` | `s ∉ S_R`, `q ∈ P` | if `q` sits in `s`, `g_s` is at most the fit of `q` under the prompt in the parent slot; otherwise the `+1` makes the constraint slack |
| C6 | `g_s ≤ r_q + 1 − x_qs` | `s ∈ S_R`, `q ∈ P` | same for root slots, with the root fit |
| C7 | `g_s ≤ Σ_q x_qs` | `s ∈ S` | an empty slot earns no fit |
| C8 | `g_s ≥ τ · Σ_q x_qs` | `s ∉ S_R` | an occupied child slot needs fit ≥ τ |

Stability:

| ID | Constraint | For all | Meaning |
|---|---|---|---|
| C9 | `1 − x_{p,s0_p} ≤ z` | `p ∈ P_old` | any change of slot sets `z = 1` |

**Greedy baseline (the "simple rule").** Add `x_{p,s0_p} = 1` for all
`p ∈ P_old`: old prompts stay, the new prompt takes the best free slot. This equals
`μ → ∞`; a loop over the free slots finds the same optimum.

## 8. Size

Unchanged from v1: `52·|P| + 53` variables and `54·|P| + 234` constraints.
25 prompts: 1,353 variables, 1,584 constraints, within the pip license
(2,000 / 2,000) up to 32 prompts.

## 9. Decoding

| Solution | Outcome |
|---|---|
| infeasible | `full` (no valid slot left) |
| `z = 1` | `restructure` (list the moved prompts and their distance `d`) |
| `n` in a root slot | `new_tree` |
| `n` in a child slot | `branch` under the prompt in the parent slot |

## 10. Open points for the group

1. **Course notebook.** `HCI2026_Milestone3.ipynb` is still missing from
   `reference/`. If its menu example defines `a`, `b` (or reading/pointing
   times), use them and cite the notebook; align symbol names with it.
2. **Fitts' intercept `a = 0`.** Check MacKenzie, Sellen & Buxton (1991) for the
   mouse pointing intercept before the report.
3. **Weights.** `β`, `μ`, `F` are calibrated to the judge step, not fitted to
   users; the what-if analysis (notebook Section 6) shows where decisions flip.
4. **Subtree moves.** When a prompt with children moves, its children change slot
   and parent *slot* although their parent *prompt* is the same; `d` counts them
   as full moves. Measuring moves by parent prompt instead would need extra
   linearisation variables.
5. **Left for the critical examination** (not in v2): a same-tree coherence term
   (sparse QAP, W8-2 "linear + sparse quadratic terms") against splitting a
   topic into a separate tree, which needs about 340 extra variables for 25
   prompts and exceeds the pip license; expressing fit in seconds (expected
   search time of a misplaced prompt) to remove `α`/`β`.

## 11. Results with this formulation (oracle judge)

Computed by the submission notebook (25 prompts) and by the same code on
`data/ideal_tree_15.yaml` (15 prompts); every step solved to optimality (MIP gap 0),
at most 1,353 variables and 1,584 constraints.

| Session | Method | Objective (sum) | Parent accuracy | Same-tree F1 | Nav time [s] | Moves | Restructures | Matches intended outcome |
|---|---|---|---|---|---|---|---|---|
| 25 prompts | chronological | −85.5 | 0.08 | 0.34 | 67.2 | 0 | 0 | 19/25 |
| 25 prompts | greedy | 93.5 | 0.76 | 0.93 | 72.4 | 0 | 0 | 22/25 |
| 25 prompts | **ip** | **119.1** | **1.00** | **1.00** | 71.9 | 3 | 3 | **25/25** |
| 15 prompts | chronological | −12.4 | 0.13 | 0.39 | 35.4 | 0 | 0 | 10/15 |
| 15 prompts | greedy | 47.5 | 0.73 | 0.89 | 38.3 | 0 | 0 | 13/15 |
| 15 prompts | **ip** | **56.3** | **1.00** | **1.00** | 39.0 | 2 | 2 | **15/15** |

The IP differs from greedy only in the restructure steps; its margin per step:

| Session | Step | New prompt | Move | IP | Greedy | Margin |
|---|---|---|---|---|---|---|
| 25 | 5 | p05 Backpropagation | p01 S1 → S1.1 | 2.750 | 2.475 | 0.275 |
| 25 | 17 | p17 Early stopping | p12 S3.3 → S3.3.1 | 5.156 | 5.100 | 0.056 |
| 25 | 21 | p21 Mini-batch size | p15 S2.3 → S2.3.1 | 5.910 | 5.765 | 0.145 |
| 15 | 5 | p05 Backpropagation | p01 S1 → S1.1 | 2.750 | 2.475 | 0.275 |
| 15 | 14 | p17 Early stopping | p12 S3.3 → S3.3.1 | 4.746 | 4.691 | 0.055 |

Compared with v1, step 14 of the 15-prompt session now restructures as intended
(v1 opened a separate tree for *Early stopping*, because the recency weight made
moving the just-created p12 too expensive). Caveat: the oracle scores are derived
from the ideal tree, so parent accuracy 1.00 shows that the IP recovers the tree
when the judge is perfect, not that the tree is right.

## References

Lecture (HCI 2026, ETH Zürich):
- W8-1 Holz, *Computational Design* (5 Nov 2026): design as optimisation; menu example `t_k = a + b·log2(2D_k/W_k + 1)`, `T = Σ p_i t_i`; QAP.
- W8-2 Schütz & Holz, *Computational Design II* (6 Nov 2026): French keyboard objectives (motor performance, ergonomics, intuitiveness, familiarity).
- W9-1 Holz, *User modeling: perception, cognition, and motor actions* (12 Nov 2026): reading rate, Model Human Processor, working-memory decay, STM capacity, LTM.
- W9-2 Schütz & Holz, *User modeling: Motor actions* (13 Nov 2026): MHP cycle times, Fitts' law, MacKenzie et al. (1991).

Literature:
- Card, S. K., Moran, T. P. & Newell, A. (1983). *The Psychology of Human-Computer Interaction.* Lawrence Erlbaum.
- Cockburn, A., Gutwin, C. & Greenberg, S. (2007). A predictive model of menu performance. *CHI 2007.*
- Findlater, L. & Gajos, K. Z. (2009). Design space and evaluation challenges of adaptive graphical user interfaces. *AI Magazine.*
- Gajos, K. Z., Everitt, K., Tan, D. S., Czerwinski, M. & Weld, D. S. (2008). Predictability and accuracy in adaptive user interfaces. *CHI 2008.*
- Larson, K. & Czerwinski, M. (1998). Web page design: implications of memory, structure and scent for information retrieval. *CHI 1998.*
- MacKenzie, I. S., Sellen, A. & Buxton, W. (1991). A comparison of input devices in elemental pointing and dragging tasks. *CHI 1991.*
- Marler, R. T. & Arora, J. S. (2004). Survey of multi-objective optimization methods for engineering. *Structural and Multidisciplinary Optimization.*
- Sears, A. & Shneiderman, B. (1994). Split menus: effectively using selection frequency to organize menus. *ACM TOCHI.*
- Zaphiris, P., Shneiderman, B. & Norman, K. L. (2002). Expandable indexes vs. sequential menus for searching hierarchies on the World Wide Web.
