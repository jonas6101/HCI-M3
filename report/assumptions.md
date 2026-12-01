# Assumptions

Every value used by the formulation, with its justification and source. Values
live in `config.yaml`; literature sources in `references.md`. Claims attributed
to a source must be checked by the group before they go into the report
(PLAN Section 6).

> **Course notebook missing.** `reference/HCI2026_Milestone3.ipynb` was not
> available when this was written, so the notation follows PLAN Section 4 and
> `t_c`, `t_r` are our own assumptions. If the notebook defines reading or
> click times, replace them here and in `config.yaml` and cite the notebook.

## Template and user behaviour

| Parameter | Value | Justification | Source |
|---|---|---|---|
| `R, b, D` | 4, 3, 3 (52 slots) | Fits a sidebar; depth 3 keeps paths short. The literature favours shallower, broader hierarchies; a flatter template (6/5/2) is compared in what-if 5d. | Larson & Czerwinski 1998; Zaphiris et al. 2002; NN/g *Flat vs. Deep* |
| `t_c` | 1.0 s | Time to click / expand one level. Our assumption; to be replaced by the course notebook's value if it has one. | assumption |
| `t_r` | 0.5 s per label | Reading time per label; a linear scan suits unfamiliar items, and the prompts of a fresh study session are unfamiliar. | Sears & Shneiderman 1994; Cockburn et al. 2007 (menu performance model) |
| `T(s)` | Σ over path of (`t_c` + `t_r`·k) | The user scans each level down to position k, then clicks to open it. Check values: T(S1)=1.5, T(S2)=2.0, T(S1.1)=3.0, T(S1.2)=3.5, T(S1.1.1)=4.5 s. Implemented behind `nav_time(p, s, state)` so a better model only replaces that function. | assumption (linear scan) |
| `f[p]` | 1 + revisits of p so far | Prompts the user returns to should be faster to reach (frequency-based placement). | Sears & Shneiderman 1994 (split menus) |
| revisit timing | a revisit listed for step t happens just before prompt t arrives | Needed to define `f` and `t_last` at step t. | assumption |
| `w[p]` | 1 + exp(−(t − t_last[p]) / 5) | Moving a prompt the user has just created or re-read breaks spatial memory more than moving an old one. `w` lies in (1, 2]; time constant 5 steps (`recency` in config). | assumption, motivated by Findlater & Gajos 2009; Gajos et al. 2008 |

## Objective weights

| Parameter | Value | Justification |
|---|---|---|
| `alpha` | 1.0 | Fit is the reference unit. One judge step (e.g. 4 → 5) is worth 0.25. |
| `beta` | 0.1 per second | Converts expected navigation time into fit units. One level deeper costs 1.5 to 2.5 s, i.e. 0.15 to 0.25 per prompt, about one judge step: fit decides where a prompt belongs, navigation time breaks ties and pulls revisited prompts up. |
| `mu` | 0.3 per weighted moved prompt | Spatial instability is costly in adaptive interfaces (Findlater & Gajos 2009; Gajos et al. 2008). With `w` in (1, 2], one move costs 0.3 to 0.6. |
| `F` | 0.2 | One-time cost of any visible restructure, on top of the per-prompt cost. |
| `tau` | 0.25 | A child must at least loosely relate to its parent (judge score 2 or more). |

Implications that follow from these values (arithmetic, not results): fixing a
follow-up that sits as a root (fit 0.25) by moving it under its new parent
(fit 1.0) gains 0.75 minus a little navigation time; moving one prompt costs
0.2 + 0.3·w = 0.80 right after it was created and 0.67 three steps later. So the
IP leaves a just-created prompt in place and restructures once it has aged a
few steps; a prompt with children moves with its subtree and costs more.

## Judge

| Item | Value | Justification |
|---|---|---|
| Judge used for the reported results | Oracle judge (no LLM) | Phase 6 (LLM judge) is not done yet; headline results state the score source. |
| Score scale | 1..5, rescaled `(fit − 1) / 4` to [0, 1] | Same scale for the oracle and a later LLM judge. |
| Oracle `a[p, q]` | 5 ideal parent; 4 ideal ancestor; 3 same ideal tree otherwise; 1 otherwise (incl. q an ancestor of p) | These are the group's own fit judgments, encoded in the ideal tree. |
| Oracle `r[q]` | 5 ideal root; 2 otherwise | Broad questions open a topic; follow-ups can still stand alone, but poorly. |
| `noise` | 0.0 (headline), 0.2 (sensitivity 5c, 5 seeds) | With probability `noise` each score shifts by ±1 (clipped to 1..5), seeded per score. |
| Scoring | each new prompt against all existing prompts, both directions, once; pairs are never re-scored | Mirrors an LLM judge that sees each prompt once (limitation: old scores are never revised). |

## Session (input data)

| Item | Value | Justification |
|---|---|---|
| Ideal tree | 25 prompts, 3 trees (8/8/9), depth ≤ 3, every root has b = 3 children | Drafted by the coding agent for a neural-network exercise sheet; **the group must review it** (prompts realistic, order sensible). |
| Arrival order | follow-ups arrive before their parent 3 times (p01, p12, p15) | Required outcomes: new tree, branch, restructure (≥ 2), slot pressure (a parent reaching b children). |
| Revisits | 5: p06 ×4 (depth-3 worked example), p10 ×1 | Concentrated on one deep prompt so navigation time has a reason to pull it up. |

## Solver

| Item | Value | Justification |
|---|---|---|
| Solver | Gurobi 14.0.0, pip (restricted) license | Assignment requirement. |
| Size limit | assert ≤ 2,000 variables and ≤ 2,000 constraints | pip license. 52·|P| + 53 variables, 54·|P| + 234 constraints: holds up to 32 prompts. |
| Time limit | 10 s per step | All steps of the session solve to optimality (MIP gap 0) in well under 1 s. |
| Seed | 42 | Gurobi seed and noise seeds from `config.yaml`. |
| Myopic optimisation | one IP per arriving prompt; future prompts unknown | Matches the prototype, which must place each prompt when it arrives. |
