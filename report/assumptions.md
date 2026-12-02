# Assumptions

Every value used by the formulation, with its justification and source. Values
live in `config.yaml`; literature sources in `references.md`. Claims attributed
to a source must be checked by the group before they go into the report
(PLAN Section 6).

> **Formulation v2** (`formulation_v2_draft.md`, adopted 2 Dec 2026): every
> user-behaviour constant comes from the lecture (W8 menu example, W9 Model Human
> Processor, reading rate, Fitts' law). The course notebook
> `reference/HCI2026_Milestone3.ipynb` is still missing; if its menu example
> defines pointing or reading times, use them here and in `config.yaml` and cite it.

## Template and user behaviour

| Parameter | Value | Justification | Source |
|---|---|---|---|
| `R, b, D` | 4, 3, 3 (52 slots) | Fits a sidebar; depth 3 keeps paths short. The literature favours shallower, broader hierarchies; a flatter template (6/5/2) is compared in what-if 5d. Four trees also stay within the "pure" short-term memory capacity of 3 ± 1 chunks (supporting argument only). | Larson & Czerwinski 1998; Zaphiris et al. 2002; NN/g *Flat vs. Deep*; lecture W9-1 |
| `t_r` | 0.25 s per label | Reading one label. Reading rate 680 words/min, i.e. 88 ms per word (fixation ≈ 230 ms, saccade ≈ 30 ms); our titles have 2.9 words on average. A linear scan suits the unfamiliar labels of a fresh session. | lecture W9-1 (reading); Cockburn et al. 2007 |
| `tau_C` | 0.07 s per level | One cognitive-processor cycle to decide "this is the branch". | Model Human Processor, 70 ms [25–170] (Card, Moran & Newell 1983; lecture W9) |
| `fitts_a`, `fitts_b` | 0 s, 0.22 s/bit | Pointing at row k with Fitts' law. `b = 1/IP` with mouse pointing throughput IP ≈ 4.5 bits/s; `a = 0` is a simplification (to be checked against the paper). | MacKenzie, Sellen & Buxton 1991 (lecture W9-2) |
| `T(s)` | Σ over path of `L(k)`, `L(k) = tau_C + a + t_r·k + b·log2(2k + 1)` | At every level the user reads the labels down to position k, decides once and points at row k. All rows have the same height, so D/W = k (the course's menu example `t_k = a + b·log2(2D_k/W_k + 1)`). L(1..4) = 0.67, 1.08, 1.44, 1.77 s; T(S1) = 0.67, T(S1.1) = 1.34, T(S1.1.1) = 2.01, T(S4.3.3) = 4.64 s. Implemented behind `nav_time(p, s, state)`. | lecture W8-1 (menu example), W9 |
| `f[p]` | 1 + revisits of p so far | Prompts the user returns to should be faster to reach (frequency-based placement). As probabilities: `π_p = f_p / Σ f` (the course's `T = Σ p_i t_i`). | Sears & Shneiderman 1994; lecture W8-1 |
| revisit timing | a revisit listed for step t happens just before prompt t arrives | Needed to define `f` at step t. | assumption |
| `w[p]` | `f[p]` (exposure) | The place of a prompt is learned by opening it (long-term memory, "slow-write"); working memory of where it sat fades within 7–73 s, shorter than the time between two prompts. Moving an often-opened prompt breaks more learned spatial memory. | lecture W9-1 (STM decay, LTM); Findlater & Gajos 2009; Gajos et al. 2008 |
| `d(s, s0)` | 0 same slot; `abs(k − k0) / n` inside the same list of length n; 1 under another parent | Distance of a move, as in the keyboard "familiarity" objective (Manhattan distance to the old key). A reorder inside one list keeps the learned path; another parent breaks it. | lecture W8-2 (French keyboard) |

## Objective weights

| Parameter | Value | Justification |
|---|---|---|
| `alpha` | 1.0 | Fit is the reference unit. One judge step (e.g. 4 → 5) is worth 0.25. |
| `beta` | 0.25 per second | Converts expected navigation time into fit units. One level at the median position (k = 2, 1.08 s) costs 0.27, about one judge step: fit decides where a prompt belongs, navigation time breaks ties and pulls revisited prompts up. |
| `mu` | 0.3 per unit of `w·d` | Spatial instability is costly in adaptive interfaces (Findlater & Gajos 2009; Gajos et al. 2008). Moving a never-revisited prompt to another parent costs 0.3, one opened four times 1.5; a reorder inside a list of three costs at most 2/3 of that. |
| `F` | 0.2 | One-time cost of any visible restructure, on top of the per-prompt cost. |
| `tau` | 0.25 | A child must at least loosely relate to its parent (judge score 2 or more). |

Implications that follow from these values (arithmetic, not results): fixing a
follow-up that sits as a root (fit 0.25) by moving it under its new parent
(fit 1.0) gains 0.75 minus a little navigation time (one level deeper, about
0.17); moving it costs 0.3·w + 0.2 = 0.5 if it was never revisited. So the IP
repairs the tree when a parent question arrives late, but keeps prompts the
student keeps returning to where they are; a prompt with children moves with
its subtree and costs more.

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
| Size limit | assert ≤ 2,000 variables and ≤ 2,000 constraints | pip license. 52·\|P\| + 53 variables, 54·\|P\| + 234 constraints: holds up to 32 prompts. |
| Time limit | 10 s per step | All steps of the session solve to optimality (MIP gap 0) in well under 1 s. |
| Seed | 42 | Gurobi seed and noise seeds from `config.yaml`. |
| Myopic optimisation | one IP per arriving prompt; future prompts unknown | Matches the prototype, which must place each prompt when it arrives. |
