# Report outline: UI Optimization PDF

Skeleton for the PDF (max 3.5 pages of text; figures do not count). Bullet points and numbers
only; the group writes the prose. Every number below comes from `outputs/tables/` or the executed
notebooks; re-check after any re-run.

**Score source for all numbers: oracle judge** (Phase 6, the LLM judge, is not done). State this in
the report. The `human` design is missing until `data/human_incremental.csv` is filled; its row and
the "gain over human" number are open.

| Section | Budget | Content and assets |
|---|---|---|
| Title | | Designing Prompt Trees for Coherent and Fast Navigation |
| 1 Overview | 0.5 p | Why prompt trees; what is optimized; design variables; objective; headline result |
| 2 Variables and constraints | 1 p | One-to-two-sentence description without math; sets, parameters, variables, C1 to C9; template figure |
| 3 Objective | 1 p | Four terms; assumptions table; references; judge model citation |
| 4 Analysis | 1 p | Final tree; comparison table; IP vs. greedy step; what-if heatmap and flip; critical examination |

---

## Title

Designing Prompt Trees for Coherent and Fast Navigation

## 1 Overview (0.5 p)

- Why: the prototype shows a student's LLM prompts as a tree in the sidebar (broad question on top, follow-ups underneath). *(Group: one sentence from need-finding on why a flat chat history fails.)*
- What is optimized: each time a prompt arrives, the full assignment of all prompts so far to the 52 slots of a fixed sidebar template (R = 4 roots, b = 3 children, depth D = 3).
- Design variables: `x[p,s]` prompt p in slot s; `g[s]` fit of the edge into s; `z` any restructure.
- Objective: parent-child fit (judge) − expected navigation time to revisited prompts − exposure-weighted move distance − one-time restructure cost.
- Headline (oracle scores, 25-prompt session, `outputs/tables/summary_oracle.csv`):
  - objective summed over the session: **ip 119.07 vs. greedy 93.45 (+25.61, +27.4 %)**, chronological −85.50; human: *open*.
  - final parent accuracy vs. ideal tree: ip **1.00**, greedy 0.76, chronological 0.08.
  - price: 3 moved prompts in 3 restructures; final expected navigation time 71.9 s vs. 72.4 s (greedy).

## 2 Variables and constraints (1 p)

- Description without math (required): "We assign each prompt to one slot of a fixed sidebar tree, like the notebook's menu example, but the value of a slot depends on which prompt sits in its parent slot, so placements interact."
- Sets: P (prompts so far), n (new prompt), P_old = P \ {n}, S (52 slots), root slots S_R.
- Parameters: a[p,q], r[q] (judge, rescaled (fit − 1)/4); f[p] = 1 + revisits; w[p] = f[p] (exposure); s0[p]; move distance d(s, s0) (0 same slot, |k − k0|/n inside the same list, 1 under another parent); T(s) = Σ_path L(k), L(k) = τ_C + a + t_r·k + b·log2(2k + 1); α, β, μ, F, τ.
- Variables: x[p,s] binary; g[s] ∈ [0,1] (linearizes the pairwise fit); z binary.
- Constraints: C1 one slot per prompt; C2 one prompt per slot; C3 no slot under an empty slot; C4 siblings without gaps; C5/C6 linearized child/root fit; C7 no fit for empty slots; C8 minimum fit τ; C9 z ≥ any move. Greedy mode: x[p, s0[p]] = 1.
- Why non-trivial: pairwise fit → quadratic assignment; the best tree can require moving an old prompt under a new one, which the simple rule (greedy) cannot do.
- Size: 52·|P| + 53 variables, 54·|P| + 234 constraints → 1,353 / 1,584 at 25 prompts (pip license 2,000 / 2,000 holds up to 32 prompts).
- Assets: `outputs/figures/template.png` (template with T(s)); optionally `outputs/figures/ideal_tree.png`.
- *(Group: replace notation with the course notebook's once `reference/HCI2026_Milestone3.ipynb` is available.)*

## 3 Objective (1 p)

- Four terms: α·Σ g (fit) − β·Σ f·T·x (navigation) − μ·Σ w·d(s, s0)·x (familiarity) − F·z (restructure).
- Weights (justifications in `report/assumptions.md`): α = 1 (reference unit), β = 0.25 per s, μ = 0.3 per unit of w·d, F = 0.2, τ = 0.25.
- User-behaviour assumptions: per level read k labels (t_r = 0.25 s, lecture W9-1; linear scan, Cockburn et al. 2007), decide once (τ_C = 0.07 s, Model Human Processor, Card et al. 1983), point at row k (Fitts' law, a = 0, b = 0.22 s/bit, MacKenzie et al. 1991; lecture W9-2); revisit weight f (split menus); move weight w = f (learned by opening, lecture W9-1; spatial instability: Findlater & Gajos 2009; Gajos et al. 2008); move distance d (keyboard familiarity, lecture W8-2); template depth (Larson & Czerwinski 1998; Zaphiris et al. 2002; NN/g).
- Arithmetic implied by the weights: fixing a root-level follow-up gains 0.75 in fit; moving one never-revisited prompt to another parent costs 0.3 + 0.2 = 0.5, one re-read once 0.8.
- Judge citation: oracle judge from the group's ideal tree (no LLM). *(If Phase 6 is done: exact model name/version.)*
- Assets: assumptions table (from `report/assumptions.md`), `report/references.md`.

## 4 Analysis (1 p)

- Final designs: `outputs/figures/compare_final.png` (ideal, ip, greedy, chronological; red = parent differs from ideal). ip's final tree equals the ideal tree; greedy keeps p01 as its own root and misplaces p12, p15, p17, p21, p24 (6 wrong parents).
- Comparison table: `outputs/figures/comparison_table.png`.

  | method | objective Σ steps | parent acc. | same-tree F1 | nav time [s] | moved | restructures |
  |---|---|---|---|---|---|---|
  | chronological | −85.50 | 0.08 | 0.34 | 67.2 | 0 | 0 |
  | greedy | 93.45 | 0.76 | 0.93 | 72.4 | 0 | 0 |
  | ip | 119.07 | 1.00 | 1.00 | 71.9 | 3 | 3 |
  | human | *open* | | | | | |

- Computational optimality: every step solved to MIP gap 0 (≤ 0.109 s at default weights); greedy is a restriction of the same model, so from the same state ip ≥ greedy; ip differs from greedy in **3 of 25 steps** (5, 17, 21) with per-step gains 0.275, 0.056, 0.145. Asset: `outputs/figures/step_view_ip_step05.png` (and `step_view_ip_step21.png`), `outputs/figures/over_steps.png`.
- Intended outcomes: ip matches all 25 intended actions; greedy 22/25 (misses the 3 restructures).
- What-if 5a (μ × β, `outputs/figures/whatif_heatmaps.png`, `whatif_scatter.png`):
  - μ ≤ 0.32 and β ≤ 0.14: accuracy 1.00 with 3–5 moves.
  - μ ≥ 0.80, β ≤ 0.14: no moves at all → greedy's design (accuracy 0.76).
  - β = 1: navigation dominates → accuracy 0.60–0.88, nav time 63.9–68.7 s; μ = 0.05, β = 1: 45 moves, 10 restructures.
  - β = 0.38: accuracy 0.96, 1.00, 0.92 at μ = 0.05, 0.13, 0.32 and 0.72 at μ ≥ 0.80; the default β = 0.25 lies between the grid columns 0.14 and 0.38.
- What-if 5b (single-step flip at step 5, `outputs/figures/whatif_flip_actions.png`, `whatif_flip_trees.png`): restructure in all 15 cells with μ ≤ 0.32 (p05 → S1 in 12; p05 → S2 at μ = 0.05 with β ≥ 0.38 and at μ = 0.13 with β = 1), new tree in S3 for μ ≥ 0.80.
- Critical examination:
  - Judge validation: *open* until Phase 6 (LLM vs. oracle: Spearman, best-parent agreement, root/child confusion). With the oracle the IP is only as good as the group's own fit judgments.
  - Noise sensitivity (5c, noise 0.2 → 12 % of pair scores changed, 5 seeds): accuracy ip 0.904 ± 0.104 vs. greedy 0.744 ± 0.046; ip moves 2.2 ± 0.8 prompts.
  - Template shape (5d, 6/5/2 = 36 slots): nav time 67.7 s (ip) / 67.6 s (greedy) vs. 71.9 / 72.4 s, but accuracy 0.44 for both (ideal depth-3 prompts cannot sit under their ideal parents).
  - Myopic optimization: the restructure at step 5 is chosen before p06 is revisited 4 times; it puts p06 one level deeper (T 2.0 s instead of 1.3 s under greedy's layout).
  - Real user data would change: t_r, τ_C, Fitts' a and b, the linear scan of labels, revisit frequencies and the move-cost weights μ, F; the arrival order is scripted, not observed.
- Limitations (from the formulation):
  - exposure locks prompts in: w = f never decays, so one extra re-read of p01 before step 5 (or of p12 before step 17, p15 before step 21) is enough that the IP no longer makes that repair (re-run with the extra revisit: accuracy 0.96 / 0.92 / 0.92);
  - siblings that shift after a removal count as moved;
  - a moved parent moves its subtree, and every prompt in it counts as moved;
  - only parent-child fit is scored, not sibling coherence;
  - navigation model with linear scan and literature times, not measured on our sidebar (does not distinguish prompts the user knows well from unfamiliar ones);
  - the fixed template becomes infeasible when full (action `full`);
  - scores of old pairs are never revised.
