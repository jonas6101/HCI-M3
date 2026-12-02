# Plan: branch `fold`

**Designing Prompt Trees for Coherent and Fast Navigation** (HCI 2026, Milestone 3).
Deadline: Thursday, 3 December 2026, 23:59 (Zurich). The earlier, larger version (4 trees, 25 and 15
prompt sessions, `src/prompttree` package, dev notebooks) is on branch `implementation`.

## Goal of this branch

The simplest version that meets every requirement of the Milestone 3 instructions:

1. One notebook with the integer program written out, plus two helper files (`utils.py`,
   `visualization.py`).
2. A small case (10 prompts, `session.yaml`) that shows the two design points:
   - the root *Deep learning* gets more than three children; the fourth is **folded** behind "▸ more";
   - a prompt that does not belong to deep learning opens the **second tree**.
3. A detailed English draft of the report (`report/draft_report.md`).

## Formulation

Slot assignment IP (formulation v2 of `implementation`) on a template with R = 2, b = 4, D = 3 and the
**fold rule**: every list shows `visible = 3` items; a slot at position k > 3 costs
`L(4) + L(k − 3)` per level instead of `L(k)` (open the "more" row, then reach the item). The rule
changes only the constants T(s); variables (x, g, z), constraints C1–C9 and the objective are those of
v2. Full statement with sources: `report/draft_report.md`, Sections 2–3.

## Requirements and where they are met

| Instruction (Milestone 3) | Where |
|---|---|
| Variables, parameters, constraints, design space, justification | Notebook §1–3; report §2 |
| Objective, weights, assumptions about users, sources | Notebook §2–3; report §3 |
| Gurobi implementation within the pip license | Notebook §3 (size check) |
| Optimal design applied to the prototype | `export/ip_session.json` (notebook §7) |
| Why it is optimal computationally | Notebook §5 (MIP gap 0; IP vs. the same model without moves) |
| ≥ 2 alternative designs, better or worse | Notebook §5: chronological list, greedy; human-made design once filled in |
| What-if analysis | Notebook §6: re-reads of the folded topic, μ, β |
| Critical examination | Notebook §8; report §4 |
| Deliverables: PDF "UI Optimization" (≤ 3.5 pages of text), notebook, requirements.txt | `deliverables/UIOptimization/`; the PDF is written from `report/draft_report.md` |

## Open items

- Human-made design: a group member fills in `human_design` in `session.yaml` without seeing the IP's
  results (optional third alternative).
- Check Fitts' intercept (`a = 0`) against MacKenzie, Sellen & Buxton (1991).
- Shorten `report/draft_report.md` to 3.5 pages of text for the PDF; add the figures.
- Milestone 4: load `export/ip_session.json` in the prototype.
