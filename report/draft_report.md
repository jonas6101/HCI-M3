# Designing Prompt Trees for Coherent and Fast Navigation

**HCI 2026 · Group 19 · Milestone 3: UI Optimization** — draft of the PDF "UI Optimization"

> **Note for the group.** This draft is deliberately detailed. For the PDF (at most 3.5 pages of text,
> figures excluded) shorten Sections 2–4 to about one page each and keep the tables. Every number below
> was produced by `deliverables/UIOptimization/ui_optimization.ipynb` (oracle judge, parameters of
> Section 2.3); re-run the notebook and update the numbers if anything changes.

---

## 1. Overview of the task

**The design decision.** While studying, a student sends many prompts to an LLM. In chat interfaces they
end up as a flat, chronological list, and finding an earlier answer again means scrolling and re-reading.
Our prototype instead arranges the prompts as a **tree in the sidebar**: broad questions on top,
follow-ups underneath. Which prompt goes where is the design decision we optimise. It has to be decided
again every time a new prompt arrives, and it is not obvious: a broad question often arrives *after* its
follow-ups, the sidebar has little space, and the tree should not reshuffle under the student's eyes.

**Design variables.** For every prompt, the slot it occupies in a fixed sidebar template of two trees,
four child slots per node and depth three (42 slots). Every list shows at most three items; a fourth child
is **folded** behind a "▸ more" row.

**Objective.** Maximise the semantic fit of all parent–child pairs (scored by a judge), minus the
expected time to navigate to the prompts the student uses (reading, deciding and pointing, from the Model
Human Processor and Fitts' law), minus the cost of moving prompts the student has already learned, minus a
one-time cost of any restructure. One integer program (Gurobi) is solved per arriving prompt.

**Results.** In a scripted 10-prompt study session the IP places every prompt under its intended parent,
repairs the tree when a broad question arrives late, folds the fourth topic, unfolds it again once the
student keeps returning to it, and opens a second tree for an unrelated question. The simple rule "best
free slot, never move anything" (greedy) cannot repair the late parent, runs out of root slots and leaves
the two last prompts unplaced; a chronological list puts 8 of 10 prompts under the wrong parent.

---

## 2. Definition of variables and constraints

### 2.1 The problem in words

We **assign items to slots**, like the course's menu example assigns commands to menu slots. The
difference is that the value of a slot depends on which prompt sits in its *parent* slot: whether a
follow-up "fits" depends on the question above it. Placements therefore interact, which makes this a
quadratic assignment problem (W8-1, p. 44–45). Each time a new prompt arrives, the IP re-decides the slot of
*every* prompt so far; earlier prompts may move, at a cost.

**Design space.** The sidebar template is a fixed tree of slots: $R = 2$ root slots (two trees), $b = 4$
child slots under every slot, depth $D = 3$, i.e. $2 + 8 + 32 = 42$ slots, all empty at the start of a
session. Every slot holds at most one prompt, shown by its short title. A design is an assignment of all
prompts so far to slots that forms a valid tree: no prompt sits under an empty slot, and every list fills
from the top without gaps. Because the template itself is a tree, depth and acyclicity are guaranteed by
construction.

**Fold rule.** Every list shows at most three items; the fourth child of a node sits behind a "▸ more"
row. This is not a constraint: folded slots are ordinary slots whose navigation time includes the extra
click (Section 3.2). The same rule would fold a third tree at the root level.

**Why this design space.** A sidebar has little room, so the template is small and fixed. Shallow, broad
hierarchies are searched faster than deep ones (Larson & Czerwinski 1998), so we use depth three. Showing
three items per list and folding the rest follows split menus (Sears & Shneiderman 1994): often-used items
stay visible, rarely used ones move behind "more". Three visible items per list also stay within the
"pure" short-term memory capacity of 3 ± 1 chunks (W9-1, p. 68; a supporting argument only).

### 2.2 Sets

| Symbol | Meaning |
|---|---|
| $P$ | prompts asked so far (at the current step) |
| $n \in P$ | the new prompt |
| $P_{old} = P \setminus \{n\}$ | prompts already in the tree |
| $S$, $S_R \subset S$ | slots of the template; root slots |
| $\mathrm{parent}(s)$, $\mathrm{prev}(s)$, $k(s)$ | parent slot, previous sibling, position in its list (1 = top) |
| $\mathrm{path}(s)$ | slots from the root down to $s$ |
| $s^0_p$ | slot of old prompt $p$ after the previous step |

### 2.3 Parameters

| Symbol | Value | Meaning | Justification and source |
|---|---|---|---|
| $R, b, D$ | 2, 4, 3 | root slots, child slots per slot, depth | Sidebar space; shallow, broad hierarchies (Larson & Czerwinski 1998). |
| visible | 3 | items a list shows before folding | Split menus (Sears & Shneiderman 1994); STM capacity 3 ± 1 (W9-1, p. 68). |
| $t_r$ | 0.25 s per label | read one label | Reading rate ≈ 680 words/min, i.e. 88 ms per word (fixation ≈ 230 ms, saccade ≈ 30 ms; W9-1, p. 36). Titles have about 2.9 words. |
| $\tau_C$ | 0.07 s per level | decide "this is the branch" | Cognitive-processor cycle of the Model Human Processor, 70 ms [25–170] (Card, Moran & Newell 1983; W9-2, p. 15). |
| $a$, $b_F$ | 0 s, 0.22 s/bit | Fitts' law intercept and slope | Mouse pointing throughput IP ≈ 4.5 bits/s (MacKenzie, Sellen & Buxton 1991; W9-2, p. 37–39), so $b_F = 1/IP$. $a = 0$ is a simplification. |
| $f_p$ | $1 +$ revisits of $p$ | how often the student has opened $p$ | Frequency-based placement (Sears & Shneiderman 1994). Normalised, $\pi_p = f_p / \sum_q f_q$ is the access probability $p_i$ of the course's $T = \sum_i p_i t_i$ (W8-1, p. 36). |
| $w_p$ | $= f_p$ | weight of moving $p$ | The place of a prompt is learned by opening it: long-term memory is "slow-write" and built on experience (W9-1, p. 69), while working memory of where it sat decays within 7–73 s (W9-1, p. 68), shorter than the time between two prompts. Moving an often-opened prompt therefore breaks more learned spatial memory (Findlater & Gajos 2009; Gajos et al. 2008). |
| $d(s, s^0)$ | 0, $\lvert k(s) - k(s^0)\rvert / n$, or 1 | distance of a move | The familiarity objective of the course's keyboard example measures the distance to the old key (W8-2, p. 14). 0 for the same slot; inside the same list of length $n$ ($R$ for roots, $b$ otherwise) the change of position divided by $n$; 1 under another parent, because the learned path is then wrong. |
| $a_{pq} \in [0,1]$ | judge score, rescaled $(\text{score} - 1)/4$ | fit of prompt $q$ as a child of prompt $p$; $a_{pp} = 0$ | Oracle judge derived from our ideal tree: 5 ideal parent, 4 ideal ancestor, 3 same tree, 1 otherwise. |
| $r_q \in [0,1]$ | judge score, rescaled | fit of $q$ as the root of a tree | Oracle: 5 for an ideal root, 2 otherwise. |
| $\tau$ | 0.25 | minimum child–parent fit | A child must at least loosely relate to its parent (score ≥ 2). |
| $\alpha, \beta, \mu, F$ | 1, 0.25 s⁻¹, 0.3, 0.2 | objective weights | Section 3.3. |

### 2.4 Decision variables

| Variable | Domain | Meaning |
|---|---|---|
| $x_{ps}$ | $\{0, 1\}$ | 1 if prompt $p$ sits in slot $s$. The vector $x$ is the design, as $x_{ik}$ in the course's menu example (W8-1, p. 32). |
| $g_s$ | $[0, 1]$ | fit of the edge from $\mathrm{parent}(s)$ into $s$. An auxiliary variable that linearises the pairwise fit. |
| $z$ | $\{0, 1\}$ | 1 if at least one old prompt moved in this step (a restructure). |

Only $x$ is a choice. $g$ and $z$ follow from $x$; they exist because the fit of a slot is a product of two
decisions (which prompt sits in the slot, which in its parent), and an integer program must be linear.

### 2.5 Constraints

**Valid tree.**

| ID | Constraint | For all | Meaning and justification |
|---|---|---|---|
| C1 | $\sum_{s} x_{ps} = 1$ | $p \in P$ | Every prompt sits in exactly one slot (as "each command assigned to one slot", W8-1, p. 33). |
| C2 | $\sum_{p} x_{ps} \le 1$ | $s \in S$ | At most one prompt per slot; "≤" because there are more slots than prompts. |
| C3 | $\sum_{p} x_{ps} \le \sum_{p} x_{p,\mathrm{parent}(s)}$ | $s \notin S_R$ | No slot under an empty slot: the tree stays connected. |
| C4 | $\sum_{p} x_{ps} \le \sum_{p} x_{p,\mathrm{prev}(s)}$ | $s$ with $k(s) > 1$ | Lists fill from the top without gaps (a list in the UI has no empty rows); also removes symmetric solutions. |

**Semantic fit (pairwise, linearised).**

| ID | Constraint | For all | Meaning |
|---|---|---|---|
| C5 | $g_s \le \sum_{p} a_{pq}\, x_{p,\mathrm{parent}(s)} + 1 - x_{qs}$ | $s \notin S_R$, $q \in P$ | If $q$ sits in $s$, $g_s$ is at most the fit of $q$ under the prompt in the parent slot; if not, the $+1$ makes the constraint slack. |
| C6 | $g_s \le r_q + 1 - x_{qs}$ | $s \in S_R$, $q \in P$ | The same for root slots, with the root fit. |
| C7 | $g_s \le \sum_{q} x_{qs}$ | $s \in S$ | An empty slot earns no fit. |
| C8 | $g_s \ge \tau \sum_{q} x_{qs}$ | $s \notin S_R$ | An occupied child slot needs a fit of at least $\tau$: a child that does not fit its parent is forbidden. |

C5–C7 replace the product "prompt in the parent slot × prompt in the slot" by upper bounds on $g_s$. Since
the objective maximises $g_s$ with $\alpha > 0$, $g_s$ rises to the lowest bound, which is exactly the fit
of the prompt in $s$ under the prompt in its parent. The linearisation is therefore exact.

**Stability.**

| ID | Constraint | For all | Meaning |
|---|---|---|---|
| C9 | $1 - x_{p, s^0_p} \le z$ | $p \in P_{old}$ | If any old prompt leaves its slot, $z = 1$ (the objective pushes $z$ to 0 otherwise). |

**The simple rule.** Adding $x_{p, s^0_p} = 1$ for all $p \in P_{old}$ keeps every earlier prompt where it
is, so only the new prompt is placed. This is the greedy baseline "best option everywhere"; a loop over the
free slots finds the same optimum. Allowing moves couples the decisions, which is why the problem needs an
integer program (the instructions' rule of thumb).

**Size.** $42\,\lvert P\rvert + 43$ variables and $44\,\lvert P\rvert + 194$ constraints; at most 463 variables
and 634 constraints in the case, far within the pip license (2,000 / 2,000). Every step is solved to
optimality (MIP gap 0) in well under a second.

---

## 3. Definition of the objective function

### 3.1 Objective (maximise)

$$
\underbrace{\alpha \sum_{s \in S} g_s}_{\text{(1) fit}}
\;-\; \underbrace{\beta \sum_{p \in P} f_p \sum_{s \in S} T(s)\, x_{ps}}_{\text{(2) navigation time}}
\;-\; \underbrace{\mu \sum_{p \in P_{old}} w_p \sum_{s \in S} d(s, s^0_p)\, x_{ps}}_{\text{(3) familiarity}}
\;-\; \underbrace{F\, z}_{\text{(4) restructure}}
$$

1. **Fit: the tree makes sense.** The sum over occupied slots of how well the prompt fits under the prompt
   in its parent slot (root slots: how well it opens a topic). This is the course's quadratic assignment
   term "similar items close together", $\sum s_{ij} d_{kl} x_{ik} x_{jl}$ (W8-1, p. 44–45), restricted to
   parent–child pairs, and the "intuitiveness" objective of the keyboard example (W8-2, p. 13).
2. **Navigation time: used prompts are fast to reach.** The expected time to find the prompts again,
   weighted by how often each is used: the course's average selection time $T = \sum_i p_i t_i$ (W8-1,
   p. 36) with $t_i = T(\text{slot})$ from Section 3.2, scaled by the number of visits.
3. **Familiarity: do not move what the student knows.** Every moved prompt costs its exposure times the
   distance it moves: the keyboard's familiarity objective $\sum_i p_i\, d_{k\mathcal{A}(i)}\, x_{ik}$ —
   frequent characters stay close to where they were (W8-2, p. 14). Because $d(s^0_p, s^0_p) = 0$, the
   term is zero when nothing moves.
4. **Restructure: any visible change has a price.** A one-time cost per step in which anything moves.

All four terms are linear in $x$, because $T(s)$ and $d$ are constants of the slots.

**Why the problem is not trivial.** The terms pull in different directions: fit pulls follow-ups deep under
their parents; navigation time pulls used prompts up and into the visible part of a list; familiarity and
the restructure cost keep the tree as it is. A rule that only places the new prompt cannot resolve this; in
the case it is beaten in two steps (Section 4).

### 3.2 Navigation time: the user model

To reach the prompt in slot $s$ the student goes down $\mathrm{path}(s)$. At every level they

- **read** the labels from the top down to position $k$, one after the other ($k \cdot t_r$; a linear scan
  fits the unfamiliar labels of a fresh session, Cockburn et al. 2007),
- **decide** once that this is the right branch (one cognitive cycle $\tau_C$ of the Model Human Processor),
- **point** at row $k$ and click (Fitts' law). All rows have the same height $h$ and the target lies $k$
  rows below the previous click, so $D = k\,h$, $W = h$ and the index of difficulty $\log_2(2D/W + 1)$ is
  $\log_2(2k + 1)$, as in the course's menu example $t_k = a + b \log_2(2D_k/W_k + 1)$ (W8-1, p. 24, 36).

$$
L(k) = \tau_C + a + t_r\,k + b_F \log_2(2k + 1)
$$

A **folded** item (position $k > 3$) first needs the "▸ more" row, which is row 4, and then its own row among
the folded items:

$$
\ell(k) = \begin{cases} L(k) & k \le 3 \\ L(4) + L(k - 3) & k > 3 \end{cases}
\qquad\qquad
T(s) = \sum_{s' \in \mathrm{path}(s)} \ell\big(k(s')\big)
$$

| Position $k$ in a list | 1 | 2 | 3 | 4 (folded) |
|---|---|---|---|---|
| Time for this level [s] | 0.67 | 1.08 | 1.44 | 2.44 |

Examples: $T(S1) = 0.67$ s, $T(S1.3) = 2.11$ s, $T(S1.4) = 3.10$ s (folded), $T(S1.3.1) = 2.78$ s. A folded
item costs one second more than the third item of the same list. This is the trade-off the IP weighs when
it decides which child to fold.

### 3.3 Weights

Combining several objectives as a weighted sum requires a common unit (Marler & Arora 2004). We express every
term in **judge steps**: one step of the 1–5 fit scale is 0.25.

| Weight | Value | Justification |
|---|---|---|
| $\alpha$ | 1.0 | Reference unit. |
| $\beta$ | 0.25 per second | One level at the median position ($k = 2$, 1.08 s) costs $0.25 \times 1.08 = 0.27$, about one judge step. Fit decides where a prompt belongs; navigation time breaks ties and pulls used prompts up. |
| $\mu$ | 0.3 | Spatial instability is costly in adaptive interfaces (Findlater & Gajos 2009; Gajos et al. 2008). Moving a never-re-read prompt to another parent costs 0.3, slightly more than one judge step; a prompt re-read twice ($w = 3$) costs 0.9. A reorder inside a list of four costs at most 3/4 of that. |
| $F$ | 0.2 | The first visible change is the one users notice most; added once per restructure. |

**What the values imply (arithmetic).** Repairing a follow-up that sits as a root (fit 0.25) by moving it
under its newly arrived parent (fit 1.0) gains 0.75 in fit, costs about 0.17 in navigation (one level
deeper) and 0.5 in moving (0.3 + 0.2): worth it. When a follow-up of a folded topic arrives (as at step 8), unfolding the topic (weight $f$) by swapping it
with a never-re-read sibling saves about $0.25 \times 1.0\,\text{s} \times f$ in navigation and costs
$0.3 \times (f + 1)/4 + 0.2$ in moving: worth it from $f = 2$, i.e. after one re-read. All weights are varied
in the what-if analysis.

### 3.4 Assumptions about user behaviour and models used

- Reading, decision and pointing times are literature values (W9; Card, Moran & Newell 1983; MacKenzie et
  al. 1991), not measured on our sidebar; $a = 0$ is a simplification.
- Revisits are scripted in the case; in the prototype they come from the click log.
- **Judge.** The fit scores come from an oracle derived from our hand-made ideal tree, so the results show
  what the IP does with a perfect judge. A language model can provide the same 1–5 scores (the instructions
  allow LLM estimates of human judgment, cited); the IP does not change.

---

## 4. Analysis of the resulting designs

### 4.1 The case

A student prepares for a deep-learning exam and asks ten questions, one of them for a history course.

| Step | Prompt | Intended outcome |
|---|---|---|
| 1 | q01 Backpropagation | new tree (its broad parent is not there yet) |
| 2 | q02 Deep learning | **restructure**: q01 belongs under it |
| 3 | q03 Optimizers (Adam) | branch |
| 4 | q04 Chain rule, step by step | branch (depth 3) |
| 5 | q05 Overfitting | branch: the visible part of the list is full |
| 6 | q06 Activation functions | branch, **folded** (fourth child) |
| 7 | q07 Learning rate for Adam | branch |
| 8 | q08 Vanishing gradients (q06 re-read twice before) | **restructure**: unfold the re-read topic |
| 9 | q09 French Revolution | **new tree**: not about deep learning |
| 10 | q10 Revolution and Europe | branch in the second tree |

### 4.2 The optimal design

The IP takes the intended outcome in all ten steps. Final tree (figure: notebook Section 7):

```
S1  Deep learning
├─ S1.1  Backpropagation
│   └─ S1.1.1  Chain rule, step by step
├─ S1.2  Optimizers (Adam)
│   └─ S1.2.1  Learning rate for Adam
├─ S1.3  Activation functions            (re-read twice)
│   └─ S1.3.1  Vanishing gradients
└─ ▸ more
    └─ S1.4  Overfitting                  (folded)
S2  French Revolution
└─ S2.1  Revolution and Europe
```

- **Step 2.** Restructure: 2.00 fit − 0.50 navigation − 0.30 move − 0.20 restructure = **0.998**; opening a
  second tree instead (what greedy does) gives 0.813.
- **Step 6.** *Activation functions* is the fourth child of *Deep learning* and goes to the folded slot S1.4.
- **Step 8.** After two re-reads of *Activation functions* and a follow-up about it, the IP swaps it with
  *Overfitting* (never re-read): **2.405** against 2.157 for greedy, which can only put the follow-up under
  the folded topic.
- **Step 9.** *French Revolution* fits under no deep-learning prompt (fit below $\tau$), so it opens S2.

**Why it is optimal in a computational sense.** Every step is solved to optimality (MIP gap 0). Greedy is
the same model with the earlier prompts fixed, a restriction, so from the same state the IP's objective is
never lower; the smallest difference over all steps is 0.000, and the IP is strictly better in steps 2
(+0.19) and 8 (+0.25). Optimality is per step: the IP is myopic, as the prototype must place each prompt
when it arrives.

### 4.3 Alternative designs

| Method | Objective (sum over steps) | Parent accuracy | Same-tree F1 | Nav time [s] | Folded | Moved | Unplaced | Intended outcome |
|---|---|---|---|---|---|---|---|---|
| Chronological list | 5.4 | 0.20 | 0.57 | 26.2 | 2 | 0 | 0 | 7 / 10 |
| Greedy (best free slot, no moves) | 19.0 | 0.70 | 0.71 | 20.2* | 0 | 0 | 2 | 6 / 10 |
| **IP** | **25.1** | **1.00** | **1.00** | 23.2 | 1 | 3 | 0 | **10 / 10** |

\*over the 8 prompts greedy could place. Parent accuracy and same-tree F1 compare with the ideal tree.

- **Chronological list** (the status quo of chat sidebars, a simple baseline): fills slots breadth-first
  without looking at content. *Deep learning* becomes the second root and the history questions end up
  under deep-learning prompts; 8 of 10 prompts have a wrong parent and it has the highest navigation time.
  It is worse in every respect except that it never moves anything.
- **Greedy** ("best option everywhere"): every new prompt in its best free slot, nothing ever moves. At step
  2 *Backpropagation* stays a separate root, so both root slots are used by deep learning; at steps 9–10
  the history questions find no valid slot and are not placed. It also cannot unfold the re-read topic at
  step 8. It is worse than the IP wherever an earlier decision has to be revised.
- **Human-made design** (to be added): a group member places each prompt as it arrives, without seeing the
  IP's results (`human_design` in `session.yaml`); the notebook adds it to the table automatically.

### 4.4 What-if analysis

- **How often must a folded topic be re-read?** Without a re-read, *Activation functions* stays folded when
  its follow-up arrives at step 8; one re-read is enough for the IP to unfold it. This matches the
  arithmetic of Section 3.3.
- **Cost of moving $\mu$** (0.1 … 1.0). Up to $\mu = 0.3$ the IP repairs the late parent at step 2. From
  $\mu = 0.5$ on it waits: *Backpropagation* stays a root until step 9, when the history question needs a
  root slot, and is moved under *Deep learning* then. Every prompt ends under its ideal parent for every
  $\mu$ in the grid: $\mu$ decides *when* the tree is repaired, not whether.
- **Weight of navigation time $\beta$** (0.05 … 1.0). For $\beta \le 0.1$ the unfold at step 8 is not worth
  its cost. With $\beta \ge 0.5$ navigation outweighs fit: at $\beta = 0.5$ *Activation functions* opens the
  second tree at step 6 (a root is faster to reach than a folded slot), and five prompts move at step 9 to
  make room for the history question; at $\beta = 1.0$ the IP restructures at steps 8 and 9 (11 moves in
  total) and ends with one prompt under a wrong parent (parent accuracy 0.90). The default $\beta = 0.25$
  sits where navigation time still only reorders and folds, without overriding the semantic structure.

### 4.5 Critical examination

- **Judge.** Parent accuracy 1.00 is partly circular: the oracle scores are derived from the same ideal tree
  we evaluate against. It shows that the model and the solver recover the tree from correct scores, not that
  the scores are right. An LLM judge, and noise on the scores, would test robustness.
- **User model.** The times are literature values, not fitted to our sidebar; Fitts' intercept is set to 0;
  learning (labels become familiar and faster to recognise, Cockburn et al. 2007) and errors are not
  modelled. With real users, the prototype's click log gives revisit frequencies $f_p$ and lookup times to
  fit $t_r$, $\tau_C$, $a$ and $b_F$.
- **Weights.** $\beta$, $\mu$ and $F$ are calibrated to the judge step, not to user data. The what-if analysis
  shows that the structure is stable for $\mu$ and for $\beta \le 0.25$, and that a high navigation weight
  makes the tree reshuffle.
- **Myopic optimisation.** Each step is optimised without knowing future prompts; a late repair (as for
  large $\mu$) can need more moves than an early one.
- **Template.** Two trees; a third unrelated subject would need a third root slot. The same fold rule would
  show it behind "more" at the root level, at the price of a larger model (with 63 slots the pip license allows
  about 26 prompts).
- **Subtree moves.** A prompt that moves takes its children along; they change slot although their parent
  prompt is unchanged, and are counted as moved, which overstates the cost of such moves.

---

## Figures for the PDF and the blog

From the notebook: the slot template with T(s) (§1), the step views of steps 2, 6, 8 and 9 (§4), the
animation (§4, blog), the final trees of all methods side by side (§5), the what-if tables (§6), the final
IP tree (§7).

## References

Lecture slides, HCI 2026, ETH Zürich:
- W8-1: C. Holz, *Computational Design* (5 Nov 2026).
- W8-2: L. Schütz & C. Holz, *Computational Design II* (6 Nov 2026).
- W9-1: C. Holz, *User modeling: perception, cognition, and motor actions* (12 Nov 2026).
- W9-2: L. Schütz & C. Holz, *User modeling: Motor actions* (13 Nov 2026).

Literature:
- Card, S. K., Moran, T. P. & Newell, A. (1983). *The Psychology of Human-Computer Interaction.* Lawrence Erlbaum.
- Cockburn, A., Gutwin, C. & Greenberg, S. (2007). A predictive model of menu performance. *Proc. CHI 2007*, 627–636.
- Findlater, L. & Gajos, K. Z. (2009). Design space and evaluation challenges of adaptive graphical user interfaces. *AI Magazine* 30(4).
- Gajos, K. Z., Everitt, K., Tan, D. S., Czerwinski, M. & Weld, D. S. (2008). Predictability and accuracy in adaptive user interfaces. *Proc. CHI 2008.*
- Larson, K. & Czerwinski, M. (1998). Web page design: implications of memory, structure and scent for information retrieval. *Proc. CHI 1998.*
- MacKenzie, I. S., Sellen, A. & Buxton, W. (1991). A comparison of input devices in elemental pointing and dragging tasks. *Proc. CHI 1991.*
- Marler, R. T. & Arora, J. S. (2004). Survey of multi-objective optimization methods for engineering. *Structural and Multidisciplinary Optimization* 26, 369–395.
- Sears, A. & Shneiderman, B. (1994). Split menus: effectively using selection frequency to organize menus. *ACM TOCHI* 1(1), 27–51.

Tools: Gurobi Optimizer 14.0 (pip package, size-limited license); Python with numpy, pandas, matplotlib.
