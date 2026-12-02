"""Figures of ui_optimization.ipynb (matplotlib only): sidebar trees, one step in
detail, several methods side by side, curves over the session, and an animation.

Colours are the same in every figure: new prompt / chosen slot orange, moved
prompt green, parent that differs from the ideal tree red, judge fit as blue
shade, folded slot (behind the list's "more" row) light grey with "▸".
"""

from __future__ import annotations

import textwrap
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

from utils import Params, Scores, StepResult, StepState, Template, candidate_scores, valid_free_slots

ORANGE, ORANGE_FILL = "#E8710A", "#FDE3CC"
GREEN, RED, PURPLE = "#1E8E3E", "#C5221F", "#9334E6"
EDGE, GREY, TEXT = "#5F6368", "#9AA0A6", "#202124"
FAINT, FAINT_TEXT = "#C4C8CD", "#AEB3B9"  # empty slots that cannot be filled yet
FOLD_FILL = "#ECEFF1"  # folded slots
FIT_CMAP = plt.get_cmap("Blues")
METHOD_COLORS = {"ideal": TEXT, "ip": ORANGE, "greedy": "#1A73E8", "chronological": GREY, "human": PURPLE}
ACTION_COLORS = {"new_tree": "#1A73E8", "branch": ORANGE, "restructure": GREEN, "full": RED}

BOX_W, BOX_H, EMPTY_W, LEVEL = 0.92, 0.62, 0.5, 0.95
MAX_IPU = 0.95  # at most this many inches per data unit


def _fit_color(fit: float) -> Any:
    return FIT_CMAP(0.08 + 0.42 * float(np.clip(fit, 0, 1)))


def _layout(display: set[str], wide: set[str], narrow: set[str], template: Template) -> dict[str, tuple[float, float]]:
    """Top-down layout: leaves left to right, parents centred over their children."""
    pos: dict[str, tuple[float, float]] = {}
    cursor = 0.0

    def width(s: str) -> float:  # occupied or reserved: 1; candidate: 0.6; other free slot: 0.4
        return EMPTY_W + 0.1 if s in wide else 0.4 if s in narrow else 1.0

    def place(s: str) -> list[str]:
        nonlocal cursor
        y = -(template.slots[s].depth - 1) * LEVEL
        kids = [c for c in template.children(s) if c in display]
        if not kids:
            pos[s] = (cursor + width(s) / 2, y)
            cursor += width(s)
            return [s]
        start, nodes = cursor, []
        for c in kids:
            nodes += place(c)
        if cursor - start < width(s):  # centre the children under a wider parent
            shift = (width(s) - (cursor - start)) / 2
            for v in nodes:
                pos[v] = (pos[v][0] + shift, pos[v][1])
            cursor = start + width(s)
        pos[s] = ((pos[kids[0]][0] + pos[kids[-1]][0]) / 2, y)
        return nodes + [s]

    for r in template.roots:
        if r in display:
            place(r)
            cursor += 0.3  # gap between trees
    return pos


def _prepare(slot_of: dict[str, str], template: Template, show_empty: str, ov: dict[str, Any],
             show_T: bool) -> dict[str, Any]:
    """Which slots to draw, where, and the extent in data units."""
    occupied = set(slot_of.values())
    empties = (set(valid_free_slots(slot_of, template)) if show_empty == "valid"
               else set(template.ids) - occupied if show_empty == "all" else set())
    cands = ov.get("candidates", {})
    empties |= set(cands)
    ghosts = {s for s in ov.get("moved", {}).values() if s not in occupied}
    shown = occupied | empties | ghosts
    for s in list(shown):
        shown |= set(template.slots[s].path)
    reserve = set(ov.get("reserve", ()))  # slots drawn full size even when empty (stable animation)
    display = set(shown)
    for s in reserve:
        display |= set(template.slots[s].path)
    if "roots" in ov:  # only the trees under these root slots
        shown = {s for s in shown if template.slots[s].path[0] in ov["roots"]}
        display = {s for s in display if template.slots[s].path[0] in ov["roots"]}
    narrow = {s for s in display if s not in occupied and s not in reserve and s not in cands}
    pos = _layout(display, set(cands), narrow, template)
    depth_max = max((template.slots[s].depth for s in display), default=1)
    return {"occupied": occupied, "display": shown, "ghosts": ghosts, "cands": cands, "pos": pos,
            "xmax": max((x for x, _ in pos.values()), default=1) + 0.6, "top": BOX_H / 2 + 0.08,
            "bottom": -(depth_max - 1) * LEVEL - BOX_H / 2 - (0.25 if show_T else 0.12)}


def tree_height(slot_of: dict[str, str], template: Template, width: float, show_empty: str = "valid",
                overlay: dict[str, Any] | None = None, show_T: bool = False) -> float:
    """Height [in] a tree needs when drawn ``width`` inches wide (plus title and legend)."""
    pr = _prepare(slot_of, template, show_empty, overlay or {}, show_T)
    return (pr["top"] - pr["bottom"]) * min(width / (pr["xmax"] + 0.1), MAX_IPU) + 0.55


def draw_tree(slot_of: dict[str, str], template: Template, titles: dict[str, str], ax: Any = None,
              show_empty: str = "valid", show_T: bool = False, overlay: dict[str, Any] | None = None,
              title: str | None = None, legend: bool = True) -> Any:
    """Draw the sidebar tree: top-down, root slots side by side, every occupied slot
    as a box with slot id, prompt id and title. Folded slots (behind the list's
    "more" row) are light grey and marked "▸".

    show_empty: "valid" draws the free slots the next prompt could take without
    moving anything, "all" every free slot, "none" none. show_T prints T(s).
    overlay (all optional): new (prompt), child_fit ({prompt: fit}), root_fit,
    candidates ({slot: (score, feasible)}), moved ({prompt: old slot}), wrong (prompts
    with a non-ideal parent), badge ({prompt: text}), reserve (slots kept full size),
    open (free slots that can be filled next; others faint), roots (trees to draw).
    """
    ov = overlay or {}
    if ax is None:
        h = tree_height(slot_of, template, 11.8, show_empty, ov, show_T)
        fig, ax = plt.subplots(figsize=(12, max(h + 0.3, 2.0)))
        fig.subplots_adjust(left=0.01, right=0.99, top=1 - 0.3 / max(h + 0.3, 2.0), bottom=0.01)
    at = {s: p for p, s in slot_of.items()}
    pr = _prepare(slot_of, template, show_empty, ov, show_T)
    occupied, display, ghosts, cands, pos = pr["occupied"], pr["display"], pr["ghosts"], pr["cands"], pr["pos"]
    xmax, top, bottom = pr["xmax"], pr["top"], pr["bottom"]
    moved, child_fit, wrong, new = ov.get("moved", {}), ov.get("child_fit", {}), ov.get("wrong", set()), ov.get("new")

    bb, fig = ax.get_position(), ax.figure
    ax_w_in, ax_h_in = fig.get_figwidth() * bb.width, fig.get_figheight() * bb.height
    ipu = min(ax_w_in / (xmax + 0.1), ax_h_in / (top - bottom), MAX_IPU)
    fontsize = float(np.clip(9.0 * ipu, 4.5, 8.5))
    wrap = max(8, int(BOX_W * ipu * 72 / (0.5 * fontsize)) - 1)
    line = fontsize / 72 / ipu  # one text line in data units

    for s in display:  # edges
        par = template.slots[s].parent
        if par is None or par not in pos:
            continue
        (x0, y0), (x1, y1) = pos[par], pos[s]
        ym = (y0 - BOX_H / 2 + y1 + BOX_H / 2) / 2
        dashed = s not in occupied
        faint = dashed and "open" in ov and s not in ov["open"]
        ax.plot([x0, x0, x1, x1], [y0 - BOX_H / 2, ym, ym, y1 + BOX_H / 2],
                color=FAINT if faint else GREY if dashed else EDGE, lw=0.8,
                ls=(0, (3, 2)) if dashed else "-", zorder=1)

    for s in display:
        x, y = pos[s]
        folded = template.slots[s].folded
        sid = f"▸ {s}" if folded else s
        if s in occupied:
            p = at[s]
            face, edge, lw = (FOLD_FILL if folded else "white"), EDGE, 0.8
            if p in child_fit:
                face = _fit_color(child_fit[p])
            if p == new:
                face, edge, lw = ORANGE_FILL, ORANGE, 2.2
            if p in moved:
                edge, lw = GREEN, 2.2
            ax.add_patch(FancyBboxPatch((x - BOX_W / 2, y - BOX_H / 2), BOX_W, BOX_H,
                                        boxstyle="round,pad=0,rounding_size=0.06", fc=face, ec=edge, lw=lw,
                                        ls=(0, (4, 1.5)) if folded and p != new and p not in moved else "-",
                                        zorder=2))
            body, fs = _fit_text(titles.get(p, ""), wrap, fontsize)
            ax.text(x, y + BOX_H / 2 - 0.04, f"{sid} · {p}", ha="center", va="top", fontsize=fontsize * 0.8,
                    color=EDGE, zorder=3)
            ax.text(x, y + BOX_H / 2 - 0.06 - 1.1 * line, "\n".join(body), ha="center", va="top", fontsize=fs,
                    color=RED if p in wrong else TEXT, fontweight="bold" if p in wrong else "normal",
                    zorder=3, linespacing=1.05)
            if p in child_fit:
                ax.text(x + BOX_W / 2, y - BOX_H / 2 - 0.02, f"{child_fit[p]:.2f}", ha="right", va="top",
                        fontsize=fontsize * 0.85, color="#174EA6", fontweight="bold", zorder=3)
            if p in ov.get("badge", {}):
                ax.text(x + BOX_W / 2 + 0.02, y + BOX_H / 2 + 0.02, ov["badge"][p], ha="left", va="bottom",
                        fontsize=fontsize * 0.85, color=PURPLE, fontweight="bold", zorder=5)
        else:
            full = s in ov.get("reserve", ()) and s not in cands
            w = BOX_W if full else EMPTY_W if s in cands else 0.3
            ec, ls, txt, lw = GREY, (0, (3, 2)), "", 0.8
            blocked = "open" in ov and s not in ov["open"] and s not in ghosts
            if blocked:  # parent or left sibling still empty (C3, C4)
                ec, ls = FAINT, (0, (1, 2))
            if s in ghosts:
                ls, txt = ":", "old"
            if s in cands:
                score, feasible = cands[s]
                ec, lw = (ORANGE, 1.4) if feasible else (GREY, 0.8)
                txt = f"{score:+.2f}" if feasible else "fit<τ"
                if template.slots[s].parent is None and "root_fit" in ov:
                    txt += f"\nroot\n{ov['root_fit']:.2f}"
            ax.add_patch(FancyBboxPatch((x - w / 2, y - BOX_H / 2), w, BOX_H,
                                        boxstyle="round,pad=0,rounding_size=0.06",
                                        fc=FOLD_FILL if folded and full else "none", ec=ec, lw=lw, ls=ls,
                                        zorder=2))
            ax.text(x, y + BOX_H / 2 - 0.04, sid, ha="center", va="top", fontsize=fontsize * 0.7,
                    color=FAINT_TEXT if blocked else GREY, zorder=3,
                    rotation=0 if (s in cands or full) else 90)
            if txt:
                ax.text(x, y - 0.06, txt, ha="center", va="center", fontsize=fontsize * 0.8,
                        color=ORANGE if (s in cands and cands[s][1]) else GREY, zorder=3)
        if show_T:
            ax.text(x, y - BOX_H / 2 - 0.02, f"T={template.T(s):.2f}s", ha="center", va="top",
                    fontsize=fontsize * 0.75, color=GREY, zorder=3)

    for p, old in moved.items():
        if p in slot_of and old in pos and slot_of[p] in pos:
            (x0, y0), (x1, y1) = pos[old], pos[slot_of[p]]
            ax.add_patch(FancyArrowPatch((x0, y0 - BOX_H / 2), (x1 - 0.15, y1 + BOX_H / 2), arrowstyle="-|>",
                                         mutation_scale=12, color=GREEN, lw=1.6,
                                         connectionstyle="arc3,rad=0.35", zorder=4))

    ax.set_xlim(-0.1, -0.1 + ax_w_in / ipu)
    ax.set_ylim(top - ax_h_in / ipu, top)
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=10, loc="left")
    if legend:
        handles = _legend_handles(ov, show_empty != "none" or bool(cands), template, display)
        if handles:
            ax.legend(handles=handles, loc="upper right", fontsize=7, frameon=False, bbox_to_anchor=(xmax, bottom),
                      bbox_transform=ax.transData, ncol=min(len(handles), 3))
    return ax


def _fit_text(title: str, wrap: int, fontsize: float) -> tuple[list[str], float]:
    """Wrap a title into at most 3 lines, shrinking the font for long words."""
    scale = 1.0
    while True:
        width = int(wrap / scale)
        lines = textwrap.wrap(title, width, break_long_words=False)
        if (len(lines) <= 3 and max((len(ln) for ln in lines), default=0) <= width + 2) or scale < 0.7:
            return lines[:3], fontsize * scale
        scale *= 0.9


def _legend_handles(ov: dict[str, Any], empties: bool, template: Template | None = None,
                    display: set[str] | None = None) -> list[Any]:
    h = []
    if ov.get("new"):
        h.append(Patch(fc=ORANGE_FILL, ec=ORANGE, lw=2, label="new prompt (chosen slot)"))
    if ov.get("child_fit"):
        h.append(Patch(fc=_fit_color(1.0), ec=EDGE, label="judge fit of the new prompt as a child (number)"))
    if ov.get("candidates"):
        h.append(Patch(fc="none", ec=ORANGE, ls="--", label="candidate slot: objective change, no moves"))
    elif empties:
        h.append(Patch(fc="none", ec=GREY, ls="--", label="free slot"))
    if template is not None and display and any(template.slots[s].folded for s in display):
        h.append(Patch(fc=FOLD_FILL, ec=EDGE, ls="--", label="▸ folded: behind the list's “more” row"))
    if ov.get("moved"):
        h.append(Line2D([], [], color=GREEN, lw=2, label="moved prompt (arrow: old → new slot)"))
    if ov.get("wrong"):
        h.append(Line2D([], [], color=RED, lw=0, marker="s", label="parent differs from the ideal tree"))
    return h


def objective_line(parts: dict[str, float]) -> str:
    return (f"objective {parts['total']:+.3f} = fit {parts['fit']:.3f} − navigation {-parts['nav']:.3f} "
            f"− moves {-parts['move']:.3f} − restructure {-parts['restructure']:.3f}")


def step_view(state: StepState, scores: Scores, params: Params, result: StepResult, method: str = "ip",
              width: float = 12) -> Any:
    """Three panels: the tree before the step; the judge's scores and the candidate
    slots of the simple rule; the result with its outcome and moves."""
    T, n, titles = state.template, state.new, state.titles
    judge_ov = {"child_fit": {p: scores.a(p, n) for p in state.old},
                "candidates": candidate_scores(state, scores, params), "root_fit": scores.r(n)}
    result_ov = {"new": n, "moved": {p: o for p, o, _ in result.moves}}
    w = width - 0.2
    heights = [tree_height(state.old, T, w, "none"), tree_height(state.old, T, w, "valid", judge_ov),
               tree_height(result.slot_of, T, w, "none", result_ov)]
    total = sum(heights) + 0.5
    fig, axes = plt.subplots(3, 1, figsize=(width, total), gridspec_kw={"height_ratios": heights})
    fig.subplots_adjust(left=0.01, right=0.99, top=1 - 0.05 / total, bottom=0.45 / total, hspace=0.0)
    draw_tree(state.old, T, titles, axes[0], show_empty="none",
              title=f"Step {state.step} · before: {len(state.old)} prompts", legend=False)
    draw_tree(state.old, T, titles, axes[1], show_empty="valid", overlay=judge_ov,
              title=f"Judge: new prompt {n} “{titles.get(n, n)}” · root fit {scores.r(n):.2f} · "
                    "box shade = fit as a child of that prompt")
    head = f"{method} result: {result.action}" + (f" under {result.parent}" if result.action == "branch" else "")
    if result.moves:
        head += " · moved " + ", ".join(f"{p} {o}→{s}" for p, o, s in result.moves)
    draw_tree(result.slot_of, T, titles, axes[2], show_empty="none", overlay=result_ov, title=head)
    if result.parts:
        fig.text(0.01, 0.12 / total, objective_line(result.parts), fontsize=9, family="monospace")
    return fig


def compare_view(trees: dict[str, dict[str, str]], template: Template, titles: dict[str, str],
                 wrong: dict[str, set[str]] | None = None, subtitles: dict[str, str] | None = None,
                 width: float = 12) -> Any:
    """Final trees of several methods, stacked; red titles where the parent
    differs from the ideal tree."""
    heights = [tree_height(t, template, width - 0.2, "none") for t in trees.values()]
    total = sum(heights) + 0.4
    fig, axes = plt.subplots(len(trees), 1, figsize=(width, total), gridspec_kw={"height_ratios": heights})
    fig.subplots_adjust(left=0.01, right=0.99, top=1 - 0.05 / total, bottom=0.35 / total, hspace=0.0)
    for ax, (name, slot_of) in zip(np.atleast_1d(axes), trees.items()):
        sub = (subtitles or {}).get(name, "")
        draw_tree(slot_of, template, titles, ax, show_empty="none",
                  overlay={"wrong": (wrong or {}).get(name, set())},
                  title=f"{name}{' · ' + sub if sub else ''}", legend=False)
    fig.legend(handles=_legend_handles({"wrong": True}, False)
               + [Patch(fc=FOLD_FILL, ec=EDGE, ls="--", label="▸ folded: behind the list's “more” row")],
               loc="lower right", fontsize=8, frameon=False, ncol=2)
    return fig


def plot_over_steps(df: Any, column: str, ax: Any = None, ylabel: str | None = None) -> Any:
    """One line per method over the steps of the session."""
    ax = ax or plt.subplots(figsize=(6, 3.5))[1]
    for method, d in df.groupby("method", sort=False):
        ax.plot(d["step"], d[column], marker="o", ms=3, lw=1.5, label=method, color=METHOD_COLORS.get(method))
    ax.set_xlabel("step")
    ax.set_ylabel(ylabel or column)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, frameon=False)
    return ax


def animate_run(records: list[dict[str, Any]], template: Template, revisits: list[tuple[int, str]] | None = None,
                method: str = "ip", width: float = 12.0, interval: int = 1800, dpi: int = 120) -> Any:
    """Animation of a run: the tree after every step, one tree per row.

    Every slot of the template is drawn in every frame at the same size and place:
    empty ones dashed (faint where the parent or left sibling is still empty),
    folded ones grey with "▸". Orange: the new prompt; green outline and arrow: a
    prompt the IP moved; ↺n: the student re-read that prompt n times so far.
    Show it with ``IPython.display.HTML(animation_html(anim))``.
    """
    from matplotlib.animation import FuncAnimation

    reserve = set(template.ids)
    rows = [{r} for r in template.roots]
    preps = [_prepare({}, template, "all", {"reserve": reserve, "roots": rr}, False) for rr in rows]
    ipu = min((width - 0.2) / (max(p["xmax"] for p in preps) + 0.1), MAX_IPU)
    heights = [(p["top"] - p["bottom"]) * ipu for p in preps]
    head_h, gap, foot_h = 0.62, 0.15, 0.6
    total = head_h + sum(heights) + gap * (len(rows) - 1) + foot_h
    fig = plt.figure(figsize=(width, total), dpi=dpi)
    axes, y = [], total - head_h
    for p, hh in zip(preps, heights):
        y -= hh
        axes.append(fig.add_axes((0.1 / width, y / total, (p["xmax"] + 0.1) * ipu / width, hh / total)))
        y -= gap
    head = fig.text(0.01, 1 - 0.1 / total, "", fontsize=11, fontweight="bold", va="top", color=TEXT)
    what = fig.text(0.01, 1 - 0.36 / total, "", fontsize=10, va="top")
    foot = fig.text(0.01, 0.08 / total, "", fontsize=8.5, family="monospace", color=EDGE)
    fig.legend(handles=[Patch(fc=ORANGE_FILL, ec=ORANGE, lw=2, label="new prompt"),
                        Line2D([], [], color=GREEN, lw=2, label="moved by the IP"),
                        Line2D([], [], color=PURPLE, lw=0, marker="$↺$", ms=9, label="re-read n times"),
                        Patch(fc=FOLD_FILL, ec=EDGE, ls="--", label="▸ folded (behind “more”)"),
                        Patch(fc="none", ec=GREY, ls="--", label="empty, can be filled next"),
                        Patch(fc="none", ec=FAINT, ls=":", label="empty, parent or left sibling empty")],
               loc="lower left", bbox_to_anchor=(0.0, 0.26 / total), fontsize=8, frameon=False, ncol=6,
               handlelength=1.6, columnspacing=1.0)
    rev_at: dict[int, list[str]] = {}
    for t, p in revisits or []:
        rev_at.setdefault(t, []).append(p)

    def frame(i: int) -> list[Any]:
        r = records[i]
        n, a, slot_of = r["new_prompt"], r["action"], r["slot_of"]
        moved = {p: o for p, o, _ in r["moves"]}
        badge = {p: f"↺{int(f - 1)}" for p, f in r["f"].items() if f > 1 and p in slot_of}
        free = set(valid_free_slots(slot_of, template))
        for ax, rr in zip(axes, rows):
            ax.clear()
            draw_tree(slot_of, template, r["titles"], ax, show_empty="all", legend=False,
                      overlay={"new": n, "moved": moved, "badge": badge, "reserve": reserve, "open": free,
                               "roots": rr})
        head.set_text(f"{method} · step {r['step']}/{len(records)} · new prompt {n} “{r['titles'].get(n, n)}”")
        if a == "full":
            txt = "full: no valid slot left, the prompt is not placed"
        else:
            where = f"in {slot_of[n]}" + (" (folded)" if template.slots[slot_of[n]].folded else "") + \
                    (f" under {r['parent']}" if r["parent"] else " (root)")
            txt = {"new_tree": f"new tree: {n} opens a topic {where}", "branch": f"branch: {n} goes {where}",
                   "restructure": f"restructure: {n} goes {where}; moved "
                                  + ", ".join(f"{p} {o} → {s}" for p, o, s in r["moves"])}[a]
        if rev_at.get(r["step"]):
            txt += f"   ·   before this step the student re-read {', '.join(rev_at[r['step']])}"
        what.set_text(txt)
        what.set_color(ACTION_COLORS.get(a, TEXT))
        foot.set_text(objective_line(r["parts"]))
        return []

    anim = FuncAnimation(fig, frame, frames=len(records), interval=interval, repeat=False)
    plt.close(fig)
    return anim


def animation_html(anim: Any) -> str:
    """The animation as an HTML player whose frames scale to the cell width."""
    html = anim.to_jshtml(default_mode="once")
    return html.replace('<img id="_anim_img', '<img style="max-width:100%;height:auto" id="_anim_img', 1)
