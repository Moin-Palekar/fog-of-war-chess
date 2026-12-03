"""Figures for the final report. Every number is copied from JOURNAL.md (results entries).

Usage: python jepa/make_figures.py --out report/figures
Writes PNG and PDF versions of four figures.
"""
from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

JEPA = "#257de0"     # categorical slot 1 (blue)
NONE = "#f47230"     # categorical slot 2 (orange)
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "text.color": TEXT, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.dpi": 200,
})


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"))
    plt.close(fig)


def progression(out):
    """Bot rating of each entry (seed 2, 3,000 games against three reference bots)."""
    stages = ["entry-2\nbaseline", "entry-3\n+ planning", "entry-4\n+ DAgger r1", "96 ch\n(r1)", "entry-5\n+ DAgger r2"]
    elo = [1295, 1330, 1396, 1421, 1441]
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    x = range(len(stages))
    ax.plot(x, elo, color=JEPA, linewidth=2, marker="o", markersize=7,
            markeredgecolor="white", markeredgewidth=2, zorder=3)
    ax.errorbar([4], [1441], yerr=[[1441 - 1422], [1459 - 1441]], color=JEPA, capsize=3, linewidth=1, zorder=2)
    for i, v in enumerate(elo):
        dx, ha = ((-10, "right") if i == len(elo) - 1 else (0, "center"))
        ax.annotate(f"{v}", (i, v), textcoords="offset points", xytext=(dx, 9 if dx == 0 else -3), ha=ha, fontsize=8)
    ax.set_xticks(list(x), stages, fontsize=8)
    ax.set_ylabel("Elo vs reference bots")
    ax.set_ylim(1260, 1490)
    ax.grid(axis="x", visible=False)
    save(fig, out, "fig1_progression")


def jepa_edge(out):
    """Head-to-head Elo of JEPA over the same model without JEPA, with bootstrap 95% intervals."""
    stages = ["64 ch, DAgger r1", "96 ch, DAgger r1", "96 ch, DAgger r2"]
    edge = [10, 14, 20]
    lo = [3, 7, 13]
    hi = [18, 21, 27]
    fig, ax = plt.subplots(figsize=(4.0, 2.4))
    x = range(len(stages))
    ax.errorbar(x, edge, yerr=[[e - l for e, l in zip(edge, lo)], [h - e for e, h in zip(edge, hi)]],
                fmt="o", color=JEPA, markersize=7, markeredgecolor="white", markeredgewidth=2,
                capsize=4, linewidth=1.2)
    for i, v in enumerate(edge):
        ax.annotate(f"+{v}", (i, v), textcoords="offset points", xytext=(12, -3), fontsize=8)
    ax.axhline(0, color=TEXT2, linewidth=0.8)
    ax.set_xticks(list(x), stages, fontsize=8)
    ax.set_xlim(-0.5, 2.6)
    ax.set_ylim(-3, 32)
    ax.set_ylabel("JEPA minus no-JEPA (Elo)")
    ax.grid(axis="x", visible=False)
    save(fig, out, "fig2_jepa_edge")


def move_awareness(out):
    """After-move change and value spread across candidate moves, 11,296 fresh positions."""
    rounds = ["DAgger r1", "DAgger r2"]
    change = {"JEPA": [0.070, 0.069], "no JEPA": [0.007, 0.003]}
    spread = {"JEPA": [0.054, 0.059], "no JEPA": [0.002, 0.000]}
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.4))
    w = 0.36
    for ax, data, title in ((axes[0], change, "After-move change"), (axes[1], spread, "Value spread across moves")):
        for j, (name, color) in enumerate((("JEPA", JEPA), ("no JEPA", NONE))):
            xs = [i + (j - 0.5) * (w + 0.02) for i in range(2)]
            ax.bar(xs, data[name], width=w, color=color, label=name)
            for xv, v in zip(xs, data[name]):
                ax.annotate(f"{v:.3f}", (xv, v), textcoords="offset points", xytext=(0, 3),
                            ha="center", fontsize=7, color=TEXT2)
        ax.set_xticks([0, 1], rounds)
        ax.set_title(title, fontsize=9)
        ax.grid(axis="x", visible=False)
    axes[1].axhline(0.087, color=TEXT2, linewidth=1, linestyle="--")
    axes[1].annotate("true spread 0.087", (1.45, 0.087), textcoords="offset points", xytext=(0, 3),
                     ha="right", fontsize=7, color=TEXT2)
    axes[0].set_ylim(0, 0.085)
    axes[1].set_ylim(0, 0.1)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    save(fig, out, "fig3_move_awareness")


def losses(out):
    """Entry-5's 177 losses to bot:guess-sf-16x1000 (1,000 games), by the agent's last move."""
    kinds = ["king already attacked\nby a hidden piece", "king moved into\na hidden attack",
             "last move exposed king\nto a hidden piece", "attacker was visible"]
    counts = [88, 81, 8, 0]
    fig, ax = plt.subplots(figsize=(4.4, 2.0))
    y = list(range(len(kinds)))[::-1]
    ax.barh(y, counts, height=0.55, color=JEPA)
    for yi, c in zip(y, counts):
        ax.annotate(f"{c}", (c, yi), textcoords="offset points", xytext=(4, -3), fontsize=8)
    ax.set_yticks(y, kinds, fontsize=8)
    ax.set_xlabel("losses (of 177)")
    ax.set_xlim(0, 100)
    ax.grid(axis="y", visible=False)
    save(fig, out, "fig4_losses")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="report/figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    progression(a.out)
    jepa_edge(a.out)
    move_awareness(a.out)
    losses(a.out)
    print("wrote figures to", a.out)


if __name__ == "__main__":
    main()
