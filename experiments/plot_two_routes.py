"""Draw results/two_routes.png from results/two_routes.json.

    uv run --with matplotlib python experiments/plot_two_routes.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
INK, MUTED = "#1f1f1f", "#666666"
ARMS = {"none": ("No sharing", "#a8a8a8"), "steps": ("Today's sharing", "#257de0"),
        "episodes": ("Whole episodes, no label", "#f47230"), "tagged": ("Whole episodes, labelled", "#00b894")}
WORLDS = {"maze": "Maze, sees its position", "fog": "Maze in fog", "steer": "Steering round a block"}
ROWS = ((False, "Copying demonstrations only"), (True, "Copying plus reward learning"))


def main() -> None:
    runs = json.loads((RESULTS / "two_routes.json").read_text())["runs"]
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK})
    fig, axes = plt.subplots(2, 3, figsize=(10, 6), sharey=True)
    for row, (ppo, row_title) in zip(axes, ROWS):
        for ax, (world, title) in zip(row, WORLDS.items()):
            for i, (arm, (_, color)) in enumerate(ARMS.items()):
                vals = [100 * r["sampled"]["success"] for r in runs
                        if (r["variant"], r["arm"], r["ppo"], r["omega"]) == (world, arm, ppo, 0.1)]
                if not vals:
                    ax.text(i, 2, "not run", ha="center", color=MUTED, fontsize=8)
                    continue
                ax.bar(i, np.mean(vals), 0.62, color=color)
                ax.scatter(i + np.linspace(-0.2, 0.2, len(vals)), vals, s=9, color=INK, alpha=0.55, lw=0, zorder=3)
                ax.text(i, max(vals) + 3, f"{np.mean(vals):.0f}%", ha="center", fontsize=10)
            ax.set(xticks=[], xlim=(-0.5, 3.5), ylim=(0, 115), yticks=[0, 50, 100], yticklabels=["0%", "50%", "100%"])
            ax.tick_params(length=0, labelcolor=MUTED)
            ax.grid(axis="y", color="#e6e6e6", lw=0.8)
            ax.set_axisbelow(True)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.spines["bottom"].set_color("#bbbbbb")
            if not ppo:
                ax.set_title(title, fontsize=11, pad=10)
        row[0].set_ylabel(row_title, color=INK, labelpad=10)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c in ARMS.values()]
    fig.legend(handles, [n for n, _ in ARMS.values()], loc="lower center", ncol=4, frameon=False)
    fig.suptitle("How often agents reach the goal when two routes are equally good", fontsize=13, x=0.5, y=0.975)
    fig.text(0.5, 0.915, "Bars are averages; each dot is one of 8 separately trained populations",
             ha="center", color=MUTED)
    fig.subplots_adjust(top=0.83, bottom=0.09, left=0.08, right=0.98, hspace=0.22, wspace=0.08)
    fig.savefig(RESULTS / "two_routes.png", dpi=170)


if __name__ == "__main__":
    main()
