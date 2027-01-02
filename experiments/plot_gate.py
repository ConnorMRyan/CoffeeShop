"""Draw results/gate.png from results/gate.json.

    uv run --with matplotlib python experiments/plot_gate.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
INK, MUTED = "#1f1f1f", "#666666"
ARMS = {"own": ("Own experience only", "#a8a8a8", "o"), "sharing": ("Copy everyone", "#f47230", "s"),
        "trust": ("Earned trust", "#00b894", "^"), "gate": ("Gate", "#257de0", "D")}
WORLDS = {"lead": "One agent is ahead", "relapse": "...and the rest forget halfway", "rooms": "Each is ahead at something",
          "equal": "Nobody is ahead", "scratch": "Everyone starts from nothing", "trap": "One's route is another's trap",
          "liar": "A bad agent joins halfway", "early": "A bad agent from the start"}


def main() -> None:
    runs = json.loads((RESULTS / "gate.json").read_text())["runs"]
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK})
    fig, ax = plt.subplots(figsize=(9, 5.4))
    for y, world in enumerate(WORLDS):
        means = {a: 100 * np.mean([r["curve"] for r in runs if (r["world"], r["arm"]) == (world, a)]) for a in ARMS}
        ax.plot([min(means.values()), max(means.values())], [y, y], color="#dddddd", lw=2, zorder=1)
        for arm, (_, color, marker) in ARMS.items():
            ax.scatter(means[arm], y, s=75, color=color, marker=marker, edgecolor="white", lw=1.2, zorder=4 if arm == "gate" else 3)
        ax.text(104, y, f"{means['gate']:.0f}%", va="center", ha="right", fontsize=10)
    ax.text(104, -0.75, "Gate", ha="right", color=MUTED, fontsize=9)
    ax.set(yticks=range(len(WORLDS)), yticklabels=list(WORLDS.values()), ylim=(len(WORLDS) - 0.5, -1), xlim=(-2, 105),
           xticks=[0, 25, 50, 75, 100], xticklabels=["0%", "25%", "50%", "75%", "100%"])
    ax.tick_params(length=0, labelcolor=INK)
    ax.grid(axis="x", color="#ececec", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    handles = [plt.Line2D([], [], color=c, marker=m, lw=0, ms=8) for _, c, m in ARMS.values()]
    fig.legend(handles, [n for n, _, _ in ARMS.values()], loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Who should agents copy? It depends on who is ahead", fontsize=13, x=0.5, y=0.975)
    fig.text(0.5, 0.905, "How often learners succeed, averaged over training. Each point is the mean of 16 runs", ha="center", color=MUTED)
    fig.subplots_adjust(top=0.88, bottom=0.14, left=0.28, right=0.97)
    fig.savefig(RESULTS / "gate.png", dpi=170)


if __name__ == "__main__":
    main()
