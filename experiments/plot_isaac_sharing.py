"""Draw results/isaac_sharing.png from results/isaac_sharing.json.

    uv run --with matplotlib python experiments/plot_isaac_sharing.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
INK, MUTED = "#1f1f1f", "#666666"
ARMS = {"trust": ("One trusted peer", "#00b894"), "gate": ("Whoever is ahead\nat a skill", "#257de0"),
        "self": ("Only themselves", "#8c8c8c"), "none": ("No copying", "#8c8c8c"), "fixed": ("Everyone", "#f47230")}
PANELS = {"primary_stochastic_clear_rates": "Playing as trained (main measure)",
          "secondary_greedy_clear_rates": "Always the likeliest action"}


def main() -> None:
    arms = json.loads((RESULTS / "isaac_sharing.json").read_text())["arms"]
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK})
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    for ax, (key, title) in zip(axes, PANELS.items()):
        for row, (arm, (_, color)) in enumerate(ARMS.items()):
            rates = 100 * np.array(arms[arm][key])
            ax.plot([rates.mean()] * 2, [row - 0.28, row + 0.28], color=color, lw=3, solid_capstyle="round")
            # One height per seed, so that equal scores stay visible
            ax.scatter(rates, row + np.array([-0.14, 0, 0.14]), s=64, color=color, edgecolor="white", linewidth=1.5, zorder=3)
            ax.text(rates.mean(), row - 0.36, f"{rates.mean():.0f}%", ha="center", color=INK)
        ax.set_title(title, fontsize=10, color=MUTED, pad=10)
        ax.set(xlim=(0, 60), ylim=(len(ARMS) - 0.5, -0.75), yticks=range(len(ARMS)),
               yticklabels=[name for name, _ in ARMS.values()], xlabel="Rooms cleared (%)")
        ax.tick_params(length=0, labelcolor=MUTED)
        ax.tick_params(axis="y", labelcolor=INK)
        ax.grid(axis="x", color="#ececec", lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#bbbbbb")
    fig.suptitle("Isaac-RL: trusting one peer led, but only on the main measure", fontsize=13, y=0.98)
    fig.text(0.5, 0.875, "Dots are single runs, lines are means of 3", ha="center", color=MUTED)
    fig.subplots_adjust(top=0.78, bottom=0.13, left=0.17, right=0.98, wspace=0.08)
    fig.savefig(RESULTS / "isaac_sharing.png", dpi=170)


if __name__ == "__main__":
    main()
