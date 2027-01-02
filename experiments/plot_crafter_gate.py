"""Draw results/crafter_gate.png from results/crafter_gate.json and results/crafter_sharing.json.

    uv run --with matplotlib python experiments/plot_crafter_gate.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
INK, MUTED = "#1f1f1f", "#666666"
# color, line style, and how far to move the label so that labels don't touch
GROUPS = {"trust": ("Earned trust", "#00b894", "-", 0.14), "own": ("Own experience only", "#8c8c8c", "-", -0.14),
          "gate": ("Gate", "#257de0", "-", 0), "sharing": ("Copy everyone (earlier runs)", "#f47230", "--", 0)}


def curves(group: str) -> np.ndarray:
    if group == "sharing":
        runs = [r["inside"] for r in json.loads((RESULTS / "crafter_sharing.json").read_text())["runs"]["sharing"].values()]
    else:
        inside = json.loads((RESULTS / "crafter_gate.json").read_text())["inside"]
        runs = [r for name, r in inside.items() if f"-{group}-" in name]
    return np.array([[b["score"] for b in r["curve"]] for r in runs])


def main() -> None:
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK})
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for group, (name, color, style, shift) in GROUPS.items():
        y = curves(group)
        x = (np.arange(y.shape[1]) + 0.5) / y.shape[1]
        ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=0.13, lw=0)
        ax.plot(x, y.mean(0), color=color, lw=2, ls=style)
        ax.text(1.0, y.mean(0)[-1] + shift, name, va="center", fontsize=10)
    ax.set(xlim=(0, 1), ylim=(2, 7.2), xticks=[0, 0.25, 0.5, 0.75, 1], xticklabels=["0", "250k", "500k", "750k", "1M"],
           xlabel="Steps per agent", ylabel="Crafter score")
    ax.tick_params(length=0, labelcolor=MUTED)
    ax.grid(axis="y", color="#ececec", lw=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    fig.suptitle("Earned trust stopped copying from hurting. The gate only partly did", fontsize=13, x=0.5, y=0.975)
    fig.text(0.5, 0.895, "Lines are means of 5 runs, and bands run from the lowest to the highest", ha="center", color=MUTED)
    fig.subplots_adjust(top=0.86, bottom=0.12, left=0.07, right=0.76)
    fig.savefig(RESULTS / "crafter_gate.png", dpi=170)


if __name__ == "__main__":
    main()
