"""python scripts/figures.py: draw the README charts from reports/."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, BLUE = "#17202b", "#56606c", "#1f3f68"
plt.rcParams.update({"font.size": 12, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": INK, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#b9c0c8", "savefig.dpi": 160, "savefig.bbox": "tight"})


def main():
    kinds = pd.read_csv(ROOT / "reports/essentials.csv")
    size = pd.read_csv(ROOT / "reports/length.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    a.errorbar(range(4), kinds.adjusted * 100, [(kinds.adjusted - kinds.low) * 100, (kinds.high - kinds.adjusted) * 100], fmt="o", color=BLUE, ms=9, lw=2, capsize=4)
    a.set_xticks(range(4), [f"{n}\n{r:,} reports" for n, r in zip(["None", "One", "Two", "Three or more"], kinds.reports)])
    a.set_title("Saying more useful things helps", loc="left", fontweight="bold")
    a.set_xlabel("How many of the five essentials it included")
    a.set_ylabel("Fixed within a year, %")
    b.plot(size.words, size.rate * 100, color=BLUE, lw=2.5)
    b.fill_between(size.words, size.low * 100, size.high * 100, color=BLUE, alpha=.15, lw=0)
    b.set_title("Saying more doesn't", loc="left", fontweight="bold")
    b.set_xlabel("Words in the report")
    b.set_xscale("log")
    b.set_xticks(size.words, size.words)
    b.minorticks_off()
    a.set_ylim(0, 18)
    for axis in (a, b):
        axis.grid(axis="y", color="#e4e7eb")
        axis.set_axisbelow(True)
    fig.savefig(ROOT / "figures/essentials_and_length.png")

    scores = pd.read_csv(ROOT / "reports/forecasts.csv")
    show = ["Length only", "The checklist", "Every word"]
    names = ["Its length", "Length, details\nand habits", "Every word in it"]
    fig, axis = plt.subplots(figsize=(8.5, 3.2))
    for shift, (year, group), color in zip((-.14, .14), scores.groupby("tested_on"), (BLUE, "#8a6410")):
        g = group.set_index("model").loc[show]
        y = [i + shift for i in range(3)]
        axis.errorbar(g.auc, y, xerr=[g.auc - g.auc_low, g.auc_high - g.auc], fmt="o", color=color, ms=8, lw=2, capsize=4, label=f"Tested on {year}")
    axis.axvline(.5, color=MUTED, ls="--", lw=1)
    axis.text(.505, 1.55, "a coin flip", color=MUTED, fontsize=11)
    axis.set_yticks(range(3), names)
    axis.invert_yaxis()
    axis.set_xlim(.42, .8)
    axis.set_xlabel("How well the model ranks reports it has never seen (ROC AUC)")
    axis.set_title("What is broken matters more than how you explain it", loc="left", fontweight="bold")
    axis.legend(frameon=False, loc="upper right")
    fig.savefig(ROOT / "figures/forecasts.png")


if __name__ == "__main__":
    main()
