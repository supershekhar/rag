"""Create separate charts for all paired questions and the oracle-filtered subset."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from gen_dataset import METHODS

LABELS = ["Paragraph relevance", "Hand-tuned + MMR", "MLP + MMR"]
COLORS = ["#506681", "#bb580e", "#007368"]


def plot_summary(s, folder):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    cohort = "All paired questions" if s["tag"] == "all" else "Oracle F1 ≥ 0.5"
    subtitle = f"{s['model']}   /   {cohort}   /   n = {s['n']}"
    fracs, full = s["fracs"], s["full"]
    values = [[s["S"][f"{m}|{f}"] for f in fracs] for m in METHODS]
    ticks = [f"{float(f):.0%}" for f in fracs]

    def frame(title, note):
        fig, ax = plt.subplots(figsize=(9.2, 5.2))
        fig.subplots_adjust(left=.12, right=.96, bottom=.23, top=.77)
        fig.text(.06, .91, title, fontsize=17, weight="bold", color="#153546")
        fig.text(.06, .845, subtitle, color="#486173")
        fig.text(.06, .045, note, fontsize=9, color="#486173")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.22)
        ax.set_axisbelow(True)
        return fig, ax

    def finish(fig, name):
        fig.savefig(folder / name, dpi=160, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    fig, ax = frame("Answer quality by target context budget",
                    "100% is the shared full-context measurement. Each other point uses the named selector.")
    for label, series, color, marker in zip(LABELS, values, COLORS, ["s", "^", "o"]):
        ax.plot(["100%"] + ticks, [full["f1"]] + [v["f1"] for v in series], marker=marker, lw=2.4, label=label, color=color)
    ax.scatter([0], [full["f1"]], color="#243849", marker="D", s=56, zorder=6, label="Full context")
    ax.set_ylabel("Mean answer F1")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.margins(x=.1, y=.15)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.13), ncol=4, fontsize=9, frameon=False)
    finish(fig, "fig1_quality_vs_budget.png")

    fig, ax = frame("Context needed to retain 95% of full-context F1",
                    "Shortest tested target meeting the threshold. Bars show the measured share of context tokens.")
    for i, series in enumerate(values):
        hits = [(float(f), v) for f, v in zip(fracs, series) if v["f1"] >= .95 * full["f1"]]
        if not hits:
            ax.text(i, .04, "No budget qualifies", ha="center")
            continue
        target, row = min(hits)
        share = row["tok"] / full["tok"]
        ax.bar(i, share, color=COLORS[i], width=.55)
        ax.text(i, share+.02, f"{share:.1%} used  /  {target:.0%} target", ha="center", fontsize=9)
    ax.set_xticks(range(3), LABELS)
    ax.set(xlim=(-.5, 2.5), ylim=(0, 1.12), ylabel="Share of full-context tokens")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    finish(fig, "fig2_context_needed.png")

    fig, ax = frame("Answer F1 gain over paragraph relevance",
                    "The whiskers show paired 95% bootstrap intervals. A gain is uncertain if the interval includes zero.")
    for i in (1, 2):
        for j, f in enumerate(fracs):
            mean, lo, hi = s["D"][f"{METHODS[i]} vs relevance_only|{f}"]
            ax.errorbar(j + (i - 1.5)*.18, mean*100, yerr=[[100*(mean-lo)], [100*(hi-mean)]],
                        color=COLORS[i], fmt="o", capsize=5, label=LABELS[i] if j==0 else None)
    ax.axhline(0, ls="--", color="#586876")
    ax.set_xticks(range(len(fracs)), ticks)
    ax.set(xlim=(-.45,len(fracs)-.55), ylabel="Difference in F1 points")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.13), ncol=2, frameon=False)
    finish(fig, "fig3_gain_over_baseline.png")

    fig, ax = frame("Mean answer F1 across budgets",
                    "Each question contributes one average over 80%, 60%, 40% and 20%. Whiskers show 95% bootstrap intervals.")
    for i, method in enumerate(METHODS):
        v = s["AVG"][method]
        ax.errorbar(i, v["mean"], yerr=[[v["mean"]-v["lo"]], [v["hi"]-v["mean"]]],
                    fmt="o", capsize=6, color=COLORS[i], lw=2)
        ax.annotate(f"{v['mean']:.1%}", (i, v["mean"]), xytext=(10, 0), textcoords="offset points")
    ax.set_xticks(range(3), LABELS)
    ax.set(xlim=(-.5,2.5), ylabel="Mean answer F1")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    finish(fig, "fig5_average_over_budgets.png")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--summary", required=True)
    cli.add_argument("--outdir", required=True)
    args = cli.parse_args()
    plot_summary(json.loads(Path(args.summary).read_text(encoding="utf-8")), args.outdir)


def plot_training(metrics, folder):
    """Show validation performance alongside train and test for all four scorers."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    models = ["rel", "lr", "rf", "mlp"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), sharey=True)
    for ax, metric, title in zip(axes, ["f1", "pr_auc"], ["Sentence F1", "Average precision"]):
        for i, (split, label) in enumerate(zip(["train", "val", "test"], ["Train", "Validation", "Test"])):
            y = [metrics["results"][m][split][metric] for m in models]
            bars = ax.bar([k + .24*(i-1) for k in range(4)], y, width=.23, label=label, color=COLORS[i])
            ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
        ax.set(ylim=(0, 1), title=title)
        ax.set_xticks(range(4), ["Relevance", "Logistic", "Forest", "MLP"])
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].legend(ncol=3, frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("Sentence scoring across the three data splits", weight="bold")
    fig.tight_layout()
    fig.savefig(folder / "training_comparison.png", dpi=145)
    plt.close(fig)
