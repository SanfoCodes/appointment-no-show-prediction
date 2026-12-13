"""Charts for the report."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import config

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update(
    {
        "figure.dpi": 150, "savefig.bbox": "tight", "font.size": 10,
        "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.titlecolor": INK,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False,
    }
)


def _save(fig, name):
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES / name)
    plt.close(fig)


def _label(ax, bars, values, fmt="{:.0f}%", pad=0.6):
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + pad, fmt.format(value), ha="center", fontsize=8.5, color=INK)


def rate_bars(labels, rates, title, xlabel, name, shares=None):
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    values = np.asarray(rates) * 100
    bars = ax.bar(labels, values, color=BLUE, width=0.68)
    _label(ax, bars, values)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("No-show rate (%)")
    ax.set_ylim(0, values.max() * 1.15)
    ax.grid(axis="x", visible=False)
    _save(fig, name)


def paired_bars(labels, first, second, first_label, second_label, title, xlabel, ylabel, name, fmt="{:.0f}%", pad=0.6):
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    x = np.arange(len(labels))
    a = ax.bar(x - 0.2, first, width=0.38, color=BLUE, label=first_label)
    b = ax.bar(x + 0.2, second, width=0.38, color=ORANGE, label=second_label)
    _label(ax, a, first, fmt, pad)
    _label(ax, b, second, fmt, pad)
    ax.set_xticks(x, labels)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, max(max(first), max(second)) * 1.22)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncol=2)
    _save(fig, name)


def calibration(table, name):
    fig, ax = plt.subplots(figsize=(5.2, 4.8))
    top = max(table["predicted"].max(), table["actual"].max()) * 100 * 1.08
    ax.plot([0, top], [0, top], color=MUTED, linewidth=1, linestyle="--", label="Perfect")
    ax.plot(table["predicted"] * 100, table["actual"] * 100, color=BLUE, linewidth=2, marker="o", markersize=6, label="Model")
    ax.set_title("Predicted and actual no-show rate (test set)")
    ax.set_xlabel("Predicted no-show rate (%), ten equal groups")
    ax.set_ylabel("Actual no-show rate (%)")
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    ax.legend(loc="upper left")
    _save(fig, name)


def importance(table, name):
    table = table.head(8).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    ax.barh(table["feature"], table["drop_in_auc"], color=BLUE, height=0.65)
    ax.set_title("What the model relies on")
    ax.set_xlabel("Drop in ROC-AUC when the feature is shuffled")
    ax.grid(axis="y", visible=False)
    _save(fig, name)
