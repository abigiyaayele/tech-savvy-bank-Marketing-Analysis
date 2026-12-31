"""Charts for the phone campaign report, and the style every chart shares."""

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#b9b9b9"
INK, MUTED = "#191919", "#666666"

STYLE: Any = {
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "axes.edgecolor": "#d9d9d9",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "grid.color": "#ececec",
    "axes.axisbelow": True,
}
plt.rcParams.update(STYLE)


def add_title(figure: Figure, title: str, subtitle: str) -> None:
    figure.suptitle(title, x=0.02, y=0.98, ha="left", fontsize=13, fontweight="bold")
    gap = 0.32 / figure.get_figheight()  # inches, so the spacing is equal on every chart
    figure.text(0.02, 0.98 - gap, subtitle, ha="left", va="top", color=MUTED, fontsize=9.5)


def save_chart(figure: Figure, path: Path, top: float = 0.86) -> None:
    figure.tight_layout(rect=(0, 0, 1, top))
    figure.savefig(path, dpi=160, facecolor="white")
    plt.close(figure)


def monthly(table: pd.DataFrame, path: Path) -> None:
    figure, (upper, lower) = plt.subplots(2, 1, figsize=(9, 5.4), sharex=True, height_ratios=(3, 2))
    x = range(len(table))
    upper.fill_between(x, table["low"] * 100, table["high"] * 100, color=BLUE, alpha=0.15, lw=0)
    upper.plot(x, table["rate"] * 100, color=BLUE, lw=2)
    upper.set_ylabel("Subscribed (%)")
    lower.bar(x, table["customers"], color=GREY, width=0.7)
    lower.set_ylabel("Customers called")
    lower.yaxis.set_major_formatter(lambda value, _: f"{value:,.0f}")
    labels = pd.to_datetime(table["period"]).dt.strftime("%b %Y")
    lower.set_xticks(list(x), labels, rotation=60, ha="right", fontsize=8)
    for axis in (upper, lower):
        axis.grid(axis="y")
    add_title(
        figure,
        "Subscriptions rose as the bank called far fewer people",
        "Share of customers who subscribed, with 95% range. Months without calls are left out.",
    )
    save_chart(figure, path)


def _reference_line(axis: Axes) -> None:
    axis.axvline(1, color=MUTED, lw=1)
    axis.grid(axis="x")
    axis.tick_params(axis="y", length=0)


def groups(table: pd.DataFrame, path: Path) -> None:
    table = table.sort_values("same_month_or").reset_index(drop=True)
    figure, axis = plt.subplots(figsize=(9, 6))
    axis.hlines(table.index, table["pooled_or"], table["same_month_or"], color="#dddddd", lw=2)
    axis.scatter(
        table["pooled_or"], table.index, color=ORANGE, s=50, zorder=3, label="All months pooled"
    )
    axis.scatter(
        table["same_month_or"],
        table.index,
        color=BLUE,
        s=50,
        zorder=3,
        label="Within the same month",
    )
    axis.set_xscale("log")
    axis.set_xticks([0.5, 1, 2, 4, 8, 16], ["0.5x", "1x", "2x", "4x", "8x", "16x"])
    axis.minorticks_off()
    axis.set_yticks(table.index, table["group"], color=INK)
    axis.set_xlabel("Odds of subscribing, compared with everyone else")
    axis.legend(frameon=False, loc="lower right")
    _reference_line(axis)
    add_title(
        figure,
        "Most customer differences shrink when months are compared fairly",
        "Pooling months credits a group for being called in a good month.",
    )
    save_chart(figure, path, top=0.88)


def pitfalls(table: pd.DataFrame, path: Path) -> None:
    names = {
        ("with call duration", "random split"): "Uses call length, random split",
        ("without it", "random split"): "Random split",
        ("without it", "2010, trained on earlier months"): "Tested on later months",
    }
    keyed = table.set_index(["inputs", "test"])["auc"]
    values = [float(keyed.loc[key]) for key in names]
    figure, axis = plt.subplots(figsize=(8, 3.3))
    bars = axis.barh(list(names.values()), values, color=[GREY, GREY, BLUE], height=0.55)
    axis.bar_label(bars, fmt="%.2f", padding=5, color=INK)
    axis.set_xlim(0.5, 1)
    axis.set_xlabel("AUC (0.5 is guessing, 1 is perfect)")
    axis.invert_yaxis()
    axis.tick_params(axis="y", length=0, labelcolor=INK)
    add_title(
        figure,
        "Common shortcuts make the model look much better than it is",
        "Same boosting model. Call length is only known after the call has ended.",
    )
    save_chart(figure, path, top=0.84)


def model_against_rule(results: dict, path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    panels = [
        ("same_month_auc", "Ranking within a month (AUC)", 0.5, "%.2f"),
        ("sales_lift", "Sales from calling the top 20%, against random", 1.0, "%.2fx"),
    ]
    rows = ["simple rule", "model"]
    for axis, (metric, label, baseline, form) in zip(axes, panels, strict=True):
        for position, name in enumerate(rows):
            entry = results[metric][name]
            colour = BLUE if name == "simple rule" else ORANGE
            axis.plot(entry["range"], [position] * 2, color=colour, lw=2)
            axis.scatter(entry["value"], position, color=colour, s=60, zorder=3)
            axis.annotate(
                form % entry["value"],
                (entry["value"], position),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
            )
        axis.axvline(baseline, color=MUTED, lw=1, ls=(0, (4, 3)))
        axis.set_xlabel(label)
        axis.grid(axis="x")
        axis.locator_params(axis="x", nbins=5)
        axis.set_yticks([0, 1], ["Simple rule", "Trained model"], color=INK)
        axis.set_ylim(-0.6, 1.6)
        axis.tick_params(axis="y", length=0)
    add_title(
        figure,
        "A one-line rule ranks customers as well as the trained model",
        "2010 customers, with 95% ranges. The rule calls earlier buyers first, earlier refusers "
        "last. Dashed line: random order.",
    )
    save_chart(figure, path, top=0.84)
