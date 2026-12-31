"""Charts for the Telegram report."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bankmkt.phone.figures import BLUE, GREY, INK, MUTED, ORANGE, add_title, save_chart


def views_by_group(ads: pd.DataFrame, path: Path) -> None:
    """Every ad as a dot, with a line at the median of its group."""
    order = ["Before noon", "12:00 to 16:59", "17:00 to 19:59", "20:00 and later"]
    pictures = ads["several_pictures"].map({0: "One picture", 1: "Several pictures"})
    panels = [
        ("Bank", ads["bank"], ads.groupby("bank").size().sort_values().index.tolist()),
        ("Time posted (Ethiopia)", ads["time_of_day"], order[::-1]),
        ("Pictures", pictures, ["Several pictures", "One picture"]),
    ]
    figure, axes = plt.subplots(
        3, 1, figsize=(9, 7), sharex=True, height_ratios=[len(p[2]) for p in panels]
    )
    generator = np.random.default_rng(0)
    for axis, (label, group, names) in zip(axes, panels, strict=True):
        for position, name in enumerate(names):
            views = ads.loc[group == name, "views"] / 1000
            jitter = generator.uniform(-0.18, 0.18, len(views))
            axis.scatter(views, position + jitter, color=BLUE, alpha=0.4, s=18, lw=0)
            axis.plot([views.median()] * 2, [position - 0.32, position + 0.32], color=INK, lw=2)
        labels = [f"{name} ({(group == name).sum()})" for name in names]
        axis.set_yticks(range(len(names)), labels, color=INK)
        axis.set_title(label, loc="left", fontsize=9.5, color=MUTED)
        axis.set_ylim(-0.6, len(names) - 0.4)
        axis.tick_params(axis="y", length=0)
        axis.grid(axis="x")
    axes[-1].set_xlabel("Views (thousands)")
    add_title(
        figure,
        "Ad views look alike whichever bank posts, and whatever the hour",
        "Each dot is one ad on the Tikvah channel. Black lines are medians. Number of ads in "
        "brackets.",
    )
    save_chart(figure, path, top=0.9)


def reviews(daily: pd.Series, ad_days: list[pd.Timestamp], path: Path) -> None:
    figure, axis = plt.subplots(figsize=(9, 3.8))
    colours = [ORANGE if day in ad_days else GREY for day in daily.index]
    axis.bar(range(len(daily)), daily, color=colours, width=0.75)
    axis.set_xticks(
        range(0, len(daily), 3), [f"{day:%d %b}" for day in daily.index[::3]], color=MUTED
    )
    axis.set_ylabel("New app reviews")
    axis.grid(axis="y")
    axis.annotate(
        "Reviews of the 26 April app release",
        (2.5, daily.iloc[:3].max() * 0.95),
        xytext=(4.5, daily.max() * 0.92),
        color=MUTED,
        arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 1},
    )
    add_title(
        figure,
        "Three ads in three weeks are too few to link ads to app reviews",
        "Bank of Abyssinia app reviews per day in 2024. Orange: a day with an ad on Tikvah.",
    )
    save_chart(figure, path, top=0.84)
