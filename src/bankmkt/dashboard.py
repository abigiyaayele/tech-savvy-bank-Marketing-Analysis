"""Interactive view of the published results. Start it with `make dashboard`."""

import json
import os
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from bankmkt import experiment

REPORTS = Path(os.environ.get("REPORTS_DIR", "reports"))
BLUE, ORANGE = "#257de0", "#f47230"


@st.cache_data
def read_table(name: str) -> pd.DataFrame:
    return pd.read_csv(REPORTS / f"{name}.csv")


@st.cache_data
def read_results(part: str) -> dict[str, Any]:
    return json.loads((REPORTS / part / "results.json").read_text(encoding="utf-8"))


def show_calls() -> None:
    st.subheader("Whom should the bank call first?")
    st.caption("Portuguese bank, 2,058 customers called in 2010. Scores used earlier months only.")
    predictions = read_table("phone/test_predictions")
    share = st.slider("Share of customers the team can call each month", 5, 100, 20, 5, "%d%%")
    found = pd.DataFrame(
        {
            "Order": ["Random", "Earlier buyers first", "Trained model"],
            "Sales": [
                predictions["subscribed"].sum() * share / 100,
                sales_found(predictions, "rule", share / 100),
                sales_found(predictions, "score", share / 100),
            ],
        }
    )
    columns = st.columns(3)
    for column, row in zip(columns, found.itertuples(index=False), strict=True):
        column.metric(str(row.Order), f"{row.Sales:,.0f} sales")
    st.write(
        "The one-line rule does about as well as the trained model, so it is the better choice: "
        "it needs no upkeep and anyone can explain it."
    )

    st.subheader("Who subscribes more often?")
    groups = read_table("phone/customer_groups")
    chart = groups.rename(
        columns={"pooled_or": "All months pooled", "same_month_or": "Within the same month"}
    ).melt("group", ["All months pooled", "Within the same month"], "Comparison", "Odds")
    st.altair_chart(
        alt.Chart(chart)
        .mark_circle(size=90)
        .encode(
            x=alt.X(
                "Odds:Q",
                scale=alt.Scale(type="log", domain=[0.4, 20]),
                title="Odds, against everyone else",
            ),
            y=alt.Y("group:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)),
            color=alt.Color(
                "Comparison:N",
                scale=alt.Scale(range=[ORANGE, BLUE]),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=["group", "Comparison", alt.Tooltip("Odds:Q", format=".2f")],
        )
    )
    held = groups.loc[groups["holds_later"], "group"].tolist()
    st.write(f"Differences that held again in 2010: {', '.join(held)}.")


def sales_found(predictions: pd.DataFrame, score: str, share: float) -> float:
    """Sales among the top share each month. Equal scores share the remaining places."""
    total = 0.0
    for _, month in predictions.groupby("period"):
        places = share * len(month)
        by_score = month.groupby(score)["subscribed"].agg(["size", "sum"]).sort_index()[::-1]
        for size, sales in by_score.itertuples(index=False):
            taken = min(size, places)
            total += sales * taken / size
            places -= taken
    return total


def show_ads() -> None:
    results = read_results("telegram")
    st.subheader("How many people see a Telegram ad?")
    st.caption(
        f"{results['ads']} ads by six Ethiopian banks on the Tikvah channel, "
        f"{results['first_ad']} to {results['last_ad']}."
    )
    choices = {"Bank": "bank", "Time posted": "time_of_day"}
    choice = choices[st.radio("Compare by", list(choices), horizontal=True)]
    table = read_table(f"telegram/views_by_{choice}")
    base = alt.Chart(table).encode(
        y=alt.Y(f"{choice}:N", title=None, axis=alt.Axis(labelLimit=260))
    )
    middle_half = base.mark_rule(strokeWidth=6, opacity=0.3, color=BLUE).encode(
        x=alt.X("lower_quarter:Q", title="Views", scale=alt.Scale(zero=False)),
        x2="upper_quarter:Q",
    )
    median = base.mark_circle(size=110, color=BLUE, opacity=1).encode(
        x="median_views:Q", tooltip=[choice, "ads", alt.Tooltip("median_views:Q", format=",.0f")]
    )
    st.altair_chart(middle_half + median)
    st.write(
        "Dots are medians and bars cover the middle half of ads. The groups overlap, and "
        "statistical tests found no difference by bank or time of day. Views do not show whether "
        "anyone became a customer."
    )


def show_planner() -> None:
    st.subheader("Plan a test that can prove marketing works")
    left, right = st.columns(2)
    baseline = left.number_input("Usual purchase rate (%)", 0.1, 90.0, 5.0, 0.5) / 100
    uplift = right.number_input("Smallest rise worth detecting (points)", 0.1, 9.0, 1.0, 0.1) / 100
    size = experiment.customers_per_group(baseline, uplift)
    st.metric("Customers needed in each group", f"{size:,}")
    st.write(
        "Choose both groups at random, contact only one, and compare purchases. A real rise of "
        "this size would be detected 80% of the time."
    )
    cost = left.number_input("Cost of contacting one customer", 0.0, value=None)
    value = right.number_input("Value of one extra sale", 0.01, value=None)
    if cost is not None and value is not None:
        needed = experiment.break_even_uplift(cost, value)
        st.metric("Rise needed to cover the cost", f"{needed:.2%}")


def main() -> None:
    st.set_page_config(page_title="Bank marketing", layout="wide")
    st.title("Bank marketing effectiveness")
    st.write(
        "Two separate sources: phone campaigns by a Portuguese bank, and Telegram ads by "
        "Ethiopian banks. Nobody was left uncontacted in either, so they show patterns, not proof "
        "that marketing caused sales."
    )
    calls, ads, planner = st.tabs(["Phone campaigns", "Telegram ads", "Test planner"])
    with calls:
        show_calls()
    with ads:
        show_ads()
    with planner:
        show_planner()


if __name__ == "__main__":
    main()
