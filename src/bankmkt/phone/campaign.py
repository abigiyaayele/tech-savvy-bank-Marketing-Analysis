"""Compare customer groups and calling choices inside each calendar month.

The subscription rate climbed from 3% to over 50% while the bank changed how many people, and
whom, it called. Pooling all months mixes that shift into every comparison, so each odds ratio
here compares customers called in the same month (Mantel-Haenszel).
"""

from collections.abc import Callable

import numpy as np
import pandas as pd
from statsmodels.stats.contingency_tables import StratifiedTable

from bankmkt.stats import benjamini_hochberg, wilson_interval

CONFIRMATION_START = "2010-01"  # the same untouched year used to test the model

GROUPS: dict[str, Callable[[pd.DataFrame], pd.Series]] = {
    "Bought in an earlier campaign": lambda d: d["poutcome"] == "success",
    "Refused in an earlier campaign": lambda d: d["poutcome"] == "failure",
    "Called on a mobile": lambda d: d["contact"] == "cellular",
    "Called on a Monday": lambda d: d["day_of_week"] == "mon",
    "Under 25": lambda d: d["age"] < 25,
    "Aged 60 or over": lambda d: d["age"] >= 60,
    "Student": lambda d: d["job"] == "student",
    "Retired": lambda d: d["job"] == "retired",
    "Blue-collar job": lambda d: d["job"] == "blue-collar",
    "Management job": lambda d: d["job"] == "management",
    "University degree": lambda d: d["education"] == "university.degree",
    "Single": lambda d: d["marital"] == "single",
    "Has a housing loan": lambda d: d["housing"] == "yes",
    "Has a personal loan": lambda d: d["loan"] == "yes",
}


def monthly_results(frame: pd.DataFrame) -> pd.DataFrame:
    """Calls, sales and subscription rate for each calendar month."""
    monthly = frame.groupby("period")["subscribed"].agg(customers="size", sales="sum")
    bounds = [
        wilson_interval(int(sales), int(n))
        for n, sales in monthly[["customers", "sales"]].itertuples(index=False)
    ]
    monthly["rate"] = monthly["sales"] / monthly["customers"]
    monthly[["low", "high"]] = bounds
    return monthly.reset_index()


def _tables(outcome: pd.Series, member: pd.Series, period: pd.Series) -> list[np.ndarray]:
    """One 2x2 table per month: member or not, by bought or not."""
    tables = []
    for _, index in outcome.groupby(period).groups.items():
        y, m = outcome.loc[index] == 1, member.loc[index]
        table = np.array([[(m & y).sum(), (m & ~y).sum()], [(~m & y).sum(), (~m & ~y).sum()]])
        # A month without both groups, or without both outcomes, carries no information.
        if (table.sum(axis=0) > 0).all() and (table.sum(axis=1) > 0).all():
            tables.append(table)
    return tables


def odds_ratios(frame: pd.DataFrame, member: pd.Series) -> dict[str, float]:
    """Compare the pooled odds ratio with the same-month one."""
    y = frame["subscribed"] == 1
    a, b = (member & y).sum(), (member & ~y).sum()
    c, d = (~member & y).sum(), (~member & ~y).sum()
    if min(a, b, c, d) == 0:
        raise ValueError("Every combination of group and outcome needs at least one customer")
    stratified = StratifiedTable(_tables(frame["subscribed"], member, frame["period"]))
    low, high = stratified.oddsratio_pooled_confint()
    return {
        "customers": int(member.sum()),
        "rate": float(a / (a + b)),
        "pooled_or": float((a * d) / (b * c)),
        "same_month_or": float(stratified.oddsratio_pooled),
        "low": float(low),
        "high": float(high),
        "p_value": float(stratified.test_null_odds().pvalue),
    }


def group_comparison(frame: pd.DataFrame) -> pd.DataFrame:
    """Test every group in 2008 and 2009, then see whether it holds in 2010.

    "Holds" means significant at first, after correcting for the number of groups, with the 2010
    interval entirely on the same side of 1.
    """
    early = frame[frame["period"] < CONFIRMATION_START]
    late = frame[frame["period"] >= CONFIRMATION_START]
    rows = []
    for name, rule in GROUPS.items():
        first, second = odds_ratios(early, rule(early)), odds_ratios(late, rule(late))
        rows.append(
            {
                "group": name,
                **odds_ratios(frame, rule(frame)),
                "early_or": first["same_month_or"],
                "early_p": first["p_value"],
                "late_or": second["same_month_or"],
                "late_low": second["low"],
                "late_high": second["high"],
            }
        )
    table = pd.DataFrame(rows)
    table["early_q"] = benjamini_hochberg(table["early_p"].to_numpy())
    same_side = np.where(table["early_or"] > 1, table["late_low"] > 1, table["late_high"] < 1)
    table["holds_later"] = (table["early_q"] < 0.05) & same_side
    return table.drop(columns=["early_p", "p_value"])
