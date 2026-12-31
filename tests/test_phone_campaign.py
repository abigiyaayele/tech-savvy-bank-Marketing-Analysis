import pandas as pd
import pytest

from bankmkt.phone import campaign


def block(period: str, member: bool, buyers: int, others: int) -> pd.DataFrame:
    outcome = [1] * buyers + [0] * others
    return pd.DataFrame({"period": period, "member": member, "subscribed": outcome})


def test_same_month_odds_ratio_removes_a_calendar_effect():
    # The group makes no difference in either month, but is called mostly in the good month.
    frame = pd.concat(
        [
            block("2008-05", True, 10, 90),
            block("2008-05", False, 100, 900),
            block("2010-05", True, 500, 500),
            block("2010-05", False, 50, 50),
        ],
        ignore_index=True,
    )
    result = campaign.odds_ratios(frame, frame["member"])

    assert result["pooled_or"] > 5
    assert result["same_month_or"] == pytest.approx(1)
    assert result["low"] < 1 < result["high"]


def test_empty_combination_is_an_error():
    frame = pd.concat([block("a", True, 0, 5), block("a", False, 2, 5)], ignore_index=True)
    with pytest.raises(ValueError, match="at least one customer"):
        campaign.odds_ratios(frame, frame["member"])


def test_known_effect_holds_and_absent_effect_does_not(calls):
    table = campaign.group_comparison(calls).set_index("group")
    assert table.loc["Bought in an earlier campaign", "holds_later"]
    assert not table.loc["Has a housing loan", "holds_later"]


def test_monthly_results_add_up(calls):
    monthly = campaign.monthly_results(calls)
    assert monthly["customers"].sum() == len(calls)
    assert monthly["sales"].sum() == calls["subscribed"].sum()
    assert (monthly["low"] <= monthly["rate"]).all() and (monthly["rate"] <= monthly["high"]).all()
