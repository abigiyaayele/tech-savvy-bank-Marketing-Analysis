"""What goes with a Telegram ad being seen more often?"""

from collections.abc import Iterable

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.regression.linear_model import RegressionResultsWrapper

from bankmkt.telegram.data import ETHIOPIA

FACTORS = {
    "Bank": "C(bank)",
    "Time of day": "C(time_of_day)",
    "Weekend": "weekend",
    "Quarter posted": "C(quarter)",
}


def add_features(ads: pd.DataFrame) -> pd.DataFrame:
    """Describe each ad using the clock its readers use."""
    local = ads["posted_at"].dt.tz_convert(ETHIOPIA)
    time_of_day = pd.cut(
        local.dt.hour,
        [-1, 11, 16, 19, 23],
        labels=["Before noon", "12:00 to 16:59", "17:00 to 19:59", "20:00 and later"],
    )
    return ads.assign(
        time_of_day=time_of_day.astype(str),
        weekend=(local.dt.day_of_week >= 5).astype(int),
        several_pictures=(ads["pictures"] > 1).astype("Float64"),
        quarter=local.dt.tz_localize(None).dt.to_period("Q").astype(str),
    )


def summary(ads: pd.DataFrame, by: str) -> pd.DataFrame:
    """Ads, median views and the middle half of views for each group."""
    views = ads.groupby(by)["views"]
    return pd.DataFrame(
        {
            "ads": views.size(),
            "median_views": views.median(),
            "lower_quarter": views.quantile(0.25),
            "upper_quarter": views.quantile(0.75),
        }
    ).reset_index(names=by)


def factor_tests(ads: pd.DataFrame) -> pd.DataFrame:
    """Test each factor while holding the others fixed.

    Views are compared as percentages (log scale), with errors that allow uneven spread.
    """
    tests = _fit(ads, FACTORS.values()).wald_test_terms(scalar=True).table
    return pd.DataFrame(
        [{"factor": name, "p_value": tests.loc[term, "pvalue"]} for name, term in FACTORS.items()]
    )


def _fit(ads: pd.DataFrame, terms: Iterable[str]) -> RegressionResultsWrapper:
    return smf.ols("np.log(views) ~ " + " + ".join(terms), ads).fit(cov_type="HC3")


def _picture_effect(ads: pd.DataFrame) -> dict[str, float]:
    fitted = _fit(ads, [*FACTORS.values(), "several_pictures"])
    low, high = fitted.conf_int().loc["several_pictures"]
    return {
        "ads": len(ads),
        "difference": float(np.expm1(fitted.params["several_pictures"])),
        "low": float(np.expm1(low)),
        "high": float(np.expm1(high)),
        "p_value": float(fitted.pvalues["several_pictures"]),
    }


def picture_effect(ads: pd.DataFrame) -> dict[str, object]:
    """Compare ads with several pictures against ads with one, then try to break the result.

    The comparison is repeated leaving out one month at a time. A real effect should not depend
    on a single month. Ads whose number of pictures was not recorded are left out.
    """
    known = ads.dropna(subset="several_pictures").astype({"several_pictures": float})
    month = known["posted_at"].dt.strftime("%Y-%m")
    with_several = month[known["several_pictures"] == 1].unique()
    without = {left_out: _picture_effect(known[month != left_out]) for left_out in with_several}
    weakest = min(without, key=lambda left_out: abs(without[left_out]["difference"]))
    return {
        "all_months": _picture_effect(known),
        "weakest": {"month_left_out": weakest, **without[weakest]},
    }
