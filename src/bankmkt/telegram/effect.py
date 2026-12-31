"""Do ad days differ from other days?"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class AdDayResult:
    days: int
    ad_days: int
    difference: float
    p_value: float


def _difference(values: np.ndarray, exposed: np.ndarray) -> float:
    return float(values[exposed].mean() - values[~exposed].mean())


def ad_day_effect(daily: pd.Series, ad_days: list[pd.Timestamp], window: int = 2) -> AdDayResult:
    """Compare days with a recent ad against the rest.

    Each ad covers its own day and the following ``window - 1`` days. The p-value comes from
    sliding the whole ad calendar around the period, which keeps the gaps between ads and any
    day-to-day similarity in the outcome. With n days it can never fall below 1/n.
    """
    daily = daily.sort_index()
    expected = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    if not daily.index.equals(expected) or daily.isna().any():
        raise ValueError("Need one value for every day, without gaps")
    started = daily.index.isin(ad_days)
    exposed = np.zeros(len(daily), dtype=bool)
    for lag in range(window):
        exposed[lag:] |= started[: len(daily) - lag]
    if not exposed.any() or exposed.all():
        raise ValueError("Need both days with and days without a recent ad")
    values = daily.to_numpy(dtype=float)
    observed = _difference(values, exposed)
    shifted = [_difference(values, np.roll(exposed, k)) for k in range(len(daily))]
    extreme = np.abs(shifted) >= abs(observed) - 1e-12
    return AdDayResult(len(daily), int(started.sum()), observed, float(extreme.mean()))


def daily_gain(totals: pd.Series) -> pd.Series:
    """Turn running totals, such as installs, into the gain on each day.

    A repeated total over the whole period is refused. That is how the 2024 data went wrong.
    """
    if len(totals) < 14:
        raise ValueError("Need at least 14 daily totals")
    if totals.nunique() == 1:
        raise ValueError("Every total is identical, so this is one count copied across days")
    return totals.sort_index().diff().dropna()
