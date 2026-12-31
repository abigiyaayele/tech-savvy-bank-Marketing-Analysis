"""Small statistical helpers shared by the phone and Telegram analyses."""

import numpy as np
from scipy import stats


def wilson_interval(successes: int, total: int, level: float = 0.95) -> tuple[float, float]:
    """Confidence interval for a proportion that stays inside 0 to 1 for small groups."""
    if total <= 0 or not 0 <= successes <= total:
        raise ValueError("Need total > 0 and 0 <= successes <= total")
    interval = stats.binomtest(successes, total).proportion_ci(level, method="wilson")
    return float(interval.low), float(interval.high)


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """Adjust p-values for testing many groups at once (false discovery rate)."""
    return np.asarray(stats.false_discovery_control(p_values, method="bh"))
