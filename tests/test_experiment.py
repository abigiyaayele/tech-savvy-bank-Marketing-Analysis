import numpy as np
import pytest
from statsmodels.stats.proportion import confint_proportions_2indep

from bankmkt import experiment


def test_planned_size_reaches_the_promised_power():
    size = experiment.customers_per_group(0.10, 0.03)
    rng = np.random.default_rng(0)
    treated, control = rng.binomial(size, 0.13, 4000), rng.binomial(size, 0.10, 4000)
    pooled = (treated + control) / (2 * size)
    z = (treated - control) / size / np.sqrt(2 * pooled * (1 - pooled) / size)
    assert np.mean(z > 1.96) == pytest.approx(0.8, abs=0.03)


def test_smaller_effects_need_more_customers():
    assert experiment.customers_per_group(0.1, 0.01) > experiment.customers_per_group(0.1, 0.02)


@pytest.mark.parametrize(("baseline", "uplift"), [(0, 0.1), (0.95, 0.1), (0.1, 0), (0.1, -0.02)])
def test_impossible_plans_are_rejected(baseline, uplift):
    with pytest.raises(ValueError, match="Rates must"):
        experiment.customers_per_group(baseline, uplift)


def test_break_even():
    assert experiment.break_even_uplift(2, 100) == pytest.approx(0.02)
    with pytest.raises(ValueError, match="positive value"):
        experiment.break_even_uplift(2, 0)


def test_measured_uplift_matches_statsmodels():
    difference, low, high = experiment.measured_uplift(30, 1000, 20, 1000)
    expected = confint_proportions_2indep(30, 1000, 20, 1000, method="newcomb")
    assert difference == pytest.approx(0.01)
    assert (low, high) == pytest.approx(expected)
