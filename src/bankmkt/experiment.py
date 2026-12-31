"""Plan a marketing test with a control group.

Nothing in this project can prove that marketing caused a sale, because everyone in the data was
contacted. These functions size the test that could.
"""

import math

from scipy.stats import norm

from bankmkt.stats import wilson_interval


def customers_per_group(
    baseline: float, uplift: float, power: float = 0.8, significance: float = 0.05
) -> int:
    """Customers needed in each group to detect an absolute rise in the purchase rate."""
    target = baseline + uplift
    if not 0 < baseline < 1 or not 0 < target < 1 or uplift <= 0:
        raise ValueError("Rates must lie between 0 and 1, and the uplift must be positive")
    if not 0.5 <= power < 1 or not 0 < significance < 1:
        raise ValueError("Power must be 0.5 to 1 and significance 0 to 1")
    z_alpha, z_beta = norm.ppf(1 - significance / 2), norm.ppf(power)
    average = (baseline + target) / 2
    spread = z_alpha * math.sqrt(2 * average * (1 - average)) + z_beta * math.sqrt(
        baseline * (1 - baseline) + target * (1 - target)
    )
    return math.ceil((spread / uplift) ** 2)


def break_even_uplift(cost_per_contact: float, value_per_sale: float) -> float:
    """Extra purchase rate at which contacting a customer pays for itself."""
    if cost_per_contact < 0 or value_per_sale <= 0:
        raise ValueError("Cost cannot be negative and a sale must have a positive value")
    return cost_per_contact / value_per_sale


def measured_uplift(
    sales: int, contacted: int, control_sales: int, control: int, level: float = 0.95
) -> tuple[float, float, float]:
    """Uplift and its confidence interval (Newcombe's method, reliable for rare sales)."""
    p1, p0 = sales / contacted, control_sales / control
    l1, u1 = wilson_interval(sales, contacted, level)
    l0, u0 = wilson_interval(control_sales, control, level)
    difference = p1 - p0
    low = difference - math.hypot(p1 - l1, u0 - p0)
    high = difference + math.hypot(u1 - p1, p0 - l0)
    return difference, low, high
