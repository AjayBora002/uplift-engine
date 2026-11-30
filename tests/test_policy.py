import numpy as np

from uplift_engine.policy.simulator import policy_profit


def test_budget_limits_targeting():
    rng = np.random.default_rng(42)
    n_rows = 1000

    uplift = rng.normal(size=n_rows)
    treatment = rng.integers(0, 2, n_rows)
    outcome = rng.integers(0, 2, n_rows)

    result = policy_profit(
        uplift=uplift,
        treatment=treatment,
        outcome=outcome,
        budget=1000,
        cost_per_contact=10,
        profit_per_conversion=100,
    )

    assert result["customers_targeted"] == 100