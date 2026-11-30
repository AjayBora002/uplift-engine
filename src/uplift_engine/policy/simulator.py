import numpy as np


def policy_profit(
    uplift,
    treatment,
    outcome,
    budget: float,
    cost_per_contact: float,
    profit_per_conversion: float,
    strategy: str = "uplift",
) -> dict:
    uplift = np.asarray(uplift)
    treatment = np.asarray(treatment)
    outcome = np.asarray(outcome)

    if strategy == "uplift":
        ranking = np.argsort(-uplift)
    elif strategy == "random":
        ranking = np.random.default_rng(42).permutation(len(uplift))
    else:
        raise ValueError("strategy must be 'uplift' or 'random'")

    max_contacts = int(np.floor(budget / cost_per_contact))
    selected_indices = ranking[: min(max_contacts, len(ranking))]

    selected_treatment = treatment[selected_indices]
    selected_outcome = outcome[selected_indices]

    treated_mask = selected_treatment == 1
    control_mask = selected_treatment == 0

    treated_rate = (
        selected_outcome[treated_mask].mean() if treated_mask.any() else 0.0
    )

    control_rate = (
        selected_outcome[control_mask].mean() if control_mask.any() else 0.0
    )

    incremental_rate = treated_rate - control_rate

    expected_incremental_conversions = incremental_rate * len(selected_indices)
    expected_conversions = treated_rate * len(selected_indices)

    campaign_cost = len(selected_indices) * cost_per_contact

    expected_incremental_profit = (
        expected_incremental_conversions * profit_per_conversion
        - campaign_cost
    )

    return {
        "strategy": strategy,
        "customers_targeted": int(len(selected_indices)),
        "expected_conversions": float(expected_conversions),
        "expected_incremental_conversions": float(
            expected_incremental_conversions
        ),
        "expected_incremental_profit": float(expected_incremental_profit),
        "treated_conversion_rate": float(treated_rate),
        "control_conversion_rate": float(control_rate),
        "estimated_uplift_rate": float(incremental_rate),
    }


def optimize_cutoff(
    uplift,
    treatment,
    outcome,
    budget: float,
    cost_per_contact: float,
    profit_per_conversion: float,
) -> dict:
    uplift = np.asarray(uplift)
    treatment = np.asarray(treatment)
    outcome = np.asarray(outcome)

    cutoffs = np.quantile(uplift, np.linspace(0.01, 1.0, 100))

    best_policy = None
    all_candidates = []

    for cutoff in cutoffs:
        selected = uplift >= cutoff
        customers_targeted = int(selected.sum())

        campaign_cost = customers_targeted * cost_per_contact

        if campaign_cost > budget:
            continue

        selected_indices = np.where(selected)[0]

        selected_treatment = treatment[selected_indices]
        selected_outcome = outcome[selected_indices]

        treated_mask = selected_treatment == 1
        control_mask = selected_treatment == 0

        treated_rate = (
            selected_outcome[treated_mask].mean() if treated_mask.any() else 0.0
        )

        control_rate = (
            selected_outcome[control_mask].mean() if control_mask.any() else 0.0
        )

        incremental_rate = treated_rate - control_rate
        incremental_conversions = incremental_rate * customers_targeted

        incremental_profit = (
            incremental_conversions * profit_per_conversion - campaign_cost
        )

        candidate = {
            "cutoff": float(cutoff),
            "customers_targeted": customers_targeted,
            "expected_incremental_conversions": float(incremental_conversions),
            "expected_incremental_profit": float(incremental_profit),
        }

        all_candidates.append(candidate)

        if (
            best_policy is None
            or candidate["expected_incremental_profit"]
            > best_policy["expected_incremental_profit"]
        ):
            best_policy = candidate

    return {
        "best_policy": best_policy,
        "all_candidates": all_candidates,
    }