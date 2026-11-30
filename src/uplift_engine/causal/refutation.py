import numpy as np
import pandas as pd


def placebo_treatment(treatment, random_state: int = 42):
    rng = np.random.default_rng(random_state)
    return rng.permutation(treatment)


def add_random_common_cause(
    df: pd.DataFrame,
    random_state: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)

    df = df.copy()
    df["random_common_cause"] = rng.normal(size=len(df))

    return df


def subset_validation(
    df: pd.DataFrame,
    treatment_column: str = "treatment",
    outcome_column: str = "conversion",
    n_subsets: int = 5,
    random_state: int = 42,
) -> list[dict]:
    rng = np.random.default_rng(random_state)
    results = []

    for subset_index in range(n_subsets):
        subset = df.sample(
            frac=0.8,
            random_state=rng.integers(0, 10_000),
        )

        treated_rate = subset.loc[
            subset[treatment_column] == 1, outcome_column
        ].mean()

        control_rate = subset.loc[
            subset[treatment_column] == 0, outcome_column
        ].mean()

        results.append(
            {
                "subset": subset_index,
                "treated_rate": float(treated_rate),
                "control_rate": float(control_rate),
                "naive_difference": float(treated_rate - control_rate),
            }
        )

    return results