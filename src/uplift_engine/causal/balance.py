import numpy as np
import pandas as pd

FEATURE_COLUMNS = [f"f{i}" for i in range(11)]
TREATMENT_COLUMN = "treatment"


def standardized_mean_differences(df: pd.DataFrame) -> pd.DataFrame:
    treated = df[df[TREATMENT_COLUMN] == 1]
    control = df[df[TREATMENT_COLUMN] == 0]

    rows = []

    for feature in FEATURE_COLUMNS:
        treated_mean = treated[feature].mean()
        control_mean = control[feature].mean()

        pooled_std = np.sqrt(
            (treated[feature].var() + control[feature].var()) / 2
        )

        smd = 0.0 if pooled_std == 0 else abs(treated_mean - control_mean) / pooled_std

        rows.append(
            {
                "feature": feature,
                "treated_mean": treated_mean,
                "control_mean": control_mean,
                "abs_smd": smd,
            }
        )

    return (
        pd.DataFrame(rows)
        .sort_values("abs_smd", ascending=False)
        .reset_index(drop=True)
    )


def worst_balance_features(df: pd.DataFrame, threshold: float = 0.1) -> pd.DataFrame:
    smd = standardized_mean_differences(df)
    return smd[smd["abs_smd"] > threshold]