import numpy as np
import pandas as pd

FEATURE_COLUMNS = [f"f{i}" for i in range(11)]
TREATMENT_COLUMN = "treatment"
OUTCOME_COLUMN = "conversion"


def validate_schema(df: pd.DataFrame) -> None:
    required_columns = FEATURE_COLUMNS + [
        TREATMENT_COLUMN,
        OUTCOME_COLUMN,
        "visit",
    ]

    missing = set(required_columns) - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    invalid_treatment = set(df[TREATMENT_COLUMN].unique()) - {0, 1}
    invalid_outcome = set(df[OUTCOME_COLUMN].unique()) - {0, 1}

    if invalid_treatment:
        raise ValueError(f"Invalid treatment values: {invalid_treatment}")

    if invalid_outcome:
        raise ValueError(f"Invalid conversion values: {invalid_outcome}")


def randomized_treatment_check(df: pd.DataFrame) -> dict:
    treatment_counts = df[TREATMENT_COLUMN].value_counts()

    return {
        "treated_share": float(treatment_counts.get(1, 0) / len(df)),
        "control_share": float(treatment_counts.get(0, 0) / len(df)),
        "treated_n": int(treatment_counts.get(1, 0)),
        "control_n": int(treatment_counts.get(0, 0)),
    }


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


def overlap_report(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for feature in FEATURE_COLUMNS:
        treated_low, treated_high = df.loc[
            df[TREATMENT_COLUMN] == 1, feature
        ].quantile([0.01, 0.99])

        control_low, control_high = df.loc[
            df[TREATMENT_COLUMN] == 0, feature
        ].quantile([0.01, 0.99])

        overlap = max(treated_low, control_low) <= min(treated_high, control_high)

        rows.append(
            {
                "feature": feature,
                "treated_range": [treated_low, treated_high],
                "control_range": [control_low, control_high],
                "overlap": bool(overlap),
            }
        )

    return pd.DataFrame(rows)