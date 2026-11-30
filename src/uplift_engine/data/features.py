import pandas as pd
from sklearn.model_selection import train_test_split

FEATURE_COLUMNS = [f"f{i}" for i in range(11)]
TREATMENT_COLUMN = "treatment"
OUTCOME_COLUMN = "conversion"


def make_splits(
    df: pd.DataFrame,
    random_state: int = 42,
    test_size: float = 0.2,
    validation_size: float = 0.2,
):
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df[[TREATMENT_COLUMN, OUTCOME_COLUMN]],
    )

    relative_validation_size = validation_size / (1 - test_size)

    train_df, validation_df = train_test_split(
        train_df,
        test_size=relative_validation_size,
        random_state=random_state,
        stratify=train_df[[TREATMENT_COLUMN, OUTCOME_COLUMN]],
    )

    return (
        train_df.reset_index(drop=True),
        validation_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def prepare_matrix(df: pd.DataFrame):
    X = df[FEATURE_COLUMNS].astype("float32")
    treatment = df[TREATMENT_COLUMN].astype(int).to_numpy()
    outcome = df[OUTCOME_COLUMN].astype(int).to_numpy()

    return X, treatment, outcome