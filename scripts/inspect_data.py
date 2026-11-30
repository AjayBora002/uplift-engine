import gzip
from pathlib import Path

import pandas as pd

RAW_PATH = Path("data/raw/criteo-research-uplift-v2.1.csv.gz")

COLUMNS = [f"f{i}" for i in range(11)] + [
    "treatment",
    "conversion",
    "visit",
]


def main():
    if not RAW_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {RAW_PATH}. "
            "Run: python scripts/download_data.py"
        )

    with gzip.open(RAW_PATH, "rt") as file:
        df = pd.read_csv(
            file,
            nrows=100_000,
            header=None,
            names=COLUMNS,
        )

    print("Shape:", df.shape)
    print("\nFirst 5 rows:")
    print(df.head())

    print("\nTreatment distribution:")
    print(df["treatment"].value_counts(normalize=True))

    print("\nOutcome rates by treatment:")
    print(
        df.groupby("treatment")[["visit", "conversion"]]
        .mean()
        .rename(
            columns={
                "visit": "visit_rate",
                "conversion": "conversion_rate",
            }
        )
    )

    print("\nMissing values:")
    print(df.isnull().sum())


if __name__ == "__main__":
    main()