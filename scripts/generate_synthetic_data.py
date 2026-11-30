"""
Generate a synthetic Criteo-uplift-v2.1 compatible dataset for local development.
Produces the same schema: f0..f10, treatment, visit, conversion
"""
import gzip
from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw")
OUTPUT_PATH = RAW_DIR / "criteo-research-uplift-v2.1.csv.gz"
N_ROWS = 100_000
RANDOM_STATE = 42


def main():
    rng = np.random.default_rng(RANDOM_STATE)

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if OUTPUT_PATH.exists():
        print(f"Dataset already exists: {OUTPUT_PATH}")
        return

    print(f"Generating {N_ROWS:,} synthetic rows ...")

    # Features: 11 continuous features similar to Criteo (standardised normals)
    features = rng.normal(size=(N_ROWS, 11))

    # Treatment: randomised 50/50
    treatment = rng.integers(0, 2, size=N_ROWS)

    # Visit: logistic model on features + treatment effect
    visit_logit = (
        -2.5
        + 0.3 * features[:, 0]
        + 0.2 * features[:, 1]
        + 0.1 * treatment
    )
    visit_prob = 1 / (1 + np.exp(-visit_logit))
    visit = rng.binomial(1, visit_prob)

    # Conversion: logistic model — only possible if visit=1
    conversion_logit = (
        -4.0
        + 0.4 * features[:, 0]
        + 0.3 * features[:, 2]
        + 0.25 * treatment
    )
    conversion_prob = 1 / (1 + np.exp(-conversion_logit))
    conversion = rng.binomial(1, conversion_prob) * visit  # must visit to convert

    # Build dataframe (matching ingest.py COLUMNS order: f0..f10, treatment, conversion, visit)
    columns = [f"f{i}" for i in range(11)] + ["treatment", "conversion", "visit"]
    data = np.column_stack([features, treatment, conversion, visit])
    df = pd.DataFrame(data, columns=columns)

    # Cast integer columns
    for col in ["treatment", "visit", "conversion"]:
        df[col] = df[col].astype(int)

    print(f"Treatment rate  : {df['treatment'].mean():.3f}")
    print(f"Visit rate      : {df['visit'].mean():.3f}")
    print(f"Conversion rate : {df['conversion'].mean():.4f}")
    print(f"Uplift (naive)  : {df[df.treatment==1].conversion.mean() - df[df.treatment==0].conversion.mean():.4f}")

    # Save with no header (matches read_criteo() which uses header=None)
    with gzip.open(OUTPUT_PATH, "wt") as f:
        df.to_csv(f, index=False, header=False)

    print(f"Saved to: {OUTPUT_PATH}  ({OUTPUT_PATH.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
