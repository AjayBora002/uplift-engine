# Data

This folder contains project data and is intentionally excluded from Git.

## Structure

```text
data/
├── raw/          # Original downloaded files
└── processed/    # Cleaned, split, or feature-engineered data
```

## Criteo dataset

Download the Criteo Uplift Prediction Dataset using:

```bash
python scripts/download_data.py
```

The raw file should appear at:

```text
data/raw/criteo-research-uplift-v2.1.csv.gz
```

Do not commit raw or processed data to Git.