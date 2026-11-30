import gzip
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text

COLUMNS = [f"f{i}" for i in range(11)] + [
    "treatment",
    "conversion",
    "visit",
]


def read_criteo(path: str, nrows: int | None = None) -> pd.DataFrame:
    raw_path = Path(path)

    if not raw_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {raw_path}. Run scripts/download_data.py first."
        )

    with gzip.open(raw_path, "rt") as file:
        return pd.read_csv(
            file,
            nrows=nrows,
            header=None,
            names=COLUMNS,
        )


def ingest_to_postgres(
    df: pd.DataFrame,
    database_url: str,
    source_file: str,
) -> int:
    engine = create_engine(database_url)

    ingest_df = df.copy()
    rename_map = {f"f{i}": f"feature_{i + 1}" for i in range(11)}
    ingest_df = ingest_df.rename(columns=rename_map)
    ingest_df["source_file"] = source_file

    ingest_df.to_sql(
        name="raw_customers",
        schema="uplift",
        con=engine,
        if_exists="append",
        index=False,
        chunksize=2_000,
        method="multi",
    )

    with engine.begin() as connection:
        result = connection.execute(
            text(
                """
                SELECT COUNT(*)
                FROM uplift.raw_customers
                WHERE source_file = :source
                """
            ),
            {"source": source_file},
        )
        return int(result.scalar_one())


def run_ingest(
    database_url: str,
    raw_path: str,
    sample_rows: int | None = None,
) -> int:
    df = read_criteo(raw_path, nrows=sample_rows)
    return ingest_to_postgres(
        df=df,
        database_url=database_url,
        source_file=Path(raw_path).name,
    )