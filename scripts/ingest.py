import argparse
import os

from uplift_engine.config import get_config
from uplift_engine.data.ingest import run_ingest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--rows",
        type=int,
        default=None,
        help="Number of rows to ingest for development.",
    )

    args = parser.parse_args()

    config = get_config()
    database_url = os.environ["DATABASE_URL"]

    ingested_rows = run_ingest(
        database_url=database_url,
        raw_path=config["data"]["raw_path"],
        sample_rows=args.rows,
    )

    print(f"Ingested {ingested_rows} rows.")


if __name__ == "__main__":
    main()