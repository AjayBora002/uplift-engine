import argparse
import os
from dotenv import load_dotenv
load_dotenv()
from uplift_engine.models.train import train_all_models


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default="all",
        choices=[
            "all",
            "response",
            "s_learner",
            "t_learner",
            "x_learner",
            "class_transformation",
            "causal_forest",
        ],
    )

    parser.add_argument(
        "--sample-rows",
        type=int,
        default=None,
    )

    args = parser.parse_args()

    database_url = os.environ["DATABASE_URL"]

    if args.model == "all":
        results = train_all_models(database_url, args.sample_rows)

        for model_name, result in results.items():
            print(model_name, result["metrics"]["summary"])

    else:
        from uplift_engine.models.train import (
            load_from_postgres,
        )

        from uplift_engine.data.features import make_splits
        from uplift_engine.config import get_config

        config = get_config()
        df = load_from_postgres(database_url, args.sample_rows)

        train_df, validation_df, _ = make_splits(
            df,
            random_state=config["data"]["random_seed"],
            test_size=config["data"]["test_size"],
            validation_size=config["data"]["validation_size"],
        )

        from uplift_engine.models.train import train_model

        result = train_model(
            model_name=args.model,
            train_df=train_df,
            validation_df=validation_df,
            config=config,
        )

        print(result["metrics"]["summary"])


if __name__ == "__main__":
    main()