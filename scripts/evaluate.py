import argparse
import os

import joblib

from uplift_engine.config import get_config
from uplift_engine.data.features import make_splits, prepare_matrix
from uplift_engine.evaluation.metrics import evaluate_uplift_model
from uplift_engine.models.train import load_from_postgres


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--rows", type=int, default=None)

    args = parser.parse_args()

    config = get_config()
    df = load_from_postgres(
        os.environ["DATABASE_URL"],
        args.rows,
    )

    _, _, test_df = make_splits(
        df,
        random_state=config["data"]["random_seed"],
        test_size=config["data"]["test_size"],
        validation_size=config["data"]["validation_size"],
    )

    X_test, treatment_test, outcome_test = prepare_matrix(test_df)

    model = joblib.load(args.model_path)
    uplift_predictions = model.predict_uplift(X_test)

    result = evaluate_uplift_model(
        y_true=outcome_test,
        treatment=treatment_test,
        uplift=uplift_predictions,
    )

    print(result["summary"])
    print(result["deciles"])


if __name__ == "__main__":
    main()