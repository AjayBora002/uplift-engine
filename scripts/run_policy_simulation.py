import argparse
import os

import joblib

from uplift_engine.config import get_config
from uplift_engine.data.features import make_splits, prepare_matrix
from uplift_engine.models.train import load_from_postgres
from uplift_engine.policy.simulator import optimize_cutoff, policy_profit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--budget", type=float, default=100000)
    parser.add_argument("--cost-per-contact", type=float, default=2.0)
    parser.add_argument("--profit-per-conversion", type=float, default=40.0)

    args = parser.parse_args()

    config = get_config()

    df = load_from_postgres(
        os.environ["DATABASE_URL"],
        config["data"]["development_sample_rows"],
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

    uplift_policy = policy_profit(
        uplift=uplift_predictions,
        treatment=treatment_test,
        outcome=outcome_test,
        budget=args.budget,
        cost_per_contact=args.cost_per_contact,
        profit_per_conversion=args.profit_per_conversion,
        strategy="uplift",
    )

    random_policy = policy_profit(
        uplift=uplift_predictions,
        treatment=treatment_test,
        outcome=outcome_test,
        budget=args.budget,
        cost_per_contact=args.cost_per_contact,
        profit_per_conversion=args.profit_per_conversion,
        strategy="random",
    )

    optimized_policy = optimize_cutoff(
        uplift=uplift_predictions,
        treatment=treatment_test,
        outcome=outcome_test,
        budget=args.budget,
        cost_per_contact=args.cost_per_contact,
        profit_per_conversion=args.profit_per_conversion,
    )

    print("Uplift policy:")
    print(uplift_policy)

    print("\nRandom policy:")
    print(random_policy)

    print("\nOptimized policy:")
    print(optimized_policy["best_policy"])


if __name__ == "__main__":
    main()