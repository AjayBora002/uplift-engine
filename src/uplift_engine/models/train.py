import os
from pathlib import Path

import joblib
import mlflow
import pandas as pd
from sqlalchemy import create_engine, text

from uplift_engine.config import get_config
from uplift_engine.data.features import make_splits, prepare_matrix
from uplift_engine.models.baselines import ResponseModel, SLearner, TLearner
from uplift_engine.models.uplift_models import (
    CausalForestUplift,
    ClassTransformationUplift,
    XLearner,
)
from uplift_engine.evaluation.metrics import evaluate_uplift_model

MODEL_REGISTRY = {
    "response": ResponseModel,
    "s_learner": SLearner,
    "t_learner": TLearner,
    "x_learner": XLearner,
    "class_transformation": ClassTransformationUplift,
    "causal_forest": CausalForestUplift,
}


def load_from_postgres(database_url: str, limit: int | None = None) -> pd.DataFrame:
    engine = create_engine(database_url)

    query = """
        SELECT
            customer_id,
            feature_1 AS f0,
            feature_2 AS f1,
            feature_3 AS f2,
            feature_4 AS f3,
            feature_5 AS f4,
            feature_6 AS f5,
            feature_7 AS f6,
            feature_8 AS f7,
            feature_9 AS f8,
            feature_10 AS f9,
            feature_11 AS f10,
            treatment,
            conversion
        FROM uplift.raw_customers
    """

    if limit:
        query += f" LIMIT {int(limit)}"

    return pd.read_sql(text(query), engine)


def train_model(
    model_name: str,
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    config: dict,
):
    X_train, treatment_train, outcome_train = prepare_matrix(train_df)
    X_validation, treatment_validation, outcome_validation = prepare_matrix(
        validation_df
    )

    model_class = MODEL_REGISTRY[model_name]
    model = model_class()
    model.fit(X_train, outcome_train, treatment_train)

    uplift_predictions = model.predict_uplift(X_validation)

    metrics = evaluate_uplift_model(
        y_true=outcome_validation,
        treatment=treatment_validation,
        uplift=uplift_predictions,
    )

    mlflow.set_tracking_uri(
        os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
    )

    with mlflow.start_run(run_name=model_name) as run:
        mlflow.log_param("model", model_name)
        mlflow.log_param("train_rows", len(train_df))
        mlflow.log_param("validation_rows", len(validation_df))

        for metric_name, metric_value in metrics["summary"].items():
            mlflow.log_metric(metric_name, metric_value)

        artifact_dir = Path("artifacts/models") / run.info.run_id
        artifact_dir.mkdir(parents=True, exist_ok=True)

        model_path = artifact_dir / "model.joblib"
        joblib.dump(model, model_path)

        mlflow.log_artifact(str(model_path), artifact_path="model")
        mlflow.log_dict(metrics["deciles"], "uplift_by_decile.json")

    return {
        "run_id": run.info.run_id,
        "model_name": model_name,
        "model_path": str(model_path),
        "metrics": metrics,
    }


def train_all_models(database_url: str, sample_rows: int | None = None):
    config = get_config()

    df = load_from_postgres(database_url, sample_rows)

    train_df, validation_df, test_df = make_splits(
        df,
        random_state=config["data"]["random_seed"],
        test_size=config["data"]["test_size"],
        validation_size=config["data"]["validation_size"],
    )

    results = {}

    for model_name in MODEL_REGISTRY:
        print(f"Training: {model_name}")

        results[model_name] = train_model(
            model_name=model_name,
            train_df=train_df,
            validation_df=validation_df,
            config=config,
        )

    return results