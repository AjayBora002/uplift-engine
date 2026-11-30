import numpy as np

from uplift_engine.evaluation.metrics import evaluate_uplift_model


def test_evaluate_uplift_model_runs():
    rng = np.random.default_rng(42)
    n_rows = 1000

    treatment = rng.integers(0, 2, n_rows)
    uplift = rng.normal(size=n_rows)
    outcome = (rng.random(n_rows) < 0.1 + 0.05 * treatment).astype(int)

    result = evaluate_uplift_model(
        y_true=outcome,
        treatment=treatment,
        uplift=uplift,
    )

    assert "qini_auc" in result["summary"]
    assert "uplift_auc" in result["summary"]
    assert len(result["deciles"]) == 10