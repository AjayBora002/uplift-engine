import numpy as np
import pandas as pd
from sklift.metrics import (
    qini_auc_score,
    qini_curve,
    uplift_auc_score,
    uplift_at_k,
)


def bootstrap_qini_ci(
    y_true,
    treatment,
    uplift,
    n_boot: int = 200,
    alpha: float = 0.05,
    random_state: int = 42,
):
    rng = np.random.default_rng(random_state)
    scores = []

    y_true = np.asarray(y_true)
    treatment = np.asarray(treatment)
    uplift = np.asarray(uplift)

    for _ in range(n_boot):
        sample_indices = rng.choice(
            len(y_true),
            size=len(y_true),
            replace=True,
        )

        scores.append(
            qini_auc_score(
                y_true[sample_indices],
                uplift[sample_indices],
                treatment[sample_indices],
            )
        )

    lower = np.quantile(scores, alpha / 2)
    upper = np.quantile(scores, 1 - alpha / 2)

    return float(lower), float(upper)


def uplift_by_decile(
    y_true,
    treatment,
    uplift,
    n_deciles: int = 10,
) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "outcome": y_true,
            "treatment": treatment,
            "uplift": uplift,
        }
    )

    df["decile"] = pd.qcut(
        df["uplift"].rank(method="first", ascending=False),
        q=n_deciles,
        labels=False,
    ) + 1

    result = df.groupby("decile").apply(
        lambda group: pd.Series(
            {
                "customers": len(group),
                "treated_conversion_rate": group.loc[
                    group["treatment"] == 1, "outcome"
                ].mean(),
                "control_conversion_rate": group.loc[
                    group["treatment"] == 0, "outcome"
                ].mean(),
                "observed_uplift": (
                    group.loc[group["treatment"] == 1, "outcome"].mean()
                    - group.loc[group["treatment"] == 0, "outcome"].mean()
                ),
                "mean_predicted_uplift": group["uplift"].mean(),
            }
        ),
        include_groups=False,
    )

    return result.reset_index()


def evaluate_uplift_model(y_true, treatment, uplift) -> dict:
    qini = float(qini_auc_score(y_true, uplift, treatment))
    auuc = float(uplift_auc_score(y_true, uplift, treatment))
    uplift_30 = float(
        uplift_at_k(
            y_true=y_true,
            uplift=uplift,
            treatment=treatment,
            strategy="overall",
            k=0.3,
        )
    )

    qini_lower, qini_upper = bootstrap_qini_ci(
        y_true=y_true,
        treatment=treatment,
        uplift=uplift,
    )

    deciles = uplift_by_decile(y_true, treatment, uplift)

    return {
        "summary": {
            "qini_auc": qini,
            "uplift_auc": auuc,
            "uplift_at_30_percent": uplift_30,
            "qini_ci_lower": qini_lower,
            "qini_ci_upper": qini_upper,
        },
        "deciles": deciles.to_dict(orient="records"),
    }


def get_qini_curve(y_true, treatment, uplift) -> dict:
    x_values, y_values = qini_curve(y_true, uplift, treatment)

    return {
        "x": list(x_values),
        "y": list(y_values),
    }