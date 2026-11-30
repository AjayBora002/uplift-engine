import numpy as np
import pandas as pd


def calibration_by_bin(
    y_true,
    treatment,
    uplift,
    n_bins: int = 10,
) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "outcome": y_true,
            "treatment": treatment,
            "uplift": uplift,
        }
    )

    df["uplift_bin"] = pd.qcut(
        df["uplift"].rank(method="first"),
        q=n_bins,
        labels=False,
    ) + 1

    result = df.groupby("uplift_bin").apply(
        lambda group: pd.Series(
            {
                "customers": len(group),
                "mean_predicted_uplift": group["uplift"].mean(),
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
            }
        ),
        include_groups=False,
    )

    return result.reset_index()