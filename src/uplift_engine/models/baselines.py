import lightgbm as lgb
import numpy as np


class ResponseModel:
    """Naive conversion model. Predicts P(Y=1 | X), not uplift."""

    def __init__(self):
        self.model = lgb.LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            random_state=42,
            verbose=-1,
        )

    def fit(self, X, y, treatment=None):
        self.model.fit(X, y)
        return self

    def predict_uplift(self, X):
        return self.model.predict_proba(X)[:, 1]


class SLearner:
    """Single outcome model with treatment included as a feature."""

    def __init__(self):
        self.model = lgb.LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            random_state=42,
            verbose=-1,
        )

    def fit(self, X, y, treatment):
        X_with_treatment = np.column_stack([X, treatment])
        self.model.fit(X_with_treatment, y)
        return self

    def predict_uplift(self, X):
        n_rows = X.shape[0]

        X_treated = np.column_stack([X, np.ones(n_rows)])
        X_control = np.column_stack([X, np.zeros(n_rows)])

        treated_probability = self.model.predict_proba(X_treated)[:, 1]
        control_probability = self.model.predict_proba(X_control)[:, 1]

        return treated_probability - control_probability


class TLearner:
    """Separate outcome models for treated and control groups."""

    def __init__(self):
        self.model_treated = lgb.LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            random_state=42,
            verbose=-1,
        )

        self.model_control = lgb.LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            random_state=42,
            verbose=-1,
        )

    def fit(self, X, y, treatment):
        treated_mask = treatment == 1
        control_mask = treatment == 0

        self.model_treated.fit(X[treated_mask], y[treated_mask])
        self.model_control.fit(X[control_mask], y[control_mask])

        return self

    def predict_uplift(self, X):
        treated_probability = self.model_treated.predict_proba(X)[:, 1]
        control_probability = self.model_control.predict_proba(X)[:, 1]

        return treated_probability - control_probability