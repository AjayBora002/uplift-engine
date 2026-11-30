import lightgbm as lgb
import numpy as np
from sklift.models import ClassTransformation


class XLearner:
    """Practical X-learner implementation."""

    def __init__(self):
        self.model_treated = self._new_classifier()
        self.model_control = self._new_classifier()

        self.effect_model = lgb.LGBMRegressor(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            random_state=42,
            verbose=-1,
        )

    def _new_classifier(self):
        return lgb.LGBMClassifier(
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

        control_imputed_effect = (
            self.model_treated.predict_proba(X[control_mask])[:, 1]
            - y[control_mask]
        )

        treated_imputed_effect = (
            y[treated_mask]
            - self.model_control.predict_proba(X[treated_mask])[:, 1]
        )

        effect_X = np.vstack([X[control_mask], X[treated_mask]])
        effect_y = np.concatenate(
            [control_imputed_effect, treated_imputed_effect]
        )

        self.effect_model.fit(effect_X, effect_y)
        return self

    def predict_uplift(self, X):
        return self.effect_model.predict(X)


class ClassTransformationUplift:
    """Class-transformation uplift model using scikit-uplift."""

    def __init__(self):
        self.model = ClassTransformation(
            estimator=lgb.LGBMClassifier(
                n_estimators=300,
                learning_rate=0.05,
                num_leaves=31,
                random_state=42,
                verbose=-1,
            )
        )

    def fit(self, X, y, treatment):
        self.model.fit(X, y, treatment=treatment)
        return self

    def predict_uplift(self, X):
        return self.model.predict(X)


class CausalForestUplift:
    """EconML CausalForestDML wrapper."""

    def __init__(self):
        from econml.dml import CausalForestDML

        self.model = CausalForestDML(
            n_estimators=300,
            min_samples_leaf=20,
            max_depth=10,
            random_state=42,
        )

    def fit(self, X, y, treatment):
        self.model.fit(Y=y, T=treatment, X=X)
        return self

    def predict_uplift(self, X):
        return self.model.effect(X)