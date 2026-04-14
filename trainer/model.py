"""Model definitions for the ensemble trainer."""
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

RF_PARAMS = dict(
    n_estimators=300,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    max_features="sqrt",
    random_state=42,
    n_jobs=-1,
)

GB_PARAMS = dict(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=4,
    min_samples_split=5,
    min_samples_leaf=3,
    subsample=0.8,
    max_features="sqrt",
    random_state=42,
)

DEFAULT_RF_WEIGHT = 0.4
DEFAULT_GB_WEIGHT = 0.6


def build_random_forest(**overrides) -> RandomForestRegressor:
    params = {**RF_PARAMS, **overrides}
    return RandomForestRegressor(**params)


def build_gradient_boosting(**overrides) -> GradientBoostingRegressor:
    params = {**GB_PARAMS, **overrides}
    return GradientBoostingRegressor(**params)


class EnsembleRegressor:
    """Weighted average of Random Forest + Gradient Boosting, trained on log(SalePrice)."""

    def __init__(self, rf_weight: float = DEFAULT_RF_WEIGHT, gb_weight: float = DEFAULT_GB_WEIGHT):
        total = rf_weight + gb_weight
        self.rf_weight = rf_weight / total
        self.gb_weight = gb_weight / total
        self.rf = build_random_forest()
        self.gb = build_gradient_boosting()

    def fit(self, X, y):
        self.rf.fit(X, y)
        self.gb.fit(X, y)
        return self

    def predict_log(self, X):
        return self.rf_weight * self.rf.predict(X) + self.gb_weight * self.gb.predict(X)

    def predict(self, X):
        return np.expm1(self.predict_log(X))
