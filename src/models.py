"""A simple baseline and a gradient boosted model."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from . import config, features


def _with_log_lead(X):
    """The effect of waiting time flattens out: day 2 to day 9 matters more than day 60 to day 67."""
    X = X.copy()
    X["log_lead_days"] = np.log1p(X["lead_days"])
    return X


def fit_logistic(train):
    model = make_pipeline(FunctionTransformer(_with_log_lead), StandardScaler(), LogisticRegression(max_iter=2000))
    return model.fit(train[features.FEATURES], train["no_show"])


def fit_boosting(train):
    model = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=300,
        max_leaf_nodes=16,
        min_samples_leaf=100,
        early_stopping=True,
        validation_fraction=0.15,
        random_state=config.SEED,
    )
    return model.fit(train[features.FEATURES], train["no_show"])


def predict(model, df):
    """Probability that the patient does not come."""
    return model.predict_proba(df[features.FEATURES])[:, 1]
