"""Estimator configurations for the approval benchmark."""

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from .schema import CATEGORICAL, NUMERIC

BASELINE = "most_frequent"
MODEL_NAMES = {
    BASELINE: "Most frequent",
    "logistic_regression": "Logistic regression",
    "random_forest": "Random forest",
    "linear_svm": "Linear SVM",
}


def make_pipeline(estimator, *, scale):
    numeric_steps = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="__missing__",
                                 keep_empty_features=True)),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocess = ColumnTransformer([
        ("numeric", Pipeline(numeric_steps), NUMERIC),
        ("categorical", categorical, CATEGORICAL),
    ])
    return Pipeline([("preprocess", preprocess), ("classifier", estimator)])


def build_models(seed):
    classifiers = {
        BASELINE: (DummyClassifier(strategy="most_frequent"), False),
        "logistic_regression": (LogisticRegression(C=1.0, max_iter=1000, random_state=seed), True),
        "random_forest": (RandomForestClassifier(n_estimators=100, random_state=seed), False),
        "linear_svm": (SVC(C=1.0, kernel="linear", random_state=seed), True),
    }
    return {
        name: make_pipeline(estimator, scale=scale)
        for name, (estimator, scale) in classifiers.items()
    }


def approval_scores(model, features):
    """Return positive-class ranking scores and the name of their scale."""
    if hasattr(model, "predict_proba"):
        positive_column = model.classes_.tolist().index(1)
        return model.predict_proba(features)[:, positive_column], "approval_probability"
    return model.decision_function(features), "approval_margin"
