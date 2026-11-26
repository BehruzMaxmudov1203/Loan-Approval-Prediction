"""Validation and deterministic normalization of the raw application fields."""

import numpy as np
import pandas as pd

TARGET = "Loan_Status"
ID = "Loan_ID"
LABELS = {"N": 0, "Y": 1}
NUMERIC = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term"]
CATEGORICAL = ["Gender", "Married", "Dependents", "Education", "Self_Employed",
               "Credit_History", "Property_Area"]
FEATURES = NUMERIC + CATEGORICAL


def prepare_features(frame):
    missing = set(FEATURES) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing feature columns: {', '.join(sorted(missing))}")

    features = frame.loc[:, FEATURES].copy()
    for column in NUMERIC:
        try:
            values = pd.to_numeric(features[column], errors="raise").astype(float)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{column} must contain numbers or nulls") from error
        if np.isinf(values).any():
            raise ValueError(f"{column} must contain finite numbers or nulls")
        features[column] = values

    for column in CATEGORICAL:
        values = features[column].astype("string").str.strip().replace("", pd.NA)
        if column == "Credit_History":
            values = values.replace({"0.0": "0", "1.0": "1"})
        if values.eq("__missing__").any():
            raise ValueError(f"{column} uses the reserved value __missing__")
        features[column] = values.to_numpy(dtype=object, na_value=np.nan)
    return features


def load_dataset(path):
    frame = pd.read_csv(path, dtype={name: "string" for name in CATEGORICAL + [ID, TARGET]})
    if ID not in frame or TARGET not in frame:
        raise ValueError(f"Dataset must contain {ID} and {TARGET}")
    ids = frame[ID].str.strip()
    if ids.isna().any() or ids.eq("").any() or ids.duplicated().any():
        raise ValueError(f"{ID} must be present and unique")
    if not frame[TARGET].isin(LABELS).all() or set(frame[TARGET]) != set(LABELS):
        raise ValueError(f"{TARGET} must contain both N and Y with no other values")
    return prepare_features(frame), frame[TARGET].map(LABELS).astype(int), ids
