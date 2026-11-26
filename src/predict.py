"""Predict recorded approval status from one raw applicant JSON object."""

import argparse
import json
from pathlib import Path
import sys

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pipelines import approval_scores
from src.schema import FEATURES, prepare_features


def predict_applicant(model, applicant):
    if not isinstance(applicant, dict):
        raise ValueError("Applicant JSON must be an object")
    unexpected = set(applicant) - set(FEATURES)
    if unexpected:
        raise ValueError(f"Unexpected feature columns: {', '.join(sorted(unexpected))}")
    for column, value in applicant.items():
        if isinstance(value, bool) or not isinstance(value, (str, int, float, type(None))):
            raise ValueError(f"{column} must contain a text value, number, or null")
    features = prepare_features(pd.DataFrame([applicant]))
    label = int(model.predict(features)[0])
    scores, score_type = approval_scores(model, features)
    return {"predicted_loan_status": "Y" if label == 1 else "N",
            "score_type": score_type, "approval_score": float(scores[0])}


def load_pipeline(path):
    if path.suffix != ".joblib":
        raise ValueError("Use a benchmark pipeline artifact ending in .joblib")
    model = joblib.load(path)
    if not isinstance(model, Pipeline) or set(model.named_steps) != {"preprocess", "classifier"}:
        raise ValueError("Artifact must contain a fitted benchmark pipeline")
    check_is_fitted(model)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path,
                        help="Path to a trusted .joblib artifact from training")
    parser.add_argument("--input", required=True, type=Path, help="Path to raw applicant JSON")
    args = parser.parse_args()
    try:
        applicant = json.loads(args.input.read_text(encoding="utf-8"))
        prediction = predict_applicant(load_pipeline(args.model), applicant)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(prediction, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
