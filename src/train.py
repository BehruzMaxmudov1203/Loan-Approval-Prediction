"""Train and evaluate a reproducible loan approval benchmark."""

import argparse
import hashlib
import json
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory
import warnings

import joblib
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation import evaluate
from src.pipelines import BASELINE, build_models
from src.schema import LABELS, load_dataset

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data/raw/loan_data.csv"
SCORING = {"macro_f1": "f1_macro", "average_precision": "average_precision",
           "roc_auc": "roc_auc", "accuracy": "accuracy"}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def train(data_path, output_dir, seed=42):
    if output_dir.exists():
        raise FileExistsError(f"Output exists: {output_dir}. Choose a new run directory.")

    data = data_path.read_bytes()
    features, target, ids = load_dataset(BytesIO(data))
    development, holdout = train_test_split(
        features.index, test_size=0.2, random_state=seed, stratify=target
    )
    x_dev, y_dev = features.loc[development], target.loc[development]
    x_test, y_test = features.loc[holdout], target.loc[holdout]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = list(cv.split(x_dev, y_dev))
    models = build_models(seed)
    metrics = {"positive_class": "Y", "confusion_matrix_order": ["N", "Y"],
               "development_rows": len(development), "holdout_rows": len(holdout), "models": {}}
    results = metrics["models"]
    manifest = {
        "dataset_sha256": hashlib.sha256(data).hexdigest(),
        "python": platform.python_version(),
        "packages": {name: version(name) for name in
                     ("numpy", "scipy", "pandas", "scikit-learn", "joblib", "matplotlib")},
        "seed": seed,
        "holdout_fraction": 0.2,
        "selection_rule": "Highest mean development CV macro F1, then approval average precision",
        "label_encoding": LABELS,
        "development_ids": ids.loc[development].tolist(),
        "holdout_ids": ids.loc[holdout].tolist(),
        "cv_validation_ids": [ids.loc[development[validation]].tolist() for _, validation in folds],
        "models": {},
    }
    metrics["run"] = {key: manifest[key] for key in ("dataset_sha256", "python", "packages",
                                                     "seed", "holdout_fraction", "selection_rule")}

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".loan-training-", dir=output_dir.parent) as temp_dir:
        run_dir = Path(temp_dir) / "run"
        models_dir = run_dir / "models"
        models_dir.mkdir(parents=True)
        predictions = []
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            for name, model in models.items():
                cv_result = cross_validate(model, x_dev, y_dev, cv=folds,
                                           scoring=SCORING, error_score="raise")
                results[name] = {"cv": {
                    key: {"mean": float(cv_result[f"test_{key}"].mean()),
                          "std": float(cv_result[f"test_{key}"].std(ddof=1)),
                          "folds": cv_result[f"test_{key}"].tolist()}
                    for key in SCORING
                }}

            selected = max(
                (name for name in models if name != BASELINE),
                key=lambda name: (results[name]["cv"]["macro_f1"]["mean"],
                                  results[name]["cv"]["average_precision"]["mean"]),
            )
            metrics["selected_model"] = selected
            manifest["selected_model"] = selected

            for name, model in models.items():
                model.fit(x_dev, y_dev)
                report, labels, scores, score_type = evaluate(model, x_test, y_test)
                results[name]["holdout"] = report
                artifact = models_dir / f"{name}.joblib"
                joblib.dump(model, artifact)
                numeric = model.named_steps["preprocess"].named_transformers_["numeric"]
                manifest["models"][name] = {
                    "artifact": str(artifact.relative_to(run_dir)),
                    "score_type": score_type,
                    "parameters": model.named_steps["classifier"].get_params(),
                    "numeric_scaling": "scale" in numeric.named_steps,
                }
                predictions.append(pd.DataFrame({
                    "loan_id": ids.loc[holdout].to_numpy(), "model": name,
                    "actual": y_test.to_numpy(), "predicted": labels, "approval_score": scores,
                }))

        write_json(run_dir / "metrics.json", metrics)
        write_json(run_dir / "manifest.json", manifest)
        pd.concat(predictions, ignore_index=True).to_csv(run_dir / "predictions.csv", index=False)
        run_dir.rename(output_dir)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/benchmark")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        metrics = train(args.data, args.output_dir, args.seed)
    except (OSError, ValueError, ConvergenceWarning) as error:
        parser.exit(1, f"{error}\n")
    print(f"Selected by development CV: {metrics['selected_model']}")
    print(f"Saved benchmark to {args.output_dir}")


if __name__ == "__main__":
    main()
