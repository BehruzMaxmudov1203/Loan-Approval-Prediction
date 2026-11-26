import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.pipelines import MODEL_NAMES, approval_scores, build_models
from src.predict import load_pipeline, predict_applicant
from src.schema import CATEGORICAL, ID, TARGET, load_dataset, prepare_features
from src.train import train


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = json.loads((ROOT / "examples/applicant.json").read_text())


def synthetic_rows():
    rows = []
    for index in range(60):
        accepted = index % 3 != 0
        rows.append({
            **EXAMPLE, ID: f"synthetic-{index}", TARGET: "Y" if accepted else "N",
            "ApplicantIncome": 2000 + index * 50, "LoanAmount": None if index % 7 == 0 else 130,
            "Credit_History": int(accepted), "Property_Area": "Urban" if index % 2 else "Rural",
        })
    return pd.DataFrame(rows)


class SchemaTests(unittest.TestCase):
    def test_dataset_ids_and_target_are_validated(self):
        rows = synthetic_rows()
        with TemporaryDirectory() as directory:
            csv = Path(directory) / "data.csv"
            rows.to_csv(csv, index=False)
            features, target, ids = load_dataset(csv)
            self.assertEqual(set(target), {0, 1})
            self.assertEqual(len(ids.unique()), len(rows))
            self.assertNotIn(ID, features)
            self.assertNotIn(TARGET, features)

            for column, value, message in [
                (ID, rows.loc[1, ID], "must be present and unique"),
                (TARGET, "U", "must contain both N and Y"),
                (TARGET, None, "must contain both N and Y"),
            ]:
                with self.subTest(column=column, value=value):
                    invalid = rows.copy()
                    invalid.loc[0, column] = value
                    invalid.to_csv(csv, index=False)
                    with self.assertRaisesRegex(ValueError, message):
                        load_dataset(csv)

    def test_invalid_inference_features_are_rejected(self):
        model = build_models(42)["logistic_regression"]
        missing = {key: value for key, value in EXAMPLE.items() if key != "LoanAmount"}
        for applicant, message in [
            (missing, "Missing feature columns: LoanAmount"),
            ({**EXAMPLE, TARGET: "Y"}, "Unexpected feature columns: Loan_Status"),
            ({**EXAMPLE, "Gender": ["Female"]}, "Gender must contain"),
            ({**EXAMPLE, "LoanAmount": "invalid"}, "LoanAmount must contain numbers"),
            ({**EXAMPLE, "LoanAmount": float("inf")}, "must contain finite numbers"),
        ]:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                predict_applicant(model, applicant)


class PipelineTests(unittest.TestCase):
    def test_imputation_encoding_and_scaling_fit_only_training_rows(self):
        rows = [
            {**EXAMPLE, "LoanAmount": 100, "Property_Area": "Rural"},
            {**EXAMPLE, "LoanAmount": 300, "Property_Area": "Urban"},
            {**EXAMPLE, "LoanAmount": None, "Property_Area": None},
        ]
        training = prepare_features(pd.DataFrame(rows))
        validation = prepare_features(pd.DataFrame([
            {**EXAMPLE, "LoanAmount": 50_000, "Property_Area": "Unseen"},
            {**EXAMPLE, "LoanAmount": None, "Property_Area": None},
        ]))
        model = build_models(42)["logistic_regression"].fit(training, [0, 1, 1])
        preprocessor = model.named_steps["preprocess"]
        numeric = preprocessor.named_transformers_["numeric"]
        self.assertEqual(numeric.named_steps["impute"].statistics_[2], 200)
        self.assertEqual(numeric.named_steps["scale"].mean_[2], 200)
        categorical = preprocessor.named_transformers_["categorical"]
        categories = categorical.named_steps["encode"].categories_[CATEGORICAL.index("Property_Area")]
        self.assertEqual(set(categories), {"Rural", "Urban", "__missing__"})
        self.assertIn("3+", categorical.named_steps["encode"].categories_[CATEGORICAL.index("Dependents")])
        self.assertEqual(categorical.named_steps["encode"].categories_[CATEGORICAL.index("Self_Employed")],
                         ["__missing__"])
        self.assertTrue(np.isfinite(preprocessor.transform(validation)).all())
        self.assertEqual(len(model.predict(validation)), 2)

    def test_holdout_changes_cannot_affect_selection_or_pipeline_outputs(self):
        rows = synthetic_rows()
        _, holdout = train_test_split(rows.index, test_size=0.2, random_state=42,
                                     stratify=rows[TARGET])
        altered = rows.copy()
        altered.loc[holdout, "Property_Area"] = "Holdout only"
        altered.loc[holdout, "LoanAmount"] = 50_000
        probe = prepare_features(pd.concat([rows, altered], ignore_index=True))
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            original_csv, altered_csv = directory / "original.csv", directory / "altered.csv"
            rows.to_csv(original_csv, index=False)
            altered.to_csv(altered_csv, index=False)

            original_run, altered_run = directory / "original", directory / "altered"
            original = train(original_csv, original_run)
            changed = train(altered_csv, altered_run)
            self.assertEqual(original["selected_model"], changed["selected_model"])

            manifest = json.loads((original_run / "manifest.json").read_text())
            self.assertEqual(set(manifest["holdout_ids"]), set(rows.loc[holdout, ID]))
            for name, details in manifest["models"].items():
                with self.subTest(model=name):
                    self.assertEqual(original["models"][name]["cv"], changed["models"][name]["cv"])
                    original_model = load_pipeline(original_run / details["artifact"])
                    altered_model = load_pipeline(altered_run / details["artifact"])
                    np.testing.assert_array_equal(original_model.named_steps["preprocess"].transform(probe),
                                                  altered_model.named_steps["preprocess"].transform(probe))
                    np.testing.assert_array_equal(original_model.predict(probe), altered_model.predict(probe))
                    np.testing.assert_array_equal(approval_scores(original_model, probe)[0],
                                                  approval_scores(altered_model, probe)[0])

    def test_training_is_repeatable_and_inference_matches_saved_models(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            csv = directory / "data.csv"
            synthetic_rows().to_csv(csv, index=False)
            first, second = directory / "first", directory / "second"
            train(csv, first)
            train(csv, second)
            for filename in ("manifest.json", "metrics.json", "predictions.csv"):
                self.assertEqual((first / filename).read_bytes(), (second / filename).read_bytes())

            manifest = json.loads((first / "manifest.json").read_text())
            self.assertEqual(manifest["dataset_sha256"], hashlib.sha256(csv.read_bytes()).hexdigest())
            development, holdout = set(manifest["development_ids"]), set(manifest["holdout_ids"])
            self.assertFalse(development & holdout)
            self.assertEqual(len(development | holdout), 60)
            self.assertEqual(sorted(sum(manifest["cv_validation_ids"], [])), sorted(development))

            features, target, ids = load_dataset(csv)
            predictions = pd.read_csv(first / "predictions.csv")
            for name in MODEL_NAMES:
                with self.subTest(model=name):
                    model = load_pipeline(first / manifest["models"][name]["artifact"])
                    prior = predictions.loc[predictions["model"] == name]
                    index = pd.Series(ids.index, index=ids).loc[prior["loan_id"]]
                    test = features.loc[index.to_numpy()]
                    np.testing.assert_array_equal(prior["actual"], target.loc[test.index])
                    np.testing.assert_array_equal(model.predict(test), prior["predicted"])
                    scores, score_type = approval_scores(model, test)
                    np.testing.assert_allclose(scores, prior["approval_score"], rtol=0, atol=1e-12)
                    self.assertEqual(score_type, manifest["models"][name]["score_type"])

                    applicant = {**EXAMPLE, "Property_Area": "Unseen", "LoanAmount": None}
                    result = predict_applicant(model, applicant)
                    self.assertIn(result["predicted_loan_status"], {"N", "Y"})
                    self.assertTrue(np.isfinite(result["approval_score"]))

            with self.assertRaises(FileExistsError):
                train(csv, first)

            selected = manifest["selected_model"]
            artifact = first / manifest["models"][selected]["artifact"]
            invocation = subprocess.run([
                sys.executable, "-B", str(ROOT / "src/predict.py"), "--model", str(artifact),
                "--input", str(ROOT / "examples/applicant.json"),
            ], cwd=directory, check=True, capture_output=True, text=True)
            self.assertEqual(json.loads(invocation.stdout), predict_applicant(load_pipeline(artifact), EXAMPLE))
