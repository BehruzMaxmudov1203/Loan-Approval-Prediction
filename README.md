# Loan Approval Prediction

A supervised learning benchmark for predicting recorded loan application status. The target is `Loan_Status`, with `Y` for approval and `N` for rejection. **Approval (`Y`) is the positive class.**

## Data and method

The Analytics Vidhya practice dataset contains 614 labeled applications, including 422 approvals and 192 rejections. The [data documentation](data/README.md) gives the acquisition steps, schema, supported units, and input checksum.

- A stratified 80/20 split with seed 42 yields 491 development rows and 123 internal holdout rows.
- The benchmark compares logistic regression, random forest, and a linear SVM with a most-frequent baseline. All candidates use the same five stratified development folds. The learned model with the highest mean cross-validation macro F1 is selected, with approval average precision as the tie-breaker.
- A fitted scikit-learn pipeline per model handles numeric median imputation and categorical one-hot encoding. Missing categorical values use a separate marker and unseen categories are ignored. Logistic regression and SVM also standardize numeric features. All fitted transforms learn from training rows within each fold. The saved pipelines apply those same transforms to inference inputs.
- After selection, each model is fitted on the development set and evaluated on the internal holdout. ROC-AUC and average precision use approval probabilities or SVM margins. Average precision summarizes the precision–recall curve via recall-weighted precision.

## Benchmark results

| Model | Development CV macro F1, mean ± SD | Holdout macro F1 | Holdout accuracy | Holdout ROC-AUC | Holdout average precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| Most frequent | 0.4070 ± 0.0016 | 0.4087 | 0.6911 | 0.5000 | 0.6911 |
| Logistic regression | 0.7014 ± 0.0862 | 0.8147 | 0.8618 | 0.8433 | 0.9023 |
| Random forest | 0.6859 ± 0.0871 | 0.7604 | 0.8049 | 0.7909 | 0.8585 |
| Linear SVM | 0.7074 ± 0.0890 | 0.8016 | 0.8537 | 0.7833 | 0.8404 |

The selection rule yields **linear SVM**. On the internal holdout it correctly classified 21 of 38 rejections and 84 of 85 approvals. Logistic regression had the higher holdout macro F1, and the development fold variability is large relative to the two models’ mean difference.

[Machine-readable results](reports/benchmark/metrics.json) include per-class precision, recall, F1, and support, plus all confusion matrices and fold scores. [ROC curves](reports/benchmark/roc_curves.png) and [precision–recall curves](reports/benchmark/precision_recall_curves.png) use the same holdout predictions.

![Confusion matrices for the baseline and all three learned models on 123 holdout applications](reports/benchmark/confusion_matrices.png)

### Limitations

The 123-row holdout has 38 rejections and was inspected in an earlier repository version. Fold standard deviations describe variability across development folds. The project has no external or temporal validation, and the timing of the credit-history field relative to the decision is unverified. The models learn patterns in historical decisions, which can encode bias. The data do not measure repayment, default, or future loan performance.

## Reproduce the run

The reported run used the Python version pinned in [.python-version](.python-version) and the dependencies pinned in [requirements.txt](requirements.txt). Use Python 3.12.10 and place the labeled CSV at the documented path before training.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v

python src/train.py --data data/raw/loan_data.csv --output-dir artifacts/benchmark
python src/generate_visualizations.py --run-dir artifacts/benchmark
python src/predict.py --model artifacts/benchmark/models/linear_svm.joblib \
  --input examples/applicant.json
```

Training writes a run manifest, summary metrics, holdout predictions, and fitted pipelines under the output directory. Use a new output path for each repeat. Plotting reads the existing run and checks the CSV hash. Pass `--data` to the plotting command when training with a different CSV path. The inference example is synthetic. Supply all 11 keys and use JSON `null` for unknown values. The CLI returns the predicted historical status and a named score. The SVM score is a margin, and probability scores from other estimators are uncalibrated. Load only pipeline files you generated or trust.

The [analysis notebook](notebooks/loan_approval_analysis.ipynb) reads the same metrics and plots and runs the selected fitted pipeline on the synthetic example when local benchmark artifacts are available. Execute it from the repository root to write the output under the ignored artifacts directory.

```bash
jupyter-execute --output ../artifacts/loan_approval_analysis.ipynb notebooks/loan_approval_analysis.ipynb
```

Project software by Behruz Maxmudov, under the [MIT license](LICENSE).
