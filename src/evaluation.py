"""Metrics shared by cross-validation and the held-out benchmark."""

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

from .pipelines import approval_scores


def summarize(target, prediction, scores):
    precision, recall, f1, support = precision_recall_fscore_support(
        target, prediction, labels=[0, 1], zero_division=0
    )
    return {
        "accuracy": accuracy_score(target, prediction),
        "macro_f1": f1_score(target, prediction, labels=[0, 1], average="macro", zero_division=0),
        "roc_auc": roc_auc_score(target, scores),
        "average_precision": average_precision_score(target, scores, pos_label=1),
        "confusion_matrix": confusion_matrix(target, prediction, labels=[0, 1]).tolist(),
        "per_class": {
            label: {
                "precision": float(precision[index]), "recall": float(recall[index]),
                "f1": float(f1[index]), "support": int(support[index]),
            }
            for index, label in enumerate(["N", "Y"])
        },
    }


def evaluate(model, features, target):
    prediction = model.predict(features)
    scores, score_type = approval_scores(model, features)
    return summarize(target, prediction, scores), prediction, scores, score_type
