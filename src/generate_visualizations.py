"""Render benchmark figures from stored predictions and development rows."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pipelines import MODEL_NAMES
from src.schema import ID, TARGET

ROOT = Path(__file__).resolve().parents[1]
COLORS = {"N": "#ae4343", "Y": "#197b6e", "missing": "#727b8e"}


def save(figure, output, name):
    figure.tight_layout()
    figure.savefig(output / f"{name}.png", dpi=160, bbox_inches="tight")
    plt.close(figure)


def plot_development(data, output):
    counts = data[TARGET].value_counts().reindex(["N", "Y"], fill_value=0)
    fig, ax = plt.subplots(figsize=(5, 3.2))
    bars = ax.bar(["Rejected (N)", "Approved (Y)"], counts, color=[COLORS["N"], COLORS["Y"]])
    ax.bar_label(bars, padding=3)
    ax.set(ylim=(0, max(counts) * 1.15), ylabel="Applications",
           title=f"Recorded loan status | development set (n={len(data)})")
    save(fig, output, "loan_status_distribution")

    group_order = ["0", "1", "Missing"]
    groups = data["Credit_History"].replace({"0.0": "0", "1.0": "1"}).fillna("Missing")
    counts = pd.crosstab(groups, data[TARGET]).reindex(index=group_order, columns=["N", "Y"],
                                                      fill_value=0)
    totals = counts.sum(axis=1)
    rates = counts.div(totals.replace(0, np.nan), axis=0)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    rates.plot.bar(stacked=True, ax=ax, color=[COLORS["N"], COLORS["Y"]], rot=0)
    ax.set_xticks(range(len(group_order)), [f"{group}\n(n={totals[group]})" for group in group_order])
    ax.set(xlabel="", ylabel="Share of applications",
           ylim=(0, 1), title="Recorded status by credit-history code | development set")
    ax.legend(["Rejected (N)", "Approved (Y)"], loc="upper center", bbox_to_anchor=(0.5, -0.22),
              ncols=2)
    save(fig, output, "credit_history_status")

    complete = data.dropna(subset=["ApplicantIncome", "LoanAmount"])
    fig, ax = plt.subplots(figsize=(6, 4))
    for label, name in [("N", "Rejected (N)"), ("Y", "Approved (Y)")]:
        rows = complete.loc[complete[TARGET] == label]
        ax.scatter(rows["ApplicantIncome"], rows["LoanAmount"], s=16,
                   alpha=0.48, color=COLORS[label], label=name)
    ax.set(xlabel="Applicant income (source units)", ylabel="Loan amount (thousands)",
           title=f"Income and loan amount | development set\n{len(complete)} complete pairs")
    ax.legend()
    save(fig, output, "income_vs_loan")


def plot_performance(metrics, predictions, output):
    results = metrics["models"]
    names = [MODEL_NAMES[model] for model in results]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    positions = np.arange(len(names))
    for offset, key, label in [(-0.18, "macro_f1", "Macro F1"),
                               (0.18, "average_precision", "Approval average precision")]:
        values = [result["cv"][key] for result in results.values()]
        ax.bar(positions + offset, [value["mean"] for value in values], width=0.34,
               yerr=[value["std"] for value in values], capsize=3, label=label)
    ax.set_xticks(positions, names)
    ax.set(ylim=(0, 1.06), ylabel="Mean score ± fold SD", title="Five-fold development CV")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncols=2)
    save(fig, output, "model_comparison")

    fig, axes = plt.subplots(2, 2, figsize=(7.5, 6.8))
    vmax = max(np.max(result["holdout"]["confusion_matrix"]) for result in results.values())
    for ax, (model, result) in zip(axes.flat, results.items()):
        display = ConfusionMatrixDisplay(np.asarray(result["holdout"]["confusion_matrix"]),
                                         display_labels=["N", "Y"])
        display.plot(ax=ax, cmap="Blues", colorbar=False, im_kw={"vmin": 0, "vmax": vmax})
        ax.set_title(MODEL_NAMES[model])
    fig.suptitle(f"Internal holdout | confusion matrices (n={metrics['holdout_rows']})")
    save(fig, output, "confusion_matrices")

    roc_fig, roc_ax = plt.subplots(figsize=(6, 4.3))
    pr_fig, pr_ax = plt.subplots(figsize=(6, 4.3))
    for model, name in MODEL_NAMES.items():
        rows = predictions.loc[predictions["model"] == model]
        RocCurveDisplay.from_predictions(rows["actual"], rows["approval_score"],
                                         name=name, pos_label=1, ax=roc_ax)
        PrecisionRecallDisplay.from_predictions(rows["actual"], rows["approval_score"],
                                                 name=name, pos_label=1, ax=pr_ax)
    prevalence = predictions.loc[predictions["model"] == next(iter(results)), "actual"].mean()
    pr_ax.axhline(prevalence, ls="--", color=COLORS["missing"], label=f"Y prevalence ({prevalence:.3f})")
    roc_ax.set_title("Internal holdout | ROC (positive class: Y)")
    pr_ax.set_title("Internal holdout | precision–recall (positive class: Y)")
    roc_ax.legend(loc="lower right", fontsize=8)
    pr_ax.legend(loc="lower left", fontsize=8)
    save(roc_fig, output, "roc_curves")
    save(pr_fig, output, "precision_recall_curves")


def render(run_dir, data_path):
    manifest = json.loads((run_dir / "manifest.json").read_text())
    data = data_path.read_bytes()
    if hashlib.sha256(data).hexdigest() != manifest["dataset_sha256"]:
        raise ValueError("CSV checksum does not match this run")
    metrics = json.loads((run_dir / "metrics.json").read_text())
    predictions = pd.read_csv(run_dir / "predictions.csv")
    raw = pd.read_csv(BytesIO(data), dtype={ID: "string", "Credit_History": "string"})
    development = raw.loc[raw[ID].str.strip().isin(manifest["development_ids"])]
    output = run_dir / "figures"
    output.mkdir(exist_ok=True)
    plot_development(development, output)
    plot_performance(metrics, predictions, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw/loan_data.csv")
    args = parser.parse_args()
    try:
        render(args.run_dir, args.data)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Saved figures to {args.run_dir / 'figures'}")


if __name__ == "__main__":
    main()
