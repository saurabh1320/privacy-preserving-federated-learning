"""Evaluation metrics matching the notebook's probability-based evaluation."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)


def evaluate_model(y_true, probabilities, title: str = "Model") -> dict[str, float | str]:
    predictions = np.argmax(probabilities, axis=1)
    accuracy = accuracy_score(y_true, predictions)
    balanced_accuracy = balanced_accuracy_score(y_true, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, predictions, average="macro", zero_division=0
    )
    try:
        auc = roc_auc_score(y_true, probabilities, multi_class="ovr", average="macro")
    except Exception:
        auc = np.nan
    return {
        "Model": title,
        "Accuracy": accuracy,
        "Balanced_Accuracy": balanced_accuracy,
        "Macro_Precision": precision,
        "Macro_Recall": recall,
        "Macro_F1": f1,
        "ROC_AUC_OVR": auc,
    }


def classification_outputs(y_true, probabilities, class_names=None):
    predictions = np.argmax(probabilities, axis=1)
    return {
        "report": classification_report(
            y_true, predictions, target_names=class_names, zero_division=0, output_dict=True
        ),
        "confusion_matrix": confusion_matrix(y_true, predictions),
    }
