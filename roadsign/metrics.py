"""Evaluation metrics for both tasks."""
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def calculate_metrics(class_targets, class_predictions,
                      occ_targets, occ_predictions):
    class_accuracy = accuracy_score(class_targets, class_predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        occ_targets, occ_predictions, average="binary", zero_division=0
    )
    return {
        "sign_accuracy": float(class_accuracy),
        "occlusion_precision": float(precision),
        "occlusion_recall": float(recall),
        "occlusion_f1": float(f1),
    }
