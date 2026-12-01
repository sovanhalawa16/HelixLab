import json
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
)
from config import METRICS_PATH, CLASS_LABELS

def evaluate_model(y_true, y_pred, model_type: str = "Random Forest") -> dict:
    labels = CLASS_LABELS
    return {
        "model_type": model_type,
        "accuracy":  float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro":    float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro":        float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(
            y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(
            y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(
            y_true, y_pred, average="weighted", zero_division=0)),
        "per_class": {
            cls: {
                "precision": float(precision_score(y_true, y_pred, labels=[cls], average="macro", zero_division=0)),
                "recall":    float(recall_score(y_true, y_pred, labels=[cls], average="macro", zero_division=0)),
                "f1":        float(f1_score(y_true, y_pred, labels=[cls], average="macro", zero_division=0)),
            } for cls in labels
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "labels": labels,
        "classification_report": classification_report(y_true, y_pred, labels=labels, zero_division=0),
        "classification_report_dict": classification_report(
            y_true, y_pred, labels=labels, output_dict=True, zero_division=0),
        "n_test": int(len(y_true)),
    }

def save_metrics(m: dict):
    with open(METRICS_PATH, "w") as f:
        json.dump(m, f, indent=2)

def load_metrics():
    if not METRICS_PATH.exists():
        return None
    with open(METRICS_PATH) as f:
        return json.load(f)