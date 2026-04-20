from __future__ import annotations

from typing import Any

import numpy as np
import torch
from sklearn.metrics import confusion_matrix


# Run the model across a dataloader and collect the true labels along with
# the predicted class for each sample.
def get_predictions(model: torch.nn.Module, dataloader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_preds: list[int] = []
    all_labels: list[int] = []

    # Turn off gradient tracking because this is inference only.
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())

    return np.array(all_labels), np.array(all_preds)


# Compute the core binary classification metrics from the model outputs.
# The confusion matrix is unpacked into TN, FP, FN, and TP so the summary
# statistics are easy to calculate and save.
def compute_metrics(labels: np.ndarray, preds: np.ndarray) -> dict[str, Any]:
    cm = confusion_matrix(labels, preds)
    tn, fp, fn, tp = cm.ravel()

    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    return {
        "confusion_matrix": cm.tolist(),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


# Print the metric summary in a readable format for quick terminal checks.
def print_metrics(metrics: dict[str, Any]) -> None:
    print("Confusion Matrix:")
    print(metrics["confusion_matrix"])
    print(f"Accuracy : {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall   : {metrics['recall']:.4f}")
    print(f"F1 Score : {metrics['f1']:.4f}")
