"""Metrics for the paper's subject-wise five-fold validation protocol."""

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

METRICS = ("win_accuracy", "win_macro_f1", "sub_accuracy", "sub_macro_f1")
NOTICE = (
    "Each validation fold is used for both epoch selection and reporting. "
    "These scores are not independent test estimates."
)


def classification_metrics(logits, labels, subjects):
    """Aggregate raw logits, giving each subject one vote in subject metrics."""
    logits = np.asarray(logits, dtype=np.float64)
    labels, subjects = np.asarray(labels), np.asarray(subjects)
    if logits.shape != (len(labels), 2) or labels.shape != subjects.shape or labels.ndim != 1:
        raise ValueError("Expected N x 2 logits and N labels and subject indices")
    if not len(labels) or not np.isfinite(logits).all() or not np.isin(labels, [0, 1]).all():
        raise ValueError("Expected finite predictions and binary labels")

    unique, first, inverse, counts = np.unique(
        subjects, return_index=True, return_inverse=True, return_counts=True
    )
    truth = labels[first]
    if not np.array_equal(truth[inverse], labels):
        raise ValueError("Inconsistent labels within a subject")
    totals = np.zeros((len(unique), 2), dtype=np.float64)
    np.add.at(totals, inverse, logits)
    means = totals / counts[:, None]
    metrics = {}
    for prefix, y, scores in (("win", labels, logits), ("sub", truth, means)):
        prediction = scores.argmax(axis=1)
        metrics[f"{prefix}_accuracy"] = float(accuracy_score(y, prediction))
        metrics[f"{prefix}_macro_f1"] = float(
            f1_score(y, prediction, labels=[0, 1], average="macro", zero_division=0)
        )
    return metrics


def selection_score(metrics):
    return 0.4 * metrics["win_accuracy"] + 0.6 * metrics["win_macro_f1"]


def aggregate(rows):
    """Return equal-fold means and population standard deviations, as fractions."""
    if len(rows) != 5:
        raise ValueError("A full report requires five folds")
    result = {}
    for key in METRICS:
        values = [row[key] for row in rows]
        result[key] = {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=0))}
    return result
