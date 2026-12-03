# Detection metrics. The attack class is positive (y = 1).
import numpy as np
from sklearn.metrics import (average_precision_score, f1_score, matthews_corrcoef,
                             precision_recall_curve, roc_auc_score)


# Threshold that maximises F1 on the given data (used on the validation set only).
def best_threshold(y, score):
    precision, recall, thresholds = precision_recall_curve(y, score)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


# All metrics for one model on one dataset. `table` holds the helper columns
# Label, port and has_tcp; `score` is the model's attack score.
def evaluate(table, score, threshold):
    y = table["y"].to_numpy()
    pred = (score >= threshold).astype(int)
    benign = y == 0
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & benign).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & benign).sum())

    def alarm_rate(mask):
        return float(pred[benign & mask].mean())

    return {
        "recall_hulk": float(pred[table["Label"] == "DoS Hulk"].mean()),
        "recall_ftp": float(pred[table["Label"] == "FTP-Patator"].mean()),
        "recall": tp / (tp + fn),
        "precision": tp / max(tp + fp, 1),
        "f1": float(f1_score(y, pred)),
        "accuracy": (tp + tn) / len(y),
        "balanced_accuracy": 0.5 * (tp / (tp + fn) + tn / (tn + fp)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "roc_auc": float(roc_auc_score(y, score)),
        "pr_auc": float(average_precision_score(y, score)),
        "fpr": fp / (fp + tn),
        "fnr": fn / (tp + fn),
        "specificity": tn / (tn + fp),
        "fpr_tcp": alarm_rate(table["has_tcp"].to_numpy()),
        "fpr_port80": alarm_rate(table["port"].to_numpy() == 80),
        "fpr_port21": alarm_rate(table["port"].to_numpy() == 21),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


# 95% Wilson confidence interval for the proportion k/n.
def wilson_interval(k, n, z=1.96):
    p = k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, mid - half), min(1.0, mid + half)
