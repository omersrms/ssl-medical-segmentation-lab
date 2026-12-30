"""Segmentation (Dice, IoU, Precision, Recall) and calibration (ECE, Brier) metrics."""

import numpy as np


def dice_and_iou(probs: np.ndarray, targets: np.ndarray, threshold: float = 0.5, eps: float = 1e-7) -> dict[str, float]:
    preds = (probs >= threshold).astype(np.float32)
    targets = (targets >= 0.5).astype(np.float32)

    tp = float(np.sum(preds * targets))
    fp = float(np.sum(preds * (1.0 - targets)))
    fn = float(np.sum((1.0 - preds) * targets))

    dice = (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps)
    iou = (tp + eps) / (tp + fp + fn + eps)
    precision = (tp + eps) / (tp + fp + eps)
    recall = (tp + eps) / (tp + fn + eps)
    return {
        "dice": round(dice, 4),
        "iou": round(iou, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
    }


def brier_score(probs: np.ndarray, targets: np.ndarray) -> float:
    p = np.clip(probs.astype(np.float64), 0.0, 1.0)
    y = (targets >= 0.5).astype(np.float64)
    return round(float(np.mean((p - y) ** 2)), 5)


def expected_calibration_error(probs: np.ndarray, targets: np.ndarray, n_bins: int = 10) -> float:
    p = np.clip(probs.ravel().astype(np.float64), 0.0, 1.0)
    y = (targets.ravel() >= 0.5).astype(np.float64)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)

    ece = 0.0
    n = len(p)
    for i in range(n_bins):
        mask = (p >= bin_edges[i]) & (p <= bin_edges[i + 1] if i == n_bins - 1 else p < bin_edges[i + 1])
        if np.any(mask):
            bin_conf = float(np.mean(p[mask]))
            bin_acc = float(np.mean(y[mask]))
            ece += (np.sum(mask) / n) * abs(bin_acc - bin_conf)
    return round(float(ece), 5)
