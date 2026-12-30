"""Confidence-aware pseudo-label generation with consistency weighting."""

import numpy as np


def confidence_aware_pseudo_label(
    teacher_probs: np.ndarray,
    aux_view_probs: np.ndarray,
    conf_threshold: float = 0.80,
    max_fg_ratio: float = 0.35,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate binary pseudo-labels and pixel-wise reliability weights.

    Pixels are retained only where teacher confidence exceeds `conf_threshold`
    (for foreground or background) and weighted by agreement with an auxiliary view.
    """
    agreement = 1.0 - np.abs(teacher_probs - aux_view_probs)
    fg_confident = teacher_probs >= conf_threshold
    bg_confident = teacher_probs <= (1.0 - conf_threshold)
    valid_mask = (fg_confident | bg_confident).astype(np.float32)

    pseudo_labels = (teacher_probs >= 0.5).astype(np.float32)

    # Guardrail against over-prediction collapse on unlabeled images
    fg_ratio = float(np.mean(pseudo_labels * valid_mask))
    if fg_ratio > max_fg_ratio:
        valid_mask *= 0.0

    weights = valid_mask * np.clip(agreement, 0.0, 1.0)
    return pseudo_labels, weights.astype(np.float32)
