"""Multi-seed synthetic lesion phantom verification for SSL metrics & pseudo-labeling."""

import numpy as np
from metrics import brier_score, dice_and_iou, expected_calibration_error
from pseudo_label import confidence_aware_pseudo_label
from reproducibility import hash_config, seed_everything


def make_synthetic_phantom(size: int = 128, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    yy, xx = np.ogrid[:size, :size]
    cy, cx = rng.integers(36, size - 36, size=2)
    radius = rng.integers(14, 24)
    gt = (((yy - cy) ** 2 + (xx - cx) ** 2) <= radius ** 2).astype(np.float32)

    # Simulated teacher & auxiliary-view predicted probability maps
    teacher_logits = (gt * 4.2 - 2.1) + rng.normal(0.0, 0.75, size=(size, size))
    aux_logits = (gt * 3.9 - 1.95) + rng.normal(0.0, 0.85, size=(size, size))
    teacher_probs = 1.0 / (1.0 + np.exp(-teacher_logits))
    aux_probs = 1.0 / (1.0 + np.exp(-aux_logits))
    return gt, teacher_probs.astype(np.float32), aux_probs.astype(np.float32)


def main() -> None:
    config = {"seeds": [42, 123, 2026], "conf_threshold": 0.80, "size": 128}
    print(f"Experiment Config Hash: {hash_config(config)}")

    results = []
    for seed in config["seeds"]:
        seed_everything(seed)
        gt, teacher_p, aux_p = make_synthetic_phantom(size=config["size"], seed=seed)
        seg = dice_and_iou(teacher_p, gt)
        ece = expected_calibration_error(teacher_p, gt)
        brier = brier_score(teacher_p, gt)
        _, weights = confidence_aware_pseudo_label(teacher_p, aux_p, conf_threshold=config["conf_threshold"])
        coverage = round(float(np.mean(weights > 0)), 4)
        row = {"seed": seed, **seg, "ece": ece, "brier": brier, "pl_coverage": coverage}
        results.append(row)
        print(row)

    mean_dice = float(np.mean([r["dice"] for r in results]))
    std_dice = float(np.std([r["dice"] for r in results]))
    print(f"\n3-Seed Summary -> Dice: {mean_dice:.4f} +/- {std_dice:.4f}")


if __name__ == "__main__":
    main()
