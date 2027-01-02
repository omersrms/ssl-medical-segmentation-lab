# SSL Medical Segmentation Lab (Reproducible PyTorch Template)

[![Synthetic Verification CI](https://github.com/omersrms/ssl-medical-segmentation-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/omersrms/ssl-medical-segmentation-lab/actions/workflows/ci.yml)

A clean, modular, and strictly reproducible PyTorch research template for **confidence-aware semi-supervised medical image segmentation**, inspired by graduate research on mammogram lesion segmentation.

> **Clinical Data Notice:** This repository contains **zero patient data or private clinical images**. All runnable verification scripts operate exclusively on synthetic 2D lesion phantoms to demonstrate methodology, calibration metrics, and multi-seed reproducibility.

---

## Core Components

- **Deterministic Reproducibility (`src/reproducibility.py`):** Unified seeding across Python, NumPy, and PyTorch (`torch.use_deterministic_algorithms`), SHA-256 experiment config hashing, and JSON run manifests.
- **Segmentation & Calibration Metrics (`src/metrics.py`):** Soft/Hard Dice Score, IoU, Precision/Recall, **Expected Calibration Error (ECE)**, and **Brier Score** for probability reliability auditing.
- **Confidence-Aware Pseudo-Labeling (`src/pseudo_label.py`):** Thresholded pseudo-mask generation weighted by teacher-student consistency, with foreground-ratio guardrails to prevent empty-mask or over-prediction collapse.
- **Multi-Seed Synthetic Verification (`src/demo_synthetic_eval.py`):** Evaluates a synthetic probability map pipeline across 3 fixed seeds (`42`, `123`, `2026`) and reports `mean ± std` across all segmentation and calibration metrics.

---

## Quickstart

```bash
pip install -r requirements.txt
python src/demo_synthetic_eval.py
```

### Continuous Verification
GitHub Actions automatically runs `src/demo_synthetic_eval.py` on every push to `main` to verify deterministic multi-seed execution and metric integrity.

---

## Repository Structure

```text
ssl-medical-segmentation-lab/
├── .github/workflows/ci.yml
├── src/
│   ├── reproducibility.py
│   ├── metrics.py
│   ├── pseudo_label.py
│   └── demo_synthetic_eval.py
├── requirements.txt
└── README.md
```
