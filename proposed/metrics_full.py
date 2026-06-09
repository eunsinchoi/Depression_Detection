# -*- coding: utf-8 -*-
"""계획서 §13 지표: AUROC, AUPRC, ECE, Brier, selective prediction."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    roc_auc_score,
)

from baselines.eval_metrics import compute_binary_metrics


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    y = np.asarray(y_true, dtype=np.int64).reshape(-1)
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (p >= lo) & (p < hi if i < n_bins - 1 else p <= hi)
        if not m.any():
            continue
        acc = float((y[m] == (p[m] >= 0.5).astype(int)).mean())
        conf = float(p[m].mean())
        ece += m.mean() * abs(acc - conf)
    return float(ece)


def brier_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    return float(np.mean((p - y) ** 2))


def selective_accuracy(
    y_true: np.ndarray,
    probs: np.ndarray,
    *,
    coverage: float = 0.8,
) -> float:
    """uncertainty 낮은 상위 coverage%만 선택해 accuracy."""
    y = np.asarray(y_true, dtype=np.int64).reshape(-1)
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    conf = np.abs(p - 0.5)
    k = max(1, int(len(p) * coverage))
    idx = np.argsort(-conf)[:k]
    pred = (p[idx] >= 0.5).astype(int)
    return float((pred == y[idx]).mean())


def full_classification_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    thr: float,
    *,
    prefix: str = "test",
) -> dict[str, float]:
    y = np.asarray(y_true, dtype=np.int64).reshape(-1)
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    pred = (p >= thr).astype(np.int64)

    base = compute_binary_metrics(y, pred, prefix="")
    out = {f"test_{k}": v for k, v in base.items()}

    if len(np.unique(y)) >= 2:
        out["test_auroc"] = float(roc_auc_score(y, p))
        out["test_auprc"] = float(average_precision_score(y, p))
    else:
        out["test_auroc"] = float("nan")
        out["test_auprc"] = float("nan")

    out["test_ece"] = expected_calibration_error(y, p)
    out["test_brier"] = brier_score(y, p)
    out["test_selective_acc_80"] = selective_accuracy(y, p, coverage=0.8)
    out["test_f1_macro"] = float(f1_score(y, pred, average="macro", zero_division=0))
    return out
