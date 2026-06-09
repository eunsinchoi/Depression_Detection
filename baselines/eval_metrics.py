# -*- coding: utf-8 -*-
"""이진 분류 평가 지표 + 참가자(patient) 단위 집계 유틸.

`compute_binary_metrics` 출력 스키마(키/값)는 기존 산출물과 동일하게 맞춤:
  accuracy, f1_avg(=macro F1), f1_depressed, f1_non_depressed,
  precision(macro), recall(macro=UA), UA, WA(=accuracy), n, tp, tn, fp, fn
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def compute_binary_metrics(labels: np.ndarray, preds: np.ndarray, *, prefix: str = "") -> dict[str, float | int]:
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    p = np.asarray(preds, dtype=np.int64).reshape(-1)

    cm = confusion_matrix(y, p, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    acc = float(accuracy_score(y, p))
    prec_macro = float(precision_score(y, p, labels=[0, 1], average="macro", zero_division=0))
    rec_macro = float(recall_score(y, p, labels=[0, 1], average="macro", zero_division=0))
    f1_per = f1_score(y, p, labels=[0, 1], average=None, zero_division=0)
    f1_non_dep = float(f1_per[0])
    f1_dep = float(f1_per[1])
    f1_avg = float((f1_non_dep + f1_dep) / 2.0)

    out: dict[str, float | int] = {
        "accuracy": acc,
        "f1_avg": f1_avg,
        "f1_depressed": f1_dep,
        "f1_non_depressed": f1_non_dep,
        "precision": prec_macro,
        "recall": rec_macro,
        "UA": rec_macro,   # unweighted average recall (balanced accuracy)
        "WA": acc,         # weighted accuracy == overall accuracy
        "n": int(len(y)),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }
    if prefix:
        out = {f"{prefix}_{k}": v for k, v in out.items()}
    return out


def apply_threshold(probs: np.ndarray, thr: float = 0.5) -> np.ndarray:
    return (np.asarray(probs, dtype=np.float64).reshape(-1) >= float(thr)).astype(np.int64)


def _pid_key(pid: Any) -> Any:
    s = str(pid).strip()
    return int(float(s)) if s.lstrip("-").replace(".", "", 1).isdigit() else s


def aggregate_predictions_by_participant(
    pids: list,
    labels: np.ndarray,
    probs: np.ndarray,
    *,
    weights: np.ndarray | None = None,
) -> tuple[list, np.ndarray, np.ndarray]:
    """세그먼트 예측을 participant 단위로 집계 (확률 (가중)평균, 라벨 다수결).

    반환: (pid_order, y_pid[int64], prob_pid[float64])
    """
    y = np.asarray(labels).reshape(-1)
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    w = np.ones_like(p) if weights is None else np.clip(np.asarray(weights, dtype=np.float64).reshape(-1), 1e-6, None)

    groups: dict[Any, list[int]] = defaultdict(list)
    for i, pid in enumerate(pids):
        groups[_pid_key(pid)].append(i)

    pid_order, y_pid, p_pid = [], [], []
    for pid in sorted(groups.keys(), key=lambda x: (isinstance(x, str), x)):
        idx = groups[pid]
        ww = w[idx]
        ww = ww / ww.sum()
        p_pid.append(float(np.sum(p[idx] * ww)))
        y_pid.append(int(np.round(np.mean(y[idx]))))
        pid_order.append(pid)
    return pid_order, np.asarray(y_pid, dtype=np.int64), np.asarray(p_pid, dtype=np.float64)
