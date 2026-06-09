# -*- coding: utf-8 -*-
"""Evidence-aware patient-level aggregation (계획서 §10.4)."""
from __future__ import annotations

from collections import defaultdict

import numpy as np


def evidence_weighted_aggregate(
    y_seg: np.ndarray,
    prob_seg: np.ndarray,
    pids: list[int],
    evidence_seg: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """
    세그먼트 확률을 evidence 가중 평균으로 PID 집계.
    evidence_seg 없으면 uniform weight.
    """
    y_seg = np.asarray(y_seg).reshape(-1)
    prob_seg = np.asarray(prob_seg, dtype=np.float64).reshape(-1)
    if evidence_seg is None:
        w_seg = np.ones_like(prob_seg)
    else:
        w_seg = np.asarray(evidence_seg, dtype=np.float64).reshape(-1)
        w_seg = np.clip(w_seg, 1e-6, None)

    groups: dict[int, list[int]] = defaultdict(list)
    for i, pid in enumerate(pids):
        groups[int(pid)].append(i)

    y_pid, p_pid, pid_order = [], [], []
    for pid in sorted(groups.keys()):
        idx = groups[pid]
        w = w_seg[idx]
        w = w / w.sum()
        p_pid.append(float(np.sum(prob_seg[idx] * w)))
        y_pid.append(int(np.round(np.mean(y_seg[idx]))))
        pid_order.append(pid)

    return np.asarray(y_pid, dtype=np.int64), np.asarray(p_pid, dtype=np.float64), pid_order
