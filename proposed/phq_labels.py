# -*- coding: utf-8 -*-
"""PHQ-8 회귀 라벨 로드 (계획서 §6 2차 목표)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch


def load_phq8_scores(daic_root: Path) -> dict[int, float]:
    root = Path(daic_root)
    for alt in [root, Path("/media/user/Eunsin_2T/DAIC-WOZ"), Path("/media/user/Eunsin_2T/depression/dataset/DAIC-WOZ")]:
        tr_p = alt / "train_split_Depression_AVEC2017.csv"
        if tr_p.exists():
            root = alt
            break
    else:
        raise FileNotFoundError(f"DAIC CSV not found under {daic_root}")

    tr = pd.read_csv(root / "train_split_Depression_AVEC2017.csv")
    dv = pd.read_csv(root / "dev_split_Depression_AVEC2017.csv")
    m = pd.concat([tr, dv], ignore_index=True).drop_duplicates(subset=["Participant_ID"])
    score_col = next((c for c in ["PHQ8_Score", "PHQ_Score", "PHQ8_Total"] if c in m.columns), None)
    if score_col is None:
        raise KeyError("PHQ8 score column not found in DAIC CSV")

    out: dict[int, float] = {}
    for _, row in m.iterrows():
        pid = int(row["Participant_ID"])
        sc = float(pd.to_numeric(row[score_col], errors="coerce"))
        if np.isfinite(sc):
            out[pid] = sc
    return out


def align_phq8_for_pids(pids: list[int], pid2score: dict[int, float], default: float = 0.0) -> np.ndarray:
    return np.array([float(pid2score.get(int(p), default)) for p in pids], dtype=np.float32)


def load_phq8_binary_ge10(daic_root: Path) -> dict[int, int]:
    """PHQ8_Score >= 10 이진 라벨 (논문 43/99)."""
    pid2score = load_phq8_scores(daic_root)
    return {pid: int(sc >= 10.0) for pid, sc in pid2score.items()}


def relabel_fold_binary_ge10(pids: list[int], y: torch.Tensor, daic_root: Path) -> torch.Tensor:
    """세그먼트 y를 patient-level PHQ8>=10 라벨로 덮어씀."""
    pid2lab = load_phq8_binary_ge10(daic_root)
    new_y = []
    for pid in pids:
        new_y.append(float(pid2lab.get(int(pid), 0)))
    return torch.tensor(new_y, dtype=y.dtype)
