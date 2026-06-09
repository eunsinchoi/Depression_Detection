# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def load_fold_pt(out_dir: Path, split: str, fold: int, tag: str) -> dict[str, Any]:
    p = out_dir / f"{split}_fold{fold}_{tag}.pt"
    if not p.exists():
        raise FileNotFoundError(f"Missing: {p}")
    return torch.load(p, weights_only=False)


@dataclass(frozen=True)
class FoldData:
    X: torch.Tensor
    y: torch.Tensor
    pids: list[int]
    genders: list[int] | None = None


def _coerce_audio_x(X: torch.Tensor, tag: str) -> torch.Tensor:
    """Normalize audio tensor for model input."""
    if "logmel" in tag and X.dim() == 4:
        # (N,1,128,128) -> (N,128,128) time×freq for Mamba
        return X.squeeze(1).float()
    if X.dim() == 3 and X.size(1) == 1:
        return X.squeeze(1).float()
    return X.float()


def to_fold_data(d: dict[str, Any], tag: str = "mfcc78") -> FoldData:
    X = _coerce_audio_x(d["X"], tag)
    y = d["y"]
    pids = d.get("pids")
    genders = d.get("genders")
    if pids is None:
        raise KeyError("fold pt missing 'pids'")

    keep_idx: list[int] = []
    keep_pids: list[int] = []
    keep_genders: list[int] = []
    for i, pid in enumerate(pids):
        if isinstance(pid, int):
            keep_idx.append(i)
            keep_pids.append(int(pid))
        else:
            s = str(pid)
            if s.isdigit():
                keep_idx.append(i)
                keep_pids.append(int(s))
            else:
                continue
        if genders is not None:
            g = genders[i]
            try:
                keep_genders.append(int(g))
            except (TypeError, ValueError):
                keep_genders.append(0)

    if len(keep_idx) != len(pids):
        X = X[keep_idx]
        y = y[keep_idx]

    g_out = keep_genders if genders is not None and len(keep_genders) == len(keep_pids) else None
    return FoldData(X=X, y=y, pids=keep_pids, genders=g_out)


class SegmentDataset(Dataset):
    def __init__(
        self,
        X: torch.Tensor,
        y: torch.Tensor,
        pids: list[int],
        y_reg: torch.Tensor | None = None,
        genders: list[int] | None = None,
    ):
        self.X = X.float() if X.dtype != torch.float32 else X
        self.y = y.float()
        self.pids = pids
        self.y_reg = y_reg.float() if y_reg is not None else None
        self.genders = genders
        assert int(self.y.size(0)) == len(self.pids)

    def __len__(self) -> int:
        return int(self.y.size(0))

    def __getitem__(self, idx: int):
        if self.y_reg is not None and self.genders is not None:
            return self.X[idx], self.y[idx], self.y_reg[idx], self.pids[idx], self.genders[idx]
        if self.y_reg is not None:
            return self.X[idx], self.y[idx], self.y_reg[idx], self.pids[idx]
        if self.genders is not None:
            return self.X[idx], self.y[idx], self.pids[idx], self.genders[idx]
        return self.X[idx], self.y[idx], self.pids[idx]


def make_loader(
    fold: FoldData,
    *,
    y_reg: torch.Tensor | None = None,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    balanced: bool = False,
) -> DataLoader:
    ds = SegmentDataset(fold.X, fold.y, fold.pids, y_reg=y_reg, genders=fold.genders)
    sampler = None
    if balanced:
        from torch.utils.data import WeightedRandomSampler

        y_np = fold.y.detach().cpu().numpy().reshape(-1).astype(int)
        counts = np.bincount(y_np, minlength=2).astype(np.float64)
        counts[counts == 0] = 1.0
        w = (1.0 / counts)[y_np]
        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(w, dtype=torch.double),
            num_samples=len(y_np),
            replacement=True,
        )
        shuffle = False
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )
