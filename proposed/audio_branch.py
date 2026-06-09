# -*- coding: utf-8 -*-
"""Audio Mamba backbone (with GRU fallback) + evidence pooling."""
from __future__ import annotations

import warnings
from typing import Callable

import torch
import torch.nn as nn


def _try_mamba_factory() -> Callable[..., nn.Module] | None:
    try:
        from mamba_ssm import Mamba  # type: ignore

        def _make(d_model: int, d_state: int, d_conv: int, expand: int) -> nn.Module:
            return Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)

        return _make
    except Exception:
        return None


class _GRUFallbackBlock(nn.Module):
    def __init__(self, d_model: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.gru = nn.GRU(d_model, d_model, batch_first=True, num_layers=1)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        y, _ = self.gru(h)
        return x + self.drop(y)


class AudioMambaEncoderCore(nn.Module):
    def __init__(
        self,
        feat_dim: int,
        d_model: int,
        n_layers: int,
        dropout: float,
        d_state: int,
        d_conv: int,
        expand: int,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(feat_dim, d_model)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        mamba_maker = _try_mamba_factory()
        self._use_mamba = mamba_maker is not None
        if not self._use_mamba:
            warnings.warn(
                "[AudioMambaEncoderCore] mamba-ssm 없음 → GRU 블록 폴백.",
                stacklevel=1,
            )

        layers: list[nn.Module] = []
        for _ in range(int(n_layers)):
            if self._use_mamba:
                assert mamba_maker is not None
                layers.append(
                    nn.ModuleDict(
                        {
                            "norm": nn.LayerNorm(d_model),
                            "mamba": mamba_maker(d_model, d_state, d_conv, expand),
                        }
                    )
                )
            else:
                layers.append(_GRUFallbackBlock(d_model, dropout=dropout))
        self.layers = nn.ModuleList(layers)
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F)
        h = self.input_proj(x)
        h = self.dropout(h)
        if self._use_mamba:
            for block in self.layers:
                normed = block["norm"](h)
                h = h + block["mamba"](normed)
        else:
            for block in self.layers:
                h = block(h)
        return self.out_norm(h)


class SegmentAudioEvidenceEncoder(nn.Module):
    """
    backbone: (B, T, F) -> (B, T, d_model)
    gate: per-frame sigmoid weight -> weighted mean pool
    evidence_proj: -> (B, evidence_dim)
    """

    def __init__(
        self,
        feat_dim: int,
        d_model: int,
        evidence_dim: int,
        n_layers: int,
        dropout: float,
        d_state: int,
        d_conv: int,
        expand: int,
    ) -> None:
        super().__init__()
        self.backbone = AudioMambaEncoderCore(
            feat_dim=feat_dim,
            d_model=d_model,
            n_layers=n_layers,
            dropout=dropout,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )
        self.gate = nn.Sequential(nn.Linear(d_model, 1), nn.Sigmoid())
        self.evidence_proj = nn.Sequential(
            nn.Linear(d_model, evidence_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(evidence_dim, evidence_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h_seq = self.backbone(x)  # (B,T,d_model)
        w = self.gate(h_seq)  # (B,T,1)
        num = (h_seq * w).sum(dim=1)
        den = w.sum(dim=1).clamp(min=1e-6)
        pooled = num / den
        return self.evidence_proj(pooled)

