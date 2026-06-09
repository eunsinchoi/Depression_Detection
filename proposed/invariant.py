# -*- coding: utf-8 -*-
"""불변표현 + adversarial nuisance 분리 (계획서 §10.3)."""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.autograd import Function


class GradientReversal(Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = float(lambd)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output.neg() * ctx.lambd, None


def grad_reverse(x: torch.Tensor, lambd: float) -> torch.Tensor:
    return GradientReversal.apply(x, lambd)


class NuisanceDiscriminator(nn.Module):
    """dataset / language / gender(화자 메타) 등 nuisance 예측 (adversarial)."""

    def __init__(self, in_dim: int, n_classes: int, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class InvariantDisentangleModule(nn.Module):
    """
    ha, ht → z_inv (depression-relevant), z_nui (nuisance)
    adversarial: z_inv로는 nuisance를 예측하기 어렵게 (GRL)
    """

    def __init__(self, hidden: int, n_dataset: int = 1, n_language: int = 2, n_gender: int = 2) -> None:
        super().__init__()
        self.proj_inv = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),
        )
        self.proj_nui = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),
        )
        self.disc_dataset = NuisanceDiscriminator(hidden, max(2, n_dataset))
        self.disc_language = NuisanceDiscriminator(hidden, max(2, n_language))
        self.disc_gender = NuisanceDiscriminator(hidden, max(2, n_gender))

    def forward(self, ha: torch.Tensor, ht: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = torch.cat([ha, ht], dim=-1)
        z_inv = self.proj_inv(z)
        z_nui = self.proj_nui(z)
        return z_inv, z_nui

    def adversarial_logits(
        self,
        z_inv: torch.Tensor,
        *,
        grl_lambda: float,
    ) -> dict[str, torch.Tensor]:
        z = grad_reverse(z_inv, grl_lambda)
        return {
            "dataset": self.disc_dataset(z),
            "language": self.disc_language(z),
            "gender": self.disc_gender(z),
        }
