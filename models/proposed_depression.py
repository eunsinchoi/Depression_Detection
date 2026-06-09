# -*- coding: utf-8 -*-
"""
연구계획서 §10 제안 모델 (plan-compliant).

Audio Mamba + symptom-guided text + invariant (adversarial) + evidence fusion
+ uncertainty + PHQ-8 regression head.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from proposed.audio_branch import SegmentAudioEvidenceEncoder
from proposed.invariant import InvariantDisentangleModule
from proposed.symptom_axes import SYMPTOM_AXIS_NAMES
from proposed.symptom_text import SymptomEvidenceEncoder


class AudioMambaPlaceholderGRU(nn.Module):
    def __init__(self, feat_dim: int, hidden: int, seq_len: int = 16) -> None:
        super().__init__()
        self.seq_len = int(seq_len)
        self.gru = nn.GRU(feat_dim, hidden, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3 and x.size(1) == 1:
            x = x.squeeze(1)
        if x.dim() == 2:
            x = x.unsqueeze(1).expand(-1, self.seq_len, -1)
        y, _ = self.gru(x)
        return y[:, -1, :]


@dataclass
class ProposedOutput:
    logits: torch.Tensor
    log_var: torch.Tensor | None
    phq_pred: torch.Tensor | None
    segment_evidence: torch.Tensor
    z_inv: torch.Tensor
    adv_logits: dict[str, torch.Tensor] | None


class ProposedDepressionNet(nn.Module):
    def __init__(
        self,
        *,
        audio_dim: int = 78,
        text_dim: int = 768,
        num_symptom_axes: int = len(SYMPTOM_AXIS_NAMES),
        hidden: int = 256,
        dropout: float = 0.3,
        ablation: str = "none",
        modality_dropout_p: float = 0.0,
        audio_encoder: str = "mamba",
        audio_seq_feat_dim: int = 78,
        mamba_seq_len: int = 16,
        mamba_n_layers: int = 2,
        mamba_d_model: int | None = None,
        mamba_d_state: int = 16,
        mamba_d_conv: int = 4,
        mamba_expand: int = 2,
        use_symptom_text: bool = True,
        use_bert_with_symptom: bool = True,
    ) -> None:
        super().__init__()
        self.hidden = int(hidden)
        self.ablation = str(ablation)
        self.modality_dropout_p = float(modality_dropout_p)
        self.audio_encoder_name = str(audio_encoder)
        self.mamba_seq_len = int(mamba_seq_len)
        self.use_symptom_text = bool(use_symptom_text)
        self.use_bert_with_symptom = bool(use_bert_with_symptom)

        if ablation == "prediction_only":
            self.use_invariant = False
            self.use_evidence = False
            self.use_uncertainty = False
            self.use_symptom_guided = False
        else:
            self.use_invariant = ablation != "no_invariant"
            self.use_evidence = ablation != "no_evidence"
            self.use_uncertainty = ablation != "no_uncertainty"
            self.use_symptom_guided = ablation != "no_symptom_guided_text"

        d_model = int(mamba_d_model) if mamba_d_model is not None else int(hidden)

        if audio_encoder == "mamba":
            self.enc_audio = SegmentAudioEvidenceEncoder(
                feat_dim=int(audio_seq_feat_dim),
                d_model=d_model,
                evidence_dim=int(hidden),
                n_layers=int(mamba_n_layers),
                dropout=float(dropout),
                d_state=int(mamba_d_state),
                d_conv=int(mamba_d_conv),
                expand=int(mamba_expand),
            )
            self._audio_sequence_input = True
        elif audio_encoder == "gru":
            self.enc_audio = AudioMambaPlaceholderGRU(int(audio_dim), int(hidden), seq_len=self.mamba_seq_len)
            self._audio_sequence_input = True
        else:
            self.enc_audio = nn.Sequential(
                nn.Linear(int(audio_dim), int(hidden)),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(int(hidden), int(hidden)),
                nn.ReLU(inplace=True),
            )
            self._audio_sequence_input = False

        bert_dim = int(text_dim) if self.use_bert_with_symptom else 0
        if self.use_symptom_text and self.use_symptom_guided:
            self.enc_text = SymptomEvidenceEncoder(
                num_axes=int(num_symptom_axes),
                hidden=int(hidden),
                bert_dim=bert_dim,
                dropout=float(dropout),
            )
        else:
            self.enc_text = nn.Sequential(
                nn.Linear(int(text_dim), int(hidden)),
                nn.ReLU(inplace=True),
                nn.Dropout(float(dropout)),
            )
            self.symptom_refine = nn.Identity()

        self.invariant = (
            InvariantDisentangleModule(hidden=int(hidden), n_dataset=2, n_language=2, n_gender=2)
            if self.use_invariant
            else None
        )

        self.evidence_gate = nn.Linear(int(hidden) * 2, 1) if self.use_evidence else None
        self.fuse = nn.Sequential(
            nn.Linear(int(hidden) * 2, int(hidden)),
            nn.ReLU(inplace=True),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden), int(hidden)),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Linear(int(hidden), 1)
        self.phq_head = nn.Linear(int(hidden), 1)
        self.uncertainty_head = nn.Linear(int(hidden), 1) if self.use_uncertainty else None
        self.segment_evidence_proj = nn.Linear(int(hidden), 1)

    def _audio_features(self, x: torch.Tensor) -> torch.Tensor:
        if self._audio_sequence_input:
            if x.dim() == 2:
                # (B,F) legacy mfcc vector
                x = x.unsqueeze(1).expand(-1, self.mamba_seq_len, -1)
            elif x.dim() == 3 and x.size(-1) != x.size(-2):
                pass  # (B,T,F) log-mel
            elif x.dim() == 3 and x.size(1) == 1:
                x = x.squeeze(1).unsqueeze(1).expand(-1, self.mamba_seq_len, -1)
            return self.enc_audio(x)
        if x.dim() == 3 and x.size(1) == 1:
            x = x.squeeze(1)
        if x.dim() == 4:
            x = x.squeeze(1).mean(dim=1)
        return self.enc_audio(x)

    def _text_features(
        self,
        text_emb: torch.Tensor | None,
        symptom_vec: torch.Tensor | None,
        bert_vec: torch.Tensor | None,
        *,
        ref: torch.Tensor,
    ) -> torch.Tensor:
        b = int(ref.size(0))
        if self.use_symptom_text and self.use_symptom_guided:
            if symptom_vec is None:
                symptom_vec = ref.new_zeros((b, len(SYMPTOM_AXIS_NAMES)))
            return self.enc_text(symptom_vec, bert_vec if self.use_bert_with_symptom else None)
        if text_emb is None:
            return ref.new_zeros((b, self.hidden))
        return self.enc_text(text_emb)

    def forward(
        self,
        x: torch.Tensor,
        text_emb: torch.Tensor | None = None,
        *,
        symptom_vec: torch.Tensor | None = None,
        bert_vec: torch.Tensor | None = None,
        grl_lambda: float = 1.0,
        return_dict: bool = True,
        return_uncertainty: bool = False,
    ) -> ProposedOutput | torch.Tensor:
        ha = self._audio_features(x)
        ht = self._text_features(text_emb, symptom_vec, bert_vec, ref=ha)

        if (
            self.training
            and self.modality_dropout_p > 0
            and self.ablation != "no_modality_dropout"
        ):
            b = int(ha.size(0))
            m = (torch.rand(b, 1, device=ha.device) > self.modality_dropout_p).float()
            ht = ht * m

        if self.invariant is not None:
            z_inv, _z_nui = self.invariant(ha, ht)
            adv = self.invariant.adversarial_logits(z_inv, grl_lambda=grl_lambda)
            h_base = z_inv
        else:
            z_inv = torch.cat([ha, ht], dim=-1)[:, : self.hidden]
            adv = None
            h_base = 0.5 * (ha + ht)

        z_pre = torch.cat([ha, ht], dim=-1)
        if self.evidence_gate is not None:
            g = torch.sigmoid(self.evidence_gate(z_pre))
            h = g * self.fuse(z_pre) + (1.0 - g) * h_base
        else:
            h = self.fuse(z_pre)

        logits = self.classifier(h)
        seg_ev = torch.sigmoid(self.segment_evidence_proj(ha))
        log_var = self.uncertainty_head(h) if self.uncertainty_head is not None else None
        phq_pred = self.phq_head(h)

        out = ProposedOutput(
            logits=logits,
            log_var=log_var,
            phq_pred=phq_pred,
            segment_evidence=seg_ev,
            z_inv=z_inv,
            adv_logits=adv,
        )
        if return_dict:
            if return_uncertainty:
                return out
            return out
        return logits

    @staticmethod
    def uncertainty_loss(log_var: torch.Tensor, targets: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        """Kendall-style heteroscedastic regression for classification proxy."""
        log_var = log_var.clamp(-6.0, 6.0)  # exp 폭주로 인한 NaN 방지
        prec = torch.exp(-log_var)
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        return (prec * bce + log_var).mean()
