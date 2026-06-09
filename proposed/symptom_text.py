# -*- coding: utf-8 -*-
"""증상-유도 텍스트 evidence (lexicon + BERT refine, 계획서 §10.2)."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from proposed.symptom_axes import SYMPTOM_AXIS_NAMES, SymptomConfig, lexicon_symptom_evidence
from proposed.text_embeddings import participant_text_for_pid


@dataclass(frozen=True)
class SymptomTextConfig:
    num_axes: int = len(SYMPTOM_AXIS_NAMES)
    hf_model: str = "bert-base-uncased"
    max_length: int = 256
    batch_size: int = 16
    use_bert_refine: bool = True


class SymptomEvidenceEncoder(nn.Module):
    """symptom lexicon vector (K) → hidden; optional BERT context via precomputed concat."""

    def __init__(self, num_axes: int, hidden: int, bert_dim: int = 0, dropout: float = 0.3) -> None:
        super().__init__()
        in_dim = num_axes + (bert_dim if bert_dim > 0 else 0)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True),
        )

    def forward(self, symptom_vec: torch.Tensor, bert_vec: torch.Tensor | None = None) -> torch.Tensor:
        in_dim = self.net[0].in_features  # type: ignore[index]
        need_bert = in_dim > symptom_vec.size(-1)
        if need_bert:
            if bert_vec is None or bert_vec.numel() == 0:
                bert_vec = symptom_vec.new_zeros((symptom_vec.size(0), in_dim - symptom_vec.size(-1)))
            x = torch.cat([symptom_vec, bert_vec], dim=-1)
        else:
            x = symptom_vec
        return self.net(x)


def _cache_key(pids: list[int], cfg: SymptomTextConfig) -> str:
    h = hashlib.sha1()
    h.update(",".join(map(str, sorted(set(pids)))).encode())
    h.update(cfg.hf_model.encode())
    h.update(str(cfg.use_bert_refine).encode())
    return h.hexdigest()[:16]


def build_pid_symptom_vectors(
    pids: list[int],
    *,
    daic_root: Path,
    cache_dir: Path,
    cfg: SymptomTextConfig,
    device: torch.device,
    pid2bert: dict[int, np.ndarray] | None = None,
) -> dict[int, np.ndarray]:
    """Returns {pid: (K,) lexicon evidence}. BERT는 train 시 MLP에서 결합."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    uniq = sorted(set(int(p) for p in pids))
    key = _cache_key(uniq, cfg)
    npy = cache_dir / f"pid_symptom_lex_{key}.npy"
    meta_p = cache_dir / f"pid_symptom_lex_{key}.json"

    if npy.exists() and meta_p.exists():
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if meta.get("pids") == uniq:
            arr = np.load(npy)
            if arr.shape[0] == len(uniq):
                return {pid: arr[i].astype(np.float32) for i, pid in enumerate(uniq)}

    rows = []
    for pid in uniq:
        text = participant_text_for_pid(pid, daic_root)
        rows.append(lexicon_symptom_evidence(text, SymptomConfig(num_axes=cfg.num_axes)))

    arr = np.stack(rows, axis=0).astype(np.float32)
    np.save(npy, arr)
    meta_p.write_text(
        json.dumps({"pids": uniq, "num_axes": cfg.num_axes}, ensure_ascii=False),
        encoding="utf-8",
    )
    return {pid: arr[i] for i, pid in enumerate(uniq)}


def align_symptom_for_samples(sample_pids: list[int], pid2sym: dict[int, np.ndarray]) -> torch.Tensor:
    embs = [pid2sym[int(pid)] for pid in sample_pids]
    return torch.from_numpy(np.stack(embs, axis=0)).float()
