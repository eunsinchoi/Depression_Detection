# -*- coding: utf-8 -*-
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def _read_daic_transcript(pid: int, daic_root: Path) -> pd.DataFrame:
    # DAIC / E-DAIC: TRANSCRIPT.csv 또는 Transcript.csv
    d = daic_root / f"{int(pid)}_P"
    p = None
    for name in (f"{int(pid)}_TRANSCRIPT.csv", f"{int(pid)}_Transcript.csv"):
        cand = d / name
        if cand.exists():
            p = cand
            break
    if p is None:
        raise FileNotFoundError(f"Missing transcript under {d}")
    df = pd.read_csv(p, sep="\t")
    # canonical columns: start_time, stop_time, speaker, value
    return df


def participant_sentences_for_pid(pid: int, daic_root: Path) -> list[str]:
    """문장 단위 분절된 Participant 발화 (공통 텍스트 전처리, §10)."""
    from preprocess.text_preprocess import participant_sentences

    return participant_sentences(pid, Path(daic_root))


def participant_text_for_pid(pid: int, daic_root: Path) -> str:
    """공통 텍스트 전처리 적용본(질문자 제거→메타/기호 제거→문장 분절→join).

    `preprocess/text_preprocess.py`로 위임. 모듈 부재 등 예외 시 안전 폴백.
    """
    try:
        from preprocess.text_preprocess import participant_clean_text

        return participant_clean_text(pid, Path(daic_root))
    except Exception:
        df = _read_daic_transcript(pid, daic_root)
        if "speaker" not in df.columns or "value" not in df.columns:
            raise ValueError(f"Unexpected transcript columns for pid={pid}: {list(df.columns)}")
        sub = df[df["speaker"].astype(str).str.lower() == "participant"]
        vals = [v.strip() for v in sub["value"].astype(str).tolist() if v.strip() and v.strip() != "<sync>"]
        return " ".join(vals).strip()


def _mean_pool(last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    m = attention_mask.unsqueeze(-1).float()
    s = (last_hidden * m).sum(dim=1)
    d = m.sum(dim=1).clamp(min=1.0)
    return s / d


@dataclass(frozen=True)
class TextEmbedConfig:
    hf_model: str
    max_length: int = 256
    batch_size: int = 16


def _cache_key(pids: list[int], cfg: TextEmbedConfig) -> str:
    h = hashlib.sha1()
    h.update((",".join(map(str, sorted(set(pids))))).encode("utf-8"))
    h.update(("|" + cfg.hf_model).encode("utf-8"))
    h.update(("|" + str(cfg.max_length)).encode("utf-8"))
    return h.hexdigest()[:16]


def build_pid_text_embeddings(
    pids: list[int],
    *,
    daic_root: Path,
    cache_dir: Path,
    cfg: TextEmbedConfig,
    device: torch.device,
) -> dict[int, np.ndarray]:
    """
    Returns {pid: (768,) np.float32} for unique pids.
    Cached to disk to avoid repeated BERT encoding.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = _cache_key(pids, cfg)
    npy_path = cache_dir / f"pid_text_emb_{key}.npy"
    meta_path = cache_dir / f"pid_text_emb_{key}.json"

    uniq = sorted(set(int(x) for x in pids))
    if npy_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("pids") == uniq and meta.get("hf_model") == cfg.hf_model:
            arr = np.load(npy_path)
            if arr.shape[0] == len(uniq):
                return {pid: arr[i].astype(np.float32) for i, pid in enumerate(uniq)}

    # Lazy import (transformers is heavy)
    from transformers import AutoModel, AutoTokenizer  # type: ignore

    texts = []
    empty = 0
    for pid in uniq:
        t = participant_text_for_pid(pid, daic_root)
        if not t:
            empty += 1
        texts.append(t if t else " ")  # keep placeholder to preserve indexing

    tok = AutoTokenizer.from_pretrained(cfg.hf_model)
    mdl = AutoModel.from_pretrained(cfg.hf_model)
    mdl.eval()
    mdl.to(device)

    out_list: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(texts), cfg.batch_size):
            batch = texts[i : i + cfg.batch_size]
            enc = tok(
                batch,
                padding=True,
                truncation=True,
                max_length=cfg.max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            o = mdl(**enc)
            pooled = _mean_pool(o.last_hidden_state, enc["attention_mask"])
            out_list.append(pooled.float().cpu().numpy())

    arr = np.concatenate(out_list, axis=0).astype(np.float32)
    np.save(npy_path, arr)
    meta_path.write_text(
        json.dumps(
            {
                "pids": uniq,
                "hf_model": cfg.hf_model,
                "max_length": cfg.max_length,
                "batch_size": cfg.batch_size,
                "empty_transcripts": int(empty),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return {pid: arr[i] for i, pid in enumerate(uniq)}


def align_text_embeddings_for_samples(
    sample_pids: list[int],
    pid2emb: dict[int, np.ndarray],
) -> torch.Tensor:
    embs = [pid2emb[int(pid)] for pid in sample_pids]
    return torch.from_numpy(np.stack(embs, axis=0)).float()
