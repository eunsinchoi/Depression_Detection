# -*- coding: utf-8 -*-
"""증상 축 정의 및 전사 기반 symptom evidence (계획서 §8, §10.2)."""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

# PHQ-8 항목에 대응하는 증상 축 (연구계획서 §8)
SYMPTOM_AXIS_NAMES: tuple[str, ...] = (
    "anhedonia",       # 흥미/즐거움 저하
    "low_mood",        # 우울/슬픔
    "fatigue",         # 피로/무기력
    "sleep",           # 수면
    "appetite",        # 식욕
    "worthlessness",   # 자기비하/실패감
    "concentration",   # 집중 저하
    "psychomotor",     # 정신운동
)

# 간단 lexicon (영어 DAIC 전사용; symptom-guided LLM 대체 1단계)
_AXIS_LEXICON: dict[str, tuple[str, ...]] = {
    "anhedonia": (
        "don't enjoy", "no interest", "not interested", "boring", "nothing fun",
        "lost interest", "don't care", "not really", "stopped doing",
    ),
    "low_mood": (
        "sad", "depressed", "down", "hopeless", "empty", "lonely", "cry",
        "unhappy", "miserable", "blue",
    ),
    "fatigue": (
        "tired", "exhausted", "no energy", "fatigue", "worn out", "lethargic",
        "hard to get up", "drained",
    ),
    "sleep": (
        "can't sleep", "insomnia", "wake up", "sleeping too much", "oversleep",
        "nightmare", "restless", "sleep",
    ),
    "appetite": (
        "appetite", "don't eat", "not hungry", "eating too much", "weight",
        "lost weight", "gained weight", "food",
    ),
    "worthlessness": (
        "failure", "worthless", "guilty", "blame myself", "let down", "disappointed in myself",
        "not good enough", "useless",
    ),
    "concentration": (
        "can't focus", "concentrate", "distracted", "forget", "memory", "mind wanders",
        "hard to think",
    ),
    "psychomotor": (
        "slow", "agitated", "restless", "fidget", "moving slow", "can't sit still",
    ),
}


@dataclass(frozen=True)
class SymptomConfig:
    num_axes: int = len(SYMPTOM_AXIS_NAMES)
    min_token_hits: int = 1


def _normalize_text(t: str) -> str:
    t = t.lower()
    t = re.sub(r"[^a-z0-9\s']", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def lexicon_symptom_evidence(text: str, cfg: SymptomConfig | None = None) -> np.ndarray:
    """
    발화/세션 전사에서 축별 hit 비율 → [0,1]^K evidence vector.
  LLM symptom-guided encoder의 규칙 기반 1차 구현.
    """
    cfg = cfg or SymptomConfig()
    t = _normalize_text(text or "")
    if not t:
        return np.zeros((cfg.num_axes,), dtype=np.float32)

    words = max(1, len(t.split()))
    out = np.zeros((cfg.num_axes,), dtype=np.float32)
    for i, name in enumerate(SYMPTOM_AXIS_NAMES[: cfg.num_axes]):
        hits = sum(1 for phrase in _AXIS_LEXICON.get(name, ()) if phrase in t)
        out[i] = float(min(1.0, hits / max(cfg.min_token_hits, words * 0.02)))
    return out.astype(np.float32)
