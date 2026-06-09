# -*- coding: utf-8 -*-
"""DAIC-WOZ 공통 텍스트 전처리 (연구계획서 §7 · §10 공통 전처리 - text).

순서:
    질문자(Ellie) 발화 제거  (Participant 턴만)
      -> 메타/특수표식 제거    (<sync>, <laughter>, [ ... ], scrubbed 등)
      -> 기호 정리 / normalization (소문자, 공백 정규화)
      -> 문장 단위 분절

주요 진입점:
    participant_turns(pid, root)      -> list[str]   (정제된 발화 턴)
    participant_sentences(pid, root)  -> list[str]   (문장 단위 분절)
    participant_clean_text(pid, root) -> str         (문장들을 공백으로 join)
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

_META_TOKENS = (
    "<sync>", "<synch>", "</sync>", "<laughter>", "<sigh>", "<breath>",
    "<noise>", "<cough>", "<um>", "<uh>",
)
_BRACKET_RE = re.compile(r"[<\[\(][^>\]\)]*[>\]\)]")
_SCRUB_RE = re.compile(r"\b(scrubbed_entry|scrubbed|xxx+)\b", flags=re.I)
_KEEP_RE = re.compile(r"[^a-z0-9\s\.\?\!']")
_WS_RE = re.compile(r"\s+")
_SENT_SPLIT_RE = re.compile(r"(?<=[\.\?\!])\s+")


def _transcript_path(pid: int, daic_root: Path) -> Path:
    d = daic_root / f"{int(pid)}_P"
    for name in (f"{int(pid)}_TRANSCRIPT.csv", f"{int(pid)}_Transcript.csv"):
        p = d / name
        if p.exists():
            return p
    return d / f"{int(pid)}_TRANSCRIPT.csv"


def clean_utterance(text: str) -> str:
    """단일 발화 정제: 메타표식/기호 제거 + normalization."""
    t = str(text).strip().lower()
    if not t:
        return ""
    for tok in _META_TOKENS:
        t = t.replace(tok, " ")
    t = _BRACKET_RE.sub(" ", t)
    t = _SCRUB_RE.sub(" ", t)
    t = _KEEP_RE.sub(" ", t)
    t = _WS_RE.sub(" ", t).strip()
    return t


def _load_transcript_df(tp: Path) -> pd.DataFrame:
    """DAIC(tab+speaker) 또는 E-DAIC(csv+Text) 자동 감지."""
    try:
        df = pd.read_csv(tp, sep="\t")
        if len(df.columns) >= 2:
            return df
    except Exception:
        pass
    return pd.read_csv(tp)


def participant_turns(pid: int, daic_root: Path) -> list[str]:
    """Participant 발화 턴만 추출 후 정제 (질문자/Ellie 제거)."""
    tp = _transcript_path(pid, daic_root)
    if not tp.exists():
        raise FileNotFoundError(f"Missing transcript: {tp}")
    df = _load_transcript_df(tp)
    cols = {c.lower(): c for c in df.columns}
    spk = cols.get("speaker")
    val = cols.get("value") or cols.get("text")
    turns: list[str] = []
    if spk is not None and val is not None:
        sub = df[df[spk].astype(str).str.lower().str.contains("participant")]
        for v in sub[val].astype(str).tolist():
            c = clean_utterance(v)
            if c:
                turns.append(c)
    elif val is not None:
        # E-DAIC: participant-only 전사 (Text 열)
        for v in df[val].astype(str).tolist():
            c = clean_utterance(v)
            if c:
                turns.append(c)
    else:
        raise ValueError(f"Unexpected transcript columns for pid={pid}: {list(df.columns)}")
    return turns


def participant_sentences(pid: int, daic_root: Path) -> list[str]:
    """문장 단위 분절. 발화 턴을 이어붙인 뒤 . ? ! 기준 분할."""
    turns = participant_turns(pid, daic_root)
    if not turns:
        return []
    joined = " ".join(turns)
    sents = [s.strip() for s in _SENT_SPLIT_RE.split(joined) if s.strip()]
    if len(sents) <= 1 and len(turns) > 1:
        return turns
    return sents


def participant_clean_text(pid: int, daic_root: Path) -> str:
    """정제된 전체 텍스트 (문장 공백 join)."""
    return " ".join(participant_sentences(pid, daic_root)).strip()
