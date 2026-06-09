# -*- coding: utf-8 -*-
"""E-DAIC 전사 경로 (Transcript vs TRANSCRIPT)."""
from __future__ import annotations

from pathlib import Path


def resolve_transcript_path(pid: int, session_root: Path) -> Path | None:
    d = session_root / f"{int(pid)}_P"
    for name in (f"{int(pid)}_TRANSCRIPT.csv", f"{int(pid)}_Transcript.csv"):
        p = d / name
        if p.exists():
            return p
    return None


def resolve_wav_path(pid: int, session_root: Path) -> Path:
    return session_root / f"{int(pid)}_P" / f"{int(pid)}_AUDIO.wav"
