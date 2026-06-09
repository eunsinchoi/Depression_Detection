#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E-DAIC → proposed 호환 logmel128 .pt (DAIC train scaler 적용)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preprocess.audio_preprocess import (
    PreConfig,
    _apply_scaler,
    _assemble_split,
    extract_pid_features,
    feature_kind,
    save_fold_pt,
)
from preprocess.edaic_transcript import resolve_wav_path


def _read_split_csv(csv_path: Path, session_root: Path, relabel_ge10: bool) -> list[tuple[int, int]]:
    df = pd.read_csv(csv_path)
    cols = {c.lower(): c for c in df.columns}
    pid_c = cols.get("participant_id", "Participant_ID")
    yc = cols.get("phq8_binary", "PHQ8_Binary")
    sc = cols.get("phq8_score", "PHQ8_Score")
    rows: list[tuple[int, int]] = []
    for _, r in df.iterrows():
        pid = int(r[pid_c])
        if relabel_ge10 and sc in r.index:
            try:
                lab = 1 if float(r[sc]) >= 10.0 else 0
            except (TypeError, ValueError):
                lab = int(r[yc])
        else:
            lab = int(r[yc])
        if resolve_wav_path(pid, session_root).exists():
            rows.append((pid, lab))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--edaic_root", default="/home/user/data/E-DAIC/data")
    ap.add_argument("--split_csv", required=True, help="train/dev/test_split.csv")
    ap.add_argument("--split_name", required=True, choices=["train", "dev", "test"])
    ap.add_argument("--out_dir", default="/media/user/Eunsin_2T/depression/dataset/E-DAIC/preprocessed_data")
    ap.add_argument("--tag", default="logmel128")
    ap.add_argument(
        "--daic_scaler_pt",
        default="/media/user/Eunsin_2T/depression/dataset/DAIC-WOZ/preprocessed_data/train_fold4_logmel128.pt",
    )
    ap.add_argument("--cache_dir", default="/media/user/Eunsin_2T/depression/dataset/E-DAIC/preprocessed_data/_seg_cache")
    ap.add_argument("--relabel_phq8_ge10", action="store_true")
    ap.add_argument(
        "--no_participant_crop",
        action="store_true",
        help="질문자 발화 제거 안 함 (§15-7 '전' 조건, 전체 wav 기반)",
    )
    args = ap.parse_args()

    session_root = Path(args.edaic_root)
    out_dir = Path(args.out_dir)
    cache_dir = Path(args.cache_dir)
    cfg = PreConfig(participant_only=not args.no_participant_crop)
    kind = feature_kind(args.tag)

    rows = _read_split_csv(Path(args.split_csv), session_root, bool(args.relabel_phq8_ge10))
    print(f"[edaic] {args.split_name}: {len(rows)} participants", flush=True)

    feats: dict[int, np.ndarray] = {}
    pid2gender: dict[int, int] = {}
    df = pd.read_csv(args.split_csv)
    gcol = "Gender" if "Gender" in df.columns else "gender"
    pcol = "Participant_ID" if "Participant_ID" in df.columns else "participant_id"
    for _, r in df.iterrows():
        pid = int(r[pcol])
        g = str(r.get(gcol, 0)).lower()
        pid2gender[pid] = 1 if g.startswith("f") else 0

    from preprocess import audio_preprocess as apre
    from preprocess.edaic_transcript import resolve_transcript_path

    old_tp = apre._transcript_path
    old_wav = apre._wav_path

    def _tp(pid_: int, root_: Path) -> Path:
        p = resolve_transcript_path(pid_, session_root)
        if p is not None:
            return p
        return old_tp(pid_, root_)

    def _wp(pid_: int, root_: Path) -> Path:
        return resolve_wav_path(pid_, session_root)

    apre._transcript_path = _tp
    apre._wav_path = _wp
    try:
        for i, (pid, _) in enumerate(rows, 1):
            if not resolve_wav_path(pid, session_root).exists():
                print(f"  skip pid={pid} no wav", flush=True)
                continue
            f = extract_pid_features(pid, session_root, cfg, [kind])
            feats[pid] = f[kind]
            if i % 10 == 0 or i == len(rows):
                print(f"  [{i}/{len(rows)}] pid={pid} segs={feats[pid].shape[0]}", flush=True)
    finally:
        apre._transcript_path = old_tp
        apre._wav_path = old_wav

    daic_pt = torch.load(args.daic_scaler_pt, map_location="cpu", weights_only=False)
    scaler = daic_pt["scaler"]
    mean, scale = scaler["mean_"], scaler["scale_"]

    X, y, pids, genders, wavs = _assemble_split(
        rows,
        feats,
        {k: str(v) for k, v in pid2gender.items()},
        session_root,
    )
    X = _apply_scaler(X, mean, scale)
    out_p = save_fold_pt(
        out_dir,
        f"edaic_{args.split_name}",
        0,
        args.tag,
        kind,
        X,
        y,
        pids,
        [str(g) for g in genders],
        wavs,
        scaler,
        cfg,
    )
    print(f"[saved] {out_p} X={tuple(X.shape)} pids={len(set(pids))}", flush=True)


if __name__ == "__main__":
    main()
