#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MODMA audio → proposed 호환 logmel128 .pt (DAIC train scaler, Protocol C)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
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


def _read_modma_split(modma_root: Path, split: str) -> list[tuple[int, int]]:
    split_dir = modma_root / split
    if not split_dir.exists():
        raise FileNotFoundError(split_dir)
    rows: list[tuple[int, int]] = []
    for flac in sorted(split_dir.glob("*.flac")):
        clip_id = int(flac.stem)
        meta_p = split_dir / f"{clip_id}.json"
        if not meta_p.exists():
            continue
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        rows.append((clip_id, int(meta["PHQ_binary"])))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modma_root", default="/home/user/data/MODMA/MODMA/data")
    ap.add_argument("--split", default="test", choices=["train", "valid", "test"])
    ap.add_argument(
        "--out_dir",
        default="/media/user/Eunsin_2T/depression/dataset/MODMA/preprocessed_data",
    )
    ap.add_argument("--tag", default="logmel128")
    ap.add_argument(
        "--daic_scaler_pt",
        default="/media/user/Eunsin_2T/depression/dataset/DAIC-WOZ/preprocessed_data/train_fold8_logmel128.pt",
    )
    args = ap.parse_args()

    modma_root = Path(args.modma_root)
    out_dir = Path(args.out_dir)
    # MODMA: 공식 릴리스에 전사 없음 → participant crop 불가
    cfg = PreConfig(participant_only=False)
    kind = feature_kind(args.tag)

    rows = _read_modma_split(modma_root, args.split)
    print(f"[modma] split={args.split} clips={len(rows)}", flush=True)

    feats: dict[int, np.ndarray] = {}
    pid2gender: dict[int, int] = {pid: 0 for pid, _ in rows}

    import preprocess.audio_preprocess as apre

    old_wav = apre._wav_path

    def _modma_wav(pid: int, _root: Path) -> Path:
        return modma_root / args.split / f"{pid}.flac"

    apre._wav_path = _modma_wav
    try:
        for i, (pid, _) in enumerate(rows, 1):
            f = extract_pid_features(pid, modma_root, cfg, [kind])
            feats[pid] = f[kind]
            if i % 20 == 0 or i == len(rows):
                print(f"  [{i}/{len(rows)}] clip={pid} segs={feats[pid].shape[0]}", flush=True)
    finally:
        apre._wav_path = old_wav

    daic_pt = torch.load(args.daic_scaler_pt, map_location="cpu", weights_only=False)
    scaler = daic_pt["scaler"]
    mean, scale = scaler["mean_"], scaler["scale_"]

    X, y, pids, genders, wavs = _assemble_split(
        rows,
        feats,
        {k: str(v) for k, v in pid2gender.items()},
        modma_root,
    )
    X = _apply_scaler(X, mean, scale)
    out_p = save_fold_pt(
        out_dir,
        f"modma_{args.split}",
        0,
        args.tag,
        kind,
        X,
        y,
        pids,
        genders,
        wavs,
        scaler,
        cfg,
    )
    print(f"[saved] {out_p} X={tuple(X.shape)} clips={len(set(pids))}", flush=True)


if __name__ == "__main__":
    main()
