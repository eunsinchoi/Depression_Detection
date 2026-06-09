#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DAIC-WOZ 공통 오디오 전처리 본체 (연구계획서 §7 · §10 공통 전처리).

전처리 순서 (기존 산출물 `meta.preprocess_order`와 동일하게 복원):

    16k mono PCM
      -> normalize [-1, 1]
      -> participant_crop      (Ellie/질문자 발화 구간 제거; 전사 타이밍 사용)
      -> silence_remove        (librosa top_db VAD)
      -> median_filter         (파형 임펄스 잡음 완화)
      -> segment               (고정 길이 윈도우 분할)
      -> { log-mel 128 | MFCC 78 }
      -> z-score scaler        (train에서 fit, 전 split에 적용)

출력 `.pt` 스키마 (proposed/io_data.load_fold_pt 호환):

    {
      "X":          FloatTensor,           # logmel: (N,1,128,128) / mfcc78: (N,78)
      "y":          LongTensor (N,),       # 세그먼트별 patient 라벨
      "pids":       list[int] (N,),
      "genders":    list[str] (N,),        # "0"/"1"
      "wavs":       list[str] (N,),
      "feature_dim": int,
      "scaler":     {"mean_": np.ndarray, "scale_": np.ndarray},
      "meta":       {...전처리 provenance...},
    }

출력 tag(예: ``logmel128_v2``)와 내부 feature 종류(``logmel128``)를 분리한다.
10-fold는 동일 PID를 split만 바꿔 재사용하므로 PID별 세그먼트 특징을 한 번만
계산해 캐시(메모리 + 디스크)에 저장하고 fold별로 조립한다.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# 내부 feature 종류 (출력 tag와 구분)
VALID_KINDS = ("logmel128", "mfcc78")


def feature_kind(tag: str) -> str:
    """출력 tag -> 내부 feature 종류. (logmel128_v2 -> logmel128, mfcc78_x -> mfcc78)"""
    t = tag.lower()
    if "logmel" in t:
        return "logmel128"
    if "mfcc" in t:
        return "mfcc78"
    raise ValueError(f"tag '{tag}'의 feature 종류를 알 수 없음. logmel/mfcc 포함 필요.")


# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class PreConfig:
    sr: int = 16000
    peak_norm: bool = True            # x / max(|x|) -> [-1,1]
    participant_only: bool = True     # Ellie/질문자 발화 제거 (Participant 턴만)
    pad_turn_sec: float = 0.0
    remove_silence: bool = True
    silence_top_db: float = 30.0
    use_median: bool = True
    median_k: int = 3                 # 홀수
    window_sec: float = 2.0
    hop_sec: float = 2.0              # == window_sec -> non-overlap
    min_keep_frac: float = 0.5
    n_fft: int = 1024
    win_length: int = 1024
    hop_length: int = 256
    fmin: float = 0.0
    fmax: float = 8000.0
    n_mels: int = 128
    time_frames: int = 128            # 세그먼트당 고정 프레임 (pad/truncate)
    n_mfcc: int = 13                  # 13 + Δ + ΔΔ = 39, (mean,std) -> 78

    def window_samples(self) -> int:
        return int(round(self.window_sec * self.sr))

    def hop_samples(self) -> int:
        return int(round(self.hop_sec * self.sr))

    def short_hash(self) -> str:
        return hashlib.sha1(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:8]


# ----------------------------------------------------------------------------
# Path helpers
# ----------------------------------------------------------------------------

def _wav_path(pid: int, daic_root: Path) -> Path:
    return daic_root / f"{pid}_P" / f"{pid}_AUDIO.wav"


def _transcript_path(pid: int, daic_root: Path) -> Path:
    return daic_root / f"{pid}_P" / f"{pid}_TRANSCRIPT.csv"


def load_gender_map(daic_root: Path) -> dict[int, int]:
    """train/dev/test split CSV에서 PID->Gender 매핑."""
    out: dict[int, int] = {}
    candidates = [
        ("train_split_Depression_AVEC2017.csv", "Participant_ID", "Gender"),
        ("dev_split_Depression_AVEC2017.csv", "Participant_ID", "Gender"),
        ("test_split_Depression_AVEC2017.csv", "participant_ID", "Gender"),
        ("full_test_split.csv", "Participant_ID", "Gender"),
    ]
    for fname, pid_col, g_col in candidates:
        p = daic_root / fname
        if not p.exists():
            continue
        try:
            df = pd.read_csv(p)
        except Exception:
            continue
        cols = {c.lower(): c for c in df.columns}
        pc = cols.get(pid_col.lower())
        gc = cols.get(g_col.lower())
        if pc is None or gc is None:
            continue
        for _, row in df.iterrows():
            try:
                out[int(row[pc])] = int(row[gc])
            except (TypeError, ValueError):
                continue
    return out


# ----------------------------------------------------------------------------
# Step 1-4: waveform preprocessing
# ----------------------------------------------------------------------------

def _load_16k_mono(path: Path, cfg: PreConfig) -> np.ndarray:
    import librosa

    y, _ = librosa.load(str(path), sr=cfg.sr, mono=True)
    return y.astype(np.float32)


def _normalize_peak(y: np.ndarray) -> np.ndarray:
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 1e-8:
        y = y / peak
    return y.astype(np.float32)


def _participant_crop(y: np.ndarray, pid: int, daic_root: Path, cfg: PreConfig) -> np.ndarray:
    """전사 타이밍으로 Participant 발화 구간만 잘라 이어붙임 (Ellie/질문자 제거)."""
    tp = _transcript_path(pid, daic_root)
    if not tp.exists():
        return y
    try:
        df = pd.read_csv(tp, sep="\t")
    except Exception:
        return y
    cols = {c.lower(): c for c in df.columns}
    spk = cols.get("speaker")
    st = cols.get("start_time")
    sp = cols.get("stop_time")
    if not (spk and st and sp):
        return y
    sub = df[df[spk].astype(str).str.lower().str.contains("participant")]
    if sub.empty:
        return y
    pad = cfg.pad_turn_sec
    chunks: list[np.ndarray] = []
    n = y.shape[0]
    for _, row in sub.iterrows():
        try:
            a = float(row[st]) - pad
            b = float(row[sp]) + pad
        except (TypeError, ValueError):
            continue
        i = max(0, int(round(a * cfg.sr)))
        j = min(n, int(round(b * cfg.sr)))
        if j > i:
            chunks.append(y[i:j])
    if not chunks:
        return y
    return np.concatenate(chunks).astype(np.float32)


def _remove_silence(y: np.ndarray, cfg: PreConfig) -> np.ndarray:
    import librosa

    if not cfg.remove_silence or y.size == 0:
        return y
    intervals = librosa.effects.split(
        y, top_db=cfg.silence_top_db, frame_length=cfg.n_fft, hop_length=cfg.hop_length
    )
    if len(intervals) == 0:
        return y
    return np.concatenate([y[s:e] for s, e in intervals]).astype(np.float32)


def _median_filter(y: np.ndarray, cfg: PreConfig) -> np.ndarray:
    if not cfg.use_median or cfg.median_k <= 1 or y.size == 0:
        return y
    from scipy.ndimage import median_filter

    k = cfg.median_k if cfg.median_k % 2 == 1 else cfg.median_k + 1
    return median_filter(y, size=k, mode="nearest").astype(np.float32)


def preprocess_waveform(pid: int, daic_root: Path, cfg: PreConfig) -> np.ndarray:
    """16k mono -> normalize -> participant_crop -> silence_remove -> median."""
    y = _load_16k_mono(_wav_path(pid, daic_root), cfg)
    if cfg.peak_norm:
        y = _normalize_peak(y)
    if cfg.participant_only:
        y = _participant_crop(y, pid, daic_root, cfg)
    y = _remove_silence(y, cfg)
    y = _median_filter(y, cfg)
    return y


# ----------------------------------------------------------------------------
# Step 5-6: segmentation + features
# ----------------------------------------------------------------------------

def _segment_indices(n: int, cfg: PreConfig) -> list[tuple[int, int]]:
    w = cfg.window_samples()
    h = cfg.hop_samples()
    if n <= 0 or w <= 0:
        return []
    if n < w:
        return [(0, n)]
    out: list[tuple[int, int]] = []
    start = 0
    while start < n:
        end = start + w
        if end <= n:
            out.append((start, end))
        else:
            if (n - start) >= int(w * cfg.min_keep_frac):
                out.append((start, n))
            break
        start += h
    return out


def _logmel_segment(seg: np.ndarray, cfg: PreConfig) -> np.ndarray:
    """(1, n_mels, time_frames) log-mel(dB) 패치."""
    import librosa

    if seg.shape[0] < cfg.win_length:
        seg = np.pad(seg, (0, cfg.win_length - seg.shape[0]))
    mel = librosa.feature.melspectrogram(
        y=seg, sr=cfg.sr, n_fft=cfg.n_fft, win_length=cfg.win_length,
        hop_length=cfg.hop_length, n_mels=cfg.n_mels, fmin=cfg.fmin, fmax=cfg.fmax, power=2.0,
    )
    logmel = librosa.power_to_db(mel, ref=np.max).astype(np.float32)  # (n_mels, frames)
    t = logmel.shape[1]
    if t < cfg.time_frames:
        logmel = np.pad(logmel, ((0, 0), (0, cfg.time_frames - t)), mode="edge")
    elif t > cfg.time_frames:
        logmel = logmel[:, : cfg.time_frames]
    return logmel[None, :, :]  # (1, n_mels, time_frames)


def _mfcc78_segment(seg: np.ndarray, cfg: PreConfig) -> np.ndarray:
    """13 MFCC + Δ + ΔΔ = 39, 시간축 (mean, std) -> 78-d."""
    import librosa

    if seg.shape[0] < cfg.win_length:
        seg = np.pad(seg, (0, cfg.win_length - seg.shape[0]))
    mfcc = librosa.feature.mfcc(
        y=seg, sr=cfg.sr, n_mfcc=cfg.n_mfcc, n_fft=cfg.n_fft,
        win_length=cfg.win_length, hop_length=cfg.hop_length,
    )
    d1 = librosa.feature.delta(mfcc)
    d2 = librosa.feature.delta(mfcc, order=2)
    feats = np.concatenate([mfcc, d1, d2], axis=0)  # (39, frames)
    return np.concatenate([feats.mean(axis=1), feats.std(axis=1)]).astype(np.float32)  # (78,)


def extract_pid_features(
    pid: int, daic_root: Path, cfg: PreConfig, kinds: list[str]
) -> dict[str, np.ndarray]:
    """PID 1명 -> {kind: (n_seg, ...)} 세그먼트 특징."""
    y = preprocess_waveform(pid, daic_root, cfg)
    segs = _segment_indices(y.shape[0], cfg)
    acc: dict[str, list[np.ndarray]] = {k: [] for k in kinds}
    for s, e in segs:
        seg = y[s:e]
        if "logmel128" in kinds:
            acc["logmel128"].append(_logmel_segment(seg, cfg))
        if "mfcc78" in kinds:
            acc["mfcc78"].append(_mfcc78_segment(seg, cfg))
    out: dict[str, np.ndarray] = {}
    for k in kinds:
        out[k] = np.stack(acc[k], axis=0).astype(np.float32) if acc[k] else np.zeros((0,), dtype=np.float32)
    return out


# ----------------------------------------------------------------------------
# Caching (by pid + kind + cfg hash)
# ----------------------------------------------------------------------------

def _cache_path(cache_dir: Path, pid: int, kind: str, cfg: PreConfig) -> Path:
    return cache_dir / f"{pid}_{kind}_{cfg.short_hash()}.npy"


def get_pid_features(
    pid: int, daic_root: Path, cfg: PreConfig, kinds: list[str], cache_dir: Path
) -> dict[str, np.ndarray]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    need: list[str] = []
    res: dict[str, np.ndarray] = {}
    for k in kinds:
        cp = _cache_path(cache_dir, pid, k, cfg)
        if cp.exists():
            try:
                res[k] = np.load(cp)
                continue
            except Exception:
                pass
        need.append(k)
    if need:
        fresh = extract_pid_features(pid, daic_root, cfg, need)
        for k in need:
            np.save(_cache_path(cache_dir, pid, k, cfg), fresh[k])
            res[k] = fresh[k]
    return res


# ----------------------------------------------------------------------------
# Fold partition
# ----------------------------------------------------------------------------

def _read_fold_split(folds_dir: Path, fold: int, split: str) -> list[tuple[int, int]]:
    """labels_{split}.csv -> [(pid, label), ...]. fold 디렉토리는 fold_{1..n}."""
    p = folds_dir / f"fold_{fold}" / f"labels_{split}.csv"
    if not p.exists():
        raise FileNotFoundError(f"Missing split csv: {p}")
    df = pd.read_csv(p)
    cols = {c.lower(): c for c in df.columns}
    pid_col = cols.get("session_id") or cols.get("participant_id") or cols.get("pid")
    lab_col = cols.get("label") or cols.get("phq8_binary")
    if pid_col is None or lab_col is None:
        raise KeyError(f"{p} 컬럼 확인 필요: {list(df.columns)}")
    rows: list[tuple[int, int]] = []
    for _, r in df.iterrows():
        try:
            rows.append((int(r[pid_col]), int(r[lab_col])))
        except (TypeError, ValueError):
            continue
    return rows


def _read_fold_split_from_existing(out_dir: Path, fold: int, split: str, ref_tag: str) -> list[tuple[int, int]]:
    """기존 산출물 `{split}_fold{fold}_{ref_tag}.pt`에서 (pid, patient라벨) partition 복원.

    proposed 파이프라인의 canonical fold(0-index) 분할을 그대로 재사용.
    세그먼트 단위 pid 중복/`synthetic` 행은 제거하고 patient당 1개 라벨로 집계.
    """
    import torch

    p = out_dir / f"{split}_fold{fold}_{ref_tag}.pt"
    if not p.exists():
        raise FileNotFoundError(
            f"partition 참조 파일 없음: {p} (--partition_source existing 사용 시 --ref_tag 필요)"
        )
    d = torch.load(p, map_location="cpu", weights_only=False)
    y = d["y"].tolist() if hasattr(d["y"], "tolist") else list(d["y"])
    seen: dict[int, int] = {}
    for i, raw in enumerate(d["pids"]):
        ps = str(raw).strip().lower()
        if ps in ("synthetic", "") or not ps.lstrip("-").isdigit():
            continue
        pid = int(float(raw))
        if pid not in seen:
            seen[pid] = int(y[i]) if i < len(y) else 0
    return [(pid, lab) for pid, lab in seen.items()]


# ----------------------------------------------------------------------------
# Fold assembly
# ----------------------------------------------------------------------------

def _assemble_split(
    rows: list[tuple[int, int]],
    pid_feats: dict[int, np.ndarray],
    pid2gender: dict[int, int],
    daic_root: Path,
) -> tuple[np.ndarray, np.ndarray, list[int], list[str], list[str]]:
    X_list, y_list, pids, genders, wavs = [], [], [], [], []
    for pid, label in rows:
        feats = pid_feats.get(pid)
        if feats is None or feats.shape[0] == 0:
            continue
        n_seg = feats.shape[0]
        X_list.append(feats)
        y_list.append(np.full((n_seg,), int(label), dtype=np.int64))
        pids.extend([int(pid)] * n_seg)
        genders.extend([str(pid2gender.get(int(pid), 0))] * n_seg)
        wavs.extend([str(_wav_path(pid, daic_root))] * n_seg)
    if not X_list:
        raise RuntimeError("No segments assembled for split (모든 PID 누락?)")
    return np.concatenate(X_list, axis=0), np.concatenate(y_list, axis=0), pids, genders, wavs


def _fit_scaler(X_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    flat = X_train.reshape(X_train.shape[0], -1)
    mean = flat.mean(axis=0).astype(np.float32)
    scale = flat.std(axis=0).astype(np.float32)
    scale[scale < 1e-6] = 1.0
    return mean, scale


def _apply_scaler(X: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    shape = X.shape
    flat = (X.reshape(shape[0], -1) - mean) / scale
    return flat.reshape(shape).astype(np.float32)


def save_fold_pt(
    out_dir: Path, split: str, fold: int, tag: str, kind: str,
    X: np.ndarray, y: np.ndarray, pids: list[int], genders: list[str], wavs: list[str],
    scaler: dict[str, np.ndarray], cfg: PreConfig,
) -> Path:
    import torch

    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "X": torch.from_numpy(np.ascontiguousarray(X)).float(),
        "y": torch.from_numpy(np.asarray(y, dtype=np.int64)),
        "pids": [int(p) for p in pids],
        "genders": [str(g) for g in genders],
        "wavs": list(wavs),
        "feature_dim": int(np.prod(X.shape[1:])),
        "scaler": {"mean_": scaler["mean_"], "scale_": scaler["scale_"]},
        "meta": {
            "tag": tag,
            "feature_kind": kind,
            "sr": cfg.sr,
            "mono_pcm": True,
            "normalize": "peak_[-1,1]" if cfg.peak_norm else "none",
            "participant_only": cfg.participant_only,
            "remove_silence": cfg.remove_silence,
            "silence_top_db": cfg.silence_top_db,
            "use_median": cfg.use_median,
            "median_k": cfg.median_k,
            "window_sec": cfg.window_sec,
            "hop_sec": cfg.hop_sec,
            "n_mels": cfg.n_mels,
            "time_frames": cfg.time_frames,
            "n_mfcc": cfg.n_mfcc,
            "scaler": "zscore_train_fit",
            "preprocess_order": (
                "16k_mono_pcm->normalize[-1,1]->participant_crop->silence_remove"
                "->median_filter->segment->{logmel128|mfcc78}->zscore(train)"
            ),
        },
    }
    p = out_dir / f"{split}_fold{fold}_{tag}.pt"
    torch.save(payload, p)
    return p


# ----------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------

def run(
    daic_root: Path,
    folds_dir: Path,
    out_dir: Path,
    tags: list[str],
    folds: list[int],
    cfg: PreConfig,
    cache_dir: Path,
    overwrite: bool = False,
    partition_source: str = "existing",
    ref_tag: str = "mfcc78",
) -> None:
    pid2gender = load_gender_map(daic_root)
    tag2kind = {t: feature_kind(t) for t in tags}
    kinds = sorted(set(tag2kind.values()))

    # fold partition 수집
    fold_rows: dict[tuple[int, str], list[tuple[int, int]]] = {}
    all_pids: set[int] = set()
    for fold in folds:
        for split in ("train", "dev", "test"):
            if partition_source == "existing":
                rows = _read_fold_split_from_existing(out_dir, fold, split, ref_tag)
            else:
                rows = _read_fold_split(folds_dir, fold, split)
            fold_rows[(fold, split)] = rows
            all_pids.update(p for p, _ in rows)

    # PID 특징 1회 계산 (kind별 캐시)
    print(f"[preprocess] unique PIDs: {len(all_pids)}  kinds={kinds}  tags={tags}", flush=True)
    feats_by_kind: dict[str, dict[int, np.ndarray]] = {k: {} for k in kinds}
    pid_sorted = sorted(all_pids)
    for i, pid in enumerate(pid_sorted, 1):
        if not _wav_path(pid, daic_root).exists():
            print(f"  [skip] pid={pid} wav 없음", flush=True)
            continue
        feats = get_pid_features(pid, daic_root, cfg, kinds, cache_dir)
        for k in kinds:
            feats_by_kind[k][pid] = feats[k]
        if i % 10 == 0 or i == len(pid_sorted):
            print(f"  [{i}/{len(pid_sorted)}] pid={pid} segs={ {k: int(feats[k].shape[0]) for k in kinds} }", flush=True)

    # fold별 조립 + 저장
    for fold in folds:
        for tag in tags:
            kind = tag2kind[tag]
            tr_rows = fold_rows[(fold, "train")]
            Xtr, *_ = _assemble_split(tr_rows, feats_by_kind[kind], pid2gender, daic_root)
            mean, scale = _fit_scaler(Xtr)
            scaler = {"mean_": mean, "scale_": scale}
            for split in ("train", "dev", "test"):
                out_p = out_dir / f"{split}_fold{fold}_{tag}.pt"
                if out_p.exists() and not overwrite:
                    print(f"  [exists] {out_p.name} (skip; --overwrite로 재생성)", flush=True)
                    continue
                X, y, pids, genders, wavs = _assemble_split(
                    fold_rows[(fold, split)], feats_by_kind[kind], pid2gender, daic_root
                )
                X = _apply_scaler(X, mean, scale)
                p = save_fold_pt(out_dir, split, fold, tag, kind, X, y, pids, genders, wavs, scaler, cfg)
                print(
                    f"  [saved] {p.name}  X={tuple(X.shape)} pos={int(np.sum(y))}/{len(y)} pids={len(set(pids))}",
                    flush=True,
                )


def main() -> None:
    ap = argparse.ArgumentParser(description="DAIC-WOZ 공통 오디오 전처리 (계획서 §7·§10)")
    ap.add_argument("--daic_root", type=str, default="/media/user/Eunsin_2T/DAIC-WOZ")
    ap.add_argument("--folds_dir", type=str, default="/media/user/Eunsin_2T/SBT-Net/data/daic_woz/folds_10")
    ap.add_argument("--out_dir", type=str, default="/media/user/Eunsin_2T/depression/dataset/DAIC-WOZ/preprocessed_data")
    ap.add_argument("--cache_dir", type=str, default="")
    ap.add_argument("--tags", type=str, default="logmel128_v2,mfcc78_v2", help="출력 tag (쉼표구분)")
    ap.add_argument("--folds", type=str, default="", help="예: '0-9' 또는 '0,1,2' (미지정 시 source별 기본)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument(
        "--partition_source", type=str, default="existing", choices=["existing", "folds_dir"],
        help="fold 분할 출처: existing=기존 .pt(fold0~9, canonical) / folds_dir=labels_*.csv(fold_1~10)",
    )
    ap.add_argument("--ref_tag", type=str, default="mfcc78", help="partition_source=existing일 때 분할 참조 tag")
    # 레거시 CLI 호환
    ap.add_argument("--tag", type=str, default="", help="(레거시) 단일 tag → --tags로 매핑")
    ap.add_argument("--n_folds", type=int, default=0, help="(레거시) fold 개수")
    ap.add_argument("--model_name", type=str, default="")
    ap.add_argument("--dataset", type=str, default="")
    ap.add_argument("--split_mode", type=str, default="")
    # 전처리 하이퍼파라미터
    ap.add_argument("--sr", type=int, default=16000)
    ap.add_argument("--no_participant_crop", action="store_true")
    ap.add_argument("--no_silence", action="store_true")
    ap.add_argument("--silence_top_db", type=float, default=30.0)
    ap.add_argument("--no_median", action="store_true")
    ap.add_argument("--median_k", type=int, default=3)
    ap.add_argument("--window_sec", type=float, default=2.0)
    ap.add_argument("--hop_sec", type=float, default=2.0)
    ap.add_argument("--n_mels", type=int, default=128)
    ap.add_argument("--time_frames", type=int, default=128)
    ap.add_argument("--n_mfcc", type=int, default=13)
    args, _unknown = ap.parse_known_args()

    tags_str = args.tag if args.tag else args.tags
    tags = [t.strip() for t in tags_str.split(",") if t.strip()]
    for t in tags:
        feature_kind(t)  # 검증 (지원 안되면 ValueError)

    folds_str = args.folds
    if not folds_str:
        if args.n_folds and args.n_folds > 0:
            n = int(args.n_folds)
            folds_str = f"0-{n - 1}" if args.partition_source == "existing" else f"1-{n}"
        else:
            folds_str = "0-9" if args.partition_source == "existing" else "1-10"
    if "-" in folds_str:
        a, b = folds_str.split("-")
        folds = list(range(int(a), int(b) + 1))
    else:
        folds = [int(x) for x in folds_str.split(",") if x.strip()]

    cfg = PreConfig(
        sr=args.sr,
        participant_only=not args.no_participant_crop,
        remove_silence=not args.no_silence,
        silence_top_db=args.silence_top_db,
        use_median=not args.no_median,
        median_k=args.median_k,
        window_sec=args.window_sec,
        hop_sec=args.hop_sec,
        n_mels=args.n_mels,
        time_frames=args.time_frames,
        n_mfcc=args.n_mfcc,
    )

    out_dir = Path(args.out_dir)
    cache_dir = Path(args.cache_dir) if args.cache_dir else out_dir / "_seg_cache"
    print("[preprocess] config:", json.dumps(asdict(cfg), ensure_ascii=False), flush=True)
    print(f"[preprocess] partition_source={args.partition_source} ref_tag={args.ref_tag} folds={folds}", flush=True)
    run(
        daic_root=Path(args.daic_root),
        folds_dir=Path(args.folds_dir),
        out_dir=out_dir,
        tags=tags,
        folds=folds,
        cfg=cfg,
        cache_dir=cache_dir,
        overwrite=args.overwrite,
        partition_source=args.partition_source,
        ref_tag=args.ref_tag,
    )
    print("[preprocess] done.", flush=True)


if __name__ == "__main__":
    main()
