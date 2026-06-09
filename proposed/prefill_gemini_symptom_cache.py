#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
전체 fold에 등장하는 고유 PID에 대해 symptom LLM 캐시만 한 번 채움 (Gemini).

무료 티어는 모델당 일일 요청 수가 매우 작을 수 있음 → 이 스크립트를 여러 날에 나눠 실행해도
이미 저장된 llm_pid/*.json 은 건너뜀.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from proposed.io_data import load_fold_pt, to_fold_data
from proposed.symptom_llm import LlmSymptomConfig, build_pid_llm_symptom_vectors


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, default="/media/user/Eunsin_2T/depression/dataset/DAIC-WOZ/preprocessed_data")
    ap.add_argument("--tag", type=str, default="logmel128")
    ap.add_argument("--daic_root", type=str, default="/media/user/Eunsin_2T/DAIC-WOZ")
    ap.add_argument("--cache_dir", type=str, default="proposed/symptom_cache")
    ap.add_argument("--model", type=str, default="gemini-2.5-flash")
    ap.add_argument("--no_fallback", action="store_true", help="lexicon 폴백 금지 (실제 Gemini만 저장)")
    args = ap.parse_args()

    out = Path(args.out_dir)
    tag = args.tag
    all_pids: set[int] = set()
    for fold in range(10):
        for split in ("train", "dev", "test"):
            d = load_fold_pt(out, split, fold, tag)
            fd = to_fold_data(d, tag=tag)
            all_pids.update(int(p) for p in fd.pids)

    uniq = sorted(all_pids)
    print(f"Unique PIDs across 10 folds: {len(uniq)}", flush=True)

    cfg = LlmSymptomConfig(provider="gemini", model=args.model, fallback_lexicon=not args.no_fallback)
    build_pid_llm_symptom_vectors(
        uniq,
        daic_root=Path(args.daic_root),
        cache_dir=Path(args.cache_dir),
        cfg=cfg,
        quiet=False,
    )
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
