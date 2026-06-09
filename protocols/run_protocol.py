#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Protocol A–D runner (연구계획서 §12)."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
TRAIN = ROOT / "proposed" / "train_proposed_10fold.py"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=["A", "B", "C", "D"], required=True)
    ap.add_argument("--out_dir", default="/media/user/Eunsin_2T/depression/dataset/DAIC-WOZ/preprocessed_data")
    ap.add_argument("--tag", default="logmel128")
    ap.add_argument("--results_dir", default="proposed/results_protocol")
    ap.add_argument("--fold", type=int, default=0)
    args = ap.parse_args()

    if args.protocol == "A":
        env = os.environ.copy()
        env.update(
            {
                "TAG": args.tag,
                "RESULTS_DIR": args.results_dir,
                "PROPOSED_LOAD_TEXT": "1",
                "PROPOSED_SYMPTOM": "1",
            }
        )
        subprocess.run(["bash", str(ROOT / "proposed" / "run_train_10fold.sh")], cwd=ROOT, check=True, env=env)
        return

    if args.protocol == "B":
        print(
            "[Protocol B] Cross-dataset DAIC↔E-DAIC\n"
            "  1) E-DAIC를 동일 전처리로 .pt 생성\n"
            "  2) train: --out_dir DAIC, test: --out_dir EDAIC (별도 eval 스크립트 확장)\n"
            "  현재 레포: 안내-only"
        )
        return

    if args.protocol == "C":
        script = ROOT / "proposed" / "run_modma_protocol_c.sh"
        if not script.exists():
            print("[Protocol C] missing", script)
            sys.exit(1)
        subprocess.run(["bash", str(script)], cwd=ROOT, check=True)
        return

    # Protocol D
    for p in [0.0, 0.5, 1.0]:
        rd = Path(args.results_dir) / f"moddrop_{p}"
        rd.mkdir(parents=True, exist_ok=True)
        cmd = [
            PY,
            str(TRAIN),
            "--out_dir",
            args.out_dir,
            "--tag",
            args.tag,
            "--results_dir",
            str(rd),
            "--fold",
            str(args.fold),
            "--proposed_symptom_text",
            "--proposed_modality_dropout_p",
            str(p),
            "--lambda_distill",
            "0.3",
            "--quiet",
        ]
        subprocess.run(cmd, cwd=ROOT, check=True)
    print(f"[Protocol D] fold={args.fold} done → {args.results_dir}")


if __name__ == "__main__":
    main()
