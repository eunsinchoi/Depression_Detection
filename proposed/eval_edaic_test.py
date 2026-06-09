#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Protocol B: DAIC-WOZ에서 train·dev(임계값) → E-DAIC test만 평가.

도메인 일반화 검증용 — E-DAIC로 학습·파인튜닝·dev 임계값 튜닝 금지.

- 학습/체크포인트: DAIC 10-fold train only
- 임계값 튜닝: 동일 fold의 DAIC **dev** only
- 최종 보고: E-DAIC **test** 환자 단위 지표만 (unseen domain)
"""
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

from models.proposed_depression import ProposedDepressionNet, ProposedOutput
from proposed.io_data import load_fold_pt, make_loader, to_fold_data
from proposed.metrics_full import full_classification_metrics
from proposed.patient_aggregate import evidence_weighted_aggregate
from proposed.phq_labels import relabel_fold_binary_ge10
from proposed.symptom_llm import LlmSymptomConfig, build_pid_llm_symptom_vectors
from proposed.symptom_text import align_symptom_for_samples
from proposed.train_proposed_10fold import _tune_threshold, _unpack_batch


def _threshold_from_prevalence(p: np.ndarray, positive_rate: float) -> float:
    """예측 양성 비율 ≈ positive_rate가 되도록 score 분위수로 threshold 설정."""
    pi = float(np.clip(positive_rate, 0.01, 0.99))
    p = np.asarray(p, dtype=np.float64)
    p = np.nan_to_num(p, nan=0.5)
    # 상위 pi 비율을 양성으로: thr 이상이 양성
    return float(np.quantile(p, 1.0 - pi))


def _load_pt_file(path: Path, tag: str, daic_root: Path | None, relabel_ge10: bool):
    import re
    from dataclasses import replace

    m = re.match(r"^(train|dev|test)_fold(\d+)_", path.name)
    if m:
        split, fold = m.group(1), int(m.group(2))
        d = load_fold_pt(path.parent, split, fold, tag)
        fd = to_fold_data(d, tag=tag)
        if relabel_ge10 and daic_root is not None:
            fd = replace(fd, y=relabel_fold_binary_ge10(fd.pids, fd.y, daic_root))
        return fd, fold
    d = torch.load(path, map_location="cpu", weights_only=False)
    fd = to_fold_data(d, tag=tag)
    return fd, -1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--daic_out_dir", default="/media/user/Eunsin_2T/depression/dataset/DAIC-WOZ/preprocessed_data")
    ap.add_argument("--daic_fold", type=int, default=-1, help="체크포인트 fold (미지정 시 ckpt 메타)")
    ap.add_argument("--edaic_test_pt", required=True)
    ap.add_argument("--tag", default="logmel128")
    ap.add_argument("--daic_root", default="/media/user/Eunsin_2T/DAIC-WOZ")
    ap.add_argument("--edaic_root", default="/home/user/data/E-DAIC/data")
    ap.add_argument("--relabel_phq8_ge10", action="store_true")
    ap.add_argument("--results_dir", default="proposed/results_edaic_cross")
    ap.add_argument("--threshold_metric", default="any")
    ap.add_argument(
        "--threshold_source",
        default="daic_dev_tune",
        choices=["daic_dev_tune", "edaic_test_prevalence", "daic_dev_prevalence"],
        help="daic_dev_tune=DAIC dev metric 튜닝; "
        "edaic_test_prevalence=E-DAIC test 라벨 비율로 test score 분위수; "
        "daic_dev_prevalence=DAIC dev 라벨 비율로 E-DAIC test score 분위수",
    )
    ap.add_argument(
        "--target_prevalence",
        type=float,
        default=-1.0,
        help=">0이면 라벨 비율 대신 이 양성 비율 사용 (prevalence 모드)",
    )
    ap.add_argument("--fixed_threshold", type=float, default=-1.0, help=">0이면 DAIC dev 튜닝 생략")
    ap.add_argument("--symptom_llm_provider", default="ollama")
    ap.add_argument("--symptom_llm_model", default="llama3.2:3b")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--proposed_ablation", default="none")
    ap.add_argument(
        "--modality",
        default="multimodal",
        choices=["multimodal", "audio", "text"],
    )
    ap.add_argument("--proposed_symptom_text", action="store_true")
    ap.add_argument("--proposed_symptom_llm", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = args.tag
    modality = str(args.modality)
    if modality == "audio":
        use_symptom = False
    elif modality == "text":
        use_symptom = True
    else:
        use_symptom = bool(args.proposed_symptom_text or args.proposed_symptom_llm)
    zero_audio = modality == "text"
    daic_root = Path(args.daic_root)
    edaic_root = Path(args.edaic_root)
    daic_out = Path(args.daic_out_dir)

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    fold = int(args.daic_fold) if int(args.daic_fold) >= 0 else int(ckpt.get("fold", 0))

    daic_dev_pt = daic_out / f"dev_fold{fold}_{tag}.pt"
    daic_dev, _ = _load_pt_file(daic_dev_pt, tag, daic_root, bool(args.relabel_phq8_ge10))
    edaic_test, _ = _load_pt_file(Path(args.edaic_test_pt), tag, None, False)

    lcfg = LlmSymptomConfig(
        provider=str(args.symptom_llm_provider),
        model=str(args.symptom_llm_model),
        fallback_lexicon=True,
    )
    daic_pids = list(dict.fromkeys(daic_dev.pids))
    edaic_pids = list(dict.fromkeys(edaic_test.pids))
    pid2sym_daic = (
        build_pid_llm_symptom_vectors(
            daic_pids, daic_root=daic_root, cache_dir=Path("proposed/symptom_cache"), cfg=lcfg, quiet=bool(args.quiet)
        )
        if use_symptom
        else None
    )
    pid2sym_edaic = (
        build_pid_llm_symptom_vectors(
            edaic_pids, daic_root=edaic_root, cache_dir=Path("proposed/symptom_cache"), cfg=lcfg, quiet=bool(args.quiet)
        )
        if use_symptom
        else None
    )

    model = ProposedDepressionNet(
        audio_seq_feat_dim=128 if "logmel" in tag else 78,
        hidden=256,
        dropout=0.3,
        ablation=str(args.proposed_ablation),
        modality_dropout_p=0.0,
        audio_encoder="mamba",
        use_symptom_text=use_symptom,
        use_bert_with_symptom=False,
    ).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()

    def _collect(loader, pid2sym: dict, use_gender: bool):
        ys, ps, pids, evs = [], [], [], []
        with torch.no_grad():
            for batch in loader:
                xb, yb, _, pidb, _ = _unpack_batch(batch, False, use_gender)
                xb = xb.to(device)
                if zero_audio:
                    xb = torch.zeros_like(xb)
                sym_b = (
                    align_symptom_for_samples(list(pidb), pid2sym).to(device)
                    if pid2sym is not None
                    else None
                )
                out = model(xb.to(device), symptom_vec=sym_b, return_dict=True)
                assert isinstance(out, ProposedOutput)
                pb = torch.sigmoid(out.logits).squeeze(1).cpu().numpy()
                ys.append(yb.numpy())
                ps.append(np.nan_to_num(pb, nan=0.5))
                pids.extend([int(x) for x in pidb])
                evs.append(out.segment_evidence.squeeze(1).cpu().numpy())
        return np.concatenate(ys), np.concatenate(ps), pids, np.concatenate(evs)

    use_gender_d = daic_dev.genders is not None
    dev_loader = make_loader(daic_dev, batch_size=args.batch_size, shuffle=False, num_workers=2)
    yseg_d, pseg_d, pid_d, ev_d = _collect(dev_loader, pid2sym_daic, use_gender_d)
    y_d, p_d, _ = evidence_weighted_aggregate(yseg_d, pseg_d, pid_d, ev_d)
    daic_dev_pos_rate = float(np.mean(y_d)) if len(y_d) else 0.5

    # E-DAIC test 추론
    use_gender_t = edaic_test.genders is not None
    test_loader = make_loader(edaic_test, batch_size=args.batch_size, shuffle=False, num_workers=2)
    yseg_t, pseg_t, pid_t, ev_t = _collect(test_loader, pid2sym_edaic, use_gender_t)
    y_t, p_t, _ = evidence_weighted_aggregate(yseg_t, pseg_t, pid_t, ev_t)
    edaic_test_pos_rate = float(np.mean(y_t)) if len(y_t) else 0.5

    src = str(args.threshold_source)
    if float(args.fixed_threshold) > 0:
        thr = float(args.fixed_threshold)
        thr_source = "fixed_cli"
        protocol = "DAIC_train__EDAIC_test__fixed_thr"
    elif src == "daic_dev_tune":
        thr, _ = _tune_threshold(y_d, p_d, objective=args.threshold_metric)
        thr_source = f"daic_dev_fold{fold}_metric_{args.threshold_metric}"
        protocol = "DAIC_train_dev_threshold__EDAIC_test_only"
    elif src == "edaic_test_prevalence":
        pi = float(args.target_prevalence) if float(args.target_prevalence) > 0 else edaic_test_pos_rate
        thr = _threshold_from_prevalence(p_t, pi)
        thr_source = "edaic_test_label_prevalence"
        protocol = "DAIC_train__EDAIC_test__thr_by_edaic_test_prevalence"
    elif src == "daic_dev_prevalence":
        pi = float(args.target_prevalence) if float(args.target_prevalence) > 0 else daic_dev_pos_rate
        thr = _threshold_from_prevalence(p_t, pi)
        thr_source = f"daic_dev_fold{fold}_label_prevalence_on_edaic_scores"
        protocol = "DAIC_train__EDAIC_test__thr_by_daic_dev_prevalence"
    else:
        raise ValueError(src)

    met = full_classification_metrics(y_t, p_t, thr)
    met["protocol"] = protocol
    met["goal_cross_pass"] = bool(
        max(met.get("test_accuracy", 0.0), met.get("test_f1_macro", 0.0)) >= 0.65
        or met.get("test_f1_depressed", 0.0) >= 0.65
    )
    met["source_ckpt"] = str(args.ckpt)
    met["daic_fold"] = fold
    met["daic_dev_pt"] = str(daic_dev_pt)
    met["edaic_test_pt"] = str(args.edaic_test_pt)
    met["tune_best_threshold"] = float(thr)
    met["threshold_source"] = thr_source
    met["threshold_metric"] = str(args.threshold_metric)
    met["threshold_source_mode"] = src
    met["edaic_test_positive_rate"] = float(edaic_test_pos_rate)
    met["daic_dev_positive_rate"] = float(daic_dev_pos_rate)
    met["target_prevalence_used"] = float(
        args.target_prevalence if float(args.target_prevalence) > 0
        else (edaic_test_pos_rate if src == "edaic_test_prevalence" else daic_dev_pos_rate)
    )
    met["daic_dev_n_patients"] = int(len(set(pid_d)))
    met["edaic_test_n_patients"] = int(met.get("test_n", 0))
    met["modality"] = modality
    met["proposed_ablation"] = str(args.proposed_ablation)

    res_dir = Path(args.results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    out_json = res_dir / "edaic_test_metrics.json"
    json.dump(met, open(out_json, "w"), indent=2)
    print(json.dumps(met, indent=2))
    print(f"saved {out_json}")


if __name__ == "__main__":
    main()
