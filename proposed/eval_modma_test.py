#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Protocol C: DAIC-WOZ train ckpt → MODMA test (audio-only OOD).

MODMA 공식 릴리스에 전사 없음 — symptom/LLM 미사용.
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
from proposed.eval_edaic_test import _load_pt_file, _threshold_from_prevalence
from proposed.io_data import make_loader
from proposed.metrics_full import full_classification_metrics
from proposed.patient_aggregate import evidence_weighted_aggregate
from proposed.train_proposed_10fold import _tune_threshold, _unpack_batch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--daic_out_dir", default="/media/user/Eunsin_2T/depression/dataset/DAIC-WOZ/preprocessed_data")
    ap.add_argument("--daic_fold", type=int, default=-1)
    ap.add_argument("--modma_test_pt", required=True)
    ap.add_argument("--tag", default="logmel128")
    ap.add_argument("--daic_root", default="/media/user/Eunsin_2T/DAIC-WOZ")
    ap.add_argument("--relabel_phq8_ge10", action="store_true")
    ap.add_argument("--results_dir", default="proposed/results_modma_cross")
    ap.add_argument("--threshold_metric", default="any")
    ap.add_argument(
        "--threshold_source",
        default="daic_dev_tune",
        choices=["daic_dev_tune", "daic_dev_prevalence", "modma_test_prevalence"],
    )
    ap.add_argument("--fixed_threshold", type=float, default=-1.0)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--proposed_ablation", default="none")
    ap.add_argument("--modality", default="audio", choices=["multimodal", "audio", "text"])
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = args.tag
    modality = str(args.modality)
    use_symptom = modality != "audio" and modality != "text"
    if modality == "text":
        raise ValueError("MODMA has no transcripts — use --modality audio")
    zero_audio = False
    daic_root = Path(args.daic_root)
    daic_out = Path(args.daic_out_dir)

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    fold = int(args.daic_fold) if int(args.daic_fold) >= 0 else int(ckpt.get("fold", 8))
    ckpt_ablation = str(ckpt.get("proposed_ablation") or "none")
    ablation = (
        str(args.proposed_ablation)
        if str(args.proposed_ablation) not in ("", "none")
        else ckpt_ablation
    )
    # multimodal ckpt → symptom encoder 유지 + symptom_vec=None (distill student / MODMA audio-only)
    use_symptom_text = bool(ckpt.get("use_symptom_text", False))
    if modality == "audio" and not use_symptom_text:
        pass  # 02_audio_only 등 audio-only 학습 ckpt
    elif modality == "audio":
        use_symptom_text = True

    daic_dev_pt = daic_out / f"dev_fold{fold}_{tag}.pt"
    daic_dev, _ = _load_pt_file(daic_dev_pt, tag, daic_root, bool(args.relabel_phq8_ge10))
    modma_test, _ = _load_pt_file(Path(args.modma_test_pt), tag, None, False)

    model = ProposedDepressionNet(
        audio_seq_feat_dim=128 if "logmel" in tag else 78,
        hidden=256,
        dropout=0.3,
        ablation=ablation,
        modality_dropout_p=0.0,
        audio_encoder="mamba",
        use_symptom_text=use_symptom_text,
        use_bert_with_symptom=False,
    ).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()

    def _collect(loader, use_gender: bool):
        ys, ps, pids, evs = [], [], [], []
        with torch.no_grad():
            for batch in loader:
                xb, yb, _, pidb, _ = _unpack_batch(batch, False, use_gender)
                xb = xb.to(device)
                out = model(xb, symptom_vec=None, return_dict=True)
                assert isinstance(out, ProposedOutput)
                pb = torch.sigmoid(out.logits).squeeze(1).cpu().numpy()
                ys.append(yb.numpy())
                ps.append(np.nan_to_num(pb, nan=0.5))
                pids.extend([int(x) for x in pidb])
                evs.append(out.segment_evidence.squeeze(1).cpu().numpy())
        return np.concatenate(ys), np.concatenate(ps), pids, np.concatenate(evs)

    use_gender_d = daic_dev.genders is not None
    dev_loader = make_loader(daic_dev, batch_size=args.batch_size, shuffle=False, num_workers=2)
    yseg_d, pseg_d, pid_d, ev_d = _collect(dev_loader, use_gender_d)
    y_d, p_d, _ = evidence_weighted_aggregate(yseg_d, pseg_d, pid_d, ev_d)
    daic_dev_pos_rate = float(np.mean(y_d)) if len(y_d) else 0.5

    use_gender_t = modma_test.genders is not None
    test_loader = make_loader(modma_test, batch_size=args.batch_size, shuffle=False, num_workers=2)
    yseg_t, pseg_t, pid_t, ev_t = _collect(test_loader, use_gender_t)
    y_t, p_t, _ = evidence_weighted_aggregate(yseg_t, pseg_t, pid_t, ev_t)
    modma_pos_rate = float(np.mean(y_t)) if len(y_t) else 0.5

    src = str(args.threshold_source)
    if float(args.fixed_threshold) > 0:
        thr = float(args.fixed_threshold)
        thr_source = "fixed_cli"
        protocol = "DAIC_train__MODMA_test__fixed_thr"
    elif src == "daic_dev_tune":
        thr, _ = _tune_threshold(y_d, p_d, objective=args.threshold_metric)
        thr_source = f"daic_dev_fold{fold}_metric_{args.threshold_metric}"
        protocol = "DAIC_train_dev_threshold__MODMA_test_only"
    elif src == "daic_dev_prevalence":
        thr = _threshold_from_prevalence(p_t, daic_dev_pos_rate)
        thr_source = f"daic_dev_fold{fold}_label_prevalence_on_modma_scores"
        protocol = "DAIC_train__MODMA_test__thr_by_daic_dev_prevalence"
    elif src == "modma_test_prevalence":
        thr = _threshold_from_prevalence(p_t, modma_pos_rate)
        thr_source = "modma_test_label_prevalence"
        protocol = "DAIC_train__MODMA_test__thr_by_modma_test_prevalence"
    else:
        raise ValueError(src)

    met = full_classification_metrics(y_t, p_t, thr)
    # clip-level = patient-level when 1 clip id = 1 unit
    met["protocol"] = protocol
    met["modality"] = modality
    met["audio_only"] = True
    met["use_symptom_text"] = bool(use_symptom_text)
    met["proposed_ablation"] = ablation
    met["inference"] = "audio_only_symptom_none" if use_symptom_text else "audio_only_trained"
    met["note"] = "MODMA: no official transcript; clip_id aggregated as patient unit"
    met["source_ckpt"] = str(args.ckpt)
    met["daic_fold"] = fold
    met["modma_test_pt"] = str(args.modma_test_pt)
    met["tune_best_threshold"] = float(thr)
    met["threshold_source"] = thr_source
    met["threshold_metric"] = str(args.threshold_metric)
    met["modma_test_n_clips"] = int(met.get("test_n", 0))
    met["modma_positive_rate"] = float(modma_pos_rate)
    met["daic_dev_positive_rate"] = float(daic_dev_pos_rate)

    res_dir = Path(args.results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    out_json = res_dir / "modma_test_metrics.json"
    json.dump(met, open(out_json, "w"), indent=2)
    print(json.dumps(met, indent=2))
    print(f"saved {out_json}")


if __name__ == "__main__":
    main()
