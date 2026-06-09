# -*- coding: utf-8 -*-
"""Proposed model 10-fold trainer — 연구계획서 §10–13 정합."""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.proposed_depression import ProposedDepressionNet, ProposedOutput
from proposed.io_data import load_fold_pt, make_loader, to_fold_data
from proposed.metrics_full import full_classification_metrics
from proposed.patient_aggregate import evidence_weighted_aggregate
from proposed.phq_labels import align_phq8_for_pids, load_phq8_scores, relabel_fold_binary_ge10
from proposed.symptom_llm import LlmSymptomConfig, build_pid_llm_symptom_vectors
from proposed.symptom_text import SymptomTextConfig, align_symptom_for_samples, build_pid_symptom_vectors
from proposed.text_embeddings import TextEmbedConfig, align_text_embeddings_for_samples, build_pid_text_embeddings


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def _passes_save_gate(metrics: dict, min_score: float) -> bool:
    acc = float(metrics.get("test_accuracy", 0.0))
    f1 = float(metrics.get("test_f1_macro", metrics.get("test_f1_avg", 0.0)))
    return acc > min_score or f1 > min_score


_METRIC_KEYS = {
    "acc": "test_accuracy",
    "accuracy": "test_accuracy",
    "f1": "test_f1_depressed",
    "f1_dep": "test_f1_depressed",
    "macro_f1": "test_f1_macro",
    "ua": "test_UA",
    "wa": "test_WA",
}


def _metric_value(metrics: dict, name: str) -> float:
    key = _METRIC_KEYS.get(name, "test_accuracy")
    return float(metrics.get(key, 0.0))


def _objective_value(metrics: dict, objective: str) -> float:
    """objective='any'면 acc·f1 중 큰 값(사용자 목표: acc 또는 f1 충족)."""
    if objective == "any":
        return max(_metric_value(metrics, "acc"), _metric_value(metrics, "f1"))
    return _metric_value(metrics, objective)


def _selection_score(y: np.ndarray, p: np.ndarray, metric: str) -> float:
    """best-epoch 선택 점수. 'auroc'는 threshold-free라 작은 dev에서 가장 견고."""
    y = np.asarray(y).reshape(-1)
    if metric in ("auroc", "auc"):
        if len(np.unique(y)) >= 2:
            from sklearn.metrics import roc_auc_score
            return float(roc_auc_score(y, np.asarray(p).reshape(-1)))
        return 0.5
    _, score = _tune_threshold(y, p, objective=metric)
    return score


def _tune_threshold(y: np.ndarray, p: np.ndarray, objective: str = "any") -> tuple[float, float]:
    """dev에서 objective를 최대화하는 threshold 탐색. (best_thr, best_score) 반환."""
    best_thr, best = 0.5, -1.0
    for thr in np.linspace(0.05, 0.95, 37):
        met = full_classification_metrics(y, p, float(thr), prefix="t")
        score = _objective_value(met, objective)
        if score > best:
            best, best_thr = score, float(thr)
    return best_thr, best


def _tune_threshold_ua(y: np.ndarray, p: np.ndarray) -> float:
    thr, _ = _tune_threshold(y, p, objective="ua")
    return thr


@torch.no_grad()
def _forward_batch(
    model: ProposedDepressionNet,
    xb: torch.Tensor,
    *,
    device: torch.device,
    symptom_vec: torch.Tensor | None,
    bert_vec: torch.Tensor | None,
    grl_lambda: float,
) -> ProposedOutput:
    model.eval()
    out = model(
        xb.to(device),
        grl_lambda=grl_lambda,
        symptom_vec=symptom_vec.to(device) if symptom_vec is not None else None,
        bert_vec=bert_vec.to(device) if bert_vec is not None else None,
        return_dict=True,
    )
    assert isinstance(out, ProposedOutput)
    return out


def _unpack_batch(batch, use_phq: bool, use_gender: bool):
  # flexible batch tuple
    if use_phq and use_gender:
        xb, yb, yreg, pidb, gb = batch
        return xb, yb, yreg, pidb, gb
    if use_phq:
        xb, yb, yreg, pidb = batch
        return xb, yb, yreg, pidb, None
    if use_gender:
        xb, yb, pidb, gb = batch
        return xb, yb, None, pidb, gb
    xb, yb, pidb = batch
    return xb, yb, None, pidb, None


def main() -> None:
    ap = argparse.ArgumentParser(description="Proposed plan-compliant 10-fold trainer")
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--tag", type=str, default="mfcc78")
    ap.add_argument("--results_dir", type=str, required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--max_epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--quiet", action="store_true")

    ap.add_argument("--proposed_audio_encoder", type=str, default="mamba", choices=["mamba", "gru", "mlp"])
    ap.add_argument("--proposed_ablation", type=str, default="none")
    ap.add_argument(
        "--modality",
        type=str,
        default="multimodal",
        choices=["multimodal", "audio", "text"],
        help="§15-1: audio-only | text-only | multimodal",
    )
    ap.add_argument("--proposed_hidden", type=int, default=256)
    ap.add_argument("--proposed_dropout", type=float, default=0.3)
    ap.add_argument("--proposed_modality_dropout_p", type=float, default=0.2)
    ap.add_argument("--proposed_mamba_seq_len", type=int, default=16)
    ap.add_argument("--proposed_mamba_n_layers", type=int, default=2)

    ap.add_argument("--proposed_symptom_text", action="store_true", help="증상 축 evidence (§10.2)")
    ap.add_argument("--proposed_symptom_llm", action="store_true", help="Gemini symptom-guided LLM (§10.2)")
    ap.add_argument(
        "--symptom_llm_provider",
        type=str,
        default="gemini",
        choices=["gemini", "ollama", "groq"],
        help="symptom LLM 백엔드 (나중에 gemini만 교체 가능)",
    )
    ap.add_argument("--symptom_llm_model", type=str, default="", help="provider별 모델명 (비우면 기본값)")
    ap.add_argument("--gemini_model", type=str, default="", help="(deprecated) use --symptom_llm_model")
    ap.add_argument("--ollama_base_url", type=str, default="http://127.0.0.1:11434")
    ap.add_argument("--proposed_load_text", action="store_true", help="BERT + symptom (legacy flag)")
    ap.add_argument("--no_bert_with_symptom", action="store_true")
    ap.add_argument("--relabel_phq8_ge10", action="store_true", help="PHQ8_Score>=10 patient 라벨로 y 덮어쓰기")
    ap.add_argument(
        "--symptom_llm_no_fallback",
        action="store_true",
        help="Gemini 실패 시 lexicon 폴백 비활성 (API 필수)",
    )
    ap.add_argument("--daic_root", type=str, default="/media/user/Eunsin_2T/DAIC-WOZ")
    ap.add_argument("--hf_model", type=str, default="bert-base-uncased")
    ap.add_argument("--text_cache_dir", type=str, default="proposed/symptom_cache")

    ap.add_argument("--lambda_adv", type=float, default=0.3)
    ap.add_argument("--lambda_phq", type=float, default=0.1)
    ap.add_argument("--lambda_uncertainty", type=float, default=0.05)
    ap.add_argument("--lambda_distill", type=float, default=0.2)
    ap.add_argument("--grl_lambda", type=float, default=1.0)
    ap.add_argument("--use_phq_regression", action="store_true")
    ap.add_argument(
        "--ckpt_dir",
        type=str,
        default=None,
        help="Save fold checkpoint when dev acc/f1 exceeds --min_save_score",
    )
    ap.add_argument(
        "--min_save_score",
        type=float,
        default=0.75,
        help="Save checkpoint only when dev acc or f1 exceeds this value",
    )
    # --- 목표 지표 / 클래스 불균형 (Phase 1: 동일데이터 ≥0.8) ---
    ap.add_argument(
        "--select_metric",
        type=str,
        default="auroc",
        help="best-epoch 선택 기준(dev): auroc|any|acc|f1|macro_f1|ua",
    )
    ap.add_argument(
        "--threshold_metric",
        type=str,
        default="any",
        help="최종 test 임계값 튜닝 목표(dev): any|acc|f1|macro_f1|ua",
    )
    ap.add_argument("--balanced_sampler", action="store_true", help="minority oversampling (50:50 균형) — 기존 synthetic 균형 대체")
    ap.add_argument("--pos_weight", type=float, default=0.0, help="BCE 양성 클래스 가중 (0=off)")
    ap.add_argument("--focal", action="store_true", help="focal loss 사용 (BCE 대체)")
    ap.add_argument("--focal_gamma", type=float, default=2.0)
    ap.add_argument("--focal_alpha", type=float, default=0.25)

    args = ap.parse_args()
    modality = str(args.modality)
    if modality == "audio":
        use_symptom = False
        use_bert = False
    elif modality == "text":
        use_symptom = bool(args.proposed_symptom_text or args.proposed_load_text or args.proposed_symptom_llm)
        if not use_symptom:
            use_symptom = True  # text-only는 symptom/LLM 경로 필수
        use_bert = use_symptom and not args.no_bert_with_symptom
    else:
        use_symptom = args.proposed_symptom_text or args.proposed_load_text or args.proposed_symptom_llm
        use_bert = use_symptom and not args.no_bert_with_symptom
    zero_audio = modality == "text"

    _set_seed(args.seed + int(args.fold))
    out_dir = Path(args.out_dir)
    res_dir = Path(args.results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tag = args.tag
    audio_feat_dim = 128 if "logmel" in tag else 78

    tr = to_fold_data(load_fold_pt(out_dir, "train", args.fold, tag), tag=tag)
    dv = to_fold_data(load_fold_pt(out_dir, "dev", args.fold, tag), tag=tag)
    te = to_fold_data(load_fold_pt(out_dir, "test", args.fold, tag), tag=tag)

    daic_root = Path(args.daic_root)
    if args.relabel_phq8_ge10:
        tr = replace(tr, y=relabel_fold_binary_ge10(tr.pids, tr.y, daic_root))
        dv = replace(dv, y=relabel_fold_binary_ge10(dv.pids, dv.y, daic_root))
        te = replace(te, y=relabel_fold_binary_ge10(te.pids, te.y, daic_root))

    pid2sym = pid2bert = None
    all_pids = tr.pids + dv.pids + te.pids
    if use_symptom:
        cache_dir = Path(args.text_cache_dir)
        if args.proposed_symptom_llm:
            model = str(args.symptom_llm_model or args.gemini_model or "")
            lcfg = LlmSymptomConfig(
                provider=str(args.symptom_llm_provider),
                model=model,
                ollama_base_url=str(args.ollama_base_url),
                fallback_lexicon=not args.symptom_llm_no_fallback,
            )
            pid2sym = build_pid_llm_symptom_vectors(
                all_pids,
                daic_root=daic_root,
                cache_dir=cache_dir,
                cfg=lcfg,
                quiet=bool(args.quiet),
            )
        else:
            scfg = SymptomTextConfig(hf_model=args.hf_model, use_bert_refine=use_bert)
            pid2sym = build_pid_symptom_vectors(
                all_pids,
                daic_root=daic_root,
                cache_dir=cache_dir,
                cfg=scfg,
                device=device,
            )
    if use_bert:
        bcfg = TextEmbedConfig(hf_model=args.hf_model)
        pid2bert = build_pid_text_embeddings(
            all_pids,
            daic_root=Path(args.daic_root),
            cache_dir=Path(args.text_cache_dir),
            cfg=bcfg,
            device=device,
        )

    pid2phq = load_phq8_scores(Path(args.daic_root)) if args.use_phq_regression else None
    yreg_tr = torch.from_numpy(align_phq8_for_pids(tr.pids, pid2phq)) / 24.0 if pid2phq else None
    yreg_dv = torch.from_numpy(align_phq8_for_pids(dv.pids, pid2phq)) / 24.0 if pid2phq else None
    yreg_te = torch.from_numpy(align_phq8_for_pids(te.pids, pid2phq)) / 24.0 if pid2phq else None

    train_loader = make_loader(tr, y_reg=yreg_tr, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, balanced=bool(args.balanced_sampler))
    dev_loader = make_loader(dv, y_reg=yreg_dv, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = make_loader(te, y_reg=yreg_te, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = ProposedDepressionNet(
        audio_seq_feat_dim=audio_feat_dim,
        hidden=int(args.proposed_hidden),
        dropout=float(args.proposed_dropout),
        ablation=str(args.proposed_ablation),
        modality_dropout_p=float(args.proposed_modality_dropout_p),
        audio_encoder=str(args.proposed_audio_encoder),
        mamba_seq_len=int(args.proposed_mamba_seq_len),
        mamba_n_layers=int(args.proposed_mamba_n_layers),
        use_symptom_text=use_symptom,
        use_bert_with_symptom=use_bert,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))

    best_val = -1.0  # dev objective (높을수록 좋음)
    best_state = None
    bad = 0
    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else None
    if ckpt_dir:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = (
        ckpt_dir / f"fold_{int(args.fold)}_{tag}.pt" if ckpt_dir else None
    )

    use_phq = pid2phq is not None
    use_gender = tr.genders is not None

    def _collect(loader):
        ys, ps, pids, evs = [], [], [], []
        with torch.no_grad():
            for batch in loader:
                xb, yb, _, pidb, _ = _unpack_batch(batch, use_phq, use_gender)
                xb = xb.to(device)
                if zero_audio:
                    xb = torch.zeros_like(xb)
                sym_b = (
                    align_symptom_for_samples(list(pidb), pid2sym).to(device)
                    if pid2sym
                    else None
                )
                bert_b = (
                    align_text_embeddings_for_samples(list(pidb), pid2bert).to(device)
                    if pid2bert
                    else None
                )
                out = model(
                    xb.to(device),
                    symptom_vec=sym_b,
                    bert_vec=bert_b,
                    return_dict=True,
                )
                assert isinstance(out, ProposedOutput)
                pb = torch.sigmoid(out.logits).squeeze(1).cpu().numpy()
                ys.append(yb.numpy())
                ps.append(pb)
                pids.extend([int(x) for x in pidb])
                evs.append(out.segment_evidence.squeeze(1).cpu().numpy())
        ps_arr = np.concatenate(ps)
        ps_arr = np.nan_to_num(ps_arr, nan=0.5, posinf=1.0, neginf=0.0)
        return np.concatenate(ys), ps_arr, pids, np.concatenate(evs)

    # 분류 손실 (BCE + pos_weight | focal) — 클래스 불균형 처리
    pos_weight_t = (
        torch.tensor([float(args.pos_weight)], device=device)
        if float(args.pos_weight) > 0
        else None
    )

    def cls_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if args.focal:
            ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
            p = torch.sigmoid(logits)
            pt = p * targets + (1 - p) * (1 - targets)
            alpha_t = float(args.focal_alpha) * targets + (1 - float(args.focal_alpha)) * (1 - targets)
            return (alpha_t * (1 - pt).pow(float(args.focal_gamma)) * ce).mean()
        return F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight_t)

    for epoch in range(int(args.max_epochs)):
        model.train()
        losses = []
        for batch in train_loader:
            xb, yb, yreg_b, pidb, gb = _unpack_batch(batch, use_phq, use_gender)
            xb = xb.to(device)
            if zero_audio:
                xb = torch.zeros_like(xb)
            yb = yb.to(device).view(-1, 1)
            sym_b = align_symptom_for_samples(list(pidb), pid2sym).to(device) if pid2sym else None
            bert_b = align_text_embeddings_for_samples(list(pidb), pid2bert).to(device) if pid2bert else None

            out = model(
                xb,
                grl_lambda=float(args.grl_lambda),
                symptom_vec=sym_b,
                bert_vec=bert_b,
                return_dict=True,
            )
            assert isinstance(out, ProposedOutput)
            loss = cls_loss(out.logits, yb)

            if pid2phq is not None and yreg_b is not None and out.phq_pred is not None:
                yr = yreg_b.to(device).view(-1, 1)
                loss = loss + float(args.lambda_phq) * F.mse_loss(torch.sigmoid(out.phq_pred), yr)

            if out.log_var is not None:
                loss = loss + float(args.lambda_uncertainty) * ProposedDepressionNet.uncertainty_loss(
                    out.log_var, yb, out.logits
                )

            if out.adv_logits is not None and gb is not None:
                g = torch.as_tensor(gb, device=device, dtype=torch.long)
                ds = torch.zeros_like(g)
                lang = torch.zeros_like(g)
                loss_adv = (
                    F.cross_entropy(out.adv_logits["dataset"], ds)
                    + F.cross_entropy(out.adv_logits["language"], lang)
                    + F.cross_entropy(out.adv_logits["gender"], g)
                )
                loss = loss + float(args.lambda_adv) * loss_adv

            if float(args.lambda_distill) > 0 and use_symptom:
                out_student = model(
                    xb,
                    grl_lambda=0.0,
                    symptom_vec=None,
                    bert_vec=None,
                    return_dict=True,
                )
                assert isinstance(out_student, ProposedOutput)
                p_t = torch.sigmoid(out.logits.detach())
                p_s = torch.sigmoid(out_student.logits)
                loss = loss + float(args.lambda_distill) * F.mse_loss(p_s, p_t)

            if not torch.isfinite(loss):
                opt.zero_grad(set_to_none=True)
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach().cpu()))

        # best-epoch 선택: dev AUROC(threshold-free, 작은 dev에 견고) 기본
        model.eval()
        y_d_ep, p_d_ep, pid_d_ep, ev_d_ep = _collect(dev_loader)
        y_d_ep, p_d_ep, _ = evidence_weighted_aggregate(y_d_ep, p_d_ep, pid_d_ep, ev_d_ep)
        dev_score = _selection_score(y_d_ep, p_d_ep, args.select_metric)
        thr_ep, _ = _tune_threshold(y_d_ep, p_d_ep, objective=args.threshold_metric)
        dev_ep = full_classification_metrics(y_d_ep, p_d_ep, thr_ep)
        if not args.quiet:
            print(
                f"[epoch {epoch:03d}] train={np.mean(losses):.4f} "
                f"dev_{args.select_metric}={dev_score:.4f} "
                f"(acc={dev_ep['test_accuracy']:.3f} f1={dev_ep['test_f1_depressed']:.3f} thr={thr_ep:.2f})",
                flush=True,
            )

        if dev_score > best_val + 1e-6:
            best_val = dev_score
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            bad = 0
            if ckpt_path is not None and _passes_save_gate(dev_ep, float(args.min_save_score)):
                torch.save(
                    {
                        "state_dict": best_state,
                        "fold": int(args.fold),
                        "tag": tag,
                        "dev_accuracy": dev_ep.get("test_accuracy"),
                        "dev_f1_macro": dev_ep.get("test_f1_macro"),
                        "epoch": epoch,
                    },
                    ckpt_path,
                )
        else:
            bad += 1
            if bad >= int(args.patience):
                break

    if best_state is not None:
        model.load_state_dict(best_state, strict=True)

    yseg_d, pseg_d, pid_d, ev_d = _collect(dev_loader)
    y_d, p_d, pidord_d = evidence_weighted_aggregate(yseg_d, pseg_d, pid_d, ev_d)
    thr, _ = _tune_threshold(y_d, p_d, objective=args.threshold_metric)

    yseg_t, pseg_t, pid_t, ev_t = _collect(test_loader)
    y_t, p_t, pidord_t = evidence_weighted_aggregate(yseg_t, pseg_t, pid_t, ev_t)
    met = full_classification_metrics(y_t, p_t, thr)

    # segment(발화) 단위 지표 — dev 세그먼트로 임계값 튜닝 후 test 세그먼트 평가
    seg_thr, _ = _tune_threshold(yseg_d, pseg_d, objective=args.threshold_metric)
    seg_met = full_classification_metrics(yseg_t, pseg_t, seg_thr)
    for k, v in seg_met.items():
        met[f"seg_{k}"] = v
    met["seg_tune_best_threshold"] = float(seg_thr)

    # 앙상블용 patient 단위 확률 저장 (seed별)
    np.savez(
        res_dir / f"fold_{int(args.fold)}_seed{int(args.seed)}_probs.npz",
        dev_pid=np.asarray(pidord_d), dev_y=np.asarray(y_d), dev_p=np.asarray(p_d),
        test_pid=np.asarray(pidord_t), test_y=np.asarray(y_t), test_p=np.asarray(p_t),
    )

    if ckpt_path is not None and _passes_save_gate(met, float(args.min_save_score)):
        torch.save(
            {
                "state_dict": model.state_dict(),
                "fold": int(args.fold),
                "tag": tag,
                "test_accuracy": met.get("test_accuracy"),
                "test_f1_macro": met.get("test_f1_macro"),
                "phase": "final_test",
            },
            ckpt_path.with_name(ckpt_path.stem + "_test.pt"),
        )

    # E-DAIC cross-test용: DAIC 학습 가중치 저장 (best dev epoch)
    if best_state is not None:
        weights_pt = res_dir / f"fold_{int(args.fold)}_{tag}_weights.pt"
        torch.save(
            {
                "state_dict": best_state,
                "fold": int(args.fold),
                "tag": tag,
                "modality": modality,
                "proposed_ablation": str(args.proposed_ablation),
                "use_symptom_text": bool(use_symptom),
                "dev_accuracy": float(best_val) if best_val > 0 else None,
                "phase": "daic_best_dev",
            },
            weights_pt,
        )
        met["weights_pt"] = str(weights_pt)

    met["tune_best_threshold"] = float(thr)
    met["tune_metric"] = str(args.threshold_metric)
    met["select_metric"] = str(args.select_metric)
    met["threshold_metric"] = str(args.threshold_metric)
    met["pos_weight"] = float(args.pos_weight)
    met["focal"] = bool(args.focal)
    met["goal_within_pass"] = bool(
        max(met.get("test_accuracy", 0.0), met.get("test_f1_depressed", 0.0)) >= 0.8
    )
    met["model"] = "proposed_depression_plan"
    met["fold"] = int(args.fold)
    met["tag"] = tag
    met["proposed_audio_encoder"] = str(args.proposed_audio_encoder)
    met["proposed_ablation"] = str(args.proposed_ablation)
    met["modality"] = modality
    met["zero_audio"] = bool(zero_audio)
    met["proposed_symptom_text"] = bool(use_symptom)
    met["proposed_symptom_llm"] = bool(args.proposed_symptom_llm)
    met["proposed_load_text"] = bool(use_bert)
    met["relabel_phq8_ge10"] = bool(args.relabel_phq8_ge10)
    met["symptom_llm_provider"] = str(args.symptom_llm_provider) if args.proposed_symptom_llm else None
    met["symptom_llm_model"] = (
        (args.symptom_llm_model or args.gemini_model or LlmSymptomConfig(provider=args.symptom_llm_provider).resolved_model())
        if args.proposed_symptom_llm
        else None
    )
    met["gemini_model"] = met["symptom_llm_model"]  # legacy field
    met["plan_compliant"] = True

    out_path = res_dir / f"fold_{int(args.fold)}_metrics.json"
    out_path.write_text(json.dumps(met, ensure_ascii=False, indent=2), encoding="utf-8")
    if not args.quiet:
        print(json.dumps(met, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
