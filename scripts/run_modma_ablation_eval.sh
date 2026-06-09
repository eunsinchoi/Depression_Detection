#!/usr/bin/env bash
# Protocol C: 슬라이드 §15 어블레이션 중 MODMA audio-only OOD 평가 가능 항목
#
# 공통: DAIC fold8 ckpt, MODMA test, symptom/LLM 미입력 (symptom_vec=None),
#       임계값 daic_dev_tune (공식 cross)
set -u
cd "$(dirname "$0")/.."
PY=/home/user/miniconda3/envs/ces/bin/python3
MODMA_ROOT=/home/user/data/MODMA/MODMA/data
MODMA_OUT=/media/user/Eunsin_2T/depression/dataset/MODMA/preprocessed_data
DAIC_OUT=/media/user/Eunsin_2T/depression/dataset/DAIC-WOZ/preprocessed_data
ABL=proposed/results_ablation
OUT=proposed/results_modma_cross/ablation
FOLD=8
THR=daic_dev_tune
LOG=proposed/logs/modma_ablation_$(date +%Y%m%d_%H%M%S).log

export PYTHONPATH="${PWD}:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"

mkdir -p "$OUT" proposed/logs "$MODMA_OUT"
exec > >(tee -a "$LOG") 2>&1
echo "=== MODMA ablation eval | fold=$FOLD thr=$THR | log=$LOG ==="

ensure_modma_pt() {
  local tag="$1"
  local pt="${MODMA_OUT}/modma_test_fold0_${tag}.pt"
  [[ -f "$pt" ]] && return 0
  local scaler="${DAIC_OUT}/train_fold${FOLD}_${tag}.pt"
  echo "[export] MODMA test tag=$tag scaler=$scaler"
  $PY preprocess/modma_export_logmel128.py \
    --modma_root "$MODMA_ROOT" --split test \
    --out_dir "$MODMA_OUT" --tag "$tag" \
    --daic_scaler_pt "$scaler"
}

eval_one() {
  local name="$1" label="$2" tag="$3" weights="$4"
  shift 4
  if [[ ! -f "$weights" ]]; then
    echo "[SKIP] $label — missing $weights"
    return 1
  fi
  ensure_modma_pt "$tag"
  local res="${OUT}/${name}_${THR}"
  echo "[EVAL] $label ($name)"
  $PY proposed/eval_modma_test.py \
    --ckpt "$weights" --daic_fold "$FOLD" \
    --modma_test_pt "${MODMA_OUT}/modma_test_fold0_${tag}.pt" \
    --tag "$tag" --relabel_phq8_ge10 \
    --modality audio --threshold_source "$THR" \
    --results_dir "$res" --quiet "$@"
}

# name | 슬라이드 라벨 | tag | weights | extra args
eval_one "01_multimodal_full" "Proposed (full, audio-only fallback)" logmel128 \
  "${ABL}/01_multimodal_full/fold_${FOLD}_logmel128_weights.pt"

eval_one "04_audio_mfcc78" "w/o Audio Mamba (MFCC78)" mfcc78 \
  "${ABL}/04_audio_mfcc78/fold_${FOLD}_mfcc78_weights.pt"

eval_one "05_text_lexicon_only" "w/o symptom-guided LLM (lexicon)" logmel128 \
  "${ABL}/05_text_lexicon_only/fold_${FOLD}_logmel128_weights.pt"

eval_one "06_no_invariant" "w/o invariant disentanglement" logmel128 \
  "${ABL}/06_no_invariant/fold_${FOLD}_logmel128_weights.pt" \
  --proposed_ablation no_invariant

eval_one "07_no_evidence" "w/o evidence-aware aggregation" logmel128 \
  "${ABL}/07_no_evidence/fold_${FOLD}_logmel128_weights.pt" \
  --proposed_ablation no_evidence

eval_one "08_no_dropout_no_distill" "w/o modality dropout (+ distill off)" logmel128 \
  "${ABL}/08_no_dropout_no_distill/fold_${FOLD}_logmel128_weights.pt"

eval_one "10_no_uncertainty" "w/o uncertainty head" logmel128 \
  "${ABL}/10_no_uncertainty/fold_${FOLD}_logmel128_weights.pt" \
  --proposed_ablation no_uncertainty

# 참고: dropout+distill 학습 레시피 (슬라이드 ref.)
eval_one "09_with_dropout_distill" "w/ modality dropout + distillation (ref.)" logmel128 \
  "${ABL}/09_with_dropout_distill/fold_${FOLD}_logmel128_weights.pt"

$PY - <<'PY'
import json
from pathlib import Path

LABELS = {
    "01_multimodal_full": "Proposed (full, audio-only fallback)",
    "04_audio_mfcc78": "w/o Audio Mamba",
    "05_text_lexicon_only": "w/o symptom-guided LLM",
    "06_no_invariant": "w/o invariant disentanglement",
    "07_no_evidence": "w/o evidence-aware aggregation",
    "08_no_dropout_no_distill": "w/o modality dropout",
    "10_no_uncertainty": "w/o uncertainty head",
    "09_with_dropout_distill": "w/ modality dropout + distillation (ref.)",
}
base = Path("proposed/results_modma_cross/ablation")
rows = []
for d in sorted(base.iterdir()):
    if not d.is_dir() or not d.name.endswith("_daic_dev_tune"):
        continue
    mpath = d / "modma_test_metrics.json"
    if not mpath.is_file():
        continue
    met = json.loads(mpath.read_text(encoding="utf-8"))
    key = d.name.replace("_daic_dev_tune", "")
    tp, tn, fp, fn = met.get("test_tp", 0), met.get("test_tn", 0), met.get("test_fp", 0), met.get("test_fn", 0)
    sens = tp / (tp + fn) if (tp + fn) else None
    spec = tn / (tn + fp) if (tn + fp) else None
    rows.append({
        "folder": key,
        "label": LABELS.get(key, key),
        "accuracy": met.get("test_accuracy"),
        "macro_f1": met.get("test_f1_macro"),
        "auroc": met.get("test_auroc"),
        "balanced_acc": met.get("test_UA"),
        "sensitivity": sens,
        "specificity": spec,
        "inference": met.get("inference"),
        "status": "ok",
    })
rows.sort(key=lambda r: (r.get("macro_f1") or 0, r.get("accuracy") or 0), reverse=True)
rows.append({
    "folder": "04_audio_mfcc78",
    "label": "w/o Audio Mamba",
    "status": "skipped",
    "note": "MODMA clip too short for mfcc78+delta export (librosa width)",
})
out = base / "modma_ablation_summary.json"
out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"\n=== MODMA ablation summary ({sum(1 for r in rows if r.get('status')=='ok')} ok) ===")
for r in rows:
    if r.get("status") == "skipped":
        print(f"  {r['label']:42} SKIPPED — {r.get('note','')}")
        continue
    print(
        f"  {r['label']:42} acc={r['accuracy']:.3f} f1={r['macro_f1']:.3f} "
        f"auc={r['auroc']:.3f} sens={r['sensitivity']:.3f} spec={r['specificity']:.3f}"
    )
print(f"saved {out}")
PY

echo "DONE → ${OUT}/*_${THR}/modma_test_metrics.json"
