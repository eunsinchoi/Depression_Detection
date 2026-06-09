#!/usr/bin/env bash
# 슬라이드 DAIC(예: fold4 Acc 0.793)와 동일 hold-out → E-DAIC cross도 fold 4 가중치 사용
set -u
cd "$(dirname "$0")/.."
PY=/home/user/miniconda3/envs/ces/bin/python3
OUT=/media/user/Eunsin_2T/depression/dataset/DAIC-WOZ/preprocessed_data
BASE=proposed/results_ablation
FOLD=4

export PYTHONPATH="${PWD}:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export SYMPTOM_LLM_SKIP_API=1

COMMON=(
  --out_dir "$OUT" --fold "$FOLD"
  --proposed_audio_encoder mamba
  --symptom_llm_provider ollama --symptom_llm_model llama3.2:3b --no_bert_with_symptom
  --relabel_phq8_ge10 --select_metric auroc --threshold_metric any
  --lr 5e-4 --max_epochs 40 --patience 12 --batch_size 64 --quiet
)

export_fold() {
  local name="$1" tag="$2"
  shift 2
  local weights="${BASE}/${name}/fold_${FOLD}_${tag}_weights.pt"
  if [[ -f "$weights" ]]; then
    echo "[skip] $weights"
    return 0
  fi
  echo "===== fold${FOLD} weights: $name ====="
  $PY proposed/train_proposed_10fold.py \
    --results_dir "${BASE}/${name}" \
    --tag "$tag" "${COMMON[@]}" "$@"
}

export_fold "01_multimodal_full" logmel128 \
  --modality multimodal --proposed_symptom_text --proposed_symptom_llm \
  --lambda_adv 0 --lambda_distill 0 --lambda_uncertainty 0
export_fold "04_audio_mfcc78" mfcc78 --modality multimodal \
  --proposed_symptom_text --proposed_symptom_llm \
  --lambda_adv 0 --lambda_distill 0 --lambda_uncertainty 0
export_fold "05_text_lexicon_only" logmel128 --modality multimodal \
  --proposed_symptom_text --lambda_adv 0 --lambda_distill 0 --lambda_uncertainty 0
export_fold "06_no_invariant" logmel128 --modality multimodal \
  --proposed_symptom_text --proposed_symptom_llm --proposed_ablation no_invariant \
  --lambda_adv 0 --lambda_distill 0 --lambda_uncertainty 0
export_fold "07_no_evidence" logmel128 --modality multimodal \
  --proposed_symptom_text --proposed_symptom_llm --proposed_ablation no_evidence \
  --lambda_adv 0 --lambda_distill 0 --lambda_uncertainty 0
export_fold "08_no_dropout_no_distill" logmel128 --modality multimodal \
  --proposed_symptom_text --proposed_symptom_llm --proposed_modality_dropout_p 0 \
  --lambda_adv 0 --lambda_distill 0 --lambda_uncertainty 0
export_fold "10_no_uncertainty" logmel128 --modality multimodal \
  --proposed_symptom_text --proposed_symptom_llm --proposed_ablation no_uncertainty \
  --lambda_adv 0 --lambda_distill 0 --lambda_uncertainty 0

echo "DONE fold${FOLD} weights"
