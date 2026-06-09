#!/usr/bin/env bash
# 어블레이션 10-fold는 끝났지만 .pt 미저장 → 동일 설정으로 DAIC fold8만 돌려 weights.pt 생성
# (E-DAIC 데이터/라벨 사용 안 함 — DAIC train split만 학습)
set -u
cd "$(dirname "$0")/.."
PY=/home/user/miniconda3/envs/ces/bin/python3
OUT=/media/user/Eunsin_2T/depression/dataset/DAIC-WOZ/preprocessed_data
BASE=proposed/results_ablation
FOLD=8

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

export_fold8() {
  local name="$1" tag="$2"
  shift 2
  local weights="${BASE}/${name}/fold_${FOLD}_${tag}_weights.pt"
  if [[ -f "$weights" ]]; then
    echo "[skip] $weights exists"
    return 0
  fi
  echo "===== export fold8 weights: $name ====="
  $PY proposed/train_proposed_10fold.py \
    --results_dir "${BASE}/${name}" \
    --tag "$tag" "${COMMON[@]}" "$@"
}

export_fold8 "01_multimodal_full" logmel128 \
  --modality multimodal --proposed_symptom_text --proposed_symptom_llm \
  --lambda_adv 0 --lambda_distill 0 --lambda_uncertainty 0
export_fold8 "02_audio_only" logmel128 --modality audio \
  --lambda_adv 0 --lambda_distill 0 --lambda_uncertainty 0
export_fold8 "03_text_only" logmel128 --modality text \
  --proposed_symptom_text --proposed_symptom_llm \
  --lambda_adv 0 --lambda_distill 0 --lambda_uncertainty 0
export_fold8 "04_audio_mfcc78" mfcc78 --modality multimodal \
  --proposed_symptom_text --proposed_symptom_llm \
  --lambda_adv 0 --lambda_distill 0 --lambda_uncertainty 0
export_fold8 "05_text_lexicon_only" logmel128 --modality multimodal \
  --proposed_symptom_text --lambda_adv 0 --lambda_distill 0 --lambda_uncertainty 0
export_fold8 "06_no_invariant" logmel128 --modality multimodal \
  --proposed_symptom_text --proposed_symptom_llm --proposed_ablation no_invariant \
  --lambda_adv 0 --lambda_distill 0 --lambda_uncertainty 0
export_fold8 "07_no_evidence" logmel128 --modality multimodal \
  --proposed_symptom_text --proposed_symptom_llm --proposed_ablation no_evidence \
  --lambda_adv 0 --lambda_distill 0 --lambda_uncertainty 0
export_fold8 "08_no_dropout_no_distill" logmel128 --modality multimodal \
  --proposed_symptom_text --proposed_symptom_llm --proposed_modality_dropout_p 0 \
  --lambda_adv 0 --lambda_distill 0 --lambda_uncertainty 0
export_fold8 "09_with_dropout_distill" logmel128 --modality multimodal \
  --proposed_symptom_text --proposed_symptom_llm --proposed_modality_dropout_p 0.2 \
  --lambda_adv 0.3 --lambda_distill 0.2 --lambda_uncertainty 0.05
export_fold8 "10_no_uncertainty" logmel128 --modality multimodal \
  --proposed_symptom_text --proposed_symptom_llm --proposed_ablation no_uncertainty \
  --lambda_adv 0 --lambda_distill 0 --lambda_uncertainty 0
export_fold8 "11_no_participant_crop" logmel128_nocrop --modality multimodal \
  --proposed_symptom_text --proposed_symptom_llm --proposed_modality_dropout_p 0 \
  --lambda_adv 0 --lambda_distill 0 --lambda_uncertainty 0

echo "DONE export fold8 weights → ${BASE}/*/fold_8_*_weights.pt"
echo "Next: bash proposed/run_ablation_edaic_eval_only.sh"
