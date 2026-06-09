#!/usr/bin/env bash
# Protocol C: DAIC fold8 audio-only ckpt → MODMA test (OOD)
set -u
cd "$(dirname "$0")/.."
PY=/home/user/miniconda3/envs/ces/bin/python3
MODMA_ROOT=/home/user/data/MODMA/MODMA/data
MODMA_OUT=/media/user/Eunsin_2T/depression/dataset/MODMA/preprocessed_data
DAIC_OUT=/media/user/Eunsin_2T/depression/dataset/DAIC-WOZ/preprocessed_data
RES=proposed/results_modma_cross
FOLD=8
TAG=logmel128
LOG=proposed/logs/modma_protocol_c_$(date +%Y%m%d_%H%M%S).log

export PYTHONPATH="${PWD}:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export SYMPTOM_LLM_SKIP_API=1

mkdir -p "$MODMA_OUT" "$RES" proposed/logs
exec > >(tee -a "$LOG") 2>&1
echo "=== MODMA Protocol C | log=$LOG ==="

echo "[1/3] export MODMA test logmel128 (DAIC fold${FOLD} scaler)"
$PY preprocess/modma_export_logmel128.py \
  --modma_root "$MODMA_ROOT" --split test \
  --out_dir "$MODMA_OUT" --tag "$TAG" \
  --daic_scaler_pt "${DAIC_OUT}/train_fold${FOLD}_${TAG}.pt"

WEIGHTS="proposed/results_ablation/02_audio_only/fold_${FOLD}_${TAG}_weights.pt"
if [[ ! -f "$WEIGHTS" ]]; then
  echo "[2/3] train DAIC fold${FOLD} audio-only (weights for MODMA)"
  $PY proposed/train_proposed_10fold.py \
    --out_dir "$DAIC_OUT" --results_dir proposed/results_ablation/02_audio_only \
    --fold "$FOLD" --tag "$TAG" --modality audio \
    --relabel_phq8_ge10 --select_metric auroc --threshold_metric any \
    --lambda_adv 0 --lambda_distill 0 --lambda_uncertainty 0 \
    --lr 5e-4 --max_epochs 40 --patience 12 --batch_size 64 --quiet
fi

if [[ ! -f "$WEIGHTS" ]]; then
  echo "ERROR: missing weights $WEIGHTS"
  exit 1
fi

echo "[3/3] eval MODMA test (audio-only)"
for thr in daic_dev_tune daic_dev_prevalence; do
  $PY proposed/eval_modma_test.py \
    --ckpt "$WEIGHTS" --daic_fold "$FOLD" \
    --modma_test_pt "${MODMA_OUT}/modma_test_fold0_${TAG}.pt" \
    --tag "$TAG" --relabel_phq8_ge10 \
    --modality audio --threshold_source "$thr" \
    --results_dir "${RES}/${thr}"
done

echo "DONE → ${RES}/*/modma_test_metrics.json"
