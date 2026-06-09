#!/usr/bin/env bash
# Full proposed (01_multimodal_full) → MODMA test, Protocol C: audio-only inference
# - 전사·symptom LLM 미사용 (symptom_vec=None)
# - DAIC fold8 multimodal ckpt, symptom encoder 구조 유지 (distill student 경로)
set -u
cd "$(dirname "$0")/.."
PY=/home/user/miniconda3/envs/ces/bin/python3
MODMA_ROOT=/home/user/data/MODMA/MODMA/data
MODMA_OUT=/media/user/Eunsin_2T/depression/dataset/MODMA/preprocessed_data
DAIC_OUT=/media/user/Eunsin_2T/depression/dataset/DAIC-WOZ/preprocessed_data
# 슬라이드 DAIC Acc 0.793 / F1 0.718 과 동일 hold-out → fold 4 (기본)
FOLD="${FOLD:-4}"
CKPT=proposed/results_ablation/01_multimodal_full/fold_${FOLD}_logmel128_weights.pt
RES=proposed/results_modma_cross/full_multimodal_audio_only_fold${FOLD}
TAG=logmel128
MODMA_PT_TAG="${TAG}"
# fold와 동일 scaler로 MODMA export (E-DAIC cross와 정합)
MODMA_PT="${MODMA_OUT}/modma_test_fold0_${MODMA_PT_TAG}_fold${FOLD}scaler.pt"

export PYTHONPATH="${PWD}:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"

mkdir -p "$RES" "$MODMA_OUT"

if [[ ! -f "$MODMA_PT" ]]; then
  $PY preprocess/modma_export_logmel128.py \
    --modma_root "$MODMA_ROOT" --split test \
    --out_dir "$MODMA_OUT" --tag "${MODMA_PT_TAG}_fold${FOLD}scaler" \
    --daic_scaler_pt "${DAIC_OUT}/train_fold${FOLD}_${TAG}.pt"
fi

if [[ ! -f "$CKPT" ]]; then
  echo "ERROR: missing $CKPT"
  exit 1
fi

for thr in daic_dev_tune daic_dev_prevalence; do
  echo "[EVAL] Full proposed → MODMA | audio-only | thr=$thr"
  $PY proposed/eval_modma_test.py \
    --ckpt "$CKPT" --daic_fold "$FOLD" \
    --modma_test_pt "$MODMA_PT" \
    --tag "$TAG" --relabel_phq8_ge10 \
    --modality audio --threshold_source "$thr" \
    --results_dir "${RES}/${thr}"
done

echo "DONE → ${RES}/*/modma_test_metrics.json"
