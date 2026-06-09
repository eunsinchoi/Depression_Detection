#!/usr/bin/env bash
# goal_noreg × multi-seed → patient 확률 평균 앙상블 (0.8 추격)
set -u
cd "$(dirname "$0")/.."
PY=/home/user/miniconda3/envs/ces/bin/python3
OUT=/media/user/Eunsin_2T/depression/dataset/DAIC-WOZ/preprocessed_data
RES=proposed/results_goal_noreg_ens
LOG=proposed/logs/goal_noreg_ens_$(date +%Y%m%d_%H%M%S).log
SEEDS="${SEEDS:-1337 777 2025 42 3407}"
mkdir -p "$RES" proposed/logs
export CUDA_VISIBLE_DEVICES=1
export SYMPTOM_LLM_SKIP_API=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

exec > >(tee -a "$LOG") 2>&1
echo "=== goal_noreg_ens | seeds=$SEEDS | log=$LOG ==="

for s in $SEEDS; do
  for f in 0 1 2 3 4 5 6 7 8 9; do
    echo "===== SEED $s FOLD $f ====="
    $PY proposed/train_proposed_10fold.py \
      --out_dir "$OUT" --tag logmel128 --results_dir "$RES" --fold "$f" --seed "$s" \
      --proposed_audio_encoder mamba --proposed_symptom_text --proposed_symptom_llm \
      --symptom_llm_provider ollama --symptom_llm_model llama3.2:3b --no_bert_with_symptom \
      --relabel_phq8_ge10 --select_metric auroc --threshold_metric any \
      --lr 5e-4 --proposed_modality_dropout_p 0.2 \
      --lambda_adv 0 --lambda_distill 0 --lambda_uncertainty 0 \
      --max_epochs 40 --patience 12 --batch_size 64 --quiet
  done
done
echo "ALL TRAIN DONE"
PYTHONPATH="${ROOT}:${PYTHONPATH:-}" $PY proposed/ensemble_eval.py --results_dir "$RES" --threshold_metric any
echo "ENSEMBLE DONE"
