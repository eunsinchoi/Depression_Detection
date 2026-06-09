#!/usr/bin/env bash
# 연구계획서 project_plan.pdf §15 어블레이션 — DAIC-WOZ 10-fold 순차 실행
# 공통: PHQ≥10, Ollama symptom(lexicon 폴백), goal_noreg λ=0, AUROC 선택
set -u
cd "$(dirname "$0")/.."
PY=/home/user/miniconda3/envs/ces/bin/python3
OUT=/media/user/Eunsin_2T/depression/dataset/DAIC-WOZ/preprocessed_data
BASE=proposed/results_ablation
LOG=proposed/logs/ablation_sequential_$(date +%Y%m%d_%H%M%S).log
mkdir -p "$BASE" proposed/logs

export PYTHONPATH="${PWD}:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export SYMPTOM_LLM_SKIP_API=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

exec > >(tee -a "$LOG") 2>&1
echo "=== §15 Ablation sequential | log=$LOG ==="

aggregate_one() {
  local res="$1"
  $PY - <<PY
import json, glob, statistics as st
from pathlib import Path
res = Path("$res")
fs = sorted(res.glob("fold_*_metrics.json"))
if not fs:
    print(f"[agg] no metrics in {res}")
    raise SystemExit(0)
acc, mf1, ua, auc = [], [], [], []
for f in fs:
    m = json.loads(f.read_text())
    acc.append(m.get("test_accuracy", 0))
    mf1.append(m.get("test_f1_macro", m.get("test_f1_avg", 0)))
    ua.append(m.get("test_UA", 0))
    auc.append(m.get("test_auroc", 0))
s = {
    "n_folds": len(fs),
    "test_accuracy_mean": float(st.mean(acc)),
    "test_accuracy_std": float(st.pstdev(acc)) if len(acc) > 1 else 0.0,
    "test_f1_macro_mean": float(st.mean(mf1)),
    "test_f1_macro_std": float(st.pstdev(mf1)) if len(mf1) > 1 else 0.0,
    "test_UA_mean": float(st.mean(ua)),
    "test_auroc_mean": float(st.mean(auc)),
    "goal_pass_rate": sum(1 for f in fs if json.loads(f.read_text()).get("goal_within_pass")) / len(fs),
}
out = res / "summary_10fold.json"
out.write_text(json.dumps(s, indent=2), encoding="utf-8")
print(f"[agg] {res.name}: Acc={s['test_accuracy_mean']:.3f}±{s['test_accuracy_std']:.3f} "
      f"macro-F1={s['test_f1_macro_mean']:.3f} goal_pass={s['goal_pass_rate']:.1%}")
PY
}

run_ablation() {
  local name="$1"
  shift
  local res="${BASE}/${name}"
  mkdir -p "$res"
  echo ""
  echo "################################################################"
  echo "# ABLATION: $name | $(date -Iseconds)"
  echo "################################################################"
  for f in 0 1 2 3 4 5 6 7 8 9; do
    echo "----- fold $f -----"
    $PY proposed/train_proposed_10fold.py \
      --out_dir "$OUT" --results_dir "$res" --fold "$f" \
      --proposed_audio_encoder mamba \
      --symptom_llm_provider ollama --symptom_llm_model llama3.2:3b --no_bert_with_symptom \
      --relabel_phq8_ge10 --select_metric auroc --threshold_metric any \
      --lr 5e-4 --max_epochs 40 --patience 12 --batch_size 64 --quiet \
      "$@" || { echo "WARN: $name fold $f failed"; }
  done
  aggregate_one "$res"
}

# §15-1 modality
run_ablation "01_multimodal_full" \
  --tag logmel128 --modality multimodal \
  --proposed_symptom_text --proposed_symptom_llm \
  --lambda_adv 0 --lambda_distill 0 --lambda_uncertainty 0

run_ablation "02_audio_only" \
  --tag logmel128 --modality audio \
  --lambda_adv 0 --lambda_distill 0 --lambda_uncertainty 0

run_ablation "03_text_only" \
  --tag logmel128 --modality text \
  --proposed_symptom_text --proposed_symptom_llm \
  --lambda_adv 0 --lambda_distill 0 --lambda_uncertainty 0

# §15-2 MFCC vs Audio Mamba
run_ablation "04_audio_mfcc78" \
  --tag mfcc78 --modality multimodal \
  --proposed_symptom_text --proposed_symptom_llm \
  --lambda_adv 0 --lambda_distill 0 --lambda_uncertainty 0

# §15-3 symptom-guided LLM vs lexicon-only (no LLM API)
run_ablation "05_text_lexicon_only" \
  --tag logmel128 --modality multimodal \
  --proposed_symptom_text \
  --lambda_adv 0 --lambda_distill 0 --lambda_uncertainty 0

# §15-4 invariant
run_ablation "06_no_invariant" \
  --tag logmel128 --modality multimodal \
  --proposed_symptom_text --proposed_symptom_llm \
  --proposed_ablation no_invariant \
  --lambda_adv 0 --lambda_distill 0 --lambda_uncertainty 0

# §15-5 evidence aggregation
run_ablation "07_no_evidence" \
  --tag logmel128 --modality multimodal \
  --proposed_symptom_text --proposed_symptom_llm \
  --proposed_ablation no_evidence \
  --lambda_adv 0 --lambda_distill 0 --lambda_uncertainty 0

# §15-6 modality dropout + distillation (off)
run_ablation "08_no_dropout_no_distill" \
  --tag logmel128 --modality multimodal \
  --proposed_symptom_text --proposed_symptom_llm \
  --proposed_modality_dropout_p 0 \
  --lambda_adv 0 --lambda_distill 0 --lambda_uncertainty 0

# §15-6 modality dropout + distillation (on) — goal_base 스타일
run_ablation "09_with_dropout_distill" \
  --tag logmel128 --modality multimodal \
  --proposed_symptom_text --proposed_symptom_llm \
  --proposed_modality_dropout_p 0.2 \
  --lambda_adv 0.3 --lambda_distill 0.2 --lambda_uncertainty 0.05

# §15-8 uncertainty head
run_ablation "10_no_uncertainty" \
  --tag logmel128 --modality multimodal \
  --proposed_symptom_text --proposed_symptom_llm \
  --proposed_ablation no_uncertainty \
  --lambda_adv 0 --lambda_distill 0 --lambda_uncertainty 0

echo ""
echo "§15-7 (질문자 발화 제거 전후): 스킵 — 전처리 participant_crop A/B .pt 재생성 필요"
echo "§15-9 (cross-dataset): 학습 완료 후 eval_edaic_test.py 별도 실행"

$PY - <<'PY'
import json
from pathlib import Path
rows = []
for p in sorted(Path("proposed/results_ablation").glob("*/summary_10fold.json")):
    s = json.loads(p.read_text())
    rows.append({"name": p.parent.name, **s})
out = Path("proposed/results_ablation/ALL_SUMMARY.json")
out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
print(f"Wrote {out} ({len(rows)} ablations)")
for r in rows:
    print(f"  {r['name']:28s} Acc={r['test_accuracy_mean']:.3f} F1={r['test_f1_macro_mean']:.3f}")
PY

echo "=== ALL ABLATIONS DONE ==="
