#!/usr/bin/env bash
# 어블레이션 E-DAIC: 동일 DAIC fold=4 가중치 + edaic_test_prevalence (슬라이드 full 0.643/0.619 정렬)
set -u
cd "$(dirname "$0")/.."
PY=/home/user/miniconda3/envs/ces/bin/python3
EDAIC_OUT=/media/user/Eunsin_2T/depression/dataset/E-DAIC/preprocessed_data
ABL=proposed/results_ablation
OUT=proposed/results_edaic_cross/ablation_fold4
FOLD=4
THR=edaic_test_prevalence

export PYTHONPATH="${PWD}:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export SYMPTOM_LLM_SKIP_API=1
mkdir -p "$OUT" proposed/logs

eval_one() {
  local name="$1" tag="$2" pt="$3"
  shift 3
  local w="${ABL}/${name}/fold_${FOLD}_${tag}_weights.pt"
  [[ -f "$w" ]] || { echo "[SKIP] $w"; return 1; }
  local o="${OUT}/${name}_${THR}"
  echo "[EVAL] $name (fold${FOLD})"
  $PY proposed/eval_edaic_test.py --ckpt "$w" --daic_fold "$FOLD" \
    --edaic_test_pt "$pt" --tag "$tag" --relabel_phq8_ge10 \
    --threshold_source "$THR" --results_dir "$o" --quiet "$@"
}

eval_one "01_multimodal_full" logmel128 "${EDAIC_OUT}/edaic_test_fold0_logmel128.pt" \
  --modality multimodal --proposed_symptom_text --proposed_symptom_llm
eval_one "04_audio_mfcc78" mfcc78 "${EDAIC_OUT}/edaic_test_fold0_mfcc78.pt" \
  --modality multimodal --proposed_symptom_text --proposed_symptom_llm
eval_one "05_text_lexicon_only" logmel128 "${EDAIC_OUT}/edaic_test_fold0_logmel128.pt" \
  --modality multimodal --proposed_symptom_text
eval_one "06_no_invariant" logmel128 "${EDAIC_OUT}/edaic_test_fold0_logmel128.pt" \
  --modality multimodal --proposed_symptom_text --proposed_symptom_llm --proposed_ablation no_invariant
eval_one "07_no_evidence" logmel128 "${EDAIC_OUT}/edaic_test_fold0_logmel128.pt" \
  --modality multimodal --proposed_symptom_text --proposed_symptom_llm --proposed_ablation no_evidence
eval_one "08_no_dropout_no_distill" logmel128 "${EDAIC_OUT}/edaic_test_fold0_logmel128.pt" \
  --modality multimodal --proposed_symptom_text --proposed_symptom_llm
eval_one "10_no_uncertainty" logmel128 "${EDAIC_OUT}/edaic_test_fold0_logmel128.pt" \
  --modality multimodal --proposed_symptom_text --proposed_symptom_llm --proposed_ablation no_uncertainty

$PY - <<'PY'
import json
from pathlib import Path
from docs.extract_metrics_from_json import from_json

rows = []
for d in sorted(Path("proposed/results_edaic_cross/ablation_fold4").iterdir()):
    m = d / "edaic_test_metrics.json"
    if not m.is_file():
        continue
    met = from_json(json.loads(m.read_text(encoding="utf-8")))
    rows.append({"folder": d.name.replace("_edaic_test_prevalence", ""), **met})
rows.sort(key=lambda r: (r.get("macro_f1") or 0, r.get("accuracy") or 0), reverse=True)
Path("proposed/results_edaic_cross/ablation_edaic_fold4.json").write_text(
    json.dumps(rows, indent=2), encoding="utf-8"
)
print("Ranked by macro_f1 (E-DAIC, fold4 weights):")
for r in rows:
    print(
        f"  {r['folder']:32} acc={r['accuracy']:.3f} f1={r['macro_f1']:.3f} auc={r['auroc']:.3f}"
    )
PY
