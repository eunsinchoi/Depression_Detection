# Proposed Model Pipeline — Code Export

**생성**: 2026-06-09  
**원본 루트**: `depression/new_pipeline/`  
**압축본**: `../proposed_pipeline_code.tar.gz`

실행 시 `new_pipeline` 루트에서 `PYTHONPATH=.` 로 import 하세요.

---

## 1. 전처리 (`preprocess/`)

| 파일 | 역할 |
|------|------|
| `audio_preprocess.py` | DAIC 공통 오디오: 16k→crop→VAD→2s segment→logmel128/mfcc78→z-score→`.pt` |
| `text_preprocess.py` | Participant 전사 정제·문장 분절 → `participant_clean_text` |
| `edaic_export_logmel128.py` | E-DAIC test → DAIC train fold scaler 적용 `.pt` |
| `modma_export_logmel128.py` | MODMA test → 동일 scaler (Protocol C) |
| `edaic_transcript.py` | E-DAIC 전사 유틸 |

---

## 2. 모델 본체 (`models/`)

| 파일 | 역할 |
|------|------|
| `proposed_depression.py` | **ProposedDepressionNet**: Audio+Text→Invariant→Evidence fusion→cls/uncertainty/phq |

---

## 3. Audio branch (`proposed/audio_branch.py`)

| 파일 | 역할 |
|------|------|
| `audio_branch.py` | Audio Mamba backbone + frame gate pool → `h_a`, segment evidence |

---

## 4. Text / Symptom branch

| 파일 | 역할 |
|------|------|
| `symptom_axes.py` | PHQ-8 대응 8축 정의 + lexicon 폴백 |
| `symptom_llm.py` | SymptomLLM (Ollama/Gemini/Groq) → 8축 JSON, 캐시 |
| `symptom_llm_gemini.py` | Gemini 전용 헬퍼 |
| `symptom_text.py` | SymptomEvidenceEncoder, lexicon 벡터 빌드 |
| `text_embeddings.py` | 전사 로더 + (선택) BERT pid embedding |
| `prefill_gemini_symptom_cache.py` | Gemini symptom 캐시 사전 생성 |

---

## 5. Merge / Robustness (`proposed/`)

| 파일 | 역할 |
|------|------|
| `invariant.py` | InvariantDisentangleModule + GRL adversarial (gender/dataset/lang) |
| `patient_aggregate.py` | Evidence-weighted patient pooling |
| *(in `proposed_depression.py`)* | Evidence gate `g`, Fuse MLP, modality dropout, distill 경로 |

---

## 6. 학습·평가

| 파일 | 역할 |
|------|------|
| `train_proposed_10fold.py` | DAIC 10-fold 학습 (loss: cls, unc, adv, distill, phq) |
| `eval_edaic_test.py` | Protocol B: DAIC ckpt → E-DAIC test |
| `eval_modma_test.py` | Protocol C: DAIC ckpt → MODMA audio-only |
| `ensemble_eval.py` | fold ensemble 평가 |
| `io_data.py` | `.pt` 로드, DataLoader |
| `phq_labels.py` | PHQ≥10 relabel, PHQ8 score |
| `metrics_full.py` | AUROC, ECE, selective acc 등 |
| `baselines/eval_metrics.py` | Acc, macro-F1, UA(balanced acc), confusion |

---

## 7. 프로토콜 래퍼 (`protocols/`)

| 파일 | 역할 |
|------|------|
| `run_protocol.py` | Protocol A/B/C 통합 실행 CLI |

---

## 8. 실행 스크립트 (`scripts/`, 참고용)

| 파일 | 역할 |
|------|------|
| `run_goal_noreg_ens.sh` | Full model 학습 (goal_noreg) |
| `run_ablation_sequential.sh` | §15 어블레이션 10-fold |
| `export_ablation_weights_fold4.sh` | fold4 ckpt export |
| `run_ablation_edaic_fold4.sh` | 어블레이션 E-DAIC eval |
| `run_modma_full_audio_only.sh` | Full → MODMA audio-only |
| `run_modma_ablation_eval.sh` | 어블레이션 MODMA eval |
| `run_modma_protocol_c.sh` | MODMA Protocol C |
| `export_ablation_weights_fold8.sh` | fold8 ckpt export |

---

## 파이프라인 의존 관계 (요약)

```
audio_preprocess / text_preprocess
    → io_data (load .pt)
    → symptom_llm + symptom_text  →  s_p, h_t
    → audio_branch                →  h_a
    → proposed_depression         →  invariant, fuse, cls, unc
    → patient_aggregate           →  patient score
    → metrics_full + eval_metrics
```

---

## 제외 (베이스라인·문서 빌더)

- `models/onedcnn_keras.py`, `yin_parallel_cnn.py`, `tcc.py` — 비-proposed
- `baselines/train_*.py` — ECAPA/BERT baseline 학습
- `docs/build_*.py` — 슬라이드 CSV 생성용
