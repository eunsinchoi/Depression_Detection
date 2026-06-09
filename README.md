# Depression Detection — Proposed Multimodal Pipeline

PHQ-8 기반 우울증 분류를 위한 **proposed model** 소스 코드입니다.

- 전처리: `preprocess/`
- 모델: `models/proposed_depression.py`
- Audio / Symptom / Fusion: `proposed/`
- 학습·평가: `proposed/train_proposed_10fold.py`, `eval_edaic_test.py`, `eval_modma_test.py`

파일별 역할은 [MANIFEST.md](MANIFEST.md)를 참고하세요.

## 실행

저장소 루트에서:

```bash
export PYTHONPATH=.
python proposed/train_proposed_10fold.py --help
```

데이터(`.pt`)와 체크포인트는 별도 준비가 필요합니다.
