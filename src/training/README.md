# `src/training`

MovieLens 100K SASRec 모델의 학습, 평가, 산출물 저장을 담당하는 패키지다.

## 주요 모듈

| 모듈 | 역할 |
| --- | --- |
| `config.py` | 데이터/모델 설정 YAML을 타입 검증된 dataclass로 로드하고 설정 스냅샷 dict를 만든다. |
| `datasets.py` | canonical 시퀀스에 k-core 필터와 재인덱싱을 적용해 split을 만들고, 학습용·평가용 PyTorch Dataset을 제공한다. |
| `metrics.py` | 배치 logits와 정답 인덱스로 Hit@K, NDCG@K, MRR@K를 계산한다. |
| `artifacts.py` | 체크포인트, metric JSON, 설정 스냅샷, ID 매핑, inference bundle을 저장한다. |
| `pipeline.py` | 데이터 준비부터 학습, 평가, best checkpoint 선정, 산출물 저장까지 한 흐름으로 실행한다. |
| `run_train_sasrec.py` | 학습 파이프라인 CLI 진입점이다. |
| `run_evaluate_checkpoint.py` | 저장된 checkpoint를 다시 평가해 metric과 bundle 사본을 갱신하는 CLI 진입점이다. |

## 진입점

| 명령 | 역할 |
| --- | --- |
| `uv run python -m src.training.run_train_sasrec` | SASRec 학습과 평가를 실행한다. |
| `uv run python -m src.training.run_evaluate_checkpoint` | 학습을 다시 돌리지 않고 checkpoint로 metric을 재계산한다. |

## 의존 관계

- 사용하는 내부 패키지: `src.data.ml100k_pipeline`, `src.models.sasrec`, `src.analysis`, `src.utils.logger`.
- 이 패키지를 사용하는 쪽: `src.analysis`, `src.services.common.bundle`, `src.tests`.
