# config — 학습 설정 (YAML)

SASRec 학습·평가에 쓰는 하이퍼파라미터를 YAML로 관리하는 디렉터리다. 설정은 **데이터 공통
프로토콜**과 **모델 설정**으로 나뉘며, 학습 진입점이 둘을 각각 로드해 함께 사용한다.

상위 문서: 저장소 루트 [`README.md`](../README.md)

## 1. 설계: 두 파일로 분리

| 파일 | 역할 | 들어가는 내용 |
| --- | --- | --- |
| `dataset/<dataset>/data_settings.yaml` | 데이터 공통 프로토콜 | split · sequence · negative_sampling · metrics · evaluation · loader · early_stopping |
| `dataset/<dataset>/sasrec_settings.yaml` | 모델·학습 설정 | model · optimization · scheduler |

같은 데이터셋이면 split·평가 프로토콜이 동일하도록, 비교에 영향을 주는 항목은
`data_settings.yaml`에 둔다. 모델 구조와 학습 하이퍼파라미터만 `sasrec_settings.yaml`에 둔다.

## 2. 로드 방식

학습 진입점(`src.training.run_train_sasrec` → `src.training.pipeline`)이 두 파일을 각각 타입
검증된 dataclass로 로드한다.

- `src/training/config.py:load_data_settings` → `DataSettings`
- `src/training/config.py:load_sasrec_settings` → `SASRecSettings`

두 설정을 병합하지 않고 각각 들고 다닌다. 학습이 끝나면 `dump_settings_snapshot`이 둘을 묶어
학습 산출물에 설정 스냅샷으로 저장한다.

## 3. `data_settings.yaml` — 데이터 공통 프로토콜

| 키 | 의미 | 현재 값 |
| --- | --- | --- |
| `dataset`, `path` | 데이터셋 이름, 학습용 로그 경로 | `ml-100k`, `data/ml-100k.txt` |
| `split.strategy`, `split.ratio` | 분할 방식과 시간순 비율(train/valid/test) | `ratio`, `[8, 1, 1]` |
| `split.min_interactions`, `split.min_item_interactions` | k-core 필터 경계(사용자·아이템 최소 상호작용 수) | `5`, `5` |
| `sequence.max_len`, `sequence.pad_id` | 시퀀스 최대 길이, 패딩 토큰 ID(아이템 ID는 1부터, pad=0) | `50`, `0` |
| `negative_sampling.train_per_positive` | positive당 negative 수. `0`이면 full cross-entropy | `0` |
| `negative_sampling.eval_candidates_valid` / `eval_candidates_test` | 평가 후보 수. `0`이면 전체 아이템 ranking | `0`, `0` |
| `metrics.topk` | 평가할 K 목록(Hit·NDCG·MRR을 각 K에서 계산) | `[10, 20]` |
| `evaluation.mask_seen_items` | 전체 ranking 시 이미 본 아이템 점수를 마스킹할지 여부 | `true` |
| `loader.train_batch_size` / `eval_batch_size` / `num_workers` | 배치 크기, DataLoader 워커 수 | `512`, `512`, `6` |
| `early_stopping.patience` / `min_delta` | 조기 종료 대기 epoch, 개선 최소폭 | `10`, `0.0` |

소비 위치: `src/training/datasets.py`(split·시퀀스·loader), `src/training/metrics.py`(topk),
`src/training/pipeline.py`(평가·early_stopping).

## 4. `sasrec_settings.yaml` — 모델·학습 설정

| 키 | 의미 | 현재 값 |
| --- | --- | --- |
| `model.name` / `loader_type` / `loss_type` | 모델 식별자, 로더 종류, 학습 손실 | `sasrec`, `sequence`, `full_ce` |
| `model.full_negative_sampling` | full negative sampling 사용 여부 | `true` |
| `model.hidden_units` | 임베딩·은닉 차원 | `128` |
| `model.num_heads` / `num_layers` | 어텐션 헤드 수, Transformer 블록 수 | `1`, `2` |
| `model.dropout` / `l2_emb` | dropout 비율, 임베딩 L2 정규화 | `0.1`, `0.0` |
| `model.scale_embedding` / `norm_first` | 임베딩 스케일링, pre-LayerNorm 사용 | `true`, `true` |
| `optimization.optimizer` / `lr` / `betas` / `eps` | 옵티마이저, 학습률, Adam β, eps | `adam`, `0.001`, `[0.9, 0.98]`, `1e-8` |
| `optimization.weight_decay` / `max_grad_norm` / `num_epochs` | 가중치 감쇠, gradient clipping, 총 epoch | `0.0`, `5.0`, `100` |
| `scheduler.name` | 학습률 스케줄러. `none`이면 미사용 | `none` |

소비 위치: `src/models/sasrec/model.py`(`model.*`), `src/training/pipeline.py`(optimization·scheduler).

## 5. SASRec 설정 출처

모델 구조와 하이퍼파라미터는 Klenitskiy & Vasilev(2023, arXiv 2309.07602)의 SASRec baseline
설정을 따랐다. 임베딩 차원(`hidden_units`)만 64에서 128로 키웠다. 이 프로젝트의 목적은 SASRec
개선이 아니라 baseline의 반응 해석이라, 공개 baseline 설정을 그대로 가져왔다.

데이터셋 폴더 구조는 [`dataset/README.md`](dataset/README.md)를 참고한다.
