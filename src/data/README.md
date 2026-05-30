# `src/data`

원본 추천 데이터를 내려받아 학습용 시퀀스로 정규화하는 패키지다. 입력은 MovieLens 계열
(`ml-100k`, `ml-1m`, `ml-20m`)과 Amazon 리뷰 계열(`baby`, `beauty`, `sports`, `toys`)이고,
출력은 사용자별로 시간순 정렬한 아이템 시퀀스다. 두 진입점은 역할이 다르다.

`download_data.py`는 여러 데이터셋을 공통 형식으로 받는 CLI다. 각 데이터셋을
`data/<name>.txt`로 변환한다. `ml100k_pipeline.py`는 이 프로젝트의 기준 데이터셋인
MovieLens 100K만 다룬다. 원본 zip을 내려받아 추출하고, 사용자·아이템 인덱스를 다시 부여한
canonical 시퀀스 파일과 양방향 ID 매핑을 만든다. 학습과 분석 코드는 이 canonical 시퀀스를
공유한다.

## 처리 흐름

1. 원본 zip(또는 Amazon 리뷰 `json.gz`)을 내려받는다. 이미 있으면 건너뛴다.
2. MovieLens는 zip에서 대상 멤버(`u.data`, `u.item`)를 추출한다.
3. 상호작용을 파싱해 사용자·아이템 인덱스를 첫 등장 순서로 부여한다.
4. 사용자별 이벤트를 `(timestamp, source_order)` 기준으로 정렬한다. 같은 timestamp는
   원본 등장 순서로 안정 정렬한다.
5. 정렬한 시퀀스를 `user item timestamp` 형식의 텍스트 파일로 저장한다.

`ml100k_pipeline.py`는 4~5단계에서 raw canonical 시퀀스를 그대로 보존한다. 학습용 k-core
필터는 적용하지 않고 split 단계로 미룬다.

## 주요 모듈

| 모듈 | 핵심 동작 |
| --- | --- |
| `download_data.py` | MovieLens·Amazon 데이터셋을 내려받아 사용자별 시퀀스 파일(`data/<name>.txt`)로 변환하는 CLI. `--dataset`으로 대상을 고른다. `--min-rating`으로 평점 필터를 둘 수 있다. |
| `ml100k_pipeline.py` | MovieLens 100K zip을 내려받아 추출하고, 사용자·아이템 인덱스를 다시 부여한 canonical 시퀀스와 양방향 ID 매핑을 만든다. `prepare_ml100k_dataset`가 진입점이다. |

## 핵심 로직

- **인덱스 재부여**: 사용자·아이템 ID는 파일에서 처음 등장한 순서로 1부터 정수 인덱스를
  받는다. `0`은 padding용으로 비워 둔다.
- **시간순 정렬**: 사용자별 이벤트를 timestamp로 정렬하되, 같은 timestamp는 원본 등장 순서
  (`source_order`)로 안정 정렬한다. 두 진입점이 같은 규칙을 쓴다.
- **canonical 보존(`ml100k_pipeline.py`)**: 원본 상호작용 전체를 시간순으로 정규화하고,
  `requested_min_user_interactions`·`requested_min_item_interactions`는 통계 metadata로만
  기록한다. k-core 필터는 학습 split 단계가 적용한다.
- **Amazon 변형(`download_data.py`)**: `baby`·`beauty`·`sports`·`toys`는
  `--amazon-variant`에 따라 받는 파일이 달라진다. `five_core`는 5-core subset
  (`*_5.json.gz`), `full`은 전체 리뷰, `ratings_only`는 `full`과 같다.

## 다운로드와 설정

기본 데이터셋을 받으려면 다음을 실행한다.

```bash
uv run python -m src.data.download_data --dataset ml-100k
```

`download_data.py` CLI 인자:

| 인자 | 기본값 | 역할 |
| --- | --- | --- |
| `--dataset` | (필수) | `ml-100k`, `ml-1m`, `ml-20m`, `baby`, `beauty`, `sports`, `toys` 중 하나 이상. |
| `--amazon-variant` | `five_core` | Amazon 다운로드 버전. `five_core`, `full`, `ratings_only`. |
| `--output-dir` | `data` | 결과 텍스트 파일 저장 경로. |
| `--raw-dir` | `data/raw` | 원본 다운로드 경로. |
| `--min-rating` | 미사용 | 최소 평점 필터. 예: `4.0`이면 rating ≥ 4.0만 남긴다. `none`이면 끈다. |
| `--omit-timestamp` | off | timestamp 없이 `user item`만 저장한다. |
| `--overwrite` | off | 기존 파일을 덮어쓴다. |
| `--insecure` | off | SSL 인증서 검증을 끈다(로컬 인증서 문제 대응). |

MovieLens 100K 학습 split 정책은 `config/dataset/ml-100k/data_settings.yaml`에서 로드된다.
사용자·아이템 최소 상호작용 5(5-core), train/valid/test 비율 8:1:1, `max_len` 50,
`pad_id` 0을 쓴다. 이 정책은 split 단계에서 적용하며, 이 패키지가 만드는 canonical 시퀀스는
필터 전 상태를 그대로 담는다.

## 의존 관계

- 사용하는 내부 패키지: `src.utils`(로거).
- 외부 라이브러리: 표준 라이브러리만 쓴다(`urllib`, `zipfile`, `gzip`, `csv`, `json`).
- 이 패키지를 사용하는 쪽: `src.analysis.trainable_sequences`, `src.training.datasets`,
  `src.training.pipeline`, `src.training.artifacts`, `src.training.run_evaluate_checkpoint`.
