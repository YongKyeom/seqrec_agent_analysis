# `src/services/inference`

학습된 SASRec 체크포인트를 올려 추천 점수·순위·attention을 계산하는 FastAPI 추론
서비스다. 단일 시퀀스 추천(`/recommend`)과 원본·수정 시퀀스 비교(`/compare`)를 제공하고,
두 경로 모두 마지막 레이어 self-attention을 heatmap으로 함께 반환한다.

이 서비스는 추천 점수와 순위만 계산한다. metadata 결합과 설명은 하지 않는다. 그 일은
gateway·agent가 맡는다.

## 처리 흐름

1. `app.py`가 환경변수로 데이터셋과 디바이스를 읽고 `BundleRuntime`을 적재한 `InferenceService` singleton을 만든다.
2. 요청 시퀀스를 검증하고 `max_seq_len` 기준으로 잘라 padded tensor로 만든다.
3. 모델을 `inference_mode`로 돌려 점수 벡터와 레이어별 attention을 받는다.
4. pad와 이미 본 아이템을 `-inf`로 마스킹한 뒤 Top-K 추천을 뽑는다.
5. 마지막 레이어 attention을 heatmap으로 변환하고, compare면 순위 변화까지 계산해 반환한다.

## 주요 모듈

| 모듈 | 역할 |
| --- | --- |
| `app.py` | FastAPI 앱과 라우트. 환경변수로 데이터셋과 디바이스를 정하고, 서비스·로거를 singleton으로 캐시한다. |
| `service.py` | `InferenceService`. 시퀀스를 padded tensor로 만들고, seen item을 마스킹해 Top-K 추천과 attention heatmap, 순위 변화를 계산한다. |

## 핵심 로직

- **체크포인트 로딩**: `app.py`가 `load_bundle_runtime`으로 체크포인트와 설정을 읽어 eval 모드
  SASRec 모델을 만든다. `BundleRuntime`은 `lru_cache`로 한 번만 적재한다.
- **입력 준비 (`service.py`)**: 시퀀스가 비었거나 범위를 벗어난 item id가 있으면 `ValueError`를
  던진다. `max_seq_len`을 넘으면 최근 항목 위주로 뒤에서 자르고 truncation 여부를 기록한다.
- **seen item 마스킹**: pad token(index 0)과 이미 본 아이템 점수를 `-inf`로 막아 추천 후보에서
  뺀다. 남은 후보로 Top-K를 뽑되, 후보가 부족하면 가능한 개수까지만 반환한다.
- **attention heatmap**: 마지막 레이어 attention에서 head 축을 평균내 `(seq, seq)` 행렬로 만들고,
  pad를 뺀 실제 입력 길이만큼 잘라 반환한다.
- **순위 변화 (compare)**: before·after 추천을 합쳐 item별로 비교한다. after에만 있으면 `new`,
  before에만 있으면 `dropped`, delta로 `up`·`down`·`same`을 나눈다. after 순위 우선으로 정렬한다.

## 설정

환경변수로 동작을 바꾼다.

| 변수 | 기본값 | 설명 |
| --- | --- | --- |
| `SEQREC_DATASET` | `ml-100k` | 대상 데이터셋 이름. bundle 경로 구성에 쓴다. |
| `SEQREC_SERVICE_DEVICE` | `auto` | 추론 디바이스. `cpu`·`cuda`·`mps`·`auto`. |

## 실행

```bash
uv run uvicorn src.services.inference.app:app --host 127.0.0.1 --port 8001
```

## 엔드포인트

| 메서드 | 경로 | 역할 |
| --- | --- | --- |
| GET | `/health` | bundle을 로드해두고 데이터셋 이름을 담아 상태를 반환한다. |
| POST | `/recommend` | 단일 시퀀스의 Top-K 추천과 attention을 반환한다. `top_k`는 1~50. |
| POST | `/compare` | 원본·수정 시퀀스의 추천 변화와 순위 변화, attention을 반환한다. `top_k`는 1~50. |

입력 시퀀스 검증 실패는 422, 그 밖의 추론 오류는 500으로 응답한다.

## 의존 관계

- 사용하는 내부 패키지: `src.services.common`(스키마·bundle 런타임·경로 구성),
  `src.utils.logger`.
- 사용하는 외부 라이브러리: `fastapi`(앱·라우트), `torch`(모델 추론).
- 이 서비스를 호출하는 쪽: gateway 서비스(`src/services/gateway`). HTTP 모드에서는 `/compare`를
  호출하고, 직접 호출 모드에서는 같은 프로세스에서 `InferenceService`를 부른다.
