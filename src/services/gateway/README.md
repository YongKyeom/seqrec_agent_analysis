# `src/services/gateway`

inference·agent 서비스와 metadata·preset 저장소를 묶어 단일 진입점을 주는 FastAPI
게이트웨이다. 추천 점수와 후보는 inference가, 설명은 agent가 계산하고, 이 패키지는 두
결과에 영화 metadata를 결합해 화면이 바로 쓸 수 있는 payload로 정리한다.

backend는 두 방식으로 연결한다. `direct` 모드는 같은 프로세스의 inference·agent
singleton을 직접 호출하고, `http` 모드는 별도로 떠 있는 inference·agent 서비스를
HTTP로 호출한다. agent 호출이 실패해도 오류로 올리지 않고, 모델 결과만 담은 응답으로
낮춰 화면을 유지한다.

## 처리 흐름

1. `app.py`가 환경변수로 데이터셋과 backend 연결 모드를 읽고 `GatewayService` singleton을 만든다.
2. 연결 모드에 따라 `DirectInferenceClient`·`DirectAgentClient` 또는 `HttpInferenceClient`·`HttpAgentClient`를 주입한다.
3. `/compare` 요청이 오면 inference client로 추천 변화를 받고, metadata를 결합한다.
4. `user_request`가 있으면 agent client로 설명을 받아 합치고, 실패하면 unavailable 응답으로 낮춘다.
5. 결과를 순위 변화·장르 분포 변화·attention과 함께 `GatewayCompareResponse`로 반환한다.

## 주요 모듈

| 모듈 | 역할 |
| --- | --- |
| `app.py` | FastAPI 앱과 라우트. 환경변수로 데이터셋과 backend 연결 모드를 정하고, 서비스·로거를 singleton으로 캐시한다. |
| `clients.py` | inference·agent 백엔드 client. 같은 인터페이스를 HTTP 호출용(`Http*`)과 같은 프로세스 직접 호출용(`Direct*`)으로 구현한다. |
| `service.py` | `GatewayService`. 백엔드 결과에 영화 metadata를 결합하고, 순위·장르 변화, preset 보강, 아이템 설명 fallback을 처리한다. |

## 핵심 로직

- **backend 연결 모드 (`app.py`)**: `SEQREC_GATEWAY_BACKEND_MODE`가 `direct`면 inference·agent를
  같은 프로세스에서 직접 호출하는 `Direct*` client를, 그 밖이면 HTTP로 별도 서비스를 부르는
  `Http*` client를 주입한다. 두 client는 같은 `Protocol`(`compare`, `run`, `explain_item`)을
  따른다.
- **metadata 결합 (`service.py`)**: inference가 돌려준 item id마다 catalog 레코드를 찾는다.
  레코드가 없으면 `Item {id}` placeholder를 채워 화면이 끊기지 않게 한다.
- **변화 요약 (`service.py`)**: before/after 추천에서 장르 분포 변화를 세고, 순위 변화 유형
  (up/down/same/new/dropped)과 신규 진입·이탈 개수를 상단 메시지로 정리한다.
- **agent fallback**: `/compare`에서 agent가 unavailable이면 응답 status를 `degraded`로 내린다.
  preset 보강과 `/explain-item`도 agent 실패 시 metadata만으로 최소 응답을 만든다.

## 설정

환경변수로 동작을 바꾼다.

| 변수 | 기본값 | 설명 |
| --- | --- | --- |
| `SEQREC_DATASET` | `ml-100k` | 대상 데이터셋 이름. metadata·preset 경로 구성에 쓴다. |
| `SEQREC_GATEWAY_BACKEND_MODE` | `http` | `direct`면 inference·agent를 같은 프로세스에서 직접 호출, 그 밖이면 HTTP로 별도 서비스를 호출한다. |
| `SEQREC_INFERENCE_URL` | `http://127.0.0.1:8001` | HTTP 모드에서 호출할 inference 서비스 주소. |
| `SEQREC_AGENT_URL` | `http://127.0.0.1:8002` | HTTP 모드에서 호출할 agent 서비스 주소. |

## 실행

```bash
SEQREC_GATEWAY_BACKEND_MODE=direct \
uv run uvicorn src.services.gateway.app:app --host 127.0.0.1 --port 8000
```

## 엔드포인트

| 메서드 | 경로 | 역할 |
| --- | --- | --- |
| GET | `/health` | backend 연결 모드를 담아 서비스 상태를 반환한다. |
| GET | `/preset/catalog` | preset catalog 요약을 반환한다. |
| GET | `/preset/{preset_id}` | preset 단건을 읽고, agent 설명이 비어 있으면 채워 반환한다. |
| GET | `/titles/search` | 질의로 영화 제목을 찾아 반환한다. `q`는 1자 이상, `limit`은 1~20. |
| POST | `/compare` | inference 비교 결과에 metadata와 agent 설명을 묶어 반환한다. |
| POST | `/agent/run` | agent run 요청을 그대로 넘겨 응답을 반환한다. metadata는 결합하지 않는다. |
| POST | `/explain-item` | 단일 추천 아이템 설명을 반환한다. |

inference 입력 검증 실패는 422, 그 밖의 오류는 500으로 응답한다. 입력 범위 위반은
FastAPI가 422로 처리한다.

## 의존 관계

- 사용하는 내부 패키지: `src.services.common`(스키마·catalog·preset·런타임 경로),
  `src.utils.logger`. 직접 호출 모드에서는 `src.services.inference`와 `src.services.agent`를
  같은 프로세스에서 호출한다.
- 사용하는 외부 라이브러리: `fastapi`(앱·라우트), `httpx`(HTTP 모드 backend 호출).
- 이 서비스를 호출하는 쪽: Streamlit 화면(`src/ui/streamlit/app.py`).
