# `src/services`

SASRec 추론과 Agent 해석을 화면에 노출하는 서비스 계층이다. 네 개 하위 패키지로 나눴다.

## 하위 패키지

| 패키지 | 역할 |
| --- | --- |
| [`inference`](inference/README.md) | 학습한 체크포인트를 올려 추천 점수·순위·Attention map을 계산하는 FastAPI 서비스. |
| [`gateway`](gateway/README.md) | 추론·Agent·카탈로그를 묶어 화면에 단일 진입점을 주는 FastAPI 게이트웨이. |
| [`agent`](agent/README.md) | 추천 결과를 받아 변화 요약·후보 재정렬·영화 설명을 만드는 해석 계층. |
| [`common`](common/README.md) | 서비스 공용 자료구조. 요청·응답 contract, 추론 번들, attention·score 근거 헬퍼, preset, 런타임 경로. |

## 실행 구성

Gateway가 추론을 부르는 방식은 환경변수 `SEQREC_GATEWAY_BACKEND_MODE`로 정한다.

- `direct`(기본): Gateway가 추론 모듈을 같은 프로세스에서 호출한다. 서비스 하나만 띄우면 된다.
- `http`: 추론을 별도 서비스로 띄우고 `SEQREC_INFERENCE_URL`로 호출한다.

## 흐름

화면이 원본·편집 시퀀스를 Gateway 비교 엔드포인트로 보내면, Gateway가 추론으로 수정 전후
추천을 받고 카탈로그로 메타데이터를 붙인 뒤, Agent에 변화 요약·재정렬·설명을 요청해 통합
응답을 돌려준다. 자세한 라우트와 자료구조는 각 하위 README에 있다.
