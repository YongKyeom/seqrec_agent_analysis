# `src/tests`

SASRec 학습·추론·서비스·화면 경로를 검증하는 pytest 테스트 패키지다. 모델 forward부터
산출물 계약, Agent 가드레일, Gateway fallback, Streamlit 화면 상태까지 단위·통합 수준으로
확인한다. 외부 의존(LLM, TMDb, Gateway 통신)은 fake 구현으로 대체해 로컬에서 결정적으로
돌린다.

## 테스트 모듈

| 모듈 | 검증 대상 |
| --- | --- |
| `test_sasrec_model.py` | SASRec forward·predict가 hidden state·attention map·점수를 지정 shape로 반환하고, 우측 패딩 시퀀스에서 마지막 비패딩 토큰 hidden state를 예측 입력으로 고르는지 확인한다. |
| `test_training_sequence_alignment.py` | full-CE 학습 샘플의 우측 패딩 shift, 평가 seen-item 비마스킹 기본값과 활성화 동작, 추론 입력 패딩·attention slice가 학습 규약과 같은지 확인한다. |
| `test_training_artifacts.py` | 체크포인트·valid/test metrics·config snapshot·id_maps·sequence summary·inference bundle·preset manifest가 런타임·preset 입력 계약대로 지정 경로에 생성되는지 확인한다. |
| `test_bundle_runtime.py` | inference bundle 런타임이 명시한 체크포인트 경로를 우선 쓰고, bundle 설정이 없으면 형제 체크포인트로 fallback해 메타데이터·디바이스를 채우는지 확인한다. |
| `test_metadata_pipeline.py` | TMDb 키가 없을 때 MovieLens fallback만으로 catalog·title 검색 index·coverage가 끝까지 생성되고 source flag가 fallback으로 표시되는지 확인한다. |
| `test_attention_evidence.py` | compare 결과로 attention 시각화 PNG와 focus 이동 요약이 만들어지고, score 변화 요약이 절대 변화량 기준으로 정렬되는지 확인한다. |
| `test_agent_middleware.py` | Agent middleware의 PII 마스킹 규칙 구성, 프롬프트 우회 문장 차단, trace 미리보기의 이메일·전화·카드번호 마스킹을 확인한다. |
| `test_agent_service_integration.py` | AgentService의 clarify 노출, 프롬프트 우회 사전 차단, intent·task 예외 시 rule 기반 backup fallback, LangSmith key 활성화를 fake workflow로 확인한다. |
| `test_runtime_integration.py` | GatewayService가 Agent 장애 시 degraded로 우회하고, metadata 누락 시 placeholder title로 응답을 잇고, preset placeholder와 explain-item fallback을 처리하는지 확인한다. |
| `test_ui_gateway_client.py` | Gateway 연결 실패 시 UI client가 연결 예외를 안내 가능한 `GatewayClientError`로 바꾸는지 확인한다. |
| `test_streamlit_app_states.py` | Streamlit 화면의 title-search 패널, custom compare 결과의 follow-up·explanation 연결, preset placeholder 렌더링, Gateway 오류·blocked Agent 결과 표시를 `AppTest`로 확인한다. |

## 실행

```
uv run pytest
```

## fixture와 conftest

- `conftest.py`는 프로젝트 루트를 `sys.path` 앞에 넣어 어디서 실행하든 `src.*` 절대 import가 풀리게 한다.
- `tmp_path`(pytest 기본 fixture)는 산출물·런타임·metadata 테스트가 입력과 결과를 임시 디렉터리에 격리해 쓰는 데 활용한다.
- `monkeypatch`(pytest 기본 fixture)는 환경변수(`LANGSMITH_API_KEY`, `TMDB_API_KEY` 등) 설정·제거와 `httpx.Client.request` 같은 외부 호출 대체에 활용한다.
- LLM·Gateway·inference·catalog·preset 의존은 각 테스트 파일 안의 fake 클래스(`FakeCatalogStore`, `FakeAgentClient`, `FakeGatewayClient` 등)로 주입한다. 별도 fixture 파일은 두지 않는다.

## 의존 관계

- `pytest`: 테스트 실행과 `tmp_path`·`monkeypatch` fixture.
- `torch`: SASRec 모델과 학습·추론 텐서 검증.
- `streamlit`: 화면 상태 테스트의 `AppTest`.
- `httpx`: Gateway client 통신 오류 변환 검증.
- `langchain`: Agent middleware의 `PIIMiddleware` 규칙 검증.
- 테스트 대상은 `src.models`, `src.training`, `src.data`, `src.analysis`, `src.metadata`, `src.services`, `src.ui`, `src.utils` 모듈이다.
