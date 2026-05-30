# `src/services/agent`

SASRec가 만든 추천 결과를 사람이 읽는 설명으로 바꾸는 해석 계층이다. 추천 점수와
후보 집합은 SASRec이 계산하고, 이 패키지는 그 결과를 요약·재정렬·설명만 한다. 새
추천을 만들지 않는다.

설명은 두 경로로 만든다. LLM 경로는 task별 `create_agent`(LangChain)를 LangGraph로
라우팅한다. provider 설정이 없거나 호출이 실패하면 규칙 기반 백업이 같은 응답 형식으로
대신 답한다. 모든 호출은 JSONL trace와 LangSmith tracing으로 기록한다.

## 처리 흐름

1. `service.py`의 `AgentService`가 요청을 받는다.
2. 모델 호출 전에 `middleware.detect_prompt_injection`으로 prompt injection을 차단한다.
3. graph가 초기화돼 있으면 `graph.py`의 LangGraph를, 아니면 `rule_based_backup.py`를 호출한다.
4. 결과를 JSONL trace로 남긴다. LangSmith key가 있으면 같은 호출을 tracing으로도 보낸다.

## 주요 모듈

| 모듈 | 역할 |
| --- | --- |
| `app.py` | FastAPI 앱. `health`, `analyze-intent`, `run`, `summarize-change`, `rerank`, `explain-item` 엔드포인트를 연다. `get_agent_service`로 `AgentService`를 한 번만 만들어 재사용한다. |
| `service.py` | `AgentService`. provider 설정을 검증해 graph를 초기화하고, 차단·실패 시 백업으로 우회하며 모든 호출을 trace로 남긴다. |
| `graph.py` | `SeqRecAgentGraph`. 4개 task agent를 LangGraph로 라우팅한다. |
| `prompts.py` | intent router·summary·rerank·explain agent가 쓰는 system prompt 4개. |
| `middleware.py` | PII redaction middleware와 prompt injection 탐지·trace 마스킹 헬퍼. |
| `rule_based_backup.py` | LLM 없이 키워드 규칙으로 같은 응답을 만드는 백업 서비스. |

## 의도 라우팅 (`graph.py`)

`run` 요청은 `intent_router` 노드에서 의도를 분류한 뒤 task 노드로 분기한다.

| intent | 분기 노드 | 동작 |
| --- | --- | --- |
| `summarize_change` | `summary_node` | 점수·순위 변화를 요약한다. attention은 보조 단서로만 쓴다. |
| `rerank_candidates` | `rerank_node` | SASRec 후보 집합 안에서만 순서를 다시 정리한다. |
| `clarify_request` | `clarify_node` | 요청이 모호하면 추가 입력을 요청한다. |
| `unsupported_request` | `unsupported_node` | 지원하지 않는 요청으로 응답한다. |
| `explain_item` | `explain_redirect_node` | 개별 아이템 설명은 `/explain-item`으로 안내한다. |

라우팅 전에 두 가지를 먼저 거른다. 공백을 뺀 길이가 3자 미만이면 모델을 거치지 않고
`clarify`로 보낸다. 비교 결과가 있고 요청이 "추천·변화·근거·이유·설명·왜"를 물으면
바로 `summary`로 직행한다.

task agent는 각각 독립된 `create_agent`이며, 응답은 `response_format`(Pydantic 모델)으로
구조화를 강제한다. 구조화 응답이 비면 최대 `STRUCTURED_RETRY_COUNT`(3)회 재시도하고,
rate limit 오류면 `0.35 * (회차+1)`초 backoff를 둔다.

후보 재정렬은 모델이 낸 순서 중 SASRec 후보 집합에 있는 id만 살리고, 빠진 후보는 원래
순서로 뒤에 채운다. 모델이 후보 밖 항목을 만들어도 반영하지 않는다.

## 가드레일과 백업

- `middleware.py`: 이메일·전화·카드번호·API key 패턴을 redaction하고, `detect_prompt_injection`이
  시스템 프롬프트 노출·정책 우회 패턴을 잡으면 `blocked`로 응답한다. trace에는
  `sanitize_for_trace`로 마스킹한 요청만 남긴다.
- `rule_based_backup.py`: graph가 없거나 모델 호출이 실패하면 키워드로 intent를 분류하고,
  같은 응답 모델로 변화 요약·장르 기반 재정렬·아이템 설명을 만든다. 화면 동작은 LLM 유무와
  무관하게 유지된다.

## 설정

| 환경변수 | 기본값 | 역할 |
| --- | --- | --- |
| `SEQREC_AGENT_MODEL` | `openai:gpt-4.1-mini` | `provider:model` 형식. provider를 빼면 `openai`로 본다. |
| `OPENAI_API_KEY` | — | `openai` provider에 필요. 없으면 백업으로 동작한다. |
| `GOOGLE_API_KEY` | — | `google_genai` provider에 필요하다. |
| `LANGSMITH_API_KEY` | — | 있으면 `seqrec_agent_analysis` project로 tracing을 켠다. |

trace는 `trace_dir` 아래 `agent_trace_YYYYMMDD.jsonl`로 하루 단위로 쌓인다.

## 의존 관계

- 사용하는 내부 패키지: `src.services.common`(contract 모델, `CatalogStore`, attention·score
  근거 헬퍼), `src.metadata.common`(제목 정규화), `src.utils.logger`.
- 외부 라이브러리: `langchain`·`langgraph`(task agent와 graph), `langsmith`(tracing),
  `fastapi`, `python-dotenv`.
- 이 패키지를 호출하는 쪽: `src.services.gateway`(`get_agent_service`로 Agent 호출),
  `src.analysis`(런타임 점검).
