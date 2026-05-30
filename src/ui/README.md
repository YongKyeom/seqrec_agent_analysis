# `src/ui`

SASRec 추천 분석 결과를 화면에 보여주는 Streamlit 패키지다. 추천이나 Agent 응답을
직접 계산하지 않고, Gateway REST API가 만든 결과를 읽어 표·카드·차트로 표시만 한다.
추천 점수와 attention은 Gateway 뒤편 inference·agent 서비스가 계산한다.

화면은 메인 화면과 보조 화면 세 페이지로 나뉜다. 메인 화면은 시퀀스를 직접 편집하는
Custom 모드와 미리 계산해 둔 사례를 다시 펼치는 Preset 모드를 사이드바 radio로 전환한다.
`pages/` 하위 파일은 Streamlit multipage 규칙으로 사이드바에 자동 등록된다.

## 처리 흐름

`app.py`의 `main()`이 한 화면의 흐름을 잡는다.

1. `apply_demo_theme`로 전역 CSS를 주입하고 `initialize_session_state`로 세션 기본값을 채운다.
2. `get_gateway_client`로 Gateway 클라이언트를 만들고 `client.health()`로 연결을 확인한다. 실패하면 오류를 띄우고 `st.stop()`으로 멈춘다.
3. `_bootstrap_demo_case`가 첫 진입에서 대표 사례를 한 번 불러와 화면을 비어 있지 않게 만든다.
4. 사이드바에서 모드를 고른다. `Custom`이면 `_render_custom_mode`, 아니면 `_render_preset_mode`를 그린다.
5. Custom 모드는 title-search로 시퀀스를 만들고 Compare를 실행한다. 응답을 세션에 저장하고 `_render_compare_dashboard`로 추천 변화·attention·Agent 설명을 이어서 그린다.
6. 같은 대시보드에서 follow-up Agent 질문(`/agent/run`)과 추천 영화 설명(`/explain-item`)을 추가로 호출한다.

## 주요 모듈

| 모듈 | 역할 |
| --- | --- |
| `streamlit/app.py` | 메인 화면. Custom/Preset 모드를 한 화면에서 제공하고 추천 전후 Top-K, 순위·점수 변화, attention, Agent 설명을 이어서 그린다. `main()`이 진입점이다. |
| `streamlit/client.py` | Gateway REST API 호출을 캡슐화한 클라이언트. health, preset, title-search, compare, agent run, explain 응답을 응답 모델로 받아 화면 계층에 전달한다. |
| `streamlit/components/renderers.py` | 시퀀스 표, 추천 표·카드, 순위·점수 변화 표, 장르 변화 차트, attention heatmap, Agent 설명을 그리는 표시 함수와 Plotly figure 빌더. |
| `streamlit/components/theme.py` | 전역 CSS 테마(`apply_demo_theme`)와 hero 블록·지표 카드·설명 카드·캡션·안내 노트 등 여러 페이지가 함께 쓰는 레이아웃 블록. |
| `streamlit/state/session.py` | 원본·수정 시퀀스, 검색 결과, compare 응답 같은 화면 상태를 `st.session_state`에 보관하고 추가·이동·삭제·복사·조회 함수를 제공한다. |
| `streamlit/pages/1_Architecture_Overview.py` | SASRec, metadata, Gateway, Agent, UI가 학습부터 화면까지 연결되는 구조를 카드와 graphviz 도식으로 정리하고 Gateway health를 표시한다. |
| `streamlit/pages/2_Data_Metadata.py` | MovieLens 100K 데이터와 metadata 계층의 원천·가공 경로·coverage 현황을 정리하고, title-search로 검색 입력을 점검한다. |
| `streamlit/pages/3_Preset_Case_Library.py` | preset 사례를 family와 대표 사용자 기준으로 훑어보고, 선택한 사례의 추천 변화·attention·Agent 설명을 같은 조건으로 다시 펼친다. |

## 핵심 로직

- **모드 분기**: 사이드바 radio 값(`"Custom"` / `"Preset"`)으로 본문 렌더 함수를 고른다. Custom은 라이브 편집, Preset은 미리 계산한 사례 조회다. 두 모드 모두 같은 `_render_compare_dashboard`로 결과를 그린다.
- **세션 상태 키**: `original_sequence_items`, `edited_sequence_items`, `search_results`, `compare_response`, `item_explanation`, `follow_up_agent_result`, `preset_message`, `demo_case_bootstrapped`. `initialize_session_state`가 한 번에 기본값을 채운다.
- **bootstrap 사례**: 변화가 큰 preset 사례를 우선 불러오고, 없으면 runtime diagnostics에 저장된 custom 사례로 되돌린다. 둘 다 없으면 빈 화면으로 시작한다. 점수는 Top-1 변화(100), 후보 교체(10), 단순 상승(1)로 가중해 가장 변화가 뚜렷한 사례를 고른다.
- **rerank 미리보기 복원**: Agent가 돌려준 재정렬 item id를 추천 목록으로 되돌릴 때, 후보 집합에 있는 id만 살리고 빠진 추천은 원래 순서대로 뒤에 붙여 누락을 막는다.
- **attention 라벨**: heatmap 축의 item id를 시퀀스의 `position`과 제목으로 되돌린다. 라벨 길이가 `item_ids`와 정확히 맞을 때만 적용하고, 어긋나면 item id 문자열로 표시한다.

## 설정과 실행

| 환경변수 | 기본값 | 역할 |
| --- | --- | --- |
| `SEQREC_GATEWAY_URL` | `http://127.0.0.1:8000` | UI가 호출할 Gateway base URL. |
| `SEQREC_DATASET` | `ml-100k` | runtime 경로와 UI 로그 이름을 정하는 데이터셋 이름. |

Gateway 클라이언트 HTTP 타임아웃은 30.0초다.

Gateway 서비스를 먼저 띄운 뒤 실행한다.

```
SEQREC_GATEWAY_URL=http://127.0.0.1:8000 PYTHONPATH=. uv run streamlit run src/ui/streamlit/app.py --server.port 8501
```

`PYTHONPATH=.`가 필요한 이유: `pyproject.toml`이 editable 설치를 하지 않아(`[tool.uv] package = false`)
`src` 패키지를 import하려면 프로젝트 루트를 경로에 넣어야 한다.

`pages/` 하위 파일은 사이드바에 자동 등록되므로 따로 실행하지 않는다.

## 의존 관계

- 사용하는 내부 패키지: `src.services.common`(요청·응답 모델, runtime 경로, score delta 헬퍼), `src.utils.logger`(UI 로그).
- 외부 라이브러리: `streamlit`, `httpx`(Gateway 호출), `pandas`(표), `plotly`(차트·heatmap).
- UI는 Gateway만 호출한다. 추천 계산과 Agent 응답은 모두 Gateway 뒤편 서비스가 맡는다.
