# Architecture Overview

## 목표

이 프로젝트는 MovieLens 100K 기반 순차추천 실험을 재현 가능한 구조로 정리하고, 이후 설명형 데모까지 확장할 수 있는 기반을 만드는 것을 목표로 한다.

핵심 원칙은 다음과 같다.

- 추천 모델과 후속 서비스/UI 계층을 분리한다.
- 학습 산출물은 이후 분석과 런타임이 재사용할 수 있는 형태로 저장한다.
- 메타데이터는 설명과 검색을 위한 계층으로 다루고, SASRec 학습 피처와 분리한다.

## 현재 아키텍처

현재 저장소에서 실제로 구현된 축은 아래 여섯 가지다.

1. 데이터 정규화
2. SASRec 학습/평가
3. preset 분석 입력 산출물
4. metadata catalog / title index / coverage report
5. runtime services
6. Streamlit UI

아직 구현 전인 축은 다음과 같다.

1. preset case 본문 생성
2. preset artifact 기반 compare 연결
3. UI polish

## 소스 트리 기준

```text
src/
  data/         # MovieLens 원천 데이터 다운로드와 canonical sequence 생성
  models/       # SASRec 모델 정의
  training/     # 학습, 평가, checkpoint, inference bundle 생성
  metadata/     # catalog, title index, TMDb optional cache
  analysis/     # preset 분석 입력 및 이후 사례 산출물
  services/     # Gateway / Inference / Agent 계층
  ui/streamlit/ # Streamlit UI
```

## 데이터 흐름

### 1. 상호작용 데이터 준비

- MovieLens 100K raw 파일을 내려받는다.
- 상호작용을 정렬하고 정규화한다.
- canonical interaction sequence 파일을 생성한다.

출력:

- `data/ml-100k.txt`
- raw ID <-> internal ID 매핑 정보

### 2. SASRec 학습과 평가

- canonical sequence를 기반으로 train/valid/test split을 만든다.
- SASRec을 학습한다.
- validation/test metric과 best checkpoint를 저장한다.
- 이후 추론에 사용할 inference bundle을 저장한다.

출력:

- `result/ml-100k/sasrec/checkpoints/`
- `result/ml-100k/sasrec/metrics/`
- `result/ml-100k/sasrec/artifacts/inference_bundle/`

### 3. preset 분석 입력

- 학습 산출물과 시퀀스 요약을 바탕으로 이후 preset 분석이 읽을 입력 구조를 만든다.

출력:

- `result/ml-100k/sasrec/artifacts/preset_inputs/`
- `result/analysis/presets/manifest.json`

### 4. metadata 파이프라인

- MovieLens `u.item`을 기준으로 canonical movie catalog를 만든다.
- title-search index를 생성한다.
- TMDb 키가 있으면 enrichment를 시도한다.
- 키가 없거나 실패하면 MovieLens fallback을 유지한다.
- coverage report를 남긴다.

출력:

- `data/metadata/ml-100k/movies_base.csv`
- `data/processed/ml-100k/movie_catalog.jsonl`
- `data/processed/ml-100k/title_search_index.json`
- `data/processed/ml-100k/metadata_coverage.json`
- `data/cache/metadata/tmdb/`

### 5. runtime services

- Gateway는 Streamlit이 직접 호출하는 단일 진입점이다.
- Inference API는 체크포인트와 inference bundle을 로드해 추천/attention을 계산한다.
- Agent API는 LangChain `create_agent` + LangGraph router 기반 AI Agent로 intent 분류, 변화 요약, 재정렬, 아이템 설명을 수행한다.
- Agent API는 local JSONL trace와 LangSmith project `seqrec_agent_analysis`를 함께 사용해 실행 이력을 남길 수 있다.
- 이전 rule-based 구현은 `src/services/agent/rule_based_backup.py`에 백업돼 있다.

출력:

- `log/gateway/`
- `log/inference/`
- `log/agent/`
- `log/agent/traces/`

### 6. Streamlit UI

- Main Demo에서 custom compare를 end-to-end로 실행한다.
- compare 이후 follow-up Agent 질의를 추가로 실행할 수 있다.
- Architecture Overview / Data & Metadata / Preset Case Library 페이지를 제공한다.
- preset case 본문이 아직 없으므로 preset은 placeholder로 표시한다.

출력:

- `log/ui/`

## 구현 방향성

현재 구현은 아래 구조를 기준으로 동작한다.

- `src/services/`
  - Gateway
  - Inference API
  - Agent API
- `src/ui/streamlit/`
  - preset/custom 비교 화면
  - metadata 기반 검색 화면
  - 설명형 시각화 화면
