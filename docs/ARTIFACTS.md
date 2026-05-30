# Artifacts Guide

## 개요

이 문서는 현재 저장소가 생성하는 주요 산출물과 각 파일의 용도를 정리한다.

## 학습 관련 산출물

### canonical interaction sequence

- `data/ml-100k.txt`

MovieLens 100K 상호작용을 정규화한 canonical sequence 파일이다. 학습과 이후 분석의 공통 입력으로 사용한다.

### checkpoint와 metric

- `result/ml-100k/sasrec/checkpoints/best_model.pt`
- `result/ml-100k/sasrec/metrics/valid_metrics.json`
- `result/ml-100k/sasrec/metrics/test_metrics.json`

best checkpoint와 validation/test metric을 저장한다.

### inference bundle

- `result/ml-100k/sasrec/artifacts/inference_bundle/best_model.pt`
- `result/ml-100k/sasrec/artifacts/inference_bundle/bundle_manifest.json`
- `result/ml-100k/sasrec/artifacts/inference_bundle/data_settings.yaml`
- `result/ml-100k/sasrec/artifacts/inference_bundle/sasrec_settings.yaml`
- `result/ml-100k/sasrec/artifacts/inference_bundle/id_maps.json`
- `result/ml-100k/sasrec/artifacts/inference_bundle/sequence_summary.json`
- `result/ml-100k/sasrec/artifacts/inference_bundle/valid_metrics.json`
- `result/ml-100k/sasrec/artifacts/inference_bundle/test_metrics.json`

런타임과 후속 분석이 공통으로 소비할 수 있도록 묶은 추론 번들이다.

## preset 분석 입력

- `result/ml-100k/sasrec/artifacts/preset_inputs/sequence_summary.json`
- `result/analysis/presets/manifest.json`

preset 사례 생성 단계가 읽을 입력 구조다. 현재는 입력 구조와 manifest까지 구현되어 있다.

현재 `manifest.json`은 존재하지만 실제 preset case JSON 본문은 아직 비어 있다.

## metadata 산출물

### 기본 카탈로그

- `data/metadata/ml-100k/movies_base.csv`

MovieLens `u.item` 기반 기본 영화 카탈로그다.

### 최종 카탈로그

- `data/processed/ml-100k/movie_catalog.jsonl`

런타임과 UI가 소비할 최종 catalog다. MovieLens 기본 메타와 TMDb enrichment 결과를 함께 담는다.

주요 필드:

- internal item id
- MovieLens movie id
- canonical title
- release year
- genres
- poster URL
- overview
- external provider id
- metadata source flags

### title-search index

- `data/processed/ml-100k/title_search_index.json`

제목 검색과 custom sequence 입력을 위한 정규화 인덱스다.

### coverage report

- `data/processed/ml-100k/metadata_coverage.json`

TMDb enrichment 성공률, fallback 비율, 상태별 집계를 담는다.

현재 리포트에는 아래 정보가 함께 포함된다.

- provider 사용 가능 여부
- `matched` / `no_match` 상태별 집계
- poster / overview coverage
- fallback 예시 샘플

### TMDb raw cache

- `data/cache/metadata/tmdb/<movie_id>.json`

TMDb API 응답 재사용을 위한 raw cache다.

## 런타임 로그와 trace

### 서비스 로그

- `log/gateway/`
- `log/inference/`
- `log/agent/`
- `log/ui/`

서비스 실행, API 호출, UI 연결 상태를 역할별로 분리해 기록한다.

### Agent trace

- `log/agent/traces/agent_trace_<YYYYMMDD>.jsonl`

AI Agent 실행 결과의 최소 trace를 JSONL로 저장한다. 민감정보 원문 대신 redaction 이후 요청 문자열과 status, intent, blocked reason, endpoint 메타데이터를 남긴다.

### LangSmith tracing

- LangSmith project: `seqrec_agent_analysis`

`LANGSMITH_API_KEY`가 설정돼 있으면 Agent 호출은 LangSmith에도 함께 기록된다. 현재 구현은 local JSONL trace와 LangSmith tracing을 병행해, 빠른 디버깅과 장기적인 run inspection을 둘 다 지원한다.

## fallback 원칙

TMDb 키가 없거나, title match가 실패하거나, 요청 오류가 발생해도 metadata 파이프라인은 중단되지 않는다. 이 경우 MovieLens 기본 메타만 유지하고 상태를 catalog와 coverage report에 기록한다.

AI Agent 호출이 실패하면 Agent API는 rule-based fallback으로 자동 전환하지 않는다. 대신 `unavailable` 상태를 반환하고, 이전 rule-based 구현은 소스 코드 백업으로만 유지한다.
