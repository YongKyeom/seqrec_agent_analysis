# `src/metadata`

MovieLens 영화 metadata를 모아 런타임 catalog와 제목 검색 색인을 만드는 패키지다. `u.item`
기본 메타를 파싱하고 TMDb로 포스터·개요를 보강한 뒤, 화면과 Agent 설명 계층이 읽을 catalog와
색인을 저장한다. TMDb 보강은 선택이며, 자격 증명이 없으면 MovieLens 기본 메타만으로 동작한다.

## 처리 흐름

1. 학습 산출물 `id_maps.json`과 `u.item`을 읽어 기본 catalog(`movies_base.csv`)를 만든다.
2. TMDb provider로 학습 vocabulary에 든 영화만 골라 포스터·개요를 보강한다. 응답은 movie id
   단위로 캐시한다.
3. 기본 메타와 TMDb 결과를 병합해 catalog, 제목 검색 색인, coverage 요약을 저장한다.

## 주요 모듈

| 모듈 | 역할 |
| --- | --- |
| `common.py` | 영화 레코드 자료형과 제목 정규화·별칭 생성 헬퍼. |
| `pipeline.py` | 파싱·TMDb 보강·catalog/색인/coverage 저장을 한 흐름으로 묶는다. |
| `run_build_metadata.py` | 파이프라인 CLI 진입점. |
| `catalog/builder.py` | `u.item` 파싱, ID 매핑 로드, TMDb 결과 병합, 레코드·CSV 생성. |
| `index/title_search.py` | catalog 레코드로 정규화 검색어 색인을 만들고 저장한다. |
| `providers/tmdb.py` | TMDb search/movie API 호출, 보수적 제목 매칭, 응답 캐시. |
| `cache/store.py` | TMDb 원본 응답을 movie id 단위 JSON으로 읽고 쓰는 캐시 헬퍼. |

## 핵심 로직

- 학습에 쓰인 item(`item_index_to_raw`)만 TMDb에 조회해 불필요한 호출을 줄인다.
- TMDb 제목 매칭은 보수적으로 한다. 검색 결과가 모호하면 MovieLens 기본 메타로 fallback한다.
- 응답을 `data/cache/metadata/tmdb/`에 movie id 단위로 캐시해, 재실행 시 같은 영화를 다시
  요청하지 않는다.
- coverage 요약에 포스터·개요 보강 비율, TMDb 상태별 개수, fallback 예시를 담는다. 전체
  아이템이 0이면 분모를 0으로 두지 않고 0.0으로 처리한다.

## 진입점

```bash
uv run python -m src.metadata.run_build_metadata
```

기본값으로 `ml-100k`를 처리한다. 입력은 `data/raw/ml-100k/u.item`과 학습 산출물 `id_maps.json`이다.
`--dataset-name`, `--items-path`, `--id-maps-path`, `--env-path`로 경로를 바꿀 수 있다.

## 산출물

| 경로 | 내용 |
| --- | --- |
| `data/metadata/ml-100k/movies_base.csv` | MovieLens 기본 catalog. |
| `data/processed/ml-100k/title_search_index.json` | 제목 검색용 정규화 색인. |
| `data/processed/ml-100k/metadata_coverage.json` | TMDb 보강·fallback coverage 요약. |
| `data/cache/metadata/tmdb/*.json` | TMDb 원본 응답 캐시. movie id 단위로 저장한다. |

## 설정

TMDb 자격 증명은 `.env`에서 읽는다. `TMDB_BEARER_TOKEN`(우선) 또는 `TMDB_API_KEY`를 쓰고,
둘 다 없으면 보강을 건너뛰고 MovieLens 기본 메타만 사용한다.

## 의존 관계

- 사용하는 내부 패키지: `src.metadata.cache`(응답 캐시), `src.utils.logger`.
- 외부 의존: TMDb search/movie API, `python-dotenv`.
- 입력: MovieLens `u.item`, 학습 파이프라인이 만든 `id_maps.json`.
- 이 패키지를 사용하는 쪽: `src.services`의 catalog·Agent 계층이 `common.normalize_title`로 제목을
  매칭하고 제목 검색 색인을 읽는다.
