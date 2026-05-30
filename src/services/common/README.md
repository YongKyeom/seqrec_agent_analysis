# `src/services/common`

서비스 계층이 공유하는 자료구조와 헬퍼를 모은 공용 패키지다. SASRec 추론 번들 로딩,
영화 metadata catalog, API 요청·응답 contract, 추천 변화 근거(evidence), preset,
런타임 경로를 한곳에서 공개한다.

이 패키지는 FastAPI 앱이 아니라 라이브러리다. 라우트나 포트를 열지 않고, 추천이나
설명도 만들지 않는다. inference·gateway·agent가 추천 결과를 계산하고 해석할 때 쓰는
공통 재료(스키마, 모델 번들, metadata, 근거, 경로)만 제공한다.

## 처리 흐름

1. `runtime.py`의 `build_runtime_paths`가 데이터셋 이름으로 체크포인트·bundle·metadata·preset 경로 묶음을 만든다.
2. `bundle.py`의 `load_bundle_runtime`이 체크포인트와 설정을 읽어 eval 모드 SASRec 모델을 담은 `BundleRuntime`을 만든다.
3. `catalog.py`·`presets.py`가 metadata catalog와 preset case를 메모리에 적재한다.
4. `contracts.py`의 Pydantic 모델로 서비스 사이 입출력 형식을 고정한다.
5. `evidence.py`가 compare 결과에서 attention 비교 이미지와 score·rank 변화 표를 만든다.

## 주요 모듈

| 모듈 | 역할 |
| --- | --- |
| `contracts.py` | Inference·Gateway·Agent가 주고받는 Pydantic 요청·응답 모델 모음. 각 API 경계의 입력·출력 형식을 고정한다. |
| `bundle.py` | 체크포인트와 설정을 우선순위 경로에서 찾아 eval 모드 SASRec 모델과 ID 매핑을 담은 `BundleRuntime`을 만든다. |
| `catalog.py` | 내부 item id 기준 영화 metadata catalog를 적재하고, 정규화 제목 인덱스로 제목 후보를 점수 순으로 검색한다. |
| `evidence.py` | original/edited attention heatmap 비교 이미지를 렌더링하고, before/after score·rank 변화 표를 계산한다. |
| `presets.py` | preset manifest와 case 파일을 읽어 사례 시퀀스 요약과 단일 case payload를 제공한다. |
| `runtime.py` | 데이터셋 이름으로 공통 입력 경로 묶음을 만들고, 실행 환경에 맞는 torch 디바이스를 선택한다. |

## 핵심 로직

- **번들 로딩 (`bundle.py`)**: 체크포인트를 명시 경로 또는 후보 경로에서 찾고, 설정 파일은
  bundle 안에 없으면 데이터셋 기본 config로 보완한다. `num_items`는 체크포인트 metadata,
  ID 매핑, embedding tensor shape 순으로 복원한다. `load_bundle_runtime`은 `lru_cache`로
  같은 인자에 대해 모델을 한 번만 적재한다.
- **제목 검색 (`catalog.py`)**: 질의를 정규화한 뒤 정확 일치·alias·search term·부분 일치에
  가중치를 더하고, 토큰 자카드 유사도를 보탠다. 점수, 개봉 연도, 제목 순으로 정렬해
  `limit`개를 돌려준다.
- **근거 생성 (`evidence.py`)**: 마지막 query row 기준 top attention focus를 추려 focus 이동
  문장을 만들고, before/after 점수·순위를 합쳐 변화량 절댓값이 큰 순으로 표를 만든다.
  attention 비교 PNG는 메모리에서 렌더링해 bytes 또는 data URL로 제공한다.
- **디바이스 선택 (`runtime.py`)**: `auto`는 CUDA→MPS→CPU 순으로 가능한 디바이스를 고르고,
  `cpu`·`cuda`·`mps`는 지정한 디바이스를 그대로 쓴다. 그 밖의 값은 `ValueError`를 던진다.

## 주요 자료구조

| 타입 | 역할 |
| --- | --- |
| `BundleRuntime` | eval 모드 SASRec 모델, 설정, ID 매핑, 체크포인트 metadata를 담은 frozen dataclass. |
| `CatalogStore` / `MovieCatalogRecord` | metadata catalog와 단일 catalog 레코드. |
| `PresetStore` / `PresetCatalogSummary` | preset manifest 저장소와 catalog 요약. |
| `AttentionVisualization` / `ScoreDeltaRecord` | attention 비교 시각화와 score·rank 변화 행. |
| `RuntimePaths` | 체크포인트·bundle·catalog·preset 경로를 묶은 frozen dataclass. |

## 의존 관계

- 사용하는 내부 패키지: `src.models.sasrec`(모델 정의), `src.training.config`(설정 로더),
  `src.metadata.common`(제목 정규화).
- 사용하는 외부 라이브러리: `pydantic`(contract 모델), `torch`(모델·디바이스),
  `matplotlib`·`numpy`(attention 시각화).
- 이 패키지를 사용하는 쪽: `src.services.agent`, `src.services.gateway`,
  `src.services.inference`(서비스 계층), `src.analysis`(분석 스크립트),
  `src.ui.streamlit`(화면 표시).
