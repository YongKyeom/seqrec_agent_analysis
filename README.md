# AI Agent for Sequence Recommendation

MovieLens 100K로 학습한 SASRec과, 그 추천 결과를 해석하는 AI Agent를 한 화면으로 묶은 분석 프로젝트다. 추천 점수·Attention map·메타데이터·자연어 설명을 같은 사례 위에서 함께 본다.

## 구성 요약

- `SASRec`이 추천 점수와 순위를 계산한다.
- `추론 서비스 / Gateway / Agent / Streamlit 화면`이 점수, 메타데이터, 설명을 하나의 화면으로 묶는다.
- `TMDb` 결합과 제목 검색 색인으로 제목, 장르, 개요, 포스터를 보강한다.
- `analysis` 경로에서 시퀀스 편집 실험, attention 사례, 분석 자산을 다시 만든다.

학습한 SASRec의 테스트 성능 요약은 아래와 같다.

| 항목             | 값             |
| ---------------- | -------------- |
| 데이터셋         | MovieLens 100K |
| 학습 상호작용 수 | 99,287         |
| 학습 영화 수     | 1,349          |
| 분할 방식        | 비율 8:1:1     |
| 최적 epoch       | 41             |
| 검증 NDCG@10     | 0.0835         |
| 테스트 NDCG@10   | 0.0777         |
| 테스트 Hit@10    | 0.1496         |
| 테스트 MRR@10    | 0.0562         |

---

## 설치와 실행

원본 데이터부터 화면까지 아래 순서로 재현한다. 모든 명령은 저장소 루트에서 `uv run`으로 실행한다. 학습·분석 산출물이 이미 있으면 3~6단계를 건너뛰고 7~8단계만 실행해도 된다.

### 1. 환경 준비

```bash
pip install uv
uv sync
```

Python 3.12 단일 환경을 쓴다. 의존성과 실행은 `uv`로 일원화한다.

### 2. `.env` 설정

저장소 루트의 `.env` 파일에 환경 변수를 둔다. `src/metadata/providers/tmdb.py`가 `python-dotenv`로 자동 로드하고, Gateway·Streamlit·Agent 모듈도 시작 시 같은 파일을 읽는다.

최소 동작 구성(아래 한 줄만 있어도 데모 실행 가능).

```env
OPENAI_API_KEY=...                                # Agent 호출용. 비우면 Agent 응답이 비활성화된다.
```

권장 구성(LangSmith 추적 + TMDb 포스터·개요 활성).

```env
# --- Agent (필수: API 키 1개 + 모델 선택) ---
OPENAI_API_KEY=...
SEQREC_AGENT_MODEL=openai:gpt-4.1-mini                # 형식: <provider>:<model>. provider는 openai 또는 google.
GOOGLE_API_KEY=...                                    # SEQREC_AGENT_MODEL이 google:... 이면 필수.

# --- LangSmith 추적 (선택) ---
LANGSMITH_API_KEY=_...
LANGSMITH_TRACING=true
LANGSMITH_PROJECT=seqrec_agent_analysis               # 미지정 시 코드 기본값 사용.

# --- TMDb 메타데이터 보강 (선택) ---
TMDB_BEARER_TOKEN=...                       # Read Access Token 우선. 없으면 TMDB_API_KEY 사용.
TMDB_API_KEY=...

# --- 서비스 URL·모드 (Gateway/Streamlit 실행 시 셸 환경변수로 줘도 됨) ---
SEQREC_GATEWAY_URL=http://127.0.0.1:8000              # Streamlit이 호출할 Gateway 주소.
SEQREC_GATEWAY_BACKEND_MODE=direct                    # direct = 추론 서비스를 같은 프로세스에서 호출.
SEQREC_INFERENCE_URL=http://127.0.0.1:8001            # backend_mode가 http일 때만 사용.
SEQREC_AGENT_URL=http://127.0.0.1:8002                # Agent를 별도 서비스로 띄울 때만 사용.
SEQREC_SERVICE_DEVICE=cpu                             # cpu·cuda·mps. 학습이 아닌 추론 서비스 기준.
SEQREC_DATASET=ml-100k                                # 현재는 ml-100k 한 종.
```

누락 시 동작 요약.

| 변수                                     | 누락 시 동작                                                                                                         |
| ---------------------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| `OPENAI_API_KEY` / `GOOGLE_API_KEY`  | Agent 호출이 실패하고 화면에서 "Agent 응답 없음" 카드로 빠진다. SASRec 추천·Attention·메타데이터 패널은 정상 동작. |
| `LANGSMITH_*`                          | LangSmith 추적이 비활성. 로컬 실행과 결과에는 영향 없음.                                                             |
| `TMDB_BEARER_TOKEN` / `TMDB_API_KEY` | 포스터·개요 없이 MovieLens 기본 제목·연도·장르만 사용. TMDb 보강 결과는 재현 불가.                                |
| `SEQREC_GATEWAY_URL`                   | Streamlit에서 Gateway 호출이 실패. 7~8단계에서 셸 환경변수로 임시 지정 가능.                                         |
| `SEQREC_GATEWAY_BACKEND_MODE`          | 기본값 `direct`. Gateway가 자체 추론 모듈을 호출.                                                                  |

> 이 저장소는 `[tool.uv] package = false`라 `src/`가 site-packages에 설치되지 않는다. `uv run python -m src.xxx` 형태는 루트 기준으로 동작하지만, `streamlit run`처럼 진입 파일 경로를 직접 지정하는 명령은 `PYTHONPATH=.`가 추가로 필요하다(8단계 참고).

### 3. 데이터 다운로드

```bash
uv run python -m src.data.download_data --dataset ml-100k
```

MovieLens 100K 원본을 `data/raw/ml-100k/`에 받아 압축을 풀고, 학습용 상호작용 로그를 `data/ml-100k.txt`로 저장한다. 이미 받아둔 원본이 있으면 `--overwrite` 없이 건너뛴다.

### 4. SASRec 학습

```bash
uv run python -m src.training.run_train_sasrec --device cpu --num-workers 0
```

`config/dataset/ml-100k/`의 설정으로 SASRec을 학습하고 체크포인트·평가 지표·추론 번들을 저장한다.

### 5. 메타데이터 구축

```bash
uv run python -m src.metadata.run_build_metadata
```

MovieLens `u.item` 기본 메타에 TMDb 포스터·개요를 결합해 런타임 catalog와 제목 검색 색인을 만든다. TMDb 키가 없으면 MovieLens 기본 메타만으로 동작한다.

### 6. 평가·분석 자산 생성

```bash
uv run python -m src.training.run_evaluate_checkpoint --device cpu --num-workers 0
uv run python -m src.analysis.run_runtime_diagnostics
uv run python -m src.analysis.run_build_preset_cases --candidate-count 9 --top-k 10
uv run python -m src.analysis.run_genre_removal_quant
```

체크포인트로 지표를 재계산하고, 런타임 점검·preset 사례·장르 제거 실험 결과를 다시 만든다.

### 7. Gateway 실행

```bash
SEQREC_GATEWAY_BACKEND_MODE=direct \
uv run uvicorn src.services.gateway.app:app --host 127.0.0.1 --port 8000
```

### 8. Streamlit 실행

```bash
SEQREC_GATEWAY_URL=http://127.0.0.1:8000 \
PYTHONPATH=. \
uv run streamlit run src/ui/streamlit/app.py --server.port 8501
```

화면에서 바로 확인할 수 있는 기능은 아래와 같다.

- 제목 검색 기반 시퀀스 구성
- 직접 비교
- preset 사례 모음
- 수정 전후 상위 추천과 순위 변화 표
- 포스터와 개요가 붙은 추천 카드
- 장르 변화와 Attention map
- Agent 변화 요약 / 재정렬 / 영화 설명

---

## 아키텍처

학습은 원본 시퀀스를 정리해 SASRec을 학습하고 추론 산출물을 만든다. 서비스는 그 산출물과 영화 카탈로그를 묶어 화면 하나로 노출한다.

```mermaid
flowchart LR
    A[MovieLens 100K 원본] --> B[상호작용 시퀀스 정리]
    B --> C[SASRec 학습과 평가]
    C --> D[모델 저장본과 추론 산출물]
    A --> E[MovieLens 영화 정보]
    E --> F[TMDb 선택 보강과 캐시]
    F --> G[영화 카탈로그와 제목 색인]
    D --> H[추론 서비스]
    G --> H
    H --> I[Gateway]
    G --> I
    I --> J[Streamlit 화면]
    I --> K[AI Agent]
    K --> L[LangSmith와 로컬 추적 기록]
```

- 추론 서비스: 학습한 체크포인트로 추천 점수·순위·Attention map을 계산한다.
- Gateway: 추론·Agent·카탈로그를 묶어 화면에 단일 진입점을 준다. `backend_mode=direct`면 추론을 같은 프로세스에서 호출한다.
- Agent: 추천 결과를 받아 변화 요약·후보 재정렬·영화 설명을 만든다.
- 화면: 점수, 순위 변화, Attention map, 메타데이터, Agent 설명을 같은 사례 위에서 함께 보여준다.

### Agent 설계

Agent는 추천 엔진이 아니다. 추천 점수와 후보 집합은 항상 SASRec이 만든다. Agent는 그 결과를 해석하거나, 사용자가 준 조건에 맞게 후보 순서를 다시 정리하는 계층이다.

Agent가 하는 일은 네 가지다.

- `의도 분류`: 변화 요약, 후보 재정렬, 영화 설명 요청을 구분한다.
- `변화 요약`: 수정 전후 상위 추천, 점수 차이, 순위 변화, attention 집중 지점 이동을 요약한다.
- `후보 재정렬`: SASRec이 낸 후보 집합 안에서만 순서를 바꾼다.
- `영화 설명`: 특정 추천 영화를 카탈로그 메타데이터와 시퀀스 문맥으로 설명한다.

Agent가 읽는 근거도 분리했다.

- SASRec: 추천 점수, 순위, attention 가중치
- 메타데이터: 제목, 장르, 개요, 포스터
- Agent: `attention 그림 + 점수 차이 + 순위 변화 + 시퀀스 제목 + 카탈로그 정보`

기본 서비스 흐름은 아래와 같다.

```mermaid
sequenceDiagram
    participant U as 사용자
    participant S as Streamlit 화면
    participant G as Gateway
    participant I as 추론 서비스
    participant A as Agent
    participant M as 영화 카탈로그

    U->>S: 원본·편집 시퀀스 입력
    S->>G: /compare
    G->>I: 수정 전후 추천 비교 요청
    I-->>G: 상위 추천, 순위 변화, attention
    G->>M: 제목, 장르, 포스터 조회
    M-->>G: 메타데이터 반환
    G->>A: 변화 요약·재정렬·영화 설명 요청
    A-->>G: 구조화된 응답과 추적 기록
    G-->>S: 통합 응답
    S-->>U: 표, 차트, Attention map, 설명 문장
```

각 패키지의 상세 동작은 `src/README.md`와 패키지별 README에 정리했다.

---

## 데이터: MovieLens 100K

MovieLens 100K는 GroupLens Research Project가 배포한 추천 데이터셋이다. 공식 README 기준으로 `100,000`개의 평점, `943`명의 사용자, `1,682`편의 영화로 구성되며, 각 사용자는 최소 `20`편 이상을 평가했다. 평점 척도는 `1~5`이고, 수집 기간은 `1997-09-19`부터 `1998-04-22`까지다. 사용자 인구통계 정보도 함께 제공된다.

이 프로젝트에서는 원본 ML-100K와 학습용 시퀀스 뷰를 구분한다.

- 원본 뷰: GroupLens가 배포한 원본 평점 로그
- 학습 뷰: 번호 재부여와 영화 5-core를 적용한 학습용 시퀀스

EDA에서 확인한 핵심은 아래와 같다.

- `4점`과 `5점`이 전체 평점의 `55.4%`를 차지해 긍정 편향이 분명하다.
- 상위 `10%` 영화가 전체 상호작용의 `42.7%`를 차지해 인기 편중도 뚜렷하다.
- 연속 평점 간격의 대부분이 `1일 이내`에 몰려 있어, 최근 문맥을 읽는 순차추천 모델과 잘 맞는다.
- 1990년대 영화 비중이 높아, 추천 결과에서도 1990년대 작품이 자주 상위권에 등장한다.

참고

- GroupLens MovieLens datasets: https://grouplens.org/datasets/movielens/
- MovieLens 100K README: https://files.grouplens.org/datasets/movielens/ml-100k.zip
- Harper and Konstan, 2015: https://doi.org/10.1145/2827872

---

## SASRec

SASRec은 사용자의 최근 상호작용 시퀀스를 self-attention으로 인코딩하고, 마지막 유효 토큰의 은닉 벡터로 다음 영화 점수를 계산하는 순차추천 모델이다. 이 저장소에서는 전체 영화 점수에 대한 교차엔트로피 학습, 전체 후보 순위 평가, 이미 본 영화 제외 규칙을 사용한다. 추론 시에는 Attention map도 함께 반환해서, 추천 변화와 attention 이동을 같은 화면에서 같이 볼 수 있게 했다.

모델 구조와 하이퍼파라미터는 Klenitskiy & Vasilev(2023, arXiv 2309.07602)의 SASRec baseline 설정을 따랐다. 임베딩 차원(hidden_units)만 64에서 128로 키웠다. 이 프로젝트의 목적은 SASRec 개선이 아니라 baseline의 반응 해석이다. 그래서 공개 baseline 설정을 그대로 가져왔다. 실제 설정값은 `config/dataset/ml-100k/sasrec_settings.yaml`에 있다.

<p align="center">
  <img src="docs/assets/readme/sasrec_architecture.png" alt="SASRec architecture" width="820">
</p>

Attention map을 함께 보여주는 이유는 분명하다.

- 최종 추천 단계에서 어떤 과거 아이템이 더 중요한 문맥으로 읽혔는지 바로 볼 수 있다.
- 시퀀스 편집 전후의 집중 지점 이동을 비교하면 왜 상위 추천이 흔들렸는지 설명하기 쉽다.
- 다만 attention만으로 결론을 내리지는 않고, 점수 차이와 순위 변화, 메타데이터를 함께 본다.

참고

- Kang, Wang-Cheng and McAuley, Julian. *Self-Attentive Sequential Recommendation*. ICDM 2018. https://arxiv.org/abs/1808.09781
- Klenitskiy, Anton and Vasilev, Alexey. *Turning Dross Into Gold Loss: Is BERT4Rec Really Better Than SASRec?* RecSys 2023. https://arxiv.org/abs/2309.07602

---

## 사례 화면

`사용자 196`에 `최근 6개 역순 배치` 편집을 적용한 직접 비교 결과다. 같은 사례를 시퀀스 편집·수정 전후 표·메타데이터 카드·Attention map·Agent 설명이 함께 가리킨다.

### 시퀀스 편집

| 수정 전 최근 구간                  | 수정 후 최근 구간                  |
| ---------------------------------- | ---------------------------------- |
| A Christmas Carol                  | Down by Law                        |
| The Manchurian Candidate           | Powder                             |
| Die xue shuang xiong (Killer, The) | Naked                              |
| Naked                              | Die xue shuang xiong (Killer, The) |
| Powder                             | The Manchurian Candidate           |
| Down by Law                        | A Christmas Carol                  |

### 수정 전후 Top-5

| 순위 | 수정 전                              | 수정 후             |
| ---- | ------------------------------------ | ------------------- |
| 1    | Dumb & Dumber                        | The Terminator      |
| 2    | My Life as a Dog (Mitt liv som hund) | Father of the Bride |
| 3    | The Terminator                       | The Sting           |
| 4    | Dead Man Walking                     | Rob Roy             |
| 5    | The Arrival                          | The Quest           |

### Attention 이동

<p align="center">
  <img src="docs/assets/readme/attention_demo.png" alt="Attention demo" width="760">
</p>

이 사례에서 바로 보이는 변화는 세 가지다.

- `The Terminator`가 3위에서 1위로 올라오며 점수가 `2.5400 -> 3.2610`으로 상승했다.
- 마지막 단계 attention 중심이 `Down by Law (0.242)`에서 `Naked (0.359)`로 이동했다.
- 기존 Top-5는 모두 빠지고 `Father of the Bride`, `The Sting`, `Rob Roy`, `The Quest`가 새로 들어왔다.

### 메타데이터

<p align="center">
  <img src="docs/assets/readme/metadata_demo.png" alt="Metadata demo" width="820">
</p>

포스터만 보이는 것이 아니라, 추천 상위권 영화의 장르와 개요도 같이 붙는다. 예를 들어 `The Terminator`는 `1984 / Action / Sci-Fi / Thriller`로 표시되고, Agent 설명에서도 같은 메타데이터가 근거로 다시 사용된다.

### Agent 설명

> 전체 추천 순위와 구성에 큰 변화가 생겼다. 기존 3위였던 `The Terminator`가 1위로 올라왔고, 상위권 작품 다수가 새 작품으로 교체됐다.

이 응답은 요약이 아니라 실제 서비스 응답에서 가져온 결과다.

---

## Streamlit 화면

대표 직접 비교 사례가 자동으로 로드된 Streamlit 메인 화면은 아래와 같다.

<p align="center">
  <img src="docs/assets/readme/streamlit_demo.png" alt="Streamlit demo" width="900">
</p>

preset 사례 모음도 함께 준비돼 있다.

- 시나리오 묶음 `3`개
- 대표 사용자 `9`명
- preset case `45`개

화면에서는 `직접 편집`과 `preset 사례 탐색`을 둘 다 바로 다룰 수 있다.

---

## 저장소 구조

```text
config/
  dataset/ml-100k/        # SASRec·데이터 설정 YAML

data/
  raw/                    # MovieLens 100K 원본
  metadata/               # 정리한 영화 기본 정보
  processed/              # 메타데이터 커버리지·제목 색인
  cache/metadata/tmdb/    # TMDb API 응답 캐시
  ml-100k.txt             # 학습용 상호작용 로그

src/
  data/                   # 데이터 다운로드·전처리
  models/sasrec/          # SASRec 구현
  training/               # 학습·평가·산출물 저장
  metadata/               # 영화 카탈로그·제목 색인 구축
  analysis/               # EDA·시퀀스 편집 실험·분석 자산
  services/               # 추론·Gateway·Agent 서비스
  ui/streamlit/           # 결과를 보여주는 화면
  utils/                  # 공용 로깅
  tests/                  # 단위·통합 테스트
```

각 패키지의 모듈·로직·설정 설명은 `src/README.md`와 패키지별 `README.md`에 있다.

---

## 추가 문서

- [Architecture Overview](docs/ARCHITECTURE.md)
- [Artifacts Guide](docs/ARTIFACTS.md)
