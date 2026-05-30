# `src`

SeqRec 분석 코드의 루트다. 데이터 전처리부터 SASRec 학습, 추론 서비스, Agent 해석,
화면까지 단계별로 패키지를 나눴다. 각 패키지는 입력과 출력이 분명하게 끊겨 있어, 한
단계의 산출물이 다음 단계의 입력이 된다.

## 패키지 지도

| 패키지 | 역할 | 실행 진입점 |
| --- | --- | --- |
| `data` | MovieLens·Amazon 데이터 다운로드와 학습용 시퀀스 전처리 | `src.data.download_data` |
| `models` | SASRec 모델 구현 | — |
| `training` | 학습·평가·체크포인트·추론 번들 저장 | `src.training.run_train_sasrec`, `run_evaluate_checkpoint` |
| `metadata` | MovieLens·TMDb로 영화 카탈로그와 제목 색인 구축 | `src.metadata.run_build_metadata` |
| `analysis` | 시퀀스 편집·장르 제거 실험, preset 사례 데이터 생성 | `src.analysis.run_build_preset_cases`, `run_runtime_diagnostics` |
| `services` | 추론·Gateway·Agent FastAPI 서비스 | `src.services.gateway.app` 등 |
| `ui` | 결과를 보여주는 Streamlit 화면 | `src/ui/streamlit/app.py` |
| `utils` | 공용 로깅 | — |
| `tests` | 단위·통합 테스트 | `uv run pytest` |

## 데이터 흐름

```text
data ──► training ──► 학습 산출물(체크포인트·추론 번들) ──► services(inference) ──► ui
metadata ──► 영화 카탈로그·제목 색인 ──► services(gateway·agent) ──► ui
```

`training`이 만든 체크포인트와 ID 매핑을 `services`의 추론 계층이 올려 추천을 계산하고,
`metadata`가 만든 카탈로그를 Gateway가 붙여 화면에 함께 노출한다. `analysis`는 학습 산출물을
다시 읽어 시퀀스 편집·장르 제거 실험과 preset 사례를 만든다.

## 단계별 설명

- `data`: `download_data.py`가 데이터셋을 받아 학습용 상호작용 로그로 전처리한다.
  `ml100k_pipeline.py`가 ml-100k를 번호 재부여·5-core 필터로 canonical 시퀀스로 정리한다.
- `models` / `training`: SASRec을 정의하고 학습한다. 설정은 `config/dataset/ml-100k/`에서
  로드한다. 학습이 끝나면 체크포인트, 평가 지표, 추론 번들을 저장한다.
- `metadata`: `u.item` 기본 메타에 TMDb 포스터·개요를 결합해 카탈로그와 제목 검색 색인을
  만든다. TMDb 키가 없으면 MovieLens 기본 메타만 쓴다.
- `services`: `inference`가 체크포인트로 추천 점수·순위·attention을 계산하고, `gateway`가
  추론·Agent·카탈로그를 묶어 화면에 단일 진입점을 준다. `agent`는 추천 결과를 사람이 읽는
  설명으로 바꾼다.
- `ui`: Gateway 응답을 받아 추천 변화·Attention map·메타데이터·Agent 설명을 한 화면에 그린다.

## 주요 설정

- `config/dataset/ml-100k/sasrec_settings.yaml`: SASRec 구조·학습 설정. `hidden_units 128`,
  `num_heads 1`, `num_layers 2`, `dropout 0.1`, optimizer Adam, `lr 0.001`, `num_epochs 100`.
- `config/dataset/ml-100k/data_settings.yaml`: 시퀀스 전처리 설정. `max_len 50` 등.
- `.env`: Agent provider·모델(`SEQREC_AGENT_MODEL`), TMDb 키, 서비스 URL·모드. 루트 `README.md`
  2단계 참고.

## 패키지별 문서

- [`data`](data/README.md) · [`models`](models/README.md) · [`training`](training/README.md)
- [`metadata`](metadata/README.md) · [`analysis`](analysis/README.md)
- [`services`](services/README.md) · [`ui`](ui/README.md)
- [`utils`](utils/README.md) · [`tests`](tests/README.md)
