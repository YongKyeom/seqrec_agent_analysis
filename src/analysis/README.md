# `src/analysis`

학습한 SASRec을 시퀀스 편집·장르 제거 시나리오로 점검하고, 화면에서 보여줄 preset 사례
데이터를 만드는 패키지다. 학습 산출물(체크포인트·시퀀스)과 런타임 서비스를 직접 호출해
결과를 모은다.

## 주요 모듈

| 모듈 | 역할 |
| --- | --- |
| `trainable_sequences.py` | 최종 학습과 같은 필터·분할 규칙으로 학습용 시퀀스를 복원해 실험·preset의 공통 입력으로 제공한다. |
| `preset_manifest.py` | 대표 사용자를 길이 분포 기준으로 뽑아 preset 사례 생성 전 단계 manifest를 만든다. |
| `preset_cases.py` | 대표 시퀀스에 최근성·순서·장르 편집을 적용해 수정 전후 추천 비교 사례를 만든다. |
| `run_build_preset_cases.py` | preset 사례 생성 CLI 진입점. |
| `run_genre_removal_quant.py` | 장르 이력 제거 시나리오 300건 정량 실험 CLI. |
| `run_runtime_diagnostics.py` | Gateway·추론·Agent 런타임 동작 점검 CLI. |

## 핵심 로직

- preset 사례는 사용자 길이 분포(short/medium/long)와 시퀀스 편집 시나리오를 조합해 만든다.
- 장르 제거 실험은 사용자군 3종 × 100명 = 300건이다. `seed=42`로 고정하고, 시퀀스 길이의
  `quantile(0.25, 0.75)`로 그룹을 나눈다.
- 런타임 점검은 제목 검색·추천 비교·재정렬·영화 설명·preset 조회를 직접 호출해 결과를 JSON으로
  모은다.

## 진입점

| 명령 | 역할 |
| --- | --- |
| `uv run python -m src.analysis.run_build_preset_cases` | preset 사례 데이터를 생성한다. |
| `uv run python -m src.analysis.run_genre_removal_quant` | 장르 제거 시나리오 정량 실험을 실행한다. |
| `uv run python -m src.analysis.run_runtime_diagnostics` | 런타임 동작을 점검한다. |

## 의존 관계

- 사용하는 내부 패키지: `src.services.common`, `src.services.gateway`, `src.services.agent`(런타임
  호출), `src.training`(학습 산출물·시퀀스), `src.utils.logger`.
- 이 패키지를 사용하는 쪽: `src.training.pipeline`이 `build_preset_manifest`를 호출한다.
