# config/dataset — 데이터셋별 설정

데이터셋마다 폴더 하나를 두고, 그 안에 데이터 공통 프로토콜 1개와 모델 설정 1개를 둔다.
설정 분리·로드 규칙은 상위 [`config/README.md`](../README.md)를 먼저 참고한다.

## 1. 디렉터리 구조

```
config/dataset/
└── ml-100k/
    ├── data_settings.yaml      # 데이터 공통 프로토콜 (split·평가·loader 등)
    └── sasrec_settings.yaml    # SASRec 모델·학습 설정 (model·optimization·scheduler)
```

- 파일 명명: 공통 프로토콜은 `data_settings.yaml`, 모델은 `<model>_settings.yaml`.
- 학습 진입점은 `config/dataset/<dataset>/data_settings.yaml`과 `sasrec_settings.yaml`을 각각
  로드한다. 둘 중 하나라도 없으면 로드 단계에서 `FileNotFoundError`가 난다.

## 2. 현재 구성

| 데이터셋 | 출처 | 설정 파일 |
| --- | --- | --- |
| `ml-100k` | MovieLens 100K (GroupLens) | `data_settings.yaml`, `sasrec_settings.yaml` |

## 3. 새 데이터셋 추가

1. `config/dataset/<new_dataset>/` 폴더를 만든다.
2. 기존 `data_settings.yaml`을 복사해 `dataset`·`path`·`loader`를 조정한다.
3. `sasrec_settings.yaml`을 복사해 모델 하이퍼파라미터를 조정한다.
4. 원본 데이터 다운로드·전처리는 `src/data/download_data.py`의 dataset 목록에 맞춘다.
