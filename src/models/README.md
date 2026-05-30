# `src/models`

추천 모델 구현을 모은 패키지다. SASRec 모델과 forward·prediction 출력 계약을 공개한다.
입력은 사용자별 아이템 인덱스 시퀀스이고, 출력은 마지막 토큰 기준 아이템 점수다. 분석
단계가 self-attention map을 읽을 수 있도록 attention 반환 경로를 둔다.

이 프로젝트는 SASRec 개선이 목적이 아니라 baseline 해석이 목적이다. 그래서 모델 구조와
하이퍼파라미터는 Klenitskiy & Vasilev(2023, arXiv 2309.07602)의 SASRec baseline 구성을
그대로 따랐고, 임베딩 차원(`hidden_units`)만 64에서 128로 키웠다.

## 모델 forward 흐름

`SASRec.encode`(= `forward`)는 입력 시퀀스를 받아 다음 순서로 인코딩한다.

1. item 임베딩과 position 임베딩을 더한다. `scale_embedding`이 켜져 있으면 item 임베딩에
   `sqrt(hidden_units)`를 곱한다.
2. causal 마스크와 padding 마스크를 결합한다. 각 위치는 자기 자신과 그 앞의 비-padding
   토큰만 본다.
3. Transformer 블록(self-attention + point-wise FFN)을 `num_layers`번 통과한다.
4. LayerNorm 뒤 마지막 유효 토큰의 hidden state를 뽑는다.

`predict`는 이 마지막 상태와 아이템 임베딩의 내적으로 점수를 낸다. 후보를 주면 후보만,
주지 않으면 전체 vocabulary 점수를 계산한다.

## 주요 모듈

| 모듈 | 핵심 동작 |
| --- | --- |
| `sasrec/model.py` | item·position 임베딩, causal+padding 마스크, Transformer 블록으로 SASRec을 구성한다. 마지막 토큰 기준 점수와 레이어별 attention map을 반환한다. |

## 공개 객체

| 이름 | 역할 |
| --- | --- |
| `SASRec` | 시퀀스를 인코딩하고 마지막 토큰 기준 아이템 점수를 계산하는 모델. attention map 반환 경로를 둔다. |
| `SASRecForwardOutput` | 인코더 출력 계약. hidden state, 마지막 상태, 레이어별 attention map을 담는다. |
| `SASRecPredictionOutput` | 점수 계산 출력 계약. 점수, 마지막 상태, attention map을 담는다. |

## 핵심 로직

- **마스크 결합(`_build_attn_mask`)**: 상삼각 causal 마스크(미래 위치)와 key-padding 마스크
  (id `0` 위치)를 `-1e9`로 합친다. 출력 shape는 `(batch * num_heads, seq_len, seq_len)`이다.
- **마지막 상태 추출(`_get_last_hidden_state`)**: padding이 아닌 마지막 위치의 hidden state를
  뽑는다. 점수는 이 상태 기준으로 계산한다.
- **점수 계산(`predict`)**: 후보를 주면 `(batch, num_candidates)`, 주지 않으면 item 임베딩
  전치와의 내적으로 `(batch, num_items + 1)` 점수를 낸다.
- **임베딩 정규화(`embedding_l2`)**: 입력 시퀀스 임베딩의 L2 penalty를 계산한다. 학습 단계의
  `l2_emb`가 0보다 클 때 쓴다.

## 텐서 shape

| 항목 | shape | 비고 |
| --- | --- | --- |
| 입력 시퀀스 | `(batch, seq_len)` | `0`은 padding. |
| hidden state | `(batch, seq_len, hidden_units)` | `forward`/`encode` 출력. |
| 마지막 상태 | `(batch, hidden_units)` | `final_state`. |
| attention map | `(batch, num_heads, seq_len, seq_len)` | 레이어별 목록 또는 `None`. |
| 점수(전체) | `(batch, num_items + 1)` | `candidates=None`일 때. |
| 점수(후보) | `(batch, num_candidates)` | `candidates`를 줄 때. |

`forward`(= `encode`)는 점수가 아니라 `SASRecForwardOutput`(hidden state·마지막 상태·
attention)을 반환한다. 점수는 `predict`가 `SASRecPredictionOutput`으로 반환한다.

## 하이퍼파라미터

값은 `config/dataset/ml-100k/sasrec_settings.yaml`에서 로드된다.

| 항목 | 값 |
| --- | --- |
| `hidden_units` | 128 |
| `num_heads` | 1 |
| `num_layers` | 2 |
| `dropout` | 0.1 |
| `max_len` | 50 |
| `scale_embedding` | true |
| `norm_first` | true |

## 의존 관계

- 사용하는 내부 패키지: 없음. PyTorch에만 의존한다.
- 이 패키지를 사용하는 쪽: `src.training.pipeline`,
  `src.training.run_evaluate_checkpoint`, `src.services.common.bundle`, `src.tests`.
