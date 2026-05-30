"""SASRec 모델 forward·예측 단위 테스트.

attention map과 점수의 shape를 함께 확인하고, 패딩 방향과 무관하게 마지막 실제 토큰
hidden state로 예측하는지 검증한다.
"""
from __future__ import annotations

import torch

from src.models.sasrec import SASRec


def test_sasrec_returns_attention_maps_and_scores() -> None:
    """forward와 predict가 attention map과 점수를 함께 반환하는지 검증한다.

    기대 결과: hidden_states·final_state·attention·score가 모두 지정한 shape로 나온다.

    Args:
        없음.

    Returns:
        None.

    Raises:
        AssertionError: 반환 텐서 shape나 attention 유무가 기대와 다를 때 발생한다.

    Side Effects:
        없음.
    """
    model = SASRec(
        num_items=20,
        max_seq_len=5,
        hidden_units=8,
        num_heads=2,
        num_layers=2,
        dropout=0.1,
        scale_embedding=True,
        norm_first=True,
    )
    inputs = torch.tensor(
        [
            [0, 1, 2, 3, 4],
            [0, 0, 5, 6, 7],
        ],
        dtype=torch.long,
    )

    encoded = model(inputs, return_attention=True)
    prediction = model.predict(inputs, return_attention=True)

    assert encoded.hidden_states.shape == (2, 5, 8)
    assert encoded.final_state.shape == (2, 8)
    assert encoded.attentions is not None
    assert len(encoded.attentions) == 2
    assert encoded.attentions[0].shape == (2, 2, 5, 5)
    assert prediction.scores.shape == (2, 21)
    assert prediction.attentions is not None


def test_sasrec_uses_last_non_padding_state_for_prediction() -> None:
    """마지막 실제 토큰 hidden state를 예측 입력으로 고르는지 검증한다.

    기대 결과: 우측 패딩 시퀀스에서 마지막 비패딩 위치(인덱스 4)의 hidden state가 선택된다.

    Args:
        없음.

    Returns:
        None.

    Raises:
        AssertionError: 선택한 hidden state가 기대 위치와 다를 때 발생한다.

    Side Effects:
        없음.
    """
    model = SASRec(
        num_items=20,
        max_seq_len=5,
        hidden_units=3,
        num_heads=1,
        num_layers=1,
        dropout=0.0,
        scale_embedding=False,
        norm_first=True,
    )
    hidden_states = torch.tensor(
        [
            [
                [10.0, 10.0, 10.0],
                [20.0, 20.0, 20.0],
                [30.0, 30.0, 30.0],
                [40.0, 40.0, 40.0],
                [50.0, 50.0, 50.0],
            ],
            [
                [11.0, 11.0, 11.0],
                [21.0, 21.0, 21.0],
                [31.0, 31.0, 31.0],
                [41.0, 41.0, 41.0],
                [51.0, 51.0, 51.0],
            ],
        ],
        dtype=torch.float32,
    )
    item_sequence = torch.tensor(
        [
            [0, 1, 2, 3, 4],
            [0, 0, 5, 6, 7],
        ],
        dtype=torch.long,
    )

    final_state = model._get_last_hidden_state(hidden_states, item_sequence)

    assert torch.equal(final_state[0], hidden_states[0, 4])
    assert torch.equal(final_state[1], hidden_states[1, 4])
