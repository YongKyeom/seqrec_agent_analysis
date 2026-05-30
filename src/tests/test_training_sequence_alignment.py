"""학습/평가/추론 시퀀스 정렬 규약 테스트.

full-CE 학습 샘플의 우측 패딩 shift, 평가 seen-item 마스킹 기본값과 활성화 동작,
추론 입력 패딩과 attention slice가 학습 규약과 일치하는지 검증한다.
"""
from __future__ import annotations

from types import SimpleNamespace

import torch

from src.services.inference.service import InferenceService
from src.training.datasets import EvalExample, NextItemEvalDataset, SequenceTrainingDataset


def test_sequence_training_dataset_uses_right_padding_shift() -> None:
    """SASRec full-CE 학습 샘플이 최신 window 기준 우측 패딩 규약을 따르는지 검증한다.

    기대 결과: input은 한 칸 앞선 시퀀스, target은 다음 토큰 시퀀스로 우측에 0 패딩이 붙는다.

    Args:
        없음.

    Returns:
        None.

    Raises:
        AssertionError: 입력/타깃 패딩 정렬이 기대와 다를 때 발생한다.

    Side Effects:
        없음.
    """
    dataset = SequenceTrainingDataset(
        train_sequences={1: [1, 2, 3, 4]},
        max_len=5,
    )

    sample = dataset[0]

    assert len(dataset) == 1
    assert torch.equal(sample["input_ids"], torch.tensor([1, 2, 3, 0, 0], dtype=torch.long))
    assert torch.equal(sample["target_ids"], torch.tensor([2, 3, 4, 0, 0], dtype=torch.long))


def test_eval_dataset_does_not_mask_seen_items_by_default() -> None:
    """공식 baseline과 동일하게 평가 기본값이 seen-item 비마스킹인지 검증한다.

    기대 결과: 패딩 위치(0)만 마스킹되고 문맥 item은 마스킹되지 않는다.

    Args:
        없음.

    Returns:
        None.

    Raises:
        AssertionError: 기본 seen_mask가 기대와 다를 때 발생한다.

    Side Effects:
        없음.
    """
    dataset = NextItemEvalDataset(
        examples=[
            EvalExample(
                user_index=1,
                raw_user_id="101",
                context_items=[1, 2, 3],
                target_item=4,
                split_name="valid",
                step_index=0,
            )
        ],
        max_len=5,
        num_items=10,
    )

    sample = dataset[0]

    assert torch.equal(sample["input_ids"], torch.tensor([1, 2, 3, 0, 0], dtype=torch.long))
    assert bool(sample["seen_mask"][0].item()) is True
    assert bool(sample["seen_mask"][1].item()) is False
    assert bool(sample["seen_mask"][2].item()) is False
    assert bool(sample["seen_mask"][3].item()) is False
    assert bool(sample["seen_mask"][4].item()) is False


def test_eval_dataset_masks_seen_items_only_when_enabled() -> None:
    """명시적으로 활성화한 경우에만 문맥 seen item을 마스킹하는지 검증한다.

    기대 결과: `mask_seen_items=True`면 문맥 item은 마스킹되고 타깃 item은 마스킹되지 않는다.

    Args:
        없음.

    Returns:
        None.

    Raises:
        AssertionError: seen-item 마스킹 동작이 기대와 다를 때 발생한다.

    Side Effects:
        없음.
    """
    dataset = NextItemEvalDataset(
        examples=[
            EvalExample(
                user_index=1,
                raw_user_id="101",
                context_items=[1, 2, 3],
                target_item=4,
                split_name="test",
                step_index=0,
            )
        ],
        max_len=5,
        num_items=10,
        mask_seen_items=True,
    )

    sample = dataset[0]

    assert bool(sample["seen_mask"][1].item()) is True
    assert bool(sample["seen_mask"][2].item()) is True
    assert bool(sample["seen_mask"][3].item()) is True
    assert bool(sample["seen_mask"][4].item()) is False


def test_inference_service_uses_right_padding_and_top_left_attention_window() -> None:
    """추론 입력 패딩과 attention slice가 학습 규약과 동일한지 검증한다.

    기대 결과: 입력은 우측 0 패딩으로 정렬되고, attention heatmap은 실제 토큰 길이(좌상단 3x3)로 잘린다.

    Args:
        없음.

    Returns:
        None.

    Raises:
        AssertionError: 입력 텐서 또는 attention slice가 기대와 다를 때 발생한다.

    Side Effects:
        없음.
    """
    runtime = SimpleNamespace(
        model=None,
        device=torch.device("cpu"),
        data_settings=SimpleNamespace(sequence=SimpleNamespace(max_len=5)),
        checkpoint_metadata={"num_items": 10},
    )
    service = InferenceService(bundle_runtime=runtime)

    input_ids, truncated_sequence, was_truncated = service._prepare_input_ids([1, 2, 3])
    attention = torch.tensor(
        [
            [
                [
                    [0.11, 0.12, 0.13, 0.14, 0.15],
                    [0.21, 0.22, 0.23, 0.24, 0.25],
                    [0.31, 0.32, 0.33, 0.34, 0.35],
                    [0.41, 0.42, 0.43, 0.44, 0.45],
                    [0.51, 0.52, 0.53, 0.54, 0.55],
                ]
            ]
        ],
        dtype=torch.float32,
    )
    heatmap = service._build_attention_heatmap(
        source="original",
        item_sequence=truncated_sequence,
        attentions=[attention],
    )

    assert was_truncated is False
    assert torch.equal(input_ids.cpu(), torch.tensor([[1, 2, 3, 0, 0]], dtype=torch.long))
    assert heatmap.item_ids == [1, 2, 3]
    assert heatmap.weights == [
        [0.11, 0.12, 0.13],
        [0.21, 0.22, 0.23],
        [0.31, 0.32, 0.33],
    ]
