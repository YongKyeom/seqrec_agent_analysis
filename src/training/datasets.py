"""canonical 시퀀스를 학습/검증/테스트로 분할하고 PyTorch Dataset으로 감싼다.

k-core 필터와 item 재인덱싱을 적용한 뒤 split을 만들고, SASRec full-CE 학습용과
full-ranking 평가용 Dataset을 제공한다. 0은 padding ID로 둔다.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import floor

import torch
from torch import Tensor
from torch.utils.data import Dataset

from src.data.ml100k_pipeline import PreparedML100KDataset, UserSequence


@dataclass(frozen=True)
class UserSplitSummary:
    """사용자별 split 요약."""

    user_index: int
    raw_user_id: str
    train_items: list[int]
    valid_items: list[int]
    test_items: list[int]
    full_items: list[int]
    train_timestamps: list[int]
    valid_timestamps: list[int]
    test_timestamps: list[int]


@dataclass(frozen=True)
class EvalExample:
    """평가용 next-item 예제."""

    user_index: int
    raw_user_id: str
    context_items: list[int]
    target_item: int
    split_name: str
    step_index: int


@dataclass(frozen=True)
class PreparedSequenceData:
    """학습/평가용 분할 결과."""

    train_sequences: dict[int, list[int]]
    valid_examples: list[EvalExample]
    test_examples: list[EvalExample]
    split_summaries: dict[int, UserSplitSummary]
    raw_user_to_index: dict[str, int]
    user_index_to_raw: dict[int, str]
    raw_item_to_index: dict[str, int]
    item_index_to_raw: dict[int, str]
    num_users: int
    num_items: int


class SequenceTrainingDataset(Dataset[dict[str, Tensor]]):
    """SASRec full-CE 학습용 최신-window dataset."""

    def __init__(self, *, train_sequences: dict[int, list[int]], max_len: int) -> None:
        """학습 데이터셋을 초기화한다.

        Args:
            train_sequences: 사용자별 학습 시퀀스.
            max_len: 최대 시퀀스 길이.

        Returns:
            None.

        Raises:
            없음.

        Side Effects:
            prefix/target 샘플 텐서를 메모리에 구성한다.
        """
        self.max_len = max_len
        self.train_sequences = train_sequences
        self.user_indices = [user_index for user_index in sorted(train_sequences) if len(train_sequences[user_index]) >= 2]

    def __len__(self) -> int:
        """데이터셋 길이를 반환한다.

        Args:
            없음.

        Returns:
            int: 데이터셋 길이.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        return len(self.user_indices)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        """학습 샘플을 반환한다.

        Args:
            index: 샘플 인덱스.

        Returns:
            dict[str, Tensor]: `input_ids`, `target_ids`, `user_index`를 담은 샘플.

        Raises:
            IndexError: 인덱스가 범위를 벗어날 때 발생한다.

        Side Effects:
            없음.
        """
        user_index = self.user_indices[index]
        items = self.train_sequences[user_index]

        # 공식 baseline과 동일하게 사용자당 최신 (max_len + 1) window 1개만 사용한다.
        window = items[-(self.max_len + 1) :]
        input_ids = _pad_sequence_right(window[:-1], max_len=self.max_len)
        target_ids = _pad_sequence_right(window[1:], max_len=self.max_len)
        return {
            "user_index": torch.tensor(user_index, dtype=torch.long),
            "input_ids": input_ids,
            "target_ids": target_ids,
        }


class NextItemEvalDataset(Dataset[dict[str, Tensor | str]]):
    """SASRec full-ranking 평가용 dataset."""

    def __init__(
        self,
        *,
        examples: list[EvalExample],
        max_len: int,
        num_items: int,
        mask_seen_items: bool = False,
    ) -> None:
        """평가 데이터셋을 초기화한다.

        Args:
            examples: 평가 예제 목록.
            max_len: 최대 시퀀스 길이.
            num_items: 패딩 제외 아이템 수.
            mask_seen_items: True면 평가 시 문맥에 포함된 seen item을 마스킹한다.

        Returns:
            None.

        Raises:
            없음.

        Side Effects:
            평가용 텐서를 메모리에 구성한다.
        """
        self.examples = examples
        self.max_len = max_len
        self.num_items = num_items
        self.mask_seen_items = mask_seen_items

    def __len__(self) -> int:
        """데이터셋 길이를 반환한다.

        Args:
            없음.

        Returns:
            int: 데이터셋 길이.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, Tensor | str]:
        """평가 샘플을 반환한다.

        Args:
            index: 샘플 인덱스.

        Returns:
            dict[str, Tensor | str]: context, target, seen_mask 등을 담은 샘플.

        Raises:
            IndexError: 인덱스가 범위를 벗어날 때 발생한다.

        Side Effects:
            없음.
        """
        example = self.examples[index]
        input_ids = _pad_sequence_right(example.context_items, max_len=self.max_len)
        seen_mask = torch.zeros(self.num_items + 1, dtype=torch.bool)
        if self.mask_seen_items and example.context_items:
            seen_mask[torch.tensor(example.context_items, dtype=torch.long)] = True
        seen_mask[0] = True
        seen_mask[example.target_item] = False

        return {
            "user_index": torch.tensor(example.user_index, dtype=torch.long),
            "input_ids": input_ids,
            "target_item": torch.tensor(example.target_item, dtype=torch.long),
            "seen_mask": seen_mask,
            "split_name": example.split_name,
            "raw_user_id": example.raw_user_id,
            "step_index": torch.tensor(example.step_index, dtype=torch.long),
        }


def _pad_sequence_right(sequence: list[int], *, max_len: int) -> Tensor:
    """우측 패딩(좌측 정렬)으로 시퀀스를 고정 길이로 맞춘다.

    Args:
        sequence: 원본 시퀀스.
        max_len: 패딩 후 길이.

    Returns:
        Tensor: `(max_len,)` 길이의 long tensor.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    padded = torch.zeros(max_len, dtype=torch.long)
    clipped = sequence[-max_len:]
    if clipped:
        padded[: len(clipped)] = torch.tensor(clipped, dtype=torch.long)
    return padded


def _apply_k_core_filter_with_timestamps(
    sequences: dict[int, list[int]],
    timestamps: dict[int, list[int]],
    *,
    min_user_interactions: int,
    min_item_interactions: int,
) -> tuple[dict[int, list[int]], dict[int, list[int]]]:
    """사용자/아이템 최소 상호작용 수를 만족하도록 시퀀스를 반복 필터링한다.

    Args:
        sequences: 사용자별 raw item index 시퀀스.
        timestamps: 사용자별 timestamp 시퀀스.
        min_user_interactions: 사용자 최소 상호작용 수.
        min_item_interactions: 아이템 최소 상호작용 수.

    Returns:
        tuple[dict[int, list[int]], dict[int, list[int]]]: 필터 후 시퀀스와 timestamp 사전.

    Raises:
        ValueError: 필터 결과가 비어 있을 때 발생한다.

    Side Effects:
        없음.
    """
    filtered_sequences = {user_index: list(items) for user_index, items in sequences.items()}
    filtered_timestamps = {user_index: list(timestamps.get(user_index, [])) for user_index in sequences}

    while True:
        user_counts = {
            user_index: len(items)
            for user_index, items in filtered_sequences.items()
        }
        item_counts = Counter(item_id for items in filtered_sequences.values() for item_id in items)

        next_sequences: dict[int, list[int]] = {}
        next_timestamps: dict[int, list[int]] = {}
        for user_index, items in filtered_sequences.items():
            if user_counts[user_index] < min_user_interactions:
                continue

            kept_items: list[int] = []
            kept_timestamps: list[int] = []
            for item_id, timestamp in zip(items, filtered_timestamps[user_index], strict=True):
                if item_counts[item_id] >= min_item_interactions:
                    kept_items.append(item_id)
                    kept_timestamps.append(timestamp)

            if len(kept_items) >= min_user_interactions:
                next_sequences[user_index] = kept_items
                next_timestamps[user_index] = kept_timestamps

        if next_sequences == filtered_sequences:
            break
        filtered_sequences = next_sequences
        filtered_timestamps = next_timestamps

    if not filtered_sequences:
        raise ValueError("학습용 k-core 필터 결과가 비어 있습니다.")

    return filtered_sequences, filtered_timestamps


def _fallback_ratio_split_length(total_length: int, ratio: tuple[int, int, int]) -> tuple[int, int]:
    """index 기반 fallback split 경계를 계산한다.

    Args:
        total_length: 전체 시퀀스 길이.
        ratio: `(train, valid, test)` 비율.

    Returns:
        tuple[int, int]: `(train_end, valid_end)` 인덱스 경계.

    Raises:
        ValueError: 시퀀스 길이가 3 미만일 때 발생한다.

    Side Effects:
        없음.
    """
    if total_length < 3:
        raise ValueError("ratio split은 최소 3개 이상의 상호작용이 필요합니다.")

    ratio_sum = sum(ratio)
    train_end = floor(total_length * ratio[0] / ratio_sum)
    valid_end = floor(total_length * (ratio[0] + ratio[1]) / ratio_sum)

    train_end = max(1, min(train_end, total_length - 2))
    valid_end = max(train_end + 1, min(valid_end, total_length - 1))
    return train_end, valid_end


def _split_ratio_time(
    sequence: UserSequence,
    ratio: tuple[int, int, int],
) -> tuple[list[int], list[int], list[int], list[int], list[int], list[int]]:
    """timestamp 기준 ratio_time split을 수행한다.

    Args:
        sequence: 사용자 전체 시퀀스.
        ratio: `(train, valid, test)` 비율.

    Returns:
        tuple[list[int], list[int], list[int], list[int], list[int], list[int]]:
            train/valid/test 아이템과 timestamp 목록.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    total_ratio = float(sum(ratio))
    ratio_train = float(ratio[0]) / total_ratio
    ratio_valid = float(ratio[1]) / total_ratio

    timestamps = torch.tensor(sequence.timestamps, dtype=torch.float32)
    valid_pivot = float(torch.quantile(timestamps, ratio_train).item())
    test_pivot = float(torch.quantile(timestamps, ratio_train + ratio_valid).item())

    train_items: list[int] = []
    valid_items: list[int] = []
    test_items: list[int] = []
    train_timestamps: list[int] = []
    valid_timestamps: list[int] = []
    test_timestamps: list[int] = []

    for item_id, timestamp in zip(sequence.item_indices, sequence.timestamps, strict=True):
        if timestamp < valid_pivot:
            train_items.append(item_id)
            train_timestamps.append(timestamp)
        elif timestamp < test_pivot:
            valid_items.append(item_id)
            valid_timestamps.append(timestamp)
        else:
            test_items.append(item_id)
            test_timestamps.append(timestamp)

    # 동일 timestamp가 pivot에 몰리는 경우 segment가 비는 상황이 있어 index split으로 보정한다.
    if not train_items or not valid_items or not test_items:
        train_end, valid_end = _fallback_ratio_split_length(len(sequence.item_indices), ratio)
        train_items = sequence.item_indices[:train_end]
        valid_items = sequence.item_indices[train_end:valid_end]
        test_items = sequence.item_indices[valid_end:]
        train_timestamps = sequence.timestamps[:train_end]
        valid_timestamps = sequence.timestamps[train_end:valid_end]
        test_timestamps = sequence.timestamps[valid_end:]

    return train_items, valid_items, test_items, train_timestamps, valid_timestamps, test_timestamps


def _split_ratio_index(
    sequence: UserSequence,
    ratio: tuple[int, int, int],
) -> tuple[list[int], list[int], list[int], list[int], list[int], list[int]]:
    """순서 기반 ratio split을 수행한다.

    Args:
        sequence: 사용자 전체 시퀀스.
        ratio: `(train, valid, test)` 비율.

    Returns:
        tuple[list[int], list[int], list[int], list[int], list[int], list[int]]:
            train/valid/test 아이템과 timestamp 목록.

    Raises:
        ValueError: 시퀀스 길이가 3 미만일 때 발생한다.

    Side Effects:
        없음.
    """
    total_length = len(sequence.item_indices)
    total_ratio = float(sum(ratio))
    ratio_valid = float(ratio[1]) / total_ratio
    ratio_test = float(ratio[2]) / total_ratio

    valid_length = max(1, int(round(total_length * ratio_valid)))
    test_length = max(1, int(round(total_length * ratio_test)))
    train_length = total_length - valid_length - test_length
    if train_length < 1:
        raise ValueError("ratio split 이후 train 길이가 1 미만입니다.")

    train_end = train_length
    valid_end = train_length + valid_length
    return (
        sequence.item_indices[:train_end],
        sequence.item_indices[train_end:valid_end],
        sequence.item_indices[valid_end:],
        sequence.timestamps[:train_end],
        sequence.timestamps[train_end:valid_end],
        sequence.timestamps[valid_end:],
    )


def _build_filtered_prepared_sequences(
    prepared_dataset: PreparedML100KDataset,
    *,
    min_user_interactions: int,
    min_item_interactions: int,
) -> tuple[dict[int, UserSequence], dict[str, int], dict[int, str], dict[str, int], dict[int, str]]:
    """raw canonical 시퀀스에 학습용 k-core 필터와 item 재인덱싱을 적용한다.

    Args:
        prepared_dataset: raw canonical 기준 MovieLens 100K 결과.
        min_user_interactions: 사용자 최소 상호작용 수.
        min_item_interactions: 아이템 최소 상호작용 수.

    Returns:
        tuple[dict[int, UserSequence], dict[str, int], dict[int, str], dict[str, int], dict[int, str]]:
            필터 후 사용자 시퀀스와 user/item ID 양방향 매핑.

    Raises:
        ValueError: 필터 결과가 비어 있을 때 발생한다.

    Side Effects:
        없음.
    """
    raw_sequences = {
        user_index: list(sequence.item_indices)
        for user_index, sequence in prepared_dataset.user_sequences.items()
    }
    raw_timestamps = {
        user_index: list(sequence.timestamps)
        for user_index, sequence in prepared_dataset.user_sequences.items()
    }

    filtered_sequences, filtered_timestamps = _apply_k_core_filter_with_timestamps(
        raw_sequences,
        raw_timestamps,
        min_user_interactions=min_user_interactions,
        min_item_interactions=min_item_interactions,
    )
    if not filtered_sequences:
        raise ValueError("학습용 필터 적용 후 사용자 시퀀스가 비어 있습니다.")

    unique_item_ids = sorted({item_id for items in filtered_sequences.values() for item_id in items})
    item_mapping = {raw_item_index: filtered_index for filtered_index, raw_item_index in enumerate(unique_item_ids, start=1)}
    item_index_to_raw = {
        filtered_index: prepared_dataset.item_index_to_raw[raw_item_index]
        for raw_item_index, filtered_index in item_mapping.items()
    }
    raw_item_to_index = {raw_item_id: filtered_index for filtered_index, raw_item_id in item_index_to_raw.items()}

    user_index_to_raw = {
        user_index: prepared_dataset.user_sequences[user_index].raw_user_id
        for user_index in sorted(filtered_sequences)
    }
    raw_user_to_index = {raw_user_id: user_index for user_index, raw_user_id in user_index_to_raw.items()}

    filtered_user_sequences: dict[int, UserSequence] = {}
    for user_index in sorted(filtered_sequences):
        raw_sequence = prepared_dataset.user_sequences[user_index]
        filtered_item_indices = filtered_sequences[user_index]
        remapped_item_indices = [item_mapping[item_id] for item_id in filtered_item_indices]
        filtered_user_sequences[user_index] = UserSequence(
            user_index=user_index,
            raw_user_id=raw_sequence.raw_user_id,
            item_indices=remapped_item_indices,
            raw_item_ids=[prepared_dataset.item_index_to_raw[item_id] for item_id in filtered_item_indices],
            timestamps=list(filtered_timestamps[user_index]),
        )

    return filtered_user_sequences, raw_user_to_index, user_index_to_raw, raw_item_to_index, item_index_to_raw


def build_sequence_splits(
    prepared_dataset: PreparedML100KDataset,
    *,
    split_strategy: str,
    ratio: tuple[int, int, int],
    min_interactions: int,
    min_item_interactions: int,
) -> PreparedSequenceData:
    """정규화된 시퀀스를 학습/검증/테스트 세트로 분할한다.

    Args:
        prepared_dataset: raw canonical 기준 MovieLens 100K 결과.
        split_strategy: `ratio_time`, `ratio`, `leave_one_out` 중 하나.
        ratio: `(train, valid, test)` 비율.
        min_interactions: split 대상 사용자 최소 길이.
        min_item_interactions: split 전 적용할 아이템 최소 상호작용 수.

    Returns:
        PreparedSequenceData: 학습/평가용 분할 결과.

    Raises:
        ValueError: 지원하지 않는 split 전략일 때 발생한다.

    Side Effects:
        없음.
    """
    train_sequences: dict[int, list[int]] = {}
    valid_examples: list[EvalExample] = []
    test_examples: list[EvalExample] = []
    split_summaries: dict[int, UserSplitSummary] = {}

    strategy = split_strategy.lower()
    if strategy not in {"ratio_time", "ratio", "leave_one_out"}:
        raise ValueError(f"지원하지 않는 split 전략입니다: {split_strategy}")

    (
        filtered_user_sequences,
        raw_user_to_index,
        user_index_to_raw,
        raw_item_to_index,
        item_index_to_raw,
    ) = _build_filtered_prepared_sequences(
        prepared_dataset,
        min_user_interactions=min_interactions,
        min_item_interactions=min_item_interactions,
    )

    for user_index, sequence in filtered_user_sequences.items():
        if len(sequence.item_indices) < min_interactions:
            continue

        if strategy == "leave_one_out":
            train_items = sequence.item_indices[:-2]
            valid_items = [sequence.item_indices[-2]]
            test_items = [sequence.item_indices[-1]]
            train_timestamps = sequence.timestamps[:-2]
            valid_timestamps = [sequence.timestamps[-2]]
            test_timestamps = [sequence.timestamps[-1]]
        elif strategy == "ratio_time":
            train_items, valid_items, test_items, train_timestamps, valid_timestamps, test_timestamps = _split_ratio_time(sequence, ratio)
        else:
            train_items, valid_items, test_items, train_timestamps, valid_timestamps, test_timestamps = _split_ratio_index(sequence, ratio)

        if not train_items or not valid_items or not test_items:
            continue

        train_sequences[user_index] = list(train_items)
        split_summaries[user_index] = UserSplitSummary(
            user_index=user_index,
            raw_user_id=sequence.raw_user_id,
            train_items=list(train_items),
            valid_items=list(valid_items),
            test_items=list(test_items),
            full_items=list(sequence.item_indices),
            train_timestamps=list(train_timestamps),
            valid_timestamps=list(valid_timestamps),
            test_timestamps=list(test_timestamps),
        )

        history = list(train_items)
        for step_index, target_item in enumerate(valid_items):
            valid_examples.append(
                EvalExample(
                    user_index=user_index,
                    raw_user_id=sequence.raw_user_id,
                    context_items=list(history),
                    target_item=target_item,
                    split_name="valid",
                    step_index=step_index,
                )
            )
            history.append(target_item)

        for step_index, target_item in enumerate(test_items):
            test_examples.append(
                EvalExample(
                    user_index=user_index,
                    raw_user_id=sequence.raw_user_id,
                    context_items=list(history),
                    target_item=target_item,
                    split_name="test",
                    step_index=step_index,
                )
            )
            history.append(target_item)

    return PreparedSequenceData(
        train_sequences=train_sequences,
        valid_examples=valid_examples,
        test_examples=test_examples,
        split_summaries=split_summaries,
        raw_user_to_index=raw_user_to_index,
        user_index_to_raw=user_index_to_raw,
        raw_item_to_index=raw_item_to_index,
        item_index_to_raw=item_index_to_raw,
        num_users=len(split_summaries),
        num_items=len(item_index_to_raw),
    )
