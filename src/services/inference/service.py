"""SASRec inference 서비스 로직.

bundle 런타임을 받아 시퀀스를 padded tensor로 만들고, seen item을 마스킹해 Top-K 추천을 뽑는다.
마지막 레이어 self-attention을 heatmap으로 변환하고, before/after 추천의 순위 변화를 계산한다.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor

from src.services.common.bundle import BundleRuntime
from src.services.common.contracts import (
    AttentionHeatmap,
    InferenceCompareRequest,
    InferenceCompareResponse,
    InferenceRecommendationItem,
    InferenceRecommendRequest,
    InferenceRecommendResponse,
    ItemRankChange,
)


class InferenceService:
    """SASRec inference bundle을 이용해 추천과 시퀀스 비교를 수행한다."""

    def __init__(self, *, bundle_runtime: BundleRuntime) -> None:
        """InferenceService를 초기화한다.

        Args:
            bundle_runtime: 로드된 inference bundle 런타임 객체.

        Returns:
            None.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        self.bundle_runtime = bundle_runtime
        self.model = bundle_runtime.model
        self.device = bundle_runtime.device
        self.max_seq_len = bundle_runtime.data_settings.sequence.max_len
        self.num_items = int(bundle_runtime.checkpoint_metadata["num_items"])

    def _validate_sequence(self, sequence: list[int]) -> None:
        """입력 시퀀스 유효성을 검증한다.

        Args:
            sequence: 내부 item id 시퀀스.

        Returns:
            None.

        Raises:
            ValueError: 시퀀스가 비었거나 범위를 벗어나는 item id가 있을 때 발생한다.

        Side Effects:
            없음.
        """
        if not sequence:
            raise ValueError("시퀀스가 비어 있습니다.")
        invalid_items = [item_id for item_id in sequence if item_id <= 0 or item_id > self.num_items]
        if invalid_items:
            raise ValueError(f"유효하지 않은 item id가 포함돼 있습니다: {invalid_items[:10]}")

    def _prepare_input_ids(self, sequence: list[int]) -> tuple[Tensor, list[int], bool]:
        """모델 입력용 padded tensor를 구성한다.

        Args:
            sequence: 내부 item id 시퀀스.

        Returns:
            tuple[Tensor, list[int], bool]: padded tensor, 잘린 시퀀스, truncation 여부.

        Raises:
            ValueError: 시퀀스가 비어 있을 때 발생한다.

        Side Effects:
            없음.
        """
        self._validate_sequence(sequence)
        # max_seq_len을 넘으면 최근 항목 위주로 뒤에서 자른다.
        truncated_sequence = sequence[-self.max_seq_len :]
        was_truncated = len(sequence) > self.max_seq_len

        # 0으로 채운 길이 고정 텐서를 만들고 앞쪽부터 시퀀스를 채운다(뒤쪽은 pad로 남음).
        input_ids = torch.zeros((1, self.max_seq_len), dtype=torch.long, device=self.device)
        clipped_tensor = torch.tensor(truncated_sequence, dtype=torch.long, device=self.device)
        input_ids[0, : len(truncated_sequence)] = clipped_tensor
        return input_ids, truncated_sequence, was_truncated

    def _mask_seen_items(self, scores: Tensor, sequence: list[int]) -> Tensor:
        """이미 본 아이템과 pad score를 마스킹한다.

        Args:
            scores: `(num_items + 1,)` 점수 벡터.
            sequence: 현재 문맥 시퀀스.

        Returns:
            Tensor: seen item이 `-inf`로 마스킹된 점수 벡터.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        masked_scores = scores.clone()
        # index 0은 pad token이라 추천 후보에서 제외한다.
        masked_scores[0] = float("-inf")
        # 이미 본 아이템은 다시 추천하지 않도록 -inf로 막는다. 중복 제거 후 한 번에 인덱싱한다.
        unique_seen = torch.tensor(sorted(set(sequence)), dtype=torch.long, device=masked_scores.device)
        masked_scores[unique_seen] = float("-inf")
        return masked_scores

    def _build_recommendation_items(self, scores: Tensor, *, top_k: int) -> list[InferenceRecommendationItem]:
        """점수 벡터에서 Top-K 추천 아이템을 만든다.

        Args:
            scores: `(num_items + 1,)` 점수 벡터.
            top_k: 반환할 추천 개수.

        Returns:
            list[InferenceRecommendationItem]: 순위별 추천 아이템 목록.

        Raises:
            ValueError: 추천 가능한 아이템이 없을 때 발생한다.

        Side Effects:
            없음.
        """
        valid_mask = torch.isfinite(scores)
        available_count = int(valid_mask.sum().item())
        if available_count <= 0:
            raise ValueError("추천 가능한 후보가 남아 있지 않습니다.")

        effective_top_k = min(top_k, available_count)
        top_scores, top_indices = torch.topk(scores, k=effective_top_k)
        return [
            InferenceRecommendationItem(
                rank=rank,
                internal_item_id=int(item_id.item()),
                score=round(float(score.item()), 6),
            )
            for rank, (item_id, score) in enumerate(zip(top_indices, top_scores, strict=True), start=1)
        ]

    def _build_attention_heatmap(
        self,
        *,
        source: str,
        item_sequence: list[int],
        attentions: list[Tensor] | None,
    ) -> AttentionHeatmap:
        """마지막 레이어 attention을 UI용 heatmap으로 변환한다.

        Args:
            source: `original` 또는 `edited`.
            item_sequence: 실제 입력 시퀀스.
            attentions: 레이어별 attention 목록.

        Returns:
            AttentionHeatmap: UI용 attention heatmap.

        Raises:
            RuntimeError: attention이 비어 있을 때 발생한다.

        Side Effects:
            없음.
        """
        if not attentions:
            raise RuntimeError("attention map이 비어 있습니다.")

        active_length = len(item_sequence)
        # 마지막 레이어만 쓰고, head 축(dim=0)을 평균내 head 하나짜리 (seq, seq) 행렬로 만든다.
        last_layer_attention = attentions[-1].squeeze(0).mean(dim=0)
        # pad 위치를 빼고 실제 입력 길이만큼만 잘라 UI에 노출한다.
        active_attention = last_layer_attention[:active_length, :active_length]
        weights = [
            [round(float(value), 6) for value in row]
            for row in active_attention.detach().cpu().tolist()
        ]
        return AttentionHeatmap(
            source="original" if source == "original" else "edited",
            item_ids=item_sequence,
            weights=weights,
        )

    def _predict_sequence(
        self,
        *,
        source: str,
        sequence: list[int],
        top_k: int,
    ) -> dict[str, Any]:
        """단일 시퀀스에 대한 추천과 attention을 계산한다.

        Args:
            source: `original` 또는 `edited`.
            sequence: 내부 item id 시퀀스.
            top_k: 반환할 추천 개수.

        Returns:
            dict[str, Any]: 추천, attention, truncation 정보를 담은 결과.

        Raises:
            ValueError: 시퀀스가 비어 있거나 유효하지 않을 때 발생한다.
            RuntimeError: attention 생성이 실패할 때 발생한다.

        Side Effects:
            없음.
        """
        input_ids, truncated_sequence, was_truncated = self._prepare_input_ids(sequence)
        with torch.inference_mode():
            prediction = self.model.predict(input_ids, return_attention=True)

        score_vector = prediction.scores.squeeze(0)
        masked_scores = self._mask_seen_items(score_vector, truncated_sequence)
        recommendations = self._build_recommendation_items(masked_scores, top_k=top_k)
        attention = self._build_attention_heatmap(
            source=source,
            item_sequence=truncated_sequence,
            attentions=prediction.attentions,
        )
        return {
            "sequence": truncated_sequence,
            "truncated": was_truncated,
            "recommendations": recommendations,
            "attention": attention,
        }

    def _build_rank_changes(
        self,
        *,
        before_items: list[InferenceRecommendationItem],
        after_items: list[InferenceRecommendationItem],
    ) -> list[ItemRankChange]:
        """before/after 추천 결과의 순위 변화를 계산한다.

        Args:
            before_items: 수정 전 추천 목록.
            after_items: 수정 후 추천 목록.

        Returns:
            list[ItemRankChange]: union 기준 순위 변화 목록.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        before_ranks = {item.internal_item_id: item.rank for item in before_items}
        after_ranks = {item.internal_item_id: item.rank for item in after_items}
        # before·after 양쪽에 등장한 모든 아이템을 등장 순서 보존하며 합친다.
        all_item_ids = list(dict.fromkeys([*before_ranks.keys(), *after_ranks.keys()]))
        changes: list[ItemRankChange] = []

        for item_id in all_item_ids:
            before_rank = before_ranks.get(item_id)
            after_rank = after_ranks.get(item_id)

            # after에만 있으면 신규 진입, before에만 있으면 이탈. 둘 다 rank가 없어 delta는 계산하지 않는다.
            if before_rank is None and after_rank is not None:
                movement = "new"
                delta = None
            elif before_rank is not None and after_rank is None:
                movement = "dropped"
                delta = None
            else:
                # delta>0이면 순위가 위로(숫자가 작아짐), <0이면 아래로 이동한 것으로 본다.
                delta = before_rank - after_rank if before_rank is not None and after_rank is not None else None
                if delta is None or delta == 0:
                    movement = "same"
                elif delta > 0:
                    movement = "up"
                else:
                    movement = "down"

            changes.append(
                ItemRankChange(
                    internal_item_id=item_id,
                    before_rank=before_rank,
                    after_rank=after_rank,
                    delta=delta,
                    movement=movement,
                )
            )

        # after_rank 우선 정렬. rank가 없는 이탈 아이템은 math.inf로 밀어 맨 뒤로 보낸다.
        changes.sort(
            key=lambda item: (
                item.after_rank if item.after_rank is not None else math.inf,
                item.before_rank if item.before_rank is not None else math.inf,
                item.internal_item_id,
            )
        )
        return changes

    def recommend(self, request: InferenceRecommendRequest) -> InferenceRecommendResponse:
        """단일 시퀀스에 대한 추천을 계산한다.

        Args:
            request: recommend 요청 모델.

        Returns:
            InferenceRecommendResponse: 추천 결과.

        Raises:
            ValueError: 시퀀스 검증이 실패할 때 발생한다.
            RuntimeError: attention 계산이 실패할 때 발생한다.

        Side Effects:
            없음.
        """
        result = self._predict_sequence(
            source="edited",
            sequence=request.sequence,
            top_k=request.top_k,
        )
        return InferenceRecommendResponse(
            sequence=result["sequence"],
            top_k=request.top_k,
            truncated=result["truncated"],
            recommendations=result["recommendations"],
            attention=result["attention"],
        )

    def compare(self, request: InferenceCompareRequest) -> InferenceCompareResponse:
        """원본/수정 시퀀스 비교 결과를 계산한다.

        Args:
            request: compare 요청 모델.

        Returns:
            InferenceCompareResponse: 추천 변화와 attention을 담은 비교 결과.

        Raises:
            ValueError: 입력 시퀀스 검증이 실패할 때 발생한다.
            RuntimeError: attention 계산이 실패할 때 발생한다.

        Side Effects:
            없음.
        """
        before_result = self._predict_sequence(
            source="original",
            sequence=request.original_sequence,
            top_k=request.top_k,
        )
        after_result = self._predict_sequence(
            source="edited",
            sequence=request.edited_sequence,
            top_k=request.top_k,
        )

        return InferenceCompareResponse(
            original_sequence=before_result["sequence"],
            edited_sequence=after_result["sequence"],
            top_k=request.top_k,
            max_seq_len=self.max_seq_len,
            original_truncated=before_result["truncated"],
            edited_truncated=after_result["truncated"],
            before_recommendations=before_result["recommendations"],
            after_recommendations=after_result["recommendations"],
            rank_changes=self._build_rank_changes(
                before_items=before_result["recommendations"],
                after_items=after_result["recommendations"],
            ),
            attentions=[before_result["attention"], after_result["attention"]],
        )
