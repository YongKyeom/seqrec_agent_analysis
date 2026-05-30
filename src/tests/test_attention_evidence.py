"""attention/score evidence 생성 단위 테스트.

compare 결과로부터 attention 시각화(PNG, focus 이동 요약)와 score 변화 요약이
기대 순서·형식으로 만들어지는지 검증한다.
"""
from __future__ import annotations

from src.services.common import (
    AttentionHeatmap,
    InferenceCompareResponse,
    InferenceRecommendationItem,
    ItemRankChange,
    build_attention_visualization,
    build_score_delta_records,
)


def _build_compare_payload() -> InferenceCompareResponse:
    """attention/score evidence 테스트용 compare payload를 만든다.

    Args:
        없음.

    Returns:
        InferenceCompareResponse: 테스트용 compare 응답 모델.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    return InferenceCompareResponse(
        original_sequence=[1, 2, 3, 4],
        edited_sequence=[1, 3, 4, 5],
        top_k=3,
        max_seq_len=10,
        original_truncated=False,
        edited_truncated=False,
        before_recommendations=[
            InferenceRecommendationItem(rank=1, internal_item_id=10, score=0.91),
            InferenceRecommendationItem(rank=2, internal_item_id=11, score=0.74),
            InferenceRecommendationItem(rank=3, internal_item_id=12, score=0.62),
        ],
        after_recommendations=[
            InferenceRecommendationItem(rank=1, internal_item_id=11, score=0.95),
            InferenceRecommendationItem(rank=2, internal_item_id=13, score=0.81),
            InferenceRecommendationItem(rank=3, internal_item_id=10, score=0.57),
        ],
        rank_changes=[
            ItemRankChange(internal_item_id=11, before_rank=2, after_rank=1, delta=1, movement="up"),
            ItemRankChange(internal_item_id=13, before_rank=None, after_rank=2, delta=None, movement="new"),
            ItemRankChange(internal_item_id=10, before_rank=1, after_rank=3, delta=-2, movement="down"),
            ItemRankChange(internal_item_id=12, before_rank=3, after_rank=None, delta=None, movement="dropped"),
        ],
        attentions=[
            AttentionHeatmap(
                source="original",
                item_ids=[1, 2, 3, 4],
                weights=[
                    [0.70, 0.20, 0.05, 0.05],
                    [0.20, 0.50, 0.20, 0.10],
                    [0.10, 0.20, 0.50, 0.20],
                    [0.05, 0.10, 0.20, 0.65],
                ],
            ),
            AttentionHeatmap(
                source="edited",
                item_ids=[1, 3, 4, 5],
                weights=[
                    [0.60, 0.20, 0.10, 0.10],
                    [0.10, 0.50, 0.25, 0.15],
                    [0.05, 0.20, 0.45, 0.30],
                    [0.05, 0.15, 0.30, 0.50],
                ],
            ),
        ],
    )


def test_build_attention_visualization_returns_image_and_focus_summary() -> None:
    """attention 시각화가 PNG와 focus 이동 요약을 생성하는지 검증한다.

    기대 결과: PNG 바이트가 생성되고 original·edited focus가 각각 3개씩, focus 이동 요약 문구가 채워진다.

    Args:
        없음.

    Returns:
        None.

    Raises:
        AssertionError: 생성 결과가 기대와 다르면 발생한다.

    Side Effects:
        없음.
    """
    payload = _build_compare_payload()
    title_map = {
        1: "Toy Story",
        2: "GoldenEye",
        3: "Four Rooms",
        4: "Get Shorty",
        5: "Copycat",
    }

    visualization = build_attention_visualization(
        payload,
        title_resolver=lambda item_id: title_map[item_id],
    )

    assert visualization.image_bytes.startswith(b"\x89PNG")
    assert len(visualization.original_focus) == 3
    assert len(visualization.edited_focus) == 3
    assert "attention 중심" in visualization.focus_shift_summary


def test_build_score_delta_records_prioritizes_largest_score_shift() -> None:
    """score 변화 요약이 절대 변화량 기준으로 정렬되는지 검증한다.

    기대 결과: 변화량이 큰 item 순으로 정렬되고 상위 두 항목의 score delta가 기대값과 일치한다.

    Args:
        없음.

    Returns:
        None.

    Raises:
        AssertionError: score delta 정렬이 기대와 다르면 발생한다.

    Side Effects:
        없음.
    """
    payload = _build_compare_payload()
    title_map = {
        10: "Star Wars",
        11: "Fargo",
        12: "Heat",
        13: "Contact",
    }

    records = build_score_delta_records(
        payload,
        title_resolver=lambda item_id: title_map[item_id],
        limit=4,
    )

    assert [record.internal_item_id for record in records[:2]] == [10, 11]
    assert records[0].score_delta == -0.34
    assert records[1].score_delta == 0.21
    assert {record.movement for record in records[2:]} == {"dropped", "new"}
