"""Streamlit UI 렌더링 컴포넌트.

`renderers`는 시퀀스·추천·순위·점수·장르·attention·Agent 설명을 표·카드·차트로 그리고,
`theme`는 전역 CSS와 hero·지표·설명 카드 같은 공통 레이아웃 블록을 제공한다.
화면 계층이 쓰는 표시 함수들을 한 곳에서 모아 내보낸다.
"""

from src.ui.streamlit.components.renderers import (
    build_attention_figure,
    build_genre_delta_figure,
    render_agent_summary,
    render_item_explanation,
    render_rank_change_table,
    render_recommendation_gallery,
    render_recommendation_table,
    render_rerank_delta_table,
    render_score_delta_table,
    render_sequence_table,
    render_title_search_cards,
)
from src.ui.streamlit.components.theme import (
    apply_demo_theme,
    render_feature_cards,
    render_inline_note,
    render_metric_cards,
    render_page_hero,
    render_section_caption,
)

__all__ = [
    "apply_demo_theme",
    "build_attention_figure",
    "build_genre_delta_figure",
    "render_agent_summary",
    "render_feature_cards",
    "render_item_explanation",
    "render_inline_note",
    "render_metric_cards",
    "render_page_hero",
    "render_rank_change_table",
    "render_rerank_delta_table",
    "render_recommendation_gallery",
    "render_recommendation_table",
    "render_score_delta_table",
    "render_section_caption",
    "render_sequence_table",
    "render_title_search_cards",
]
