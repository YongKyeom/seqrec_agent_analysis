"""compare 결과 렌더링 컴포넌트.

시퀀스, 추천 표, 추천 카드, 순위·점수 변화, 장르 변화, attention heatmap, Agent 설명을
Streamlit 위젯과 Plotly figure로 그린다. 데이터 조회나 계산은 하지 않고 표시만 담당한다.
"""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.services.common import (
    AgentExplainItemResponse,
    AgentRunResponse,
    AttentionHeatmap,
    GatewayCompareResponse,
    GatewayRankChangeItem,
    GatewaySequenceItem,
    GenreDeltaItem,
    RecommendationItem,
    TitleSearchItem,
    build_score_delta_records,
)
from src.ui.streamlit.state.session import SequenceMovie


def render_sequence_table(title: str, items: Iterable[SequenceMovie | GatewaySequenceItem]) -> None:
    """시퀀스 아이템 목록을 표로 렌더링한다.

    Args:
        title: 블록 제목.
        items: 시퀀스 아이템 반복자.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        Streamlit 표를 출력한다.
    """
    rows: list[dict[str, object]] = []
    for position, item in enumerate(items, start=1):
        rows.append(
            {
                "position": getattr(item, "position", position),
                "title": item.canonical_title,
                "year": item.release_year,
                "genres": ", ".join(item.genres),
            }
        )

    st.markdown(f"#### {title}")
    if not rows:
        st.caption("아직 추가된 영화가 없다.")
        return

    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def render_recommendation_table(title: str, items: Iterable[RecommendationItem]) -> None:
    """추천 결과를 표로 렌더링한다.

    Args:
        title: 블록 제목.
        items: 추천 아이템 반복자.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        Streamlit 표를 출력한다.
    """
    rows = [
        {
            "rank": item.rank,
            "title": item.canonical_title,
            "year": item.release_year,
            "genres": ", ".join(item.genres),
            "score": round(item.score, 4),
        }
        for item in items
    ]
    st.markdown(f"#### {title}")
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def _short_overview(overview: str | None, *, limit: int = 140) -> str:
    """개요 문자열을 카드 길이에 맞춰 자른다.

    Args:
        overview: 원본 개요 문자열.
        limit: 최대 길이.

    Returns:
        str: 줄인 개요 문자열.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    if not overview:
        return "개요 정보가 없다."
    cleaned = " ".join(overview.split())
    if len(cleaned) <= limit:
        return cleaned
    return f"{cleaned[: limit - 1].rstrip()}…"


def _render_poster_image(*, poster_url: str | None, title: str) -> None:
    """포스터가 있으면 이미지를, 없으면 placeholder를 출력한다.

    Args:
        poster_url: 포스터 URL.
        title: 대체 텍스트용 제목.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        Streamlit 이미지를 출력한다.
    """
    if poster_url:
        st.image(poster_url, caption=title, use_container_width=True)
        return

    st.markdown(
        (
            "<div style='height:240px;border:1px solid #d8d8d8;border-radius:14px;"
            "display:flex;align-items:center;justify-content:center;background:#f7f2ea;"
            "padding:12px;text-align:center;color:#5f5f5f;font-size:0.92rem;'>"
            f"{title}<br/>포스터 없음"
            "</div>"
        ),
        unsafe_allow_html=True,
    )


def render_recommendation_gallery(
    title: str,
    items: Iterable[RecommendationItem],
    *,
    limit: int = 5,
) -> None:
    """추천 결과를 포스터 중심 카드 갤러리로 렌더링한다.

    Args:
        title: 섹션 제목.
        items: 추천 아이템 반복자.
        limit: 최대 카드 수.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        Streamlit 카드와 이미지를 출력한다.
    """
    visible_items = list(items)[:limit]
    st.markdown(f"#### {title}")
    if not visible_items:
        st.caption("표시할 추천 카드가 없다.")
        return

    columns = st.columns(len(visible_items))
    for column, item in zip(columns, visible_items, strict=True):
        with column, st.container(border=True):
            _render_poster_image(poster_url=item.poster_url, title=item.canonical_title)
            st.markdown(f"**{item.rank}. {item.canonical_title}**")
            st.caption(
                f"{item.release_year or '-'} · "
                f"{', '.join(item.genres[:3]) if item.genres else '장르 정보 없음'}"
            )
            st.caption(f"score {item.score:.4f}")
            st.write(_short_overview(item.overview, limit=110))


def render_title_search_cards(items: Iterable[TitleSearchItem]) -> None:
    """title-search 결과를 metadata 카드 묶음으로 렌더링한다.

    Args:
        items: title-search 결과 아이템 반복자.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        Streamlit 카드와 이미지를 출력한다.
    """
    for item in items:
        card_columns = st.columns([1.35, 4.9])
        with card_columns[0]:
            _render_poster_image(poster_url=item.poster_url, title=item.canonical_title)
        with card_columns[1]:
            st.markdown(f"**{item.canonical_title}** ({item.release_year or '-'})")
            st.caption(", ".join(item.genres) if item.genres else "장르 정보 없음")
            st.write(_short_overview(item.overview, limit=180))
            st.caption(f"search score {item.score:.4f}")


def render_rank_change_table(title: str, items: Iterable[GatewayRankChangeItem]) -> None:
    """추천 순위 변화 목록을 표로 렌더링한다.

    Args:
        title: 블록 제목.
        items: 순위 변화 아이템 반복자.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        Streamlit 표를 출력한다.
    """
    rows = [
        {
            "title": item.canonical_title,
            "before": item.before_rank,
            "after": item.after_rank,
            "movement": item.movement,
            "delta": item.delta,
            "genres": ", ".join(item.genres),
        }
        for item in items
    ]

    st.markdown(f"#### {title}")
    if not rows:
        st.caption("순위 변화가 없다.")
        return

    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def render_score_delta_table(title: str, response: GatewayCompareResponse) -> None:
    """추천 점수 변화 요약 표를 렌더링한다.

    Args:
        title: 블록 제목.
        response: 현재 compare 응답.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        Streamlit 표를 출력한다.
    """
    records = build_score_delta_records(
        response,
        title_resolver=lambda item_id: next(
            (
                recommendation.canonical_title
                for recommendation in [*response.before_recommendations, *response.after_recommendations]
                if recommendation.internal_item_id == item_id
            ),
            f"Item {item_id}",
        ),
        limit=10,
    )
    rows = [
        {
            "title": record.title,
            "before_rank": record.before_rank,
            "after_rank": record.after_rank,
            "before_score": round(record.before_score, 4) if record.before_score is not None else None,
            "after_score": round(record.after_score, 4) if record.after_score is not None else None,
            "score_delta": round(record.score_delta, 4) if record.score_delta is not None else None,
            "movement": record.movement,
        }
        for record in records
    ]
    st.markdown(f"#### {title}")
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def build_genre_delta_figure(genre_deltas: list[GenreDeltaItem]) -> go.Figure:
    """장르 변화 bar chart를 생성한다.

    Args:
        genre_deltas: 장르 변화 목록.

    Returns:
        go.Figure: Plotly bar chart figure.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    genres = [item.genre for item in genre_deltas]
    before_values = [item.before_count for item in genre_deltas]
    after_values = [item.after_count for item in genre_deltas]

    figure = go.Figure()
    figure.add_bar(name="수정 전", x=genres, y=before_values, marker_color="#5b8c5a")
    figure.add_bar(name="수정 후", x=genres, y=after_values, marker_color="#c26d3f")
    figure.update_layout(
        barmode="group",
        margin=dict(l=20, r=20, t=40, b=20),
        height=360,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        xaxis_title="장르",
        yaxis_title="추천 개수",
    )
    return figure


def build_attention_figure(heatmap: AttentionHeatmap, *, title: str, labels: list[str] | None = None) -> go.Figure:
    """attention heatmap figure를 생성한다.

    Args:
        heatmap: Gateway가 반환한 attention heatmap.
        title: figure 제목.
        labels: `item_ids` 순서에 대응되는 표시용 라벨.

    Returns:
        go.Figure: Plotly heatmap figure.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    # 라벨 길이가 item_ids와 정확히 맞을 때만 제목 라벨을 쓰고, 어긋나면 item id 문자열로 되돌린다.
    axis_labels = labels if labels and len(labels) == len(heatmap.item_ids) else [str(item_id) for item_id in heatmap.item_ids]
    figure = go.Figure(
        data=go.Heatmap(
            z=heatmap.weights,
            x=axis_labels,
            y=axis_labels,
            colorscale=[
                [0.0, "#fff8eb"],
                [0.15, "#fee4b6"],
                [0.4, "#f8bf74"],
                [0.7, "#e4863c"],
                [1.0, "#9f3a15"],
            ],
            zmin=0.0,
            zmax=max(max(row) for row in heatmap.weights) if heatmap.weights else 1.0,
            colorbar=dict(title="가중치"),
        )
    )
    figure.update_layout(
        title=title,
        margin=dict(l=20, r=20, t=50, b=20),
        height=700,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        xaxis_title="참조 위치",
        yaxis_title="질의 위치",
    )
    return figure


def render_rerank_delta_table(
    title: str,
    response: GatewayCompareResponse,
    *,
    reranked_item_ids: list[int],
) -> None:
    """Agent 재정렬 결과를 원래 순서와 비교 가능한 표로 렌더링한다.

    Args:
        title: 섹션 제목.
        response: 현재 compare 응답.
        reranked_item_ids: Agent가 제안한 item id 순서.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        Streamlit 표를 출력한다.
    """
    recommendations_by_id = {item.internal_item_id: item for item in response.after_recommendations}
    rows: list[dict[str, object]] = []
    for agent_rank, item_id in enumerate(reranked_item_ids, start=1):
        item = recommendations_by_id.get(item_id)
        if item is None:
            continue
        # Agent가 매긴 순위가 모델 순위보다 앞서면 up, 뒤로 밀리면 down으로 표시한다.
        if agent_rank < item.rank:
            movement = "up"
        elif agent_rank > item.rank:
            movement = "down"
        else:
            movement = "same"
        rows.append(
            {
                "title": item.canonical_title,
                "model_rank": item.rank,
                "agent_rank": agent_rank,
                "movement": movement,
                "score": round(item.score, 4),
                "genres": ", ".join(item.genres[:3]),
            }
        )

    st.markdown(f"#### {title}")
    if not rows:
        st.caption("재정렬 결과를 비교할 후보가 없다.")
        return
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def render_agent_summary(
    agent_result: AgentRunResponse | None,
    *,
    title: str = "Agent Summary",
    empty_message: str = "Agent 응답이 아직 없다.",
) -> None:
    """Agent 결과 카드 블록을 렌더링한다.

    Args:
        agent_result: Gateway compare에 포함된 agent 응답.
        title: 섹션 제목.
        empty_message: 응답이 없을 때 표시할 문장.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        Streamlit markdown과 메시지 블록을 출력한다.
    """
    st.markdown(f"### {title}")
    if agent_result is None:
        st.caption(empty_message)
        return

    with st.container(border=True):
        if agent_result.status == "blocked":
            st.error(agent_result.message)
        elif agent_result.status in {"clarify", "unsupported", "unavailable"}:
            st.warning(agent_result.message)
        else:
            st.markdown(agent_result.message)

        if agent_result.highlights:
            st.markdown("#### 핵심 포인트")
            for highlight in agent_result.highlights:
                st.markdown(f"- {highlight}")
        elif agent_result.status == "ok":
            st.caption("추가로 강조할 포인트는 없다.")


def render_item_explanation(explanation: AgentExplainItemResponse | None, *, title: str = "추천 영화 설명") -> None:
    """선택된 아이템 설명 카드를 렌더링한다.

    Args:
        explanation: 아이템 설명 응답.
        title: 섹션 제목.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        Streamlit markdown과 메시지 블록을 출력한다.
    """
    st.markdown(f"### {title}")
    if explanation is None:
        st.caption("추천 결과에서 영화를 고른 뒤 설명 요청을 실행하면 여기에 표시된다.")
        return

    with st.container(border=True):
        if explanation.status in {"unsupported", "blocked", "unavailable"}:
            st.warning(explanation.message)
        else:
            st.info(explanation.message)

        if explanation.highlights:
            for highlight in explanation.highlights:
                st.markdown(f"- {highlight}")
        else:
            st.caption("추가 설명 포인트는 없다.")
