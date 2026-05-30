"""Preset Case Library 페이지.

미리 계산해 둔 preset 사례를 family와 대표 사용자 기준으로 훑어보고,
선택한 사례의 추천 변화·attention·Agent 설명을 같은 조건으로 다시 펼쳐 보여준다.
"""

from __future__ import annotations

import streamlit as st

from src.services.common import GatewayCompareResponse
from src.ui.streamlit.client import GatewayClientError, get_gateway_client
from src.ui.streamlit.components import (
    apply_demo_theme,
    build_attention_figure,
    build_genre_delta_figure,
    render_agent_summary,
    render_feature_cards,
    render_inline_note,
    render_metric_cards,
    render_page_hero,
    render_rank_change_table,
    render_recommendation_gallery,
    render_recommendation_table,
    render_rerank_delta_table,
    render_score_delta_table,
    render_section_caption,
    render_sequence_table,
)


def _attention_labels(sequence_items) -> list[str]:
    """preset compare 시퀀스 아이템을 attention 축 라벨로 변환한다.

    Args:
        sequence_items: GatewaySequenceItem 목록.

    Returns:
        list[str]: position과 제목을 합친 라벨 목록.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    return [f"{item.position}. {item.canonical_title}" for item in sequence_items]


def _render_preset_compare_snapshot(response: GatewayCompareResponse) -> None:
    """preset case의 핵심 compare 결과를 요약 렌더링한다.

    Args:
        response: preset compare 응답.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        Streamlit 카드, 표, 차트를 출력한다.
    """
    st.markdown("## 사례 결과")
    render_metric_cards(
        [
            {
                "label": "Top-1 변화",
                "value": (
                    f"{response.before_recommendations[0].canonical_title} → "
                    f"{response.after_recommendations[0].canonical_title}"
                ),
                "help": "가장 먼저 짚을 대표 추천 변화",
            },
            {
                "label": "신규 / 이탈",
                "value": (
                    f"{sum(item.movement == 'new' for item in response.rank_changes)} / "
                    f"{sum(item.movement == 'dropped' for item in response.rank_changes)}"
                ),
                "help": "Top-K 기준 신규 진입 / 이탈 개수",
            },
            {
                "label": "Agent",
                "value": response.agent_result.status.upper() if response.agent_result is not None else "SKIPPED",
                "help": "preset 사례에 대한 Agent 설명 상태",
            },
            {
                "label": "모드",
                "value": response.mode.upper(),
                "help": "현재 비교가 custom인지 preset인지 나타낸다",
            },
        ]
    )

    top_columns = st.columns(2)
    with top_columns[0]:
        render_sequence_table("원본 시퀀스", response.original_sequence)
        render_recommendation_table("수정 전 Top-K", response.before_recommendations)
        render_recommendation_gallery("수정 전 추천 카드", response.before_recommendations, limit=4)
    with top_columns[1]:
        render_sequence_table("수정 시퀀스", response.edited_sequence)
        render_recommendation_table("수정 후 Top-K", response.after_recommendations)
        render_recommendation_gallery("수정 후 추천 카드", response.after_recommendations, limit=4)

    render_rank_change_table("순위 변화 요약", response.rank_changes)
    render_score_delta_table("점수 변화 요약", response)
    st.plotly_chart(build_genre_delta_figure(response.genre_deltas), width="stretch")

    st.markdown("### Attention 비교")
    attention_columns = st.columns(2)
    label_by_source = {
        "original": _attention_labels(response.original_sequence),
        "edited": _attention_labels(response.edited_sequence),
    }
    for column, heatmap in zip(attention_columns, response.attentions, strict=True):
        with column:
            st.plotly_chart(
                build_attention_figure(
                    heatmap,
                    title="원본 Attention" if heatmap.source == "original" else "수정 후 Attention",
                    labels=label_by_source.get(heatmap.source),
                ),
                width="stretch",
            )

    render_agent_summary(response.agent_result, title="Agent 설명")
    if response.agent_result and response.agent_result.intent == "rerank_candidates" and response.agent_result.reranked_item_ids:
        render_rerank_delta_table(
            "Agent가 다시 정리한 순서",
            response,
            reranked_item_ids=response.agent_result.reranked_item_ids,
        )


def main() -> None:
    """Preset Case Library 페이지를 렌더링한다.

    Args:
        없음.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        Gateway preset catalog 및 preset case 호출을 수행할 수 있다.
    """
    st.set_page_config(page_title="Preset Case Library", layout="wide")
    apply_demo_theme()

    render_page_hero(
        title="Preset Case Library",
        eyebrow="Artifact Catalog",
        description=(
            "family별 preset 사례를 한 곳에서 훑어보고, 어떤 사용자와 편집 시나리오가 준비돼 있는지 빠르게 파악한다."
        ),
        badges=["Preset Catalog", "Case Explorer", "Demo-ready"],
    )
    render_feature_cards(
        [
            {
                "kicker": "무엇을 보는가",
                "title": "대표 사용자와 대표 편집 시나리오를 미리 계산해 둔 사례 라이브러리",
                "body": "family별로 어떤 사용자와 어떤 편집 시나리오가 준비돼 있는지 한 번에 볼 수 있다.",
                "footer": "custom에서 확인한 변화를 다시 열어볼 때 사용한다.",
            },
            {
                "kicker": "왜 필요한가",
                "title": "같은 사례를 다시 열어 before·after 결과를 비교할 수 있다",
                "body": "사용자, 편집 방식, 추천 변화, attention 이동을 같은 조건으로 바로 불러온다.",
                "footer": "custom 화면에서 본 변화를 case 단위로 정리해 둔 형태다.",
            },
            {
                "kicker": "Agent 역할",
                "title": "각 preset 사례에서 무엇이 바뀌었는지 설명한다",
                "body": "점수와 순위 변화, metadata, attention을 함께 읽어 사례 설명을 붙인다.",
                "footer": "preset 결과 아래에서 바로 확인할 수 있다.",
            },
        ]
    )

    client = get_gateway_client()
    try:
        catalog = client.preset_catalog()
    except GatewayClientError as error:
        st.error(str(error))
        st.stop()

    available_cases = sum(int(family["available_case_count"]) for family in catalog.families)
    render_metric_cards(
        [
            {
                "label": "catalog",
                "value": catalog.status.upper(),
                "help": catalog.message,
            },
            {
                "label": "family 수",
                "value": str(len(catalog.families)),
                "help": "preset 시나리오 family 수",
            },
            {
                "label": "사례 수",
                "value": str(available_cases),
                "help": "현재 실제 JSON 본문이 생성된 case 수",
            },
            {
                "label": "대표 사용자",
                "value": str(len(catalog.candidate_users)),
                "help": "향후 preset 분석에서 우선 사용할 대표 사용자 후보 수",
            },
        ]
    )

    st.markdown("## 사례 현황")
    render_section_caption("family별로 몇 개의 사례가 준비돼 있는지 먼저 확인한다.")
    st.dataframe(
        [
            {
                "family_id": family["family_id"],
                "description": family["description"],
                "schema": family["case_schema_version"],
                "available_cases": family["available_case_count"],
                "available": family["available"],
            }
            for family in catalog.families
        ],
        width="stretch",
        hide_index=True,
    )

    st.markdown("## 대표 사용자")
    render_section_caption("Preset 사례는 길이가 다른 사용자군에서 고른 대표 시퀀스를 기준으로 구성했다.")
    st.dataframe(
        [
            {
                "preset_user_id": user["preset_user_id"],
                "raw_user_id": user["raw_user_id"],
                "group": user.get("user_group", "unknown"),
                "history_length": user["full_length"],
                "train": user["train_length"],
                "valid": user["valid_length"],
                "test": user["test_length"],
            }
            for user in catalog.candidate_users
        ],
        width="stretch",
        hide_index=True,
    )

    if not catalog.available_cases:
        render_inline_note("아직 실제 preset case 파일이 없어 catalog 구조만 표시한다.")
        return

    st.markdown("## 사례 탐색")
    family_options = {family["family_id"]: family for family in catalog.families}
    selected_family = st.selectbox(
        "시나리오 계열",
        options=list(family_options.keys()),
        format_func=lambda family_id: f"{family_id} · {family_options[family_id]['description']}",
    )
    family_cases = [case for case in catalog.available_cases if case["family_id"] == selected_family]
    case_options = {case["preset_id"]: case for case in family_cases}
    selected_preset_id = st.selectbox(
        "preset 사례",
        options=list(case_options.keys()),
        format_func=lambda preset_id: (
            f"{case_options[preset_id]['case_title']} · "
            f"user {case_options[preset_id]['raw_user_id']} "
            f"({case_options[preset_id]['user_group']})"
        ),
    )

    selected_case = case_options[selected_preset_id]
    render_feature_cards(
        [
            {
                "kicker": "사례 요약",
                "title": selected_case["case_title"],
                "body": selected_case["summary"],
                "footer": f"preset_id={selected_case['preset_id']}",
            },
            {
                "kicker": "사용자",
                "title": f"raw user {selected_case['raw_user_id']} · {selected_case['user_group']}",
                "body": "대표 사용자 풀에서 고른 사례라 같은 sequence edit을 반복해서 살펴볼 수 있다.",
                "footer": (
                    f"focus genre={selected_case.get('focus_genre')}" if selected_case.get("focus_genre") else "특정 장르 포커스 없음"
                ),
            },
        ]
    )
    st.markdown("## 이 사례에서 물어보기 좋은 질문")
    st.markdown(
        """
        - 추천 변화의 핵심과 이유를 점수 기준으로 설명해줘
        - 왜 이 영화가 새로 들어왔는지 정리해줘
        - 코미디 장르를 더 선호하도록 다시 정리해줘
        - 1위 추천이 바뀐 이유를 attention과 함께 설명해줘
        """
    )

    try:
        response = client.preset_case(selected_preset_id)
    except GatewayClientError as error:
        st.error(str(error))
        return

    if response.status != "available" or response.payload is None:
        render_inline_note(response.message)
        return

    payload = dict(response.payload)
    st.markdown("## 사례 설명")
    render_inline_note(str(payload.get("edit_description", response.message)))
    if payload.get("attention_focus_summary"):
        render_inline_note(f"attention 해석 메모: {payload['attention_focus_summary']}")

    compare_payload = payload.get("compare_response")
    if not isinstance(compare_payload, dict):
        render_inline_note("compare_response가 없어 preset 결과를 그릴 수 없다.")
        return

    compare_response = GatewayCompareResponse.model_validate(compare_payload)
    st.markdown("## 이 사례에서 먼저 볼 것")
    render_metric_cards(
        [
            {
                "label": "Top-1",
                "value": (
                    f"{compare_response.before_recommendations[0].canonical_title} → "
                    f"{compare_response.after_recommendations[0].canonical_title}"
                ),
                "help": "가장 눈에 띄는 상단 추천 변화",
            },
            {
                "label": "신규 진입",
                "value": str(sum(item.movement == "new" for item in compare_response.rank_changes)),
                "help": "수정 후 Top-K에 새로 들어온 영화 수",
            },
            {
                "label": "이탈",
                "value": str(sum(item.movement == "dropped" for item in compare_response.rank_changes)),
                "help": "기존 Top-K에서 빠진 영화 수",
            },
            {
                "label": "Agent",
                "value": compare_response.agent_result.intent if compare_response.agent_result else "none",
                "help": "이 사례에서 함께 저장된 Agent 작업 유형",
            },
        ]
    )
    _render_preset_compare_snapshot(compare_response)


if __name__ == "__main__":
    main()
