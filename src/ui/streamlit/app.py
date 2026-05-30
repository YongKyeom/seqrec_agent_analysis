"""Streamlit 데모 메인 화면.

custom 시퀀스 편집과 preset 사례 보기 두 모드를 한 화면에서 제공한다.
SASRec 추천 변화, attention map, Agent 설명을 Gateway 응답으로 받아 화면에 보여준다.
사이드바 radio로 모드를 고르고, 선택한 모드의 렌더 함수가 화면 본문을 구성한다.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

import streamlit as st

from src.services.common import (
    AgentExplainItemRequest,
    AgentRunRequest,
    GatewayCompareRequest,
    GatewayCompareResponse,
    InferenceCompareResponse,
    InferenceRecommendationItem,
    ItemRankChange,
    TitleSearchItem,
    build_runtime_paths,
)
from src.ui.streamlit.client import GatewayClient, GatewayClientError, get_gateway_client
from src.ui.streamlit.components import (
    apply_demo_theme,
    build_attention_figure,
    build_genre_delta_figure,
    render_agent_summary,
    render_feature_cards,
    render_inline_note,
    render_item_explanation,
    render_metric_cards,
    render_page_hero,
    render_rank_change_table,
    render_recommendation_gallery,
    render_recommendation_table,
    render_rerank_delta_table,
    render_score_delta_table,
    render_section_caption,
    render_sequence_table,
    render_title_search_cards,
)
from src.ui.streamlit.state.session import (
    SequenceKey,
    add_sequence_item,
    clear_sequence,
    copy_original_to_edited,
    extract_internal_item_ids,
    get_compare_response,
    get_sequence_items,
    initialize_session_state,
    move_sequence_item,
    remove_sequence_item,
    set_compare_response,
    set_search_results,
    set_sequence_items_from_gateway,
)


def _truncate_label(text: str, *, max_length: int = 22) -> str:
    """길이가 긴 영화 제목 라벨을 heatmap 축 길이에 맞게 줄인다.

    Args:
        text: 원본 문자열.
        max_length: 최대 표시 길이.

    Returns:
        str: 잘린 라벨 문자열.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    if len(text) <= max_length:
        return text
    return f"{text[: max_length - 1]}…"


def _build_attention_axis_labels(items) -> list[str]:
    """시퀀스 아이템 목록을 attention 축 라벨로 변환한다.

    Args:
        items: GatewaySequenceItem 목록.

    Returns:
        list[str]: position과 제목을 묶은 라벨 목록.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    return [
        f"{item.position}. {_truncate_label(item.canonical_title)}"
        for item in items
    ]


def _clear_follow_up_state() -> None:
    """compare 이후 파생 응답 상태를 초기화한다.

    Args:
        없음.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        follow-up agent 결과와 item explanation 상태가 초기화된다.
    """
    st.session_state["follow_up_agent_result"] = None
    st.session_state["item_explanation"] = None


def _load_runtime_demo_case() -> tuple[list[int], list[int]] | None:
    """runtime diagnostics에 저장된 대표 demo case 시퀀스를 읽는다.

    Args:
        없음.

    Returns:
        tuple[list[int], list[int]] | None: 원본/수정 시퀀스 item id 목록. 없으면 None.

    Raises:
        json.JSONDecodeError: diagnostics JSON이 손상되면 발생할 수 있다.

    Side Effects:
        로컬 diagnostics JSON을 읽는다.
    """
    dataset_name = os.getenv("SEQREC_DATASET", "ml-100k")
    diagnostics_path = (
        build_runtime_paths(dataset_name=dataset_name).project_root
        / "result"
        / "analysis"
        / "runtime_checks"
        / "runtime_diagnostics.json"
    )
    if not diagnostics_path.exists():
        return None

    payload = json.loads(diagnostics_path.read_text(encoding="utf-8"))
    changed_case = payload.get("changed_case", {})
    original_sequence = list(changed_case.get("original_sequence", []))
    edited_sequence = list(changed_case.get("edited_sequence", []))
    if not original_sequence or not edited_sequence:
        return None
    return original_sequence, edited_sequence


def _score_demo_case(case_payload: dict[str, object]) -> int:
    """대표 demo 기본값으로 쓸 preset case 점수를 계산한다.

    Args:
        case_payload: preset case JSON payload.

    Returns:
        int: 점수가 높을수록 추천 변화가 큰 사례.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    compare_payload = case_payload.get("compare_response")
    if not isinstance(compare_payload, dict):
        return -1

    before = list(compare_payload.get("before_recommendations", []))
    after = list(compare_payload.get("after_recommendations", []))
    rank_changes = list(compare_payload.get("rank_changes", []))
    top1_changed = int(
        bool(before and after and before[0].get("internal_item_id") != after[0].get("internal_item_id"))
    )
    new_count = sum(item.get("movement") == "new" for item in rank_changes)
    dropped_count = sum(item.get("movement") == "dropped" for item in rank_changes)
    up_count = sum(item.get("movement") == "up" for item in rank_changes)
    # Top-1 변화를 최우선(100), 후보 교체(신규+이탈)를 다음(10), 단순 상승은 보조(1)로 가중한다.
    # 변화가 뚜렷한 사례를 기본값으로 고르기 위한 우선순위다.
    return (top1_changed * 100) + ((new_count + dropped_count) * 10) + up_count


def _is_default_demo_group(case_payload: dict[str, object]) -> bool:
    """기본 demo 후보로 쓸 사용자군인지 판별한다.

    Args:
        case_payload: preset case JSON payload.

    Returns:
        bool: short 또는 medium 사용자군이면 True.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    user_group = str(case_payload.get("user_group", "")).strip().lower()
    return user_group in {"short", "medium"}


def _load_best_preset_demo_payload() -> tuple[GatewayCompareResponse, str] | None:
    """preset 사례 중 변화가 가장 큰 compare payload를 읽는다.

    Args:
        없음.

    Returns:
        tuple[GatewayCompareResponse, str] | None:
            대표 compare 응답과 사례 설명 문자열. 없으면 None.

    Raises:
        json.JSONDecodeError: preset JSON이 손상되면 발생할 수 있다.

    Side Effects:
        preset artifact JSON을 읽는다.
    """
    preset_root = Path("result/analysis/presets")
    if not preset_root.exists():
        return None

    # 두 후보를 따로 추적한다. best는 short/medium 사용자군으로 한정한 최고 점수 사례,
    # fallback은 사용자군 제한 없이 고른 최고 점수 사례다.
    best_payload: dict[str, object] | None = None
    best_score: int | None = None
    fallback_payload: dict[str, object] | None = None
    fallback_score: int | None = None
    for case_path in preset_root.glob("*/*/*.json"):
        payload = json.loads(case_path.read_text(encoding="utf-8"))
        case_score = _score_demo_case(payload)
        if fallback_payload is None or case_score > (fallback_score or -1):
            fallback_payload = payload
            fallback_score = case_score
        # short/medium 사용자군은 시퀀스가 짧아 편집 효과가 또렷해 기본 demo로 우선한다.
        if not _is_default_demo_group(payload):
            continue
        if best_payload is None or case_score > (best_score or -1):
            best_payload = payload
            best_score = case_score

    # 조건을 만족하는 사례가 없으면 사용자군 제한 없는 fallback으로 되돌린다.
    if best_payload is None:
        best_payload = fallback_payload
    if best_payload is None:
        return None

    compare_payload = best_payload.get("compare_response")
    if not isinstance(compare_payload, dict):
        return None

    compare_response = GatewayCompareResponse.model_validate(compare_payload)
    summary = str(best_payload.get("summary", "대표 preset 사례를 기본값으로 불러왔다."))
    return compare_response, summary


def _set_text_input_value(key: str, value: str) -> None:
    """Streamlit 세션 상태의 텍스트 입력값을 갱신한다.

    Args:
        key: 세션 상태 키.
        value: 설정할 입력 문자열.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        해당 세션 상태 값을 덮어쓴다.
    """
    st.session_state[key] = value


def _render_prompt_examples(
    *,
    title: str,
    session_key: str,
    examples: list[str],
    key_prefix: str,
) -> None:
    """질문 입력칸 아래에 예시 질문 버튼 묶음을 렌더링한다.

    Args:
        title: 섹션 제목.
        session_key: 값을 채울 세션 상태 키.
        examples: 예시 질문 목록.
        key_prefix: 버튼 key prefix.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        버튼 클릭 시 입력칸 값을 즉시 갱신한다.
    """
    st.caption(title)
    columns = st.columns(len(examples))
    for index, example in enumerate(examples):
        columns[index].button(
            example,
            key=f"{key_prefix}_{index}",
            width="stretch",
            on_click=_set_text_input_value,
            args=(session_key, example),
        )


def _bootstrap_demo_case(client: GatewayClient) -> None:
    """첫 진입 시 대표 demo case를 자동으로 불러온다.

    Args:
        client: Gateway client.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        compare를 한 번 실행하고 세션 상태를 채울 수 있다.
    """
    if st.session_state.get("demo_case_bootstrapped"):
        return
    if get_compare_response() is not None:
        st.session_state["demo_case_bootstrapped"] = True
        return

    best_preset_payload = _load_best_preset_demo_payload()
    if best_preset_payload is not None:
        response, summary = best_preset_payload
        set_compare_response(response)
        set_sequence_items_from_gateway("original_sequence_items", response.original_sequence)
        set_sequence_items_from_gateway("edited_sequence_items", response.edited_sequence)
        st.session_state["user_request"] = "추천 변화의 핵심과 이유를 점수 기준으로 설명해줘"
        st.session_state["preset_message"] = summary
        st.session_state["demo_case_bootstrapped"] = True
        return

    demo_case = _load_runtime_demo_case()
    if demo_case is None:
        st.session_state["demo_case_bootstrapped"] = True
        return

    original_sequence, edited_sequence = demo_case
    try:
        response = client.compare(
            GatewayCompareRequest(
                original_sequence=original_sequence,
                edited_sequence=edited_sequence,
                top_k=10,
                user_request="추천 변화 요약해줘",
            )
        )
    except Exception:
        st.session_state["demo_case_bootstrapped"] = True
        return

    set_compare_response(response)
    set_sequence_items_from_gateway("original_sequence_items", response.original_sequence)
    set_sequence_items_from_gateway("edited_sequence_items", response.edited_sequence)
    st.session_state["user_request"] = "추천 변화의 핵심과 이유를 점수 기준으로 설명해줘"
    st.session_state["preset_message"] = "runtime diagnostics에 저장된 대표 custom 사례를 불러왔다."
    st.session_state["demo_case_bootstrapped"] = True


def _render_sequence_editor(
    sequence_key: SequenceKey,
    *,
    title: str,
    description: str,
) -> None:
    """시퀀스 빌더와 순서 조정 UI를 렌더링한다.

    Args:
        sequence_key: 대상 시퀀스 키.
        title: 섹션 제목.
        description: 보조 설명 문장.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        버튼 클릭 시 세션 상태를 갱신하고 rerun을 유도한다.
    """
    st.markdown(f"### {title}")
    st.caption(description)
    items = get_sequence_items(sequence_key)
    if not items:
        with st.container(border=True):
            st.caption("아직 비어 있다. 아래 title search 결과에서 영화를 추가해 달라.")
        return

    for index, item in enumerate(items):
        with st.container(border=True):
            header_columns = st.columns([8, 1, 1, 1])
            header_columns[0].markdown(
                f"**{index + 1}. {item['canonical_title']}**"
                f" ({item['release_year'] or '-'})  \n"
                f"{', '.join(item['genres']) if item['genres'] else '장르 정보 없음'}"
            )
            if header_columns[1].button("↑", key=f"{sequence_key}_up_{index}", disabled=index == 0):
                move_sequence_item(sequence_key, index, -1)
                st.rerun()
            if header_columns[2].button("↓", key=f"{sequence_key}_down_{index}", disabled=index == len(items) - 1):
                move_sequence_item(sequence_key, index, 1)
                st.rerun()
            if header_columns[3].button("삭제", key=f"{sequence_key}_remove_{index}"):
                remove_sequence_item(sequence_key, index)
                st.rerun()


def _render_search_panel(client: GatewayClient) -> None:
    """title-search 입력과 결과 선택 패널을 렌더링한다.

    Args:
        client: Gateway client.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        Gateway title-search 호출과 세션 상태 갱신을 수행할 수 있다.
    """
    st.markdown("### 영화 검색")
    render_section_caption("영화 제목을 찾고, 원본 시퀀스나 수정 시퀀스에 바로 추가한다.")
    with st.form("title_search_form", clear_on_submit=False):
        query = st.text_input("검색어", placeholder="예: Toy Story, Star Wars, Heat")
        submitted = st.form_submit_button("검색 실행", width="stretch")

    if submitted:
        if not query.strip():
            st.warning("검색어를 입력해 달라.")
        else:
            try:
                response = client.search_titles(query.strip(), limit=8)
                set_search_results(response.items)
            except GatewayClientError as error:
                st.error(str(error))

    search_results: list[TitleSearchItem] = list(st.session_state.get("search_results", []))
    if not search_results:
        with st.container(border=True):
            st.caption("검색 결과가 여기에 표시된다.")
        return

    for index, item in enumerate(search_results):
        with st.container(border=True):
            content_columns = st.columns([6.4, 1.4, 1.4])
            with content_columns[0]:
                render_title_search_cards([item])
            if content_columns[1].button("원본 추가", key=f"add_original_{item.internal_item_id}_{index}"):
                add_sequence_item("original_sequence_items", item)
                st.rerun()
            if content_columns[2].button("수정 추가", key=f"add_edited_{item.internal_item_id}_{index}"):
                add_sequence_item("edited_sequence_items", item)
                st.rerun()


def _build_compare_story_cards(response: GatewayCompareResponse) -> list[dict[str, str]]:
    """compare 응답을 한눈에 읽는 설명 카드 목록을 만든다.

    Args:
        response: 현재 compare 응답.

    Returns:
        list[dict[str, str]]: 설명 카드 정의 목록.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    before_top = response.before_recommendations[0]
    after_top = response.after_recommendations[0]
    new_items = [item.canonical_title for item in response.rank_changes if item.movement == "new"][:3]
    rising_items = [
        item
        for item in response.rank_changes
        if item.movement == "up" and item.before_rank is not None and item.after_rank is not None
    ]
    rising_items.sort(key=lambda item: (item.before_rank or 0) - (item.after_rank or 0), reverse=True)
    top_riser = rising_items[0] if rising_items else None

    attention_notes: list[str] = []
    for heatmap in response.attentions:
        labels = _build_attention_axis_labels(response.original_sequence if heatmap.source == "original" else response.edited_sequence)
        if not heatmap.weights or not heatmap.weights[-1]:
            continue
        # 마지막 행이 최종 추천 단계의 attention 분포다. 가장 큰 가중치를 받은 과거 위치를 뽑는다.
        final_row = list(enumerate(heatmap.weights[-1]))
        final_row.sort(key=lambda entry: entry[1], reverse=True)
        top_index, top_weight = final_row[0]
        attention_notes.append(f"{'원본' if heatmap.source == 'original' else '수정'}: {labels[top_index]} ({top_weight:.3f})")

    return [
        {
            "kicker": "Top-1 변화",
            "title": f"{before_top.canonical_title} → {after_top.canonical_title}",
            "body": "가장 먼저 보여줄 비교 포인트다. 시퀀스 편집이 추천의 대표 얼굴을 실제로 바꿨는지 한 줄로 확인한다.",
            "footer": f"수정 전 1위 score {before_top.score:.3f} / 수정 후 1위 score {after_top.score:.3f}",
        },
        {
            "kicker": "가장 크게 오른 추천",
            "title": (
                f"{top_riser.canonical_title} {top_riser.before_rank}위 → {top_riser.after_rank}위"
                if top_riser is not None
                else "뚜렷한 상승 항목 없음"
            ),
            "body": "순위 변화 표 전체를 읽기 전에, 가장 눈에 띄는 상승 사례를 먼저 보여준다.",
            "footer": (
                f"장르: {', '.join(top_riser.genres[:3])}"
                if top_riser is not None
                else "현재 Top-K에서는 큰 상승 이동이 두드러지지 않는다."
            ),
        },
        {
            "kicker": "신규 진입",
            "title": ", ".join(new_items) if new_items else "신규 진입 없음",
            "body": "새로 들어온 영화는 시퀀스 편집이 추천 후보군 자체를 얼마나 흔들었는지 보여주는 가장 직관적인 신호다.",
            "footer": (
                f"Top-K 기준 신규 {sum(item.movement == 'new' for item in response.rank_changes)}개 / "
                f"이탈 {sum(item.movement == 'dropped' for item in response.rank_changes)}개"
            ),
        },
        {
            "kicker": "Attention 초점",
            "title": " / ".join(attention_notes) if attention_notes else "attention 요약 없음",
            "body": "attention map은 마지막 추천 단계에서 어떤 과거 영화에 상대적으로 더 주목했는지 보여주는 보조 근거다.",
            "footer": "점수와 순위 변화가 먼저이고, attention은 그 변화를 읽는 문맥 단서로 사용한다.",
        },
    ]


def _render_attention_focus_tables(response: GatewayCompareResponse) -> None:
    """원본/수정 attention의 마지막 단계 focus 요약 표를 렌더링한다.

    Args:
        response: 현재 compare 응답.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        Streamlit 표를 출력한다.
    """
    focus_columns = st.columns(2)
    for column, heatmap in zip(focus_columns, response.attentions, strict=True):
        sequence_items = response.original_sequence if heatmap.source == "original" else response.edited_sequence
        labels = _build_attention_axis_labels(sequence_items)
        ranked_pairs = list(enumerate(heatmap.weights[-1] if heatmap.weights else []))
        ranked_pairs.sort(key=lambda pair: pair[1], reverse=True)
        rows = [
            {
                "rank": rank,
                "position": labels[index],
                "weight": round(float(weight), 4),
            }
            for rank, (index, weight) in enumerate(ranked_pairs[:5], start=1)
        ]
        with column:
            st.markdown(f"#### {'원본' if heatmap.source == 'original' else '수정 후'} final-step focus")
            st.dataframe(rows, width="stretch", hide_index=True)


def _run_compare(client: GatewayClient) -> None:
    """현재 세션 상태의 before/after 시퀀스로 compare를 실행한다.

    Args:
        client: Gateway client.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        Gateway compare 호출과 세션 상태 갱신을 수행한다.
    """
    original_ids = extract_internal_item_ids("original_sequence_items")
    edited_ids = extract_internal_item_ids("edited_sequence_items")
    user_request = st.session_state.get("user_request", "").strip()
    top_k = int(st.session_state.get("top_k", 10))

    if not original_ids or not edited_ids:
        st.warning("원본 시퀀스와 수정 시퀀스 모두 한 개 이상의 영화를 가져야 한다.")
        return

    try:
        response = client.compare(
            GatewayCompareRequest(
                original_sequence=original_ids,
                edited_sequence=edited_ids,
                top_k=top_k,
                user_request=user_request or None,
            )
        )
        set_compare_response(response)
        _clear_follow_up_state()
    except GatewayClientError as error:
        set_compare_response(None)
        _clear_follow_up_state()
        st.error(str(error))


def _run_follow_up_agent_request(client: GatewayClient, response: GatewayCompareResponse) -> None:
    """이미 계산된 compare payload로 follow-up Agent 요청을 실행한다.

    Args:
        client: Gateway client.
        response: 최근 compare 응답.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        Gateway `/agent/run` 호출과 세션 상태 갱신을 수행한다.
    """
    follow_up_request = st.session_state.get("follow_up_user_request", "").strip()
    if not follow_up_request:
        st.warning("follow-up Agent 요청을 입력해 달라.")
        return

    try:
        compare_payload = InferenceCompareResponse.model_validate(
            {
                "original_sequence": [item.internal_item_id for item in response.original_sequence],
                "edited_sequence": [item.internal_item_id for item in response.edited_sequence],
                "top_k": len(response.after_recommendations),
                "max_seq_len": response.max_seq_len,
                "original_truncated": response.original_truncated,
                "edited_truncated": response.edited_truncated,
                "before_recommendations": [
                    InferenceRecommendationItem(
                        rank=item.rank,
                        internal_item_id=item.internal_item_id,
                        score=item.score,
                    ).model_dump()
                    for item in response.before_recommendations
                ],
                "after_recommendations": [
                    InferenceRecommendationItem(
                        rank=item.rank,
                        internal_item_id=item.internal_item_id,
                        score=item.score,
                    ).model_dump()
                    for item in response.after_recommendations
                ],
                "rank_changes": [
                    ItemRankChange(
                        internal_item_id=item.internal_item_id,
                        before_rank=item.before_rank,
                        after_rank=item.after_rank,
                        delta=item.delta,
                        movement=item.movement,
                    ).model_dump()
                    for item in response.rank_changes
                ],
                "attentions": [
                    attention.model_dump() if hasattr(attention, "model_dump") else attention
                    for attention in response.attentions
                ],
            }
        )
        st.session_state["follow_up_agent_result"] = client.run_agent(
            AgentRunRequest(
                user_request=follow_up_request,
                compare_payload=compare_payload,
            )
        )
    except GatewayClientError as error:
        st.error(str(error))


def _build_reranked_preview(
    response: GatewayCompareResponse,
    *,
    reranked_item_ids: list[int],
):
    """Agent가 제안한 재정렬 순서를 recommendation item 목록으로 복원한다.

    Args:
        response: 현재 compare 응답.
        reranked_item_ids: Agent가 반환한 후보 재정렬 item id 목록.

    Returns:
        list: 재정렬된 recommendation item 목록.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    recommendations_by_id = {
        item.internal_item_id: item
        for item in response.after_recommendations
    }
    reranked_items = [
        recommendations_by_id[item_id]
        for item_id in reranked_item_ids
        if item_id in recommendations_by_id
    ]
    # Agent가 순서를 지정하지 않은 나머지 추천은 원래 순서대로 뒤에 붙여 누락을 막는다.
    for item in response.after_recommendations:
        if item.internal_item_id not in reranked_item_ids:
            reranked_items.append(item)
    return reranked_items


def _render_rerank_results(
    response: GatewayCompareResponse,
    *,
    reranked_item_ids: list[int],
    title: str,
) -> None:
    """Agent 재정렬 결과를 표와 카드로 함께 렌더링한다.

    Args:
        response: 현재 compare 응답.
        reranked_item_ids: Agent가 제안한 item id 순서.
        title: 섹션 제목.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        Streamlit 표와 추천 카드를 출력한다.
    """
    render_rerank_delta_table(title, response, reranked_item_ids=reranked_item_ids)
    render_recommendation_gallery(
        f"{title} 카드",
        _build_reranked_preview(response, reranked_item_ids=reranked_item_ids),
        limit=5,
    )


def _request_item_explanation(client: GatewayClient, response: GatewayCompareResponse, selected_item_id: int) -> None:
    """선택된 추천 아이템의 explanation을 요청한다.

    Args:
        client: Gateway client.
        response: 최근 compare 응답.
        selected_item_id: 설명 대상 internal item id.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        Gateway explain-item 호출과 세션 상태 갱신을 수행한다.
    """
    try:
        st.session_state["item_explanation"] = client.explain_item(
            AgentExplainItemRequest(
                internal_item_id=selected_item_id,
                sequence=[item.internal_item_id for item in response.edited_sequence],
            )
        )
    except GatewayClientError as error:
        st.error(str(error))


def _render_compare_controls(client: GatewayClient) -> None:
    """custom compare 제어 패널을 렌더링한다.

    Args:
        client: Gateway client.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        compare 실행과 세션 초기화를 유도할 수 있다.
    """
    st.markdown("### 비교 설정")
    render_section_caption("Top-K 크기와 첫 Agent 요청을 정하고, 두 시퀀스를 손쉽게 맞춘다.")
    with st.container(border=True):
        control_columns = st.columns(2)
        control_columns[0].number_input("추천 개수", min_value=1, max_value=20, value=10, step=1, key="top_k")
        control_columns[1].text_input(
            "처음 함께 보낼 Agent 요청",
            key="user_request",
            placeholder="예: 추천 변화의 핵심과 이유를 점수 기준으로 설명해줘",
        )
        _render_prompt_examples(
            title="바로 써볼 질문",
            session_key="user_request",
            examples=[
                "추천 변화의 핵심과 이유를 점수 기준으로 설명해줘",
                "코미디 장르를 더 선호하도록 다시 정리해줘",
                "attention이 어디로 이동했는지 설명해줘",
            ],
            key_prefix="initial_prompt_example",
        )

        action_columns = st.columns(4)
        action_columns[0].button("Compare 실행", type="primary", width="stretch", on_click=_run_compare, args=(client,))
        action_columns[1].button("원본 -> 수정 복사", on_click=copy_original_to_edited, width="stretch")
        action_columns[2].button(
            "원본 비우기",
            on_click=clear_sequence,
            kwargs={"sequence_key": "original_sequence_items"},
            width="stretch",
        )
        action_columns[3].button(
            "수정 비우기",
            on_click=clear_sequence,
            kwargs={"sequence_key": "edited_sequence_items"},
            width="stretch",
        )

    render_inline_note(
        "custom 모드에서는 시퀀스를 직접 편집한 뒤, 추천 변화와 Agent 설명을 한 화면에서 이어서 확인할 수 있다."
    )


def _render_compare_dashboard(client: GatewayClient, response: GatewayCompareResponse, *, response_context_label: str) -> None:
    """compare 응답 하나를 화면용 대시보드로 렌더링한다.

    Args:
        client: Gateway client.
        response: 표시할 compare 응답.
        response_context_label: 결과 맥락 라벨.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        Gateway follow-up agent/explain 요청을 수행할 수 있다.
    """

    movement_counter = Counter(item.movement for item in response.rank_changes)
    agent_status = response.agent_result.status if response.agent_result is not None else "skipped"
    render_metric_cards(
        [
            {
                "label": "응답 상태",
                "value": response.status.upper(),
                "help": response.message,
            },
            {
                "label": "시퀀스 길이",
                "value": f"{len(response.original_sequence)} -> {len(response.edited_sequence)}",
                "help": "원본 / 수정 시퀀스 길이",
            },
            {
                "label": "신규 / 이탈",
                "value": f"{movement_counter.get('new', 0)} / {movement_counter.get('dropped', 0)}",
                "help": "Top-K 기준 신규 진입 / 이탈",
            },
            {
                "label": "Agent 상태",
                "value": agent_status.upper(),
                "help": f"{response_context_label}에서의 Agent 상태",
            },
        ]
    )

    if response.status == "degraded":
        st.warning(response.message)
    else:
        st.success(response.message)

    render_feature_cards(_build_compare_story_cards(response))

    st.markdown("## 추천 변화")
    render_section_caption("원본과 수정 시퀀스, 추천 결과, 장르 변화를 한 흐름으로 읽는다.")
    sequence_columns = st.columns(2)
    with sequence_columns[0]:
        render_sequence_table("원본 시퀀스", response.original_sequence)
    with sequence_columns[1]:
        render_sequence_table("수정 시퀀스", response.edited_sequence)

    recommendation_columns = st.columns(2)
    with recommendation_columns[0]:
        render_recommendation_table("수정 전 Top-K", response.before_recommendations)
        render_recommendation_gallery("수정 전 추천 카드", response.before_recommendations, limit=5)
    with recommendation_columns[1]:
        render_recommendation_table("수정 후 Top-K", response.after_recommendations)
        render_recommendation_gallery("수정 후 추천 카드", response.after_recommendations, limit=5)

    render_rank_change_table("순위 변화 요약", response.rank_changes)
    render_score_delta_table("점수 변화 요약", response)
    st.markdown("### 장르 변화")
    st.plotly_chart(build_genre_delta_figure(response.genre_deltas), width="stretch")

    st.markdown("---")
    st.markdown("## Attention 해석")
    render_section_caption("attention 축 라벨을 영화 제목으로 되돌려서 어느 문맥에 주목했는지 바로 읽을 수 있게 한다.")
    render_inline_note(
        "attention map은 마지막 추천 단계에서 어떤 과거 영화가 더 강한 문맥 단서로 쓰였는지 보여준다. "
        "해석은 score와 rank 변화와 함께 봐야 한다."
    )
    attention_columns = st.columns(2)
    attention_labels = {
        "original": _build_attention_axis_labels(response.original_sequence),
        "edited": _build_attention_axis_labels(response.edited_sequence),
    }
    for column, heatmap in zip(attention_columns, response.attentions, strict=True):
        with column:
            label = "원본" if heatmap.source == "original" else "수정 후"
            st.plotly_chart(
                build_attention_figure(
                    heatmap,
                    title=f"{label} Attention",
                    labels=attention_labels.get(heatmap.source),
                ),
                width="stretch",
            )
    _render_attention_focus_tables(response)
    render_agent_summary(
        response.agent_result,
        title="Agent 해석",
        empty_message="상단 입력창에 요청을 적고 Compare를 실행하면 heatmap 아래에 Agent 해석이 표시된다.",
    )
    if response.agent_result and response.agent_result.intent == "rerank_candidates" and response.agent_result.reranked_item_ids:
        _render_rerank_results(
            response,
            reranked_item_ids=response.agent_result.reranked_item_ids,
            title="Agent가 다시 본 추천 순서",
        )

    st.markdown("---")
    st.markdown("## 추가 질문")
    render_section_caption("같은 비교 결과를 바탕으로 이유를 더 묻거나, 장르 선호를 반영해 후보 순서를 다시 정리할 수 있다.")
    follow_up_columns = st.columns([5, 1.6])
    follow_up_columns[0].text_input(
        "질문",
        key="follow_up_user_request",
        placeholder="예: 왜 이 영화가 새로 들어왔는지 한 줄씩 정리해줘",
    )
    if follow_up_columns[1].button("질문 보내기", width="stretch"):
        _run_follow_up_agent_request(client, response)
    _render_prompt_examples(
        title="추가 질문 예시",
        session_key="follow_up_user_request",
        examples=[
            "왜 이 영화가 새로 들어왔는지 한 줄씩 정리해줘",
            "상위 3개 추천의 순위 변화를 설명해줘",
            "스릴러 장르를 더 선호하도록 다시 정리해줘",
        ],
        key_prefix="follow_up_prompt_example",
    )

    render_agent_summary(
        st.session_state.get("follow_up_agent_result"),
        title="추가 질문 응답",
        empty_message="질문을 보내면 같은 비교 결과를 바탕으로 바로 답한다.",
    )
    follow_up_agent_result = st.session_state.get("follow_up_agent_result")
    if (
        follow_up_agent_result is not None
        and follow_up_agent_result.intent == "rerank_candidates"
        and follow_up_agent_result.reranked_item_ids
    ):
        _render_rerank_results(
            response,
            reranked_item_ids=follow_up_agent_result.reranked_item_ids,
            title="추가 질문 기준 재정렬",
        )

    st.markdown("## 추천 영화 설명")
    recommendation_options = {
        f"{item.rank}. {item.canonical_title}": item.internal_item_id
        for item in response.after_recommendations
    }
    selected_label = st.selectbox(
        "설명할 추천 영화를 선택",
        options=list(recommendation_options.keys()),
        key="selected_explain_label",
    )
    if st.button("아이템 설명 요청", key="request_item_explanation", width="stretch"):
        _request_item_explanation(
            client,
            response,
            recommendation_options[selected_label],
        )

    render_item_explanation(st.session_state.get("item_explanation"))


def _render_compare_results(client: GatewayClient) -> None:
    """세션 상태에 저장된 custom compare 결과를 렌더링한다.

    Args:
        client: Gateway client.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        Gateway follow-up agent/explain 요청을 수행할 수 있다.
    """
    response = get_compare_response()
    if response is None:
        render_inline_note("비교를 실행하면 추천 전후 Top-K, 순위 변화, 장르 변화, attention, Agent 설명이 이 영역에 표시된다.")
        return
    _render_compare_dashboard(client, response, response_context_label="custom compare")


def _render_preset_mode(client: GatewayClient) -> None:
    """preset 사례 탐색 화면을 렌더링한다.

    Args:
        client: Gateway client.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        Gateway preset catalog 및 preset case 호출을 수행할 수 있다.
    """
    render_page_hero(
        title="Preset Case Library",
        eyebrow="Precomputed Cases",
        description="대표 사용자와 편집 시나리오별 사례를 모아 두고, 비교 결과를 같은 조건으로 다시 펼쳐 볼 수 있게 정리했다.",
        badges=["Preset Cases", "Family Explorer", "Ready For Demo"],
    )
    render_feature_cards(
        [
            {
                "kicker": "Recency",
                "title": "최근 몇 편을 제거해 최신 문맥 민감도를 본다",
                "body": "가장 마지막 영화들을 덜어냈을 때 추천이 얼마나 바뀌는지 확인한다.",
                "footer": "최근성 가설 검증에 적합하다.",
            },
            {
                "kicker": "Reorder",
                "title": "같은 영화 집합에서 순서만 바꿔 본다",
                "body": "내용은 그대로 두고 순서 정보만 바꿔 SASRec의 순서 민감도를 드러낸다.",
                "footer": "SASRec의 sequential bias를 설명하기 좋다.",
            },
            {
                "kicker": "Genre Removal",
                "title": "특정 장르를 빼서 추천 성향 변화를 본다",
                "body": "공통 장르 묶음을 제거하면 추천 후보군이 얼마나 재구성되는지 비교한다.",
                "footer": "메타데이터와 추천 변화가 함께 읽힌다.",
            },
        ]
    )

    try:
        catalog = client.preset_catalog()
    except GatewayClientError as error:
        st.error(str(error))
        return

    available_cases = sum(int(family["available_case_count"]) for family in catalog.families)
    render_metric_cards(
        [
            {
                "label": "데이터셋",
                "value": catalog.dataset,
                "help": "preset 사례를 계산한 데이터셋",
            },
            {
                "label": "시나리오 계열",
                "value": str(len(catalog.families)),
                "help": "활성 시나리오 family 수",
            },
            {
                "label": "준비된 사례",
                "value": str(available_cases),
                "help": "현재 바로 열 수 있는 preset case 수",
            },
            {
                "label": "대표 사용자",
                "value": str(len(catalog.candidate_users)),
                "help": "대표 사용자 후보 수",
            },
        ]
    )

    if catalog.status == "placeholder":
        st.warning(catalog.message)
    else:
        st.success(catalog.message)

    st.markdown("### 시나리오 계열 개요")
    family_columns = st.columns(min(3, max(len(catalog.families), 1)))
    for index, family in enumerate(catalog.families):
        with family_columns[index % len(family_columns)], st.container(border=True):
            st.markdown(f"**{family['family_id']}**")
            st.caption(str(family["description"]))
            st.write(f"schema v{family['case_schema_version']}")
            st.write(f"준비된 사례 수: {family['available_case_count']}")

    st.markdown("### 대표 사용자")
    st.dataframe(catalog.candidate_users, width="stretch", hide_index=True)

    st.markdown("### 사례 탐색")
    if not catalog.available_cases:
        render_inline_note("아직 실제 preset case 파일이 없어 catalog 구조만 표시한다.")
        return

    family_options = {family["family_id"]: family for family in catalog.families}
    selected_family = st.selectbox(
        "시나리오 계열",
        options=list(family_options.keys()),
        format_func=lambda family_id: (
            f"{family_id} · {family_options[family_id]['description']}"
        ),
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
    with st.container(border=True):
        st.markdown(f"**{selected_case['case_title']}**")
        st.write(selected_case["summary"])
        st.caption(
            f"raw user {selected_case['raw_user_id']} · "
            f"group {selected_case['user_group']} · "
            f"preset_id {selected_case['preset_id']}"
        )
        if selected_case.get("focus_genre"):
            st.caption(f"주요 장르 포인트: {selected_case['focus_genre']}")
    render_feature_cards(
        [
            {
                "kicker": "왜 이 사례를 보나",
                "title": selected_case["case_title"],
                "body": selected_case["summary"],
                "footer": f"family={selected_case['family_id']} / tags={', '.join(selected_case.get('tags', [])) or '-'}",
            },
            {
                "kicker": "사용자 맥락",
                "title": f"raw user {selected_case['raw_user_id']} · {selected_case['user_group']}",
                "body": "대표 사용자 풀에서 고른 사례라 같은 조건으로 다시 열어 비교할 수 있다.",
                "footer": f"preset_id={selected_case['preset_id']}",
            },
        ]
    )

    try:
        preset_response = client.preset_case(selected_preset_id)
    except GatewayClientError as error:
        st.error(str(error))
        return

    if preset_response.status != "available" or not preset_response.payload:
        render_inline_note(preset_response.message)
        return

    payload = dict(preset_response.payload)
    compare_payload = payload.get("compare_response")
    if not isinstance(compare_payload, dict):
        render_inline_note("preset case payload 안에 compare_response가 없어 결과를 표시할 수 없다.")
        return

    render_inline_note(str(payload.get("edit_description", preset_response.message)))
    if payload.get("attention_focus_summary"):
        render_inline_note(f"attention 해석 메모: {payload['attention_focus_summary']}")
    _render_compare_dashboard(
        client,
        GatewayCompareResponse.model_validate(compare_payload),
        response_context_label="preset case",
    )


def _render_custom_mode(client: GatewayClient) -> None:
    """custom compare 데모 페이지를 렌더링한다.

    Args:
        client: Gateway client.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        Gateway search/compare/agent/explain 호출을 수행할 수 있다.
    """
    render_page_hero(
        title="Custom Compare Studio",
        eyebrow="Live Sequence Editing",
        description="MovieLens 100K 시퀀스를 직접 바꾸고, 추천 변화와 attention, metadata, Agent 설명을 한 화면에서 이어서 확인한다.",
        badges=["SASRec", "Live Compare", "Agent Follow-up", "Metadata Cards"],
    )
    render_feature_cards(
        [
            {
                "kicker": "SASRec",
                "title": "추천 순위를 실제로 계산한다",
                "body": "원본 시퀀스와 수정 시퀀스를 각각 넣어 Top-K와 attention을 다시 계산한다.",
                "footer": "이 화면의 추천과 점수는 모두 모델 출력이다.",
            },
            {
                "kicker": "Metadata",
                "title": "영화 제목, 장르, 포스터, 개요를 붙인다",
                "body": "모델은 item id를 다루지만, 화면 표시와 해석을 위해 metadata 계층이 결과를 읽을 수 있는 카드로 바꾼다.",
                "footer": "title search와 추천 카드가 이 계층을 사용한다.",
            },
            {
                "kicker": "Agent",
                "title": "추천 변화의 이유를 정리하고 후보 순서도 다시 볼 수 있다",
                "body": (
                    "점수 변화, 순위 이동, metadata, attention 요약을 함께 읽어 설명을 만들고, "
                    "요청이 있으면 같은 후보군을 다른 기준으로 다시 정리한다."
                ),
                "footer": "추천 계산 자체는 유지하고 해석과 편집만 담당한다.",
            },
        ]
    )
    render_inline_note(
        "먼저 왼쪽에서 영화를 검색해 시퀀스를 만들고, Compare를 실행한 뒤 추천 변화·attention·Agent 설명을 순서대로 읽으면 된다."
    )
    if st.session_state.get("preset_message"):
        render_inline_note(f"기본 예시: {st.session_state['preset_message']}")

    top_columns = st.columns([1.2, 1.0])
    with top_columns[0]:
        _render_search_panel(client)
    with top_columns[1]:
        _render_compare_controls(client)

    builder_columns = st.columns(2)
    with builder_columns[0]:
        _render_sequence_editor(
            "original_sequence_items",
            title="원본 시퀀스",
            description="수정 전 컨텍스트다. 추천의 기준점 역할을 한다.",
        )
    with builder_columns[1]:
        _render_sequence_editor(
            "edited_sequence_items",
            title="수정 시퀀스",
            description="순서를 바꾸거나 영화를 추가·삭제해 추천 변화를 만든다.",
        )

    st.markdown("---")
    _render_compare_results(client)


def _render_sidebar(health_detail: str) -> str:
    """좌측 사이드바에 실행 상태와 모드 선택기를 그린다.

    Args:
        health_detail: Gateway health detail 문자열.

    Returns:
        str: 현재 선택된 데모 모드.

    Raises:
        없음.

    Side Effects:
        사이드바 입력 위젯을 생성한다.
    """
    with st.sidebar:
        st.markdown("## 보기 설정")
        st.code(health_detail, language="text")
        mode = st.radio(
            "화면 선택",
            options=["Custom", "Preset"],
            horizontal=False,
            format_func=lambda value: "Custom 직접 편집" if value == "Custom" else "Preset 사례 보기",
        )
        st.markdown("### 이 화면에서 볼 수 있는 것")
        st.markdown(
            """
            - 영화 검색으로 시퀀스 구성
            - 추천 전후 Top-K와 attention 확인
            - Agent 설명과 추가 질문 확인
            - preset 사례별 변화 패턴 비교
            """
        )
        return mode


def main() -> None:
    """Streamlit 메인 데모 페이지를 구성한다.

    Args:
        없음.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        Gateway 상태 조회와 사용자 상호작용에 따른 세션 상태 갱신을 수행한다.
    """
    st.set_page_config(
        page_title="SeqRec Agent Demo",
        page_icon="🎬",
        layout="wide",
    )
    apply_demo_theme()
    initialize_session_state()
    client = get_gateway_client()

    try:
        health = client.health()
    except GatewayClientError as error:
        st.error(str(error))
        st.stop()

    _bootstrap_demo_case(client)
    mode = _render_sidebar(health.detail)
    if mode == "Custom":
        _render_custom_mode(client)
    else:
        _render_preset_mode(client)


if __name__ == "__main__":
    main()
