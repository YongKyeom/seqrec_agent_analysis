"""Streamlit 세션 상태 도우미.

원본·수정 시퀀스, 검색 결과, compare 응답 같은 화면 상태를 st.session_state에 보관하고
추가·이동·삭제·복사·조회 함수를 제공한다. 화면 위젯이 공유하는 상태의 단일 진입점이다.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Literal, TypedDict

import streamlit as st

from src.services.common import GatewayCompareResponse, GatewaySequenceItem, TitleSearchItem


class SequenceMovie(TypedDict):
    """UI 세션 상태에 저장할 시퀀스 아이템 표현.

    Attributes:
        internal_item_id: SASRec 내부 item id.
        canonical_title: 표시용 정규화 제목.
        raw_title: MovieLens 원본 제목.
        release_year: 개봉 연도. 없으면 None.
        genres: 장르 문자열 목록.
    """

    internal_item_id: int
    canonical_title: str
    raw_title: str
    release_year: int | None
    genres: list[str]


SequenceKey = Literal["original_sequence_items", "edited_sequence_items"]


def initialize_session_state() -> None:
    """Streamlit 세션 상태 기본값을 초기화한다.

    Args:
        없음.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        `st.session_state`에 기본 키를 채운다.
    """
    defaults = {
        "original_sequence_items": [],
        "edited_sequence_items": [],
        "search_results": [],
        "compare_response": None,
        "item_explanation": None,
        "follow_up_agent_result": None,
        "preset_message": None,
        "demo_case_bootstrapped": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def build_sequence_movie(item: TitleSearchItem) -> SequenceMovie:
    """title-search 결과를 시퀀스 저장 형식으로 변환한다.

    Args:
        item: title-search 결과 아이템.

    Returns:
        SequenceMovie: 세션 상태에 저장할 시퀀스 아이템.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    return SequenceMovie(
        internal_item_id=item.internal_item_id,
        canonical_title=item.canonical_title,
        raw_title=item.raw_title,
        release_year=item.release_year,
        genres=list(item.genres),
    )


def build_sequence_movie_from_gateway(item: GatewaySequenceItem) -> SequenceMovie:
    """Gateway 시퀀스 아이템을 세션 상태 형식으로 변환한다.

    Args:
        item: Gateway compare 응답의 시퀀스 아이템.

    Returns:
        SequenceMovie: 세션 상태에 저장할 시퀀스 아이템.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    return SequenceMovie(
        internal_item_id=item.internal_item_id,
        canonical_title=item.canonical_title,
        raw_title=item.raw_title,
        release_year=item.release_year,
        genres=list(item.genres),
    )


def get_sequence_items(sequence_key: SequenceKey) -> list[SequenceMovie]:
    """세션 상태에서 시퀀스 아이템 목록을 반환한다.

    Args:
        sequence_key: 대상 시퀀스 키.

    Returns:
        list[SequenceMovie]: 현재 시퀀스 아이템 목록.

    Raises:
        KeyError: 세션 상태가 초기화되지 않았을 때 발생할 수 있다.

    Side Effects:
        없음.
    """
    return list(st.session_state[sequence_key])


def add_sequence_item(sequence_key: SequenceKey, item: TitleSearchItem) -> None:
    """검색 결과 아이템을 지정한 시퀀스 끝에 추가한다.

    Args:
        sequence_key: 대상 시퀀스 키.
        item: 추가할 검색 결과 아이템.

    Returns:
        None.

    Raises:
        KeyError: 세션 상태가 초기화되지 않았을 때 발생할 수 있다.

    Side Effects:
        세션 상태의 시퀀스 목록이 변경된다.
    """
    items = get_sequence_items(sequence_key)
    items.append(build_sequence_movie(item))
    st.session_state[sequence_key] = items


def move_sequence_item(sequence_key: SequenceKey, index: int, offset: int) -> None:
    """시퀀스 내부 아이템 순서를 이동한다.

    Args:
        sequence_key: 대상 시퀀스 키.
        index: 현재 위치.
        offset: 이동 오프셋. 음수면 위, 양수면 아래.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        세션 상태의 시퀀스 순서를 변경한다.
    """
    items = get_sequence_items(sequence_key)
    target_index = index + offset
    if index < 0 or index >= len(items):
        return
    if target_index < 0 or target_index >= len(items):
        return

    items[index], items[target_index] = items[target_index], items[index]
    st.session_state[sequence_key] = items


def remove_sequence_item(sequence_key: SequenceKey, index: int) -> None:
    """시퀀스에서 특정 아이템을 제거한다.

    Args:
        sequence_key: 대상 시퀀스 키.
        index: 제거할 위치.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        세션 상태의 시퀀스 목록이 변경된다.
    """
    items = get_sequence_items(sequence_key)
    if index < 0 or index >= len(items):
        return

    del items[index]
    st.session_state[sequence_key] = items


def clear_sequence(sequence_key: SequenceKey) -> None:
    """시퀀스 목록을 비운다.

    Args:
        sequence_key: 대상 시퀀스 키.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        세션 상태의 시퀀스 목록이 초기화된다.
    """
    st.session_state[sequence_key] = []


def copy_original_to_edited() -> None:
    """원본 시퀀스를 수정 시퀀스로 복사한다.

    Args:
        없음.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        `edited_sequence_items` 값이 갱신된다.
    """
    st.session_state["edited_sequence_items"] = deepcopy(st.session_state["original_sequence_items"])


def set_search_results(items: list[TitleSearchItem]) -> None:
    """title-search 결과를 세션 상태에 저장한다.

    Args:
        items: 검색 결과 아이템 목록.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        세션 상태의 검색 결과가 갱신된다.
    """
    st.session_state["search_results"] = items


def set_sequence_items_from_gateway(sequence_key: SequenceKey, items: list[GatewaySequenceItem]) -> None:
    """Gateway compare 응답 시퀀스를 세션 상태에 저장한다.

    Args:
        sequence_key: 대상 시퀀스 키.
        items: Gateway compare 시퀀스 아이템 목록.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        세션 상태의 시퀀스 목록이 갱신된다.
    """
    st.session_state[sequence_key] = [
        build_sequence_movie_from_gateway(item)
        for item in items
    ]


def set_compare_response(response: GatewayCompareResponse | None) -> None:
    """compare 응답을 세션 상태에 저장한다.

    Args:
        response: 저장할 compare 응답. 실패 시 None.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        세션 상태의 compare 응답이 갱신된다.
    """
    st.session_state["compare_response"] = response


def get_compare_response() -> GatewayCompareResponse | None:
    """세션 상태에 저장된 compare 응답을 반환한다.

    Args:
        없음.

    Returns:
        GatewayCompareResponse | None: 최근 compare 응답.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    return st.session_state.get("compare_response")


def extract_internal_item_ids(sequence_key: SequenceKey) -> list[int]:
    """세션 상태 시퀀스를 Gateway 요청용 item id 목록으로 변환한다.

    Args:
        sequence_key: 대상 시퀀스 키.

    Returns:
        list[int]: 내부 item id 목록.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    return [int(item["internal_item_id"]) for item in get_sequence_items(sequence_key)]
