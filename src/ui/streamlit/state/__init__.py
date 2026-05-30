"""Streamlit session state 도우미.

원본·수정 시퀀스, 검색 결과, compare 응답 등 화면 위젯이 공유하는 상태를
`st.session_state`에 보관하고 추가·이동·삭제·복사·조회 함수를 한 곳에서 내보낸다.
"""

from src.ui.streamlit.state.session import (
    SequenceKey,
    SequenceMovie,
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
)

__all__ = [
    "SequenceKey",
    "SequenceMovie",
    "add_sequence_item",
    "clear_sequence",
    "copy_original_to_edited",
    "extract_internal_item_ids",
    "get_compare_response",
    "get_sequence_items",
    "initialize_session_state",
    "move_sequence_item",
    "remove_sequence_item",
    "set_compare_response",
    "set_search_results",
]
