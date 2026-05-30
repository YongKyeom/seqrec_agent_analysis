"""Streamlit 화면 상태 테스트.

AppTest로 title-search 패널, custom compare 결과의 follow-up·explanation 연결,
preset placeholder 화면, Gateway 오류·blocked Agent 결과 표시를 검증한다.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from streamlit.testing.v1 import AppTest

from src.services.common import (
    AgentExplainItemRequest,
    AgentExplainItemResponse,
    AgentRunRequest,
    AgentRunResponse,
    AttentionHeatmap,
    GatewayCompareResponse,
    GatewayPresetCatalogResponse,
    GatewayPresetResponse,
    GatewayRankChangeItem,
    GatewaySequenceItem,
    GatewayTitleSearchResponse,
    GenreDeltaItem,
    HealthResponse,
    RecommendationItem,
    TitleSearchItem,
)
from src.ui.streamlit.client import GatewayClientError
from src.ui.streamlit.state.session import SequenceMovie


@dataclass
class FakeGatewayClient:
    """Streamlit AppTest용 fake Gateway client.

    Args:
        compare_response: compare 호출에 반환할 응답.
        preset_catalog_response: preset catalog 호출에 반환할 응답.
        preset_case_response: preset case 호출에 반환할 응답.
        title_search_response: title-search 호출에 반환할 응답.
        health_error: health 호출에서 발생시킬 예외. None이면 정상 응답을 반환한다.
        search_queries: search_titles 호출 질의를 기록하는 목록.
        run_requests: run_agent 호출 요청을 기록하는 목록.
        explain_requests: explain_item 호출 요청을 기록하는 목록.

    Returns:
        없음.

    Raises:
        없음.

    Side Effects:
        없음.
    """

    compare_response: GatewayCompareResponse | None = None
    preset_catalog_response: GatewayPresetCatalogResponse | None = None
    preset_case_response: GatewayPresetResponse | None = None
    title_search_response: GatewayTitleSearchResponse | None = None
    health_error: Exception | None = None
    search_queries: list[str] = field(default_factory=list)
    run_requests: list[AgentRunRequest] = field(default_factory=list)
    explain_requests: list[AgentExplainItemRequest] = field(default_factory=list)

    def health(self) -> HealthResponse:
        """Gateway health 응답을 반환한다.

        Args:
            없음.

        Returns:
            HealthResponse: 테스트용 health 응답.

        Raises:
            Exception: health_error가 설정된 경우 발생한다.

        Side Effects:
            없음.
        """
        if self.health_error is not None:
            raise self.health_error
        return HealthResponse(service="gateway", status="ok", detail="backend_mode=direct")

    def search_titles(self, query: str, *, limit: int = 8) -> GatewayTitleSearchResponse:
        """title-search 결과를 반환한다.

        Args:
            query: 검색 질의.
            limit: 반환 개수 상한.

        Returns:
            GatewayTitleSearchResponse: 테스트용 검색 결과.

        Raises:
            없음.

        Side Effects:
            호출 질의를 메모리에 기록한다.
        """
        self.search_queries.append(query)
        return self.title_search_response or GatewayTitleSearchResponse(query=query, total=0, items=[])

    def compare(self, request) -> GatewayCompareResponse:
        """compare 응답을 반환한다.

        Args:
            request: compare 요청 모델.

        Returns:
            GatewayCompareResponse: 테스트용 compare 응답.

        Raises:
            AssertionError: compare_response가 없을 때 발생한다.

        Side Effects:
            없음.
        """
        assert self.compare_response is not None
        return self.compare_response

    def run_agent(self, request: AgentRunRequest) -> AgentRunResponse:
        """follow-up Agent 응답을 반환한다.

        Args:
            request: Agent run 요청.

        Returns:
            AgentRunResponse: 테스트용 follow-up 응답.

        Raises:
            없음.

        Side Effects:
            호출 요청을 메모리에 기록한다.
        """
        self.run_requests.append(request)
        return AgentRunResponse(
            status="ok",
            intent="summarize_change",
            message="follow-up answer",
            highlights=["추가 요약 1", "추가 요약 2"],
        )

    def explain_item(self, request: AgentExplainItemRequest) -> AgentExplainItemResponse:
        """item explanation 응답을 반환한다.

        Args:
            request: item explanation 요청.

        Returns:
            AgentExplainItemResponse: 테스트용 explanation 응답.

        Raises:
            없음.

        Side Effects:
            호출 요청을 메모리에 기록한다.
        """
        self.explain_requests.append(request)
        return AgentExplainItemResponse(
            status="ok",
            internal_item_id=request.internal_item_id,
            message="설명 응답",
            highlights=["설명 포인트 1", "설명 포인트 2"],
        )

    def preset_catalog(self) -> GatewayPresetCatalogResponse:
        """preset catalog 응답을 반환한다.

        Args:
            없음.

        Returns:
            GatewayPresetCatalogResponse: 테스트용 preset catalog 응답.

        Raises:
            AssertionError: preset_catalog_response가 없을 때 발생한다.

        Side Effects:
            없음.
        """
        assert self.preset_catalog_response is not None
        return self.preset_catalog_response

    def preset_case(self, preset_id: str) -> GatewayPresetResponse:
        """preset case 응답을 반환한다.

        Args:
            preset_id: preset 식별자.

        Returns:
            GatewayPresetResponse: 테스트용 preset case 응답.

        Raises:
            AssertionError: preset_case_response가 없을 때 발생한다.

        Side Effects:
            없음.
        """
        assert self.preset_case_response is not None
        return self.preset_case_response


def _build_compare_response(*, agent_status: str = "ok") -> GatewayCompareResponse:
    """Streamlit 화면 테스트용 compare 응답을 만든다.

    Args:
        agent_status: compare 시점 agent 상태 코드.

    Returns:
        GatewayCompareResponse: 테스트용 compare 응답.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    if agent_status == "blocked":
        agent_result = AgentRunResponse(
            status="blocked",
            intent="unsupported_request",
            message="차단된 요청이다.",
            guardrail_triggered=True,
            blocked_reason="prompt_injection",
        )
    else:
        agent_result = AgentRunResponse(
            status="ok",
            intent="summarize_change",
            message="변화 요약",
            highlights=["신규 진입 1개", "장르 분포 변화"],
        )

    return GatewayCompareResponse(
        mode="custom",
        status="ok",
        message="custom compare를 계산했다. / 신규 진입 1개 / Agent 설명을 함께 생성했다",
        max_seq_len=50,
        original_truncated=False,
        edited_truncated=False,
        original_sequence=[
            GatewaySequenceItem(
                position=1,
                internal_item_id=1,
                movielens_movie_id="1",
                canonical_title="Toy Story",
                raw_title="Toy Story (1995)",
                release_year=1995,
                genres=["Animation", "Children", "Comedy"],
                poster_url=None,
                overview=None,
            ),
            GatewaySequenceItem(
                position=2,
                internal_item_id=2,
                movielens_movie_id="2",
                canonical_title="GoldenEye",
                raw_title="GoldenEye (1995)",
                release_year=1995,
                genres=["Action", "Adventure"],
                poster_url=None,
                overview=None,
            ),
        ],
        edited_sequence=[
            GatewaySequenceItem(
                position=1,
                internal_item_id=1,
                movielens_movie_id="1",
                canonical_title="Toy Story",
                raw_title="Toy Story (1995)",
                release_year=1995,
                genres=["Animation", "Children", "Comedy"],
                poster_url=None,
                overview=None,
            ),
            GatewaySequenceItem(
                position=2,
                internal_item_id=3,
                movielens_movie_id="3",
                canonical_title="Four Rooms",
                raw_title="Four Rooms (1995)",
                release_year=1995,
                genres=["Comedy"],
                poster_url=None,
                overview=None,
            ),
        ],
        before_recommendations=[
            RecommendationItem(
                rank=1,
                internal_item_id=4,
                movielens_movie_id="4",
                canonical_title="Get Shorty",
                raw_title="Get Shorty (1995)",
                release_year=1995,
                genres=["Comedy", "Crime"],
                poster_url=None,
                overview=None,
                score=0.77,
            )
        ],
        after_recommendations=[
            RecommendationItem(
                rank=1,
                internal_item_id=5,
                movielens_movie_id="5",
                canonical_title="Copycat",
                raw_title="Copycat (1995)",
                release_year=1995,
                genres=["Crime", "Thriller"],
                poster_url=None,
                overview=None,
                score=0.81,
            )
        ],
        rank_changes=[
            GatewayRankChangeItem(
                internal_item_id=5,
                movielens_movie_id="5",
                canonical_title="Copycat",
                raw_title="Copycat (1995)",
                release_year=1995,
                genres=["Crime", "Thriller"],
                poster_url=None,
                overview=None,
                before_rank=None,
                after_rank=1,
                delta=None,
                movement="new",
            )
        ],
        genre_deltas=[
            GenreDeltaItem(genre="Comedy", before_count=1, after_count=0, delta=-1),
            GenreDeltaItem(genre="Crime", before_count=1, after_count=1, delta=0),
        ],
        attentions=[
            AttentionHeatmap(source="original", item_ids=[1, 2], weights=[[0.6, 0.4], [0.3, 0.7]]),
            AttentionHeatmap(source="edited", item_ids=[1, 3], weights=[[0.7, 0.3], [0.4, 0.6]]),
        ],
        agent_result=agent_result,
        preset_status="unavailable",
    )


def _build_title_search_response() -> GatewayTitleSearchResponse:
    """title-search 응답을 만든다.

    Args:
        없음.

    Returns:
        GatewayTitleSearchResponse: 테스트용 title-search 응답.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    return GatewayTitleSearchResponse(
        query="toy story",
        total=1,
        items=[
            TitleSearchItem(
                internal_item_id=1,
                movielens_movie_id="1",
                canonical_title="Toy Story",
                raw_title="Toy Story (1995)",
                release_year=1995,
                genres=["Animation", "Children", "Comedy"],
                score=100.0,
            )
        ],
    )


def _build_preset_catalog_response() -> GatewayPresetCatalogResponse:
    """preset catalog 응답을 만든다.

    Args:
        없음.

    Returns:
        GatewayPresetCatalogResponse: 테스트용 preset catalog 응답.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    return GatewayPresetCatalogResponse(
        status="placeholder",
        message="manifest는 준비돼 있지만 실제 preset case 본문은 아직 생성되지 않았다.",
        dataset="ml-100k",
        families=[
            {
                "family_id": "recency",
                "description": "최근성 변화",
                "case_schema_version": 1,
                "available_case_count": 0,
                "available": False,
            }
        ],
        candidate_users=[{"preset_user_id": "preset_user_01", "raw_user_id": "1"}],
    )


def _run_streamlit_app(fake_client, seeded_state=None) -> None:
    """AppTest 안에서 메인 Streamlit 앱을 실행한다.

    Args:
        fake_client: 주입할 fake Gateway client.
        seeded_state: 사전 주입할 session state.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        앱 모듈의 `get_gateway_client` 함수를 임시로 대체한다.
    """
    import streamlit as st

    import src.ui.streamlit.app as app_module

    original_get_gateway_client = app_module.get_gateway_client
    try:
        if seeded_state:
            for key, value in seeded_state.items():
                st.session_state[key] = value

        app_module.get_gateway_client = lambda: fake_client
        app_module.main()
    finally:
        app_module.get_gateway_client = original_get_gateway_client


def _button_by_label(app_test: AppTest, label: str):
    """label 기준으로 button element를 찾는다.

    Args:
        app_test: Streamlit AppTest 인스턴스.
        label: 찾을 버튼 라벨.

    Returns:
        Button: 대응되는 button element.

    Raises:
        LookupError: 해당 라벨 버튼이 없을 때 발생한다.

    Side Effects:
        없음.
    """
    for button in app_test.button:
        if button.proto.label == label:
            return button
    raise LookupError(label)


def _text_input_by_label(app_test: AppTest, label: str):
    """label 기준으로 text_input element를 찾는다.

    Args:
        app_test: Streamlit AppTest 인스턴스.
        label: 찾을 text_input 라벨.

    Returns:
        TextInput: 대응되는 text_input element.

    Raises:
        LookupError: 해당 라벨 text_input이 없을 때 발생한다.

    Side Effects:
        없음.
    """
    for text_input in app_test.text_input:
        if text_input.proto.label == label:
            return text_input
    raise LookupError(label)


def test_streamlit_search_panel_calls_gateway_and_renders_results() -> None:
    """title-search 패널이 Gateway를 호출하고 결과를 표시하는지 검증한다.

    기대 결과: 입력한 질의로 Gateway를 한 번 호출하고 검색 결과 제목이 화면 markdown에 표시된다.

    Args:
        없음.

    Returns:
        None.

    Raises:
        AssertionError: 화면 출력이 기대와 다를 때 발생한다.

    Side Effects:
        fake Gateway client의 호출 기록이 갱신된다.
    """
    fake_client = FakeGatewayClient(
        title_search_response=_build_title_search_response(),
        preset_catalog_response=_build_preset_catalog_response(),
        preset_case_response=GatewayPresetResponse(status="unavailable", preset_id="x", message="없음"),
    )
    app_test = AppTest.from_function(_run_streamlit_app, args=(fake_client, None))
    app_test.run()

    _text_input_by_label(app_test, "검색어").set_value("toy story")
    app_test = _button_by_label(app_test, "검색 실행").click().run()

    assert fake_client.search_queries == ["toy story"]
    assert any("Toy Story" in markdown.value for markdown in app_test.markdown)


def test_streamlit_custom_view_renders_compare_follow_up_and_explanation() -> None:
    """compare 결과가 있는 custom 화면에서 follow-up과 explanation이 연결되는지 검증한다.

    기대 결과: compare 성공 메시지가 뜨고, 질문 전송이 run_agent를 한 번 호출해 follow-up 답을 표시한다.
    아이템 설명 요청은 explain을 한 번 호출해 설명을 표시한다.

    Args:
        없음.

    Returns:
        None.

    Raises:
        AssertionError: compare/follow-up/explain 출력이 기대와 다를 때 발생한다.

    Side Effects:
        fake Gateway client의 run/explain 호출 기록이 갱신된다.
    """
    fake_client = FakeGatewayClient(
        compare_response=_build_compare_response(),
        title_search_response=_build_title_search_response(),
        preset_catalog_response=_build_preset_catalog_response(),
        preset_case_response=GatewayPresetResponse(status="unavailable", preset_id="x", message="없음"),
    )
    seeded_state = {
        "compare_response": _build_compare_response(),
        "original_sequence_items": [
            SequenceMovie(
                internal_item_id=1,
                canonical_title="Toy Story",
                raw_title="Toy Story (1995)",
                release_year=1995,
                genres=["Animation", "Children", "Comedy"],
            )
        ],
        "edited_sequence_items": [
            SequenceMovie(
                internal_item_id=3,
                canonical_title="Four Rooms",
                raw_title="Four Rooms (1995)",
                release_year=1995,
                genres=["Comedy"],
            )
        ],
    }
    app_test = AppTest.from_function(_run_streamlit_app, args=(fake_client, seeded_state))
    app_test.run()

    assert any("custom compare를 계산했다." in success.value for success in app_test.success)
    _text_input_by_label(app_test, "질문").set_value("추가 요약해줘")
    app_test = _button_by_label(app_test, "질문 보내기").click().run()
    assert len(fake_client.run_requests) == 1
    assert any("follow-up answer" in markdown.value for markdown in app_test.markdown)

    app_test = _button_by_label(app_test, "아이템 설명 요청").click().run()
    assert len(fake_client.explain_requests) == 1
    assert any("설명 응답" in info.value for info in app_test.info)


def test_streamlit_preset_view_renders_placeholder_catalog() -> None:
    """preset 화면이 placeholder 상태와 catalog 정보를 렌더링하는지 검증한다.

    기대 결과: placeholder 안내 경고가 뜨고 catalog 정보가 dataframe으로 한 개 이상 렌더링된다.

    Args:
        없음.

    Returns:
        None.

    Raises:
        AssertionError: preset placeholder 출력이 기대와 다를 때 발생한다.

    Side Effects:
        없음.
    """
    fake_client = FakeGatewayClient(
        preset_catalog_response=_build_preset_catalog_response(),
        preset_case_response=GatewayPresetResponse(
            status="unavailable",
            preset_id="recency/preset_user_01/case_01",
            message="현재 저장소에는 해당 preset case 본문이 없다.",
        ),
        title_search_response=_build_title_search_response(),
    )
    app_test = AppTest.from_function(_run_streamlit_app, args=(fake_client, None))
    app_test.run()

    app_test.radio[0].set_value("Preset")
    app_test = app_test.run()

    assert any("manifest는 준비돼 있지만" in warning.value for warning in app_test.warning)
    assert len(app_test.dataframe) >= 1


def test_streamlit_shows_gateway_error_when_health_fails() -> None:
    """Gateway health 실패 시 메인 화면이 오류 메시지로 멈추는지 검증한다.

    기대 결과: "Gateway에 연결하지 못했습니다" 오류 메시지가 화면에 표시된다.

    Args:
        없음.

    Returns:
        None.

    Raises:
        AssertionError: 오류 메시지가 기대와 다를 때 발생한다.

    Side Effects:
        없음.
    """
    fake_client = FakeGatewayClient(health_error=GatewayClientError("Gateway에 연결하지 못했습니다"))
    app_test = AppTest.from_function(_run_streamlit_app, args=(fake_client, None))
    app_test.run()

    assert any("Gateway에 연결하지 못했습니다" in error.value for error in app_test.error)


def test_streamlit_blocked_agent_result_is_visible() -> None:
    """blocked Agent 결과가 경고 카드로 표시되는지 검증한다.

    기대 결과: 차단 사유 메시지가 화면 오류 영역에 노출된다.

    Args:
        없음.

    Returns:
        None.

    Raises:
        AssertionError: blocked 출력이 기대와 다를 때 발생한다.

    Side Effects:
        없음.
    """
    fake_client = FakeGatewayClient(
        compare_response=_build_compare_response(agent_status="blocked"),
        preset_catalog_response=_build_preset_catalog_response(),
        preset_case_response=GatewayPresetResponse(status="unavailable", preset_id="x", message="없음"),
    )
    seeded_state = {
        "compare_response": _build_compare_response(agent_status="blocked"),
    }
    app_test = AppTest.from_function(_run_streamlit_app, args=(fake_client, seeded_state))
    app_test.run()

    assert any("차단된 요청이다." in error.value for error in app_test.error)
