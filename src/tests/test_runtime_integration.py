"""GatewayService 통합 테스트.

Agent 장애 시 degraded 우회, metadata 누락 시 placeholder title 대체,
preset placeholder와 explain-item fallback을 fake 백엔드로 검증한다.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.services.common import (
    AgentExplainItemRequest,
    AgentExplainItemResponse,
    AgentRunResponse,
    AttentionHeatmap,
    GatewayCompareRequest,
    InferenceCompareRequest,
    InferenceCompareResponse,
    InferenceRecommendationItem,
    ItemRankChange,
    MovieCatalogRecord,
    TitleSearchItem,
)
from src.services.common.presets import PresetCatalogSummary
from src.services.gateway.service import GatewayService


class FakeCatalogStore:
    """Gateway 통합 테스트용 최소 catalog 저장소.

    Args:
        없음.

    Returns:
        없음.

    Raises:
        없음.

    Side Effects:
        없음.
    """

    def __init__(self) -> None:
        """FakeCatalogStore를 초기화한다.

        Args:
            없음.

        Returns:
            None.

        Raises:
            없음.

        Side Effects:
            테스트용 레코드와 title-search 결과를 메모리에 구성한다.
        """
        self.records_by_item_id = {
            1: MovieCatalogRecord(
                internal_item_id=1,
                movielens_movie_id="1",
                canonical_title="Toy Story",
                raw_title="Toy Story (1995)",
                release_year=1995,
                genres=["Animation", "Children", "Comedy"],
                poster_url=None,
                overview=None,
            ),
            2: MovieCatalogRecord(
                internal_item_id=2,
                movielens_movie_id="2",
                canonical_title="GoldenEye",
                raw_title="GoldenEye (1995)",
                release_year=1995,
                genres=["Action", "Adventure", "Thriller"],
                poster_url=None,
                overview=None,
            ),
        }
        self.search_results = [
            TitleSearchItem(
                internal_item_id=1,
                movielens_movie_id="1",
                canonical_title="Toy Story",
                raw_title="Toy Story (1995)",
                release_year=1995,
                genres=["Animation", "Children", "Comedy"],
                score=100.0,
            )
        ]

    def get_record(self, internal_item_id: int) -> MovieCatalogRecord:
        """단일 catalog 레코드를 반환한다.

        Args:
            internal_item_id: 내부 item id.

        Returns:
            MovieCatalogRecord: 대응되는 테스트용 레코드.

        Raises:
            KeyError: item id가 없을 때 발생한다.

        Side Effects:
            없음.
        """
        return self.records_by_item_id[internal_item_id]

    def search_titles(self, query: str, *, limit: int = 10) -> list[TitleSearchItem]:
        """title-search 결과를 반환한다.

        Args:
            query: 검색 질의.
            limit: 반환 개수 상한.

        Returns:
            list[TitleSearchItem]: 테스트용 검색 결과.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        return self.search_results[:limit]


@dataclass
class FakePresetStore:
    """Gateway preset 테스트용 fake preset 저장소.

    Args:
        summary: 반환할 preset summary.
        cases: preset id별 case payload 매핑.

    Returns:
        없음.

    Raises:
        없음.

    Side Effects:
        없음.
    """

    summary: PresetCatalogSummary
    cases: dict[str, dict[str, object]]

    def summarize(self) -> PresetCatalogSummary:
        """preset summary를 반환한다.

        Args:
            없음.

        Returns:
            PresetCatalogSummary: 테스트용 preset summary.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        return self.summary

    def load_preset_case(self, preset_id: str) -> dict[str, object] | None:
        """단일 preset case를 반환한다.

        Args:
            preset_id: preset 식별자.

        Returns:
            dict[str, object] | None: case payload 또는 None.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        return self.cases.get(preset_id)


@dataclass
class FakeInferenceClient:
    """Gateway custom compare 테스트용 fake inference client.

    Args:
        response: compare 호출에 반환할 응답.

    Returns:
        없음.

    Raises:
        없음.

    Side Effects:
        없음.
    """

    response: InferenceCompareResponse

    def compare(self, request: InferenceCompareRequest) -> InferenceCompareResponse:
        """미리 준비된 compare 응답을 반환한다.

        Args:
            request: inference compare 요청 모델.

        Returns:
            InferenceCompareResponse: 테스트용 compare 응답.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        return self.response


@dataclass
class FakeAgentClient:
    """Gateway agent fallback 테스트용 fake agent client.

    Args:
        run_error: run 호출에서 발생시킬 예외. None이면 정상 응답을 반환한다.
        explain_error: explain_item 호출에서 발생시킬 예외. None이면 정상 응답을 반환한다.

    Returns:
        없음.

    Raises:
        없음.

    Side Effects:
        없음.
    """

    run_error: Exception | None = None
    explain_error: Exception | None = None

    def run(self, request) -> AgentRunResponse:
        """Agent run 응답 또는 예외를 반환한다.

        Args:
            request: agent run 요청 모델.

        Returns:
            AgentRunResponse: 테스트용 agent run 응답.

        Raises:
            Exception: 테스트용 예외를 그대로 재발생시킨다.

        Side Effects:
            없음.
        """
        if self.run_error is not None:
            raise self.run_error
        return AgentRunResponse(
            status="clarify",
            intent="clarify_request",
            message="더 구체적인 요청이 필요하다.",
        )

    def explain_item(self, request: AgentExplainItemRequest) -> AgentExplainItemResponse:
        """Agent explain 응답 또는 예외를 반환한다.

        Args:
            request: 아이템 설명 요청 모델.

        Returns:
            AgentExplainItemResponse: 테스트용 explain 응답.

        Raises:
            Exception: 테스트용 예외를 그대로 재발생시킨다.

        Side Effects:
            없음.
        """
        if self.explain_error is not None:
            raise self.explain_error
        return AgentExplainItemResponse(
            status="ok",
            internal_item_id=request.internal_item_id,
            message="설명 응답",
            highlights=["테스트 설명"],
        )


def _build_compare_response() -> InferenceCompareResponse:
    """Gateway 통합 테스트용 inference compare 응답을 만든다.

    Args:
        없음.

    Returns:
        InferenceCompareResponse: 테스트용 compare 응답.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    return InferenceCompareResponse(
        original_sequence=[1, 2],
        edited_sequence=[1, 999],
        top_k=5,
        max_seq_len=50,
        original_truncated=False,
        edited_truncated=False,
        before_recommendations=[
            InferenceRecommendationItem(rank=1, internal_item_id=2, score=0.8),
        ],
        after_recommendations=[
            InferenceRecommendationItem(rank=1, internal_item_id=999, score=0.9),
        ],
        rank_changes=[
            ItemRankChange(
                internal_item_id=999,
                before_rank=None,
                after_rank=1,
                delta=None,
                movement="new",
            )
        ],
        attentions=[
            AttentionHeatmap(source="original", item_ids=[1, 2], weights=[[0.5, 0.5], [0.4, 0.6]]),
            AttentionHeatmap(source="edited", item_ids=[1, 999], weights=[[0.6, 0.4], [0.3, 0.7]]),
        ],
    )


def _build_gateway_service(*, agent_client: FakeAgentClient) -> GatewayService:
    """테스트용 GatewayService를 생성한다.

    Args:
        agent_client: 주입할 fake agent client.

    Returns:
        GatewayService: 테스트용 gateway 서비스.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    preset_summary = PresetCatalogSummary(
        dataset="ml-100k",
        status="placeholder",
        families=[
            {
                "family_id": "recency",
                "description": "최근성 변화",
                "case_schema_version": 1,
                "available_case_count": 0,
                "available": False,
            }
        ],
        candidate_users=[
            {
                "preset_user_id": "preset_user_01",
                "raw_user_id": "1",
            }
        ],
    )
    return GatewayService(
        catalog_store=FakeCatalogStore(),
        preset_store=FakePresetStore(summary=preset_summary, cases={}),
        inference_client=FakeInferenceClient(response=_build_compare_response()),
        agent_client=agent_client,
    )


def test_gateway_service_degrades_when_agent_backend_fails() -> None:
    """custom compare 중 Agent 장애가 나면 degraded 응답으로 우회하는지 검증한다.

    기대 결과: status는 `degraded`이고 agent_result.status는 `unavailable`이다. compare 자체는 계속 응답한다.

    Args:
        없음.

    Returns:
        None.

    Raises:
        AssertionError: degraded fallback이 기대와 다를 때 발생한다.

    Side Effects:
        없음.
    """
    service = _build_gateway_service(agent_client=FakeAgentClient(run_error=RuntimeError("agent down")))

    response = service.compare(
        GatewayCompareRequest(
            original_sequence=[1, 2],
            edited_sequence=[1, 999],
            top_k=5,
            user_request="추천 변화 요약해줘",
        )
    )

    assert response.status == "degraded"
    assert response.agent_result is not None
    assert response.agent_result.status == "unavailable"


def test_gateway_service_uses_placeholder_when_metadata_record_is_missing() -> None:
    """metadata 일부가 누락돼도 placeholder title로 응답을 계속 만드는지 검증한다.

    기대 결과: status는 `ok`이고 metadata가 없는 item은 `Item 999` 형식의 placeholder 제목으로 채워진다.

    Args:
        없음.

    Returns:
        None.

    Raises:
        AssertionError: placeholder metadata가 기대와 다를 때 발생한다.

    Side Effects:
        없음.
    """
    service = _build_gateway_service(agent_client=FakeAgentClient())

    response = service.compare(
        GatewayCompareRequest(
            original_sequence=[1, 2],
            edited_sequence=[1, 999],
            top_k=5,
        )
    )

    assert response.status == "ok"
    assert response.after_recommendations[0].canonical_title == "Item 999"
    assert response.rank_changes[0].canonical_title == "Item 999"


def test_gateway_service_handles_preset_placeholder_and_explain_fallback() -> None:
    """preset placeholder와 explain-item fallback 동작을 함께 검증한다.

    기대 결과: preset catalog는 `placeholder`, preset case는 `unavailable`, explain은 `unavailable`로 정보 없음 안내를 낸다.

    Args:
        없음.

    Returns:
        None.

    Raises:
        AssertionError: preset 또는 explain fallback이 기대와 다를 때 발생한다.

    Side Effects:
        없음.
    """
    service = _build_gateway_service(agent_client=FakeAgentClient(explain_error=RuntimeError("agent down")))

    preset_catalog = service.get_preset_catalog()
    preset_case = service.get_preset_case("recency/preset_user_01/case_01")
    explain_response = service.explain_item(AgentExplainItemRequest(internal_item_id=999, sequence=[1, 999]))

    assert preset_catalog.status == "placeholder"
    assert preset_case.status == "unavailable"
    assert explain_response.status == "unavailable"
    assert "정보 없음" in explain_response.highlights[0]
