"""Gateway orchestration 서비스.

inference·agent 백엔드를 호출하고, 그 결과에 영화 metadata를 결합해 Streamlit이 바로 쓸 payload로 만든다.
순위 변화, 장르 분포 변화, preset 사례 보강, 단건 아이템 설명 fallback을 한곳에서 처리한다.
"""

from __future__ import annotations

from collections import Counter

from src.services.common.catalog import CatalogStore, MovieCatalogRecord
from src.services.common.contracts import (
    AgentExplainItemRequest,
    AgentExplainItemResponse,
    AgentRunRequest,
    AgentRunResponse,
    GatewayCompareRequest,
    GatewayCompareResponse,
    GatewayPresetCatalogResponse,
    GatewayPresetResponse,
    GatewayRankChangeItem,
    GatewaySequenceItem,
    GatewayTitleSearchResponse,
    GenreDeltaItem,
    InferenceCompareRequest,
    InferenceCompareResponse,
    InferenceRecommendationItem,
    ItemRankChange,
    RecommendationItem,
)
from src.services.common.presets import PresetStore
from src.services.gateway.clients import AgentClient, InferenceClient


class GatewayService:
    """Gateway orchestration과 metadata 결합을 담당하는 서비스."""

    def __init__(
        self,
        *,
        catalog_store: CatalogStore,
        preset_store: PresetStore,
        inference_client: InferenceClient,
        agent_client: AgentClient,
    ) -> None:
        """GatewayService를 초기화한다.

        Args:
            catalog_store: metadata catalog 저장소.
            preset_store: preset manifest 저장소.
            inference_client: inference client.
            agent_client: agent client.

        Returns:
            None.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        self.catalog_store = catalog_store
        self.preset_store = preset_store
        self.inference_client = inference_client
        self.agent_client = agent_client

    def _record_or_placeholder(self, internal_item_id: int) -> MovieCatalogRecord:
        """catalog 레코드를 가져오거나 placeholder를 만든다.

        Args:
            internal_item_id: 내부 item id.

        Returns:
            MovieCatalogRecord: catalog 레코드 또는 placeholder.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        try:
            return self.catalog_store.get_record(internal_item_id)
        except KeyError:
            return MovieCatalogRecord(
                internal_item_id=internal_item_id,
                movielens_movie_id=str(internal_item_id),
                canonical_title=f"Item {internal_item_id}",
                raw_title=f"Item {internal_item_id}",
                release_year=None,
                genres=[],
                poster_url=None,
                overview=None,
            )

    def _build_sequence_items(self, item_ids: list[int]) -> list[GatewaySequenceItem]:
        """시퀀스 item id를 UI용 payload로 변환한다.

        Args:
            item_ids: 내부 item id 시퀀스.

        Returns:
            list[GatewaySequenceItem]: UI용 시퀀스 아이템 목록.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        sequence_items: list[GatewaySequenceItem] = []
        for position, item_id in enumerate(item_ids, start=1):
            record = self._record_or_placeholder(item_id)
            sequence_items.append(
                GatewaySequenceItem(
                    position=position,
                    internal_item_id=record.internal_item_id,
                    movielens_movie_id=record.movielens_movie_id,
                    canonical_title=record.canonical_title,
                    raw_title=record.raw_title,
                    release_year=record.release_year,
                    genres=record.genres,
                    poster_url=record.poster_url,
                    overview=record.overview,
                )
            )
        return sequence_items

    def _build_recommendation_items(self, items: list) -> list[RecommendationItem]:
        """Inference 추천 결과를 UI용 payload로 변환한다.

        Args:
            items: inference 추천 아이템 목록.

        Returns:
            list[RecommendationItem]: UI용 추천 아이템 목록.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        recommendations: list[RecommendationItem] = []
        for item in items:
            record = self._record_or_placeholder(item.internal_item_id)
            recommendations.append(
                RecommendationItem(
                    rank=item.rank,
                    internal_item_id=record.internal_item_id,
                    movielens_movie_id=record.movielens_movie_id,
                    canonical_title=record.canonical_title,
                    raw_title=record.raw_title,
                    release_year=record.release_year,
                    genres=record.genres,
                    poster_url=record.poster_url,
                    overview=record.overview,
                    score=item.score,
                )
            )
        return recommendations

    def _build_rank_changes(self, items: list[ItemRankChange]) -> list[GatewayRankChangeItem]:
        """Inference 순위 변화를 UI용 payload로 변환한다.

        Args:
            items: inference 순위 변화 목록.

        Returns:
            list[GatewayRankChangeItem]: UI용 순위 변화 목록.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        results: list[GatewayRankChangeItem] = []
        for item in items:
            record = self._record_or_placeholder(item.internal_item_id)
            results.append(
                GatewayRankChangeItem(
                    internal_item_id=record.internal_item_id,
                    movielens_movie_id=record.movielens_movie_id,
                    canonical_title=record.canonical_title,
                    raw_title=record.raw_title,
                    release_year=record.release_year,
                    genres=record.genres,
                    poster_url=record.poster_url,
                    overview=record.overview,
                    before_rank=item.before_rank,
                    after_rank=item.after_rank,
                    delta=item.delta,
                    movement=item.movement,
                )
            )
        return results

    def _build_genre_deltas(
        self,
        *,
        before_recommendations: list[RecommendationItem],
        after_recommendations: list[RecommendationItem],
    ) -> list[GenreDeltaItem]:
        """before/after 추천 장르 분포 변화를 계산한다.

        Args:
            before_recommendations: 수정 전 추천 목록.
            after_recommendations: 수정 후 추천 목록.

        Returns:
            list[GenreDeltaItem]: 장르별 변화 목록.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        before_counter = Counter(genre for item in before_recommendations for genre in item.genres)
        after_counter = Counter(genre for item in after_recommendations for genre in item.genres)
        all_genres = sorted(set(before_counter).union(after_counter))
        return [
            GenreDeltaItem(
                genre=genre,
                before_count=int(before_counter.get(genre, 0)),
                after_count=int(after_counter.get(genre, 0)),
                delta=int(after_counter.get(genre, 0) - before_counter.get(genre, 0)),
            )
            for genre in all_genres
        ]

    def _build_compare_message(
        self,
        *,
        inference_response,
        agent_result: AgentRunResponse | None,
    ) -> str:
        """custom compare 상단 요약 메시지를 구성한다.

        Args:
            inference_response: inference compare 응답.
            agent_result: compare에 포함된 agent 응답.

        Returns:
            str: UI 상단 배너에 노출할 요약 문장.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        movement_counter = Counter(change.movement for change in inference_response.rank_changes)
        summary_parts = [
            (
                "custom compare를 계산했다."
                f" before={len(inference_response.before_recommendations)}개,"
                f" after={len(inference_response.after_recommendations)}개"
            )
        ]

        if movement_counter.get("new", 0):
            summary_parts.append(f"신규 진입 {movement_counter['new']}개")
        if movement_counter.get("dropped", 0):
            summary_parts.append(f"이탈 {movement_counter['dropped']}개")
        if inference_response.original_truncated or inference_response.edited_truncated:
            summary_parts.append(f"max_seq_len={inference_response.max_seq_len} 기준으로 긴 시퀀스를 잘랐다")

        if agent_result is not None:
            if agent_result.status == "ok":
                summary_parts.append("Agent 설명을 함께 생성했다")
            elif agent_result.status == "blocked":
                summary_parts.append("Agent 요청은 guardrail에 의해 차단됐다")
            elif agent_result.status == "clarify":
                summary_parts.append("Agent가 추가 설명을 요청했다")
            elif agent_result.status == "unavailable":
                summary_parts.append("Agent는 사용할 수 없어 모델 결과만 유지했다")

        return " / ".join(summary_parts)

    def _default_preset_user_request(self, payload: dict[str, object]) -> str:
        """preset case를 설명할 기본 Agent 요청 문장을 만든다.

        Args:
            payload: preset case payload.

        Returns:
            str: preset case 요약용 기본 사용자 요청.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        case_title = str(payload.get("case_title", "preset 사례"))
        edit_description = str(payload.get("edit_description", "시퀀스 편집 효과"))
        return (
            f"{case_title} 사례를 자세히 설명해줘. "
            f"{edit_description}를 반영했을 때 추천이 어떻게 달라졌는지, "
            "점수 변화와 attention 이동까지 함께 정리해줘."
        )

    def _enrich_preset_payload(self, payload: dict[str, object]) -> dict[str, object]:
        """preset case payload에 누락된 Agent 설명을 채운다.

        Args:
            payload: 원본 preset case payload.

        Returns:
            dict[str, object]: 보강된 payload.

        Raises:
            없음.

        Side Effects:
            agent backend를 호출할 수 있다.
        """
        # compare 결과 자체가 없으면 보강할 게 없으므로 원본을 그대로 돌려준다.
        compare_payload = payload.get("compare_response")
        if not isinstance(compare_payload, dict):
            return payload

        # 이미 agent 설명이 채워져 있으면 다시 부르지 않는다.
        compare_response = GatewayCompareResponse.model_validate(compare_payload)
        if compare_response.agent_result is not None:
            return payload

        try:
            inference_compare_payload = InferenceCompareResponse.model_validate(
                {
                    "original_sequence": [item.internal_item_id for item in compare_response.original_sequence],
                    "edited_sequence": [item.internal_item_id for item in compare_response.edited_sequence],
                    "top_k": len(compare_response.after_recommendations),
                    "max_seq_len": compare_response.max_seq_len,
                    "original_truncated": compare_response.original_truncated,
                    "edited_truncated": compare_response.edited_truncated,
                    "before_recommendations": [
                        InferenceRecommendationItem(
                            rank=item.rank,
                            internal_item_id=item.internal_item_id,
                            score=item.score,
                        ).model_dump()
                        for item in compare_response.before_recommendations
                    ],
                    "after_recommendations": [
                        InferenceRecommendationItem(
                            rank=item.rank,
                            internal_item_id=item.internal_item_id,
                            score=item.score,
                        ).model_dump()
                        for item in compare_response.after_recommendations
                    ],
                    "rank_changes": [
                        ItemRankChange(
                            internal_item_id=item.internal_item_id,
                            before_rank=item.before_rank,
                            after_rank=item.after_rank,
                            delta=item.delta,
                            movement=item.movement,
                        ).model_dump()
                        for item in compare_response.rank_changes
                    ],
                    "attentions": [
                        attention.model_dump() if hasattr(attention, "model_dump") else attention
                        for attention in compare_response.attentions
                    ],
                }
            )
        # GatewayCompareResponse를 inference 스키마로 되돌리는 과정이 실패하면 보강을 포기하고 원본을 쓴다.
        except Exception:
            return payload

        try:
            agent_result = self.agent_client.run(
                AgentRunRequest(
                    user_request=self._default_preset_user_request(payload),
                    compare_payload=inference_compare_payload,
                )
            )
        # agent 호출 실패 시 unavailable 응답으로 채워 화면이 빈 채로 남지 않게 한다.
        except Exception:
            agent_result = AgentRunResponse(
                status="unavailable",
                intent="summarize_change",
                message="preset 사례용 Agent 설명을 생성하지 못해 모델 결과만 표시한다.",
            )

        payload_copy = dict(payload)
        compare_payload_copy = dict(compare_payload)
        compare_payload_copy["agent_result"] = agent_result.model_dump()
        payload_copy["compare_response"] = compare_payload_copy
        return payload_copy

    def get_preset_catalog(self) -> GatewayPresetCatalogResponse:
        """preset catalog 상태를 요약해 반환한다.

        Args:
            없음.

        Returns:
            GatewayPresetCatalogResponse: preset catalog 응답.

        Raises:
            없음.

        Side Effects:
            preset 디렉터리를 읽는다.
        """
        summary = self.preset_store.summarize()
        available_case_count = sum(int(family["available_case_count"]) for family in summary.families)
        status = "ready" if available_case_count > 0 else "placeholder"
        message = (
            "preset case artifact를 읽을 수 있다."
            if available_case_count > 0
            else "manifest는 준비돼 있지만 실제 preset case 본문은 아직 생성되지 않았다."
        )
        return GatewayPresetCatalogResponse(
            status=status,
            message=message,
            dataset=summary.dataset,
            families=summary.families,
            candidate_users=summary.candidate_users,
            available_cases=summary.available_cases,
        )

    def get_preset_case(self, preset_id: str) -> GatewayPresetResponse:
        """단일 preset case를 조회한다.

        Args:
            preset_id: `family/user/case` 형식 preset 식별자.

        Returns:
            GatewayPresetResponse: preset 조회 결과.

        Raises:
            없음.

        Side Effects:
            preset case 파일을 읽을 수 있다.
        """
        payload = self.preset_store.load_preset_case(preset_id)
        if payload is None:
            return GatewayPresetResponse(
                status="unavailable",
                preset_id=preset_id,
                message="현재 저장소에는 해당 preset case 본문이 없다.",
            )
        payload = self._enrich_preset_payload(payload)
        return GatewayPresetResponse(
            status="available",
            preset_id=preset_id,
            message=str(payload.get("summary", "preset 사례를 불러왔다.")),
            payload=payload,
        )

    def search_titles(self, query: str, *, limit: int = 10) -> GatewayTitleSearchResponse:
        """title-search 결과를 반환한다.

        Args:
            query: 검색 질의.
            limit: 반환 개수 상한.

        Returns:
            GatewayTitleSearchResponse: title-search 결과.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        items = self.catalog_store.search_titles(query, limit=limit)
        return GatewayTitleSearchResponse(
            query=query,
            total=len(items),
            items=items,
        )

    def compare(self, request: GatewayCompareRequest) -> GatewayCompareResponse:
        """custom compare 요청을 처리한다.

        Args:
            request: Gateway compare 요청 모델.

        Returns:
            GatewayCompareResponse: Streamlit이 바로 쓸 수 있는 compare 결과.

        Raises:
            ValueError: inference compare 입력 검증이 실패할 때 발생한다.
            httpx.HTTPError: backend HTTP 호출이 실패할 때 발생할 수 있다.

        Side Effects:
            inference/agent backend를 호출할 수 있다.
        """
        inference_response = self.inference_client.compare(
            InferenceCompareRequest(
                original_sequence=request.original_sequence,
                edited_sequence=request.edited_sequence,
                top_k=request.top_k,
            )
        )
        before_recommendations = self._build_recommendation_items(inference_response.before_recommendations)
        after_recommendations = self._build_recommendation_items(inference_response.after_recommendations)

        # user_request가 있을 때만 agent를 부른다. 비어 있으면 모델 추천 비교만 돌려준다.
        agent_result: AgentRunResponse | None = None
        if request.user_request:
            try:
                agent_result = self.agent_client.run(
                    AgentRunRequest(
                        user_request=request.user_request,
                        compare_payload=inference_response,
                    )
                )
            except Exception:
                # agent backend 실패는 치명 오류로 보지 않고 unavailable 응답으로 낮춰 화면을 유지한다.
                agent_result = AgentRunResponse(
                    status="unavailable",
                    intent="summarize_change",
                    message="Agent backend를 사용할 수 없어 추천 비교 결과만 반환한다.",
                )

        return GatewayCompareResponse(
            mode="custom",
            # agent가 unavailable로 떨어진 경우에만 degraded로 표시한다. 그 밖에는 ok.
            status="degraded" if agent_result and agent_result.status == "unavailable" else "ok",
            message=self._build_compare_message(
                inference_response=inference_response,
                agent_result=agent_result,
            ),
            max_seq_len=inference_response.max_seq_len,
            original_truncated=inference_response.original_truncated,
            edited_truncated=inference_response.edited_truncated,
            original_sequence=self._build_sequence_items(inference_response.original_sequence),
            edited_sequence=self._build_sequence_items(inference_response.edited_sequence),
            before_recommendations=before_recommendations,
            after_recommendations=after_recommendations,
            rank_changes=self._build_rank_changes(inference_response.rank_changes),
            genre_deltas=self._build_genre_deltas(
                before_recommendations=before_recommendations,
                after_recommendations=after_recommendations,
            ),
            attentions=inference_response.attentions,
            agent_result=agent_result,
            preset_status="unavailable",
        )

    def explain_item(self, request: AgentExplainItemRequest) -> AgentExplainItemResponse:
        """단일 추천 아이템 설명을 요청한다.

        Args:
            request: 아이템 설명 요청 모델.

        Returns:
            AgentExplainItemResponse: 아이템 설명 응답.

        Raises:
            httpx.HTTPError: backend HTTP 호출이 실패할 수 있다.

        Side Effects:
            agent backend를 호출할 수 있다.
        """
        try:
            return self.agent_client.explain_item(request)
        # agent 실패 시 metadata만으로 최소 설명 카드를 만들어 화면이 끊기지 않게 한다.
        except Exception:
            record = self._record_or_placeholder(request.internal_item_id)
            return AgentExplainItemResponse(
                status="unavailable",
                internal_item_id=request.internal_item_id,
                message=f"{record.canonical_title}에 대한 agent 설명을 가져오지 못했다.",
                highlights=[
                    f"장르: {', '.join(record.genres) if record.genres else '정보 없음'}",
                    f"개봉 연도: {record.release_year}" if record.release_year is not None else "개봉 연도 정보 없음",
                ],
            )
