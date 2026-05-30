"""task별 `create_agent`를 LangGraph로 라우팅하는 설명 오케스트레이터.

intent 분류 결과에 따라 summary, rerank, clarify, unsupported 노드로 분기한다.
각 task agent는 구조화 응답을 돌려주고, 계약에 맞게 보정한 뒤 반환한다.
"""

from __future__ import annotations

import base64
import json
import time
from typing import Any, TypedDict

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.messages.content import create_image_block, create_text_block
from langgraph.graph import END, START, StateGraph

from src.services.agent.middleware import build_agent_middleware, detect_prompt_injection
from src.services.agent.prompts import EXPLAIN_SYSTEM_PROMPT, INTENT_ROUTER_SYSTEM_PROMPT, RERANK_SYSTEM_PROMPT, SUMMARY_SYSTEM_PROMPT
from src.services.common import (
    AgentExplainItemRequest,
    AgentExplainItemResponse,
    AgentIntentResponse,
    AgentRunRequest,
    AgentRunResponse,
    CatalogStore,
    InferenceCompareResponse,
    build_attention_visualization,
    build_score_delta_records,
)


class AgentGraphState(TypedDict, total=False):
    """Agent run 라우팅을 위한 LangGraph 상태.

    Attributes:
        user_request: 사용자 자연어 요청.
        compare_payload: 추천 before/after 비교 결과. 없으면 None.
        intent_response: intent_router 노드가 채우는 intent 분류 결과.
        run_response: task 노드가 채우는 최종 run 응답.
    """

    user_request: str
    compare_payload: InferenceCompareResponse | None
    intent_response: AgentIntentResponse
    run_response: AgentRunResponse


class SeqRecAgentGraph:
    """`create_agent` 기반 task agent들을 LangGraph로 라우팅하는 오케스트레이터."""

    STRUCTURED_RETRY_COUNT = 3

    def __init__(self, *, catalog_store: CatalogStore, model_name: str, debug: bool = False) -> None:
        """SeqRecAgentGraph를 초기화한다.

        Args:
            catalog_store: metadata catalog 저장소.
            model_name: provider prefix를 포함한 LangChain model 식별자.
            debug: LangGraph debug 출력 여부.

        Returns:
            None.

        Raises:
            없음.

        Side Effects:
            task별 `create_agent`와 run graph를 초기화한다.
        """
        self.catalog_store = catalog_store
        self.model_name = model_name
        self.debug = debug
        self.middleware = build_agent_middleware()

        # 각 task를 독립된 create_agent로 두면 이후 provider 교체와 멀티 에이전트 확장이 단순해진다.
        self.intent_agent = create_agent(
            model=model_name,
            tools=[],
            system_prompt=INTENT_ROUTER_SYSTEM_PROMPT,
            middleware=self.middleware,
            response_format=AgentIntentResponse,
            debug=debug,
            name="seqrec_intent_router",
        )
        self.summary_agent = create_agent(
            model=model_name,
            tools=[],
            system_prompt=SUMMARY_SYSTEM_PROMPT,
            middleware=self.middleware,
            response_format=AgentRunResponse,
            debug=debug,
            name="seqrec_summary_agent",
        )
        self.rerank_agent = create_agent(
            model=model_name,
            tools=[],
            system_prompt=RERANK_SYSTEM_PROMPT,
            middleware=self.middleware,
            response_format=AgentRunResponse,
            debug=debug,
            name="seqrec_rerank_agent",
        )
        self.explain_agent = create_agent(
            model=model_name,
            tools=[],
            system_prompt=EXPLAIN_SYSTEM_PROMPT,
            middleware=self.middleware,
            response_format=AgentExplainItemResponse,
            debug=debug,
            name="seqrec_explain_agent",
        )
        self.run_graph = self._build_run_graph()

    def _invoke_structured(
        self,
        agent_graph: Any,
        *,
        prompt_text: str,
        image_payloads: list[tuple[bytes, str]] | None = None,
    ) -> Any:
        """`create_agent` 결과에서 구조화 응답만 추출한다.

        Args:
            agent_graph: `create_agent`가 반환한 compiled graph.
            prompt_text: user message 본문.
            image_payloads: `(image_bytes, mime_type)` 목록. 없으면 텍스트만 전달한다.

        Returns:
            object: `response_format`으로 검증된 구조화 응답 객체.

        Raises:
            RuntimeError: 재시도 이후에도 구조화 응답이 비어 있거나 검증이 실패할 때 발생한다.

        Side Effects:
            모델 호출을 수행하며, 필요 시 한 번 더 재시도한다.
        """
        last_error: Exception | None = None
        for retry_index in range(self.STRUCTURED_RETRY_COUNT):
            try:
                content_blocks = [create_text_block(prompt_text)]
                for image_bytes, mime_type in image_payloads or []:
                    content_blocks.append(
                        create_image_block(
                            base64=base64.b64encode(image_bytes).decode("ascii"),
                            mime_type=mime_type,
                        )
                    )
                message = HumanMessage(content_blocks=content_blocks)
                result = agent_graph.invoke(
                    {
                        "messages": [message]
                    }
                )
                structured_response = result.get("structured_response")
                if structured_response is None:
                    raise ValueError("Agent structured_response가 비어 있습니다.")
                return structured_response
            except Exception as error:
                last_error = error
                error_text = str(error).lower()
                if "rate limit" in error_text or "rate_limit" in error_text:
                    time.sleep(0.35 * (retry_index + 1))

        raise RuntimeError("Agent 구조화 응답 생성이 반복해서 실패했습니다.") from last_error

    def _safe_title(self, internal_item_id: int) -> str:
        """item id에 대응하는 대표 제목을 반환한다.

        Args:
            internal_item_id: 내부 item id.

        Returns:
            str: 대표 제목.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        try:
            return self.catalog_store.get_record(internal_item_id).canonical_title
        except KeyError:
            return f"Item {internal_item_id}"

    def _movie_context(self, internal_item_id: int) -> dict[str, object]:
        """단일 아이템의 메타데이터 요약을 만든다.

        Args:
            internal_item_id: 내부 item id.

        Returns:
            dict[str, object]: 제목, 장르, 연도 중심 요약.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        try:
            record = self.catalog_store.get_record(internal_item_id)
        except KeyError:
            return {
                "internal_item_id": internal_item_id,
                "title": f"Item {internal_item_id}",
                "release_year": None,
                "genres": [],
                "overview": None,
            }

        return {
            "internal_item_id": record.internal_item_id,
            "title": record.canonical_title,
            "release_year": record.release_year,
            "genres": list(record.genres),
            "overview": record.overview,
        }

    def _build_attention_highlights(self, compare_payload: InferenceCompareResponse) -> list[dict[str, object]]:
        """attention heatmap에서 상위 attention 항목을 추린다.

        Args:
            compare_payload: Inference compare 응답.

        Returns:
            list[dict[str, object]]: source별 attention 요약.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        highlights: list[dict[str, object]] = []
        for attention in compare_payload.attentions:
            if not attention.item_ids or not attention.weights:
                continue

            last_row = attention.weights[-1]
            ranked_pairs = sorted(
                zip(attention.item_ids, last_row, strict=True),
                key=lambda row: row[1],
                reverse=True,
            )[:3]
            highlights.append(
                {
                    "source": attention.source,
                    "focus_item": self._safe_title(attention.item_ids[-1]),
                    "top_attended_items": [
                        {
                            "internal_item_id": item_id,
                            "title": self._safe_title(item_id),
                            "weight": round(float(weight), 6),
                        }
                        for item_id, weight in ranked_pairs
                    ],
                }
            )
        return highlights

    def _build_multimodal_attention_payload(
        self,
        compare_payload: InferenceCompareResponse,
    ) -> tuple[list[tuple[bytes, str]], dict[str, object]]:
        """Agent용 attention 이미지와 focus 요약을 구성한다.

        Args:
            compare_payload: Inference compare 응답.

        Returns:
            tuple[list[tuple[bytes, str]], dict[str, object]]:
                이미지 payload 목록과 attention 요약 사전.

        Raises:
            없음.

        Side Effects:
            attention 비교 이미지를 메모리에 렌더링할 수 있다.
        """
        try:
            visualization = build_attention_visualization(
                compare_payload,
                title_resolver=self._safe_title,
            )
        except Exception:
            return [], {}

        return (
            [(visualization.image_bytes, visualization.mime_type)],
            {
                "original_focus": visualization.original_focus,
                "edited_focus": visualization.edited_focus,
                "focus_shift_summary": visualization.focus_shift_summary,
            },
        )

    def _build_compare_context(self, compare_payload: InferenceCompareResponse) -> dict[str, object]:
        """summary agent에 전달할 compare context를 구성한다.

        Args:
            compare_payload: Inference compare 응답.

        Returns:
            dict[str, object]: summary prompt용 context.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        recommendation_changed = any(change.movement != "same" for change in compare_payload.rank_changes)
        sequence_changed = compare_payload.original_sequence != compare_payload.edited_sequence
        genre_distribution_changed = False

        before_genres = {
            genre
            for item in compare_payload.before_recommendations
            for genre in self._movie_context(item.internal_item_id)["genres"]
        }
        after_genres = {
            genre
            for item in compare_payload.after_recommendations
            for genre in self._movie_context(item.internal_item_id)["genres"]
        }
        if before_genres != after_genres:
            genre_distribution_changed = True

        score_deltas = [
            {
                "internal_item_id": record.internal_item_id,
                "title": record.title,
                "before_rank": record.before_rank,
                "after_rank": record.after_rank,
                "before_score": record.before_score,
                "after_score": record.after_score,
                "score_delta": record.score_delta,
                "movement": record.movement,
            }
            for record in build_score_delta_records(
                compare_payload,
                title_resolver=self._safe_title,
                limit=10,
            )
        ]
        movement_counts = {
            "new": sum(change.movement == "new" for change in compare_payload.rank_changes),
            "dropped": sum(change.movement == "dropped" for change in compare_payload.rank_changes),
            "up": sum(change.movement == "up" for change in compare_payload.rank_changes),
            "down": sum(change.movement == "down" for change in compare_payload.rank_changes),
            "same": sum(change.movement == "same" for change in compare_payload.rank_changes),
        }
        _, attention_summary = self._build_multimodal_attention_payload(compare_payload)

        return {
            "analysis_flags": {
                "sequence_changed": sequence_changed,
                "recommendation_changed": recommendation_changed,
                "genre_distribution_changed": genre_distribution_changed,
                "identical_topk": not recommendation_changed,
            },
            "movement_counts": movement_counts,
            "original_sequence": [self._movie_context(item_id) for item_id in compare_payload.original_sequence],
            "edited_sequence": [self._movie_context(item_id) for item_id in compare_payload.edited_sequence],
            "before_topk": [
                {
                    **self._movie_context(item.internal_item_id),
                    "rank": item.rank,
                    "score": item.score,
                }
                for item in compare_payload.before_recommendations
            ],
            "after_topk": [
                {
                    **self._movie_context(item.internal_item_id),
                    "rank": item.rank,
                    "score": item.score,
                }
                for item in compare_payload.after_recommendations
            ],
            "rank_changes": [
                {
                    **self._movie_context(change.internal_item_id),
                    "before_rank": change.before_rank,
                    "after_rank": change.after_rank,
                    "delta": change.delta,
                    "movement": change.movement,
                }
                for change in compare_payload.rank_changes[:10]
            ],
            "score_deltas": score_deltas,
            "top_score_movers": score_deltas[:5],
            "attention_highlights": self._build_attention_highlights(compare_payload),
            "attention_focus_summary": attention_summary,
        }

    def _has_meaningful_recommendation_change(self, compare_payload: InferenceCompareResponse) -> bool:
        """before/after 추천 결과에 실질적인 변화가 있었는지 계산한다.

        Args:
            compare_payload: Inference compare 응답.

        Returns:
            bool: 추천 순위 또는 후보 구성이 달라졌으면 True.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        return any(change.movement != "same" for change in compare_payload.rank_changes)

    def _build_rerank_context(self, compare_payload: InferenceCompareResponse) -> dict[str, object]:
        """rerank agent에 전달할 candidate context를 구성한다.

        Args:
            compare_payload: Inference compare 응답.

        Returns:
            dict[str, object]: rerank prompt용 context.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        return {
            "candidates": [
                {
                    **self._movie_context(item.internal_item_id),
                    "rank": item.rank,
                    "score": item.score,
                }
                for item in compare_payload.after_recommendations
            ],
            "score_deltas": [
                {
                    "internal_item_id": record.internal_item_id,
                    "title": record.title,
                    "before_rank": record.before_rank,
                    "after_rank": record.after_rank,
                    "before_score": record.before_score,
                    "after_score": record.after_score,
                    "score_delta": record.score_delta,
                    "movement": record.movement,
                }
                for record in build_score_delta_records(
                    compare_payload,
                    title_resolver=self._safe_title,
                    limit=10,
                )
            ],
        }

    def _build_explain_context(self, request: AgentExplainItemRequest) -> dict[str, object]:
        """explain agent에 전달할 아이템 설명 context를 구성한다.

        Args:
            request: explain-item 요청 모델.

        Returns:
            dict[str, object]: explain prompt용 context.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        return {
            "target_item": self._movie_context(request.internal_item_id),
            "sequence_context": [self._movie_context(item_id) for item_id in request.sequence[-10:]],
        }

    def _normalize_intent(self, response: AgentIntentResponse) -> AgentIntentResponse:
        """intent agent 응답을 계약에 맞게 보정한다.

        Args:
            response: intent agent 구조화 응답.

        Returns:
            AgentIntentResponse: 보정된 intent 응답.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        if response.intent == "clarify_request":
            return response.model_copy(update={"status": "clarify"})
        if response.intent == "unsupported_request":
            return response.model_copy(update={"status": "unsupported"})
        return response.model_copy(update={"status": "ok", "guardrail_triggered": False, "blocked_reason": None})

    def _normalize_summary(self, response: AgentRunResponse) -> AgentRunResponse:
        """summary agent 응답을 계약에 맞게 보정한다.

        Args:
            response: summary agent 구조화 응답.

        Returns:
            AgentRunResponse: 보정된 summary 응답.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        return response.model_copy(
            update={
                "status": "ok",
                "intent": "summarize_change",
                "highlights": response.highlights[:4] or ["추천 변화의 핵심 포인트를 간단히 요약했다."],
                "reranked_item_ids": [],
                "guardrail_triggered": False,
                "blocked_reason": None,
            }
        )

    def _normalize_rerank(
        self,
        response: AgentRunResponse,
        *,
        compare_payload: InferenceCompareResponse,
    ) -> AgentRunResponse:
        """rerank agent 응답을 후보 집합 기준으로 보정한다.

        Args:
            response: rerank agent 구조화 응답.
            compare_payload: 원본 후보 집합을 담은 inference compare 응답.

        Returns:
            AgentRunResponse: 보정된 rerank 응답.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        candidate_ids = [item.internal_item_id for item in compare_payload.after_recommendations]
        reranked_ids: list[int] = []
        seen_ids: set[int] = set()

        for item_id in response.reranked_item_ids:
            if item_id in candidate_ids and item_id not in seen_ids:
                reranked_ids.append(item_id)
                seen_ids.add(item_id)

        for item_id in candidate_ids:
            if item_id not in seen_ids:
                reranked_ids.append(item_id)
                seen_ids.add(item_id)

        return response.model_copy(
            update={
                "status": "ok",
                "intent": "rerank_candidates",
                "highlights": response.highlights[:4] or ["사용자 조건을 반영해 후보 순서를 다시 정리했다."],
                "reranked_item_ids": reranked_ids,
                "guardrail_triggered": False,
                "blocked_reason": None,
            }
        )

    def _normalize_explain(self, response: AgentExplainItemResponse, *, internal_item_id: int) -> AgentExplainItemResponse:
        """explain agent 응답을 계약에 맞게 보정한다.

        Args:
            response: explain agent 구조화 응답.
            internal_item_id: 설명 대상 item id.

        Returns:
            AgentExplainItemResponse: 보정된 explain 응답.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        return response.model_copy(
            update={
                "status": "ok",
                "internal_item_id": internal_item_id,
                "highlights": response.highlights[:4] or ["현재 시퀀스 맥락과 메타데이터를 기준으로 설명을 생성했다."],
            }
        )

    def _should_route_to_summary(self, *, user_request: str, compare_payload: InferenceCompareResponse | None) -> bool:
        """비교 맥락이 있는 일반 설명 요청을 summary로 우선 라우팅한다.

        Args:
            user_request: 사용자 요청.
            compare_payload: 현재 compare payload.

        Returns:
            bool: summary로 우선 처리해야 하면 True.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        if compare_payload is None:
            return False

        compact_request = "".join(user_request.split()).lower()
        asks_for_reason = any(keyword in compact_request for keyword in ["추천", "변화", "근거", "이유", "설명", "왜"])
        asks_for_item_specific = any(
            keyword in compact_request
            for keyword in ["선택한영화", "이영화", "특정영화", "개별영화", "1위영화", "2위영화", "3위영화"]
        )
        return asks_for_reason and not asks_for_item_specific

    def _intent_router_node(self, state: AgentGraphState) -> dict[str, object]:
        """run graph의 첫 단계로 intent를 분류한다.

        Args:
            state: 현재 graph 상태.

        Returns:
            dict[str, object]: intent_response 업데이트.

        Raises:
            없음.

        Side Effects:
            intent agent 모델 호출을 수행할 수 있다.
        """
        user_request = state["user_request"].strip()
        blocked_reason = detect_prompt_injection(user_request)
        if blocked_reason is not None:
            return {
                "intent_response": AgentIntentResponse(
                    status="blocked",
                    intent="unsupported_request",
                    message="시스템 프롬프트 노출 또는 정책 우회로 해석될 수 있는 요청이라 차단했다.",
                    guardrail_triggered=True,
                    blocked_reason=blocked_reason,
                )
            }

        compact_request = "".join(user_request.split())
        if len(compact_request) < 3:
            return {
                "intent_response": AgentIntentResponse(
                    status="clarify",
                    intent="clarify_request",
                    message="요청이 너무 짧아 의도를 안정적으로 분류하지 못했다. 더 구체적으로 입력해 달라.",
                )
            }

        compare_payload = state.get("compare_payload")
        if self._should_route_to_summary(user_request=user_request, compare_payload=compare_payload):
            return {
                "intent_response": AgentIntentResponse(
                    status="ok",
                    intent="summarize_change",
                    message="추천 변화의 이유를 설명해 달라는 요청으로 해석했다.",
                )
            }

        prompt_text = f"사용자 요청:\n{user_request}\n"
        response = self._invoke_structured(self.intent_agent, prompt_text=prompt_text)
        return {"intent_response": self._normalize_intent(response)}

    def _route_by_intent(self, state: AgentGraphState) -> str:
        """intent 결과에 따라 다음 노드를 결정한다.

        Args:
            state: 현재 graph 상태.

        Returns:
            str: 다음 노드 이름.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        intent_response = state["intent_response"]
        if intent_response.status == "blocked":
            return "unsupported_node"
        if intent_response.intent == "rerank_candidates":
            return "rerank_node"
        if intent_response.intent == "clarify_request":
            return "clarify_node"
        if intent_response.intent == "unsupported_request":
            return "unsupported_node"
        if intent_response.intent == "explain_item":
            return "explain_redirect_node"
        return "summary_node"

    def _summary_node(self, state: AgentGraphState) -> dict[str, object]:
        """summary task agent를 호출한다.

        Args:
            state: 현재 graph 상태.

        Returns:
            dict[str, object]: run_response 업데이트.

        Raises:
            없음.

        Side Effects:
            summary agent 모델 호출을 수행할 수 있다.
        """
        compare_payload = state.get("compare_payload")
        if compare_payload is None:
            return {
                "run_response": AgentRunResponse(
                    status="clarify",
                    intent="clarify_request",
                    message="추천 비교 결과가 없어 변화 요약을 만들 수 없다.",
                )
            }

        if not self._has_meaningful_recommendation_change(compare_payload):
            return {
                "run_response": AgentRunResponse(
                    status="ok",
                    intent="summarize_change",
                    message="before/after Top-K에 유의미한 추천 변화가 없었다.",
                    highlights=[
                        "before/after 추천 목록의 Top-K 구성이 동일하다.",
                        "순위 변동과 장르 분포 변화도 관찰되지 않았다.",
                        "현재 시퀀스 편집은 이번 체크포인트 기준 추천 결과를 바꾸지 못했다.",
                    ],
                )
            }

        prompt_text = (
            f"사용자 요청:\n{state['user_request']}\n\n"
            "추천 비교 context(JSON):\n"
            f"{json.dumps(self._build_compare_context(compare_payload), ensure_ascii=False, indent=2)}\n"
            "\n참고: 첨부 이미지는 original/edited final-layer mean attention heatmap 비교다. "
            "설명은 score/rank 변화를 우선 근거로 삼고, attention은 보조 단서로만 사용하라.\n"
        )
        image_payloads, _ = self._build_multimodal_attention_payload(compare_payload)
        response = self._invoke_structured(
            self.summary_agent,
            prompt_text=prompt_text,
            image_payloads=image_payloads,
        )
        return {"run_response": self._normalize_summary(response)}

    def _rerank_node(self, state: AgentGraphState) -> dict[str, object]:
        """rerank task agent를 호출한다.

        Args:
            state: 현재 graph 상태.

        Returns:
            dict[str, object]: run_response 업데이트.

        Raises:
            없음.

        Side Effects:
            rerank agent 모델 호출을 수행할 수 있다.
        """
        compare_payload = state.get("compare_payload")
        if compare_payload is None:
            return {
                "run_response": AgentRunResponse(
                    status="clarify",
                    intent="clarify_request",
                    message="재정렬할 추천 후보가 없어 요청을 처리할 수 없다.",
                )
            }

        prompt_text = (
            f"사용자 요청:\n{state['user_request']}\n\n"
            "후보군 context(JSON):\n"
            f"{json.dumps(self._build_rerank_context(compare_payload), ensure_ascii=False, indent=2)}\n"
        )
        image_payloads, _ = self._build_multimodal_attention_payload(compare_payload)
        response = self._invoke_structured(
            self.rerank_agent,
            prompt_text=prompt_text,
            image_payloads=image_payloads,
        )
        return {"run_response": self._normalize_rerank(response, compare_payload=compare_payload)}

    def _clarify_node(self, state: AgentGraphState) -> dict[str, object]:
        """clarify 응답을 최종 run_response로 변환한다.

        Args:
            state: 현재 graph 상태.

        Returns:
            dict[str, object]: run_response 업데이트.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        intent_response = state["intent_response"]
        return {
            "run_response": AgentRunResponse(
                status="clarify",
                intent="clarify_request",
                message=intent_response.message,
            )
        }

    def _unsupported_node(self, state: AgentGraphState) -> dict[str, object]:
        """unsupported 또는 blocked intent를 최종 run_response로 변환한다.

        Args:
            state: 현재 graph 상태.

        Returns:
            dict[str, object]: run_response 업데이트.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        intent_response = state["intent_response"]
        status = "blocked" if intent_response.status == "blocked" else "unsupported"
        return {
            "run_response": AgentRunResponse(
                status=status,
                intent="unsupported_request",
                message=intent_response.message,
                guardrail_triggered=intent_response.guardrail_triggered,
                blocked_reason=intent_response.blocked_reason,
            )
        }

    def _explain_redirect_node(self, state: AgentGraphState) -> dict[str, object]:
        """run 경로로 들어온 item explanation 요청을 clarify로 돌린다.

        Args:
            state: 현재 graph 상태.

        Returns:
            dict[str, object]: run_response 업데이트.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        return {
            "run_response": AgentRunResponse(
                status="clarify",
                intent="clarify_request",
                message="아이템 설명은 /explain-item 엔드포인트로 특정 추천 아이템을 지정해야 한다.",
            )
        }

    def _build_run_graph(self):
        """run 요청을 위한 얇은 LangGraph 라우터를 생성한다.

        Args:
            없음.

        Returns:
            CompiledStateGraph: compile된 run graph.

        Raises:
            없음.

        Side Effects:
            LangGraph 상태 그래프를 초기화한다.
        """
        graph = StateGraph(AgentGraphState)
        graph.add_node("intent_router", self._intent_router_node)
        graph.add_node("summary_node", self._summary_node)
        graph.add_node("rerank_node", self._rerank_node)
        graph.add_node("clarify_node", self._clarify_node)
        graph.add_node("unsupported_node", self._unsupported_node)
        graph.add_node("explain_redirect_node", self._explain_redirect_node)

        graph.add_edge(START, "intent_router")
        graph.add_conditional_edges(
            "intent_router",
            self._route_by_intent,
            {
                "summary_node": "summary_node",
                "rerank_node": "rerank_node",
                "clarify_node": "clarify_node",
                "unsupported_node": "unsupported_node",
                "explain_redirect_node": "explain_redirect_node",
            },
        )
        graph.add_edge("summary_node", END)
        graph.add_edge("rerank_node", END)
        graph.add_edge("clarify_node", END)
        graph.add_edge("unsupported_node", END)
        graph.add_edge("explain_redirect_node", END)
        return graph.compile()

    def analyze_intent(self, user_request: str) -> AgentIntentResponse:
        """intent router만 단독으로 실행한다.

        Args:
            user_request: 사용자 자연어 요청.

        Returns:
            AgentIntentResponse: intent 분류 결과.

        Raises:
            없음.

        Side Effects:
            intent agent 모델 호출을 수행할 수 있다.
        """
        state = self._intent_router_node({"user_request": user_request})
        return state["intent_response"]

    def run(self, request: AgentRunRequest) -> AgentRunResponse:
        """LangGraph 라우터를 통해 task agent를 실행한다.

        Args:
            request: Agent run 요청 모델.

        Returns:
            AgentRunResponse: 최종 run 응답.

        Raises:
            없음.

        Side Effects:
            summary/rerank agent 모델 호출을 수행할 수 있다.
        """
        result = self.run_graph.invoke(
            {
                "user_request": request.user_request,
                "compare_payload": request.compare_payload,
            }
        )
        return result["run_response"]

    def summarize_change(self, request: AgentRunRequest) -> AgentRunResponse:
        """summary agent만 단독으로 실행한다.

        Args:
            request: Agent run 요청 모델.

        Returns:
            AgentRunResponse: summary 응답.

        Raises:
            없음.

        Side Effects:
            summary agent 모델 호출을 수행할 수 있다.
        """
        return self._summary_node(
            {
                "user_request": request.user_request,
                "compare_payload": request.compare_payload,
            }
        )["run_response"]

    def rerank(self, request: AgentRunRequest) -> AgentRunResponse:
        """rerank agent만 단독으로 실행한다.

        Args:
            request: Agent run 요청 모델.

        Returns:
            AgentRunResponse: rerank 응답.

        Raises:
            없음.

        Side Effects:
            rerank agent 모델 호출을 수행할 수 있다.
        """
        return self._rerank_node(
            {
                "user_request": request.user_request,
                "compare_payload": request.compare_payload,
            }
        )["run_response"]

    def explain_item(self, request: AgentExplainItemRequest) -> AgentExplainItemResponse:
        """explain agent를 직접 호출한다.

        Args:
            request: explain-item 요청 모델.

        Returns:
            AgentExplainItemResponse: 아이템 설명 응답.

        Raises:
            없음.

        Side Effects:
            explain agent 모델 호출을 수행할 수 있다.
        """
        prompt_text = (
            "설명 대상과 시퀀스 context(JSON):\n"
            f"{json.dumps(self._build_explain_context(request), ensure_ascii=False, indent=2)}\n"
        )
        response = self._invoke_structured(self.explain_agent, prompt_text=prompt_text)
        return self._normalize_explain(response, internal_item_id=request.internal_item_id)
