"""LLM 없이 동작하는 rule 기반 Agent 백업 서비스.

키워드 매칭으로 intent를 분류하고, compare payload에서 변화 요약, 장르 기반
재정렬, 아이템 설명을 규칙으로 만든다. LLM agent 초기화나 호출이 실패하면 이 서비스가 대신 응답한다.
"""

from __future__ import annotations

import re

from src.metadata.common import normalize_title
from src.services.common.catalog import CatalogStore
from src.services.common.contracts import (
    AgentExplainItemRequest,
    AgentExplainItemResponse,
    AgentIntentResponse,
    AgentRunRequest,
    AgentRunResponse,
)

EMAIL_PATTERN = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_PATTERN = re.compile(r"(\+?\d[\d -]{7,}\d)")
API_KEY_PATTERN = re.compile(r"sk-[A-Za-z0-9]{20,}")
CREDIT_CARD_PATTERN = re.compile(r"(?:\d[ -]*?){13,16}")
GENRE_ALIASES: dict[str, list[str]] = {
    "Action": ["action", "액션"],
    "Adventure": ["adventure", "모험"],
    "Animation": ["animation", "애니메이션"],
    "Children's": ["children", "childrens", "어린이", "아동", "키즈"],
    "Comedy": ["comedy", "코미디"],
    "Crime": ["crime", "범죄"],
    "Documentary": ["documentary", "다큐", "다큐멘터리"],
    "Drama": ["drama", "드라마"],
    "Fantasy": ["fantasy", "판타지"],
    "Film-Noir": ["filmnoir", "noir", "느와르"],
    "Horror": ["horror", "공포"],
    "Musical": ["musical", "뮤지컬"],
    "Mystery": ["mystery", "미스터리"],
    "Romance": ["romance", "로맨스"],
    "Sci-Fi": ["scifi", "sci-fi", "sf", "공상과학"],
    "Thriller": ["thriller", "스릴러"],
    "War": ["war", "전쟁"],
    "Western": ["western", "서부"],
}


class RuleBasedAgentService:
    """기존 rule-based Agent 구현을 백업한 서비스."""

    def __init__(self, *, catalog_store: CatalogStore) -> None:
        """RuleBasedAgentService를 초기화한다.

        Args:
            catalog_store: metadata catalog 저장소.

        Returns:
            None.

        Raises:
            없음.

        Side Effects:
            장르 vocabulary를 메모리에 구성한다.
        """
        self.catalog_store = catalog_store
        self.genre_vocabulary = sorted(
            {
                genre
                for record in self.catalog_store.records_by_item_id.values()
                for genre in record.genres
            }
        )

    def _guardrail_block_reason(self, user_request: str) -> str | None:
        """민감정보 또는 차단 입력 패턴을 검사한다.

        Args:
            user_request: 사용자 입력 문자열.

        Returns:
            str | None: 차단 사유가 있으면 문자열, 없으면 None.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        if API_KEY_PATTERN.search(user_request):
            return "api_key"
        if CREDIT_CARD_PATTERN.search(user_request):
            return "credit_card"
        if EMAIL_PATTERN.search(user_request):
            return "email"
        if PHONE_PATTERN.search(user_request):
            return "phone_number"
        return None

    def _is_item_specific_explanation_request(self, normalized_request: str) -> bool:
        """특정 영화 설명 요청인지 판별한다.

        Args:
            normalized_request: 공백과 대소문자 차이를 줄인 요청 문자열.

        Returns:
            bool: 특정 추천 아이템 설명 요청이면 True.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        item_specific_keywords = [
            "선택한영화",
            "이영화",
            "특정영화",
            "개별영화",
            "1위영화",
            "2위영화",
            "3위영화",
            "이추천",
        ]
        explanation_keywords = ["설명", "이유", "왜", "근거", "detail", "explain", "reason", "why"]
        return any(keyword in normalized_request for keyword in explanation_keywords) and any(
            keyword in normalized_request for keyword in item_specific_keywords
        )

    def _is_general_recommendation_reason_request(self, normalized_request: str) -> bool:
        """추천 전반의 변화나 이유를 묻는 요청인지 판별한다.

        Args:
            normalized_request: 공백과 대소문자 차이를 줄인 요청 문자열.

        Returns:
            bool: 추천 변화, 추천 이유, compare 요약 요청이면 True.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        asks_reason = any(
            keyword in normalized_request
            for keyword in ["추천", "변화", "차이", "요약", "설명", "이유", "근거", "왜", "summary", "summarize", "compare"]
        )
        return asks_reason and not self._is_item_specific_explanation_request(normalized_request)

    def analyze_intent(self, user_request: str) -> AgentIntentResponse:
        """사용자 요청을 제한된 intent로 분류한다.

        Args:
            user_request: 사용자 자연어 입력.

        Returns:
            AgentIntentResponse: intent 분류 결과.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        blocked_reason = self._guardrail_block_reason(user_request)
        if blocked_reason is not None:
            return AgentIntentResponse(
                status="blocked",
                intent="unsupported_request",
                message="민감정보 또는 비밀정보로 보이는 내용이 포함돼 요청을 처리하지 않았다.",
                guardrail_triggered=True,
                blocked_reason=blocked_reason,
            )

        compact_request = "".join(user_request.casefold().split())
        normalized = normalize_title(user_request)
        analysis_text = f"{compact_request} {normalized}".strip()
        if not analysis_text or len(analysis_text) < 3:
            return AgentIntentResponse(
                status="clarify",
                intent="clarify_request",
                message="요청이 너무 짧아서 의도를 판단하기 어렵다. 변화 요약인지, 특정 아이템 설명인지 더 구체적으로 입력해 달라.",
            )

        if self._is_item_specific_explanation_request(analysis_text):
            return AgentIntentResponse(
                status="ok",
                intent="explain_item",
                message="특정 추천 아이템 설명 요청으로 해석했다.",
            )
        if any(keyword in analysis_text for keyword in ["rerank", "정렬", "재정렬", "prefer", "선호", "장르"]):
            return AgentIntentResponse(
                status="ok",
                intent="rerank_candidates",
                message="후보 재정렬 요청으로 해석했다.",
            )
        if self._is_general_recommendation_reason_request(analysis_text):
            return AgentIntentResponse(
                status="ok",
                intent="summarize_change",
                message="추천 변화나 추천 이유를 설명해 달라는 요청으로 해석했다.",
            )

        return AgentIntentResponse(
            status="ok",
            intent="summarize_change",
            message="명시적 작업이 없어 기본적으로 변화 요약 요청으로 해석했다.",
        )

    def _movie_title(self, internal_item_id: int) -> str:
        """내부 item id에서 대표 제목을 가져온다.

        Args:
            internal_item_id: 내부 item id.

        Returns:
            str: 대표 제목.

        Raises:
            KeyError: catalog에 item id가 없을 때 발생한다.

        Side Effects:
            없음.
        """
        return self.catalog_store.get_record(internal_item_id).canonical_title

    def _extract_requested_genres(self, analysis_text: str) -> list[str]:
        """자연어 요청에서 장르 조건을 추출한다.

        Args:
            analysis_text: 한국어와 영문 키워드를 모두 포함한 분석용 문자열.

        Returns:
            list[str]: catalog vocabulary 기준 장르 목록.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        requested_genres: list[str] = []
        for genre in self.genre_vocabulary:
            aliases = [normalize_title(genre), *GENRE_ALIASES.get(genre, [])]
            compact_aliases = ["".join(alias.casefold().split()) for alias in aliases]
            if any(alias and alias in analysis_text for alias in compact_aliases):
                requested_genres.append(genre)
        return requested_genres

    def summarize_change(self, request: AgentRunRequest) -> AgentRunResponse:
        """compare payload를 기반으로 변화 요약을 생성한다.

        Args:
            request: Agent run 요청 모델.

        Returns:
            AgentRunResponse: 변화 요약 응답.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        intent_result = self.analyze_intent(request.user_request)
        if intent_result.status in {"blocked", "clarify"}:
            return AgentRunResponse(
                status=intent_result.status if intent_result.status != "clarify" else "clarify",
                intent=intent_result.intent,
                message=intent_result.message,
                highlights=[],
                guardrail_triggered=intent_result.guardrail_triggered,
                blocked_reason=intent_result.blocked_reason,
            )

        compare_payload = request.compare_payload
        if compare_payload is None:
            return AgentRunResponse(
                status="clarify",
                intent="clarify_request",
                message="추천 비교 결과가 없어 변화 요약을 만들 수 없다.",
            )

        before_top = compare_payload.before_recommendations[0] if compare_payload.before_recommendations else None
        after_top = compare_payload.after_recommendations[0] if compare_payload.after_recommendations else None
        new_items = [change for change in compare_payload.rank_changes if change.movement == "new"][:3]
        dropped_items = [change for change in compare_payload.rank_changes if change.movement == "dropped"][:3]
        up_items = [change for change in compare_payload.rank_changes if change.movement == "up"][:3]
        score_by_item = {item.internal_item_id: item.score for item in compare_payload.before_recommendations}
        best_score_change = max(
            (
                (
                    item.internal_item_id,
                    item.score - score_by_item[item.internal_item_id],
                )
                for item in compare_payload.after_recommendations
                if item.internal_item_id in score_by_item
            ),
            key=lambda row: row[1],
            default=None,
        )

        highlights: list[str] = []
        if before_top and after_top:
            highlights.append(
                "Top-1 추천이 "
                f"{self._movie_title(before_top.internal_item_id)}(score {before_top.score:.4f})에서 "
                f"{self._movie_title(after_top.internal_item_id)}(score {after_top.score:.4f})로 바뀌었다."
            )
        if new_items:
            highlights.append(
                "새로 진입한 추천: " + ", ".join(self._movie_title(item.internal_item_id) for item in new_items)
            )
        if dropped_items:
            highlights.append(
                "사라진 추천: " + ", ".join(self._movie_title(item.internal_item_id) for item in dropped_items)
            )
        if up_items:
            highlights.append(
                "순위가 오른 추천: " + ", ".join(self._movie_title(item.internal_item_id) for item in up_items)
            )
        if best_score_change is not None and best_score_change[1] > 0:
            highlights.append(
                f"{self._movie_title(best_score_change[0])}의 점수가 {best_score_change[1]:+.4f}만큼 올라 "
                "추천 상단으로 더 가까워졌다."
            )
        if compare_payload.attentions:
            for attention in compare_payload.attentions[:2]:
                if not attention.item_ids or not attention.weights:
                    continue
                top_index, top_weight = max(enumerate(attention.weights[-1]), key=lambda row: row[1])
                highlights.append(
                    f"{'원본' if attention.source == 'original' else '수정'} attention은 "
                    f"{self._movie_title(attention.item_ids[top_index])}에 가장 크게 반응했다({top_weight:.3f})."
                )

        if not highlights:
            highlights.append("Top-K 추천 구성은 유지됐고 일부 순위만 미세하게 바뀌었다.")

        return AgentRunResponse(
            status="ok",
            intent="summarize_change",
            message="추천 상단의 이동, 신규 진입 항목, 점수 변화, attention 초점을 함께 읽어 변화 이유를 정리했다.",
            highlights=highlights,
        )

    def rerank(self, request: AgentRunRequest) -> AgentRunResponse:
        """자연어 조건을 바탕으로 추천 후보를 규칙 기반 재정렬한다.

        Args:
            request: Agent run 요청 모델.

        Returns:
            AgentRunResponse: 재정렬 결과 응답.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        intent_result = self.analyze_intent(request.user_request)
        if intent_result.status in {"blocked", "clarify"}:
            return AgentRunResponse(
                status=intent_result.status if intent_result.status != "clarify" else "clarify",
                intent=intent_result.intent,
                message=intent_result.message,
                highlights=[],
                guardrail_triggered=intent_result.guardrail_triggered,
                blocked_reason=intent_result.blocked_reason,
            )

        compare_payload = request.compare_payload
        if compare_payload is None:
            return AgentRunResponse(
                status="clarify",
                intent="clarify_request",
                message="재정렬할 추천 후보가 없어 요청을 처리할 수 없다.",
            )

        compact_request = "".join(request.user_request.casefold().split())
        normalized_request = normalize_title(request.user_request)
        analysis_text = f"{compact_request} {normalized_request}".strip()
        requested_genres = self._extract_requested_genres(analysis_text)
        if not requested_genres:
            return AgentRunResponse(
                status="clarify",
                intent="clarify_request",
                message="장르나 선호 조건이 충분히 드러나지 않아 재정렬 기준을 만들 수 없다.",
            )

        prioritized: list[tuple[int, float, int]] = []
        for item in compare_payload.after_recommendations:
            record = self.catalog_store.get_record(item.internal_item_id)
            matched_genre_count = len(set(record.genres).intersection(requested_genres))
            prioritized.append((item.internal_item_id, matched_genre_count, item.rank))

        prioritized.sort(key=lambda row: (-row[1], row[2], row[0]))
        reranked_item_ids = [item_id for item_id, _, _ in prioritized]
        original_ranks = {item.internal_item_id: item.rank for item in compare_payload.after_recommendations}
        moved_up_titles = [
            self._movie_title(item_id)
            for new_rank, item_id in enumerate(reranked_item_ids, start=1)
            if original_ranks.get(item_id, new_rank) > new_rank
        ][:3]

        return AgentRunResponse(
            status="ok",
            intent="rerank_candidates",
            message="요청한 장르 선호를 기준으로 추천 후보의 우선순위를 다시 정리했다.",
            highlights=[
                f"반영한 장르 조건: {', '.join(requested_genres)}",
                (
                    "앞쪽으로 끌어올린 영화: " + ", ".join(moved_up_titles)
                    if moved_up_titles
                    else "기존 Top-K 안에서 장르 일치도 기준으로 순서를 다시 계산했다."
                ),
            ],
            reranked_item_ids=reranked_item_ids,
        )

    def explain_item(self, request: AgentExplainItemRequest) -> AgentExplainItemResponse:
        """단일 추천 아이템을 규칙 기반으로 설명한다.

        Args:
            request: 아이템 설명 요청 모델.

        Returns:
            AgentExplainItemResponse: 아이템 설명 응답.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        try:
            record = self.catalog_store.get_record(request.internal_item_id)
        except KeyError:
            return AgentExplainItemResponse(
                status="unsupported",
                internal_item_id=request.internal_item_id,
                message="catalog에서 해당 아이템을 찾지 못했다.",
            )

        sequence_genres = {
            genre
            for item_id in request.sequence
            if item_id in self.catalog_store.records_by_item_id
            for genre in self.catalog_store.get_record(item_id).genres
        }
        shared_genres = sorted(sequence_genres.intersection(record.genres))

        highlights = [
            f"장르: {', '.join(record.genres)}",
            f"개봉 연도: {record.release_year}" if record.release_year is not None else "개봉 연도 정보 없음",
        ]
        if shared_genres:
            highlights.append(f"현재 시퀀스와 겹치는 장르: {', '.join(shared_genres)}")
        if record.overview:
            highlights.append(f"줄거리 단서: {record.overview[:120]}")

        explanation = (
            f"{record.canonical_title}는 현재 시퀀스와 장르 맥락이 이어지고, "
            "메타데이터 기준으로도 추천 목록에 포함될 만한 영화다."
        )
        if shared_genres:
            explanation = (
                f"{record.canonical_title}는 현재 시퀀스와 {', '.join(shared_genres)} 장르가 겹쳐 "
                "추천 맥락에 자연스럽게 연결되는 영화다."
            )

        return AgentExplainItemResponse(
            status="ok",
            internal_item_id=request.internal_item_id,
            message=explanation,
            highlights=highlights,
        )

    def run(self, request: AgentRunRequest) -> AgentRunResponse:
        """user_request를 분석해 기본 task를 실행한다.

        Args:
            request: Agent run 요청 모델.

        Returns:
            AgentRunResponse: 구조화된 agent 응답.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        intent_result = self.analyze_intent(request.user_request)
        if intent_result.status == "blocked":
            return AgentRunResponse(
                status="blocked",
                intent=intent_result.intent,
                message=intent_result.message,
                guardrail_triggered=intent_result.guardrail_triggered,
                blocked_reason=intent_result.blocked_reason,
            )
        if intent_result.intent == "rerank_candidates":
            return self.rerank(request)
        if intent_result.intent == "explain_item":
            return AgentRunResponse(
                status="clarify",
                intent="clarify_request",
                message="특정 영화 설명이라면 아래 추천 영화 설명 영역에서 대상을 고른 뒤 다시 요청해 달라.",
            )
        if intent_result.intent in {"clarify_request", "unsupported_request"}:
            return AgentRunResponse(
                status="clarify" if intent_result.intent == "clarify_request" else "unsupported",
                intent=intent_result.intent,
                message=intent_result.message,
                guardrail_triggered=intent_result.guardrail_triggered,
                blocked_reason=intent_result.blocked_reason,
            )
        return self.summarize_change(request)
