"""서비스 계층이 주고받는 API 요청·응답 contract 모델 모음.

Inference, Gateway, Agent 사이에서 공유하는 Pydantic 스키마를 한곳에 둔다.
각 모델은 한 API 경계의 입력 또는 출력 형식을 고정한다.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """공통 health 응답 모델.

    Args:
        service: 응답을 만든 서비스 이름.
        status: 정상일 때 `ok` 고정.
        detail: 모델·설정 등 상태 상세 문자열.

    Returns:
        없음.

    Raises:
        없음.

    Side Effects:
        없음.
    """

    service: str
    status: Literal["ok"]
    detail: str


class InferenceRecommendRequest(BaseModel):
    """단일 시퀀스 추천 요청 모델.

    Args:
        sequence: 내부 item id로 구성한 입력 시퀀스.
        top_k: 반환할 추천 개수. 1~50.

    Returns:
        없음.

    Raises:
        없음.

    Side Effects:
        없음.
    """

    sequence: list[int] = Field(default_factory=list)
    top_k: int = Field(default=10, ge=1, le=50)


class InferenceCompareRequest(BaseModel):
    """시퀀스 비교 요청 모델.

    Args:
        original_sequence: 편집 전 입력 시퀀스.
        edited_sequence: 편집 후 입력 시퀀스.
        top_k: 비교할 추천 개수. 1~50.

    Returns:
        없음.

    Raises:
        없음.

    Side Effects:
        없음.
    """

    original_sequence: list[int] = Field(default_factory=list)
    edited_sequence: list[int] = Field(default_factory=list)
    top_k: int = Field(default=10, ge=1, le=50)


class InferenceRecommendationItem(BaseModel):
    """Inference API 추천 아이템 모델.

    Args:
        rank: 추천 순위.
        internal_item_id: 내부 item id.
        score: SASRec 추천 점수.

    Returns:
        없음.

    Raises:
        없음.

    Side Effects:
        없음.
    """

    rank: int
    internal_item_id: int
    score: float


class ItemRankChange(BaseModel):
    """추천 순위 변화 요약 모델.

    Args:
        internal_item_id: 내부 item id.
        before_rank: 편집 전 순위. 없으면 None.
        after_rank: 편집 후 순위. 없으면 None.
        delta: 순위 변화량. 없으면 None.
        movement: 순위 변화 유형. up/down/same/new/dropped.

    Returns:
        없음.

    Raises:
        없음.

    Side Effects:
        없음.
    """

    internal_item_id: int
    before_rank: int | None = None
    after_rank: int | None = None
    delta: int | None = None
    movement: Literal["up", "down", "same", "new", "dropped"]


class AttentionHeatmap(BaseModel):
    """attention heatmap 표현 모델.

    Args:
        source: 원본/편집 구분. original 또는 edited.
        item_ids: heatmap 축에 대응하는 내부 item id 목록.
        weights: `[query 위치][key 위치]` 형태의 attention 가중치 행렬.

    Returns:
        없음.

    Raises:
        없음.

    Side Effects:
        없음.
    """

    source: Literal["original", "edited"]
    item_ids: list[int]
    weights: list[list[float]]


class InferenceRecommendResponse(BaseModel):
    """Inference API recommend 응답 모델.

    Args:
        sequence: 실제 추론에 사용한 시퀀스.
        top_k: 반환한 추천 개수.
        truncated: max_seq_len 초과로 시퀀스가 잘렸는지 여부.
        recommendations: 순위 순 추천 아이템 목록.
        attention: 마지막 단계 attention heatmap.

    Returns:
        없음.

    Raises:
        없음.

    Side Effects:
        없음.
    """

    sequence: list[int]
    top_k: int
    truncated: bool
    recommendations: list[InferenceRecommendationItem]
    attention: AttentionHeatmap


class InferenceCompareResponse(BaseModel):
    """Inference API compare 응답 모델.

    Args:
        original_sequence: 편집 전 시퀀스.
        edited_sequence: 편집 후 시퀀스.
        top_k: 비교한 추천 개수.
        max_seq_len: 모델 입력 최대 길이.
        original_truncated: 편집 전 시퀀스가 잘렸는지 여부.
        edited_truncated: 편집 후 시퀀스가 잘렸는지 여부.
        before_recommendations: 편집 전 추천 목록.
        after_recommendations: 편집 후 추천 목록.
        rank_changes: 아이템별 순위 변화 목록.
        attentions: 원본·편집 attention heatmap 목록.

    Returns:
        없음.

    Raises:
        없음.

    Side Effects:
        없음.
    """

    original_sequence: list[int]
    edited_sequence: list[int]
    top_k: int
    max_seq_len: int
    original_truncated: bool
    edited_truncated: bool
    before_recommendations: list[InferenceRecommendationItem]
    after_recommendations: list[InferenceRecommendationItem]
    rank_changes: list[ItemRankChange]
    attentions: list[AttentionHeatmap]


class TitleSearchItem(BaseModel):
    """title-search 결과 아이템 모델.

    Args:
        internal_item_id: 내부 item id.
        movielens_movie_id: MovieLens 원본 movie id.
        canonical_title: 대표 제목.
        raw_title: 원본 제목.
        release_year: 개봉 연도. 없으면 None.
        genres: 장르 목록.
        poster_url: 포스터 URL. 없으면 None.
        overview: 줄거리. 없으면 None.
        score: title-search 매칭 점수.

    Returns:
        없음.

    Raises:
        없음.

    Side Effects:
        없음.
    """

    internal_item_id: int
    movielens_movie_id: str
    canonical_title: str
    raw_title: str
    release_year: int | None = None
    genres: list[str]
    poster_url: str | None = None
    overview: str | None = None
    score: float


class GatewayTitleSearchResponse(BaseModel):
    """Gateway title-search 응답 모델.

    Args:
        query: 원본 검색 질의.
        total: 반환한 결과 개수.
        items: 점수 순 검색 결과 목록.

    Returns:
        없음.

    Raises:
        없음.

    Side Effects:
        없음.
    """

    query: str
    total: int
    items: list[TitleSearchItem]


class RecommendationItem(BaseModel):
    """Gateway/UI 추천 아이템 모델.

    Args:
        rank: 추천 순위.
        internal_item_id: 내부 item id.
        movielens_movie_id: MovieLens 원본 movie id.
        canonical_title: 대표 제목.
        raw_title: 원본 제목.
        release_year: 개봉 연도. 없으면 None.
        genres: 장르 목록.
        poster_url: 포스터 URL. 없으면 None.
        overview: 줄거리. 없으면 None.
        score: SASRec 추천 점수.

    Returns:
        없음.

    Raises:
        없음.

    Side Effects:
        없음.
    """

    rank: int
    internal_item_id: int
    movielens_movie_id: str
    canonical_title: str
    raw_title: str
    release_year: int | None = None
    genres: list[str]
    poster_url: str | None = None
    overview: str | None = None
    score: float


class GatewaySequenceItem(BaseModel):
    """Gateway/UI 시퀀스 아이템 모델.

    Args:
        position: 시퀀스 내 위치.
        internal_item_id: 내부 item id.
        movielens_movie_id: MovieLens 원본 movie id.
        canonical_title: 대표 제목.
        raw_title: 원본 제목.
        release_year: 개봉 연도. 없으면 None.
        genres: 장르 목록.
        poster_url: 포스터 URL. 없으면 None.
        overview: 줄거리. 없으면 None.

    Returns:
        없음.

    Raises:
        없음.

    Side Effects:
        없음.
    """

    position: int
    internal_item_id: int
    movielens_movie_id: str
    canonical_title: str
    raw_title: str
    release_year: int | None = None
    genres: list[str]
    poster_url: str | None = None
    overview: str | None = None


class GenreDeltaItem(BaseModel):
    """추천 장르 변화 모델.

    Args:
        genre: 장르 이름.
        before_count: 편집 전 추천에서 해당 장르 등장 횟수.
        after_count: 편집 후 추천에서 해당 장르 등장 횟수.
        delta: `after_count - before_count`.

    Returns:
        없음.

    Raises:
        없음.

    Side Effects:
        없음.
    """

    genre: str
    before_count: int
    after_count: int
    delta: int


class GatewayRankChangeItem(BaseModel):
    """Gateway/UI 순위 변화 아이템 모델.

    Args:
        internal_item_id: 내부 item id.
        movielens_movie_id: MovieLens 원본 movie id.
        canonical_title: 대표 제목.
        raw_title: 원본 제목.
        release_year: 개봉 연도. 없으면 None.
        genres: 장르 목록.
        poster_url: 포스터 URL. 없으면 None.
        overview: 줄거리. 없으면 None.
        before_rank: 편집 전 순위. 없으면 None.
        after_rank: 편집 후 순위. 없으면 None.
        delta: 순위 변화량. 없으면 None.
        movement: 순위 변화 유형. up/down/same/new/dropped.

    Returns:
        없음.

    Raises:
        없음.

    Side Effects:
        없음.
    """

    internal_item_id: int
    movielens_movie_id: str
    canonical_title: str
    raw_title: str
    release_year: int | None = None
    genres: list[str]
    poster_url: str | None = None
    overview: str | None = None
    before_rank: int | None = None
    after_rank: int | None = None
    delta: int | None = None
    movement: Literal["up", "down", "same", "new", "dropped"]


class AgentIntentResponse(BaseModel):
    """Agent intent 분석 응답 모델.

    Args:
        status: 처리 상태. ok/blocked/clarify/unsupported.
        intent: 분류된 intent.
        message: 분류 이유 또는 안내 문장.
        guardrail_triggered: guardrail이 작동했는지 여부.
        blocked_reason: 차단 사유 코드. 없으면 None.

    Returns:
        없음.

    Raises:
        없음.

    Side Effects:
        없음.
    """

    status: Literal["ok", "blocked", "clarify", "unsupported"]
    intent: Literal["summarize_change", "rerank_candidates", "explain_item", "clarify_request", "unsupported_request"]
    message: str
    guardrail_triggered: bool = False
    blocked_reason: str | None = None


class AgentIntentRequest(BaseModel):
    """Agent intent 분석 요청 모델.

    Args:
        user_request: 사용자 자연어 요청.

    Returns:
        없음.

    Raises:
        없음.

    Side Effects:
        없음.
    """

    user_request: str


class AgentRunRequest(BaseModel):
    """Agent run 요청 모델.

    Args:
        user_request: 사용자 자연어 요청.
        compare_payload: 추천 비교 결과. 없으면 None.

    Returns:
        없음.

    Raises:
        없음.

    Side Effects:
        없음.
    """

    user_request: str
    compare_payload: InferenceCompareResponse | None = None


class AgentRunResponse(BaseModel):
    """Agent run 응답 모델.

    Args:
        status: 처리 상태. ok/blocked/clarify/unsupported/unavailable.
        intent: 실행한 task의 intent.
        message: 사용자에게 보여줄 설명 문장.
        highlights: 핵심 포인트 목록.
        reranked_item_ids: rerank 결과 item id 순서. 다른 task는 빈 목록.
        guardrail_triggered: guardrail이 작동했는지 여부.
        blocked_reason: 차단 사유 코드. 없으면 None.

    Returns:
        없음.

    Raises:
        없음.

    Side Effects:
        없음.
    """

    status: Literal["ok", "blocked", "clarify", "unsupported", "unavailable"]
    intent: Literal["summarize_change", "rerank_candidates", "explain_item", "clarify_request", "unsupported_request"]
    message: str
    highlights: list[str] = Field(default_factory=list)
    reranked_item_ids: list[int] = Field(default_factory=list)
    guardrail_triggered: bool = False
    blocked_reason: str | None = None


class AgentExplainItemRequest(BaseModel):
    """Agent 아이템 설명 요청 모델.

    Args:
        internal_item_id: 설명 대상 내부 item id.
        sequence: 설명 맥락으로 쓸 입력 시퀀스.

    Returns:
        없음.

    Raises:
        없음.

    Side Effects:
        없음.
    """

    internal_item_id: int
    sequence: list[int] = Field(default_factory=list)


class AgentExplainItemResponse(BaseModel):
    """Agent 아이템 설명 응답 모델.

    Args:
        status: 처리 상태. ok/unsupported/blocked/unavailable.
        internal_item_id: 설명 대상 내부 item id.
        message: 아이템 설명 문장.
        highlights: 설명 핵심 포인트 목록.

    Returns:
        없음.

    Raises:
        없음.

    Side Effects:
        없음.
    """

    status: Literal["ok", "unsupported", "blocked", "unavailable"]
    internal_item_id: int
    message: str
    highlights: list[str] = Field(default_factory=list)


class GatewayCompareRequest(BaseModel):
    """Gateway compare 요청 모델.

    Args:
        original_sequence: 편집 전 입력 시퀀스.
        edited_sequence: 편집 후 입력 시퀀스.
        top_k: 비교할 추천 개수. 1~50.
        user_request: Agent 설명을 함께 받을 때 쓰는 자연어 요청. 없으면 None.

    Returns:
        없음.

    Raises:
        없음.

    Side Effects:
        없음.
    """

    original_sequence: list[int] = Field(default_factory=list)
    edited_sequence: list[int] = Field(default_factory=list)
    top_k: int = Field(default=10, ge=1, le=50)
    user_request: str | None = None


class GatewayCompareResponse(BaseModel):
    """Gateway compare 응답 모델.

    Args:
        mode: 요청 모드. custom 또는 preset.
        status: 처리 상태. ok 또는 degraded.
        message: 처리 결과 안내 문장.
        max_seq_len: 모델 입력 최대 길이.
        original_truncated: 편집 전 시퀀스가 잘렸는지 여부.
        edited_truncated: 편집 후 시퀀스가 잘렸는지 여부.
        original_sequence: 편집 전 시퀀스 아이템 목록.
        edited_sequence: 편집 후 시퀀스 아이템 목록.
        before_recommendations: 편집 전 추천 목록.
        after_recommendations: 편집 후 추천 목록.
        rank_changes: 아이템별 순위 변화 목록.
        genre_deltas: 장르 분포 변화 목록.
        attentions: 원본·편집 attention heatmap 목록.
        agent_result: Agent 설명 결과. 없으면 None.
        preset_status: preset 처리 상태. 없으면 None.

    Returns:
        없음.

    Raises:
        없음.

    Side Effects:
        없음.
    """

    mode: Literal["custom", "preset"]
    status: Literal["ok", "degraded"]
    message: str
    max_seq_len: int
    original_truncated: bool
    edited_truncated: bool
    original_sequence: list[GatewaySequenceItem]
    edited_sequence: list[GatewaySequenceItem]
    before_recommendations: list[RecommendationItem]
    after_recommendations: list[RecommendationItem]
    rank_changes: list[GatewayRankChangeItem]
    genre_deltas: list[GenreDeltaItem]
    attentions: list[AttentionHeatmap]
    agent_result: AgentRunResponse | None = None
    preset_status: str | None = None


class GatewayPresetCatalogResponse(BaseModel):
    """Gateway preset catalog 응답 모델.

    Args:
        status: preset 준비 상태. ready 또는 placeholder.
        message: 상태 안내 문장.
        dataset: 데이터셋 이름.
        families: preset family 요약 목록.
        candidate_users: 대표 사용자 후보 목록.
        available_cases: 읽을 수 있는 preset case 요약 목록.

    Returns:
        없음.

    Raises:
        없음.

    Side Effects:
        없음.
    """

    status: Literal["ready", "placeholder"]
    message: str
    dataset: str
    families: list[dict[str, object]]
    candidate_users: list[dict[str, object]]
    available_cases: list[dict[str, object]] = Field(default_factory=list)


class GatewayPresetResponse(BaseModel):
    """Gateway preset 단건 응답 모델.

    Args:
        status: preset 사용 가능 여부. available 또는 unavailable.
        preset_id: preset 식별자.
        message: 처리 결과 안내 문장.
        payload: preset case payload. 없으면 None.

    Returns:
        없음.

    Raises:
        없음.

    Side Effects:
        없음.
    """

    status: Literal["available", "unavailable"]
    preset_id: str
    message: str
    payload: dict[str, object] | None = None
