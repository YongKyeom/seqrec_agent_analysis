"""Agent 설명 계층을 외부에 노출하는 FastAPI 애플리케이션.

intent 분석, 변화 요약, 후보 재정렬, 아이템 설명 엔드포인트를 제공한다.
서비스와 logger는 lru_cache로 한 번만 초기화한다.
"""

from __future__ import annotations

import os
from functools import lru_cache

from fastapi import FastAPI, HTTPException

from src.services.agent.service import AgentService
from src.services.common import (
    AgentExplainItemRequest,
    AgentExplainItemResponse,
    AgentIntentRequest,
    AgentIntentResponse,
    AgentRunRequest,
    AgentRunResponse,
    HealthResponse,
    build_runtime_paths,
    load_catalog_store,
)
from src.utils.logger import get_logger


def _get_dataset_name() -> str:
    """Agent API 대상 데이터셋 이름을 반환한다.

    Args:
        없음.

    Returns:
        str: 대상 데이터셋 이름.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    return os.getenv("SEQREC_DATASET", "ml-100k")


@lru_cache(maxsize=1)
def get_agent_service() -> AgentService:
    """AgentService singleton을 반환한다.

    Args:
        없음.

    Returns:
        AgentService: 로드된 agent 서비스.

    Raises:
        FileNotFoundError: metadata 파일이 없을 때 발생한다.

    Side Effects:
        metadata catalog를 메모리에 적재한다.
    """
    runtime_paths = build_runtime_paths(dataset_name=_get_dataset_name())
    catalog_store = load_catalog_store(
        str(runtime_paths.movie_catalog_path),
        str(runtime_paths.title_search_index_path),
    )
    return AgentService(
        catalog_store=catalog_store,
        dataset_name=runtime_paths.dataset_name,
        log_dir=runtime_paths.project_root / "log" / "agent",
        trace_dir=runtime_paths.project_root / "log" / "agent" / "traces",
    )


@lru_cache(maxsize=1)
def get_logger_instance():
    """Agent API logger singleton을 반환한다.

    Args:
        없음.

    Returns:
        logging.Logger: agent API 로거.

    Raises:
        없음.

    Side Effects:
        로그 파일 핸들러를 초기화할 수 있다.
    """
    runtime_paths = build_runtime_paths(dataset_name=_get_dataset_name())
    return get_logger(
        name=f"agent_api_{runtime_paths.dataset_name}",
        log_dir=runtime_paths.project_root / "log" / "agent",
    )


app = FastAPI(title="SeqRec Agent API", version="0.1.0")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """헬스 체크 엔드포인트.

    Args:
        없음.

    Returns:
        HealthResponse: 서비스 상태 응답.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    service = get_agent_service()
    return HealthResponse(service="agent", status="ok", detail=service.health_detail())


@app.post("/analyze-intent", response_model=AgentIntentResponse)
def analyze_intent(request: AgentIntentRequest) -> AgentIntentResponse:
    """사용자 요청 intent 분석 엔드포인트.

    Args:
        request: intent 분석 요청 모델.

    Returns:
        AgentIntentResponse: 분석 결과.

    Raises:
        HTTPException: intent 분석 중 오류가 발생할 때 발생한다.

    Side Effects:
        로그를 기록할 수 있다.
    """
    logger = get_logger_instance()
    try:
        return get_agent_service().analyze_intent(request.user_request)
    except Exception:
        logger.exception("Agent intent 분석 중 오류가 발생했습니다.", exc_info=True)
        raise HTTPException(status_code=500, detail="Agent intent 분석 중 오류가 발생했습니다.") from None


@app.post("/run-agent", response_model=AgentRunResponse)
def run_agent(request: AgentRunRequest) -> AgentRunResponse:
    """Agent task routing 실행 엔드포인트.

    Args:
        request: Agent run 요청 모델.

    Returns:
        AgentRunResponse: 구조화된 agent 응답.

    Raises:
        HTTPException: agent 실행 중 오류가 발생할 때 발생한다.

    Side Effects:
        로그를 기록할 수 있다.
    """
    logger = get_logger_instance()
    try:
        return get_agent_service().run(request)
    except Exception:
        logger.exception("Agent run 실행 중 오류가 발생했습니다.", exc_info=True)
        raise HTTPException(status_code=500, detail="Agent run 실행 중 오류가 발생했습니다.") from None


@app.post("/summarize-change", response_model=AgentRunResponse)
def summarize_change(request: AgentRunRequest) -> AgentRunResponse:
    """변화 요약 엔드포인트.

    Args:
        request: Agent run 요청 모델.

    Returns:
        AgentRunResponse: 변화 요약 응답.

    Raises:
        HTTPException: 요약 생성 중 오류가 발생할 때 발생한다.

    Side Effects:
        로그를 기록할 수 있다.
    """
    logger = get_logger_instance()
    try:
        return get_agent_service().summarize_change(request)
    except Exception:
        logger.exception("Agent summarize-change 실행 중 오류가 발생했습니다.", exc_info=True)
        raise HTTPException(status_code=500, detail="Agent summarize-change 실행 중 오류가 발생했습니다.") from None


@app.post("/rerank", response_model=AgentRunResponse)
def rerank(request: AgentRunRequest) -> AgentRunResponse:
    """후보 재정렬 엔드포인트.

    Args:
        request: Agent run 요청 모델.

    Returns:
        AgentRunResponse: 재정렬 결과 응답.

    Raises:
        HTTPException: 재정렬 중 오류가 발생할 때 발생한다.

    Side Effects:
        로그를 기록할 수 있다.
    """
    logger = get_logger_instance()
    try:
        return get_agent_service().rerank(request)
    except Exception:
        logger.exception("Agent rerank 실행 중 오류가 발생했습니다.", exc_info=True)
        raise HTTPException(status_code=500, detail="Agent rerank 실행 중 오류가 발생했습니다.") from None


@app.post("/explain-item", response_model=AgentExplainItemResponse)
def explain_item(request: AgentExplainItemRequest) -> AgentExplainItemResponse:
    """아이템 설명 엔드포인트.

    Args:
        request: 아이템 설명 요청 모델.

    Returns:
        AgentExplainItemResponse: 아이템 설명 응답.

    Raises:
        HTTPException: 설명 생성 중 오류가 발생할 때 발생한다.

    Side Effects:
        로그를 기록할 수 있다.
    """
    logger = get_logger_instance()
    try:
        return get_agent_service().explain_item(request)
    except Exception:
        logger.exception("Agent explain-item 실행 중 오류가 발생했습니다.", exc_info=True)
        raise HTTPException(status_code=500, detail="Agent explain-item 실행 중 오류가 발생했습니다.") from None
