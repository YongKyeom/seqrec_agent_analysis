"""Gateway FastAPI 앱.

inference·agent 백엔드와 metadata/preset 저장소를 묶어 Streamlit이 호출할 단일 진입점을 제공한다.
환경변수로 데이터셋과 backend 연결 모드를 정하고, 서비스/로거를 singleton으로 캐시한다.
"""

from __future__ import annotations

import os
from functools import lru_cache

from fastapi import FastAPI, HTTPException, Query

from src.services.common import (
    AgentExplainItemRequest,
    AgentExplainItemResponse,
    AgentRunRequest,
    AgentRunResponse,
    GatewayCompareRequest,
    GatewayCompareResponse,
    GatewayPresetCatalogResponse,
    GatewayPresetResponse,
    GatewayTitleSearchResponse,
    HealthResponse,
    build_runtime_paths,
    load_catalog_store,
    load_preset_store,
)
from src.services.gateway.clients import DirectAgentClient, DirectInferenceClient, HttpAgentClient, HttpInferenceClient
from src.services.gateway.service import GatewayService
from src.utils.logger import get_logger


def _get_dataset_name() -> str:
    """Gateway 대상 데이터셋 이름을 반환한다.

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


def _get_backend_mode() -> str:
    """Gateway backend 연결 모드를 반환한다.

    Args:
        없음.

    Returns:
        str: `http` 또는 `direct`.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    return os.getenv("SEQREC_GATEWAY_BACKEND_MODE", "http").lower()


def _build_gateway_service() -> GatewayService:
    """GatewayService 인스턴스를 생성한다.

    Args:
        없음.

    Returns:
        GatewayService: 구성된 gateway 서비스.

    Raises:
        FileNotFoundError: 필수 입력 산출물이 없을 때 발생한다.

    Side Effects:
        metadata/preset 파일을 읽고 backend client를 초기화한다.
    """
    runtime_paths = build_runtime_paths(dataset_name=_get_dataset_name())
    catalog_store = load_catalog_store(
        str(runtime_paths.movie_catalog_path),
        str(runtime_paths.title_search_index_path),
    )
    preset_store = load_preset_store(str(runtime_paths.preset_manifest_path))

    # direct면 같은 프로세스에서 직접 호출, 아니면 HTTP로 별도 서비스를 호출한다.
    if _get_backend_mode() == "direct":
        inference_client = DirectInferenceClient()
        agent_client = DirectAgentClient()
    else:
        inference_client = HttpInferenceClient(
            base_url=os.getenv("SEQREC_INFERENCE_URL", "http://127.0.0.1:8001"),
        )
        agent_client = HttpAgentClient(
            base_url=os.getenv("SEQREC_AGENT_URL", "http://127.0.0.1:8002"),
        )

    return GatewayService(
        catalog_store=catalog_store,
        preset_store=preset_store,
        inference_client=inference_client,
        agent_client=agent_client,
    )


@lru_cache(maxsize=1)
def get_gateway_service() -> GatewayService:
    """GatewayService singleton을 반환한다.

    Args:
        없음.

    Returns:
        GatewayService: gateway 서비스 singleton.

    Raises:
        FileNotFoundError: 필수 입력 산출물이 없을 때 발생한다.

    Side Effects:
        metadata/preset 파일을 읽고 backend client를 초기화한다.
    """
    return _build_gateway_service()


@lru_cache(maxsize=1)
def get_logger_instance():
    """Gateway logger singleton을 반환한다.

    Args:
        없음.

    Returns:
        logging.Logger: gateway 로거.

    Raises:
        없음.

    Side Effects:
        로그 파일 핸들러를 초기화할 수 있다.
    """
    runtime_paths = build_runtime_paths(dataset_name=_get_dataset_name())
    return get_logger(
        name=f"gateway_api_{runtime_paths.dataset_name}",
        log_dir=runtime_paths.project_root / "log" / "gateway",
    )


app = FastAPI(title="SeqRec Gateway API", version="0.1.0")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """헬스 체크 엔드포인트.

    GET `/health`. GatewayService singleton을 한 번 깨워 backend 연결 모드를 detail에 담아 반환한다.

    Args:
        없음.

    Returns:
        HealthResponse: 서비스 상태 응답(상태 코드 200).

    Raises:
        없음.

    Side Effects:
        서비스가 아직 초기화 전이면 metadata/preset을 읽고 client를 만든다.
    """
    get_gateway_service()
    return HealthResponse(
        service="gateway",
        status="ok",
        detail=f"backend_mode={_get_backend_mode()}",
    )


@app.get("/preset/catalog", response_model=GatewayPresetCatalogResponse)
def preset_catalog() -> GatewayPresetCatalogResponse:
    """preset catalog 조회 엔드포인트.

    GET `/preset/catalog`. GatewayService singleton에서 preset 요약을 읽어 반환한다.

    Args:
        없음.

    Returns:
        GatewayPresetCatalogResponse: preset catalog 응답(상태 코드 200).

    Raises:
        HTTPException: 조회 중 오류가 나면 500으로 변환한다.

    Side Effects:
        로그를 기록할 수 있다.
    """
    logger = get_logger_instance()
    try:
        return get_gateway_service().get_preset_catalog()
    except Exception:
        logger.exception("Gateway preset catalog 조회 중 오류가 발생했습니다.", exc_info=True)
        raise HTTPException(status_code=500, detail="Gateway preset catalog 조회 중 오류가 발생했습니다.") from None


@app.get("/preset/{preset_id:path}", response_model=GatewayPresetResponse)
def preset_case(preset_id: str) -> GatewayPresetResponse:
    """preset 단건 조회 엔드포인트.

    GET `/preset/{preset_id}`. preset 본문을 읽고, agent 설명이 비어 있으면 채워서 반환한다.

    Args:
        preset_id: `family/user/case` 형식 preset 식별자(경로 변수).

    Returns:
        GatewayPresetResponse: preset 조회 결과(상태 코드 200).

    Raises:
        HTTPException: 조회 중 오류가 나면 500으로 변환한다.

    Side Effects:
        agent backend를 호출하고 로그를 기록할 수 있다.
    """
    logger = get_logger_instance()
    try:
        return get_gateway_service().get_preset_case(preset_id)
    except Exception:
        logger.exception("Gateway preset 조회 중 오류가 발생했습니다.", exc_info=True)
        raise HTTPException(status_code=500, detail="Gateway preset 조회 중 오류가 발생했습니다.") from None


@app.get("/titles/search", response_model=GatewayTitleSearchResponse)
def title_search(
    q: str = Query(..., min_length=1),
    limit: int = Query(default=10, ge=1, le=20),
) -> GatewayTitleSearchResponse:
    """title-search 엔드포인트.

    GET `/titles/search`. 질의 `q`로 catalog 제목을 찾아 반환한다. `q`는 1자 이상, `limit`은 1~20.

    Args:
        q: 검색 질의(쿼리 파라미터, 최소 1자).
        limit: 반환 개수 상한(쿼리 파라미터, 기본 10, 1~20).

    Returns:
        GatewayTitleSearchResponse: 검색 결과(상태 코드 200).

    Raises:
        HTTPException: 검색 중 오류가 나면 500으로 변환한다. 입력 범위 위반은 FastAPI가 422로 처리한다.

    Side Effects:
        로그를 기록할 수 있다.
    """
    logger = get_logger_instance()
    try:
        return get_gateway_service().search_titles(q, limit=limit)
    except Exception:
        logger.exception("Gateway title-search 실행 중 오류가 발생했습니다.", exc_info=True)
        raise HTTPException(status_code=500, detail="Gateway title-search 실행 중 오류가 발생했습니다.") from None


@app.post("/compare", response_model=GatewayCompareResponse)
def compare(request: GatewayCompareRequest) -> GatewayCompareResponse:
    """custom compare 엔드포인트.

    POST `/compare`로 들어온 `GatewayCompareRequest`를 받아 inference·agent를 묶은 `GatewayCompareResponse`를 반환한다.

    Args:
        request: Gateway compare 요청 모델.

    Returns:
        GatewayCompareResponse: compare 결과(상태 코드 200).

    Raises:
        HTTPException: inference 입력 검증 실패는 422, 그 밖의 오류는 500으로 변환한다.

    Side Effects:
        inference/agent backend를 호출하고 로그를 기록할 수 있다.
    """
    logger = get_logger_instance()
    try:
        return get_gateway_service().compare(request)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except Exception:
        logger.exception("Gateway compare 실행 중 오류가 발생했습니다.", exc_info=True)
        raise HTTPException(status_code=500, detail="Gateway compare 실행 중 오류가 발생했습니다.") from None


@app.post("/agent/run", response_model=AgentRunResponse)
def run_agent(request: AgentRunRequest) -> AgentRunResponse:
    """Agent run passthrough 엔드포인트.

    POST `/agent/run`. 요청을 그대로 agent client에 넘겨 `AgentRunResponse`를 반환한다. metadata 결합은 하지 않는다.

    Args:
        request: agent run 요청 모델.

    Returns:
        AgentRunResponse: agent 응답(상태 코드 200).

    Raises:
        HTTPException: agent 호출 중 오류가 나면 500으로 변환한다.

    Side Effects:
        agent backend를 호출하고 로그를 기록할 수 있다.
    """
    logger = get_logger_instance()
    try:
        return get_gateway_service().agent_client.run(request)
    except Exception:
        logger.exception("Gateway agent run 실행 중 오류가 발생했습니다.", exc_info=True)
        raise HTTPException(status_code=500, detail="Gateway agent run 실행 중 오류가 발생했습니다.") from None


@app.post("/explain-item", response_model=AgentExplainItemResponse)
def explain_item(request: AgentExplainItemRequest) -> AgentExplainItemResponse:
    """아이템 설명 엔드포인트.

    POST `/explain-item`. 단일 추천 아이템에 대한 설명을 agent에 요청해 `AgentExplainItemResponse`를 반환한다.

    Args:
        request: 아이템 설명 요청 모델.

    Returns:
        AgentExplainItemResponse: 아이템 설명 응답(상태 코드 200).

    Raises:
        HTTPException: 설명 중 오류가 나면 500으로 변환한다.

    Side Effects:
        agent backend를 호출하고 로그를 기록할 수 있다.
    """
    logger = get_logger_instance()
    try:
        return get_gateway_service().explain_item(request)
    except Exception:
        logger.exception("Gateway explain-item 실행 중 오류가 발생했습니다.", exc_info=True)
        raise HTTPException(status_code=500, detail="Gateway explain-item 실행 중 오류가 발생했습니다.") from None
