"""Streamlit 전용 Gateway HTTP 클라이언트.

UI는 추천이나 Agent 응답을 직접 계산하지 않는다. 이 모듈이 Gateway REST API를 호출해
health, title-search, compare, agent, explain 응답을 받아 화면 계층에 전달한다.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import httpx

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
)
from src.utils.logger import get_logger


class GatewayClientError(RuntimeError):
    """Gateway 호출 실패를 나타내는 UI 전용 예외."""


@lru_cache(maxsize=1)
def get_ui_logger():
    """Streamlit UI logger singleton을 반환한다.

    Args:
        없음.

    Returns:
        logging.Logger: UI logger.

    Raises:
        없음.

    Side Effects:
        UI 로그 파일 핸들러를 초기화할 수 있다.
    """
    dataset_name = os.getenv("SEQREC_DATASET", "ml-100k")
    runtime_paths = build_runtime_paths(dataset_name=dataset_name)
    return get_logger(
        name=f"streamlit_ui_{runtime_paths.dataset_name}",
        log_dir=runtime_paths.project_root / "log" / "ui",
    )


@dataclass(frozen=True)
class GatewayClient:
    """Gateway API 호출을 캡슐화한 Streamlit 전용 클라이언트.

    Attributes:
        base_url: Gateway 서비스 base URL.
        timeout_seconds: HTTP 요청 타임아웃(초).
    """

    base_url: str
    timeout_seconds: float = 30.0

    def _request(
        self,
        method: Literal["GET", "POST"],
        path: str,
        *,
        params: dict[str, object] | None = None,
        payload: dict[str, object] | None = None,
    ) -> dict[str, object]:
        """Gateway API 요청을 수행하고 JSON payload를 반환한다.

        Args:
            method: HTTP 메서드.
            path: 호출할 경로.
            params: query parameter 사전.
            payload: JSON body 사전.

        Returns:
            dict[str, object]: JSON 응답 payload.

        Raises:
            GatewayClientError: Gateway 호출 또는 응답 파싱이 실패할 때 발생한다.

        Side Effects:
            네트워크 요청과 UI 로그 기록을 수행할 수 있다.
        """
        logger = get_ui_logger()
        try:
            with httpx.Client(base_url=self.base_url, timeout=self.timeout_seconds) as client:
                response = client.request(method, path, params=params, json=payload)
                response.raise_for_status()
                return dict(response.json())
        except httpx.HTTPStatusError as error:
            logger.exception("Gateway HTTP 상태 오류가 발생했습니다.", exc_info=True)
            detail = error.response.text.strip() or "Gateway가 오류 응답을 반환했습니다."
            raise GatewayClientError(detail) from error
        except httpx.HTTPError as error:
            logger.exception("Gateway 네트워크 호출이 실패했습니다.", exc_info=True)
            raise GatewayClientError("Gateway에 연결하지 못했습니다. 서비스 실행 상태를 확인해 주세요.") from error
        except ValueError as error:
            logger.exception("Gateway JSON 파싱이 실패했습니다.", exc_info=True)
            raise GatewayClientError("Gateway 응답을 해석하지 못했습니다.") from error

    def health(self) -> HealthResponse:
        """Gateway health 응답을 조회한다.

        Args:
            없음.

        Returns:
            HealthResponse: health 응답 모델.

        Raises:
            GatewayClientError: Gateway 호출이 실패할 때 발생한다.

        Side Effects:
            네트워크 요청을 수행한다.
        """
        return HealthResponse.model_validate(self._request("GET", "/health"))

    def preset_catalog(self) -> GatewayPresetCatalogResponse:
        """preset catalog를 조회한다.

        Args:
            없음.

        Returns:
            GatewayPresetCatalogResponse: preset catalog 응답.

        Raises:
            GatewayClientError: Gateway 호출이 실패할 때 발생한다.

        Side Effects:
            네트워크 요청을 수행한다.
        """
        return GatewayPresetCatalogResponse.model_validate(self._request("GET", "/preset/catalog"))

    def preset_case(self, preset_id: str) -> GatewayPresetResponse:
        """단일 preset case를 조회한다.

        Args:
            preset_id: `family/user/case` 형식 preset 식별자.

        Returns:
            GatewayPresetResponse: preset 응답 모델.

        Raises:
            GatewayClientError: Gateway 호출이 실패할 때 발생한다.

        Side Effects:
            네트워크 요청을 수행한다.
        """
        return GatewayPresetResponse.model_validate(self._request("GET", f"/preset/{preset_id}"))

    def search_titles(self, query: str, *, limit: int = 8) -> GatewayTitleSearchResponse:
        """title-search 결과를 조회한다.

        Args:
            query: 검색 질의.
            limit: 반환 개수 상한.

        Returns:
            GatewayTitleSearchResponse: 검색 결과 응답.

        Raises:
            GatewayClientError: Gateway 호출이 실패할 때 발생한다.

        Side Effects:
            네트워크 요청을 수행한다.
        """
        return GatewayTitleSearchResponse.model_validate(
            self._request(
                "GET",
                "/titles/search",
                params={"q": query, "limit": limit},
            )
        )

    def compare(self, request: GatewayCompareRequest) -> GatewayCompareResponse:
        """custom compare 요청을 실행한다.

        Args:
            request: Gateway compare 요청 모델.

        Returns:
            GatewayCompareResponse: compare 응답 모델.

        Raises:
            GatewayClientError: Gateway 호출이 실패할 때 발생한다.

        Side Effects:
            네트워크 요청을 수행한다.
        """
        return GatewayCompareResponse.model_validate(
            self._request(
                "POST",
                "/compare",
                payload=request.model_dump(),
            )
        )

    def run_agent(self, request: AgentRunRequest) -> AgentRunResponse:
        """이미 계산된 compare payload에 대해 Agent follow-up 요청을 실행한다.

        Args:
            request: agent run 요청 모델.

        Returns:
            AgentRunResponse: 구조화된 agent 응답.

        Raises:
            GatewayClientError: Gateway 호출이 실패할 때 발생한다.

        Side Effects:
            네트워크 요청을 수행한다.
        """
        return AgentRunResponse.model_validate(
            self._request(
                "POST",
                "/agent/run",
                payload=request.model_dump(),
            )
        )

    def explain_item(self, request: AgentExplainItemRequest) -> AgentExplainItemResponse:
        """추천 아이템 설명 요청을 실행한다.

        Args:
            request: 아이템 설명 요청 모델.

        Returns:
            AgentExplainItemResponse: 설명 응답 모델.

        Raises:
            GatewayClientError: Gateway 호출이 실패할 때 발생한다.

        Side Effects:
            네트워크 요청을 수행한다.
        """
        return AgentExplainItemResponse.model_validate(
            self._request(
                "POST",
                "/explain-item",
                payload=request.model_dump(),
            )
        )


@lru_cache(maxsize=1)
def get_gateway_client() -> GatewayClient:
    """Streamlit에서 사용할 Gateway client singleton을 반환한다.

    Args:
        없음.

    Returns:
        GatewayClient: 구성된 Gateway 클라이언트.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    return GatewayClient(
        base_url=os.getenv("SEQREC_GATEWAY_URL", "http://127.0.0.1:8000"),
    )
