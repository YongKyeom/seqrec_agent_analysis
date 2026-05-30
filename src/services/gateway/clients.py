"""Gateway가 inference·agent 백엔드를 호출할 때 쓰는 client 모음.

같은 인터페이스를 HTTP 호출용(`Http*`)과 같은 프로세스 직접 호출용(`Direct*`)으로 각각 구현한다.
backend 연결 모드에 따라 둘 중 하나를 골라 GatewayService에 주입한다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import httpx

from src.services.agent.app import get_agent_service
from src.services.common.contracts import (
    AgentExplainItemRequest,
    AgentExplainItemResponse,
    AgentRunRequest,
    AgentRunResponse,
    InferenceCompareRequest,
    InferenceCompareResponse,
)
from src.services.inference.app import get_inference_service


class InferenceClient(Protocol):
    """Gateway가 기대하는 inference client 계약.

    HTTP 구현과 직접 호출 구현이 모두 이 시그니처를 따라야 GatewayService에 주입할 수 있다.
    """

    def compare(self, request: InferenceCompareRequest) -> InferenceCompareResponse:
        """compare 요청을 실행한다.

        Args:
            request: compare 요청 모델.

        Returns:
            InferenceCompareResponse: inference compare 응답.

        Raises:
            없음. 구현체가 정의한다.

        Side Effects:
            없음. 구현체가 정의한다.
        """


class AgentClient(Protocol):
    """Gateway가 기대하는 agent client 계약.

    HTTP 구현과 직접 호출 구현이 모두 이 시그니처를 따라야 GatewayService에 주입할 수 있다.
    """

    def run(self, request: AgentRunRequest) -> AgentRunResponse:
        """Agent run 요청을 실행한다.

        Args:
            request: agent run 요청 모델.

        Returns:
            AgentRunResponse: agent 응답.

        Raises:
            없음. 구현체가 정의한다.

        Side Effects:
            없음. 구현체가 정의한다.
        """

    def explain_item(self, request: AgentExplainItemRequest) -> AgentExplainItemResponse:
        """아이템 설명 요청을 실행한다.

        Args:
            request: 아이템 설명 요청 모델.

        Returns:
            AgentExplainItemResponse: 설명 응답.

        Raises:
            없음. 구현체가 정의한다.

        Side Effects:
            없음. 구현체가 정의한다.
        """


@dataclass(frozen=True)
class HttpInferenceClient:
    """HTTP 기반 inference client."""

    base_url: str
    timeout_seconds: float = 30.0

    def compare(self, request: InferenceCompareRequest) -> InferenceCompareResponse:
        """HTTP로 inference compare를 호출한다.

        Args:
            request: compare 요청 모델.

        Returns:
            InferenceCompareResponse: inference compare 응답.

        Raises:
            httpx.HTTPError: HTTP 호출이 실패할 때 발생한다.

        Side Effects:
            네트워크 요청을 수행한다.
        """
        # inference 서비스 POST /compare 호출. timeout_seconds 안에 응답이 없으면 httpx가 예외를 던진다.
        with httpx.Client(base_url=self.base_url, timeout=self.timeout_seconds) as client:
            response = client.post("/compare", json=request.model_dump())
            # 2xx가 아니면 raise_for_status가 예외로 올려 상위(GatewayService)가 fallback을 처리한다.
            response.raise_for_status()
            return InferenceCompareResponse.model_validate(response.json())


@dataclass(frozen=True)
class HttpAgentClient:
    """HTTP 기반 agent client."""

    base_url: str
    timeout_seconds: float = 30.0

    def run(self, request: AgentRunRequest) -> AgentRunResponse:
        """HTTP로 agent run을 호출한다.

        Args:
            request: agent run 요청 모델.

        Returns:
            AgentRunResponse: agent 응답.

        Raises:
            httpx.HTTPError: HTTP 호출이 실패할 때 발생한다.

        Side Effects:
            네트워크 요청을 수행한다.
        """
        # agent 서비스 POST /run-agent 호출. timeout_seconds 안에 응답이 없으면 httpx가 예외를 던진다.
        with httpx.Client(base_url=self.base_url, timeout=self.timeout_seconds) as client:
            response = client.post("/run-agent", json=request.model_dump())
            # 2xx가 아니면 raise_for_status가 예외로 올려 상위가 fallback 응답을 만든다.
            response.raise_for_status()
            return AgentRunResponse.model_validate(response.json())

    def explain_item(self, request: AgentExplainItemRequest) -> AgentExplainItemResponse:
        """HTTP로 아이템 설명을 호출한다.

        Args:
            request: 아이템 설명 요청 모델.

        Returns:
            AgentExplainItemResponse: 설명 응답.

        Raises:
            httpx.HTTPError: HTTP 호출이 실패할 때 발생한다.

        Side Effects:
            네트워크 요청을 수행한다.
        """
        # agent 서비스 POST /explain-item 호출. timeout_seconds 안에 응답이 없으면 httpx가 예외를 던진다.
        with httpx.Client(base_url=self.base_url, timeout=self.timeout_seconds) as client:
            response = client.post("/explain-item", json=request.model_dump())
            # 2xx가 아니면 raise_for_status가 예외로 올려 상위가 fallback 응답을 만든다.
            response.raise_for_status()
            return AgentExplainItemResponse.model_validate(response.json())


class DirectInferenceClient:
    """직접 호출 기반 inference client."""

    def compare(self, request: InferenceCompareRequest) -> InferenceCompareResponse:
        """로컬 InferenceService를 직접 호출한다.

        Args:
            request: compare 요청 모델.

        Returns:
            InferenceCompareResponse: inference compare 응답.

        Raises:
            ValueError: 추론 입력 검증이 실패할 때 발생한다.

        Side Effects:
            모델 추론을 수행한다.
        """
        # direct 모드: 네트워크 없이 같은 프로세스의 InferenceService singleton을 그대로 호출한다.
        return get_inference_service().compare(request)


class DirectAgentClient:
    """직접 호출 기반 agent client."""

    def run(self, request: AgentRunRequest) -> AgentRunResponse:
        """로컬 AgentService를 직접 호출한다.

        Args:
            request: agent run 요청 모델.

        Returns:
            AgentRunResponse: agent 응답.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        # direct 모드: 네트워크 없이 같은 프로세스의 AgentService singleton을 그대로 호출한다.
        return get_agent_service().run(request)

    def explain_item(self, request: AgentExplainItemRequest) -> AgentExplainItemResponse:
        """로컬 AgentService를 직접 호출한다.

        Args:
            request: 아이템 설명 요청 모델.

        Returns:
            AgentExplainItemResponse: 설명 응답.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        # direct 모드: 네트워크 없이 같은 프로세스의 AgentService singleton을 그대로 호출한다.
        return get_agent_service().explain_item(request)
