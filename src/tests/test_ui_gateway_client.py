"""UI Gateway client 오류 처리 테스트.

Gateway가 연결 불가일 때 client가 안내 가능한 GatewayClientError로 변환하는지 검증한다.
"""
from __future__ import annotations

import httpx
import pytest

from src.ui.streamlit.client import GatewayClient, GatewayClientError


def test_gateway_client_raises_helpful_error_when_gateway_is_unreachable(monkeypatch: pytest.MonkeyPatch) -> None:
    """Gateway 장애 시 UI client가 안내 가능한 예외를 올리는지 검증한다.

    기대 결과: `httpx.ConnectError`가 "Gateway에 연결하지 못했습니다" 메시지의 `GatewayClientError`로 변환된다.

    Args:
        monkeypatch: pytest monkeypatch fixture.

    Returns:
        None.

    Raises:
        AssertionError: 예외 메시지가 기대와 다를 때 발생한다.

    Side Effects:
        `httpx.Client.request`를 일시적으로 monkeypatch한다.
    """

    def fake_request(self, method: str, url: str, **kwargs) -> httpx.Response:
        """테스트용 연결 예외를 발생시킨다.

        Args:
            self: httpx client 인스턴스.
            method: HTTP 메서드.
            url: 요청 URL.
            **kwargs: 나머지 request 인자.

        Returns:
            httpx.Response: 없음.

        Raises:
            httpx.ConnectError: 테스트용 연결 오류.

        Side Effects:
            없음.
        """
        raise httpx.ConnectError(
            "gateway down",
            request=httpx.Request(method=method, url=url),
        )

    monkeypatch.setattr(httpx.Client, "request", fake_request)
    client = GatewayClient(base_url="http://127.0.0.1:8000")

    with pytest.raises(GatewayClientError, match="Gateway에 연결하지 못했습니다"):
        client.health()
