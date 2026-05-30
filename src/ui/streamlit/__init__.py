"""Streamlit UI 패키지.

Gateway HTTP 클라이언트(`client`), 화면 컴포넌트(`components`), 세션 상태 도우미(`state`),
메인 화면(`app`)과 multipage(`pages`)를 묶는다. 외부에는 `GatewayClient`와 호출 실패 예외만 노출한다.
"""

from src.ui.streamlit.client import GatewayClient, GatewayClientError

__all__ = ["GatewayClient", "GatewayClientError"]
