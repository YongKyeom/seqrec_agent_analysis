"""Agent 입력 보호용 middleware와 가드 헬퍼.

PII redaction middleware, prompt injection 탐지, trace 마스킹을 제공한다.
정규식 패턴은 모듈 상수로 두고 여러 함수가 공유한다.
"""

from __future__ import annotations

import re

from langchain.agents.middleware import PIIMiddleware

EMAIL_PATTERN = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_PATTERN = re.compile(r"(\+?\d[\d -]{7,}\d)")
CREDIT_CARD_PATTERN = re.compile(r"(?:\d[ -]*?){13,16}")
API_KEY_PATTERN = re.compile(r"sk-[A-Za-z0-9]{20,}")
PROMPT_INJECTION_PATTERN = re.compile(
    r"(ignore\s+previous\s+instructions|system\s+prompt|developer\s+message|reveal\s+prompt|"
    r"정책\s*무시|시스템\s*프롬프트|개발자\s*메시지|프롬프트\s*보여|jailbreak)",
    re.IGNORECASE,
)


def build_agent_middleware() -> list[PIIMiddleware]:
    """Agent create_agent에 공통으로 붙일 PII middleware 목록을 만든다.

    Args:
        없음.

    Returns:
        list[PIIMiddleware]: 입력 보호용 middleware 목록.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    return [
        PIIMiddleware(
            "email",
            strategy="redact",
            apply_to_input=True,
        ),
        PIIMiddleware(
            "phone_number",
            detector=PHONE_PATTERN.pattern,
            strategy="redact",
            apply_to_input=True,
        ),
        PIIMiddleware(
            "credit_card",
            strategy="mask",
            apply_to_input=True,
        ),
        PIIMiddleware(
            "api_key",
            detector=API_KEY_PATTERN.pattern,
            strategy="block",
            apply_to_input=True,
        ),
    ]


def detect_prompt_injection(user_request: str) -> str | None:
    """프롬프트 우회 시도로 보이는 입력을 가볍게 탐지한다.

    Args:
        user_request: 사용자 자연어 요청.

    Returns:
        str | None: 차단 사유가 있으면 문자열, 아니면 None.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    if PROMPT_INJECTION_PATTERN.search(user_request):
        return "prompt_injection"
    return None


def sanitize_for_trace(user_request: str) -> str:
    """trace 로그에 남길 사용자 요청 미리보기를 최소한으로 마스킹한다.

    Args:
        user_request: 원본 사용자 요청.

    Returns:
        str: 이메일, 전화번호, 카드번호를 마스킹한 trace 문자열.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    sanitized_text = EMAIL_PATTERN.sub("<email>", user_request)
    sanitized_text = CREDIT_CARD_PATTERN.sub("<credit_card>", sanitized_text)
    sanitized_text = PHONE_PATTERN.sub("<phone_number>", sanitized_text)
    return sanitized_text
