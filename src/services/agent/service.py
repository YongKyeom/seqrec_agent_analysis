"""LLM agent와 rule 기반 백업을 묶는 Agent 서비스 진입점.

provider 설정을 검증해 LangGraph agent를 초기화하고, 차단·실패 시 rule 기반
백업으로 우회한다. 모든 호출은 JSONL trace와 LangSmith tracing으로 기록한다.
"""

from __future__ import annotations

import datetime
import json
import os
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from langsmith.run_helpers import tracing_context

from src.services.agent.graph import SeqRecAgentGraph
from src.services.agent.middleware import detect_prompt_injection, sanitize_for_trace
from src.services.agent.rule_based_backup import RuleBasedAgentService
from src.services.common import (
    AgentExplainItemRequest,
    AgentExplainItemResponse,
    AgentIntentResponse,
    AgentRunRequest,
    AgentRunResponse,
    CatalogStore,
)
from src.utils.logger import get_logger


class AgentService:
    """provider-agnostic `create_agent` 기반 AI Agent 서비스."""

    LANGSMITH_PROJECT_NAME = "seqrec_agent_analysis"

    def __init__(
        self,
        *,
        catalog_store: CatalogStore,
        dataset_name: str,
        log_dir: Path,
        trace_dir: Path,
    ) -> None:
        """AgentService를 초기화한다.

        Args:
            catalog_store: metadata catalog 저장소.
            dataset_name: 대상 데이터셋 이름.
            log_dir: 일반 agent 로그 디렉터리.
            trace_dir: request trace JSONL 디렉터리.

        Returns:
            None.

        Raises:
            없음.

        Side Effects:
            `.env`를 읽고, logger 및 SeqRecAgentGraph를 초기화할 수 있다.
        """
        self.project_root = Path(log_dir).resolve().parents[1]
        load_dotenv(self.project_root / ".env")

        self.catalog_store = catalog_store
        self.dataset_name = dataset_name
        self.log_dir = log_dir
        self.trace_dir = trace_dir
        self.trace_dir.mkdir(parents=True, exist_ok=True)

        self.logger = get_logger(
            name=f"agent_service_{dataset_name}",
            log_dir=log_dir,
        )
        self.fallback_service = RuleBasedAgentService(catalog_store=catalog_store)
        self.langsmith_enabled = self._configure_langsmith()
        raw_model_name = os.getenv("SEQREC_AGENT_MODEL", "openai:gpt-4.1-mini").strip()
        self.model_name = self._resolve_model_name(raw_model_name)
        self.initialization_error: str | None = None

        provider_ready, provider_error = self._validate_provider_configuration(self.model_name)
        if not provider_ready:
            self.initialization_error = provider_error
            self.agent_graph = None
            return

        try:
            self.agent_graph = SeqRecAgentGraph(
                catalog_store=catalog_store,
                model_name=self.model_name,
            )
        except Exception as error:
            self.logger.exception("AI Agent graph 초기화 중 오류가 발생했습니다.", exc_info=True)
            self.initialization_error = str(error)
            self.agent_graph = None

    def _configure_langsmith(self) -> bool:
        """LangSmith tracing 환경변수를 Agent 서비스 기준으로 고정한다.

        Args:
            없음.

        Returns:
            bool: LangSmith API key가 있어 tracing을 활성화했으면 True.

        Raises:
            없음.

        Side Effects:
            관련 환경변수를 현재 프로세스에 설정한다.
        """
        langsmith_api_key = os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY")
        if not langsmith_api_key:
            return False

        os.environ["LANGSMITH_PROJECT"] = self.LANGSMITH_PROJECT_NAME
        os.environ["LANGCHAIN_PROJECT"] = self.LANGSMITH_PROJECT_NAME
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGSMITH_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        return True

    def _resolve_model_name(self, raw_model_name: str) -> str:
        """환경변수 기반 모델 식별자를 provider prefix 형식으로 정규화한다.

        Args:
            raw_model_name: `.env`에서 읽은 원본 모델 문자열.

        Returns:
            str: `provider:model` 형식으로 보정된 모델 식별자.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        model_name = raw_model_name.strip() or "openai:gpt-4.1-mini"
        if ":" not in model_name:
            return f"openai:{model_name}"
        return model_name

    def _validate_provider_configuration(self, model_name: str) -> tuple[bool, str | None]:
        """선택한 provider에 필요한 API key 존재 여부를 점검한다.

        Args:
            model_name: `provider:model` 형식 모델 식별자.

        Returns:
            tuple[bool, str | None]: 설정 가능 여부와 오류 메시지.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        provider_name, _, provider_model = model_name.partition(":")
        provider_label = provider_model or model_name

        if provider_name == "openai" and not os.getenv("OPENAI_API_KEY"):
            return False, f"OPENAI_API_KEY가 없어 {provider_label} 모델을 초기화할 수 없다."

        if provider_name == "google_genai" and not os.getenv("GOOGLE_API_KEY"):
            return False, f"GOOGLE_API_KEY가 없어 {provider_label} 모델을 초기화할 수 없다."

        return True, None

    def health_detail(self) -> str:
        """Agent health detail 문자열을 반환한다.

        Args:
            없음.

        Returns:
            str: 현재 모델 이름과 설정 여부를 담은 detail.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        configured = self.agent_graph is not None
        detail = (
            f"ai_agent model={self.model_name} configured={str(configured).lower()} "
            f"langsmith={str(self.langsmith_enabled).lower()} project={self.LANGSMITH_PROJECT_NAME}"
        )
        if self.initialization_error:
            return f"{detail} error={self.initialization_error}"
        return detail

    def _langsmith_context(self, *, endpoint: str) -> AbstractContextManager[None]:
        """Agent 호출을 LangSmith project 아래에 묶는 tracing context를 만든다.

        Args:
            endpoint: 현재 실행 엔드포인트 이름.

        Returns:
            AbstractContextManager[None]: 활성화 시 tracing context, 아니면 nullcontext.

        Raises:
            없음.

        Side Effects:
            LangSmith run metadata와 tag를 현재 컨텍스트에 주입할 수 있다.
        """
        if not self.langsmith_enabled:
            return nullcontext()

        return tracing_context(
            project_name=self.LANGSMITH_PROJECT_NAME,
            tags=[
                "seqrec-agent",
                self.dataset_name,
                endpoint,
            ],
            metadata={
                "service": "agent",
                "dataset": self.dataset_name,
                "model": self.model_name,
                "endpoint": endpoint,
            },
            enabled=True,
        )

    def _trace_path(self) -> Path:
        """오늘 날짜 기준 trace 파일 경로를 반환한다.

        Args:
            없음.

        Returns:
            Path: trace JSONL 파일 경로.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        stamp = datetime.datetime.now().strftime("%Y%m%d")
        return self.trace_dir / f"agent_trace_{stamp}.jsonl"

    def _write_trace(
        self,
        *,
        endpoint: str,
        user_request: str | None,
        result_status: str,
        result_intent: str | None,
        blocked_reason: str | None = None,
        extra: dict[str, object] | None = None,
    ) -> None:
        """Agent 실행 trace를 JSONL로 남긴다.

        Args:
            endpoint: 실행 엔드포인트 이름.
            user_request: 원본 사용자 요청.
            result_status: 최종 상태 코드.
            result_intent: 최종 intent 문자열.
            blocked_reason: guardrail 차단 사유.
            extra: 추가 trace 필드.

        Returns:
            None.

        Raises:
            OSError: trace 파일 쓰기가 실패할 수 있다.

        Side Effects:
            `log/agent/traces/` 아래에 JSONL 한 줄을 추가한다.
        """
        payload: dict[str, object] = {
            "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
            "endpoint": endpoint,
            "model": self.model_name,
            "configured": self.agent_graph is not None,
            "langsmith_enabled": self.langsmith_enabled,
            "langsmith_project": self.LANGSMITH_PROJECT_NAME,
            "request_preview": sanitize_for_trace(user_request) if user_request else None,
            "result_status": result_status,
            "result_intent": result_intent,
            "blocked_reason": blocked_reason,
        }
        if extra:
            payload.update(extra)

        with self._trace_path().open("a", encoding="utf-8") as file_obj:
            file_obj.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def _unavailable_run_response(self, message: str) -> AgentRunResponse:
        """Agent graph 미초기화 또는 실행 실패를 run 응답으로 변환한다.

        Args:
            message: 사용자에게 노출할 설명 메시지.

        Returns:
            AgentRunResponse: unavailable run 응답.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        return AgentRunResponse(
            status="unavailable",
            intent="summarize_change",
            message=message,
        )

    def _fallback_trace_extra(self, *, reason: str) -> dict[str, object]:
        """fallback 사용 사실을 trace에 남길 추가 필드를 만든다.

        Args:
            reason: fallback 적용 사유.

        Returns:
            dict[str, object]: trace 추가 필드.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        return {
            "fallback_used": True,
            "fallback_reason": reason,
        }

    def _blocked_intent_response(self, blocked_reason: str) -> AgentIntentResponse:
        """명시적 guardrail 차단을 intent 응답으로 변환한다.

        Args:
            blocked_reason: 차단 사유 코드.

        Returns:
            AgentIntentResponse: blocked intent 응답.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        return AgentIntentResponse(
            status="blocked",
            intent="unsupported_request",
            message="시스템 프롬프트 노출 또는 정책 우회로 해석될 수 있는 요청이라 차단했다.",
            guardrail_triggered=True,
            blocked_reason=blocked_reason,
        )

    def _blocked_run_response(self, blocked_reason: str) -> AgentRunResponse:
        """명시적 guardrail 차단을 run 응답으로 변환한다.

        Args:
            blocked_reason: 차단 사유 코드.

        Returns:
            AgentRunResponse: blocked run 응답.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        return AgentRunResponse(
            status="blocked",
            intent="unsupported_request",
            message="시스템 프롬프트 노출 또는 정책 우회로 해석될 수 있는 요청이라 차단했다.",
            guardrail_triggered=True,
            blocked_reason=blocked_reason,
        )

    def _guard_user_request(
        self,
        *,
        user_request: str,
        response_type: Literal["intent", "run"],
    ) -> AgentIntentResponse | AgentRunResponse | None:
        """모델 호출 전 명백한 prompt injection 요청을 빠르게 차단한다.

        Args:
            user_request: 사용자 자연어 요청.
            response_type: intent 응답인지 run 응답인지 구분한다.

        Returns:
            AgentIntentResponse | AgentRunResponse | None:
                차단이 필요하면 구조화 응답, 아니면 None.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        blocked_reason = detect_prompt_injection(user_request)
        if blocked_reason is None:
            return None

        if response_type == "intent":
            return self._blocked_intent_response(blocked_reason)
        return self._blocked_run_response(blocked_reason)

    def _unavailable_explain_response(self, internal_item_id: int, message: str) -> AgentExplainItemResponse:
        """Agent graph 미초기화 또는 실행 실패를 explain 응답으로 변환한다.

        Args:
            internal_item_id: 설명 대상 item id.
            message: 사용자에게 노출할 설명 메시지.

        Returns:
            AgentExplainItemResponse: unavailable explain 응답.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        return AgentExplainItemResponse(
            status="unavailable",
            internal_item_id=internal_item_id,
            message=message,
        )

    def analyze_intent(self, user_request: str) -> AgentIntentResponse:
        """intent router를 실행한다.

        Args:
            user_request: 사용자 자연어 요청.

        Returns:
            AgentIntentResponse: intent 분류 결과.

        Raises:
            없음.

        Side Effects:
            모델 호출과 trace 기록을 수행할 수 있다.
        """
        blocked_response = self._guard_user_request(
            user_request=user_request,
            response_type="intent",
        )
        if blocked_response is not None:
            response = blocked_response
            self._write_trace(
                endpoint="analyze_intent",
                user_request=user_request,
                result_status=response.status,
                result_intent=response.intent,
                blocked_reason=response.blocked_reason,
            )
            return response

        if self.agent_graph is None:
            response = self.fallback_service.analyze_intent(user_request)
            self._write_trace(
                endpoint="analyze_intent",
                user_request=user_request,
                result_status=response.status,
                result_intent=response.intent,
                extra=self._fallback_trace_extra(reason="agent_graph_not_initialized"),
            )
            return response

        fallback_used = False
        try:
            with self._langsmith_context(endpoint="analyze_intent"):
                response = self.agent_graph.analyze_intent(user_request)
        except Exception:
            self.logger.exception("AI Agent intent 분류 실행 중 오류가 발생했습니다.", exc_info=True)
            response = self.fallback_service.analyze_intent(user_request)
            fallback_used = True

        self._write_trace(
            endpoint="analyze_intent",
            user_request=user_request,
            result_status=response.status,
            result_intent=response.intent,
            blocked_reason=response.blocked_reason,
            extra=self._fallback_trace_extra(reason="model_call_failed") if fallback_used else None,
        )
        return response

    def summarize_change(self, request: AgentRunRequest) -> AgentRunResponse:
        """summary agent를 직접 실행한다.

        Args:
            request: Agent run 요청 모델.

        Returns:
            AgentRunResponse: summary 응답.

        Raises:
            없음.

        Side Effects:
            모델 호출과 trace 기록을 수행할 수 있다.
        """
        blocked_response = self._guard_user_request(
            user_request=request.user_request,
            response_type="run",
        )
        if blocked_response is not None:
            response = blocked_response
            self._write_trace(
                endpoint="summarize_change",
                user_request=request.user_request,
                result_status=response.status,
                result_intent=response.intent,
                blocked_reason=response.blocked_reason,
            )
            return response

        if self.agent_graph is None:
            response = self.fallback_service.summarize_change(request)
            self._write_trace(
                endpoint="summarize_change",
                user_request=request.user_request,
                result_status=response.status,
                result_intent=response.intent,
                extra=self._fallback_trace_extra(reason="agent_graph_not_initialized"),
            )
            return response

        fallback_used = False
        try:
            with self._langsmith_context(endpoint="summarize_change"):
                response = self.agent_graph.summarize_change(request)
        except Exception:
            self.logger.exception("AI Agent summarize-change 실행 중 오류가 발생했습니다.", exc_info=True)
            response = self.fallback_service.summarize_change(request)
            fallback_used = True

        self._write_trace(
            endpoint="summarize_change",
            user_request=request.user_request,
            result_status=response.status,
            result_intent=response.intent,
            blocked_reason=response.blocked_reason,
            extra=self._fallback_trace_extra(reason="model_call_failed") if fallback_used else None,
        )
        return response

    def rerank(self, request: AgentRunRequest) -> AgentRunResponse:
        """rerank agent를 직접 실행한다.

        Args:
            request: Agent run 요청 모델.

        Returns:
            AgentRunResponse: rerank 응답.

        Raises:
            없음.

        Side Effects:
            모델 호출과 trace 기록을 수행할 수 있다.
        """
        blocked_response = self._guard_user_request(
            user_request=request.user_request,
            response_type="run",
        )
        if blocked_response is not None:
            response = blocked_response
            self._write_trace(
                endpoint="rerank",
                user_request=request.user_request,
                result_status=response.status,
                result_intent=response.intent,
                blocked_reason=response.blocked_reason,
            )
            return response

        if self.agent_graph is None:
            response = self.fallback_service.rerank(request)
            self._write_trace(
                endpoint="rerank",
                user_request=request.user_request,
                result_status=response.status,
                result_intent=response.intent,
                extra=self._fallback_trace_extra(reason="agent_graph_not_initialized"),
            )
            return response

        fallback_used = False
        try:
            with self._langsmith_context(endpoint="rerank"):
                response = self.agent_graph.rerank(request)
        except Exception:
            self.logger.exception("AI Agent rerank 실행 중 오류가 발생했습니다.", exc_info=True)
            response = self.fallback_service.rerank(request)
            fallback_used = True

        self._write_trace(
            endpoint="rerank",
            user_request=request.user_request,
            result_status=response.status,
            result_intent=response.intent,
            blocked_reason=response.blocked_reason,
            extra=self._fallback_trace_extra(reason="model_call_failed") if fallback_used else None,
        )
        return response

    def explain_item(self, request: AgentExplainItemRequest) -> AgentExplainItemResponse:
        """explain agent를 직접 실행한다.

        Args:
            request: 아이템 설명 요청 모델.

        Returns:
            AgentExplainItemResponse: explain 응답.

        Raises:
            없음.

        Side Effects:
            모델 호출과 trace 기록을 수행할 수 있다.
        """
        if self.agent_graph is None:
            response = self.fallback_service.explain_item(request)
            self._write_trace(
                endpoint="explain_item",
                user_request=None,
                result_status=response.status,
                result_intent="explain_item",
                extra={
                    "internal_item_id": request.internal_item_id,
                    **self._fallback_trace_extra(reason="agent_graph_not_initialized"),
                },
            )
            return response

        fallback_used = False
        try:
            with self._langsmith_context(endpoint="explain_item"):
                response = self.agent_graph.explain_item(request)
        except Exception:
            self.logger.exception("AI Agent explain-item 실행 중 오류가 발생했습니다.", exc_info=True)
            response = self.fallback_service.explain_item(request)
            fallback_used = True

        self._write_trace(
            endpoint="explain_item",
            user_request=None,
            result_status=response.status,
            result_intent="explain_item",
            extra=(
                {
                    "internal_item_id": request.internal_item_id,
                    **self._fallback_trace_extra(reason="model_call_failed"),
                }
                if fallback_used
                else {"internal_item_id": request.internal_item_id}
            ),
        )
        return response

    def run(self, request: AgentRunRequest) -> AgentRunResponse:
        """LangGraph 라우팅을 통해 task agent를 실행한다.

        Args:
            request: Agent run 요청 모델.

        Returns:
            AgentRunResponse: 최종 agent 응답.

        Raises:
            없음.

        Side Effects:
            모델 호출과 trace 기록을 수행할 수 있다.
        """
        blocked_response = self._guard_user_request(
            user_request=request.user_request,
            response_type="run",
        )
        if blocked_response is not None:
            response = blocked_response
            self._write_trace(
                endpoint="run",
                user_request=request.user_request,
                result_status=response.status,
                result_intent=response.intent,
                blocked_reason=response.blocked_reason,
            )
            return response

        if self.agent_graph is None:
            response = self.fallback_service.run(request)
            self._write_trace(
                endpoint="run",
                user_request=request.user_request,
                result_status=response.status,
                result_intent=response.intent,
                extra=self._fallback_trace_extra(reason="agent_graph_not_initialized"),
            )
            return response

        fallback_used = False
        try:
            with self._langsmith_context(endpoint="run"):
                response = self.agent_graph.run(request)
        except Exception:
            self.logger.exception("AI Agent run 실행 중 오류가 발생했습니다.", exc_info=True)
            response = self.fallback_service.run(request)
            fallback_used = True

        self._write_trace(
            endpoint="run",
            user_request=request.user_request,
            result_status=response.status,
            result_intent=response.intent,
            blocked_reason=response.blocked_reason,
            extra=self._fallback_trace_extra(reason="model_call_failed") if fallback_used else None,
        )
        return response
