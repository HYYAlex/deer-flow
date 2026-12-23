"""Keep the outbound model request inside the model's declared context window.

Compaction (``DeerFlowSummarizationMiddleware``) is the primary way history
shrinks, but it is an LLM call: it can be skipped, fail, or sit in the
chunk-limit cooldown. Nothing else bounds the assembled request today, so a
thread that outgrew the window keeps failing with a provider 400. This guard is
the backstop for those turns.

It runs at the model-call boundary and edits the request copy only. The stored
thread state, checkpoints and memory are untouched; when the request already
fits, the guard does nothing. It requires a declared window (``context_window``
on the model entry, attached to the model profile as ``max_input_tokens``);
without one there is no budget to enforce, and the overflow recovery in
``LLMErrorHandlingMiddleware`` still covers the provider rejection.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Sequence
from contextvars import ContextVar, Token
from dataclasses import dataclass
from functools import partial
from typing import Any, override

from langchain.agents import AgentState
from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ModelCallResult, ModelRequest, ModelResponse
from langchain_core.messages import SystemMessage
from langchain_core.messages.utils import count_tokens_approximately

from deerflow.agents.middlewares.context_window import CONTEXT_TRIM_POLICY, replace_request_messages, trim_messages_to_budget

logger = logging.getLogger(__name__)

# Share of the window kept free for the completion and provider framing when the
# model entry does not declare an output cap. Provider rejects in the field are
# reported in total tokens, so the guard budgets against the same total.
_DEFAULT_OUTPUT_RESERVE_RATIO = 0.1
_MIN_OUTPUT_RESERVE_TOKENS = 1024


def _positive_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return None


@dataclass
class ContextBudgetAttempt:
    """Per-call state shared between outer retry/failover and inner budgeting."""

    delivered_request: Any = None
    delivered_tokens: int | None = None
    system_tokens: int = 0
    tool_tokens: int = 0
    explicit_output_cap: int | None = None
    token_counter: Callable[..., int] | None = None
    retry_target_tokens: int | None = None
    retry_model: Any = None

    def clear_delivered(self) -> None:
        self.delivered_request = None
        self.delivered_tokens = None
        self.system_tokens = 0
        self.tool_tokens = 0
        self.explicit_output_cap = None
        self.token_counter = None

    def reset_for_model_switch(self) -> None:
        self.clear_delivered()
        self.retry_target_tokens = None
        self.retry_model = None


_ACTIVE_CONTEXT_BUDGET_ATTEMPT: ContextVar[ContextBudgetAttempt | None] = ContextVar(
    "deerflow_active_context_budget_attempt",
    default=None,
)


def enter_context_budget_attempt() -> tuple[ContextBudgetAttempt, Token[ContextBudgetAttempt | None]]:
    attempt = ContextBudgetAttempt()
    return attempt, _ACTIVE_CONTEXT_BUDGET_ATTEMPT.set(attempt)


def reset_context_budget_attempt(token: Token[ContextBudgetAttempt | None]) -> None:
    _ACTIVE_CONTEXT_BUDGET_ATTEMPT.reset(token)


def current_context_budget_attempt() -> ContextBudgetAttempt | None:
    return _ACTIVE_CONTEXT_BUDGET_ATTEMPT.get()


def _callable_identity(counter: Callable[..., int]) -> str:
    if isinstance(counter, partial):
        func_identity = _callable_identity(counter.func)
        return f"{func_identity}(args={counter.args}, kwargs={counter.keywords})"

    module = getattr(counter, "__module__", "")
    qualname = getattr(counter, "__qualname__", None) or getattr(counter, "__name__", None) or type(counter).__name__

    return f"{module}.{qualname}" if module else str(qualname)


class ContextBudgetMiddleware(AgentMiddleware[AgentState]):
    """Trim the request copy when it would exceed the model's context window."""

    def __init__(
        self,
        max_input_tokens: int | None = None,
        *,
        output_reserve_tokens: int | None = None,
        fallback_models: Sequence[Any] = (),
        fallback_only: bool = False,
        token_counter: Callable[..., int] = count_tokens_approximately,
    ) -> None:
        super().__init__()
        self._max_input_tokens = _positive_int(max_input_tokens)
        self._output_reserve_tokens = _positive_int(output_reserve_tokens)
        self._fallback_only = bool(fallback_only)
        self._fallback_budgets = tuple(
            (
                getattr(fallback, "name", None),
                getattr(fallback, "model", None),
                _positive_int(getattr(fallback, "context_window", None)),
                _positive_int(getattr(fallback, "output_cap", None)),
            )
            for fallback in fallback_models
        )

        if token_counter is count_tokens_approximately:
            self._token_counter = partial(token_counter, use_usage_metadata_scaling=True)
        else:
            self._token_counter = token_counter

    def _count_tools(self, tools: list[Any]) -> int:
        if not tools:
            return 0
        # Tool-schema tokens are estimated by langchain-core only: it accepts
        # the tools= keyword and knows the schema layout. The injected
        # token_counter governs message counting (and usage_metadata scaling)
        # and may be a plain callable that takes no keywords, so do not route
        # tool counting through it.
        return count_tokens_approximately([], tools=tools)

    @classmethod
    def from_model_config(
        cls,
        model_config: Any,
        *,
        fallback_models: Sequence[Any] = (),
        fallback_only: bool = False,
    ) -> ContextBudgetMiddleware:
        window = _positive_int(getattr(model_config, "context_window", None))
        output_cap = _positive_int(getattr(model_config, "max_tokens", None))
        return cls(
            window,
            output_reserve_tokens=output_cap,
            fallback_models=fallback_models,
            fallback_only=fallback_only,
        )

    def release_policy_parameters(self) -> dict[str, object]:
        params: dict[str, object] = {
            "context_trim_policy": CONTEXT_TRIM_POLICY,
            "max_input_tokens": self._max_input_tokens,
            "output_reserve_tokens": self._output_reserve_tokens,
            "default_output_reserve_ratio": _DEFAULT_OUTPUT_RESERVE_RATIO,
            "min_output_reserve_tokens": _MIN_OUTPUT_RESERVE_TOKENS,
            "token_counter": _callable_identity(self._token_counter),
        }
        if self._fallback_only:
            params["fallback_only"] = True
        if self._fallback_budgets:
            params["fallback_budgets"] = [
                {
                    "name": name,
                    "max_input_tokens": max_input_tokens,
                    "output_reserve_tokens": output_reserve_tokens,
                }
                for name, _model, max_input_tokens, output_reserve_tokens in self._fallback_budgets
            ]
        return params

    @staticmethod
    def _profile_max_input_tokens(model: Any) -> int | None:
        profile = getattr(model, "profile", None)
        if not isinstance(profile, dict):
            return None
        return _positive_int(profile.get("max_input_tokens"))

    def _window_and_reserve_for(self, request: ModelRequest) -> tuple[int | None, int | None]:
        model = getattr(request, "model", None)
        if model is not None:
            for _name, fallback_model, fallback_window, fallback_reserve in self._fallback_budgets:
                if fallback_model is model:
                    window = fallback_window if fallback_window is not None else self._profile_max_input_tokens(model)
                    return window, fallback_reserve
        if self._fallback_only:
            return None, None
        window = self._max_input_tokens
        if window is None:
            window = self._profile_max_input_tokens(model)
        return window, self._output_reserve_tokens

    def _budget_for(self, request: ModelRequest) -> int | None:
        window, explicit_reserve = self._window_and_reserve_for(request)
        if window is None:
            return None
        reserve = explicit_reserve or max(_MIN_OUTPUT_RESERVE_TOKENS, int(window * _DEFAULT_OUTPUT_RESERVE_RATIO))
        return max(1, window - reserve)

    def _record_delivered(
        self,
        attempt: ContextBudgetAttempt | None,
        request: ModelRequest,
        *,
        total_tokens: int,
        system_tokens: int,
        tool_tokens: int,
        explicit_output_cap: int | None,
    ) -> None:
        if attempt is None:
            return
        attempt.delivered_request = request
        attempt.delivered_tokens = total_tokens
        attempt.system_tokens = system_tokens
        attempt.tool_tokens = tool_tokens
        attempt.explicit_output_cap = explicit_output_cap
        attempt.token_counter = self._token_counter

    def _bounded_request(self, request: ModelRequest) -> ModelRequest:
        messages = getattr(request, "messages", None)
        if not isinstance(messages, list) or not messages:
            return request
        attempt = current_context_budget_attempt()
        _window, explicit_reserve = self._window_and_reserve_for(request)
        budget = self._budget_for(request)
        if attempt is not None and attempt.retry_target_tokens is not None and (attempt.retry_model is None or attempt.retry_model is getattr(request, "model", None)):
            retry_budget = max(1, attempt.retry_target_tokens)
            budget = retry_budget if budget is None else min(budget, retry_budget)
        system_message = getattr(request, "system_message", None)
        tools = list(getattr(request, "tools", None) or [])
        system_tokens = self._token_counter([system_message]) if isinstance(system_message, SystemMessage) else 0
        tool_tokens = self._count_tools(tools)
        if budget is None:
            if attempt is not None:
                total = self._token_counter(messages) + system_tokens + tool_tokens
                self._record_delivered(
                    attempt,
                    request,
                    total_tokens=total,
                    system_tokens=system_tokens,
                    tool_tokens=tool_tokens,
                    explicit_output_cap=explicit_reserve,
                )
            return request
        total = self._token_counter(messages) + system_tokens + tool_tokens
        if total <= budget:
            self._record_delivered(
                attempt,
                request,
                total_tokens=total,
                system_tokens=system_tokens,
                tool_tokens=tool_tokens,
                explicit_output_cap=explicit_reserve,
            )
            return request
        message_budget = budget - system_tokens - tool_tokens
        if message_budget <= 0:
            logger.warning(
                "Request exceeds the model context window and the system prompt and tools alone fill the budget: tokens=%d budget=%d system=%d tools=%d",
                total,
                budget,
                system_tokens,
                tool_tokens,
            )
            self._record_delivered(
                attempt,
                request,
                total_tokens=total,
                system_tokens=system_tokens,
                tool_tokens=tool_tokens,
                explicit_output_cap=explicit_reserve,
            )
            return request
        trimmed = trim_messages_to_budget(messages, target_tokens=message_budget, token_counter=self._token_counter)
        if trimmed is None:
            logger.warning(
                "Request exceeds the model context window and cannot be trimmed without dropping the active turn: tokens=%d budget=%d",
                total,
                budget,
            )
            self._record_delivered(
                attempt,
                request,
                total_tokens=total,
                system_tokens=system_tokens,
                tool_tokens=tool_tokens,
                explicit_output_cap=explicit_reserve,
            )
            return request
        logger.warning(
            "Request trimmed to fit the model context window: tokens=%d budget=%d messages=%d->%d",
            total,
            budget,
            len(messages),
            len(trimmed),
        )
        final_request = replace_request_messages(request, trimmed) or request
        if attempt is not None:
            final_messages = getattr(final_request, "messages", messages)
            final_total = self._token_counter(final_messages) + system_tokens + tool_tokens
            self._record_delivered(
                attempt,
                final_request,
                total_tokens=final_total,
                system_tokens=system_tokens,
                tool_tokens=tool_tokens,
                explicit_output_cap=explicit_reserve,
            )
        return final_request

    def bound_request(self, request: ModelRequest) -> ModelRequest:
        """Apply this guard's budget to one request copy.

        Public so a model switch can reuse the same trimming with the model it
        is switching to: the middleware instance that wraps this call is
        anchored to the primary's window, which may be larger than a fallback's.
        """
        return self._bounded_request(request)

    @override
    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelCallResult:
        return handler(self.bound_request(request))

    @override
    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelCallResult:
        return await handler(self.bound_request(request))
