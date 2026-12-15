from __future__ import annotations

import os
from typing import Any

import litellm
from litellm import exceptions as litellm_exc

from aegisroute.config import ProviderConfig
from aegisroute.schemas import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    Usage,
)

litellm.suppress_debug_info = True

_LITELLM_PROVIDER_PREFIX = {
    "google": "gemini",
    "groq": "groq",
    "cloudflare": "cloudflare",
    "openai": "openai",
}


class ProviderError(Exception):
    def __init__(
        self,
        message: str,
        *,
        provider: str,
        status_code: int = 502,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.provider = provider
        self.status_code = status_code
        self.retryable = retryable


def to_litellm_model(provider_name: str, model_id: str) -> str:
    prefix = _LITELLM_PROVIDER_PREFIX.get(provider_name, provider_name)
    if model_id.startswith(f"{prefix}/"):
        return model_id
    return f"{prefix}/{model_id}"


def _classify_litellm_error(exc: Exception, provider: str) -> ProviderError:
    status_code = getattr(exc, "status_code", None) or 502
    retryable_types = (
        litellm_exc.RateLimitError,
        litellm_exc.ServiceUnavailableError,
        litellm_exc.APIConnectionError,
        litellm_exc.Timeout,
        litellm_exc.InternalServerError,
    )
    retryable = isinstance(exc, retryable_types) or status_code in {
        408,
        429,
        500,
        502,
        503,
        504,
    }
    return ProviderError(
        f"{provider} error: {exc}",
        provider=provider,
        status_code=int(status_code),
        retryable=retryable,
    )


async def call_litellm(
    config: ProviderConfig,
    request: ChatCompletionRequest,
    model_id: str,
    timeout_seconds: float,
) -> ChatCompletionResponse:
    """Translate OpenAI request and invoke the target provider via LiteLLM."""
    if config.name == "cloudflare" and config.account_id:
        os.environ.setdefault("CLOUDFLARE_ACCOUNT_ID", config.account_id)

    kwargs: dict[str, Any] = {
        "model": to_litellm_model(config.name, model_id),
        "messages": [m.model_dump(exclude_none=True) for m in request.messages],
        "api_key": config.api_key,
        "timeout": timeout_seconds,
        "stream": False,
        "num_retries": 0,  # Retries and fallbacks are managed by ProxyRouter.
    }

    if config.base_url and config.name == "openai":
        kwargs["api_base"] = config.base_url
    if request.temperature is not None:
        kwargs["temperature"] = request.temperature
    max_tokens = request.max_tokens or config.default_max_tokens
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    if request.top_p is not None:
        kwargs["top_p"] = request.top_p
    if request.stop is not None:
        kwargs["stop"] = request.stop

    try:
        response = await litellm.acompletion(**kwargs)
    except Exception as exc:
        raise _classify_litellm_error(exc, config.name) from exc

    data = response.model_dump() if hasattr(response, "model_dump") else dict(response)

    choices = [
        ChatCompletionChoice(
            index=c.get("index", idx),
            message=ChatMessage(
                role=c.get("message", {}).get("role", "assistant"),
                content=c.get("message", {}).get("content", "") or "",
            ),
            finish_reason=c.get("finish_reason", "stop"),
        )
        for idx, c in enumerate(data.get("choices", []))
    ]

    raw_usage = data.get("usage") or {}
    usage = Usage(
        prompt_tokens=int(raw_usage.get("prompt_tokens", 0) or 0),
        completion_tokens=int(raw_usage.get("completion_tokens", 0) or 0),
        total_tokens=int(raw_usage.get("total_tokens", 0) or 0),
    )

    resp_kwargs: dict[str, Any] = {
        "model": f"{config.name}/{model_id}",
        "choices": choices,
        "usage": usage,
        "provider": config.name,
    }
    if data.get("id"):
        resp_kwargs["id"] = data["id"]
    if data.get("created") is not None:
        resp_kwargs["created"] = int(data["created"])

    return ChatCompletionResponse(**resp_kwargs)
