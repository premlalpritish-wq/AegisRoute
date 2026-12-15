from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import httpx

from aegisroute.config import ProviderConfig
from aegisroute.schemas import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    Usage,
)

RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}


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


def extract_text_content(content: str | list[dict[str, Any]] | None) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for item in content:
        if isinstance(item, dict) and item.get("type") == "text":
            parts.append(str(item.get("text", "")))
    return "\n".join(parts)


class BaseProvider(ABC):
    def __init__(self, config: ProviderConfig) -> None:
        self.config = config

    @abstractmethod
    async def chat_completion(
        self,
        request: ChatCompletionRequest,
        model_id: str,
        client: httpx.AsyncClient,
    ) -> ChatCompletionResponse:
        raise NotImplementedError


class OpenAICompatibleProvider(BaseProvider):
    """Adapter for OpenAI-compatible endpoints (OpenAI, Groq, etc.)."""

    async def chat_completion(
        self,
        request: ChatCompletionRequest,
        model_id: str,
        client: httpx.AsyncClient,
    ) -> ChatCompletionResponse:
        base_url = (self.config.base_url or "https://api.openai.com/v1").rstrip("/")
        url = f"{base_url}/chat/completions"

        payload: dict[str, Any] = {
            "model": model_id,
            "messages": [
                {"role": m.role, "content": extract_text_content(m.content)}
                for m in request.messages
            ],
            "stream": False,
        }
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        max_tokens = request.max_tokens or self.config.default_max_tokens
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if request.top_p is not None:
            payload["top_p"] = request.top_p
        if request.stop is not None:
            payload["stop"] = request.stop

        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }

        data = await _post_json(client, url, headers=headers, json=payload, provider=self.config.name)

        choices = [
            ChatCompletionChoice(
                index=c.get("index", idx),
                message=ChatMessage(
                    role=c.get("message", {}).get("role", "assistant"),
                    content=c.get("message", {}).get("content", ""),
                ),
                finish_reason=c.get("finish_reason", "stop"),
            )
            for idx, c in enumerate(data.get("choices", []))
        ]
        raw_usage = data.get("usage") or {}
        usage = Usage(
            prompt_tokens=int(raw_usage.get("prompt_tokens", 0)),
            completion_tokens=int(raw_usage.get("completion_tokens", 0)),
            total_tokens=int(raw_usage.get("total_tokens", 0)),
        )
        return ChatCompletionResponse(
            id=data.get("id") or ChatCompletionResponse(model=model_id, choices=[]).id,
            created=int(data["created"]) if "created" in data else ChatCompletionResponse(model=model_id, choices=[]).created,
            model=f"{self.config.name}/{model_id}",
            choices=choices,
            usage=usage,
            provider=self.config.name,
        )


class GoogleGeminiProvider(BaseProvider):
    """Translates OpenAI chat format to/from Google Gemini generateContent API."""

    _FINISH_REASON_MAP = {
        "STOP": "stop",
        "MAX_TOKENS": "length",
        "SAFETY": "content_filter",
        "RECITATION": "content_filter",
    }

    async def chat_completion(
        self,
        request: ChatCompletionRequest,
        model_id: str,
        client: httpx.AsyncClient,
    ) -> ChatCompletionResponse:
        base_url = (
            self.config.base_url or "https://generativelanguage.googleapis.com/v1beta"
        ).rstrip("/")
        url = f"{base_url}/models/{model_id}:generateContent"

        system_parts: list[dict[str, str]] = []
        contents: list[dict[str, Any]] = []
        for msg in request.messages:
            text = extract_text_content(msg.content)
            if msg.role == "system":
                if text:
                    system_parts.append({"text": text})
            else:
                gemini_role = "model" if msg.role == "assistant" else "user"
                contents.append({"role": gemini_role, "parts": [{"text": text}]})

        payload: dict[str, Any] = {"contents": contents}
        if system_parts:
            payload["systemInstruction"] = {"parts": system_parts}

        gen_config: dict[str, Any] = {}
        if request.temperature is not None:
            gen_config["temperature"] = request.temperature
        max_tokens = request.max_tokens or self.config.default_max_tokens
        if max_tokens is not None:
            gen_config["maxOutputTokens"] = max_tokens
        if request.top_p is not None:
            gen_config["topP"] = request.top_p
        if request.stop is not None:
            gen_config["stopSequences"] = (
                [request.stop] if isinstance(request.stop, str) else request.stop
            )
        if gen_config:
            payload["generationConfig"] = gen_config

        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.config.api_key,
        }

        data = await _post_json(client, url, headers=headers, json=payload, provider=self.config.name)

        choices: list[ChatCompletionChoice] = []
        for idx, cand in enumerate(data.get("candidates", [])):
            parts = cand.get("content", {}).get("parts", [])
            text = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
            raw_reason = cand.get("finishReason", "STOP")
            finish_reason = self._FINISH_REASON_MAP.get(raw_reason, "stop")
            choices.append(
                ChatCompletionChoice(
                    index=idx,
                    message=ChatMessage(role="assistant", content=text),
                    finish_reason=finish_reason,
                )
            )

        if not choices:
            raise ProviderError(
                "Gemini returned no candidates",
                provider=self.config.name,
                status_code=502,
                retryable=True,
            )

        meta = data.get("usageMetadata") or {}
        prompt_tokens = int(meta.get("promptTokenCount", 0))
        completion_tokens = int(meta.get("candidatesTokenCount", 0))
        total_tokens = int(meta.get("totalTokenCount", prompt_tokens + completion_tokens))

        return ChatCompletionResponse(
            model=f"{self.config.name}/{model_id}",
            choices=choices,
            usage=Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
            ),
            provider=self.config.name,
        )


class CloudflareProvider(BaseProvider):
    """Translates OpenAI chat format to/from Cloudflare Workers AI REST API."""

    async def chat_completion(
        self,
        request: ChatCompletionRequest,
        model_id: str,
        client: httpx.AsyncClient,
    ) -> ChatCompletionResponse:
        if not self.config.account_id:
            raise ProviderError(
                "CLOUDFLARE_ACCOUNT_ID is missing",
                provider=self.config.name,
                status_code=500,
                retryable=False,
            )

        base_url = (
            self.config.base_url or "https://api.cloudflare.com/client/v4"
        ).rstrip("/")
        url = f"{base_url}/accounts/{self.config.account_id}/ai/run/{model_id}"

        payload: dict[str, Any] = {
            "messages": [
                {"role": m.role, "content": extract_text_content(m.content)}
                for m in request.messages
            ],
        }
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        max_tokens = request.max_tokens or self.config.default_max_tokens
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if request.top_p is not None:
            payload["top_p"] = request.top_p

        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }

        data = await _post_json(client, url, headers=headers, json=payload, provider=self.config.name)

        result = data.get("result") or {}
        if isinstance(result, dict) and "choices" in result:
            choices = [
                ChatCompletionChoice(
                    index=c.get("index", idx),
                    message=ChatMessage(
                        role=c.get("message", {}).get("role", "assistant"),
                        content=c.get("message", {}).get("content", ""),
                    ),
                    finish_reason=c.get("finish_reason", "stop"),
                )
                for idx, c in enumerate(result.get("choices", []))
            ]
        else:
            response_text = result.get("response", "") if isinstance(result, dict) else str(result)
            choices = [
                ChatCompletionChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content=response_text),
                    finish_reason="stop",
                )
            ]

        raw_usage = (result.get("usage") if isinstance(result, dict) else None) or {}
        prompt_tokens = int(raw_usage.get("prompt_tokens", 0))
        completion_tokens = int(raw_usage.get("completion_tokens", 0))
        total_tokens = int(raw_usage.get("total_tokens", prompt_tokens + completion_tokens))

        return ChatCompletionResponse(
            model=f"{self.config.name}/{model_id}",
            choices=choices,
            usage=Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
            ),
            provider=self.config.name,
        )


async def _post_json(
    client: httpx.AsyncClient,
    url: str,
    *,
    headers: dict[str, str],
    json: dict[str, Any],
    provider: str,
) -> dict[str, Any]:
    try:
        resp = await client.post(url, headers=headers, json=json)
    except (httpx.TimeoutException, httpx.TransportError) as exc:
        raise ProviderError(
            f"{provider} transport error: {exc}",
            provider=provider,
            status_code=504 if isinstance(exc, httpx.TimeoutException) else 502,
            retryable=True,
        ) from exc

    if resp.status_code >= 400:
        retryable = resp.status_code in RETRYABLE_STATUS_CODES
        raise ProviderError(
            f"{provider} HTTP {resp.status_code}: {resp.text[:300]}",
            provider=provider,
            status_code=resp.status_code,
            retryable=retryable,
        )

    return resp.json()


def build_provider(config: ProviderConfig) -> BaseProvider:
    if config.name == "google":
        return GoogleGeminiProvider(config)
    if config.name == "cloudflare":
        return CloudflareProvider(config)
    return OpenAICompatibleProvider(config)
