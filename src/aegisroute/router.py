from __future__ import annotations

import asyncio
from dataclasses import dataclass

import httpx

from aegisroute.config import ProxySettings
from aegisroute.providers import BaseProvider, ProviderError, build_provider
from aegisroute.schemas import ChatCompletionRequest, ChatCompletionResponse, ModelInfo


@dataclass(frozen=True)
class RouteTarget:
    provider_name: str
    model_id: str


class ProxyRouter:
    """Routes OpenAI chat requests across configured providers with retries and fallback."""

    def __init__(self, settings: ProxySettings) -> None:
        self.settings = settings
        self.providers: dict[str, BaseProvider] = {
            name: build_provider(cfg) for name, cfg in settings.providers.items()
        }

    def list_models(self) -> list[ModelInfo]:
        models: list[ModelInfo] = []
        for name in self.settings.provider_order:
            cfg = self.settings.providers[name]
            models.append(ModelInfo(id=f"{name}/{cfg.default_model}", owned_by=name))
        return models

    def resolve_targets(self, request: ChatCompletionRequest) -> list[RouteTarget]:
        if not self.settings.provider_order:
            raise ProviderError(
                "No LLM providers configured. Set API keys in .env.",
                provider="router",
                status_code=503,
                retryable=False,
            )

        requested = (request.model or "default").strip()
        targets: list[RouteTarget] = []

        if requested in ("default", "auto"):
            return [
                RouteTarget(name, self.settings.providers[name].default_model)
                for name in self.settings.provider_order
            ]

        if "/" in requested and not requested.startswith("@cf/"):
            prefix, model_id = requested.split("/", 1)
            if prefix in self.providers:
                targets.append(RouteTarget(prefix, model_id))
            else:
                raise ProviderError(
                    f"Provider '{prefix}' is not configured.",
                    provider="router",
                    status_code=400,
                    retryable=False,
                )
        else:
            matched_provider = self._infer_provider(requested)
            if matched_provider and matched_provider in self.providers:
                targets.append(RouteTarget(matched_provider, requested))
            else:
                raise ProviderError(
                    f"Model '{requested}' could not be matched to a configured provider. Use '<provider>/<model>' or 'default'.",
                    provider="router",
                    status_code=400,
                    retryable=False,
                )

        if request.fallback:
            seen = {t.provider_name for t in targets}
            for name in self.settings.provider_order:
                if name not in seen:
                    targets.append(
                        RouteTarget(name, self.settings.providers[name].default_model)
                    )
        return targets

    def _infer_provider(self, model_name: str) -> str | None:
        for name, cfg in self.settings.providers.items():
            if cfg.default_model == model_name:
                return name
        lower = model_name.lower()
        if lower.startswith("gemini"):
            return "google"
        if lower.startswith("@cf/"):
            return "cloudflare"
        if lower.startswith(("gpt-", "o1", "o3", "o4")):
            return "openai"
        if lower.startswith(("llama", "mixtral", "gemma", "qwen", "deepseek")):
            return "groq" if "groq" in self.providers else None
        return None

    async def route_chat_completion(
        self,
        request: ChatCompletionRequest,
        client: httpx.AsyncClient,
    ) -> ChatCompletionResponse:
        targets = self.resolve_targets(request)
        last_error: ProviderError | None = None

        for target in targets:
            provider = self.providers[target.provider_name]
            attempts = self.settings.max_retries + 1

            for attempt in range(attempts):
                try:
                    return await provider.chat_completion(
                        request=request,
                        model_id=target.model_id,
                        client=client,
                    )
                except ProviderError as exc:
                    last_error = exc
                    if not exc.retryable or attempt >= attempts - 1:
                        break
                    delay = self.settings.retry_base_delay * (2**attempt)
                    if delay > 0:
                        await asyncio.sleep(delay)

        assert last_error is not None
        raise last_error
