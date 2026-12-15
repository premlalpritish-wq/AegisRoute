from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException

from aegisroute.config import ProxySettings, load_settings
from aegisroute.providers import ProviderError
from aegisroute.router import ProxyRouter
from aegisroute.schemas import ChatCompletionRequest, ChatCompletionResponse, ModelListResponse


def create_app(settings: ProxySettings | None = None) -> FastAPI:
    resolved_settings = settings or load_settings()
    router = ProxyRouter(resolved_settings)

    app = FastAPI(
        title="AegisRoute",
        description="Bare-minimum LiteLLM proxy starter",
        version="0.1.0",
    )
    app.state.router = router

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "engine": "litellm",
            "providers": resolved_settings.provider_order,
        }

    @app.get("/v1/models", response_model=ModelListResponse)
    async def list_models() -> ModelListResponse:
        return ModelListResponse(data=router.list_models())

    @app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
    async def chat_completions(request: ChatCompletionRequest) -> ChatCompletionResponse:
        if request.stream:
            raise HTTPException(
                status_code=400,
                detail="Streaming is not implemented in this bare-minimum starter; set stream=false.",
            )
        try:
            return await router.route_chat_completion(request)
        except ProviderError as exc:
            raise HTTPException(
                status_code=exc.status_code,
                detail={"error": exc.message, "provider": exc.provider},
            ) from exc

    return app


app = create_app()
