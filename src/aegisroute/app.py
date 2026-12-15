from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException

from aegisroute.config import ProxySettings, load_settings
from aegisroute.providers import ProviderError
from aegisroute.router import ProxyRouter
from aegisroute.schemas import ChatCompletionRequest, ChatCompletionResponse, ModelListResponse


def create_app(settings: ProxySettings | None = None) -> FastAPI:
    resolved_settings = settings or load_settings()
    router = ProxyRouter(resolved_settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async with httpx.AsyncClient(timeout=resolved_settings.timeout_seconds) as client:
            app.state.http_client = client
            app.state.router = router
            yield

    app = FastAPI(
        title="AegisRoute",
        description="Bare-minimum lightweight LLM proxy starter",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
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
            return await router.route_chat_completion(request, app.state.http_client)
        except ProviderError as exc:
            raise HTTPException(
                status_code=exc.status_code,
                detail={"error": exc.message, "provider": exc.provider},
            ) from exc

    return app


app = create_app()
