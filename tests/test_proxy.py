from __future__ import annotations

import json
import httpx
import pytest
from fastapi.testclient import TestClient

from aegisroute.app import create_app
from aegisroute.config import ProviderConfig, ProxySettings


def _test_settings(max_retries: int = 2) -> ProxySettings:
    return ProxySettings(
        providers={
            "groq": ProviderConfig(
                name="groq",
                api_key="test-groq-key",
                default_model="llama-3.3-70b-versatile",
                base_url="https://api.groq.com/openai/v1",
            ),
            "google": ProviderConfig(
                name="google",
                api_key="test-google-key",
                default_model="gemini-2.5-flash",
                base_url="https://generativelanguage.googleapis.com/v1beta",
            ),
            "cloudflare": ProviderConfig(
                name="cloudflare",
                api_key="test-cf-token",
                account_id="test-cf-account",
                default_model="@cf/meta/llama-3.1-8b-instruct",
                base_url="https://api.cloudflare.com/client/v4",
            ),
        },
        provider_order=["groq", "google", "cloudflare"],
        max_retries=max_retries,
        retry_base_delay=0.0,
        timeout_seconds=5.0,
    )


def _mock_client(handler):
    transport = httpx.MockTransport(handler)
    return httpx.AsyncClient(transport=transport)


async def test_google_gemini_format_translation():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content.decode())
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {"parts": [{"text": "Hello from Gemini!"}]},
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 10,
                    "candidatesTokenCount": 4,
                    "totalTokenCount": 14,
                },
            },
        )

    app = create_app(_test_settings())
    with TestClient(app) as client:
        app.state.http_client = _mock_client(handler)
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "google/gemini-2.5-flash",
                "messages": [
                    {"role": "system", "content": "Be concise."},
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Hello!"},
                    {"role": "user", "content": "Who are you?"},
                ],
                "temperature": 0.2,
                "max_tokens": 64,
            },
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["provider"] == "google"
    assert data["model"] == "google/gemini-2.5-flash"
    assert data["choices"][0]["message"]["content"] == "Hello from Gemini!"
    assert data["choices"][0]["finish_reason"] == "stop"
    assert data["usage"] == {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14}

    assert captured["headers"]["x-goog-api-key"] == "test-google-key"
    assert captured["body"]["systemInstruction"] == {"parts": [{"text": "Be concise."}]}
    assert [c["role"] for c in captured["body"]["contents"]] == ["user", "model", "user"]
    assert captured["body"]["generationConfig"] == {"temperature": 0.2, "maxOutputTokens": 64}


async def test_cloudflare_format_translation():
    def handler(request: httpx.Request) -> httpx.Response:
        assert "/accounts/test-cf-account/ai/run/@cf/meta/llama-3.1-8b-instruct" in str(request.url)
        return httpx.Response(
            200,
            json={
                "success": True,
                "result": {
                    "response": "Hello from Cloudflare!",
                    "usage": {"prompt_tokens": 6, "completion_tokens": 5, "total_tokens": 11},
                },
            },
        )

    app = create_app(_test_settings())
    with TestClient(app) as client:
        app.state.http_client = _mock_client(handler)
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "cloudflare/@cf/meta/llama-3.1-8b-instruct",
                "messages": [{"role": "user", "content": "Hi"}],
            },
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["provider"] == "cloudflare"
    assert data["choices"][0]["message"]["content"] == "Hello from Cloudflare!"
    assert data["usage"]["total_tokens"] == 11


async def test_retry_on_transient_429_then_succeed():
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        if calls["count"] < 3:
            return httpx.Response(429, text="rate limited")
        return httpx.Response(
            200,
            json={
                "id": "groq-1",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "Recovered!"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
            },
        )

    app = create_app(_test_settings(max_retries=2))
    with TestClient(app) as client:
        app.state.http_client = _mock_client(handler)
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "groq/llama-3.3-70b-versatile",
                "messages": [{"role": "user", "content": "Ping"}],
            },
        )

    assert resp.status_code == 200
    assert calls["count"] == 3
    assert resp.json()["choices"][0]["message"]["content"] == "Recovered!"


async def test_fallback_to_next_provider_after_retries_exhausted():
    seen_hosts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_hosts.append(request.url.host)
        if request.url.host == "api.groq.com":
            return httpx.Response(503, text="service unavailable")
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": "Fallback worked"}]}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 4, "candidatesTokenCount": 2, "totalTokenCount": 6},
            },
        )

    app = create_app(_test_settings(max_retries=1))
    with TestClient(app) as client:
        app.state.http_client = _mock_client(handler)
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "default",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )

    assert resp.status_code == 200
    assert resp.json()["provider"] == "google"
    assert resp.json()["choices"][0]["message"]["content"] == "Fallback worked"
    assert seen_hosts == ["api.groq.com", "api.groq.com", "generativelanguage.googleapis.com"]


async def test_health_models_and_non_streaming_guard():
    app = create_app(_test_settings())
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["providers"] == ["groq", "google", "cloudflare"]

        models = client.get("/v1/models")
        assert models.status_code == 200
        assert [m["id"] for m in models.json()["data"]] == [
            "groq/llama-3.3-70b-versatile",
            "google/gemini-2.5-flash",
            "cloudflare/@cf/meta/llama-3.1-8b-instruct",
        ]

        stream_resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "default",
                "messages": [{"role": "user", "content": "Hi"}],
                "stream": True,
            },
        )
        assert stream_resp.status_code == 400
