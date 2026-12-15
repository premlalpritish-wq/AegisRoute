from __future__ import annotations

from types import SimpleNamespace

import litellm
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


def _fake_model_response(content: str, prompt_tokens: int = 10, completion_tokens: int = 4):
    payload = {
        "id": "chatcmpl-test123",
        "created": 1700000000,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }
    return SimpleNamespace(model_dump=lambda: payload)


async def test_google_gemini_routed_via_litellm(monkeypatch):
    captured = {}

    async def fake_acompletion(**kwargs):
        captured.update(kwargs)
        return _fake_model_response("Hello from Gemini via LiteLLM!")

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)

    app = create_app(_test_settings())
    with TestClient(app) as client:
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "google/gemini-2.5-flash",
                "messages": [
                    {"role": "system", "content": "Be concise."},
                    {"role": "user", "content": "Hi"},
                ],
                "temperature": 0.2,
                "max_tokens": 64,
            },
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["provider"] == "google"
    assert data["model"] == "google/gemini-2.5-flash"
    assert data["choices"][0]["message"]["content"] == "Hello from Gemini via LiteLLM!"
    assert data["usage"] == {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14}

    assert captured["model"] == "gemini/gemini-2.5-flash"
    assert captured["api_key"] == "test-google-key"
    assert captured["temperature"] == 0.2
    assert captured["max_tokens"] == 64


async def test_cloudflare_routed_via_litellm(monkeypatch):
    captured = {}

    async def fake_acompletion(**kwargs):
        captured.update(kwargs)
        return _fake_model_response("Hello from Cloudflare!", prompt_tokens=6, completion_tokens=5)

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)

    app = create_app(_test_settings())
    with TestClient(app) as client:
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
    assert captured["model"] == "cloudflare/@cf/meta/llama-3.1-8b-instruct"


async def test_retry_on_transient_rate_limit_then_succeed(monkeypatch):
    calls = {"count": 0}

    async def fake_acompletion(**kwargs):
        calls["count"] += 1
        if calls["count"] < 3:
            raise litellm.exceptions.RateLimitError(
                message="rate limited",
                llm_provider="groq",
                model=kwargs["model"],
            )
        return _fake_model_response("Recovered!", prompt_tokens=3, completion_tokens=2)

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)

    app = create_app(_test_settings(max_retries=2))
    with TestClient(app) as client:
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


async def test_fallback_to_next_provider_after_retries_exhausted(monkeypatch):
    seen_models: list[str] = []

    async def fake_acompletion(**kwargs):
        seen_models.append(kwargs["model"])
        if kwargs["model"].startswith("groq/"):
            raise litellm.exceptions.ServiceUnavailableError(
                message="service unavailable",
                llm_provider="groq",
                model=kwargs["model"],
            )
        return _fake_model_response("Fallback worked", prompt_tokens=4, completion_tokens=2)

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)

    app = create_app(_test_settings(max_retries=1))
    with TestClient(app) as client:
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
    assert seen_models == [
        "groq/llama-3.3-70b-versatile",
        "groq/llama-3.3-70b-versatile",
        "gemini/gemini-2.5-flash",
    ]


async def test_health_models_and_non_streaming_guard():
    app = create_app(_test_settings())
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["engine"] == "litellm"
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
