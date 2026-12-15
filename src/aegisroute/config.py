from __future__ import annotations

import os
from dataclasses import dataclass, field
from dotenv import load_dotenv


@dataclass(frozen=True)
class ProviderConfig:
    name: str
    api_key: str
    default_model: str
    base_url: str | None = None
    account_id: str | None = None
    default_max_tokens: int | None = None


@dataclass(frozen=True)
class ProxySettings:
    providers: dict[str, ProviderConfig] = field(default_factory=dict)
    provider_order: list[str] = field(default_factory=list)
    max_retries: int = 2
    retry_base_delay: float = 0.5
    timeout_seconds: float = 30.0


def _int_env(name: str) -> int | None:
    raw = os.getenv(name)
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def load_settings(dotenv_path: str | None = None) -> ProxySettings:
    load_dotenv(dotenv_path=dotenv_path)

    providers: dict[str, ProviderConfig] = {}
    order: list[str] = []

    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if groq_key:
        providers["groq"] = ProviderConfig(
            name="groq",
            api_key=groq_key,
            default_model=os.getenv("GROQ_MODEL_ID", "llama-3.3-70b-versatile").strip(),
            base_url=os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1").strip(),
            default_max_tokens=_int_env("GROQ_MAX_COMPLETION_TOKENS"),
        )
        order.append("groq")

    google_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if google_key:
        providers["google"] = ProviderConfig(
            name="google",
            api_key=google_key,
            default_model=os.getenv("GOOGLE_MODEL_ID", "gemini-2.5-flash").strip(),
            base_url=os.getenv(
                "GOOGLE_BASE_URL",
                "https://generativelanguage.googleapis.com/v1beta",
            ).strip(),
            default_max_tokens=_int_env("GOOGLE_MAX_TOKENS"),
        )
        order.append("google")

    cf_token = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
    cf_account = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
    if cf_token and cf_account:
        providers["cloudflare"] = ProviderConfig(
            name="cloudflare",
            api_key=cf_token,
            account_id=cf_account,
            default_model=os.getenv(
                "CLOUDFLARE_MODEL_ID", "@cf/meta/llama-3.1-8b-instruct"
            ).strip(),
            base_url=os.getenv(
                "CLOUDFLARE_BASE_URL", "https://api.cloudflare.com/client/v4"
            ).strip(),
            default_max_tokens=_int_env("CLOUDFLARE_MAX_TOKENS"),
        )
        order.append("cloudflare")

    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    if openai_key:
        providers["openai"] = ProviderConfig(
            name="openai",
            api_key=openai_key,
            default_model=os.getenv("OPENAI_MODEL_ID", "gpt-4o-mini").strip(),
            base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip(),
            default_max_tokens=_int_env("OPENAI_MAX_TOKENS"),
        )
        order.append("openai")

    max_retries = _int_env("PROXY_MAX_RETRIES")
    timeout = _int_env("PROXY_TIMEOUT_SECONDS") or _int_env("BENCH_TIMEOUT_SECONDS")

    return ProxySettings(
        providers=providers,
        provider_order=order,
        max_retries=2 if max_retries is None else max(0, max_retries),
        retry_base_delay=float(os.getenv("PROXY_RETRY_BASE_DELAY", "0.5")),
        timeout_seconds=float(timeout if timeout is not None else 30),
    )
