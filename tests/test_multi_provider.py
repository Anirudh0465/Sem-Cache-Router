# Several providers at once, chosen by the model a request names.
#
# The routing rule is checked as a pure function, then the real adapters are run
# against a fake upstream with one host per vendor, which is what shows the right
# request reaches the right host with the right key and is priced from the right
# table. The last tests drive the route, to prove what a caller sees for a model
# nothing serves. No test opens a socket or needs a key.

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.config import Settings
from app.models import ChatCompletionRequest, Message
from app.providers.base import ProviderError
from app.providers.factory import (
    build_model_router,
    build_provider,
    configured_providers,
    install_providers,
    uses_a_real_provider,
)
from app.providers.multi import ModelRouter, parse_routes, resolve
from app.providers.router import AllProvidersFailed

AUTH = {"Authorization": "Bearer test-key"}
REPLY = {
    "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000,
              "total_tokens": 2_000_000},
}


def settings_with(**overrides: Any) -> Settings:
    """All three vendors configured against fake hosts, ignoring any local .env."""
    values: dict[str, Any] = {
        "multi_provider_enabled": True,
        "OPENAI_API_KEY": "openai-key",
        "openai_base_url": "http://openai.test/v1",
        "GEMINI_API_KEY": "gemini-key",
        "gemini_base_url": "http://gemini.test/v1beta/openai",
        "ollama_base_url": "http://ollama.test/v1",
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)  # type: ignore[call-arg]


def chat(model: str) -> ChatCompletionRequest:
    return ChatCompletionRequest(model=model, messages=[Message(role="user", content="hi")])


class Upstream:
    """A fake pair of vendors that records every request and fails the hosts it is told to."""

    def __init__(self) -> None:
        self.failing: dict[str, int] = {}
        self.seen: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.seen.append(request)
        status = self.failing.get(request.url.host or "", 200)
        if status != 200:
            return httpx.Response(status, json={"error": "upstream"})
        return httpx.Response(200, json=REPLY)

    def calls_to(self, host: str) -> list[httpx.Request]:
        return [request for request in self.seen if request.url.host == host]

    @property
    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(self))


@pytest.fixture
def upstream() -> Upstream:
    return Upstream()


def model_router(upstream: Upstream, **overrides: Any) -> ModelRouter:
    router, _ = build_model_router(settings_with(**overrides), upstream.client)
    return router


# --- which provider serves a model ----------------------------------------------------------

ALL = ("openai", "gemini", "anthropic", "ollama")


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("gemini-2.5-flash", "gemini"),
        ("Gemini-2.5-Pro", "gemini"),
        ("gpt-4o-mini", "openai"),
        ("o3-mini", "openai"),
        ("o4-mini", "openai"),
        ("claude-3-haiku-20240307", "anthropic"),
        ("llama3.2:1b", "ollama"),
        ("qwen2.5:0.5b", "ollama"),
    ],
)
def test_a_model_goes_to_the_provider_that_serves_it(model: str, expected: str) -> None:
    assert resolve(model, (), ALL) == expected


def test_a_route_the_deployment_adds_is_checked_before_the_builtin_ones() -> None:
    assert resolve("gpt-oss:20b", (("gpt-oss", "ollama"),), ALL) == "ollama"
    assert resolve("gpt-4o", (("gpt-oss", "ollama"),), ALL) == "openai"


def test_a_model_whose_provider_was_not_built_goes_nowhere_not_to_another_vendor() -> None:
    assert resolve("gpt-4o-mini", (), ("gemini", "ollama")) is None
    assert resolve("gemini-2.5-flash", (), ("openai", "ollama")) is None


def test_a_model_no_prefix_claims_goes_to_ollama_only_when_it_is_built() -> None:
    assert resolve("mistral:7b", (), ("openai", "gemini")) is None
    assert resolve("mistral:7b", (), ("openai", "ollama")) == "ollama"


def test_routes_are_parsed_in_order_and_lowercased() -> None:
    assert parse_routes(" Foo = ollama , bar=gemini ,, ") == (("foo", "ollama"), ("bar", "gemini"))
    assert parse_routes("") == ()


@pytest.mark.parametrize("bad", ["nothing", "x=nobody", "=ollama", "x=stub"])
def test_a_malformed_route_stops_the_gateway_at_startup(bad: str) -> None:
    with pytest.raises(ValidationError, match="model_routes"):
        settings_with(model_routes=bad)


def test_an_ollama_address_must_be_a_url_and_may_be_absent() -> None:
    with pytest.raises(ValidationError):
        settings_with(ollama_base_url="not a url")
    assert settings_with(ollama_base_url=None).ollama_base_url is None
    assert settings_with(ollama_base_url="http://ollama:11434/v1/").ollama_base_url == (
        "http://ollama:11434/v1"
    )


# --- building ---------------------------------------------------------------------------------


def test_only_providers_with_what_they_need_are_built_in_a_fixed_order() -> None:
    assert configured_providers(settings_with()) == ["openai", "gemini", "ollama"]
    assert configured_providers(settings_with(OPENAI_API_KEY=None)) == ["gemini", "ollama"]
    assert configured_providers(settings_with(ollama_base_url=None)) == ["openai", "gemini"]
    assert configured_providers(settings_with(ANTHROPIC_API_KEY="k"))[2] == "anthropic"


def test_several_providers_need_an_http_client_even_with_a_stub_primary() -> None:
    assert uses_a_real_provider(settings_with(primary_provider="stub")) is True


def test_nothing_configured_stops_the_gateway_and_says_what_to_set(upstream: Upstream) -> None:
    settings = settings_with(OPENAI_API_KEY=None, GEMINI_API_KEY=None, ollama_base_url=None)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        build_model_router(settings, upstream.client)


def test_a_provider_without_its_key_refuses_to_build(upstream: Upstream) -> None:
    with pytest.raises(ValueError, match="gemini"):
        build_provider("gemini", settings_with(GEMINI_API_KEY=None), upstream.client)
    with pytest.raises(ValueError, match="OLLAMA"):
        build_provider("ollama", settings_with(ollama_base_url=None), upstream.client)


def test_every_provider_gets_its_own_breaker(upstream: Upstream) -> None:
    router = model_router(upstream)
    assert router.breaker_states() == {"openai": "closed", "gemini": "closed", "ollama": "closed"}
    assert router.primary.name == "openai"


async def test_install_builds_the_model_router_and_the_first_provider(
    upstream: Upstream,
) -> None:
    state = type("State", (), {})()
    client = await install_providers(state, settings_with())
    try:
        assert isinstance(state.router, ModelRouter)
        assert state.provider.name == "openai"
        assert state.router.providers == ("openai", "gemini", "ollama")
    finally:
        assert client is not None
        await client.aclose()


# --- each request reaches its own vendor --------------------------------------------------------


async def test_each_model_reaches_its_own_host_with_its_own_key(upstream: Upstream) -> None:
    router = model_router(upstream)

    answers = {
        model: await router.complete(chat(model))
        for model in ("gpt-4o-mini", "gemini-2.5-flash", "llama3.2:1b")
    }

    assert {model: done.provider for model, done in answers.items()} == {
        "gpt-4o-mini": "openai", "gemini-2.5-flash": "gemini", "llama3.2:1b": "ollama",
    }
    sent = {request.url.host: request for request in upstream.seen}
    assert set(sent) == {"openai.test", "gemini.test", "ollama.test"}
    assert sent["openai.test"].headers["authorization"] == "Bearer openai-key"
    assert sent["gemini.test"].headers["authorization"] == "Bearer gemini-key"
    assert str(sent["gemini.test"].url) == "http://gemini.test/v1beta/openai/chat/completions"
    assert str(sent["ollama.test"].url) == "http://ollama.test/v1/chat/completions"


async def test_each_provider_is_priced_from_its_own_table(upstream: Upstream) -> None:
    router = model_router(upstream)

    openai = await router.complete(chat("gpt-4o-mini"))
    gemini = await router.complete(chat("gemini-2.5-flash"))
    pro = await router.complete(chat("gemini-2.5-pro"))
    unlisted = await router.complete(chat("gemini-9-future"))
    local = await router.complete(chat("llama3.2:1b"))

    assert openai.response.cost_usd == pytest.approx(0.15 + 0.60)
    assert gemini.response.cost_usd == pytest.approx(0.30 + 2.50)
    assert pro.response.cost_usd == pytest.approx(1.25 + 10.00)
    assert unlisted.response.cost_usd == pytest.approx(0.30 + 2.50)   # priced as Gemini flash
    assert local.response.cost_usd == 0.0


async def test_the_gateways_own_attachments_field_is_never_sent_to_a_vendor(
    upstream: Upstream,
) -> None:
    router = model_router(upstream)
    request = ChatCompletionRequest(
        model="gemini-2.5-flash",
        messages=[Message(role="user", content="hi")],
        attachments=["a" * 64],
    )

    await router.complete(request)

    sent = json.loads(upstream.seen[0].content)
    assert "attachments" not in sent
    assert sent["model"] == "gemini-2.5-flash"


async def test_a_model_nothing_serves_is_refused_as_the_callers_mistake(
    upstream: Upstream,
) -> None:
    router = model_router(upstream, ollama_base_url=None)

    with pytest.raises(ProviderError) as refused:
        await router.complete(chat("llama3.2:1b"))

    assert refused.value.status_code == 404
    assert upstream.seen == []


async def test_one_vendor_failing_trips_only_its_own_breaker_and_never_borrows_another(
    upstream: Upstream,
) -> None:
    upstream.failing["gemini.test"] = 503
    router = model_router(upstream, breaker_failure_threshold=2)

    for _ in range(2):
        with pytest.raises(AllProvidersFailed):
            await router.complete(chat("gemini-2.5-flash"))

    assert router.breaker_states() == {"openai": "closed", "gemini": "open", "ollama": "closed"}
    assert upstream.calls_to("openai.test") == []
    assert (await router.complete(chat("gpt-4o-mini"))).provider == "openai"


async def test_a_vendor_rejecting_the_request_is_reported_not_retried_elsewhere(
    upstream: Upstream,
) -> None:
    upstream.failing["ollama.test"] = 404
    router = model_router(upstream)

    with pytest.raises(ProviderError) as refused:
        await router.complete(chat("not-pulled:1b"))

    assert refused.value.status_code == 404
    assert len(upstream.seen) == 1


# --- through the route --------------------------------------------------------------------------


def test_an_unserved_model_is_a_400_to_the_caller(client: TestClient, upstream: Upstream) -> None:
    client.app.state.router = model_router(upstream, ollama_base_url=None)  # type: ignore[attr-defined]

    response = client.post(
        "/v1/chat/completions",
        json={"model": "mistral:7b", "messages": [{"role": "user", "content": "never asked"}]},
        headers=AUTH,
    )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INVALID_REQUEST"


def test_the_answering_provider_is_the_one_logged_and_reported(
    client: TestClient, upstream: Upstream
) -> None:
    client.app.state.router = model_router(upstream)  # type: ignore[attr-defined]

    response = client.post(
        "/v1/chat/completions",
        json={"model": "gemini-2.5-flash", "messages": [{"role": "user", "content": "hello x"}]},
        headers=AUTH,
    )

    assert response.status_code == 200
    assert upstream.calls_to("gemini.test") and not upstream.calls_to("openai.test")
