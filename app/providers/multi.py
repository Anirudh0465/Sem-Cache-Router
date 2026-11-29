# Choosing a provider by the model a request names.
#
# Holds:
#   resolve(), the provider name that serves a model, from the routes and the defaults
#   parse_routes(), the "prefix=provider" pairs a deployment adds
#   ModelRouter, which sends each request to the failover router of the provider
#       that serves its model
#
# Why this sits above the failover router and not inside it: failover answers "this
# provider is down, who else can do the same job", and a Gemini model is not a job
# OpenAI can do. So each provider keeps its own router and its own breaker, a Gemini
# outage trips only Gemini's breaker, and this class only picks which of them to ask.
# It offers the same three things the app reads from a router, so nothing downstream
# knows whether there is one provider or several.
#
# A model nothing serves is the caller's mistake, not an outage, so it is refused with
# the status a provider would give for an unknown model rather than tried elsewhere,
# which would send a request to a provider that cannot know the model.

from __future__ import annotations

from collections.abc import Mapping

from app.models import ChatCompletionRequest
from app.providers.base import LLMProvider, ProviderError
from app.providers.router import Completion, FailoverRouter

# The vendors' own model name prefixes, checked after any route the deployment adds.
BUILTIN_ROUTES: tuple[tuple[str, str], ...] = (
    ("gemini", "gemini"),
    ("gpt", "openai"),
    ("chatgpt", "openai"),
    ("o1", "openai"),
    ("o3", "openai"),
    ("o4", "openai"),
    ("claude", "anthropic"),
)


def parse_routes(text: str) -> tuple[tuple[str, str], ...]:
    """The "prefix=provider" pairs in a comma separated setting, in the order written."""
    pairs = []
    for entry in filter(None, (part.strip() for part in text.split(","))):
        prefix, _, provider = entry.partition("=")
        pairs.append((prefix.strip().lower(), provider.strip()))
    return tuple(pairs)


def resolve(
    model: str, extra: tuple[tuple[str, str], ...], available: tuple[str, ...]
) -> str | None:
    """The provider that serves this model, or None if none that is built does.

    The deployment's own routes come first, then the vendors' prefixes. A model that
    matches no prefix goes to Ollama when it is built, since local model names
    (llama3.2:1b, qwen2.5:0.5b) have no vendor prefix, and otherwise to nobody.
    """
    lowered = model.lower()
    for prefix, provider in (*extra, *BUILTIN_ROUTES):
        if lowered.startswith(prefix):
            return provider if provider in available else None
    return "ollama" if "ollama" in available else None


class ModelRouter:
    """One failover router per provider, and the choice between them by model name."""

    def __init__(
        self,
        routers: Mapping[str, FailoverRouter],
        routes: tuple[tuple[str, str], ...] = (),
    ) -> None:
        if not routers:
            raise ValueError("a model router needs at least one provider")
        self._routers = dict(routers)
        self._routes = routes

    @property
    def primary(self) -> LLMProvider:
        """The provider asked first when nothing says otherwise: the first one built."""
        return next(iter(self._routers.values())).primary

    @property
    def providers(self) -> tuple[str, ...]:
        """The names of the providers that were built."""
        return tuple(self._routers)

    def breaker_states(self) -> dict[str, str]:
        """The state of every provider's breaker, by provider name."""
        states: dict[str, str] = {}
        for router in self._routers.values():
            states.update(router.breaker_states())
        return states

    def provider_for(self, model: str) -> str | None:
        """The name of the provider a request for this model goes to, if there is one."""
        return resolve(model, self._routes, self.providers)

    async def complete(self, request: ChatCompletionRequest) -> Completion:
        """Answer from the provider that serves the requested model.

        Raises ProviderError with status 404 when none does, which the route reports
        to the caller as an invalid request.
        """
        name = self.provider_for(request.model)
        if name is None:
            raise ProviderError(
                f"no provider is configured for model {request.model!r}",
                provider="router",
                status_code=404,
            )
        return await self._routers[name].complete(request)
