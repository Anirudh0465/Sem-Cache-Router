# The showcase page.
#
# GET / returns app/static/index.html, one self contained page that shows the
# whole gateway working in a browser: ask questions and see miss, exact hit or
# semantic hit with the time taken, the live counters from /metrics, the
# dependency states from /health, failover against the mock vendor, and the
# cache flush. It is served by the gateway itself, so the page and the API share
# an origin and nothing extra has to run.
#
# The page reads only what the API already exposes and holds no secret. The
# admin key it can send is typed in by the person using it and never stored.

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter
from fastapi.responses import FileResponse
from starlette.staticfiles import StaticFiles
from starlette.types import Scope

STATIC = Path(__file__).resolve().parent.parent / "static"

# One HTML file per page, each with its own small script under /static/js. The first
# is the home page; PAGE stays as a name for it because tests and tools read it.
PAGES = {
    "/": "index.html",
    "/demo": "demo.html",
    "/savings": "savings.html",
    "/how-it-works": "how-it-works.html",
    "/risks": "risks.html",
    "/evidence": "evidence.html",
}
PAGE = STATIC / PAGES["/"]

# A browser may keep showing an old copy of a page or script after a deployment, as one
# did after the first redesign; no-cache makes it check each time, and the ETag keeps
# that cheap when nothing changed.
NO_CACHE = {"Cache-Control": "no-cache"}

router = APIRouter(tags=["demo"])


class NoCacheStatic(StaticFiles):
    """The stylesheet and scripts, served so that a new deployment is seen at once."""

    async def get_response(self, path: str, scope: Scope) -> Any:
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


def _serve(file_name: str) -> Any:
    async def page() -> FileResponse:
        return FileResponse(STATIC / file_name, media_type="text/html", headers=NO_CACHE)

    return page


for route, file_name in PAGES.items():
    router.add_api_route(route, _serve(file_name), methods=["GET"], include_in_schema=False)
