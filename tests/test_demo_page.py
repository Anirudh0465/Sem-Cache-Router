"""The console: five pages served by the gateway, self contained, and safe with what they show."""

from __future__ import annotations

import re

import pytest
from fastapi.testclient import TestClient

from app.api.demo import PAGE, PAGES, STATIC

ROUTES = ["/", "/savings", "/how-it-works", "/risks", "/evidence"]
SCRIPTS = sorted((STATIC / "js").glob("*.js"))


def script_text() -> str:
    return "\n".join(path.read_text() for path in SCRIPTS)


def test_the_home_page_is_the_first_page() -> None:
    assert PAGE == STATIC / "index.html"
    assert list(PAGES) == ROUTES


@pytest.mark.parametrize("route", ROUTES)
def test_every_page_is_served(client: TestClient, route: str) -> None:
    response = client.get(route)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert response.text == (STATIC / PAGES[route]).read_text()
    assert '<script type="module"' in response.text


@pytest.mark.parametrize("route", ROUTES)
def test_browsers_are_told_to_check_for_newer_files(client: TestClient, route: str) -> None:
    # A cached old page outlived a redesign once; no-cache makes the browser revalidate.
    assert client.get(route).headers["cache-control"] == "no-cache"


def test_the_stylesheet_and_scripts_are_served_with_no_cache(client: TestClient) -> None:
    for url in ("/static/css/app.css", "/static/js/common.js", "/static/js/try.js"):
        response = client.get(url)
        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-cache"


def test_the_static_mount_does_not_expose_other_files(client: TestClient) -> None:
    assert client.get("/static/../main.py").status_code == 404
    assert client.get("/static/js/missing.js").status_code == 404


def test_pages_load_their_own_script_and_the_shared_stylesheet() -> None:
    for name in PAGES.values():
        html = (STATIC / name).read_text()
        assert '<link rel="stylesheet" href="/static/css/app.css">' in html
        assert 'id="bar"' in html
        for source in re.findall(r'<script type="module" src="([^"]+)"', html):
            assert (STATIC / source.removeprefix("/static/")).exists()


def test_the_scripts_call_only_endpoints_the_gateway_has() -> None:
    called = set(re.findall(r'(?:fetch|getJSON)\(\s*["`](/[a-z0-9/._-]*)', script_text()))
    assert called == {
        "/v1/chat/completions", "/v1/attachments", "/metrics", "/health", "/admin/cache",
        "/config", "/benchmark",
    }


def test_the_scripts_never_write_a_response_as_markup() -> None:
    # Answers come from a model; written as HTML they could inject script into a page.
    text = script_text()
    for forbidden in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
        assert forbidden not in text


def test_nothing_is_loaded_from_outside() -> None:
    for name in PAGES.values():
        assert not re.search(r'(src|href)="https?://', (STATIC / name).read_text())
    css = (STATIC / "css" / "app.css").read_text()
    assert "url(http" not in css and "@import" not in css
    assert not re.search(r"""import[^;]*from\s+["']https?://""", script_text())


def test_the_pages_are_not_in_the_api_schema(client: TestClient) -> None:
    paths = client.get("/openapi.json").json()["paths"]
    assert not set(ROUTES) & set(paths)


def test_the_api_still_answers_beside_the_pages(client: TestClient) -> None:
    body = {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]}
    response = client.post("/v1/chat/completions", json=body,
                           headers={"Authorization": "Bearer demo"})
    assert response.status_code == 200
    assert "semcache_tokens" in response.json()


def test_there_are_no_example_prompts_on_the_try_page() -> None:
    html = PAGE.read_text()
    assert "example" not in html.lower()
    assert 'id="prompt"' in html and 'id="picker"' in html


def test_the_try_page_reports_billed_and_saved_tokens() -> None:
    script = (STATIC / "js" / "try.js").read_text()
    assert "Billed to the provider" in script and "Saved by the cache" in script
    assert "tokens left" not in script.lower()


def test_the_comparison_skips_the_cache_with_the_standard_header() -> None:
    assert 'headers["Cache-Control"] = "no-cache"' in (STATIC / "js" / "common.js").read_text()


def test_the_shared_header_links_all_five_pages() -> None:
    common = (STATIC / "js" / "common.js").read_text()
    for route in ROUTES:
        assert f'["{route}"' in common
