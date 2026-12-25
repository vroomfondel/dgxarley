"""Tests for the Hermes plugin ``dgxarley-crawl4ai`` (logic, thin Hermes layer, 3.11 compatibility).

HTTP runs through ``httpx.MockTransport``, Hermes through fake modules in ``sys.modules``. There is no network access.
"""

import ast
import asyncio
import importlib
import inspect
import json
import logging
import sys
import types
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import httpx
import pytest

PLUGIN_SRC = Path(__file__).resolve().parent.parent / "dgxarley/hermes/plugins/dgxarley_crawl4ai"
core: Any = importlib.import_module("dgxarley.hermes.plugins.dgxarley_crawl4ai.core")

BASE = "https://crawl4ai.internal.example"
"""Internal base URL of the server in the tests; must not appear in any message."""

TOKEN = "c4-secret-token-123"
"""Fake token; must not appear in any message."""

LONG = "# Title of the page\n\n" + "A sufficiently long paragraph. " * 20
"""Markdown that is long enough for ``fit`` (at least ``MIN_FIT_CHARS`` characters)."""

Handler = Callable[[httpx.Request], httpx.Response | Awaitable[httpx.Response]]
"""Handler for ``httpx.MockTransport``."""


def settings(**changes: object) -> Any:
    web: dict[str, object] = {core.URL_KEY: BASE + "/", **changes}
    built = core.build_settings(web, TOKEN)
    assert built is not None
    return built


def md(markdown: str, **extra: object) -> httpx.Response:
    return httpx.Response(200, json={"url": "x", "filter": "fit", "markdown": markdown, "success": True, **extra})


def run(
    urls: list[str], handler: Handler, cfg: Any | None = None
) -> tuple[list[dict[str, object]], list[httpx.Request]]:
    seen: list[httpx.Request] = []

    async def wrapped(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        result = handler(request)
        if isinstance(result, httpx.Response):
            return result
        return await result

    results = asyncio.run(core.extract_all(urls, cfg or settings(), transport=httpx.MockTransport(wrapped)))
    return results, seen


def body(request: httpx.Request) -> dict[str, object]:
    data = json.loads(request.content)
    assert isinstance(data, dict)
    return data


def no_secrets(text: str) -> None:
    assert TOKEN not in text and "crawl4ai.internal" not in text and BASE not in text


def test_success_with_fit() -> None:
    results, seen = run(["https://a.example/x"], lambda r: md(LONG))
    assert len(seen) == 1
    req = seen[0]
    assert req.method == "POST" and str(req.url) == BASE + "/md"
    assert req.headers["authorization"] == f"Bearer {TOKEN}"
    assert body(req) == {"url": "https://a.example/x", "f": "fit"}
    assert results == [
        {
            "url": "https://a.example/x",
            "title": "Title of the page",
            "content": LONG,
            "raw_content": LONG,
            "metadata": {
                "sourceURL": "https://a.example/x",
                "title": "Title of the page",
                "filter": "fit",
                "fallback": False,
            },
        }
    ]


def test_filter_raw_one_request() -> None:
    results, seen = run(["https://a.example"], lambda r: md("short"), settings(**{core.FILTER_KEY: "RAW"}))
    assert [body(r)["f"] for r in seen] == ["raw"]
    assert results[0]["content"] == "short" and "error" not in results[0]


@pytest.mark.parametrize(
    "fit_text",
    ["", "   \n\t ", "Error generating fit markdown: boom " + "x" * 300, "too short"],
    ids=["empty", "whitespace", "server-text", "shorter-than-threshold"],
)
def test_fallback_from_fit_to_raw(fit_text: str) -> None:

    def handler(request: httpx.Request) -> httpx.Response:
        return md(fit_text if body(request)["f"] == "fit" else LONG)

    results, seen = run(["https://a.example"], handler)
    assert [body(r)["f"] for r in seen] == ["fit", "raw"]
    assert results[0]["content"] == LONG
    assert results[0]["metadata"] == {
        "sourceURL": "https://a.example",
        "title": "Title of the page",
        "filter": "raw",
        "fallback": True,
    }


def test_fallback_raw_empty_is_error() -> None:
    results, seen = run(["https://a.example"], lambda r: md("  "))
    assert len(seen) == 2
    assert results[0]["content"] == "" and results[0]["raw_content"] == ""
    assert str(results[0]["error"]).startswith("No content")


def test_short_fit_is_kept_when_raw_returns_nothing() -> None:

    def empty(request: httpx.Request) -> httpx.Response:
        return md("Short text" if body(request)["f"] == "fit" else "")

    def broken(request: httpx.Request) -> httpx.Response:
        return md("Short text") if body(request)["f"] == "fit" else httpx.Response(500, text="boom")

    for handler in (empty, broken):
        results, _ = run(["https://a.example"], handler)
        assert results[0]["content"] == "Short text" and "error" not in results[0]
    # The server text itself is never kept as content.
    err_text = "Error generating fit markdown: x"
    results, _ = run(["https://a.example"], lambda r: md(err_text if body(r)["f"] == "fit" else ""))
    assert "error" in results[0]


def test_success_false() -> None:
    results, seen = run(["https://a.example"], lambda r: md(LONG, success=False))
    assert len(seen) == 1
    assert "success=false" in str(results[0]["error"]) and results[0]["content"] == ""


def test_http_401_and_500() -> None:
    results, _ = run(["https://a.example"], lambda r: httpx.Response(401, json={"detail": "Not authenticated"}))
    assert "HTTP 401" in str(results[0]["error"]) and "Not authenticated" in str(results[0]["error"])
    long_detail = "d" * 500 + f" {TOKEN} {BASE}"
    results, _ = run(["https://a.example"], lambda r: httpx.Response(500, json={"detail": long_detail}))
    error = str(results[0]["error"])
    assert error.startswith("Crawl4AI answered with HTTP 500: ")
    assert len(error.split(": ", 1)[1]) <= core.ERROR_BODY_CHARS
    no_secrets(error)
    results, _ = run(["https://a.example"], lambda r: httpx.Response(502))
    assert results[0]["error"] == "Crawl4AI answered with HTTP 502"


def test_secrets_in_server_text_are_scrubbed() -> None:
    results, _ = run(["https://a.example"], lambda r: httpx.Response(500, text=f"bad {TOKEN} bad"))
    assert "***" in str(results[0]["error"])
    no_secrets(str(results[0]["error"]))


def test_server_timeout() -> None:

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout(f"timed out talking to {BASE}", request=request)

    results, _ = run(["https://a.example"], handler, settings(**{core.TIMEOUT_KEY: 7}))
    assert results[0]["error"] == "Timeout while fetching (limit 7 s)"
    no_secrets(str(results[0]["error"]))


def test_timeout_per_url_covers_the_whole_url() -> None:

    async def handler(request: httpx.Request) -> httpx.Response:
        if body(request)["url"] == "https://slow.example":
            await asyncio.sleep(5)
        return md(LONG)

    results, _ = run(["https://slow.example", "https://ok.example"], handler, settings(**{core.TIMEOUT_KEY: 0.1}))
    assert str(results[0]["error"]).startswith("Timeout") and results[0]["content"] == ""
    assert results[1]["content"] == LONG


def test_total_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(core, "TOTAL_BUDGET", 0.3)
    monkeypatch.setattr(core, "MAX_CONCURRENCY", 1)

    async def handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.2)
        return md(LONG)

    urls = [f"https://{n}.example" for n in "abc"]
    results, _ = run(urls, handler, settings(**{core.TIMEOUT_KEY: 30}))
    assert results[0]["content"] == LONG
    assert "error" in results[2] and "Timeout" in str(results[2]["error"])
    assert [r["url"] for r in results] == urls


def test_connection_error_without_base_url() -> None:
    caplog_records: list[logging.LogRecord] = []

    class Collect(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            caplog_records.append(record)

    handler_obj = Collect()
    core.logger.addHandler(handler_obj)
    core.logger.setLevel(logging.DEBUG)
    try:

        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError(f"All connection attempts failed for {BASE} with {TOKEN}", request=request)

        results, _ = run(["https://a.example"], handler)
    finally:
        core.logger.removeHandler(handler_obj)
    assert results[0]["error"] == "The Crawl4AI server is unreachable"
    assert caplog_records
    for record in caplog_records:
        no_secrets(record.getMessage())


def test_unexpected_error_without_details() -> None:

    def handler(request: httpx.Request) -> httpx.Response:
        raise RuntimeError(BASE)

    results, _ = run(["https://a.example"], handler)
    assert results[0]["error"] == "Unexpected error while fetching (RuntimeError)"


def test_invalid_responses() -> None:
    cases = {
        "not valid JSON": httpx.Response(200, text="<html>"),
        "unexpected shape": httpx.Response(200, json=["x"]),
        "no Markdown": httpx.Response(200, json={"success": True, "markdown": {"raw_markdown": "x"}}),
    }
    for fragment, response in cases.items():
        results, _ = run(["https://a.example"], lambda r, resp=response: resp)  # type: ignore[misc]
        assert fragment in str(results[0]["error"])


def test_size_limit_declared_and_streamed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(core, "MAX_RESPONSE_BYTES", 1024 * 1024)
    big = json.dumps({"markdown": "x" * (2 * 1024 * 1024), "success": True}).encode()
    results, _ = run(["https://a.example"], lambda r: httpx.Response(200, content=big))
    assert results[0]["error"] == "The response of the Crawl4AI server is larger than 1 MB"

    async def chunks() -> AsyncIterator[bytes]:
        for i in range(0, len(big), 65536):
            yield big[i : i + 65536]

    results, _ = run(["https://a.example"], lambda r: httpx.Response(200, content=chunks()))
    assert "larger than 1 MB" in str(results[0]["error"])


def test_several_urls_mixed_in_order() -> None:
    active = 0
    peak = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.05)
        active -= 1
        url = str(body(request)["url"])
        if "error" in url:
            return httpx.Response(500, text="broken")
        return md(f"# Page {url[-1]}\n\n" + "Text. " * 60)

    urls = (
        [f"https://a.example/{c}" for c in "12"]
        + ["https://error.example/3"]
        + [f"https://a.example/{c}" for c in "45"]
    )
    results, _ = run(urls, handler)
    assert [r["url"] for r in results] == urls
    assert [("error" in r) for r in results] == [False, False, True, False, False]
    assert results[0]["title"] == "Page 1" and results[4]["title"] == "Page 5"
    assert 1 < peak <= core.MAX_CONCURRENCY


@pytest.mark.parametrize(
    ("markdown", "title"),
    [
        ("# First\n## Second", "First"),
        ("Vorspann\n\n## Nur H2 ##\n", "https://x.example"),
        ("## Sub\n# Main #\n", "Main"),
        ("```\n# no title in code\n```\n# Real", "Real"),
        ("text\n#no-space\n", "https://x.example"),
        ("", "https://x.example"),
        ("#   \n# After", "After"),
    ],
)
def test_title(markdown: str, title: str) -> None:
    assert core.derive_title(markdown, "https://x.example") == title


def test_url_in_result_is_the_requested_one() -> None:
    results, _ = run(["https://a.example/q"], lambda r: md(LONG, url="https://anders.example"))
    assert results[0]["url"] == "https://a.example/q"


def test_settings() -> None:
    assert core.build_settings({}, TOKEN) is None
    assert core.build_settings({core.URL_KEY: BASE}, None) is None
    assert core.build_settings({core.URL_KEY: BASE}, "  ") is None
    assert core.build_settings({core.URL_KEY: 5}, TOKEN) is None
    assert core.build_settings({core.URL_KEY: "crawl.example"}, TOKEN) is None
    assert core.build_settings({core.URL_KEY: "ftp://x.example"}, TOKEN) is None
    ok = core.build_settings({core.URL_KEY: f" {BASE}/ "}, f" {TOKEN}\n")
    assert ok == core.Settings(base_url=BASE, token=TOKEN, filter="fit", timeout=45.0)
    assert ok is not None and ok.warnings == ()
    custom = core.build_settings({core.URL_KEY: BASE, core.FILTER_KEY: "raw", core.TIMEOUT_KEY: 20}, TOKEN)
    assert custom is not None and custom.filter == "raw" and custom.timeout == 20.0
    for bad_filter in ("bm25", 3, ""):
        bad = core.build_settings({core.URL_KEY: BASE, core.FILTER_KEY: bad_filter}, TOKEN)
        assert bad is not None and bad.filter == "fit" and len(bad.warnings) == 1
    for bad_timeout in (0, -1, "45", True, 99999, float("nan")):
        bad = core.build_settings({core.URL_KEY: BASE, core.TIMEOUT_KEY: bad_timeout}, TOKEN)
        assert bad is not None and bad.timeout == core.DEFAULT_TIMEOUT and len(bad.warnings) == 1
    assert TOKEN not in repr(ok) and BASE not in repr(ok)


def test_web_section() -> None:
    assert core.web_section({"web": {"a": 1}}) == {"a": 1}
    assert core.web_section({"web": None}) == {}
    assert core.web_section(None) == {}
    assert core.web_section(["x"]) == {}


def test_defaults_fit_hermes() -> None:
    assert core.DEFAULT_TIMEOUT * 2 < 120 and core.TOTAL_BUDGET < 120
    assert core.MIN_FIT_CHARS == 200 and core.MAX_CONCURRENCY == 3 and core.MAX_RESPONSE_BYTES == 5 * 1024 * 1024


def test_scrub() -> None:
    assert core.scrub(f"a {BASE} b {TOKEN}", settings()) == "a *** b ***"


# --- Thin Hermes layer with fake modules -------------------------------------------------------------------------------


class FakeProviderBase:
    pass


class FakeCtx:
    def __init__(self) -> None:
        self.providers: list[object] = []
        self.tools: dict[str, dict[str, Any]] = {}

    def register_web_search_provider(self, provider: object) -> None:
        self.providers.append(provider)

    def register_tool(self, name: str, toolset: str, schema: dict[str, object], handler: object, **extra: Any) -> None:
        self.tools[name] = {"toolset": toolset, "schema": schema, "handler": handler, **extra}


class HermesFakes:
    def __init__(self) -> None:
        self.config: object = {}
        self.env: dict[str, str] = {}
        self.config_raises = False
        self.env_raises = False
        self.unsafe: set[str] = set()
        self.policy: dict[str, dict[str, str]] = {}
        self.checked: list[str] = []


@pytest.fixture
def hermes_fakes(monkeypatch: pytest.MonkeyPatch) -> Iterator[HermesFakes]:
    fakes = HermesFakes()
    agent = types.ModuleType("agent")
    wsp = types.ModuleType("agent.web_search_provider")
    wsp.WebSearchProvider = FakeProviderBase  # type: ignore[attr-defined]
    cli = types.ModuleType("hermes_cli")
    cfg = types.ModuleType("hermes_cli.config")

    def load_config() -> object:
        if fakes.config_raises:
            raise RuntimeError("broken")
        return fakes.config

    def get_env_value(key: str) -> str | None:
        if fakes.env_raises:
            raise RuntimeError("broken")
        return fakes.env.get(key)

    cfg.load_config = load_config  # type: ignore[attr-defined]
    cfg.get_env_value = get_env_value  # type: ignore[attr-defined]
    tools = types.ModuleType("tools")
    safety = types.ModuleType("tools.url_safety")
    policy = types.ModuleType("tools.website_policy")

    async def async_is_safe_url(url: str) -> bool:
        fakes.checked.append(url)
        return url not in fakes.unsafe

    def check_website_access(url: str) -> dict[str, str] | None:
        return fakes.policy.get(url)

    safety.async_is_safe_url = async_is_safe_url  # type: ignore[attr-defined]
    policy.check_website_access = check_website_access  # type: ignore[attr-defined]
    for name, mod in (
        ("agent", agent),
        ("agent.web_search_provider", wsp),
        ("hermes_cli", cli),
        ("hermes_cli.config", cfg),
        ("tools", tools),
        ("tools.url_safety", safety),
        ("tools.website_policy", policy),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    names = [f"dgxarley.hermes.plugins.dgxarley_crawl4ai.{m}" for m in ("provider", "webtools")]
    for name in names:
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.delenv(core.TOKEN_ENV, raising=False)
    yield fakes
    for name in names:
        sys.modules.pop(name, None)


def load_provider() -> types.ModuleType:
    return importlib.import_module("dgxarley.hermes.plugins.dgxarley_crawl4ai.provider")


def test_register_registers_provider(hermes_fakes: HermesFakes) -> None:
    plugin = importlib.import_module("dgxarley.hermes.plugins.dgxarley_crawl4ai")
    ctx = FakeCtx()
    plugin.register(ctx)
    assert len(ctx.providers) == 1
    provider = ctx.providers[0]
    assert isinstance(provider, FakeProviderBase)
    assert provider.name == core.PROVIDER_NAME == "dgxarley-crawl4ai"  # type: ignore[attr-defined]
    assert provider.supports_search() is False and provider.supports_extract() is True  # type: ignore[attr-defined]
    schema = provider.get_setup_schema()  # type: ignore[attr-defined]
    assert schema["env_vars"][0]["key"] == "CRAWL4AI_API_TOKEN"


def test_is_available(hermes_fakes: HermesFakes, monkeypatch: pytest.MonkeyPatch) -> None:
    provider = load_provider().DgxarleyCrawl4aiProvider()
    assert provider.is_available() is False
    hermes_fakes.config = {"web": {core.URL_KEY: BASE}}
    assert provider.is_available() is False
    hermes_fakes.env[core.TOKEN_ENV] = TOKEN
    assert provider.is_available() is True
    hermes_fakes.env.clear()
    assert provider.is_available() is False
    monkeypatch.setenv(core.TOKEN_ENV, TOKEN)
    assert provider.is_available() is True
    hermes_fakes.env_raises = True
    assert provider.is_available() is True
    hermes_fakes.config_raises = True
    assert provider.is_available() is False


def test_extract_end_to_end(hermes_fakes: HermesFakes, monkeypatch: pytest.MonkeyPatch) -> None:
    hermes_fakes.config = {"web": {core.URL_KEY: BASE, core.FILTER_KEY: "raw"}}
    hermes_fakes.env[core.TOKEN_ENV] = TOKEN
    seen: list[dict[str, object]] = []
    real_client = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(body(request))
        return md(LONG)

    def client_with_mock(*args: object, **kwargs: object) -> httpx.AsyncClient:
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_client(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(httpx, "AsyncClient", client_with_mock)
    provider = load_provider().DgxarleyCrawl4aiProvider()
    assert inspect.iscoroutinefunction(provider.extract)
    results = asyncio.run(provider.extract(["https://a.example", "https://b.example"], format="markdown"))
    assert [r["url"] for r in results] == ["https://a.example", "https://b.example"]
    assert [s["f"] for s in seen] == ["raw", "raw"]
    assert all(r["content"] == LONG for r in results)


def test_extract_without_setup(hermes_fakes: HermesFakes) -> None:
    provider = load_provider().DgxarleyCrawl4aiProvider()
    results = asyncio.run(provider.extract(["https://a.example"]))
    assert results[0]["content"] == "" and "not set up" in str(results[0]["error"])


def test_warnings_for_invalid_values_in_log(hermes_fakes: HermesFakes, caplog: pytest.LogCaptureFixture) -> None:
    hermes_fakes.config = {"web": {core.URL_KEY: BASE, core.FILTER_KEY: "bm25"}}
    hermes_fakes.env[core.TOKEN_ENV] = TOKEN
    provider = load_provider().DgxarleyCrawl4aiProvider()
    with caplog.at_level(logging.WARNING):
        # The warning comes before the network access; an empty URL list ends the run.
        asyncio.run(provider.extract([]))
    assert "web.crawl4ai_filter" in caplog.text
    no_secrets(caplog.text)


# --- web_ask and web_links ---------------------------------------------------------------------------------------------


def ask(
    handler: Handler, mode: str = "bm25", question: str = "What does it cost?", cfg: Any | None = None
) -> tuple[dict[str, object], list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def wrapped(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        result = handler(request)
        assert isinstance(result, httpx.Response)
        return result

    transport = httpx.MockTransport(wrapped)
    result = asyncio.run(core.ask("https://a.example/x", question, mode, cfg or settings(), transport=transport))
    return result, seen


def test_ask_bm25_is_default_and_sends_question() -> None:
    assert core.DEFAULT_ASK_MODE == "bm25" and core.ASK_MODES == ("bm25", "llm")
    result, seen = ask(lambda r: md("  It costs 5 euros.\n"), question="  What does it cost? ")
    assert len(seen) == 1 and str(seen[0].url) == BASE + "/md"
    assert seen[0].headers["authorization"] == f"Bearer {TOKEN}"
    assert body(seen[0]) == {"url": "https://a.example/x", "f": "bm25", "q": "What does it cost?"}
    assert result == {
        "url": "https://a.example/x",
        "question": "What does it cost?",
        "mode": "bm25",
        "content": "It costs 5 euros.",
        "truncated": False,
    }


def test_ask_llm_sends_filter_llm_without_fallback() -> None:
    result, seen = ask(lambda r: md("Answer"), mode="llm")
    assert [body(r)["f"] for r in seen] == ["llm"]
    assert result["mode"] == "llm" and result["content"] == "Answer"


def test_ask_llm_403_names_bm25() -> None:
    result, seen = ask(lambda r: httpx.Response(403, json={"detail": f"denied {TOKEN}"}), mode="llm")
    assert len(seen) == 1
    assert "bm25" in str(result["error"]) and "content" not in result
    no_secrets(json.dumps(result))
    result, _ = ask(lambda r: httpx.Response(403, text="no"), mode="bm25")
    assert "HTTP 403" in str(result["error"])


def test_ask_empty_result_is_error_with_hint() -> None:
    result, seen = ask(lambda r: md("  \n"))
    assert len(seen) == 1 and "web_extract" in str(result["error"])
    result, _ = ask(lambda r: md(""), mode="llm")
    assert str(result["error"]).startswith("No content")
    result, _ = ask(lambda r: md("Error generating fit markdown: boom"))
    assert "error" in result and "boom" not in str(result["error"])


def test_ask_inputs_without_network_access() -> None:
    for question, mode in (("   ", "bm25"), ("x" * (core.MAX_QUESTION_CHARS + 1), "bm25"), ("ok", "fit")):
        result, seen = ask(lambda r: md("x"), mode=mode, question=question)
        assert seen == [] and "error" in result


def test_ask_cuts_long_result() -> None:
    result, _ = ask(lambda r: md("a" * (core.MAX_ASK_CHARS + 10)))
    assert len(str(result["content"])) == core.MAX_ASK_CHARS and result["truncated"] is True


def test_ask_errors_without_secrets() -> None:

    def broken(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"cannot reach {BASE}")

    for handler in (
        broken,
        lambda r: httpx.Response(500, text=f"boom {BASE} {TOKEN}"),
        lambda r: md("x", success=False),
    ):
        result, _ = ask(handler)
        assert "error" in result
        no_secrets(json.dumps(result))


def test_ask_llm_has_longer_time_limit() -> None:

    def slow(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("too slow")

    result, _ = ask(slow, mode="llm", cfg=settings(**{core.TIMEOUT_KEY: 5}))
    assert f"limit {core.ASK_LLM_TIMEOUT:.0f} s" in str(result["error"])
    result, _ = ask(slow, cfg=settings(**{core.TIMEOUT_KEY: 5}))
    assert "limit 5 s" in str(result["error"])


CRAWL_RESULT: dict[str, object] = {
    "url": "https://a.example/x",
    "success": True,
    "html": "<html>...</html>",
    "redirected_url": "https://a.example/y",
    "metadata": {"title": " Home page ", "description": "Description", "keywords": None},
    "links": {
        "internal": [
            {"href": "https://a.example/docs", "text": "  Docs \n for   the product ", "title": "ignored"},
            {"href": "https://a.example/docs", "text": "duplicate"},
            {"href": "https://a.example/prices", "text": "", "title": "Prices"},
            {"href": "mailto:x@a.example", "text": "Mail"},
            {"href": "javascript:void(0)", "text": "JS"},
            {"href": 5},
            "broken",
        ],
        "external": [{"href": "https://b.example/", "text": "B" * 300}],
    },
}
"""One entry from ``results`` of ``POST /crawl`` (shortened)."""


def crawl(handler: Handler, cfg: Any | None = None) -> tuple[dict[str, object], list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def wrapped(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        result = handler(request)
        assert isinstance(result, httpx.Response)
        return result

    transport = httpx.MockTransport(wrapped)
    return asyncio.run(core.links("https://a.example/x", cfg or settings(), transport=transport)), seen


def test_links_success() -> None:
    result, seen = crawl(lambda r: httpx.Response(200, json={"success": True, "results": [CRAWL_RESULT]}))
    assert len(seen) == 1 and str(seen[0].url) == BASE + "/crawl"
    assert seen[0].headers["authorization"] == f"Bearer {TOKEN}"
    assert body(seen[0]) == {"urls": ["https://a.example/x"]}
    assert result == {
        "url": "https://a.example/x",
        "final_url": "https://a.example/y",
        "title": "Home page",
        "description": "Description",
        "internal": [
            {"href": "https://a.example/docs", "text": "Docs for the product"},
            {"href": "https://a.example/prices", "text": "Prices"},
        ],
        "external": [{"href": "https://b.example/", "text": "B" * core.MAX_LINK_TEXT_CHARS}],
        "internal_total": 2,
        "external_total": 1,
        "truncated": False,
    }


def test_links_cuts_to_max_links() -> None:
    many = [{"href": f"https://a.example/{i}", "text": str(i)} for i in range(core.MAX_LINKS + 7)]
    result = core.links_entry("https://a.example", {"links": {"internal": many}})
    internal = result["internal"]
    assert isinstance(internal, list) and len(internal) == core.MAX_LINKS
    assert result["internal_total"] == core.MAX_LINKS + 7 and result["truncated"] is True
    assert result["external"] == [] and result["final_url"] == "https://a.example" and result["title"] == ""


def test_links_errors() -> None:
    failed = {"url": "x", "success": False, "error_message": f"net::ERR_NAME_NOT_RESOLVED {BASE}"}
    result, _ = crawl(lambda r: httpx.Response(200, json={"success": True, "results": [failed]}))
    assert "ERR_NAME_NOT_RESOLVED" in str(result["error"]) and "internal" not in result
    no_secrets(json.dumps(result))
    payloads: list[dict[str, object]] = [{"results": []}, {"results": ["x"]}, {}]
    for payload in payloads:
        result, _ = crawl(lambda r: httpx.Response(200, json=payload))
        assert "no result" in str(result["error"])
    result, _ = crawl(lambda r: httpx.Response(401, text="no"))
    assert "HTTP 401" in str(result["error"])


def test_links_size_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(core, "MAX_CRAWL_RESPONSE_BYTES", 2 * 1024 * 1024)
    big = {"results": [{**CRAWL_RESULT, "html": "x" * (3 * 1024 * 1024)}]}
    result, _ = crawl(lambda r: httpx.Response(200, json=big))
    assert "larger than 2 MB" in str(result["error"])


def load_webtools() -> types.ModuleType:
    return importlib.import_module("dgxarley.hermes.plugins.dgxarley_crawl4ai.webtools")


def mock_http(
    monkeypatch: pytest.MonkeyPatch, handler: Callable[[httpx.Request], httpx.Response]
) -> list[httpx.Request]:
    seen: list[httpx.Request] = []
    real_client = httpx.AsyncClient

    def wrapped(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    def client_with_mock(*args: object, **kwargs: object) -> httpx.AsyncClient:
        kwargs["transport"] = httpx.MockTransport(wrapped)
        return real_client(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(httpx, "AsyncClient", client_with_mock)
    return seen


def call(handler: Any, args: dict[str, object]) -> dict[str, Any]:
    out = asyncio.run(handler(args, task_id="t1"))
    assert isinstance(out, str)
    data = json.loads(out)
    assert isinstance(data, dict)
    return data


def test_register_registers_tools(hermes_fakes: HermesFakes) -> None:
    plugin = importlib.import_module("dgxarley.hermes.plugins.dgxarley_crawl4ai")
    ctx = FakeCtx()
    plugin.register(ctx)
    assert sorted(ctx.tools) == ["web_ask", "web_links"]
    for name, tool in ctx.tools.items():
        assert tool["toolset"] == "web" and tool["is_async"] is True
        assert tool["schema"]["name"] == name and tool["schema"]["parameters"]["type"] == "object"
        assert inspect.iscoroutinefunction(tool["handler"])
        assert tool["check_fn"]() is False
    ask_params = ctx.tools["web_ask"]["schema"]["parameters"]
    assert ask_params["required"] == ["url", "question"]
    assert ask_params["properties"]["mode"]["enum"] == ["bm25", "llm"]
    hermes_fakes.config = {"web": {core.URL_KEY: BASE}}
    hermes_fakes.env[core.TOKEN_ENV] = TOKEN
    assert all(tool["check_fn"]() is True for tool in ctx.tools.values())


def test_tool_web_ask(hermes_fakes: HermesFakes, monkeypatch: pytest.MonkeyPatch) -> None:
    hermes_fakes.config = {"web": {core.URL_KEY: BASE}}
    hermes_fakes.env[core.TOKEN_ENV] = TOKEN
    seen = mock_http(monkeypatch, lambda r: md("Match"))
    tools = load_webtools()
    data = call(tools.handle_web_ask, {"url": " https://a.example ", "question": "price"})
    assert data["content"] == "Match" and data["mode"] == "bm25"
    data = call(tools.handle_web_ask, {"url": "https://a.example", "question": "price", "mode": "LLM"})
    assert data["mode"] == "llm"
    assert [body(r)["f"] for r in seen] == ["bm25", "llm"]
    assert hermes_fakes.checked == ["https://a.example", "https://a.example"]


def test_tools_block_before_the_fetch(hermes_fakes: HermesFakes, monkeypatch: pytest.MonkeyPatch) -> None:
    hermes_fakes.config = {"web": {core.URL_KEY: BASE}}
    hermes_fakes.env[core.TOKEN_ENV] = TOKEN
    hermes_fakes.unsafe.add("http://10.0.0.1/")
    hermes_fakes.policy["https://blocked.example"] = {"message": "Blocked by website policy: rule"}
    seen = mock_http(monkeypatch, lambda r: md("Match"))
    tools = load_webtools()
    for handler in (tools.handle_web_ask, tools.handle_web_links):
        data = call(handler, {"url": "http://10.0.0.1/", "question": "x"})
        assert data["error"] == tools.BLOCKED_PRIVATE
        data = call(handler, {"url": "https://blocked.example", "question": "x"})
        assert data["error"] == "Blocked by website policy: rule"
        assert "missing" in call(handler, {"question": "x"})["error"]
        assert "missing" in call(handler, {"url": 5, "question": "x"})["error"]
    assert "missing" in call(tools.handle_web_ask, {"url": "https://a.example"})["error"]
    assert seen == []


def test_tool_web_links_checks_redirect_target(hermes_fakes: HermesFakes, monkeypatch: pytest.MonkeyPatch) -> None:
    hermes_fakes.config = {"web": {core.URL_KEY: BASE}}
    hermes_fakes.env[core.TOKEN_ENV] = TOKEN
    mock_http(monkeypatch, lambda r: httpx.Response(200, json={"results": [CRAWL_RESULT]}))
    tools = load_webtools()
    data = call(tools.handle_web_links, {"url": "https://a.example/x"})
    assert data["final_url"] == "https://a.example/y" and len(data["internal"]) == 2
    assert hermes_fakes.checked == ["https://a.example/x", "https://a.example/y"]
    hermes_fakes.unsafe.add("https://a.example/y")
    data = call(tools.handle_web_links, {"url": "https://a.example/x"})
    assert "redirect" in data["error"] and "internal" not in data


def test_tools_without_setup(hermes_fakes: HermesFakes) -> None:
    tools = load_webtools()
    for handler in (tools.handle_web_ask, tools.handle_web_links):
        data = call(handler, {"url": "https://a.example", "question": "x"})
        assert "not set up" in data["error"]
    assert hermes_fakes.checked == []


# --- Python 3.11 and package data --------------------------------------------------------------------------------------


def plugin_files() -> list[Path]:
    return sorted(PLUGIN_SRC.rglob("*.py"))


def test_plugin_files_present() -> None:
    names = {p.name for p in PLUGIN_SRC.iterdir() if p.is_file()}
    assert {"plugin.yaml", "__init__.py", "core.py", "provider.py", "webtools.py", "README.md"} <= names


def test_role_ships_all_plugin_files() -> None:
    tasks = (PLUGIN_SRC.parents[3] / "roles/k8s_infra/tasks/apps/hermes.yml").read_text(encoding="utf-8")
    shipped = {p.name for p in PLUGIN_SRC.iterdir() if p.is_file() and p.name != "README.md"}
    line = next(ln for ln in tasks.splitlines() if "plugin.yaml" in ln and "loop:" in ln)
    assert {n.strip() for n in line.split("[", 1)[1].rstrip("]").split(",")} == shipped


@pytest.mark.parametrize("path", plugin_files(), ids=lambda p: p.name)
def test_plugin_parses_under_python_311(path: Path) -> None:
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path), feature_version=(3, 11))
    for node in ast.walk(tree):
        assert not (isinstance(node, ast.ImportFrom) and node.module == "__future__"), path
        assert not isinstance(node, ast.TypeAlias), path


def test_no_unparenthesized_multi_except() -> None:
    for path in plugin_files():
        for line in path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            assert not (stripped.startswith("except ") and "," in stripped and "(" not in stripped), (path, line)


def test_plugin_manifest_fits_package() -> None:
    import yaml

    manifest = yaml.safe_load((PLUGIN_SRC / "plugin.yaml").read_text(encoding="utf-8"))
    assert isinstance(manifest, Mapping)
    assert manifest["name"] == core.PROVIDER_NAME == core.PROVIDER_NAME
    assert manifest["provides_web_providers"] == [core.PROVIDER_NAME]
    assert manifest["kind"] == "backend"
    assert manifest["provides_tools"] == ["web_ask", "web_links"]
    # not "crawl4ai": that is the name of the Hermes catalog entry.
    assert core.PROVIDER_NAME.startswith("dgxarley-")
