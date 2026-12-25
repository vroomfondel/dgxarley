"""Tests für das Hermes-Plugin ``kikube-crawl4ai`` (Logik, dünne Hermes-Schicht, 3.11-Verträglichkeit).

HTTP läuft über ``httpx.MockTransport``, Hermes über gefälschte Module in ``sys.modules``. Es gibt keinen Netzzugriff.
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

PLUGIN_SRC = Path(__file__).resolve().parent.parent / "dgxarley/hermes/plugins/kikube_crawl4ai"
core: Any = importlib.import_module("dgxarley.hermes.plugins.kikube_crawl4ai.core")

BASE = "https://crawl4ai.internal.example"
"""Interne Basis-URL des Servers in den Tests; darf in keiner Meldung vorkommen."""

TOKEN = "c4-secret-token-123"
"""Gefälschtes Token; darf in keiner Meldung vorkommen."""

LONG = "# Titel der Seite\n\n" + "Ein ausreichend langer Absatz. " * 20
"""Markdown, das lang genug für ``fit`` ist (mindestens ``MIN_FIT_CHARS`` Zeichen)."""

Handler = Callable[[httpx.Request], httpx.Response | Awaitable[httpx.Response]]
"""Handler für ``httpx.MockTransport``."""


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


def test_erfolg_mit_fit() -> None:
    results, seen = run(["https://a.example/x"], lambda r: md(LONG))
    assert len(seen) == 1
    req = seen[0]
    assert req.method == "POST" and str(req.url) == BASE + "/md"
    assert req.headers["authorization"] == f"Bearer {TOKEN}"
    assert body(req) == {"url": "https://a.example/x", "f": "fit"}
    assert results == [
        {
            "url": "https://a.example/x",
            "title": "Titel der Seite",
            "content": LONG,
            "raw_content": LONG,
            "metadata": {
                "sourceURL": "https://a.example/x",
                "title": "Titel der Seite",
                "filter": "fit",
                "fallback": False,
            },
        }
    ]


def test_filter_raw_eine_anfrage() -> None:
    results, seen = run(["https://a.example"], lambda r: md("kurz"), settings(**{core.FILTER_KEY: "RAW"}))
    assert [body(r)["f"] for r in seen] == ["raw"]
    assert results[0]["content"] == "kurz" and "error" not in results[0]


@pytest.mark.parametrize(
    "fit_text",
    ["", "   \n\t ", "Error generating fit markdown: boom " + "x" * 300, "zu kurz"],
    ids=["leer", "leerraum", "servertext", "kuerzer-als-schwelle"],
)
def test_rueckfall_von_fit_auf_raw(fit_text: str) -> None:

    def handler(request: httpx.Request) -> httpx.Response:
        return md(fit_text if body(request)["f"] == "fit" else LONG)

    results, seen = run(["https://a.example"], handler)
    assert [body(r)["f"] for r in seen] == ["fit", "raw"]
    assert results[0]["content"] == LONG
    assert results[0]["metadata"] == {
        "sourceURL": "https://a.example",
        "title": "Titel der Seite",
        "filter": "raw",
        "fallback": True,
    }


def test_rueckfall_raw_leer_ist_fehler() -> None:
    results, seen = run(["https://a.example"], lambda r: md("  "))
    assert len(seen) == 2
    assert results[0]["content"] == "" and results[0]["raw_content"] == ""
    assert str(results[0]["error"]).startswith("Kein Inhalt")


def test_kurzes_fit_bleibt_wenn_raw_nichts_liefert() -> None:

    def leer(request: httpx.Request) -> httpx.Response:
        return md("Kurzer Text" if body(request)["f"] == "fit" else "")

    def kaputt(request: httpx.Request) -> httpx.Response:
        return md("Kurzer Text") if body(request)["f"] == "fit" else httpx.Response(500, text="boom")

    for handler in (leer, kaputt):
        results, _ = run(["https://a.example"], handler)
        assert results[0]["content"] == "Kurzer Text" and "error" not in results[0]
    # Der Servertext selbst wird nie als Inhalt behalten.
    err_text = "Error generating fit markdown: x"
    results, _ = run(["https://a.example"], lambda r: md(err_text if body(r)["f"] == "fit" else ""))
    assert "error" in results[0]


def test_success_false() -> None:
    results, seen = run(["https://a.example"], lambda r: md(LONG, success=False))
    assert len(seen) == 1
    assert "success=false" in str(results[0]["error"]) and results[0]["content"] == ""


def test_http_401_und_500() -> None:
    results, _ = run(["https://a.example"], lambda r: httpx.Response(401, json={"detail": "Not authenticated"}))
    assert "HTTP 401" in str(results[0]["error"]) and "Not authenticated" in str(results[0]["error"])
    long_detail = "d" * 500 + f" {TOKEN} {BASE}"
    results, _ = run(["https://a.example"], lambda r: httpx.Response(500, json={"detail": long_detail}))
    error = str(results[0]["error"])
    assert error.startswith("Crawl4AI antwortete mit HTTP 500: ")
    assert len(error.split(": ", 1)[1]) <= core.ERROR_BODY_CHARS
    no_secrets(error)
    results, _ = run(["https://a.example"], lambda r: httpx.Response(502))
    assert results[0]["error"] == "Crawl4AI antwortete mit HTTP 502"


def test_secrets_aus_servertext_werden_geschwaerzt() -> None:
    results, _ = run(["https://a.example"], lambda r: httpx.Response(500, text=f"bad {TOKEN} bad"))
    assert "***" in str(results[0]["error"])
    no_secrets(str(results[0]["error"]))


def test_timeout_des_servers() -> None:

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout(f"timed out talking to {BASE}", request=request)

    results, _ = run(["https://a.example"], handler, settings(**{core.TIMEOUT_KEY: 7}))
    assert results[0]["error"] == "Zeitüberschreitung beim Abruf (Grenze 7 s)"
    no_secrets(str(results[0]["error"]))


def test_timeout_je_url_ueber_gesamtbudget_der_url() -> None:

    async def handler(request: httpx.Request) -> httpx.Response:
        if body(request)["url"] == "https://slow.example":
            await asyncio.sleep(5)
        return md(LONG)

    results, _ = run(["https://slow.example", "https://ok.example"], handler, settings(**{core.TIMEOUT_KEY: 0.1}))
    assert str(results[0]["error"]).startswith("Zeitüberschreitung") and results[0]["content"] == ""
    assert results[1]["content"] == LONG


def test_gesamtbudget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(core, "TOTAL_BUDGET", 0.3)
    monkeypatch.setattr(core, "MAX_CONCURRENCY", 1)

    async def handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.2)
        return md(LONG)

    urls = [f"https://{n}.example" for n in "abc"]
    results, _ = run(urls, handler, settings(**{core.TIMEOUT_KEY: 30}))
    assert results[0]["content"] == LONG
    assert "error" in results[2] and "Zeitüberschreitung" in str(results[2]["error"])
    assert [r["url"] for r in results] == urls


def test_verbindungsfehler_ohne_basis_url() -> None:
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
    assert results[0]["error"] == "Der Crawl4AI-Server ist nicht erreichbar"
    assert caplog_records
    for record in caplog_records:
        no_secrets(record.getMessage())


def test_unerwarteter_fehler_ohne_details() -> None:

    def handler(request: httpx.Request) -> httpx.Response:
        raise RuntimeError(BASE)

    results, _ = run(["https://a.example"], handler)
    assert results[0]["error"] == "Unerwarteter Fehler beim Abruf (RuntimeError)"


def test_ungueltige_antworten() -> None:
    cases = {
        "kein gültiges JSON": httpx.Response(200, text="<html>"),
        "unerwartete Form": httpx.Response(200, json=["x"]),
        "kein Markdown": httpx.Response(200, json={"success": True, "markdown": {"raw_markdown": "x"}}),
    }
    for fragment, response in cases.items():
        results, _ = run(["https://a.example"], lambda r, resp=response: resp)  # type: ignore[misc]
        assert fragment in str(results[0]["error"])


def test_groessenlimit_deklariert_und_gestreamt(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(core, "MAX_RESPONSE_BYTES", 1024 * 1024)
    big = json.dumps({"markdown": "x" * (2 * 1024 * 1024), "success": True}).encode()
    results, _ = run(["https://a.example"], lambda r: httpx.Response(200, content=big))
    assert results[0]["error"] == "Die Antwort des Crawl4AI-Servers ist größer als 1 MB"

    async def chunks() -> AsyncIterator[bytes]:
        for i in range(0, len(big), 65536):
            yield big[i : i + 65536]

    results, _ = run(["https://a.example"], lambda r: httpx.Response(200, content=chunks()))
    assert "größer als 1 MB" in str(results[0]["error"])


def test_mehrere_urls_gemischt_in_reihenfolge() -> None:
    active = 0
    peak = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.05)
        active -= 1
        url = str(body(request)["url"])
        if "fehler" in url:
            return httpx.Response(500, text="kaputt")
        return md(f"# Seite {url[-1]}\n\n" + "Text. " * 60)

    urls = (
        [f"https://a.example/{c}" for c in "12"]
        + ["https://fehler.example/3"]
        + [f"https://a.example/{c}" for c in "45"]
    )
    results, _ = run(urls, handler)
    assert [r["url"] for r in results] == urls
    assert [("error" in r) for r in results] == [False, False, True, False, False]
    assert results[0]["title"] == "Seite 1" and results[4]["title"] == "Seite 5"
    assert 1 < peak <= core.MAX_CONCURRENCY


@pytest.mark.parametrize(
    ("markdown", "title"),
    [
        ("# Erste\n## Zweite", "Erste"),
        ("Vorspann\n\n## Nur H2 ##\n", "https://x.example"),
        ("## Zwischen\n# Haupt #\n", "Haupt"),
        ("```\n# kein Titel im Code\n```\n# Echt", "Echt"),
        ("text\n#kein-leerzeichen\n", "https://x.example"),
        ("", "https://x.example"),
        ("#   \n# Danach", "Danach"),
    ],
)
def test_titel(markdown: str, title: str) -> None:
    assert core.derive_title(markdown, "https://x.example") == title


def test_url_im_ergebnis_ist_die_angefragte() -> None:
    results, _ = run(["https://a.example/q"], lambda r: md(LONG, url="https://anders.example"))
    assert results[0]["url"] == "https://a.example/q"


def test_einstellungen() -> None:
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


def test_standards_passen_zu_hermes() -> None:
    assert core.DEFAULT_TIMEOUT * 2 < 120 and core.TOTAL_BUDGET < 120
    assert core.MIN_FIT_CHARS == 200 and core.MAX_CONCURRENCY == 3 and core.MAX_RESPONSE_BYTES == 5 * 1024 * 1024


def test_scrub() -> None:
    assert core.scrub(f"a {BASE} b {TOKEN}", settings()) == "a *** b ***"


# --- Dünne Hermes-Schicht mit gefälschten Modulen ---------------------------------------------------------------


class FakeProviderBase:
    pass


class FakeCtx:
    def __init__(self) -> None:
        self.providers: list[object] = []

    def register_web_search_provider(self, provider: object) -> None:
        self.providers.append(provider)


class HermesFakes:
    def __init__(self) -> None:
        self.config: object = {}
        self.env: dict[str, str] = {}
        self.config_raises = False
        self.env_raises = False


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
            raise RuntimeError("kaputt")
        return fakes.config

    def get_env_value(key: str) -> str | None:
        if fakes.env_raises:
            raise RuntimeError("kaputt")
        return fakes.env.get(key)

    cfg.load_config = load_config  # type: ignore[attr-defined]
    cfg.get_env_value = get_env_value  # type: ignore[attr-defined]
    for name, mod in (
        ("agent", agent),
        ("agent.web_search_provider", wsp),
        ("hermes_cli", cli),
        ("hermes_cli.config", cfg),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    name = "dgxarley.hermes.plugins.kikube_crawl4ai.provider"
    monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.delenv(core.TOKEN_ENV, raising=False)
    yield fakes
    sys.modules.pop(name, None)


def load_provider() -> types.ModuleType:
    return importlib.import_module("dgxarley.hermes.plugins.kikube_crawl4ai.provider")


def test_register_meldet_provider_an(hermes_fakes: HermesFakes) -> None:
    plugin = importlib.import_module("dgxarley.hermes.plugins.kikube_crawl4ai")
    ctx = FakeCtx()
    plugin.register(ctx)
    assert len(ctx.providers) == 1
    provider = ctx.providers[0]
    assert isinstance(provider, FakeProviderBase)
    assert provider.name == core.PROVIDER_NAME == "kikube-crawl4ai"  # type: ignore[attr-defined]
    assert provider.supports_search() is False and provider.supports_extract() is True  # type: ignore[attr-defined]
    schema = provider.get_setup_schema()  # type: ignore[attr-defined]
    assert schema["env_vars"][0]["key"] == "CRAWL4AI_API_TOKEN"


def test_is_available(hermes_fakes: HermesFakes, monkeypatch: pytest.MonkeyPatch) -> None:
    provider = load_provider().KikubeCrawl4aiProvider()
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


def test_extract_durchlauf(hermes_fakes: HermesFakes, monkeypatch: pytest.MonkeyPatch) -> None:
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
    provider = load_provider().KikubeCrawl4aiProvider()
    assert inspect.iscoroutinefunction(provider.extract)
    results = asyncio.run(provider.extract(["https://a.example", "https://b.example"], format="markdown"))
    assert [r["url"] for r in results] == ["https://a.example", "https://b.example"]
    assert [s["f"] for s in seen] == ["raw", "raw"]
    assert all(r["content"] == LONG for r in results)


def test_extract_ohne_einrichtung(hermes_fakes: HermesFakes) -> None:
    provider = load_provider().KikubeCrawl4aiProvider()
    results = asyncio.run(provider.extract(["https://a.example"]))
    assert results[0]["content"] == "" and "nicht eingerichtet" in str(results[0]["error"])


def test_warnungen_ungueltiger_werte_im_log(hermes_fakes: HermesFakes, caplog: pytest.LogCaptureFixture) -> None:
    hermes_fakes.config = {"web": {core.URL_KEY: BASE, core.FILTER_KEY: "bm25"}}
    hermes_fakes.env[core.TOKEN_ENV] = TOKEN
    provider = load_provider().KikubeCrawl4aiProvider()
    with caplog.at_level(logging.WARNING):
        # Die Warnung kommt vor dem Netzzugriff; ein Transportfehler genügt, um den Durchlauf zu beenden.
        asyncio.run(provider.extract([]))
    assert "web.crawl4ai_filter" in caplog.text
    no_secrets(caplog.text)


# --- Python 3.11 und Paketdaten ---------------------------------------------------------------------------------


def plugin_files() -> list[Path]:
    return sorted(PLUGIN_SRC.rglob("*.py"))


def test_plugin_dateien_vorhanden() -> None:
    names = {p.name for p in PLUGIN_SRC.iterdir() if p.is_file()}
    assert {"plugin.yaml", "__init__.py", "core.py", "provider.py", "README.md"} <= names


@pytest.mark.parametrize("path", plugin_files(), ids=lambda p: p.name)
def test_plugin_parst_unter_python_311(path: Path) -> None:
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path), feature_version=(3, 11))
    for node in ast.walk(tree):
        assert not (isinstance(node, ast.ImportFrom) and node.module == "__future__"), path
        assert not isinstance(node, ast.TypeAlias), path


def test_kein_klammerloses_mehrfach_except() -> None:
    for path in plugin_files():
        for line in path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            assert not (stripped.startswith("except ") and "," in stripped and "(" not in stripped), (path, line)


def test_plugin_manifest_passt_zum_paket() -> None:
    import yaml

    manifest = yaml.safe_load((PLUGIN_SRC / "plugin.yaml").read_text(encoding="utf-8"))
    assert isinstance(manifest, Mapping)
    assert manifest["name"] == core.PROVIDER_NAME == core.PROVIDER_NAME
    assert manifest["provides_web_providers"] == [core.PROVIDER_NAME]
    assert manifest["kind"] == "backend"
    # nicht "crawl4ai": So heißt der Katalogeintrag von Hermes.
    assert core.PROVIDER_NAME.startswith("kikube-")
