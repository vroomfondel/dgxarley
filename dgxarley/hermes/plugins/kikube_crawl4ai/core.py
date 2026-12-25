"""Logik des Plugins ``kikube-crawl4ai`` ohne Hermes-Importe.

Sie baut die Anfrage an ``POST <URL>/md`` eines Crawl4AI-Servers, bewertet die Antwort, leitet Titel ab, formuliert
Fehlertexte und ruft mehrere URLs nebenläufig ab. Abhängigkeiten: ``httpx`` und die Standardbibliothek. Die Datei läuft
im Python von Hermes (3.11).

Entscheidungen:

* **Keine eigene SSRF-Prüfung.** Hermes prüft jede angefragte URL vor dem Aufruf des Providers und jede gemeldete
  Zieladresse danach erneut (``_gate_final_urls``); den Abruf selbst führt der Crawl4AI-Server aus und prüft dort sein
  Ziel. Eine zweite Prüfung auf dem Client wäre redundant und würde zusätzliche Namensauflösungen auslösen.
* **Antwortgröße.** Die JSON-Antwort wird gestreamt und bei mehr als ``MAX_RESPONSE_BYTES`` abgebrochen. Gekürzt
  werden kann sie nicht, denn abgeschnittenes JSON lässt sich nicht lesen; deshalb ist das ein Fehler für diese URL.
  Hermes kürzt Inhalte ohnehin weit unter dieser Grenze.
* **Geheimnisse.** Basis-URL des Servers und Token stehen in keiner Meldung und keiner Log-Zeile (:func:`scrub`).
* **Kein Schreiben auf die Platte**, keine weiteren Netzaufrufe als ein bis zwei ``POST`` je URL.
"""

import asyncio
import json
import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Final

import httpx

logger = logging.getLogger(__name__)

PROVIDER_NAME: Final = "kikube-crawl4ai"
"""Providername: Wert von ``web.extract_backend`` und Name des Plugins."""

URL_KEY: Final = "crawl4ai_url"
"""Schlüssel in ``web`` der ``config.yaml``: Basis-URL des Crawl4AI-Servers."""

FILTER_KEY: Final = "crawl4ai_filter"
"""Schlüssel in ``web``: Filter ``fit`` oder ``raw``."""

TIMEOUT_KEY: Final = "crawl4ai_timeout"
"""Schlüssel in ``web``: Zeitgrenze je URL in Sekunden."""

TOKEN_ENV: Final = "CRAWL4AI_API_TOKEN"
"""Name der Variablen mit dem Bearer-Token (``.env`` des Profils, sonst Umgebung)."""

FILTER_FIT: Final = "fit"
"""Filter, der den Inhalt kürzt (Server-Standard)."""

FILTER_RAW: Final = "raw"
"""Filter ohne Kürzung."""

ALLOWED_FILTERS: Final = (FILTER_FIT, FILTER_RAW)
"""Zulässige Werte für ``web.crawl4ai_filter``."""

DEFAULT_FILTER: Final = FILTER_FIT
"""Standardfilter."""

DEFAULT_TIMEOUT: Final = 45.0
"""Standard der Zeitgrenze je URL in Sekunden (Hermes bricht den ganzen Aufruf nach ``web.extract_timeout`` ab,
Standard 120 s)."""

TOTAL_BUDGET: Final = 100.0
"""Gesamtzeit eines ``extract``-Aufrufs in Sekunden, bewusst unter den 120 s von Hermes: Was bis dahin nicht fertig
ist, wird als Zeitüberschreitung gemeldet, die übrigen Ergebnisse bleiben erhalten."""

MAX_CONCURRENCY: Final = 3
"""Höchstzahl gleichzeitiger Abrufe."""

MIN_FIT_CHARS: Final = 200
"""Ein ``fit``-Ergebnis mit weniger Zeichen (ohne Randleerraum) gilt als unbrauchbar; dann wird ``raw`` abgerufen."""

MAX_RESPONSE_BYTES: Final = 5 * 1024 * 1024
"""Größte akzeptierte Antwort des Servers in Bytes."""

ERROR_BODY_CHARS: Final = 200
"""Höchstzahl Zeichen der Server-Antwort in der Fehlermeldung bei einem HTTP-Fehlerstatus."""

SERVER_ERROR_PREFIX: Final = "Error generating"
"""Anfang des Texts, den Crawl4AI bei Filterfehlern statt Markdown liefert (``Error generating fit markdown: ...``)."""

_HEADING = re.compile(r"^ {0,3}#[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$")
"""ATX-Überschrift der ersten Ebene in einer Markdown-Zeile (Gruppe 1: Text)."""


@dataclass(frozen=True)
class Settings:
    """Wirksame Einstellungen des Plugins.

    Attributes:
        base_url: Basis-URL des Crawl4AI-Servers ohne abschließenden Schrägstrich; nie ausgeben.
        token: Bearer-Token; nie ausgeben.
        filter: ``fit`` oder ``raw``.
        timeout: Zeitgrenze je URL in Sekunden.
        warnings: Hinweise zu ungültigen Werten, die durch Standards ersetzt wurden (ohne Geheimnisse).
    """

    base_url: str = field(repr=False)
    token: str = field(repr=False)
    filter: str = DEFAULT_FILTER
    timeout: float = DEFAULT_TIMEOUT
    warnings: tuple[str, ...] = ()


class FetchError(Exception):
    """Abruf einer URL gescheitert; ``str(exc)`` ist die (bereinigte) Meldung für das Modell."""


def web_section(config: object) -> Mapping[str, object]:
    """Holt den Abschnitt ``web`` aus der geladenen Hermes-Konfiguration.

    Args:
        config: Ergebnis von ``load_config()`` (oder etwas anderes, dann ist das Ergebnis leer).

    Returns:
        Der Abschnitt ``web`` als Mapping, sonst ein leeres Mapping.
    """
    if not isinstance(config, Mapping):
        return {}
    web = config.get("web")
    if not isinstance(web, Mapping):
        return {}
    return {str(k): v for k, v in web.items()}


def build_settings(web: Mapping[str, object], token: str | None) -> Settings | None:
    """Liest die Einstellungen aus dem Abschnitt ``web`` und dem Token.

    Ungültige Werte für Filter und Zeitgrenze ersetzt sie durch die Standards und vermerkt das in ``warnings``. Eine
    fehlende oder ungültige URL (keine ``http(s)``-URL mit Host) oder ein fehlendes Token ergibt ``None``.

    Args:
        web: Abschnitt ``web`` der Konfiguration.
        token: Wert von ``CRAWL4AI_API_TOKEN`` oder ``None``.

    Returns:
        Die Einstellungen, oder ``None``, wenn URL oder Token fehlen.
    """
    raw_url = web.get(URL_KEY)
    url = raw_url.strip().rstrip("/") if isinstance(raw_url, str) else ""
    secret = (token or "").strip()
    if not url or not secret:
        return None
    try:
        parts = httpx.URL(url)
    except httpx.InvalidURL:
        return None
    if parts.scheme not in ("http", "https") or not parts.host:
        return None
    warnings: list[str] = []
    raw_filter = web.get(FILTER_KEY)
    chosen = DEFAULT_FILTER
    if raw_filter is not None:
        if isinstance(raw_filter, str) and raw_filter.strip().lower() in ALLOWED_FILTERS:
            chosen = raw_filter.strip().lower()
        else:
            warnings.append(f"web.{FILTER_KEY} muss 'fit' oder 'raw' sein, verwendet wird '{DEFAULT_FILTER}'")
    raw_timeout = web.get(TIMEOUT_KEY)
    timeout = DEFAULT_TIMEOUT
    if raw_timeout is not None:
        if isinstance(raw_timeout, int | float) and not isinstance(raw_timeout, bool) and 0 < raw_timeout < 3600:
            timeout = float(raw_timeout)
        else:
            warnings.append(
                f"web.{TIMEOUT_KEY} muss eine Zahl von Sekunden größer 0 sein, verwendet werden {DEFAULT_TIMEOUT:.0f}"
            )
    return Settings(base_url=url, token=secret, filter=chosen, timeout=timeout, warnings=tuple(warnings))


def scrub(text: str, settings: Settings) -> str:
    """Entfernt Basis-URL und Token aus einem Text.

    Args:
        text: Meldung oder Log-Text.
        settings: Einstellungen mit den zu verbergenden Werten.

    Returns:
        Der Text, in dem jedes Vorkommen durch ``***`` ersetzt ist.
    """
    for secret in (settings.token, settings.base_url):
        if secret:
            text = text.replace(secret, "***")
    return text


def derive_title(markdown: str, url: str) -> str:
    """Leitet den Titel ab: erste Überschrift der ersten Ebene außerhalb von Codeblöcken, sonst die URL.

    Zwischenüberschriften (``##`` und tiefer) zählen nicht: Der Filter ``fit`` entfernt oft die Hauptüberschrift, und
    eine Zwischenüberschrift als Titel wäre irreführend (Befund vom Test auf dem Pi, 06.11.2026).

    Args:
        markdown: Markdown der Seite.
        url: Angefragte URL als Rückfall.

    Returns:
        Text der ersten Überschrift der ersten Ebene oder ``url``.
    """
    in_fence = False
    for line in markdown.splitlines():
        stripped = line.strip()
        if stripped.startswith(("```", "~~~")):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        match = _HEADING.match(line)
        if match is not None and match.group(1).strip():
            return match.group(1).strip()
    return url


def is_server_error_text(markdown: str) -> bool:
    """Prüft, ob der Server statt Markdown eine Filterfehlermeldung geliefert hat.

    Args:
        markdown: Markdown aus der Antwort.

    Returns:
        ``True``, wenn der Text (ohne Randleerraum) mit ``Error generating`` beginnt.
    """
    return markdown.lstrip().startswith(SERVER_ERROR_PREFIX)


def fit_is_usable(markdown: str) -> bool:
    """Bewertet ein ``fit``-Ergebnis: nicht leer, keine Fehlermeldung des Servers, mindestens ``MIN_FIT_CHARS``.

    Args:
        markdown: Markdown aus der Antwort.

    Returns:
        ``True``, wenn das Ergebnis verwendet werden kann und kein Rückfall auf ``raw`` nötig ist.
    """
    stripped = markdown.strip()
    return len(stripped) >= MIN_FIT_CHARS and not is_server_error_text(stripped)


def build_payload(url: str, filter_name: str) -> dict[str, str]:
    """Baut den JSON-Körper für ``POST /md``.

    Args:
        url: Abzurufende URL.
        filter_name: ``fit`` oder ``raw``.

    Returns:
        Das Feld ``url`` und das Feld ``f`` (Filter).
    """
    return {"url": url, "f": filter_name}


def success_entry(url: str, markdown: str, filter_name: str, fallback: bool) -> dict[str, object]:
    """Baut den Ergebniseintrag für Hermes bei Erfolg.

    Args:
        url: Angefragte URL (steht unverändert im Ergebnis).
        markdown: Inhalt.
        filter_name: Tatsächlich verwendeter Filter.
        fallback: ``True``, wenn auf ``raw`` zurückgefallen wurde.

    Returns:
        Eintrag mit ``url``, ``title``, ``content``, ``raw_content`` und ``metadata``.
    """
    title = derive_title(markdown, url)
    return {
        "url": url,
        "title": title,
        "content": markdown,
        "raw_content": markdown,
        "metadata": {"sourceURL": url, "title": title, "filter": filter_name, "fallback": fallback},
    }


def error_entry(url: str, message: str) -> dict[str, object]:
    """Baut den Ergebniseintrag für Hermes bei einem Fehler.

    Args:
        url: Angefragte URL.
        message: Bereinigte Fehlermeldung.

    Returns:
        Eintrag mit ``error`` und leerem ``content``.
    """
    return {"url": url, "title": "", "content": "", "raw_content": "", "error": message}


async def post_md(client: httpx.AsyncClient, settings: Settings, url: str, filter_name: str) -> str:
    """Ruft ``POST <Basis-URL>/md`` für eine URL ab und liefert das Markdown.

    Args:
        client: HTTP-Client (Zeitgrenzen und Verbindungsgrenzen sind dort gesetzt).
        settings: Einstellungen.
        url: Abzurufende URL.
        filter_name: ``fit`` oder ``raw``.

    Returns:
        Das Markdown aus der Antwort; kann leer sein.

    Raises:
        FetchError: Bei Zeitüberschreitung, nicht erreichbarem Server, HTTP-Fehlerstatus, zu großer oder
            unlesbarer Antwort und bei ``success: false``. Die Meldung enthält weder Basis-URL noch Token.
    """
    headers = {"Authorization": f"Bearer {settings.token}"}
    chunks: list[bytes] = []
    size = 0
    try:
        async with client.stream(
            "POST", f"{settings.base_url}/md", json=build_payload(url, filter_name), headers=headers
        ) as response:
            status = response.status_code
            declared = response.headers.get("content-length", "")
            if declared.isdigit() and int(declared) > MAX_RESPONSE_BYTES:
                raise FetchError(_too_large())
            async for chunk in response.aiter_bytes():
                size += len(chunk)
                if size > MAX_RESPONSE_BYTES:
                    raise FetchError(_too_large())
                chunks.append(chunk)
    except httpx.TimeoutException as exc:
        raise FetchError(f"Zeitüberschreitung beim Abruf (Grenze {settings.timeout:.0f} s)") from exc
    except httpx.TransportError as exc:
        raise FetchError("Der Crawl4AI-Server ist nicht erreichbar") from exc
    body = b"".join(chunks)
    if status != 200:
        text = scrub(body.decode("utf-8", errors="replace").strip(), settings)[:ERROR_BODY_CHARS]
        raise FetchError(f"Crawl4AI antwortete mit HTTP {status}" + (f": {text}" if text else ""))
    try:
        data = json.loads(body)
    except ValueError as exc:
        raise FetchError("Die Antwort des Crawl4AI-Servers ist kein gültiges JSON") from exc
    if not isinstance(data, dict):
        raise FetchError("Die Antwort des Crawl4AI-Servers hat eine unerwartete Form")
    if data.get("success") is False:
        raise FetchError("Crawl4AI meldet success=false: Die Seite konnte nicht abgerufen werden")
    markdown = data.get("markdown")
    if not isinstance(markdown, str):
        raise FetchError("Die Antwort des Crawl4AI-Servers enthält kein Markdown")
    return markdown


def _too_large() -> str:
    """Formuliert die Meldung für eine zu große Antwort.

    Returns:
        Meldung mit der Grenze in Megabyte.
    """
    return f"Die Antwort des Crawl4AI-Servers ist größer als {MAX_RESPONSE_BYTES // (1024 * 1024)} MB"


async def fetch_one(client: httpx.AsyncClient, settings: Settings, url: str) -> dict[str, object]:
    """Ruft eine URL ab, mit Rückfall von ``fit`` auf ``raw``, und liefert den Ergebniseintrag.

    Bei Filter ``fit`` gilt das Ergebnis als unbrauchbar, wenn es leer ist, mit ``Error generating`` beginnt oder
    kürzer als ``MIN_FIT_CHARS`` ist; dann wird ``raw`` abgerufen. Scheitert dieser Abruf oder ist ``raw`` leer, bleibt
    ein kurzes, aber echtes ``fit``-Ergebnis erhalten; sonst ist es ein Fehler. Fehler des ersten Abrufs lösen keinen
    Rückfall aus.

    Args:
        client: HTTP-Client.
        settings: Einstellungen.
        url: Abzurufende URL.

    Returns:
        Erfolgs- oder Fehlereintrag; wirft nichts außer Abbruch der Aufgabe.
    """
    try:
        first = await post_md(client, settings, url, settings.filter)
        if settings.filter == FILTER_RAW:
            if first.strip():
                return success_entry(url, first, FILTER_RAW, False)
            return error_entry(url, "Kein Inhalt: Crawl4AI lieferte für diese Seite kein Markdown")
        if fit_is_usable(first):
            return success_entry(url, first, FILTER_FIT, False)
        logger.info("Crawl4AI fit unbrauchbar für %s, Rückfall auf raw", url)
        kept = first if first.strip() and not is_server_error_text(first) else ""
        try:
            raw = await post_md(client, settings, url, FILTER_RAW)
        except FetchError:
            if kept:
                return success_entry(url, kept, FILTER_FIT, False)
            raise
        if raw.strip():
            return success_entry(url, raw, FILTER_RAW, True)
        if kept:
            return success_entry(url, kept, FILTER_FIT, False)
        return error_entry(url, "Kein Inhalt: Crawl4AI lieferte für diese Seite kein Markdown")
    except FetchError as exc:
        message = scrub(str(exc), settings)
        logger.warning("Crawl4AI-Abruf von %s gescheitert: %s", url, message)
        return error_entry(url, message)
    except Exception as exc:  # ein unerwarteter Fehler darf die übrigen URLs nicht verlieren
        message = f"Unerwarteter Fehler beim Abruf ({type(exc).__name__})"
        logger.warning("Crawl4AI-Abruf von %s gescheitert: %s", url, message)
        return error_entry(url, message)


async def extract_all(
    urls: list[str], settings: Settings, transport: httpx.AsyncBaseTransport | None = None
) -> list[dict[str, object]]:
    """Ruft alle URLs nebenläufig ab (höchstens ``MAX_CONCURRENCY`` gleichzeitig).

    Jede URL hat die Zeitgrenze ``settings.timeout`` für alles zusammen (auch den Rückfall). Der ganze Aufruf bleibt
    unter ``TOTAL_BUDGET``: URLs, die dann noch nicht fertig sind, werden als Zeitüberschreitung gemeldet. Ein Fehler
    bei einer URL verliert die anderen Ergebnisse nicht; die Reihenfolge der Ergebnisse ist die der URLs.

    Args:
        urls: Abzurufende URLs.
        settings: Einstellungen.
        transport: Transport für Tests (``httpx.MockTransport``); ``None``: echtes Netz.

    Returns:
        Ein Eintrag je URL in der Reihenfolge von ``urls``.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + TOTAL_BUDGET
    semaphore = asyncio.Semaphore(MAX_CONCURRENCY)
    limits = httpx.Limits(max_connections=MAX_CONCURRENCY, max_keepalive_connections=MAX_CONCURRENCY)

    async def one(client: httpx.AsyncClient, url: str) -> dict[str, object]:
        """Ruft eine URL unter Semaphore, Einzelgrenze und Gesamtfrist ab.

        Args:
            client: Gemeinsamer HTTP-Client.
            url: Abzurufende URL.

        Returns:
            Erfolgs- oder Fehlereintrag.
        """
        async with semaphore:
            remaining = deadline - loop.time()
            if remaining <= 0:
                return error_entry(url, "Zeitüberschreitung: Die Gesamtzeit des Aufrufs war aufgebraucht")
            budget = min(settings.timeout, remaining)
            try:
                async with asyncio.timeout(budget):
                    return await fetch_one(client, settings, url)
            except TimeoutError:
                return error_entry(url, f"Zeitüberschreitung beim Abruf (Grenze {budget:.0f} s)")

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(settings.timeout), limits=limits, transport=transport, follow_redirects=False
    ) as client:
        return list(await asyncio.gather(*(one(client, u) for u in urls)))
