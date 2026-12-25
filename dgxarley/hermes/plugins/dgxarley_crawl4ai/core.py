"""Logic of the plugin ``dgxarley-crawl4ai`` without Hermes imports.

It builds the request to ``POST <URL>/md`` of a Crawl4AI server, rates the response, derives titles, words the error
texts and fetches several URLs concurrently. On top of that come the tools ``web_ask`` (``POST /md`` with a question,
filter ``bm25`` or ``llm``) and ``web_links`` (``POST /crawl``, only the links and metadata of the page). Dependencies:
``httpx`` and the standard library. The file runs on the Python of Hermes (3.11).

Decisions:

* **No SSRF check of its own.** Hermes checks every requested URL before it calls the provider and every reported
  target address again afterwards (``_gate_final_urls``); the fetch itself is done by the Crawl4AI server, which
  checks its target there. A second check on the client would be redundant and would trigger extra name lookups.
* **Response size.** The JSON response is streamed and aborted above ``MAX_RESPONSE_BYTES``. It cannot be shortened,
  because truncated JSON is unreadable; so this is an error for that URL. Hermes shortens content far below this
  limit anyway.
* **Secrets.** Base URL of the server and token appear in no message and no log line (:func:`scrub`).
* **No writes to disk**, no network calls other than one or two ``POST`` per URL.
"""

import asyncio
import dataclasses
import json
import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Final

import httpx

logger = logging.getLogger(__name__)

PROVIDER_NAME: Final = "dgxarley-crawl4ai"
"""Provider name: value of ``web.extract_backend`` and name of the plugin."""

URL_KEY: Final = "crawl4ai_url"
"""Key in ``web`` of the ``config.yaml``: base URL of the Crawl4AI server."""

FILTER_KEY: Final = "crawl4ai_filter"
"""Key in ``web``: filter ``fit`` or ``raw``."""

TIMEOUT_KEY: Final = "crawl4ai_timeout"
"""Key in ``web``: time limit per URL in seconds."""

TOKEN_ENV: Final = "CRAWL4AI_API_TOKEN"
"""Name of the variable with the bearer token (``.env`` of the profile, else the environment)."""

FILTER_FIT: Final = "fit"
"""Filter that shortens the content (server default)."""

FILTER_RAW: Final = "raw"
"""Filter without shortening."""

ALLOWED_FILTERS: Final = (FILTER_FIT, FILTER_RAW)
"""Allowed values for ``web.crawl4ai_filter``."""

DEFAULT_FILTER: Final = FILTER_FIT
"""Default filter."""

DEFAULT_TIMEOUT: Final = 45.0
"""Default time limit per URL in seconds (Hermes aborts the whole call after ``web.extract_timeout``, default
120 s)."""

TOTAL_BUDGET: Final = 100.0
"""Total time of one ``extract`` call in seconds, deliberately below the 120 s of Hermes: whatever is not finished by
then is reported as a timeout, the other results are kept."""

MAX_CONCURRENCY: Final = 3
"""Maximum number of concurrent fetches."""

MIN_FIT_CHARS: Final = 200
"""A ``fit`` result with fewer characters (without surrounding whitespace) counts as unusable; ``raw`` is fetched
then."""

MAX_RESPONSE_BYTES: Final = 5 * 1024 * 1024
"""Largest accepted server response in bytes."""

ERROR_BODY_CHARS: Final = 200
"""Maximum number of characters of the server response in the error message for an HTTP error status."""

SERVER_ERROR_PREFIX: Final = "Error generating"
"""Start of the text that Crawl4AI returns instead of Markdown on filter errors (``Error generating fit markdown:
...``)."""

ASK_BM25: Final = "bm25"
"""Mode of ``web_ask``: the server selects the passages matching the question with BM25 (no LLM)."""

ASK_LLM: Final = "llm"
"""Mode of ``web_ask``: an LLM on the server extracts what matches the question from the page (LiteLLM key of the
user; the server answers 403 when LLM is blocked for that user)."""

ASK_MODES: Final = (ASK_BM25, ASK_LLM)
"""Allowed modes of ``web_ask``."""

DEFAULT_ASK_MODE: Final = ASK_BM25
"""Default mode of ``web_ask``."""

ASK_LLM_TIMEOUT: Final = 90.0
"""Minimum time limit in seconds for ``web_ask`` in mode ``llm`` (fetch and model call together)."""

MAX_QUESTION_CHARS: Final = 2000
"""Maximum length of the question of ``web_ask``."""

MAX_ASK_CHARS: Final = 30000
"""Maximum number of characters in the result of ``web_ask``; longer results are cut (``truncated``)."""

MAX_CRAWL_RESPONSE_BYTES: Final = 20 * 1024 * 1024
"""Largest accepted response of ``POST /crawl`` in bytes (it contains HTML and Markdown of the page)."""

MAX_LINKS: Final = 200
"""Maximum number of links per group (internal, external) in the result of ``web_links``."""

MAX_LINK_TEXT_CHARS: Final = 120
"""Maximum number of characters of the link text in the result of ``web_links``."""

_HEADING = re.compile(r"^ {0,3}#[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$")
"""Top-level ATX heading in a Markdown line (group 1: text)."""


@dataclass(frozen=True)
class Settings:
    """Effective settings of the plugin.

    Attributes:
        base_url: Base URL of the Crawl4AI server without trailing slash; never print it.
        token: Bearer token; never print it.
        filter: ``fit`` or ``raw``.
        timeout: Time limit per URL in seconds.
        warnings: Notes on invalid values that were replaced by defaults (without secrets).
    """

    base_url: str = field(repr=False)
    token: str = field(repr=False)
    filter: str = DEFAULT_FILTER
    timeout: float = DEFAULT_TIMEOUT
    warnings: tuple[str, ...] = ()


class FetchError(Exception):
    """Fetching a URL failed; ``str(exc)`` is the (scrubbed) message for the model.

    Attributes:
        status: HTTP status of the server when the error was an HTTP error status, else ``None``.
    """

    def __init__(self, message: str, status: int | None = None) -> None:
        """Stores message and status.

        Args:
            message: Scrubbed message.
            status: HTTP status of the server or ``None``.
        """
        super().__init__(message)
        self.status = status


def web_section(config: object) -> Mapping[str, object]:
    """Gets the section ``web`` from the loaded Hermes configuration.

    Args:
        config: Result of ``load_config()`` (or anything else, then the result is empty).

    Returns:
        The section ``web`` as a mapping, else an empty mapping.
    """
    if not isinstance(config, Mapping):
        return {}
    web = config.get("web")
    if not isinstance(web, Mapping):
        return {}
    return {str(k): v for k, v in web.items()}


def build_settings(web: Mapping[str, object], token: str | None) -> Settings | None:
    """Reads the settings from the section ``web`` and the token.

    Invalid values for filter and time limit are replaced by the defaults and noted in ``warnings``. A missing or
    invalid URL (no ``http(s)`` URL with a host) or a missing token yields ``None``.

    Args:
        web: Section ``web`` of the configuration.
        token: Value of ``CRAWL4AI_API_TOKEN`` or ``None``.

    Returns:
        The settings, or ``None`` when URL or token are missing.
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
            warnings.append(f"web.{FILTER_KEY} must be 'fit' or 'raw', using '{DEFAULT_FILTER}'")
    raw_timeout = web.get(TIMEOUT_KEY)
    timeout = DEFAULT_TIMEOUT
    if raw_timeout is not None:
        if isinstance(raw_timeout, int | float) and not isinstance(raw_timeout, bool) and 0 < raw_timeout < 3600:
            timeout = float(raw_timeout)
        else:
            warnings.append(
                f"web.{TIMEOUT_KEY} must be a number of seconds greater than 0, using {DEFAULT_TIMEOUT:.0f}"
            )
    return Settings(base_url=url, token=secret, filter=chosen, timeout=timeout, warnings=tuple(warnings))


def scrub(text: str, settings: Settings) -> str:
    """Removes base URL and token from a text.

    Args:
        text: Message or log text.
        settings: Settings with the values to hide.

    Returns:
        The text with every occurrence replaced by ``***``.
    """
    for secret in (settings.token, settings.base_url):
        if secret:
            text = text.replace(secret, "***")
    return text


def derive_title(markdown: str, url: str) -> str:
    """Derives the title: first top-level heading outside code blocks, else the URL.

    Subheadings (``##`` and deeper) do not count: the filter ``fit`` often removes the main heading, and a subheading
    as title would be misleading (finding from the test on the Pi, 2026-11-06).

    Args:
        markdown: Markdown of the page.
        url: Requested URL as fallback.

    Returns:
        Text of the first top-level heading or ``url``.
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
    """Checks whether the server returned a filter error message instead of Markdown.

    Args:
        markdown: Markdown from the response.

    Returns:
        ``True`` when the text (without leading whitespace) starts with ``Error generating``.
    """
    return markdown.lstrip().startswith(SERVER_ERROR_PREFIX)


def fit_is_usable(markdown: str) -> bool:
    """Rates a ``fit`` result: not empty, no error message of the server, at least ``MIN_FIT_CHARS``.

    Args:
        markdown: Markdown from the response.

    Returns:
        ``True`` when the result can be used and no fallback to ``raw`` is needed.
    """
    stripped = markdown.strip()
    return len(stripped) >= MIN_FIT_CHARS and not is_server_error_text(stripped)


def build_payload(url: str, filter_name: str, query: str | None = None) -> dict[str, str]:
    """Builds the JSON body for ``POST /md``.

    Args:
        url: URL to fetch.
        filter_name: ``fit``, ``raw``, ``bm25`` or ``llm``.
        query: Question for the filters ``bm25`` and ``llm``; ``None``: no field ``q``.

    Returns:
        The field ``url``, the field ``f`` (filter) and, with a question, the field ``q``.
    """
    payload = {"url": url, "f": filter_name}
    if query is not None:
        payload["q"] = query
    return payload


def success_entry(url: str, markdown: str, filter_name: str, fallback: bool) -> dict[str, object]:
    """Builds the result entry for Hermes on success.

    Args:
        url: Requested URL (appears unchanged in the result).
        markdown: Content.
        filter_name: Filter that was actually used.
        fallback: ``True`` when it fell back to ``raw``.

    Returns:
        Entry with ``url``, ``title``, ``content``, ``raw_content`` and ``metadata``.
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
    """Builds the result entry for Hermes on an error.

    Args:
        url: Requested URL.
        message: Scrubbed error message.

    Returns:
        Entry with ``error`` and empty ``content``.
    """
    return {"url": url, "title": "", "content": "", "raw_content": "", "error": message}


async def post_json(
    client: httpx.AsyncClient, settings: Settings, path: str, payload: Mapping[str, object], max_bytes: int
) -> dict[str, object]:
    """Sends ``POST <base URL><path>`` and returns the JSON object of the response.

    Args:
        client: HTTP client (time limits and connection limits are set there).
        settings: Settings.
        path: Path of the endpoint with leading slash (``/md``, ``/crawl``).
        payload: JSON body of the request.
        max_bytes: Largest accepted response in bytes.

    Returns:
        The JSON object of the response.

    Raises:
        FetchError: On timeout, unreachable server, HTTP error status (``status`` set), too large or unreadable
            response. The message contains neither base URL nor token.
    """
    headers = {"Authorization": f"Bearer {settings.token}"}
    chunks: list[bytes] = []
    size = 0
    try:
        async with client.stream("POST", f"{settings.base_url}{path}", json=dict(payload), headers=headers) as response:
            status = response.status_code
            declared = response.headers.get("content-length", "")
            if declared.isdigit() and int(declared) > max_bytes:
                raise FetchError(_too_large(max_bytes))
            async for chunk in response.aiter_bytes():
                size += len(chunk)
                if size > max_bytes:
                    raise FetchError(_too_large(max_bytes))
                chunks.append(chunk)
    except httpx.TimeoutException as exc:
        raise FetchError(f"Timeout while fetching (limit {settings.timeout:.0f} s)") from exc
    except httpx.TransportError as exc:
        raise FetchError("The Crawl4AI server is unreachable") from exc
    body = b"".join(chunks)
    if status != 200:
        text = scrub(body.decode("utf-8", errors="replace").strip(), settings)[:ERROR_BODY_CHARS]
        raise FetchError(f"Crawl4AI answered with HTTP {status}" + (f": {text}" if text else ""), status)
    try:
        data = json.loads(body)
    except ValueError as exc:
        raise FetchError("The response of the Crawl4AI server is not valid JSON") from exc
    if not isinstance(data, dict):
        raise FetchError("The response of the Crawl4AI server has an unexpected shape")
    return {str(k): v for k, v in data.items()}


async def post_md(
    client: httpx.AsyncClient, settings: Settings, url: str, filter_name: str, query: str | None = None
) -> str:
    """Calls ``POST <base URL>/md`` for one URL and returns the Markdown.

    Args:
        client: HTTP client (time limits and connection limits are set there).
        settings: Settings.
        url: URL to fetch.
        filter_name: ``fit``, ``raw``, ``bm25`` or ``llm``.
        query: Question for the filters ``bm25`` and ``llm``.

    Returns:
        The Markdown from the response; may be empty.

    Raises:
        FetchError: As :func:`post_json`, also on ``success: false`` and missing Markdown.
    """
    data = await post_json(client, settings, "/md", build_payload(url, filter_name, query), MAX_RESPONSE_BYTES)
    if data.get("success") is False:
        raise FetchError("Crawl4AI reports success=false: the page could not be fetched")
    markdown = data.get("markdown")
    if not isinstance(markdown, str):
        raise FetchError("The response of the Crawl4AI server contains no Markdown")
    return markdown


def _too_large(max_bytes: int) -> str:
    """Words the message for a response that is too large.

    Args:
        max_bytes: Exceeded limit in bytes.

    Returns:
        Message with the limit in megabytes.
    """
    return f"The response of the Crawl4AI server is larger than {max_bytes // (1024 * 1024)} MB"


async def fetch_one(client: httpx.AsyncClient, settings: Settings, url: str) -> dict[str, object]:
    """Fetches one URL, with fallback from ``fit`` to ``raw``, and returns the result entry.

    With filter ``fit`` the result counts as unusable when it is empty, starts with ``Error generating`` or is shorter
    than ``MIN_FIT_CHARS``; ``raw`` is fetched then. If that fetch fails or ``raw`` is empty, a short but real ``fit``
    result is kept; otherwise it is an error. Errors of the first fetch trigger no fallback.

    Args:
        client: HTTP client.
        settings: Settings.
        url: URL to fetch.

    Returns:
        Success or error entry; raises nothing except task cancellation.
    """
    try:
        first = await post_md(client, settings, url, settings.filter)
        if settings.filter == FILTER_RAW:
            if first.strip():
                return success_entry(url, first, FILTER_RAW, False)
            return error_entry(url, "No content: Crawl4AI returned no Markdown for this page")
        if fit_is_usable(first):
            return success_entry(url, first, FILTER_FIT, False)
        logger.info("Crawl4AI fit unusable for %s, falling back to raw", url)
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
        return error_entry(url, "No content: Crawl4AI returned no Markdown for this page")
    except FetchError as exc:
        message = scrub(str(exc), settings)
        logger.warning("Crawl4AI fetch of %s failed: %s", url, message)
        return error_entry(url, message)
    except Exception as exc:  # an unexpected error must not lose the other URLs
        message = f"Unexpected error while fetching ({type(exc).__name__})"
        logger.warning("Crawl4AI fetch of %s failed: %s", url, message)
        return error_entry(url, message)


async def extract_all(
    urls: list[str], settings: Settings, transport: httpx.AsyncBaseTransport | None = None
) -> list[dict[str, object]]:
    """Fetches all URLs concurrently (at most ``MAX_CONCURRENCY`` at a time).

    Every URL has the time limit ``settings.timeout`` for everything together (the fallback too). The whole call stays
    below ``TOTAL_BUDGET``: URLs that are not finished by then are reported as timeouts. An error for one URL does not
    lose the other results; the order of the results is that of the URLs.

    Args:
        urls: URLs to fetch.
        settings: Settings.
        transport: Transport for tests (``httpx.MockTransport``); ``None``: real network.

    Returns:
        One entry per URL in the order of ``urls``.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + TOTAL_BUDGET
    semaphore = asyncio.Semaphore(MAX_CONCURRENCY)
    limits = httpx.Limits(max_connections=MAX_CONCURRENCY, max_keepalive_connections=MAX_CONCURRENCY)

    async def one(client: httpx.AsyncClient, url: str) -> dict[str, object]:
        """Fetches one URL under semaphore, per-URL limit and total deadline.

        Args:
            client: Shared HTTP client.
            url: URL to fetch.

        Returns:
            Success or error entry.
        """
        async with semaphore:
            remaining = deadline - loop.time()
            if remaining <= 0:
                return error_entry(url, "Timeout: the total time of the call was used up")
            budget = min(settings.timeout, remaining)
            try:
                async with asyncio.timeout(budget):
                    return await fetch_one(client, settings, url)
            except TimeoutError:
                return error_entry(url, f"Timeout while fetching (limit {budget:.0f} s)")

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(settings.timeout), limits=limits, transport=transport, follow_redirects=False
    ) as client:
        return list(await asyncio.gather(*(one(client, u) for u in urls)))


def _failure(url: str, exc: Exception, settings: Settings, what: str) -> dict[str, object]:
    """Builds the error entry of a tool from an exception and logs it.

    Args:
        url: Requested URL.
        exc: ``FetchError`` (message is taken over scrubbed) or an unexpected error (only the type).
        settings: Settings with the values to hide.
        what: Name of the tool for the log line.

    Returns:
        Entry with ``url`` and ``error``.
    """
    if isinstance(exc, FetchError):
        message = scrub(str(exc), settings)
    else:
        message = f"Unexpected error while fetching ({type(exc).__name__})"
    logger.warning("Crawl4AI %s for %s failed: %s", what, url, message)
    return {"url": url, "error": message}


async def ask(
    url: str, question: str, mode: str, settings: Settings, transport: httpx.AsyncBaseTransport | None = None
) -> dict[str, object]:
    """Gets the parts of a page that match the question through ``POST /md`` (filter ``bm25`` or ``llm``).

    ``bm25`` selects passages by word match with the question and needs no LLM. ``llm`` lets an LLM on the server
    extract what matches; the time limit is then at least ``ASK_LLM_TIMEOUT``. If the server refuses the mode ``llm``
    with 403, the message names ``bm25`` as the way out. The mode is never switched silently.

    Args:
        url: URL to fetch.
        question: Question or keywords (not empty, at most ``MAX_QUESTION_CHARS`` characters).
        mode: ``bm25`` or ``llm``.
        settings: Settings.
        transport: Transport for tests (``httpx.MockTransport``); ``None``: real network.

    Returns:
        On success ``url``, ``question``, ``mode``, ``content`` and ``truncated``; else ``url`` and ``error``.
        Raises nothing except task cancellation.
    """
    query = question.strip()
    if not query:
        return {"url": url, "error": "The question (question) is missing"}
    if len(query) > MAX_QUESTION_CHARS:
        return {"url": url, "error": f"The question is longer than {MAX_QUESTION_CHARS} characters"}
    if mode not in ASK_MODES:
        return {"url": url, "error": "mode must be 'bm25' or 'llm'"}
    budget = max(settings.timeout, ASK_LLM_TIMEOUT) if mode == ASK_LLM else settings.timeout
    scoped = dataclasses.replace(settings, timeout=budget)
    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(budget), transport=transport, follow_redirects=False
        ) as client:
            async with asyncio.timeout(budget):
                markdown = await post_md(client, scoped, url, mode, query)
    except TimeoutError:
        return _failure(url, FetchError(f"Timeout while fetching (limit {budget:.0f} s)"), settings, "web_ask")
    except FetchError as exc:
        if mode == ASK_LLM and exc.status == 403:
            exc = FetchError("The mode 'llm' is not permitted for this account; use mode='bm25'")
        return _failure(url, exc, settings, "web_ask")
    except Exception as exc:
        return _failure(url, exc, settings, "web_ask")
    content = markdown.strip()
    if is_server_error_text(content):
        return _failure(url, FetchError("Crawl4AI could not apply the filter"), settings, "web_ask")
    if not content:
        hint = (
            "no passage of the page matches the words of the question; use keywords that appear on the page, or "
            "web_extract for the whole page"
            if mode == ASK_BM25
            else "the LLM found nothing about the question on the page"
        )
        return {"url": url, "error": f"No content: {hint}"}
    truncated = len(content) > MAX_ASK_CHARS
    return {
        "url": url,
        "question": query,
        "mode": mode,
        "content": content[:MAX_ASK_CHARS],
        "truncated": truncated,
    }


def _link_list(raw: object) -> tuple[list[dict[str, str]], int]:
    """Cleans one link group from the crawl result.

    Only ``http(s)`` targets are kept, each once, in page order. The text is the link text, else the ``title``
    attribute, with collapsed whitespace and at most ``MAX_LINK_TEXT_CHARS`` characters.

    Args:
        raw: Value of ``links.internal`` or ``links.external`` (list of objects with ``href``, ``text``, ``title``);
            anything else yields an empty list.

    Returns:
        The first ``MAX_LINKS`` links as ``{"href", "text"}`` and the total number before cutting.
    """
    seen: set[str] = set()
    found: list[dict[str, str]] = []
    if not isinstance(raw, list):
        return found, 0
    for item in raw:
        if not isinstance(item, Mapping):
            continue
        href = item.get("href")
        if not isinstance(href, str):
            continue
        href = href.strip()
        if not href.lower().startswith(("http://", "https://")) or href in seen:
            continue
        seen.add(href)
        label = item.get("text") or item.get("title") or ""
        text = " ".join(label.split())[:MAX_LINK_TEXT_CHARS] if isinstance(label, str) else ""
        found.append({"href": href, "text": text})
    return found[:MAX_LINKS], len(found)


def links_entry(url: str, result: Mapping[str, object]) -> dict[str, object]:
    """Builds the result of ``web_links`` from one crawl result of the server.

    Args:
        url: Requested URL.
        result: One entry from ``results`` of the response of ``POST /crawl``.

    Returns:
        ``url``, ``final_url`` (target after redirects, else the requested URL), ``title``, ``description``,
        ``internal`` and ``external`` (each ``{"href", "text"}``), the totals and ``truncated``.
    """
    raw_links = result.get("links")
    groups = raw_links if isinstance(raw_links, Mapping) else {}
    internal, internal_total = _link_list(groups.get("internal"))
    external, external_total = _link_list(groups.get("external"))
    raw_meta = result.get("metadata")
    meta = raw_meta if isinstance(raw_meta, Mapping) else {}
    title = meta.get("title")
    description = meta.get("description")
    final = result.get("redirected_url")
    return {
        "url": url,
        "final_url": final if isinstance(final, str) and final.strip() else url,
        "title": title.strip() if isinstance(title, str) else "",
        "description": description.strip() if isinstance(description, str) else "",
        "internal": internal,
        "external": external,
        "internal_total": internal_total,
        "external_total": external_total,
        "truncated": internal_total > len(internal) or external_total > len(external),
    }


async def links(url: str, settings: Settings, transport: httpx.AsyncBaseTransport | None = None) -> dict[str, object]:
    """Returns the links and metadata of a page through ``POST /crawl`` (exactly one URL, no deep crawl).

    Args:
        url: URL to fetch.
        settings: Settings.
        transport: Transport for tests (``httpx.MockTransport``); ``None``: real network.

    Returns:
        On success the entry of :func:`links_entry`; else ``url`` and ``error``. Raises nothing except task
        cancellation.
    """
    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(settings.timeout), transport=transport, follow_redirects=False
        ) as client:
            async with asyncio.timeout(settings.timeout):
                data = await post_json(client, settings, "/crawl", {"urls": [url]}, MAX_CRAWL_RESPONSE_BYTES)
    except TimeoutError:
        message = f"Timeout while fetching (limit {settings.timeout:.0f} s)"
        return _failure(url, FetchError(message), settings, "web_links")
    except Exception as exc:
        return _failure(url, exc, settings, "web_links")
    results = data.get("results")
    first = results[0] if isinstance(results, list) and results else None
    if not isinstance(first, Mapping):
        return _failure(
            url, FetchError("The response of the Crawl4AI server contains no result"), settings, "web_links"
        )
    if first.get("success") is False:
        reason = first.get("error_message")
        detail = f": {reason.strip()[:ERROR_BODY_CHARS]}" if isinstance(reason, str) and reason.strip() else ""
        return _failure(url, FetchError(f"Crawl4AI could not fetch the page{detail}"), settings, "web_links")
    return links_entry(url, {str(k): v for k, v in first.items()})
