"""Hermes layer of the tools ``web_ask`` and ``web_links`` of the plugin ``dgxarley-crawl4ai``.

Unlike ``web_extract`` these tools do not pass the SSRF check of Hermes; so this file checks every URL itself with
``tools.url_safety`` and the website policy of Hermes before the Crawl4AI server fetches it, and for ``web_links``
also the target after redirects. The logic is in ``core.py``. The file runs on the Python of Hermes (3.11).
"""

import json
from collections.abc import Callable
from typing import Protocol

from tools.url_safety import async_is_safe_url

from . import core
from .provider import current_settings

TOOLSET = "web"
"""Toolset of the tools: the same as ``web_search`` and ``web_extract``, so active without a switch of its own."""

WEB_ASK_SCHEMA: dict[str, object] = {
    "name": "web_ask",
    "description": (
        "Fetch one web page and return only the parts that are relevant to a question, instead of the whole page. "
        "Use it when you know the URL and need a specific fact from a long page; use web_extract for the full text. "
        "mode 'bm25' (default) selects passages by keyword match, so phrase the question with words that are likely "
        "to appear on the page. mode 'llm' lets a model on the server extract the answer-relevant content; it is "
        "slower and may be refused for this account, then use 'bm25'."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "Absolute http(s) URL of the page."},
            "question": {"type": "string", "description": "Question or keywords to look for on the page."},
            "mode": {
                "type": "string",
                "enum": list(core.ASK_MODES),
                "description": "Selection method, default 'bm25'.",
            },
        },
        "required": ["url", "question"],
    },
}
"""Schema of ``web_ask`` for the model."""

WEB_LINKS_SCHEMA: dict[str, object] = {
    "name": "web_links",
    "description": (
        "Fetch one web page and return its links (internal and external, each with link text) plus title and "
        "description, without the page text. Use it to find the right sub-page before calling web_extract or web_ask."
    ),
    "parameters": {
        "type": "object",
        "properties": {"url": {"type": "string", "description": "Absolute http(s) URL of the page."}},
        "required": ["url"],
    },
}
"""Schema of ``web_links`` for the model."""

BLOCKED_PRIVATE = "Blocked: URL targets a private or internal network address"
"""Message when the SSRF check of Hermes rejects a URL."""


class ToolContext(Protocol):
    """The part of the Hermes plugin context that :func:`register_tools` needs."""

    def register_tool(
        self,
        name: str,
        toolset: str,
        schema: dict[str, object],
        handler: Callable[..., object],
        check_fn: Callable[[], bool] | None = None,
        requires_env: list[str] | None = None,
        is_async: bool = False,
        description: str = "",
        emoji: str = "",
    ) -> object:
        """Registers a tool.

        Args:
            name: Name of the tool.
            toolset: Toolset it appears in.
            schema: Schema for the model (``name``, ``description``, ``parameters``).
            handler: Call ``handler(args, **kwargs)``; returns a JSON text.
            check_fn: Check without network access whether the tool is offered.
            requires_env: Names of required variables.
            is_async: ``True`` when ``handler`` returns a coroutine.
            description: Description; empty: the one from the schema.
            emoji: Character for the display.

        Returns:
            Depends on Hermes; not used.
        """
        ...


def is_available() -> bool:
    """Checks without network access whether URL and token are there.

    Returns:
        ``True`` when ``web.crawl4ai_url`` and ``CRAWL4AI_API_TOKEN`` are set.
    """
    return current_settings() is not None


def _dump(result: dict[str, object]) -> str:
    """Turns a result into the JSON text that Hermes expects from a tool.

    Args:
        result: Result or error entry.

    Returns:
        JSON text without ASCII escaping.
    """
    return json.dumps(result, ensure_ascii=False)


def _policy_block(url: str) -> str | None:
    """Asks the website policy of Hermes (``security.website_blocklist``).

    Args:
        url: URL to check.

    Returns:
        Message when the policy blocks the URL; ``None`` when it does not or when Hermes does not offer the check.
    """
    try:
        from tools.website_policy import check_website_access
    except Exception:
        return None
    blocked = check_website_access(url)
    if not blocked:
        return None
    message = blocked.get("message") if isinstance(blocked, dict) else None
    return str(message) if message else "Blocked: the website policy does not allow this URL"


async def blocked_reason(url: str) -> str | None:
    """Checks a URL before the fetch: SSRF check and website policy of Hermes.

    Args:
        url: URL to check.

    Returns:
        Message when the URL must not be fetched, else ``None``.
    """
    if not await async_is_safe_url(url):
        return BLOCKED_PRIVATE
    return _policy_block(url)


def _url_arg(args: object) -> str:
    """Reads the argument ``url``.

    Args:
        args: Arguments of the tool call.

    Returns:
        The URL without surrounding whitespace; empty when it is missing or not a string.
    """
    value = args.get("url") if isinstance(args, dict) else None
    return value.strip() if isinstance(value, str) else ""


async def handle_web_ask(args: dict[str, object], **kwargs: object) -> str:
    """Tool ``web_ask``: the parts of a page that match the question.

    Args:
        args: ``url``, ``question`` and optionally ``mode`` (``bm25`` or ``llm``, default ``bm25``).
        **kwargs: Extra values passed by Hermes; ignored.

    Returns:
        JSON text with ``content`` or with ``error``.
    """
    url = _url_arg(args)
    if not url:
        return _dump({"error": "The URL (url) is missing"})
    question = args.get("question")
    if not isinstance(question, str):
        return _dump({"url": url, "error": "The question (question) is missing"})
    raw_mode = args.get("mode")
    mode = raw_mode.strip().lower() if isinstance(raw_mode, str) and raw_mode.strip() else core.DEFAULT_ASK_MODE
    settings = current_settings()
    if settings is None:
        return _dump({"url": url, "error": f"Crawl4AI is not set up (web.crawl4ai_url and {core.TOKEN_ENV})"})
    reason = await blocked_reason(url)
    if reason is not None:
        return _dump({"url": url, "error": reason})
    return _dump(await core.ask(url, question, mode, settings))


async def handle_web_links(args: dict[str, object], **kwargs: object) -> str:
    """Tool ``web_links``: links and metadata of a page.

    Args:
        args: ``url``.
        **kwargs: Extra values passed by Hermes; ignored.

    Returns:
        JSON text with ``internal``, ``external``, ``title`` and ``description`` or with ``error``.
    """
    url = _url_arg(args)
    if not url:
        return _dump({"error": "The URL (url) is missing"})
    settings = current_settings()
    if settings is None:
        return _dump({"url": url, "error": f"Crawl4AI is not set up (web.crawl4ai_url and {core.TOKEN_ENV})"})
    reason = await blocked_reason(url)
    if reason is not None:
        return _dump({"url": url, "error": reason})
    result = await core.links(url, settings)
    final = result.get("final_url")
    if isinstance(final, str) and final != url:
        reason = await blocked_reason(final)
        if reason is not None:
            return _dump({"url": url, "error": f"{reason} (target after redirect)"})
    return _dump(result)


def register_tools(ctx: ToolContext) -> None:
    """Registers ``web_ask`` and ``web_links`` in the toolset ``web``.

    Args:
        ctx: Plugin context of Hermes.
    """
    ctx.register_tool(
        name="web_ask",
        toolset=TOOLSET,
        schema=WEB_ASK_SCHEMA,
        handler=handle_web_ask,
        check_fn=is_available,
        is_async=True,
        emoji="❓",
    )
    ctx.register_tool(
        name="web_links",
        toolset=TOOLSET,
        schema=WEB_LINKS_SCHEMA,
        handler=handle_web_links,
        check_fn=is_available,
        is_async=True,
        emoji="🔗",
    )
