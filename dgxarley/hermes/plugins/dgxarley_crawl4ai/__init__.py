"""Hermes plugin ``dgxarley-crawl4ai``: ``web_extract``, ``web_ask`` and ``web_links`` through a Crawl4AI server.

This package runs on the Python of Hermes (3.11), not on the Python of the repo (3.14). The code is therefore written
3.11-compatible; a test parses every file with ``feature_version=(3, 11)``. The Hermes imports only appear in
``provider.py`` and ``webtools.py`` and are only loaded in :func:`register`, so ``core.py`` stays importable without
Hermes.
"""

from collections.abc import Callable
from typing import Protocol


class PluginContext(Protocol):
    """The part of the Hermes plugin context that :func:`register` needs."""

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
        """Registers a tool (see ``webtools.ToolContext``).

        Args:
            name: Name of the tool.
            toolset: Toolset it appears in.
            schema: Schema for the model.
            handler: Call ``handler(args, **kwargs)``.
            check_fn: Check whether the tool is offered.
            requires_env: Names of required variables.
            is_async: ``True`` when ``handler`` returns a coroutine.
            description: Description; empty: the one from the schema.
            emoji: Character for the display.

        Returns:
            Depends on Hermes; not used.
        """
        ...

    def register_web_search_provider(self, provider: object) -> None:
        """Registers a web provider (Hermes selects it through ``web.extract_backend``).

        Args:
            provider: Instance of a subclass of ``WebSearchProvider``.
        """
        ...


def register(ctx: PluginContext) -> None:
    """Registers provider and tools with Hermes (entry point that the plugin loader calls).

    Args:
        ctx: Plugin context of Hermes.
    """
    from .provider import DgxarleyCrawl4aiProvider
    from .webtools import register_tools

    ctx.register_web_search_provider(DgxarleyCrawl4aiProvider())
    register_tools(ctx)
