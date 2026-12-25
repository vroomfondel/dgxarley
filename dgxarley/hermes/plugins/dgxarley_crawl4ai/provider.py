"""Thin Hermes layer of the plugin ``dgxarley-crawl4ai``: the provider for ``web_extract``.

The imports from Hermes live here and in ``webtools.py`` only. The logic is in ``core.py``. The file runs on the
Python of Hermes (3.11).
"""

import os

from agent.web_search_provider import WebSearchProvider

from . import core


def _read_config() -> object:
    """Loads the Hermes configuration of the running profile.

    Returns:
        Result of ``hermes_cli.config.load_config()``; ``None`` on any error (the provider is unavailable then).
    """
    try:
        from hermes_cli.config import load_config

        return load_config()
    except Exception:
        return None


def _read_token() -> str | None:
    """Reads ``CRAWL4AI_API_TOKEN`` from the ``.env`` of the profile, else from the environment.

    Returns:
        The token or ``None`` when none is set.
    """
    value: object = None
    try:
        from hermes_cli.config import get_env_value

        value = get_env_value(core.TOKEN_ENV)
    except Exception:
        value = None
    if not isinstance(value, str) or not value.strip():
        value = os.environ.get(core.TOKEN_ENV)
    return value if isinstance(value, str) else None


def current_settings() -> core.Settings | None:
    """Builds the current settings from profile configuration and token.

    Returns:
        The settings or ``None`` when URL or token are missing.
    """
    return core.build_settings(core.web_section(_read_config()), _read_token())


class DgxarleyCrawl4aiProvider(WebSearchProvider):  # type: ignore[misc]  # base class comes from Hermes (Any here)
    """Provider that serves ``web_extract`` through ``POST /md`` of a Crawl4AI server (no search backend)."""

    @property
    def name(self) -> str:
        """Provider name, as ``web.extract_backend`` and ``plugins.enabled`` call it.

        Returns:
            ``dgxarley-crawl4ai``.
        """
        return core.PROVIDER_NAME

    @property
    def display_name(self) -> str:
        """Display name in ``hermes tools``.

        Returns:
            Display name.
        """
        return "Crawl4AI (self-hosted)"

    def is_available(self) -> bool:
        """Checks without network access whether URL and token are there.

        Returns:
            ``True`` when ``web.crawl4ai_url`` and ``CRAWL4AI_API_TOKEN`` are set.
        """
        return current_settings() is not None

    def supports_search(self) -> bool:
        """This provider does not search.

        Returns:
            ``False``.
        """
        return False

    def supports_extract(self) -> bool:
        """This provider fetches pages.

        Returns:
            ``True``.
        """
        return True

    def get_setup_schema(self) -> dict[str, object]:
        """Row for the selection in ``hermes tools``.

        Returns:
            Name, badge, short description and the variable of the token.
        """
        return {
            "name": self.display_name,
            "badge": "self-hosted",
            "tag": "Fetch through your own Crawl4AI server (web.crawl4ai_url in config.yaml)",
            "env_vars": [{"key": core.TOKEN_ENV, "prompt": "Bearer token of the Crawl4AI server", "url": ""}],
        }

    async def extract(self, urls: list[str], **kwargs: object) -> list[dict[str, object]]:
        """Fetches the URLs through Crawl4AI.

        Args:
            urls: URLs to fetch.
            **kwargs: Extra values passed by Hermes (``format`` and others); ignored.

        Returns:
            One entry per URL in the order of ``urls``; on an error with ``error`` and empty ``content``.
        """
        settings = current_settings()
        if settings is None:
            message = f"Crawl4AI is not set up (web.crawl4ai_url and {core.TOKEN_ENV} are missing)"
            return [core.error_entry(u, message) for u in urls]
        for warning in settings.warnings:
            core.logger.warning("Crawl4AI: %s", warning)
        return await core.extract_all(list(urls), settings)
