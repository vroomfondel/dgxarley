"""Hermes-Plugin ``kikube-crawl4ai``: ``web_extract`` über einen Crawl4AI-Server.

Dieses Paket läuft im Python von Hermes (3.11), nicht im Python des Repos (3.14). Der Code ist deshalb 3.11-verträglich
geschrieben; ein Test parst jede Datei mit ``feature_version=(3, 11)``. Die Hermes-Importe stehen erst in
``provider.py`` und werden erst in :func:`register` geladen, damit ``core.py`` auch ohne Hermes importierbar ist.
"""

from typing import Protocol


class PluginContext(Protocol):
    """Der Teil des Plugin-Kontexts von Hermes, den :func:`register` braucht."""

    def register_web_search_provider(self, provider: object) -> None:
        """Meldet einen Web-Provider an (Hermes wählt ihn über ``web.extract_backend``).

        Args:
            provider: Instanz einer Unterklasse von ``WebSearchProvider``.
        """
        ...


def register(ctx: PluginContext) -> None:
    """Meldet den Provider bei Hermes an (Einstiegspunkt, den der Plugin-Lader aufruft).

    Args:
        ctx: Plugin-Kontext von Hermes.
    """
    from .provider import KikubeCrawl4aiProvider

    ctx.register_web_search_provider(KikubeCrawl4aiProvider())
