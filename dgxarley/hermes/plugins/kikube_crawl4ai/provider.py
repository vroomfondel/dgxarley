"""Dünne Hermes-Schicht des Plugins ``kikube-crawl4ai``: der Provider für ``web_extract``.

Hier und nur hier stehen die Importe aus Hermes. Die Logik liegt in ``core.py``. Die Datei läuft im Python von Hermes
(3.11).
"""

import os

from agent.web_search_provider import WebSearchProvider

from . import core


def _read_config() -> object:
    """Lädt die Hermes-Konfiguration des laufenden Profils.

    Returns:
        Ergebnis von ``hermes_cli.config.load_config()``; bei jedem Fehler ``None`` (dann ist der Provider nicht
        verfügbar).
    """
    try:
        from hermes_cli.config import load_config

        return load_config()
    except Exception:
        return None


def _read_token() -> str | None:
    """Liest ``CRAWL4AI_API_TOKEN`` aus der ``.env`` des Profils, sonst aus der Umgebung.

    Returns:
        Das Token oder ``None``, wenn keines gesetzt ist.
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
    """Bildet die aktuellen Einstellungen aus Profil-Konfiguration und Token.

    Returns:
        Die Einstellungen oder ``None``, wenn URL oder Token fehlen.
    """
    return core.build_settings(core.web_section(_read_config()), _read_token())


class KikubeCrawl4aiProvider(WebSearchProvider):  # type: ignore[misc]  # Basisklasse stammt aus Hermes (hier Any)
    """Provider, der ``web_extract`` über ``POST /md`` eines Crawl4AI-Servers bedient (kein Suchbackend)."""

    @property
    def name(self) -> str:
        """Providername, so wie ``web.extract_backend`` und ``plugins.enabled`` ihn nennen.

        Returns:
            ``kikube-crawl4ai``.
        """
        return core.PROVIDER_NAME

    @property
    def display_name(self) -> str:
        """Anzeigename in ``hermes tools``.

        Returns:
            Anzeigename.
        """
        return "Crawl4AI (selbst gehostet)"

    def is_available(self) -> bool:
        """Prüft ohne Netzzugriff, ob URL und Token da sind.

        Returns:
            ``True``, wenn ``web.crawl4ai_url`` und ``CRAWL4AI_API_TOKEN`` gesetzt sind.
        """
        return current_settings() is not None

    def supports_search(self) -> bool:
        """Dieser Provider sucht nicht.

        Returns:
            ``False``.
        """
        return False

    def supports_extract(self) -> bool:
        """Dieser Provider ruft Seiten ab.

        Returns:
            ``True``.
        """
        return True

    def get_setup_schema(self) -> dict[str, object]:
        """Zeile für die Auswahl in ``hermes tools``.

        Returns:
            Name, Marke, Kurzbeschreibung und die Variable des Tokens.
        """
        return {
            "name": self.display_name,
            "badge": "selbst gehostet",
            "tag": "Abruf über den eigenen Crawl4AI-Server (web.crawl4ai_url in der config.yaml)",
            "env_vars": [{"key": core.TOKEN_ENV, "prompt": "Bearer-Token des Crawl4AI-Servers", "url": ""}],
        }

    async def extract(self, urls: list[str], **kwargs: object) -> list[dict[str, object]]:
        """Ruft die URLs über Crawl4AI ab.

        Args:
            urls: Abzurufende URLs.
            **kwargs: Von Hermes übergebene Zusatzwerte (``format`` und andere); werden ignoriert.

        Returns:
            Ein Eintrag je URL in der Reihenfolge von ``urls``; bei einem Fehler mit ``error`` und leerem ``content``.
        """
        settings = current_settings()
        if settings is None:
            message = f"Crawl4AI ist nicht eingerichtet (web.crawl4ai_url und {core.TOKEN_ENV} fehlen)"
            return [core.error_entry(u, message) for u in urls]
        for warning in settings.warnings:
            core.logger.warning("Crawl4AI: %s", warning)
        return await core.extract_all(list(urls), settings)
