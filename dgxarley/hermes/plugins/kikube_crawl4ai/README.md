# kikube-crawl4ai

Hermes plugin that serves `web_extract` through a Crawl4AI server (`POST <url>/md`, bearer token). Search stays with
SearXNG.

## Setup

- Hermes loads the plugin from `$HERMES_HOME/plugins/kikube-crawl4ai/` (or the same path inside a profile) and only when
  `plugins.enabled` in `config.yaml` lists it.
- In this repo: `crawl4ai: {enabled: true}` in `hermes_users`. The init container `init-crawl4ai-plugin` copies the files
  from a ConfigMap at every pod start, and the token comes from the `crawl4ai_users` entry named `hermes-<username>`.
- Other installers take the directory from the installed `dgxarley` package:
  `importlib.resources.files("dgxarley.hermes.plugins") / "kikube_crawl4ai"`.
- `web.extract_backend: kikube-crawl4ai` in `config.yaml` selects it; `CRAWL4AI_API_TOKEN` is read from the `.env`.

## Settings under `web` in `config.yaml`

| Key                | Default | Meaning                                                              |
|--------------------|---------|----------------------------------------------------------------------|
| `crawl4ai_url`     | (none)  | Base URL of the server, required                                     |
| `crawl4ai_filter`  | `fit`   | `fit` (shortens the content) or `raw` (unshortened)                  |
| `crawl4ai_timeout` | `45`    | Limit per URL in seconds, fallback included; invalid values: default |

## Behavior

- Several URLs run concurrently (at most 3), results keep the order of the URLs. The whole call stays below 100 s, because
  Hermes discards all results at `web.extract_timeout` (default 120 s). Unfinished URLs are reported as timeouts.
- `fit` falls back to `raw` when it is empty, starts with `Error generating` or is shorter than 200 characters. If `raw` is
  empty too, the URL is an error.
- Errors are reported per URL and are distinguishable: no content, `success: false`, HTTP status (with at most 200
  characters of the response), timeout, server unreachable, response larger than 5 MB. Base URL and token appear in no
  message and no log line.
- No SSRF check of its own: Hermes checks the requested and the final URL, the Crawl4AI server checks its target.
- The title is the first top-level heading, else the URL. `url` in the result is the requested URL.

## Layout

- `core.py`: logic without Hermes imports (`httpx` and the standard library only).
- `provider.py`: thin layer with the Hermes imports. `__init__.py`: `register(ctx)`.
- The code runs on the Python 3.11 of Hermes, not on the Python of this package.
