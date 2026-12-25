# dgxarley-crawl4ai

Hermes plugin that serves `web_extract` through a Crawl4AI server (`POST <url>/md`, bearer token) and adds the tools
`web_ask` and `web_links`. Search stays with SearXNG.

## Setup

- Hermes loads the plugin from `$HERMES_HOME/plugins/dgxarley-crawl4ai/` (or the same path inside a profile) and only when
  `plugins.enabled` in `config.yaml` lists it.
- In this repo: `crawl4ai: {enabled: true}` in `hermes_users`. The init container `init-crawl4ai-plugin` copies the files
  from a ConfigMap at every pod start, and the token comes from the `crawl4ai_users` entry named `hermes-<username>`.
- Other installers take the directory from the installed `dgxarley` package:
  `importlib.resources.files("dgxarley.hermes.plugins") / "dgxarley_crawl4ai"`.
- `web.extract_backend: dgxarley-crawl4ai` in `config.yaml` selects it; `CRAWL4AI_API_TOKEN` is read from the `.env`.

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
- `web_extract` has no SSRF check of its own: Hermes checks the requested and the final URL, the Crawl4AI server checks its target.
- The title is the first top-level heading, else the URL. `url` in the result is the requested URL.

## Tools

Both are registered in the toolset `web`, so they are on wherever `web_search` and `web_extract` are, and only offered
while `web.crawl4ai_url` and the token are set. Each takes exactly one URL.

| Tool        | Arguments                 | Server call                    | Result                                                            |
|-------------|---------------------------|--------------------------------|-------------------------------------------------------------------|
| `web_ask`   | `url`, `question`, `mode` | `POST /md` with `q` and `f`    | `content` (at most 30000 characters), `mode`, `truncated`         |
| `web_links` | `url`                     | `POST /crawl` with `urls: [u]` | `title`, `description`, `final_url`, `internal`, `external` links |

- `web_ask` `mode`: `bm25` (default) selects passages by word match with the question, no LLM. `llm` lets a model on the
  server extract the relevant content with the user's LiteLLM key; the time limit is then at least 90 s. A 403 for `llm`
  (user has `llm: false`, no key, or a model outside `models`) is reported with the hint to use `bm25`; the mode is never
  switched silently. An empty result is an error with a hint, not an empty success.
- `web_links`: only `http(s)` targets, each once, in page order, at most 200 per group (`internal_total`,
  `external_total` and `truncated` tell when there were more); the link text falls back to the `title` attribute and is
  cut at 120 characters. The server response may be up to 20 MB, because `/crawl` also returns the page HTML.
- URL checks: unlike `web_extract`, plugin tools do not pass Hermes' own gate, so `webtools.py` calls
  `tools.url_safety.async_is_safe_url` and `tools.website_policy.check_website_access` before the request, and
  `web_links` checks the redirect target again before returning.

## Layout

- `core.py`: logic without Hermes imports (`httpx` and the standard library only).
- `provider.py` (`web_extract`) and `webtools.py` (`web_ask`, `web_links`): thin layers with the Hermes imports.
  `__init__.py`: `register(ctx)`.
- The code runs on the Python 3.11 of Hermes, not on the Python of this package.
