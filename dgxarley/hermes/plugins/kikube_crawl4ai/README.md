# kikube-crawl4ai

Hermes plugin that serves `web_extract` through a Crawl4AI server (`POST <url>/md`). Search stays with SearXNG.

- Enabled per user with `crawl4ai: {enabled: true}` in `hermes_users`. The init container `init-crawl4ai-plugin` copies
  the files to `$HERMES_HOME/plugins/kikube-crawl4ai/` (and into each profile) at every pod start.
- Settings in `config.yaml` under `web`: `crawl4ai_url`, optional `crawl4ai_filter` (`fit` or `raw`), `crawl4ai_timeout`.
- The bearer token `CRAWL4AI_API_TOKEN` comes from the `crawl4ai_users` entry named `hermes-<username>`.
- `core.py` has no Hermes import, `provider.py` holds the Hermes layer. The code runs on the Python 3.11 of Hermes and
  reaches the pod through a ConfigMap, not through pip.
- Copies of this code exist in other repositories; change all copies together.
