---
name: container-environment
description: "This container: install Python packages (plain `pip install`, no venv), CLI tools (micromamba), preinstalled tools, user mailboxes via himalaya. Read before creating a venv or installing anything."
version: 1.0.0
author: cluster operator
license: MIT
platforms: [linux]
metadata:
  hermes:
    tags: [Python, pip, venv, micromamba, conda, packages, install, tools, himalaya, email]
---

# Container environment

You run as an unprivileged user. `apt-get`, `apt` and `sudo` do not work (they only print a hint).
Everything below `/opt/data` survives pod restarts; the rest of the filesystem does not.

## Python packages: just `pip install`

`pip` here is a shim (backed by uv), not the stock pip:

```bash
pip install odfpy python-docx      # persistent, importable right away
pip list | pip show <pkg> | pip uninstall <pkg>
```

- Packages land in `/opt/data/.local/pip/python3.X`, which is on `sys.path` of the Python you already use
  (`python`, `python3`, `execute_code`). No venv, no activation, no special interpreter path.
- It never changes Hermes' own packages: their versions are pinned as constraints. A package that would need a
  different version of one of them fails with a resolver error instead of breaking Hermes.
- Console scripts of installed packages are linked into `/opt/data/.local/bin` (on `PATH`).
- Use `pip`, not `python -m pip` (that does not exist here).

Create a separate environment ONLY when `pip install` fails with such a resolver conflict, or when you need a
different Python version. Then use micromamba (below), not `python -m venv`:

```bash
micromamba create -y -n odt python=3.12 odfpy
micromamba run -n odt python script.py
```

Existing venvs (e.g. under `/opt/data/venvs/`) keep working; do not build new ones for ordinary packages.

## Other tools: `micromamba install`

Non-Python programs come from conda-forge, persistent under `/opt/data/.micromamba`, binaries on `PATH`:

```bash
micromamba install -y ffmpeg      # or: nodejs, r-base, gdal, sqlite, ...
micromamba search <name>
```

## Preinstalled

tesseract (deu, eng), ocrmypdf, poppler-utils (pdftotext, pdftoppm, ...), qpdf, ghostscript, imagemagick,
pandoc, jq, file, zip/unzip, 7z, himalaya.

## The user's mailboxes: himalaya

If `$HIMALAYA_CONFIG` is set, the user's own mailboxes are configured for the `himalaya` CLI (see the `himalaya`
skill). `himalaya account list` shows them; `-a <name>` picks one. They are NOT your own agent mailbox (that one is
handled by the email gateway). Read freely when the user asks about their mail; send, move or delete only on the
user's explicit request. Use himalaya instead of hand-written smtplib/imaplib code.
