#!/bin/sh
# initContainer: installs $LSSO_PACKAGE into $LSSO_TARGET without touching the image's own packages.
# A failure does not stop the pod; start.sh then starts plain litellm.
python3 -m ensurepip --upgrade >/dev/null &&
python3 -m pip install --quiet --disable-pip-version-check --no-deps --target "$LSSO_TARGET" "$LSSO_PACKAGE" &&
python3 - <<'PYEOF' || echo "WARN: pip install $LSSO_PACKAGE failed"
import importlib.metadata as md, os, re, subprocess
from pip._vendor.packaging.requirements import Requirement

target = os.environ["LSSO_TARGET"]
norm = lambda n: re.sub(r"[-_.]+", "-", n).lower()
image = {norm(d.metadata["Name"]) for d in md.distributions()}
for _ in range(5):
    lsso = list(md.distributions(path=[target]))
    have = image | {norm(d.metadata["Name"]) for d in lsso}
    reqs = [Requirement(r) for d in lsso for r in (d.requires or [])]
    missing = sorted({str(r) for r in reqs if (r.marker is None or r.marker.evaluate({"extra": ""})) and norm(r.name) not in have})
    if not missing:
        break
    print("littlessollm: installing missing dependencies", missing)
    subprocess.run(["python3", "-m", "pip", "install", "--quiet", "--disable-pip-version-check", "--no-deps", "--target", target, *missing], check=True)
PYEOF
exit 0
