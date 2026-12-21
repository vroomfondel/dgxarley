#!/usr/bin/env python3
# Turn the GB10 kernel patch stack into a Debian source package for OBS; see README.md.

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

OBS_API = "https://api.opensuse.org"
KORG = "https://cdn.kernel.org/pub/linux/kernel"
RELEASES_JSON = "https://www.kernel.org/releases.json"
KEYSERVER = "hkps://keyserver.ubuntu.com"
USER_AGENT = "kernel-obs-sync"
SRC_NAME = "linux-gb10"
MAINTAINER = "GB10 kernel build <root@localhost>"
ARCH = "arm64"
OBS_ARCHES = ["aarch64"]
REPOS: dict[str, tuple[str, list[str]]] = {
    "Debian_13": ("Debian:13", ["update", "standard"]),
    "xUbuntu_24.04": ("Ubuntu:24.04", ["update", "universe-update", "standard", "universe"]),
    "xUbuntu_26.04": ("Ubuntu:26.04", ["update", "universe-update", "standard", "universe"]),
}
DEFAULT_REPOS = ["xUbuntu_24.04", "xUbuntu_26.04"]
OBS_RELEASE = "<CI_CNT>.<B_CNT>"
CONSTRAINTS = """<constraints>
  <hardware>
    <disk>
      <size unit="G">60</size>
    </disk>
    <physicalmemory>
      <size unit="M">16000</size>
    </physicalmemory>
    <jobs>8</jobs>
  </hardware>
</constraints>
"""

HERE = Path(__file__).resolve().parent
DEFAULT_STACK = HERE.parent
DEFAULT_WORKDIR = HERE / "work.local"
TEMPLATE = HERE / "debian-template"
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


class Fail(Exception):
    pass


def say(msg: str) -> None:
    print(msg, flush=True)


def run(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None, timeout: int | None = None) -> str:
    res = subprocess.run(
        cmd, cwd=cwd, env={**os.environ, **(env or {})}, text=True, capture_output=True, timeout=timeout, check=False
    )
    if res.returncode != 0:
        tail = "\n".join((res.stdout + res.stderr).splitlines()[-25:])
        raise Fail(f"{' '.join(cmd)} failed (rc={res.returncode}):\n{tail}")
    return res.stdout


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def http_open(url: str):  # type: ignore[no-untyped-def]
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": USER_AGENT}), timeout=120)


def http_text(url: str) -> str:
    with http_open(url) as resp:
        return str(resp.read().decode())


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    say(f"  download {url}")
    with http_open(url) as resp, tmp.open("wb") as fh:
        shutil.copyfileobj(resp, fh, 1 << 20)
    tmp.replace(dest)


def stack_version(stack: Path) -> str:
    base = (stack / "patches" / "BASE").read_text().strip()
    m = re.fullmatch(r"v(\d+\.\d+(?:\.\d+)?)", base)
    if not m:
        raise Fail(f"unexpected patches/BASE: {base!r}")
    return m.group(1)


def kernel_release(stack: Path, ver: str) -> str:
    text = (stack / "config.tweaks").read_text()
    m = re.search(r'^GB10_LOCALVERSION="([^"]*)"', text, flags=re.M)
    if not m:
        raise Fail("GB10_LOCALVERSION missing in config.tweaks")
    return (ver if ver.count(".") == 2 else ver + ".0") + m.group(1)


def sums_url(ver: str) -> str:
    return f"{KORG}/v{ver.split('.')[0]}.x/sha256sums.asc"


def fetch_sums(ver: str, cache: Path) -> tuple[dict[str, str], Path]:
    asc = cache / f"sha256sums-v{ver.split('.')[0]}.asc"
    download(sums_url(ver), asc)
    sums = {}
    for line in asc.read_text().splitlines():
        m = re.fullmatch(r"([0-9a-f]{64})  (linux-\S+\.tar\.xz)", line)
        if m:
            sums[m.group(2)] = m.group(1)
    return sums, asc


def gpg_check(asc: Path) -> str:
    if not shutil.which("gpg"):
        return "gpg not installed: signature NOT verified"
    with tempfile.TemporaryDirectory() as home:
        os.chmod(home, 0o700)
        env = {"GNUPGHOME": home}
        for attempt in range(2):
            res = subprocess.run(
                ["gpg", "--verify", str(asc)], env={**os.environ, **env}, text=True, capture_output=True
            )
            if "Good signature" in res.stderr:
                who = re.search(r'Good signature from "([^"]+)"', res.stderr)
                fpr = re.search(r"Primary key fingerprint: ([0-9A-F ]+)", res.stderr)
                return f"signature good ({who.group(1) if who else '?'}, {fpr.group(1).strip() if fpr else '?'}); key fetched from keyserver, not trust-checked"
            key = re.search(r"using \w+ key ([0-9A-F]{16,40})", res.stderr)
            if attempt or not key:
                break
            subprocess.run(
                ["gpg", "--keyserver", KEYSERVER, "--recv-keys", key.group(1)],
                env={**os.environ, **env},
                capture_output=True,
                timeout=90,
            )
    return "signature NOT verified (key unavailable or bad)"


def rfc2822(epoch: int) -> str:
    import time

    t = time.gmtime(epoch)
    return f"{DAYS[t.tm_wday]}, {t.tm_mday:02d} {MONTHS[t.tm_mon - 1]} {t.tm_year} {t.tm_hour:02d}:{t.tm_min:02d}:{t.tm_sec:02d} +0000"


def staged_dir(workdir: Path) -> Path:
    return workdir / "sources" / SRC_NAME


def staged_dsc(workdir: Path) -> Path:
    dscs = sorted(staged_dir(workdir).glob("*.dsc"))
    if len(dscs) != 1:
        raise Fail(f"expected one .dsc in {staged_dir(workdir)}, run prepare first")
    return dscs[0]


def dsc_field(dsc: Path, field: str) -> str:
    m = re.search(rf"^{field}: (.+)$", dsc.read_text(), flags=re.M)
    if not m:
        raise Fail(f"{field} missing in {dsc}")
    return m.group(1).strip()


def dpkg_extract(dsc: Path, target: Path) -> None:
    shutil.rmtree(target, ignore_errors=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    run(["dpkg-source", "--no-copy", "-x", str(dsc.resolve()), str(target)])


def git(stack: Path, *args: str) -> str:
    return run(["git", "-C", str(stack / "linux"), *args]).strip()


def check_stack(stack: Path, ver: str) -> tuple[str, int, list[Path]]:
    patches = sorted((stack / "patches").glob("*.patch"))
    if not patches:
        raise Fail("no patches")
    for i, p in enumerate(patches, 1):
        if not p.name.startswith(f"{i:04d}-"):
            raise Fail(f"patch numbering gap at {p.name}")
    head = git(stack, "rev-parse", "HEAD")
    branch = git(stack, "rev-parse", "--abbrev-ref", "HEAD")
    if branch != f"gb10-stack/v{ver}":
        raise Fail(f"stack branch is {branch}, expected gb10-stack/v{ver}")
    if git(stack, "status", "--porcelain", "--untracked-files=no"):
        raise Fail("stack git tree is not clean")
    n = int(git(stack, "rev-list", "--count", f"v{ver}..HEAD"))
    if n != len(patches):
        raise Fail(f"{n} commits on v{ver} but {len(patches)} patches: run stack.sh export")
    epoch = int(git(stack, "log", "-1", "--format=%ct"))
    return head, epoch, patches


def write_debian(deb: Path, stack: Path, ver: str, rev: str, krel: str, epoch: int, patches: list[Path]) -> None:
    (deb / "patches").mkdir(parents=True)
    (deb / "source").mkdir()
    for p in patches:
        shutil.copyfile(p, deb / "patches" / p.name)
    (deb / "patches" / "series").write_text("".join(p.name + "\n" for p in patches))
    shutil.copyfile(stack / "config.gb10", deb / "config.gb10")
    shutil.copyfile(stack / "config.tweaks", deb / "config.tweaks")
    shutil.copyfile(TEMPLATE / "copyright", deb / "copyright")
    shutil.copyfile(TEMPLATE / "rules", deb / "rules")
    os.chmod(deb / "rules", 0o755)
    control = (TEMPLATE / "control.in").read_text().replace("@KREL@", krel).replace("@UPSTREAM@", ver)
    (deb / "control").write_text(control)
    (deb / "rules.vars").write_text(f"ARCH := {ARCH}\nKERNELRELEASE := {krel}\n")
    (deb / "source" / "format").write_text("3.0 (quilt)\n")
    (deb / "changelog").write_text(
        f"{SRC_NAME} ({ver}-{rev}) unstable; urgency=medium\n\n"
        f"  * Linux {ver} with the GB10 patch stack ({len(patches)} patches).\n\n"
        f" -- {MAINTAINER}  {rfc2822(epoch)}\n"
    )
    for f in [deb, *deb.rglob("*")]:
        os.utime(f, (epoch, epoch), follow_symlinks=False)


def add_obs_release(dsc: Path) -> None:
    out: list[str] = []
    for line in dsc.read_text().splitlines():
        out.append(line)
        if line.startswith("Version:"):
            out.append("OBS-DCH-RELEASE: 1")
    dsc.write_text("\n".join(out) + "\n")


def cmd_prepare(a: argparse.Namespace) -> None:
    stack: Path = a.stack.resolve()
    workdir: Path = a.workdir.resolve()
    ver = a.version or stack_version(stack)
    krel = kernel_release(stack, ver)
    cache = workdir / "cache"
    tarball = a.tarball or cache / f"linux-{ver}.tar.xz"
    sums, asc = fetch_sums(ver, cache)
    want = sums.get(f"linux-{ver}.tar.xz")
    if not want:
        raise Fail(f"linux-{ver}.tar.xz not listed on kernel.org")
    if not tarball.exists():
        download(f"{KORG}/v{ver.split('.')[0]}.x/linux-{ver}.tar.xz", tarball)
    got = sha256(tarball)
    if got != want:
        raise Fail(f"{tarball}: sha256 {got} != kernel.org {want}")
    say(f"  tarball sha256 matches kernel.org: {got}")
    say(f"  {gpg_check(asc)}")
    head, epoch, patches = check_stack(stack, ver)
    say(f"  stack head {head[:12]}, {len(patches)} patches")

    tmp = workdir / "tmp-prepare"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    orig = tmp / f"{SRC_NAME}_{ver}.orig.tar.xz"
    shutil.copyfile(tarball, orig)
    say("  unpack orig")
    run(["tar", "-xf", str(orig), "-C", str(tmp)])
    tree = tmp / f"{SRC_NAME}-{ver}"
    (tmp / f"linux-{ver}").rename(tree)
    write_debian(tree / "debian", stack, ver, a.rev, krel, epoch, patches)
    say("  dpkg-source -b")
    run(["dpkg-source", "-b", tree.name], cwd=tmp, env={"SOURCE_DATE_EPOCH": str(epoch)})

    out = staged_dir(workdir)
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    for f in tmp.iterdir():
        if f.is_file():
            shutil.move(str(f), out / f.name)
    shutil.rmtree(tmp)
    if sha256(out / orig.name) != want:
        raise Fail("staged orig differs from the pristine tarball")
    dsc = out / f"{SRC_NAME}_{ver}-{a.rev}.dsc"
    add_obs_release(dsc)
    (out / "_constraints").write_text(CONSTRAINTS)
    for f in sorted(out.iterdir()):
        say(f"  {f.name}  {f.stat().st_size}")
    if a.check:
        chk = workdir / "check" / "unpack"
        dpkg_extract(dsc, chk)
        shutil.rmtree(chk.parent)
        say("  dpkg-source -x ok")


def compare_trees(left: Path, right: Path, skip_top: set[str]) -> tuple[list[str], list[str], list[str], int]:
    def walk(root: Path) -> dict[str, Path]:
        found: dict[str, Path] = {}
        for dirpath, dirnames, filenames in os.walk(root):
            rel_dir = Path(dirpath).relative_to(root)
            if rel_dir == Path("."):
                dirnames[:] = [d for d in dirnames if d not in skip_top]
                filenames = [f for f in filenames if f not in skip_top]
            for name in filenames + [d for d in dirnames if (Path(dirpath) / d).is_symlink()]:
                found[str(rel_dir / name)] = Path(dirpath) / name
        return found

    a, b = walk(left), walk(right)
    only_a = sorted(set(a) - set(b))
    only_b = sorted(set(b) - set(a))
    differ: list[str] = []
    for rel in sorted(set(a) & set(b)):
        pa, pb = a[rel], b[rel]
        if pa.is_symlink() or pb.is_symlink():
            if not (pa.is_symlink() and pb.is_symlink() and os.readlink(pa) == os.readlink(pb)):
                differ.append(f"{rel} (symlink)")
            continue
        sa, sb = pa.stat(), pb.stat()
        if (sa.st_mode & 0o111 != 0) != (sb.st_mode & 0o111 != 0):
            differ.append(f"{rel} (exec bit {sa.st_mode & 0o111 != 0} vs {sb.st_mode & 0o111 != 0})")
        elif sa.st_size != sb.st_size or sha256(pa) != sha256(pb):
            differ.append(f"{rel} (content)")
    return only_a, only_b, differ, len(set(a) & set(b))


def cmd_verify(a: argparse.Namespace) -> None:
    stack: Path = a.stack.resolve()
    workdir: Path = a.workdir.resolve()
    dsc = staged_dsc(workdir)
    ver = dsc_field(dsc, "Version").split("-")[0]
    krel = kernel_release(stack, ver)
    vdir = workdir / "verify"
    shutil.rmtree(vdir, ignore_errors=True)
    problems: list[str] = []

    sums, _ = fetch_sums(ver, workdir / "cache")
    orig = staged_dir(workdir) / f"{SRC_NAME}_{ver}.orig.tar.xz"
    if sha256(orig) != sums[f"linux-{ver}.tar.xz"]:
        problems.append("orig tarball differs from kernel.org sha256")
    else:
        say("orig tarball == kernel.org sha256: yes")

    tree = vdir / f"{SRC_NAME}-{ver}"
    say("dpkg-source -x (applies the patches)")
    dpkg_extract(dsc, tree)
    gdir = vdir / "git-head"
    gdir.mkdir(parents=True)
    arch_tar = vdir / "head.tar"
    run(["git", "-C", str(stack / "linux"), "archive", "-o", str(arch_tar), "HEAD"])
    with tarfile.open(arch_tar) as tf:
        tf.extractall(gdir, filter="tar")
    arch_tar.unlink()
    only_t, only_g, differ, same = compare_trees(tree, gdir, {"debian", ".pc"})
    say(
        f"tree compare: {same} common files, {len(only_t)} only in package tree, {len(only_g)} only in git HEAD, {len(differ)} differ (content or exec bit)"
    )
    for label, items in (("only in package tree", only_t), ("only in git HEAD", only_g), ("differs", differ)):
        for item in items[:20]:
            say(f"  {label}: {item}")
        if items:
            problems.append(f"tree: {len(items)} {label}")
    say(f"tree identity: {'yes' if not (only_t or only_g or differ) else 'NO'}")

    say("config: debian/rules gb10-config in the scratch tree")
    run(["make", "-f", "debian/rules", "gb10-config"], cwd=tree, env={"KBUILD_VERBOSE": "0"})
    ref = a.ref_config or stack / "build" / ".config"
    new = tree / ".config"
    out = run([str(tree / "scripts" / "diffconfig"), str(ref), str(new)]).strip()
    say(f"diffconfig {ref} -> package config: {'no difference' if not out else ''}")
    if out:
        say(out)
        problems.append("config differs from reference .config")
    rel = run(["make", "-s", "ARCH=arm64", "LOCALVERSION=", "kernelrelease"], cwd=tree).strip()
    say(f"kernelrelease: {rel} (expected {krel})")
    if rel != krel:
        problems.append("kernelrelease mismatch")

    ctrl = (tree / "debian" / "control").read_text()
    pkgs = re.findall(r"^Package: (\S+)", ctrl, flags=re.M)
    say(f"binary packages: {', '.join(pkgs)}")
    if any(p == "linux-libc-dev" or p.endswith("-dbg") for p in pkgs):
        problems.append("forbidden binary package")
    bad = []
    for f in (tree / "debian").rglob("*"):
        if f.is_file() and "patches" not in f.relative_to(tree / "debian").parts and f.name != "config.gb10":
            for addr in re.findall(r"[\w.+-]+@[\w.-]+", f.read_text(errors="replace")):
                if addr != "root@localhost":
                    bad.append(f"{f.name}: {addr}")
    say(f"foreign e-mail addresses outside debian/patches: {bad or 'none'}")
    problems += bad
    if not a.keep:
        shutil.rmtree(vdir)
    if problems:
        raise Fail("verify failed:\n  " + "\n  ".join(problems))
    say("verify ok")


def patch_level(ver: str) -> int:
    return int(ver.split(".")[2]) if ver.count(".") == 2 else 0


def newest_upstream(series: str) -> tuple[str, str]:
    try:
        data = json.loads(http_text(RELEASES_JSON))
        vers = [r["version"] for r in data["releases"] if re.fullmatch(re.escape(series) + r"(\.\d+)?", r["version"])]
        if vers:
            return max(vers, key=patch_level), "releases.json"
    except (OSError, ValueError, KeyError):
        pass
    sums = re.findall(rf"linux-({re.escape(series)}(?:\.\d+)?)\.tar\.xz", http_text(sums_url(series)))
    if not sums:
        raise Fail(f"no {series}.y release found on kernel.org")
    return max(sums, key=patch_level), "sha256sums"


def cmd_status(a: argparse.Namespace) -> None:
    workdir: Path = a.workdir.resolve()
    try:
        staged = dsc_field(staged_dsc(workdir), "Version").split("-")[0]
    except Fail:
        staged = stack_version(a.stack.resolve())
        say(f"nothing staged, using stack BASE {staged}")
    series = ".".join(staged.split(".")[:2])
    newest, src = newest_upstream(series)
    state = "up to date" if newest == staged else "OUTDATED"
    say(f"staged {staged}, newest v{series}.y on kernel.org {newest} ({src}): {state}")
    if a.exit_code and newest != staged:
        sys.exit(1)


def run_osc(apiurl: str, args: list[str], capture: bool = False) -> str:
    venv_osc = Path(sys.executable).parent / "osc"
    osc = str(venv_osc) if venv_osc.exists() else "osc"
    res = subprocess.run([osc, "-A", apiurl, *args], check=True, text=True, capture_output=capture)
    return res.stdout if capture else ""


def project_meta(project: str, repos: list[str], title: str) -> str:
    root = ET.Element("project", name=project)
    ET.SubElement(root, "title").text = title
    ET.SubElement(root, "description").text = "Mainline kernel with the GB10 (DGX Spark) patch stack, arm64."
    if project.startswith("home:"):
        ET.SubElement(root, "person", userid=project.split(":")[1], role="maintainer")
    for name in repos:
        base, paths = REPOS[name]
        repo = ET.SubElement(root, "repository", name=name)
        for path in paths:
            ET.SubElement(repo, "path", project=base, repository=path)
        for arch in OBS_ARCHES:
            ET.SubElement(repo, "arch").text = arch
    ET.indent(root)
    return ET.tostring(root, encoding="unicode") + "\n"


def package_meta(project: str) -> str:
    root = ET.Element("package", name=SRC_NAME, project=project)
    ET.SubElement(root, "title").text = SRC_NAME
    ET.SubElement(root, "description").text = "Mainline kernel with the GB10 patch stack"
    ET.indent(root)
    return ET.tostring(root, encoding="unicode") + "\n"


def require_upload_flag(a: argparse.Namespace) -> None:
    if not a.yes_really_upload:
        raise Fail("refusing to talk to OBS without --yes-really-upload")


def cmd_setup_project(a: argparse.Namespace) -> None:
    require_upload_flag(a)
    unknown = sorted(set(a.repo or []) - set(REPOS))
    if unknown:
        raise Fail(f"unknown repo(s): {', '.join(unknown)}")
    repos = a.repo or DEFAULT_REPOS
    workdir: Path = a.workdir.resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    meta = workdir / "project-meta.xml"
    meta.write_text(project_meta(a.project, repos, a.title))
    conf = workdir / "prjconf"
    conf.write_text(f"Release: {OBS_RELEASE}\n")
    run_osc(a.apiurl, ["meta", "prj", a.project, "-F", str(meta)])
    run_osc(a.apiurl, ["meta", "prjconf", a.project, "-F", str(conf)])
    say(f"project {a.project}: repos {', '.join(repos)}, arches {', '.join(OBS_ARCHES)}")


def cmd_upload(a: argparse.Namespace) -> None:
    require_upload_flag(a)
    workdir: Path = a.workdir.resolve()
    src = staged_dir(workdir)
    staged_dsc(workdir)
    existing = set(run_osc(a.apiurl, ["ls", a.project], capture=True).split())
    if SRC_NAME not in existing:
        pkgmeta = workdir / "package-meta.xml"
        pkgmeta.write_text(package_meta(a.project))
        run_osc(a.apiurl, ["meta", "pkg", a.project, SRC_NAME, "-F", str(pkgmeta)])
    co = workdir / "osc" / SRC_NAME
    if (co / ".osc").is_dir():
        run_osc(a.apiurl, ["up", str(co)])
    else:
        shutil.rmtree(co, ignore_errors=True)
        co.parent.mkdir(parents=True, exist_ok=True)
        run_osc(a.apiurl, ["co", a.project, SRC_NAME, "-o", str(co)])
    for old in co.iterdir():
        if old.name != ".osc" and not (src / old.name).exists():
            old.unlink()
    for f in src.iterdir():
        shutil.copyfile(f, co / f.name)
    run_osc(a.apiurl, ["addremove", str(co)])
    run_osc(a.apiurl, ["commit", "-m", a.message, str(co)])


def main() -> None:
    p = argparse.ArgumentParser(description="GB10 kernel patch stack -> Debian source package for OBS")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--stack", type=Path, default=DEFAULT_STACK, help="stack dir (stack.sh, patches/, linux/)")
        sp.add_argument("--workdir", type=Path, default=DEFAULT_WORKDIR)

    sp = sub.add_parser("prepare", help="build the source package into <workdir>/sources/linux-gb10")
    common(sp)
    sp.add_argument("--tarball", type=Path, help="pristine kernel.org tarball (default: download into the cache)")
    sp.add_argument("--version", help="upstream version (default: patches/BASE)")
    sp.add_argument("--rev", default="1", help="Debian revision")
    sp.add_argument("--no-check", dest="check", action="store_false", help="skip the dpkg-source -x check")
    sp.set_defaults(func=cmd_prepare)

    sp = sub.add_parser("verify", help="compare the unpacked package tree and config with the stack")
    common(sp)
    sp.add_argument("--ref-config", type=Path, help="reference .config (default: <stack>/build/.config)")
    sp.add_argument("--keep", action="store_true", help="keep <workdir>/verify")
    sp.set_defaults(func=cmd_verify)

    for name in ("status", "outdated"):
        sp = sub.add_parser(name, help="compare the staged version with the newest v<series>.y")
        common(sp)
        sp.add_argument("--exit-code", action="store_true", help="exit 1 when outdated")
        sp.set_defaults(func=cmd_status)

    for name, fn in (("setup-project", cmd_setup_project), ("upload", cmd_upload)):
        sp = sub.add_parser(name, help=f"{name} on OBS (needs --yes-really-upload)")
        common(sp)
        sp.add_argument("--project", required=True, help="own OBS project, e.g. home:<user>:gb10")
        sp.add_argument("--apiurl", default=OBS_API)
        sp.add_argument("--yes-really-upload", action="store_true")
        if name == "setup-project":
            sp.add_argument("--repo", action="append", help=f"repository (repeatable), from {', '.join(REPOS)}")
            sp.add_argument("--title", default="Linux kernel with the GB10 patch stack (arm64)")
        else:
            sp.add_argument("--message", default="sync linux-gb10")
        sp.set_defaults(func=fn)

    args = p.parse_args()
    try:
        args.func(args)
    except Fail as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
