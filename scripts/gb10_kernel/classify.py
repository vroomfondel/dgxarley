#!/usr/bin/env python3
# Classify the commits of v7.3..<Canonical linux-nvidia-7.3 tag> for the GB10 stack.
# Input: all_commits.tsv (sha<TAB>subject, oldest first), cherry.txt (git cherry output).
# Output: classification.tsv, series.txt
import re
import sys


def rng(spec: str) -> set[int]:
    out: set[int] = set()
    for part in spec.split():
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return out


REQ = {
    "r8127": rng("395-398 442 443 445 451 460 517"),
    "ffa-ec": rng("401-406 412 437 516 520 598-606 683"),
    "mt8901-pinctrl": rng("408-410 518 607 608 669 731-733"),
    "mtk-xhci": rng("394 438 651 653 654 684 734"),
    "mtk-power-wrap": rng("642-649 658 659 690"),
    "cx7-pcie-hotplug": rng("446"),
    "mtk-i2c-spi": rng("521 656 657"),
    "smmu-igpu": rng("439 440 444 463"),
    "sbsa-gwdt": rng("523 573 661 670"),
    "cppc-autosel": rng("475"),
    "hierarchical-lpi": rng("574-597 609-611 685"),
}
OTHER = [
    ("gb10-optional", "audio-mt8901", rng("341 372 519 571 572 612-640 787")),
    ("gb10-optional", "gds-nvidia-fs", rng("461 652 663 664")),
    ("gb10-optional", "cppc-upstream-series", rng("744-777")),
    ("not-gb10", "tpm-ffa-crb-in-stable", rng("333")),
    ("not-gb10", "aspeed-bmc", rng("462 525")),
    ("not-gb10", "n1x-laptop", rng("682")),
    ("not-gb10", "grace-virt-egm-vfio", rng("392 413-434 818-844")),
    ("not-gb10", "mpam-resctrl", rng("477-513 526-569 735 788")),
    ("not-gb10", "cxl", rng("448-450 476 789-817 833 846")),
    ("not-gb10", "vera-lfa-tegra410", rng("452 454 455 465-474 662 686-689 722-726 778-786")),
    ("not-gb10", "vera-sched-steal", rng("691-704 727-729")),
    ("not-gb10", "smmu-kdump", rng("706-720 730")),
    ("not-gb10", "datacenter-pci", rng("514 570")),
    ("not-gb10", "generic-perf", rng("740-742 743")),
]
PKG = re.compile(
    r"^(UBUNTU: (\[(Packaging|packaging|Config|debian)\]|Start new release|link-to-tracker|Ubuntu-|Update Changes|Changes\.md)|NVIDIA: (SAUCE: )?\[(Config|Packaging)\]|NVIDIA: (SAUCE: |VR: SAUCE: )?(arm64: (def)?configs?:|\[Config\]))"
)

rows = [l.rstrip("\n").split("\t", 1) for l in open("all_commits.tsv")]
in_stable = {l.split()[1] for l in open("cherry.txt") if l.startswith("-")}
series = []
with open("classification.tsv", "w") as out:
    out.write("nr\tsha\tclass\tgroup\tin_stable_tag\tsubject\n")
    for i, (sha, subj) in enumerate(rows, 1):
        cls = grp = None
        for g, s in REQ.items():
            if i in s:
                cls, grp = "gb10-required", g
        if cls is None:
            for c, g, s in OTHER:
                if i in s:
                    cls, grp = c, g
        if cls is None:
            if PKG.match(subj):
                cls, grp = "packaging", "ubuntu-nvidia-packaging-config"
            elif subj.startswith(("UBUNTU:", 'Revert "UBUNTU')):
                cls, grp = "generic-ubuntu", "ubuntu-sauce"
            elif i < 387:
                cls, grp = "generic-ubuntu", "ubuntu-backport"
            else:
                cls, grp = "UNCLASSIFIED", "?"
        dup = "yes" if sha in in_stable else "no"
        out.write(f"{i}\t{sha}\t{cls}\t{grp}\t{dup}\t{subj}\n")
        if cls == "gb10-required" and dup == "no":
            series.append((sha, grp, subj))
# Commits from outside the 7.3 tree: (sha, group, subject, source tag)
EXTRA = [
    (
        "1573db8b475120a26d95b724f51526baf95116ea",
        "page-order",
        "UBUNTU: SAUCE: (no-up) arm64: gicv3: its: Increase FORCE_MAX_ZONEORDER for Cavium ThunderX",
        "Ubuntu-nvidia-7.0-7.0.0-1027.28_24.04.1",
    ),
]
with open("classification.tsv", "a") as out:
    for sha, grp, subj, src in EXTRA:
        out.write(f"{src}\t{sha}\tgb10-required\t{grp}\tno\t{subj}\n")
        series.append((sha, grp, subj))
with open("series.txt", "w") as out:
    out.write("# source-sha\tgroup\tsubject   (ordered; applied with git cherry-pick -x)\n")
    for sha, grp, subj in series:
        out.write(f"{sha}\t{grp}\t{subj}\n")
print("series:", len(series))
