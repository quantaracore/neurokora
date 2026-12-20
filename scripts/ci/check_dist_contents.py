#!/usr/bin/env python3
"""Distribution-contents guard: fail if a built sdist or wheel contains files that must not ship.

It reads archives only (never extracts them). It checks member names against a denylist of internal or
evidence paths, and, for a wheel, that the only top-level entries are the package and its dist-info.

Usage
  python scripts/ci/check_dist_contents.py dist/*.tar.gz dist/*.whl [--package neurokora]  (legacy distribution: --package neurocuda) [--require LICENSE NOTICE]

Exit status: 0 = clean, 1 = findings, 2 = usage or archive error.
"""
from __future__ import annotations

import argparse
import re
import sys
import tarfile
import zipfile
from pathlib import PurePosixPath

# Member paths (relative to the archive root, i.e. after the sdist's leading "<name>-<version>/") that must not ship.
DENY = [
    (re.compile(r"(^|/)CLAUDE\.md$"), "internal agent instructions"),
    (re.compile(r"(^|/)STRATEGY\.md$"), "internal strategy document"),
    (re.compile(r"(^|/)Krishnav1_README\.md$"), "profile README, not project content"),
    (re.compile(r"^(results|scripts|tests|docs|examples|benchmarks|assets|rEPORT[^/]*)/"), "repository material outside the package"),
    (re.compile(r"(MOBILE|ACCEPTANCE|OWNER_GUIDE|OPEN_DECISIONS|EXPOSURE|INRC)", re.IGNORECASE), "owner/hardware/business record"),
    (re.compile(r"(^|/)\.env($|\.)|\.pem$|\.key$|(^|/)id_rsa"), "credential-like file name"),
    (re.compile(r"\.(npz|npy|pt|pth|ckpt|safetensors|onnx|sqlite3?|db)$", re.IGNORECASE), "weights, data or database file"),
    (re.compile(r"(^|/)(\.git|\.github|\.claude)(/|$)"), "repository metadata"),
]


def members(path: str) -> list[str]:
    if path.endswith((".tar.gz", ".tgz")):
        with tarfile.open(path) as t:
            names = [m.name for m in t.getmembers() if m.isfile()]
        # strip the leading "<name>-<version>/" component
        return ["/".join(PurePosixPath(n).parts[1:]) for n in names if len(PurePosixPath(n).parts) > 1]
    if path.endswith(".whl"):
        with zipfile.ZipFile(path) as z:
            return [n for n in z.namelist() if not n.endswith("/")]
    raise ValueError(f"unsupported archive type: {path}")


def check(path: str, packages: list[str], required: list[str]) -> list[str]:
    problems = []
    names = members(path)
    for n in names:
        for rx, why in DENY:
            if rx.search(n):
                problems.append(f"{path}: {n}  [{why}]")
                break
    if path.endswith(".whl"):
        top = {PurePosixPath(n).parts[0] for n in names}
        extra = {t for t in top if t not in packages and not t.endswith(".dist-info")}
        if extra:
            problems.append(f"{path}: unexpected top-level entries {sorted(extra)}")
    if path.endswith((".tar.gz", ".tgz")):
        for r in required:
            if r not in names:
                problems.append(f"{path}: required file missing from sdist: {r}")
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("archives", nargs="+")
    ap.add_argument("--package", nargs="+", default=["neurokora"], help="the only allowed top-level packages in a wheel (default: neurokora; use --package neurocuda for the legacy distribution)")
    ap.add_argument("--require", nargs="*", default=[], help="files that must be present in an sdist")
    a = ap.parse_args(argv)
    problems = []
    try:
        for p in a.archives:
            problems += check(p, a.package, a.require)
    except (OSError, ValueError, tarfile.TarError, zipfile.BadZipFile) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    for pr in problems:
        print("FAIL", pr)
    print(f"{len(problems)} problem(s) in {len(a.archives)} archive(s)" if problems else f"clean: {len(a.archives)} archive(s) checked")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
