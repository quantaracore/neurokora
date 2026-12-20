#!/usr/bin/env python3
"""Ownership guard: fail if two wheels claim the same installed file.

Reads each wheel's RECORD (never extracts anything) and compares the installed paths of all wheels given. Paths under ``*.dist-info/`` are
per distribution by construction and are ignored for the overlap test, but each wheel must have exactly one dist-info directory.
With ``--expect NAME=PACKAGE`` (repeatable) it also requires that every non-dist-info path of the wheel of distribution NAME lies under PACKAGE/.

Usage
  python scripts/ci/check_dist_ownership.py dist/neurokora-*.whl dist-legacy/neurocuda-*.whl --expect neurokora=neurokora --expect neurocuda=neurocuda

Exit status: 0 = no overlap, 1 = overlap or unexpected files, 2 = usage or archive error.
"""
from __future__ import annotations

import argparse
import csv
import io
import sys
import zipfile
from pathlib import PurePosixPath


def installed_paths(wheel: str) -> tuple[str, set[str]]:
    with zipfile.ZipFile(wheel) as z:
        records = [n for n in z.namelist() if n.endswith(".dist-info/RECORD")]
        if len(records) != 1:
            raise ValueError(f"{wheel}: expected one RECORD, found {len(records)}")
        dist_info = records[0].rsplit("/", 1)[0]
        paths = {row[0] for row in csv.reader(io.StringIO(z.read(records[0]).decode("utf-8"))) if row}
    return dist_info.split("-")[0].replace("_", "-").lower(), {p for p in paths if not p.split("/")[0].endswith(".dist-info")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("wheels", nargs="+")
    ap.add_argument("--expect", action="append", default=[], metavar="NAME=PACKAGE")
    a = ap.parse_args(argv)
    owners: dict[str, list[str]] = {}
    per: dict[str, set[str]] = {}
    try:
        for w in a.wheels:
            name, paths = installed_paths(w)
            per[name] = paths
            for p in paths:
                owners.setdefault(p, []).append(name)
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    problems = [f"{p} is claimed by {sorted(set(o))}" for p, o in sorted(owners.items()) if len(set(o)) > 1]
    if len(per) != len(a.wheels):
        problems.append("two wheels of the same distribution were given")
    for item in a.expect:
        name, _, package = item.partition("=")
        outside = sorted(p for p in per.get(name.lower(), set()) if PurePosixPath(p).parts[0] != package)
        if name.lower() not in per:
            problems.append(f"no wheel for distribution {name}")
        elif outside:
            problems.append(f"{name} installs files outside {package}/: {outside[:5]}")
    for p in problems:
        print(p)
    print(f"{len(problems)} finding(s)" if problems else f"clean: {len(a.wheels)} wheel(s), {sum(len(v) for v in per.values())} installed files, none claimed twice")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
