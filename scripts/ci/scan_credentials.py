#!/usr/bin/env python3
"""Credential scan (separate from the privacy guard, which has no credential patterns by design).

Looks for well-known secret formats in a directory, in a git tree, or in EVERY blob reachable in a git revision range.
Findings print file/location, the rule name and a short SHA-256 prefix of the match; the matched text itself is never printed.

    scan_credentials.py --root DIR
    scan_credentials.py --repo REPO --rev REV
    scan_credentials.py --repo REPO --history "RANGE ARGS"       e.g. "candidate --not --remotes=public/*"

Exit 0 clean, 1 findings, 2 usage error. This is a pattern scanner, not an entropy scanner and not a replacement for a
maintained tool such as gitleaks or trufflehog; it has no network access and no allowlist file.
"""
import argparse
import hashlib
import re
import subprocess
import sys
from pathlib import Path

RULES = [
    ("private-key-block", re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP |ENCRYPTED )?PRIVATE KEY(?: BLOCK)?-----")),
    ("aws-access-key-id", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("github-token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{50,})\b")),
    ("huggingface-token", re.compile(r"\bhf_[A-Za-z0-9]{30,}\b")),
    ("pypi-token", re.compile(r"\bpypi-AgEIcHlwaS5vcmc[A-Za-z0-9_\-]{20,}")),
    ("slack-token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}")),
    ("google-api-key", re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b")),
    ("llm-provider-key", re.compile(r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_\-]{32,}")),
    ("json-web-token", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}")),
    ("url-with-password", re.compile(r"[a-z][a-z0-9+.\-]*://[^/\s:@]+:[^/\s:@]{4,}@[^/\s]+", re.I)),
    ("assigned-secret", re.compile(r"""(?i)\b(?:password|passwd|secret|api[_-]?key|access[_-]?token|auth[_-]?token)\b\s*[:=]\s*['"][^'"\s$<{][^'"\s]{11,}['"]""")),
]
SKIP_SUFFIX = {".png", ".jpg", ".jpeg", ".gif", ".ico", ".pdf", ".zip", ".npz", ".npy", ".pt", ".pth", ".whl", ".gz", ".h5", ".sqlite3", ".woff", ".woff2"}


def scan_text(label, text, found):
    for n, line in enumerate(text.splitlines(), 1):
        if len(line) > 4000:
            line = line[:4000]
        for name, rx in RULES:
            m = rx.search(line)
            if m:
                found.append((label, n, name, hashlib.sha256(m.group(0).encode()).hexdigest()[:10]))


def decode(b):
    return None if b"\0" in b[:4096] else b.decode("utf-8", "replace")


def git(repo, *a, text=False, inp=None):
    r = subprocess.run(["git", "-C", str(repo), *a], capture_output=True, input=inp)
    if r.returncode:
        raise SystemExit(f"git {' '.join(a)} failed: {r.stderr.decode('utf-8', 'replace').strip()}")
    return r.stdout.decode("utf-8", "replace") if text else r.stdout


def scan_blobs(repo, entries, found):
    """entries: list of (sha, label). One cat-file --batch pass."""
    if not entries:
        return
    out = git(repo, "cat-file", "--batch", inp="".join(f"{s}\n" for s, _ in entries).encode())
    pos = 0
    for sha, label in entries:
        nl = out.index(b"\n", pos)
        _, typ, size = out[pos:nl].decode().split()
        size = int(size)
        body = out[nl + 1: nl + 1 + size]
        pos = nl + 1 + size + 1
        if typ == "blob" and Path(label).suffix.lower() not in SKIP_SUFFIX:
            t = decode(body)
            if t is not None:
                scan_text(label, t, found)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root")
    ap.add_argument("--repo")
    ap.add_argument("--rev")
    ap.add_argument("--history", help="arguments for git rev-list --objects, as one string")
    a = ap.parse_args(argv)
    found = []
    if a.root:
        root = Path(a.root)
        if not root.is_dir():
            print(f"not a directory: {root}", file=sys.stderr)
            return 2
        for p in sorted(root.rglob("*")):
            if p.is_file() and ".git" not in p.relative_to(root).parts and p.suffix.lower() not in SKIP_SUFFIX:
                t = decode(p.read_bytes())
                if t is not None:
                    scan_text(p.relative_to(root).as_posix(), t, found)
    elif a.repo and a.rev:
        ents = []
        for line in git(a.repo, "ls-tree", "-r", a.rev, text=True).splitlines():
            meta, path = line.split("\t", 1)
            ents.append((meta.split()[2], path))
        scan_blobs(a.repo, ents, found)
    elif a.repo and a.history:
        ents, seen = [], set()
        for line in git(a.repo, "rev-list", "--objects", *a.history.split(), text=True).splitlines():
            if " " in line:
                sha, path = line.split(" ", 1)
                if sha not in seen:
                    seen.add(sha)
                    ents.append((sha, path))
        scan_blobs(a.repo, ents, found)
    else:
        print("give --root, or --repo with --rev or --history", file=sys.stderr)
        return 2
    for label, n, name, h in sorted(set(found)):
        print(f"FAIL {name:20s} {label}:{n}  [{h}]")
    print("clean: no credential patterns found" if not found else f"findings: {len(set(found))}")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
