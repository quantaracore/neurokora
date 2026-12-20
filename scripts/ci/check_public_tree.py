#!/usr/bin/env python3
"""Public-tree privacy guard (NC-MIG-03B draft).

Scans a directory, a git tree, or the COMPLETE reachable object history of a git revision range for content that
must not reach a public repository: internal hardware-service addresses and job identifiers, private storage
names, personal webmail addresses, old-brand addresses, home-directory paths, and paths the release manifest
marks private-only. It never prints matched text unless --show-matches is given (findings carry a short hash).

It does NOT replace GitHub secret scanning: it contains no credential patterns on purpose.
Project-specific strings (an exact address, an exact folder name) belong in a private --extra-denylist file kept
outside the repository.

Exit status: 0 = clean, 1 = findings, 2 = usage or git error.

Examples
  python scripts/ci/check_public_tree.py --root build/public_tree --manifest docs/release/PUBLIC_TREE_MANIFEST.draft.json
  python scripts/ci/check_public_tree.py --repo . --rev HEAD
  python scripts/ci/check_public_tree.py --repo . --history candidate --baseline-history public/master
  # a baseline that starts with "--" must use the = form:
  python scripts/ci/check_public_tree.py --repo . --history candidate "--baseline-history=--remotes=public/*"
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath

# --------------------------------------------------------------------------------------------- rules
# (rule id, compiled pattern, severity, description)
CONTENT_RULES = [
    ("internal-service-address", re.compile(r"(?<![\d.])10\.11\.\d{1,3}\.\d{1,3}(?![\d.])"), "fail",
     "address in the internal range (second octet 11 of the private 10.x block) used by the hardware job service"),
    ("hardware-job-id", re.compile(r"\bjobs?[\s_#:\-]*(?:id)?[\s_#:\-]*4\d{5}(?!\d)|(?<![\w&])#42\d{4}\b", re.IGNORECASE), "fail",
     "hardware job identifier: the word job followed by 6 digits starting with 4, or #42dddd"),
    ("hardware-job-id-line", re.compile(r"^(?=[^\n]*\bjobs?\b)[^\n]*?(?<![\w.])(42\d{4})(?![\w.])", re.IGNORECASE | re.MULTILINE), "fail",
     "line that mentions a job and a 6-digit number starting with 42"),
    ("private-drive-folder", re.compile(r"\bnc02b_mlp_seed\d_[0-9a-f]{8,}\b"), "fail",
     "name of a private collaboration-drive folder"),
    ("old-brand-address", re.compile(r"[A-Za-z0-9._%+\-]+@neurocuda\.dev\b", re.IGNORECASE), "fail",
     "address at the retired project domain"),
    ("personal-webmail", re.compile(r"[A-Za-z0-9._%+\-]+@(?:gmail|googlemail|outlook|hotmail|yahoo|proton|icloud)\.[a-z.]{2,}",
                                    re.IGNORECASE), "fail", "personal webmail address"),
    ("home-directory-path", re.compile(r"(?:/home/|/Users/|[A-Za-z]:\\Users\\|/mnt/[a-z]/Users/)([A-Za-z0-9_.\-]+)"), "fail",
     "path under a personal home directory"),
]
# names that make a home-directory match a placeholder, not a person
PLACEHOLDER_HOME_NAMES = {"alice", "bob", "zed", "user", "username", "name", "you", "me", "runner", "ubuntu", "jovyan",
                          "public", "default", "example", "yourname", "your-name", "<user>", "%username%", "$user"}
EMAIL_ALLOW_DEFAULT = {"noreply@github.com"}
# built-in private-only path globs (always applied in tree mode, in addition to the manifest)
BUILTIN_PRIVATE_PATH_GLOBS = [
    "CLAUDE.md", "STRATEGY.md", "Krishnav1_README.md",
    "docs/INRC_Proposal_*", "scripts/generate_inrc_pdf.py",
    "**/*MOBILE*.md", "**/OWNER_GUIDE.md", "**/MLP_OPEN_DECISIONS.md", "**/MLP_*EXPOSURE.md",
    "rEPORT*/*", "mlp_mnist_weights.npz", "**/spec_MLP_seed*",
]
SKIP_DIRS = {".git"}
MAX_BYTES = 8_000_000


def mhash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:10]


def load_extra(path: str | None):
    rules = []
    if not path:
        return rules
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            rules.append((f"private-list:{n}", re.compile(re.escape(s), re.IGNORECASE), "fail", "entry of the private denylist"))
    return rules


def load_manifest(path: str | None):
    """Schema 1: a list of private-only globs. Schema 2: the exporter's ordered rules; the guard then rejects any path
    whose first matching rule is not public or derived (archive, pending, or no rule at all)."""
    if not path:
        return []
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if data.get("schema") == 2:
        return ("schema2", path)
    return list(data.get("private_only_globs", []))


_SCHEMA2 = None   # set by main() when the manifest has schema 2


def path_matches(path: str, globs) -> str | None:
    p = PurePosixPath(path)
    for g in globs:
        if fnmatch.fnmatchcase(path, g) or p.match(g) or fnmatch.fnmatchcase(p.name, g):
            return g
    if _SCHEMA2 is not None:
        r = _SCHEMA2.classify(path)
        if r is None:
            return "manifest:unclassified"
        if r["disposition"] not in ("public", "derived"):
            return f"manifest:{r['disposition']}"
    return None


def scan_text(label: str, text: str, rules, allow_emails, source):
    findings = []
    for rid, rx, sev, desc in rules:
        for m in rx.finditer(text):
            val = m.group(1) if rid == "hardware-job-id-line" else m.group(0)
            if rid == "home-directory-path":
                if m.group(1).lower() in PLACEHOLDER_HOME_NAMES:
                    continue
            if rid in ("personal-webmail", "old-brand-address") and val.lower() in allow_emails:
                continue
            line_no = text.count("\n", 0, m.start()) + 1
            findings.append({"rule": rid, "severity": sev, "where": label, "line": line_no, "match_hash": mhash(val.lower()),
                             "source": source, "_text": val})
    return findings


def is_binary(b: bytes) -> bool:
    return b"\0" in b[:8000]


# --------------------------------------------------------------------------------------------- git helpers
def git(repo, *args, inp=None, text=True):
    kw = {"encoding": "utf-8", "errors": "replace"} if text else {}    # never the Windows locale code page
    r = subprocess.run(["git", "-C", repo, *args], input=inp, capture_output=True, text=text, **kw)
    if r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {(r.stderr if text else r.stderr.decode('utf-8','replace'))[:300]}")
    return r.stdout


def iter_tree_dir(root):
    for dp, dn, fn in os.walk(root):
        dn[:] = [d for d in dn if d not in SKIP_DIRS]
        for f in fn:
            full = os.path.join(dp, f)
            yield os.path.relpath(full, root).replace(os.sep, "/"), full


def scan_dir(root, rules, path_globs, allow_emails):
    out = []
    for rel, full in iter_tree_dir(root):
        g = path_matches(rel, path_globs)
        if g:
            out.append({"rule": "private-only-path", "severity": "fail", "where": rel, "line": 0,
                        "match_hash": mhash(g), "source": "tree", "_text": g})
        try:
            if os.path.getsize(full) > MAX_BYTES:
                continue
            b = open(full, "rb").read()
        except OSError:
            continue
        if is_binary(b):
            continue
        out += scan_text(rel, b.decode("utf-8", "replace"), rules, allow_emails, "tree")
    return out


def scan_git_tree(repo, rev, rules, path_globs, allow_emails):
    out = []
    names = git(repo, "ls-tree", "-r", "-z", "--name-only", rev).split("\0")
    for rel in filter(None, names):
        g = path_matches(rel, path_globs)
        if g:
            out.append({"rule": "private-only-path", "severity": "fail", "where": rel, "line": 0,
                        "match_hash": mhash(g), "source": rev, "_text": g})
        b = subprocess.run(["git", "-C", repo, "cat-file", "blob", f"{rev}:{rel}"], capture_output=True).stdout
        if len(b) > MAX_BYTES or is_binary(b):
            continue
        out += scan_text(rel, b.decode("utf-8", "replace"), rules, allow_emails, rev)
    return out


def scan_history(repo, revspec, rules, allow_emails):
    """Every blob reachable from revspec (all historical versions, including content later deleted) + commit metadata."""
    out = []
    if not git(repo, "rev-list", *revspec.split()).split():
        raise ValueError(f"revision range resolves to no commits: {revspec!r}")
    listing = git(repo, "rev-list", "--objects", *revspec.split()).splitlines()
    objs = {}
    for line in listing:
        sha, _, path = line.partition(" ")
        if sha:
            objs.setdefault(sha, path)
    batch = git(repo, "cat-file", "--batch-check", inp="\n".join(objs) + "\n").splitlines()
    blobs = [parts[0] for parts in (l.split() for l in batch) if len(parts) >= 2 and parts[1] == "blob"]
    p = subprocess.Popen(["git", "-C", repo, "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    for sha in blobs:
        p.stdin.write((sha + "\n").encode()); p.stdin.flush()
        hdr = p.stdout.readline().split()
        n = int(hdr[2]); data = p.stdout.read(n); p.stdout.read(1)
        if n > MAX_BYTES or is_binary(data):
            continue
        out += scan_text(f"{objs[sha]}@{sha[:10]}", data.decode("utf-8", "replace"), rules, allow_emails, "history")
    p.stdin.close(); p.wait()
    meta = git(repo, "log", "--format=%H%x1f%an%x1f%ae%x1f%cn%x1f%ce%x1f%B%x1e", *revspec.split())
    for rec in filter(str.strip, meta.split("\x1e")):
        h, an, ae, cn, ce, body = rec.strip("\n").split("\x1f", 5)
        out += scan_text(f"commit:{h[:10]}", "\n".join((an, ae, cn, ce, body)), rules, allow_emails, "history")
    return out


def forbidden_commits(repo, revspec, listfile):
    """Findings for every listed commit that is reachable from revspec."""
    wanted = []
    with open(listfile, encoding="utf-8") as fh:
        for line in fh:
            t = line.strip().lower()
            if t and not t.startswith("#"):
                if not re.fullmatch(r"[0-9a-f]{7,40}", t):
                    raise ValueError(f"not a commit id: {t[:12]!r}")
                wanted.append(t)
    reach = git(repo, "rev-list", *revspec.split()).split()
    out = []
    for w in wanted:
        hit = next((r for r in reach if r.startswith(w)), None)
        if hit:
            out.append({"rule": "forbidden-commit-reachable", "severity": "fail", "where": f"commit:{hit[:10]}", "line": 0,
                        "match_hash": mhash(hit), "source": "history", "_text": hit})
    return out


def strip_text(f):
    return {k: v for k, v in f.items() if not k.startswith("_")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", help="directory to scan (working-tree mode)")
    ap.add_argument("--repo", help="git repository (git-tree and history modes)")
    ap.add_argument("--rev", help="scan the tree of this revision")
    ap.add_argument("--history", help="scan ALL objects reachable from this revision range, e.g. 'HEAD' or 'main ^base'")
    ap.add_argument("--baseline-history", help="findings already present in the history of this revision are accepted")
    ap.add_argument("--forbid-commits", help="private file listing commit ids (one per line, 7+ hex chars) that must NOT be "
                    "reachable from the scanned revision range (history mode)")
    ap.add_argument("--manifest", help="release manifest JSON with private_only_globs")
    ap.add_argument("--extra-denylist", help="private file: one literal per line (kept outside the repository)")
    ap.add_argument("--allow-email", action="append", default=[], help="address that may appear (repeatable)")
    ap.add_argument("--json", dest="json_out", help="write findings (without matched text) to this file")
    ap.add_argument("--show-matches", action="store_true", help="print matched text (local use only; never in shared logs)")
    a = ap.parse_args(argv)
    modes = [bool(a.root), bool(a.rev), bool(a.history)]
    if a.forbid_commits and not a.history:
        ap.error("--forbid-commits needs --history")
    if sum(modes) != 1 or (a.rev or a.history) and not a.repo:
        ap.error("choose exactly one of --root, --rev (with --repo), --history (with --repo)")
    rules = CONTENT_RULES + load_extra(a.extra_denylist)
    loaded = load_manifest(a.manifest)
    global _SCHEMA2
    if isinstance(loaded, tuple):
        spec = importlib.util.spec_from_file_location("export_public_tree", Path(__file__).resolve().parent / "export_public_tree.py")
        exp = importlib.util.module_from_spec(spec)
        sys.modules.setdefault("export_public_tree", exp)
        spec.loader.exec_module(exp)
        _SCHEMA2 = exp.Manifest.load(loaded[1])
        loaded = []
    globs = BUILTIN_PRIVATE_PATH_GLOBS + loaded
    allow = {e.lower() for e in a.allow_email} | EMAIL_ALLOW_DEFAULT
    try:
        if a.root:
            found = scan_dir(a.root, rules, globs, allow)
        elif a.rev:
            found = scan_git_tree(a.repo, a.rev, rules, globs, allow)
        else:
            found = scan_history(a.repo, a.history, rules, allow)
            if a.forbid_commits:
                forbidden = forbidden_commits(a.repo, a.history, a.forbid_commits)
            else:
                forbidden = []
            if a.baseline_history:
                base = {(f["rule"], f["match_hash"]) for f in scan_history(a.repo, a.baseline_history, rules, allow)}
                accepted = [f for f in found if (f["rule"], f["match_hash"]) in base]
                found = [f for f in found if (f["rule"], f["match_hash"]) not in base]
                print(f"accepted as already-public: {len(accepted)} finding(s) present in the baseline history")
            found += forbidden
    except (RuntimeError, OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    by_rule = {}
    for f in found:
        by_rule[f["rule"]] = by_rule.get(f["rule"], 0) + 1
    for f in found[:200]:
        extra = f"  match={f['_text']!r}" if a.show_matches else ""
        print(f"FAIL {f['rule']:26} {f['where']}:{f['line']}  [{f['match_hash']}]{extra}")
    if len(found) > 200:
        print(f"... {len(found) - 200} more")
    print(f"findings: {len(found)}  by rule: {by_rule}" if found else "clean: no findings")
    if a.json_out:
        with open(a.json_out, "w", encoding="utf-8") as fh:
            json.dump({"findings": [strip_text(f) for f in found], "by_rule": by_rule}, fh, indent=1)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
