#!/usr/bin/env python3
"""Reproducible public-tree exporter with provenance (draft; nothing here is approved for release).

Reads one revision of the private archive, classifies EVERY tracked path with an ordered rule list from the release
manifest (first match wins), refuses to continue if any path is unclassified, runs the privacy guard's content rules over
every file that would be exported, and writes only the approved files into a new, empty folder.

Dispositions in the manifest:
  public     exported byte for byte
  derived    exported after the neutralization rules (a public derivative; the archived original is never edited).
             A derived rule may name "source": a tracked archive file whose content replaces the file in the public tree (overlay).
             The manifest may list "neutralize_from_tree": tracked JSON rule files (reference rules) read at the exported revision.
  archive    stays in the private archive only
  pending    undecided; not exported (a later decision moves it)

Outputs
  OUT/PROVENANCE.json            public: manifest hash, tool name, per-file path + SHA-256 + category, counts.
                                 It contains NO commit ids, blob ids or names of excluded paths.
  --private-provenance FILE      private (must lie outside OUT): source revision and tree, blob ids, last source commit of
                                 every exported file, rule used for every path, excluded paths and reasons.
  --classification-csv FILE      private: one row per tracked path (path, disposition, category, rule number, reason)

Exit status: 0 = exported (or checked), 1 = refused (unclassified path, guard finding, bad output folder), 2 = usage error.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOL = "export_public_tree/1"
DISPOSITIONS = ("public", "derived", "archive", "pending")


def _load_guard():
    spec = importlib.util.spec_from_file_location("check_public_tree", HERE / "check_public_tree.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("check_public_tree", mod)
    spec.loader.exec_module(mod)
    return mod


def glob_to_regex(pattern: str) -> re.Pattern:
    """'**' matches any depth (also zero directories), '*' and '?' stay inside one path segment."""
    i, out = 0, ""
    while i < len(pattern):
        c = pattern[i]
        if pattern.startswith("**/", i):
            out += "(?:.*/)?"; i += 3; continue
        if pattern.startswith("**", i):
            out += ".*"; i += 2; continue
        if c == "*":
            out += "[^/]*"
        elif c == "?":
            out += "[^/]"
        else:
            out += re.escape(c)
        i += 1
    return re.compile("^" + out + "$")


class Manifest:
    def __init__(self, data: dict, raw: bytes):
        if data.get("schema") != 2:
            raise ValueError("manifest schema must be 2")
        self.sha256 = hashlib.sha256(raw).hexdigest()
        self.policy = data.get("policy", "")
        self.neutralize_from_tree = list(data.get("neutralize_from_tree", []))   # tracked rule files, read at the exported revision
        self.rules = []
        for n, r in enumerate(data["rules"], 1):
            if r["disposition"] not in DISPOSITIONS:
                raise ValueError(f"rule {n}: bad disposition {r['disposition']!r}")
            self.rules.append({"n": n, "rx": glob_to_regex(r["pattern"]), **r})

    @classmethod
    def load(cls, path):
        raw = Path(path).read_bytes()
        return cls(json.loads(raw.decode("utf-8")), raw)

    def classify(self, path: str):
        for r in self.rules:
            if r["rx"].match(path):
                return r
        return None


def git(repo, *args, text=True):
    kw = {"encoding": "utf-8", "errors": "replace"} if text else {}    # never the Windows locale code page
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=text, **kw)
    if r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {(r.stderr if text else r.stderr.decode('utf-8', 'replace'))[:300]}")
    return r.stdout


def list_tree(repo, rev):
    out = []
    for e in filter(None, git(repo, "ls-tree", "-r", "-z", "--full-tree", rev).split("\0")):
        meta, path = e.split("\t", 1)
        mode, typ, sha = meta.split()
        out.append((path, mode, typ, sha))
    return out


def read_blob(repo, sha) -> bytes:
    return subprocess.run(["git", "-C", str(repo), "cat-file", "blob", sha], capture_output=True, check=True).stdout


def load_neutralize(path):
    if not path:
        return []
    if isinstance(path, (list, tuple)):
        return [r for p in path for r in load_neutralize(p)]
    return _compile_rules(json.loads(Path(path).read_text(encoding="utf-8")))


def _compile_rules(rules):
    return [{"glob": glob_to_regex(r["path_glob"]), "rx": re.compile(r["pattern"]), "to": r["replacement"]} for r in rules]


def apply_neutralize(path, data: bytes, rules):
    try:
        txt = data.decode("utf-8")
    except UnicodeDecodeError:
        return data, False
    new = txt
    for r in rules:
        if r["glob"].match(path) or r["glob"].match(os.path.basename(path)):
            new = r["rx"].sub(r["to"], new)
    return (new.encode("utf-8"), True) if new != txt else (data, False)


def run(args) -> int:
    guard = _load_guard()
    repo, rev = args.repo, args.rev
    manifest = Manifest.load(args.manifest)
    neut = load_neutralize(args.neutralize)
    entries = list_tree(repo, rev)
    tracked = {path: sha for path, mode, typ, sha in entries if typ == "blob"}
    for rp in manifest.neutralize_from_tree:                      # reference rules that live in the archive, reviewed like code
        if rp not in tracked:
            print(f"REFUSED: neutralize_from_tree names a path that is not tracked at {rev}: {rp}", file=sys.stderr)
            return 1
        neut += _compile_rules(json.loads(read_blob(repo, tracked[rp]).decode("utf-8")))
    rules = guard.CONTENT_RULES + guard.load_extra(args.extra_denylist)
    rows, problems = [], []
    unclassified = []
    for path, mode, typ, sha in entries:
        r = manifest.classify(path)
        if r is None:
            unclassified.append(path)
            continue
        disp = r["disposition"] if typ == "blob" else "archive"
        rows.append({"path": path, "mode": mode, "type": typ, "sha": sha, "disposition": disp,
                     "category": r["category"], "rule": r["n"], "reason": r.get("reason", "") if typ == "blob" else "not a regular file (gitlink)",
                     "blocked_by": list(r.get("blocked_by", [])), "source": r.get("source")})
    if unclassified:
        for p in unclassified[:50]:
            print(f"REFUSED unclassified path: {p}", file=sys.stderr)
        print(f"{len(unclassified)} unclassified path(s); every tracked path needs a rule", file=sys.stderr)
        return 1

    allowed = {x for x in (args.allow_blockers or "").split(",") if x}
    blocked = {}
    for row in rows:
        if row["disposition"] in ("public", "derived"):
            for b in row["blocked_by"]:
                if b not in allowed:
                    blocked.setdefault(b, []).append(row["path"])
    if blocked and not args.report_only:
        for b, ps in sorted(blocked.items()):
            print(f"REFUSED: {len(ps)} file(s) wait for approval of proposal {b}: {', '.join(ps[:4])}{' ...' if len(ps) > 4 else ''}", file=sys.stderr)
        print("pass --allow-blockers ID[,ID] only for a rehearsal; a release needs the proposals decided", file=sys.stderr)
        return 1
    exported, findings_by_path = [], {}
    for row in rows:
        if row["disposition"] not in ("public", "derived"):
            continue
        data = read_blob(repo, row["sha"])
        derived_flag = False
        if row["disposition"] == "derived" and row["source"]:         # overlay: public content written for the public tree
            if row["source"] not in tracked:
                print(f"REFUSED: overlay source is not tracked at {rev}: {row['source']} (for {row['path']})", file=sys.stderr)
                return 1
            data, derived_flag = read_blob(repo, tracked[row["source"]]), True
        if row["disposition"] == "derived":
            data, changed = apply_neutralize(row["path"], data, neut)
            derived_flag = derived_flag or changed
        if not guard.is_binary(data):
            f = guard.scan_text(row["path"], data.decode("utf-8", "replace"), rules, {"noreply@github.com"}, rev)
            if f:
                findings_by_path[row["path"]] = sorted({x["rule"] for x in f})
                continue
        exported.append((row, data, derived_flag))
    if findings_by_path:
        for p, rs in sorted(findings_by_path.items())[:80]:
            print(f"REFUSED guard finding in {p}: {', '.join(rs)}", file=sys.stderr)
        print(f"{len(findings_by_path)} file(s) approved by the manifest contain material the guard rejects", file=sys.stderr)
        if not args.report_only:
            return 1
    if args.classification_csv:
        with open(args.classification_csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["path", "disposition", "category", "rule", "reason", "blocked_by", "guard_findings"])
            for row in rows:
                w.writerow([row["path"], row["disposition"], row["category"], row["rule"], row["reason"],
                            ";".join(row["blocked_by"]), ";".join(findings_by_path.get(row["path"], []))])
    if args.check_only or args.report_only:
        counts = {}
        for row in rows:
            counts[row["disposition"]] = counts.get(row["disposition"], 0) + 1
        print(json.dumps({"classified": len(rows), "by_disposition": counts, "guard_refusals": len(findings_by_path),
                          "files_waiting_for_proposals": sum(len(v) for v in blocked.values())}))
        return 0

    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        print(f"REFUSED: output folder {out} is not empty", file=sys.stderr)
        return 1
    if args.private_provenance and Path(args.private_provenance).resolve().is_relative_to(out.resolve()):
        print("REFUSED: the private provenance file must lie outside the output folder", file=sys.stderr)
        return 1
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for row, data, derived_flag in exported:
        dst = out.joinpath(*row["path"].split("/"))
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
        files.append({"path": row["path"], "sha256": hashlib.sha256(data).hexdigest(), "category": row["category"],
                      "derived": derived_flag or row["disposition"] == "derived"})
    counts = {}
    for row in rows:
        counts[row["disposition"]] = counts.get(row["disposition"], 0) + 1
    public = {"schema": "public-provenance/1", "tool": TOOL, "manifest_sha256": manifest.sha256, "policy": manifest.policy,
              "tracked_paths_classified": len(rows), "exported_files": len(files),
              "counts_by_disposition": dict(sorted(counts.items())), "files": sorted(files, key=lambda f: f["path"])}
    (out / "PROVENANCE.json").write_bytes((json.dumps(public, indent=1, sort_keys=True) + "\n").encode("utf-8"))
    if args.private_provenance:
        last = {}
        for row, _, _ in exported:
            last[row["path"]] = git(repo, "log", "-1", "--format=%H", rev, "--", row["path"]).strip()
        private = {"schema": "private-provenance/1", "tool": TOOL, "source_rev": git(repo, "rev-parse", rev).strip(),
                   "source_tree": git(repo, "rev-parse", rev + "^{tree}").strip(), "manifest_sha256": manifest.sha256,
                   "exported": [{"path": row["path"], "blob": row["sha"], "last_source_commit": last[row["path"]],
                                 "rule": row["rule"], "derived": derived} for row, _, derived in exported],
                   "excluded": [{"path": r["path"], "disposition": r["disposition"], "rule": r["rule"], "reason": r["reason"]}
                                for r in rows if r["disposition"] in ("archive", "pending")]}
        Path(args.private_provenance).write_bytes((json.dumps(private, indent=1) + "\n").encode("utf-8"))
    print(json.dumps({"exported": len(files), "by_disposition": dict(sorted(counts.items()))}))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--rev", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out")
    ap.add_argument("--neutralize", action="append", help="JSON list of {path_glob, pattern, replacement}; may be repeated (private rules)")
    ap.add_argument("--extra-denylist", help="private file for the guard")
    ap.add_argument("--private-provenance")
    ap.add_argument("--classification-csv")
    ap.add_argument("--allow-blockers", help="comma list of proposal ids whose pending approval may be ignored (rehearsal only)")
    ap.add_argument("--check-only", action="store_true", help="classify and run the guard; write nothing")
    ap.add_argument("--report-only", action="store_true", help="like --check-only but never refuses on guard findings")
    a = ap.parse_args(argv)
    if not (a.check_only or a.report_only) and not a.out:
        ap.error("--out is required unless --check-only or --report-only")
    try:
        return run(a)
    except (RuntimeError, OSError, ValueError, KeyError, json.JSONDecodeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
